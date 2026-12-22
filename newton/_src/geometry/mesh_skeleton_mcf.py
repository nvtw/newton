# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Curve skeletons by mean curvature flow (prototype).

Implements Mean Curvature Skeletons [Tagliasacchi, Alhashim, Olson and Zhang,
SGP 2012], as in CGAL's ``Mean_curvature_flow_skeletonization``: the surface is
contracted by an implicit, medially attracted mean curvature flow with
remeshing (collapse of short edges, split of obtuse triangles) until it
degenerates into a curve. Vertices whose neighborhood is no longer a disk are
fixed. The contracted mesh is collapsed into a graph whose nodes keep the
original vertices they absorbed and are recentered at the mean medial point
of those vertices. The graph is turned into a joint tree with the same post
processing as :func:`~newton._src.geometry.mesh_rigging.compute_mesh_skeleton`.

Deviations from the paper, chosen by measurement on real models:

- Medial points come from shrinking balls (started from the inward chord,
  with separation-angle denoising) instead of Voronoi poles.
- The default step is an implicit Euler step ``(c I - L) x = c b`` instead of
  the least-squares ``|L x|^2`` system: the squared Laplacian made Jacobi-PCG
  (no sparse direct solver without new dependencies) too slow to converge,
  and even exact solves contracted slowly. ``_FORMULATION = "ls"`` keeps the
  paper's version.
- Recentered graph nodes are smoothed along chains.
"""

from __future__ import annotations

import heapq
import logging
import time

import numpy as np
import warp as wp

from .mesh_rigging import (
    _as_mesh,
    _column_dot_kernel,
    _components,
    _fix_crossing_bones,
    _graph_to_skeleton,
    _merge_short_bones,
    _pcg_direction_kernel,
    _pcg_step_kernel,
    _refine,
    _segment_crossing_test,
    _spmv_kernel,
    _surface_distance,
)

logger = logging.getLogger(__name__)
_CG_TOL = 1.0e-4
_FORMULATION = "implicit"  # "ls": least squares |Lx|^2 [Au 2008, Tagliasacchi 2012]; "implicit": implicit Euler step
_LAMBDA = 1.0
_SOLVER = "cg"
_RECENTER = True
_SMOOTH = 10
_SEPARATION_DEG = 45.0


def _edges(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique undirected edges (sorted) and, per triangle side, the index of its edge."""
    half = tris[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    lo, hi = half.min(axis=1), half.max(axis=1)
    n = int(tris.max()) + 1
    keys, side_edge = np.unique(lo * n + hi, return_inverse=True)
    return np.stack([keys // n, keys % n], axis=1), side_edge.reshape(-1, 3)


def _pcg(row, col, val, diag, rhs: np.ndarray, device, max_iterations: int, tolerance: float) -> np.ndarray:
    """Jacobi-PCG for ``(offdiag + diag) X = rhs`` on all columns, replayed as a CUDA graph in blocks."""
    n, columns = rhs.shape
    dims = (n, columns)
    row_wp = wp.array(row, dtype=wp.int32, device=device)
    col_wp = wp.array(col, dtype=wp.int32, device=device)
    val_wp = wp.array(val.astype(np.float32), dtype=float, device=device)
    diag_wp = wp.array(diag.astype(np.float32), dtype=float, device=device)
    inv_diag = wp.array((1.0 / diag).astype(np.float32), dtype=float, device=device)
    ones = wp.ones(n, dtype=float, device=device)
    x = wp.zeros(dims, dtype=float, device=device)
    r = wp.array(rhs.astype(np.float32), dtype=float, device=device)
    p = wp.zeros(dims, dtype=float, device=device)
    ap = wp.zeros(dims, dtype=float, device=device)
    rz = [wp.zeros(columns, dtype=float, device=device), wp.zeros(columns, dtype=float, device=device)]
    pap = wp.zeros(columns, dtype=float, device=device)
    rr = wp.zeros(columns, dtype=float, device=device)
    chunk = 256
    blocks = (n + chunk - 1) // chunk

    def dot(a, b, scale, out):
        out.zero_()
        wp.launch(_column_dot_kernel, dim=(blocks, columns), inputs=[a, b, scale, chunk], outputs=[out], device=device)

    zero = wp.zeros(columns, dtype=float, device=device)
    wp.launch(_pcg_direction_kernel, dim=dims, inputs=[zero, zero, inv_diag, r, p], device=device)
    dot(r, r, inv_diag, rz[0])
    dot(r, r, ones, rr)
    threshold = tolerance**2 * np.maximum(rr.numpy(), 1.0e-30)
    block = 16

    def run_block():
        for k in range(block):
            cur, new = rz[k % 2], rz[(k + 1) % 2]
            wp.launch(_spmv_kernel, dim=dims, inputs=[row_wp, col_wp, val_wp, diag_wp, p], outputs=[ap], device=device)
            dot(p, ap, ones, pap)
            wp.launch(_pcg_step_kernel, dim=dims, inputs=[cur, pap, p, ap], outputs=[x, r], device=device)
            dot(r, r, inv_diag, new)
            wp.launch(_pcg_direction_kernel, dim=dims, inputs=[new, cur, inv_diag, r, p], device=device)
        dot(r, r, ones, rr)

    graph = None
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            run_block()
        graph = capture.graph
    for _ in range(max(1, max_iterations // block)):
        if graph is not None:
            wp.capture_launch(graph)
        else:
            run_block()
        if np.all(rr.numpy() <= threshold):
            break
    return x.numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# Pre-processing: weld, largest component, manifold edges, orientation, holes
# ---------------------------------------------------------------------------


def _weld(v: np.ndarray, t: np.ndarray, tol: float):
    q = np.round(v / max(tol, 1.0e-30)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    v = v[first]
    t = inv.reshape(-1)[t]
    return v, _clean_faces(t)


def _clean_faces(t: np.ndarray) -> np.ndarray:
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
    t = t[ok]
    _, idx = np.unique(np.sort(t, axis=1), axis=0, return_index=True)
    return t[np.sort(idx)]


def _compact(v: np.ndarray, t: np.ndarray):
    used = np.zeros(len(v), dtype=bool)
    used[t.reshape(-1)] = True
    remap = np.full(len(v), -1, dtype=np.int64)
    remap[used] = np.arange(int(used.sum()))
    return v[used], remap[t], remap


def _largest_component(v: np.ndarray, t: np.ndarray):
    edges, _ = _edges(t)
    comp = _components(len(v), edges)
    area = np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
    comp_area = np.bincount(comp[t[:, 0]], weights=area, minlength=int(comp.max()) + 1)
    t = t[comp[t[:, 0]] == np.argmax(comp_area)]
    v, t, _ = _compact(v, t)
    return v, t


def _drop_nonmanifold(t: np.ndarray) -> np.ndarray:
    """Remove triangles until every edge has at most two (keeps the first ones)."""
    for _ in range(4):
        _, side = _edges(t)
        count = np.bincount(side.reshape(-1))
        if count.max() <= 2:
            break
        # Rank of each triangle among those of the edge; drop triangles ranked >= 2 on any edge.
        flat = side.reshape(-1)
        order = np.argsort(flat, kind="stable")
        start = np.zeros(len(count) + 1, dtype=np.int64)
        np.cumsum(count, out=start[1:])
        rank = np.empty(len(flat), dtype=np.int64)
        rank[order] = np.arange(len(flat)) - start[flat[order]]
        t = t[(rank.reshape(-1, 3) < 2).all(axis=1)]
    return t


def _orient(t: np.ndarray) -> np.ndarray:
    """Make the triangle winding consistent across manifold edges (BFS), if needed."""
    half = t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    key = half[:, 0] * (int(t.max()) + 1) + half[:, 1]
    if len(np.unique(key)) == len(key):
        return t
    edges, side = _edges(t)
    flat = side.reshape(-1)
    order = np.argsort(flat, kind="stable")
    count = np.bincount(flat, minlength=len(edges))
    start = np.zeros(len(edges) + 1, dtype=np.int64)
    np.cumsum(count, out=start[1:])
    tri_of = order // 3
    t = t.copy()
    seen = np.zeros(len(t), dtype=bool)
    side_l = side.tolist()
    for seed in range(len(t)):
        if seen[seed]:
            continue
        seen[seed] = True
        stack = [seed]
        while stack:
            f = stack.pop()
            for s in range(3):
                e = side_l[f][s]
                if count[e] != 2:
                    continue
                a, b = tri_of[start[e]], tri_of[start[e] + 1]
                g = b if a == f else a
                if seen[g]:
                    continue
                # f traverses (t[f][s], t[f][s+1]); g must traverse it reversed.
                u, w = t[f, s], t[f, (s + 1) % 3]
                tg = t[g]
                same = any(tg[k] == u and tg[(k + 1) % 3] == w for k in range(3))
                if same:
                    t[g] = tg[::-1]
                    side_l[g] = side_l[g][::-1][1:] + side_l[g][::-1][:1]
                seen[g] = True
                stack.append(g)
    return t


def _fill_holes(v: np.ndarray, t: np.ndarray):
    """Close each boundary loop with a fan around its centroid."""
    half = t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    n = len(v)
    key = half[:, 0] * n + half[:, 1]
    rev = half[:, 1] * n + half[:, 0]
    boundary = half[~np.isin(rev, key)]
    if len(boundary) == 0:
        return v, t
    nxt: dict[int, list[int]] = {}
    for a, b in boundary.tolist():
        nxt.setdefault(a, []).append(b)
    new_v, new_t = [], []
    for a0 in list(nxt.keys()):
        while nxt.get(a0):
            loop = [a0]
            cur = nxt[a0].pop()
            while cur != a0 and nxt.get(cur) and len(loop) < len(boundary):
                loop.append(cur)
                cur = nxt[cur].pop()
            if cur != a0 or len(loop) < 3:
                continue
            c = n + len(new_v)
            new_v.append(v[loop].mean(axis=0))
            for i in range(len(loop)):
                a, b = loop[i], loop[(i + 1) % len(loop)]
                new_t.append((b, a, c))
    if new_v:
        v = np.concatenate([v, np.asarray(new_v)])
        t = np.concatenate([t, np.asarray(new_t, dtype=np.int64)])
    return v, t


def _signed_volume(v: np.ndarray, t: np.ndarray) -> float:
    return float(np.einsum("ij,ij->i", v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])).sum() / 6.0)


# ---------------------------------------------------------------------------
# Medial points by shrinking balls
# ---------------------------------------------------------------------------


@wp.kernel
def _shrinking_ball_kernel(
    mesh: wp.uint64,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    r_init: float,
    cos_min: float,
    centers: wp.array[wp.vec3],
    radii: wp.array[float],
):
    i = wp.tid()
    p = points[i]
    n = normals[i]
    centers[i] = p
    radii[i] = 0.0
    if wp.length(n) < 0.5:
        return
    # Start from the ball on the inward chord (half its length), then shrink it.
    offset = 1.0e-5 * r_init
    hit = wp.mesh_query_ray(mesh, p - n * offset, -n, r_init)
    if not hit.result:
        return
    r = 0.5 * (hit.t + offset)
    c = p - n * r
    for _it in range(48):
        q = wp.mesh_query_point_no_sign(mesh, c, r)
        if not q.result:
            break
        x = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        if wp.length(x - c) >= r * (1.0 - 1.0e-4):
            break
        px = p - x
        denom = 2.0 * wp.dot(n, px)
        if denom <= 0.0:
            break
        r_new = wp.dot(px, px) / denom
        if r_new >= r:
            break
        c_new = p - n * r_new
        # Separation angle denoising: a touching point seen under a small angle from the center
        # is a bump of the surface near p, not the opposite side of the shape.
        if wp.dot(wp.normalize(p - c_new), wp.normalize(x - c_new)) > cos_min:
            break
        r = r_new
        c = c_new
    centers[i] = c
    radii[i] = r


def _medial_points(v: np.ndarray, t: np.ndarray, mesh: wp.Mesh, diag: float, device):
    """Medial point and ball radius per vertex: area-weighted mean over its faces' shrinking balls."""
    fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    area = np.linalg.norm(fn, axis=1)
    fn = fn / np.maximum(area, 1.0e-30)[:, None]
    centers = wp.zeros(len(t), dtype=wp.vec3, device=device)
    radii = wp.zeros(len(t), dtype=float, device=device)
    wp.launch(
        _shrinking_ball_kernel,
        dim=len(t),
        inputs=[
            mesh.id,
            wp.array(v[t].mean(axis=1).astype(np.float32), dtype=wp.vec3, device=device),
            wp.array(fn.astype(np.float32), dtype=wp.vec3, device=device),
            float(diag),
            float(np.cos(np.radians(_SEPARATION_DEG))),
        ],
        outputs=[centers, radii],
        device=device,
    )
    fc = centers.numpy().astype(np.float64)
    fr = radii.numpy().astype(np.float64)
    w = area * (fr > 0.0)
    w_sum = np.zeros(len(v))
    pole = np.zeros_like(v)
    rad = np.zeros(len(v))
    for k in range(3):
        np.add.at(w_sum, t[:, k], w)
        np.add.at(pole, t[:, k], w[:, None] * fc)
        np.add.at(rad, t[:, k], w * fr)
    ok = w_sum > 0.0
    pole[ok] /= w_sum[ok, None]
    rad[ok] /= w_sum[ok]
    pole[~ok] = v[~ok]
    return pole, rad, ok


# ---------------------------------------------------------------------------
# Remeshing
# ---------------------------------------------------------------------------


class _State:
    """Working mesh of the flow with per-vertex attributes and the correspondence to the input."""

    def __init__(self, x, t, pole, has_pole, owner):
        self.x = x
        self.t = t
        self.pole = pole
        self.has_pole = has_pole
        self.fixed = np.zeros(len(x), dtype=bool)
        self.owner = owner  # working vertex of every input vertex

    def apply_remap(self, keep_vertex: np.ndarray, remap: np.ndarray):
        """Rename vertices by ``remap`` (old -> new id) and keep only ``keep_vertex`` (old ids, in new order)."""
        self.x = self.x[keep_vertex]
        self.pole = self.pole[keep_vertex]
        self.has_pole = self.has_pole[keep_vertex]
        self.fixed = self.fixed[keep_vertex]
        self.owner = remap[self.owner]


def _adjacency(n: int, edges: np.ndarray):
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    order = np.argsort(src, kind="stable")
    row = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(src, minlength=n), out=row[1:])
    return row, dst[order]


def _collapse_short_edges(s: _State, threshold: float, max_rounds: int = 64) -> int:
    """Collapse edges shorter than ``threshold`` in independent batches, keeping the mesh manifold."""
    total = 0
    for _ in range(max_rounds):
        n = len(s.x)
        edges, side = _edges(s.t)
        tri_count = np.bincount(side.reshape(-1), minlength=len(edges))
        length = np.linalg.norm(s.x[edges[:, 0]] - s.x[edges[:, 1]], axis=1)
        cand = np.nonzero((length < threshold) & (tri_count == 2))[0]
        if len(cand) == 0:
            break
        row, col = _adjacency(n, edges)
        deg = np.diff(row)
        a, b = edges[cand, 0], edges[cand, 1]
        # Link condition: the endpoints share exactly the two opposite vertices, which keep degree > 3.
        cnt = deg[a]
        rep = np.repeat(np.arange(len(cand)), cnt)
        offs = np.arange(len(rep)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        x = col[row[a][rep] + offs]
        bb = b[rep]
        lo, hi = np.minimum(x, bb), np.maximum(x, bb)
        ekey = edges[:, 0] * n + edges[:, 1]
        qkey = lo * n + hi
        pos = np.clip(np.searchsorted(ekey, qkey), 0, len(ekey) - 1)
        common = (ekey[pos] == qkey) & (x != bb)
        n_common = np.bincount(rep[common], minlength=len(cand))
        min_deg = np.full(len(cand), 1 << 30)
        np.minimum.at(min_deg, rep[common], deg[x[common]])
        ok = (n_common == 2) & (min_deg > 3) & (deg[a] + deg[b] - 4 >= 3)
        cand = cand[ok]
        if len(cand) == 0:
            break
        # Independent set: an edge wins if it has the highest priority within the 1-rings of its endpoints.
        prio = np.empty(len(cand), dtype=np.int64)
        prio[np.argsort(length[cand], kind="stable")] = np.arange(len(cand), 0, -1)
        p1 = np.zeros(n, dtype=np.int64)
        np.maximum.at(p1, edges[cand, 0], prio)
        np.maximum.at(p1, edges[cand, 1], prio)
        p2 = p1.copy()
        np.maximum.at(p2, edges[:, 0], p1[edges[:, 1]])
        np.maximum.at(p2, edges[:, 1], p1[edges[:, 0]])
        a, b = edges[cand, 0], edges[cand, 1]
        win = prio == np.maximum(p2[a], p2[b])
        a, b = a[win], b[win]
        # Keep the fixed endpoint if there is one.
        swap = s.fixed[b] & ~s.fixed[a]
        a, b = np.where(swap, b, a), np.where(swap, a, b)
        both = s.fixed[a] == s.fixed[b]
        s.x[a] = np.where(both[:, None], 0.5 * (s.x[a] + s.x[b]), s.x[a])
        s.pole[a] = 0.5 * (s.pole[a] + s.pole[b])
        s.has_pole[a] |= s.has_pole[b]
        s.fixed[a] |= s.fixed[b]
        merge = np.arange(n)
        merge[b] = a
        t = merge[s.t]
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
        alive = np.ones(n, dtype=bool)
        alive[b] = False
        remap = np.full(n, -1, dtype=np.int64)
        remap[alive] = np.arange(int(alive.sum()))
        s.t = remap[t]
        s.apply_remap(np.nonzero(alive)[0], remap[merge])
        total += len(a)
    return total


def _split_obtuse(s: _State, max_angle_deg: float = 110.0) -> int:
    """Split the edge opposite to each angle above ``max_angle_deg`` at the projection of its vertex."""
    t, x = s.t, s.x
    edges, side = _edges(t)
    tri_count = np.bincount(side.reshape(-1), minlength=len(edges))
    p = x[t]  # [m, 3, 3]
    cos = np.empty((len(t), 3))
    for k in range(3):
        u = p[:, (k + 1) % 3] - p[:, k]
        w = p[:, (k + 2) % 3] - p[:, k]
        cos[:, k] = np.einsum("ij,ij->i", u, w) / np.maximum(
            np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1), 1.0e-30
        )
    corner = np.argmin(cos, axis=1)
    bad = cos[np.arange(len(t)), corner] < np.cos(np.radians(max_angle_deg))
    # Side opposite corner k is side (k + 1) % 3 ((0,1)->2 opposite, (1,2)->0, (2,0)->1).
    opp_side = (corner + 1) % 3
    tri_idx = np.nonzero(bad)[0]
    e = side[tri_idx, opp_side[tri_idx]]
    sel = tri_count[e] == 2
    tri_idx, e = tri_idx[sel], e[sel]
    if len(e) == 0:
        return 0
    # One split per triangle: edge priority = obtuseness; an edge wins if it is the best on both its triangles.
    prio_e = np.full(len(edges), -np.inf)
    np.maximum.at(prio_e, e, -cos[tri_idx, corner[tri_idx]])
    tri_best = prio_e[side].max(axis=1)
    cand = np.unique(e)
    flat = side.reshape(-1)
    owner_tri = np.repeat(np.arange(len(t)), 3)
    # For each candidate edge, require it to be the max on all its triangles.
    is_best = prio_e[flat] >= tri_best[owner_tri]
    worst = np.ones(len(edges), dtype=bool)
    np.logical_and.at(worst, flat, is_best)
    # Ties: keep only one edge per triangle.
    cand = cand[worst[cand]]
    chosen = np.zeros(len(edges), dtype=bool)
    chosen[cand] = True
    per_tri = chosen[side].sum(axis=1)
    if (per_tri > 1).any():
        for f in np.nonzero(per_tri > 1)[0]:
            ks = [k for k in range(3) if chosen[side[f, k]]]
            for k in ks[1:]:
                chosen[side[f, k]] = False
        cand = np.nonzero(chosen)[0]
    if len(cand) == 0:
        return 0
    # Split point: projection of the obtuse vertex of the more obtuse triangle onto the edge.
    best_tri = np.full(len(edges), -1)
    best_val = np.full(len(edges), np.inf)
    for f, ee in zip(tri_idx, e, strict=True):
        if cos[f, corner[f]] < best_val[ee]:
            best_val[ee], best_tri[ee] = cos[f, corner[f]], f
    n = len(x)
    ea, eb = edges[cand, 0], edges[cand, 1]
    o = x[t[best_tri[cand], corner[best_tri[cand]]]]
    d = x[eb] - x[ea]
    tt = np.clip(np.einsum("ij,ij->i", o - x[ea], d) / np.maximum(np.einsum("ij,ij->i", d, d), 1.0e-30), 0.1, 0.9)
    new_x = x[ea] + tt[:, None] * d
    new_pole = s.pole[ea] + tt[:, None] * (s.pole[eb] - s.pole[ea])
    mid = np.full(len(edges), -1, dtype=np.int64)
    mid[cand] = n + np.arange(len(cand))
    # Rebuild the triangles that have a chosen side.
    has = chosen[side]
    keep_t = t[~has.any(axis=1)]
    new_t = []
    for k in range(3):
        f = np.nonzero(has[:, k])[0]
        if len(f) == 0:
            continue
        a_, b_, c_ = t[f, k], t[f, (k + 1) % 3], t[f, (k + 2) % 3]
        m = mid[side[f, k]]
        new_t.append(np.stack([a_, m, c_], axis=1))
        new_t.append(np.stack([m, b_, c_], axis=1))
    s.t = np.concatenate([keep_t, *new_t])
    s.x = np.concatenate([x, new_x])
    s.pole = np.concatenate([s.pole, new_pole])
    s.has_pole = np.concatenate([s.has_pole, s.has_pole[ea] & s.has_pole[eb]])
    s.fixed = np.concatenate([s.fixed, np.zeros(len(cand), dtype=bool)])
    return len(cand)


def _detect_degeneracies(s: _State, radius: float) -> int:
    """Fix vertices whose neighborhood within ``radius`` (through the mesh) is not a disk."""
    n = len(s.x)
    edges, _ = _edges(s.t)
    length = np.linalg.norm(s.x[edges[:, 0]] - s.x[edges[:, 1]], axis=1)
    short = length < radius
    roots = np.unique(edges[short].reshape(-1))
    roots = roots[~s.fixed[roots]]
    if len(roots) == 0:
        return 0
    row, col = _adjacency(n, edges)
    vt_row, vt = _adjacency_faces(n, s.t)
    row_l, col_l, vtr_l, vt_l = row.tolist(), col.tolist(), vt_row.tolist(), vt.tolist()
    t_l = s.t.tolist()
    x = s.x
    newly = []
    r2 = radius * radius
    for root in roots.tolist():
        disk = {root}
        queue = [root]
        xr = x[root]
        while queue:
            u = queue.pop()
            for w in col_l[row_l[u] : row_l[u + 1]]:
                if w not in disk:
                    d = x[w] - xr
                    if d @ d < r2:
                        disk.add(w)
                        queue.append(w)
        if len(disk) < 3:
            continue
        e_count = 0
        faces = set()
        for u in disk:
            for w in col_l[row_l[u] : row_l[u + 1]]:
                if w > u and w in disk:
                    e_count += 1
            for f in vt_l[vtr_l[u] : vtr_l[u + 1]]:
                a, b, c = t_l[f]
                if a in disk and b in disk and c in disk:
                    faces.add(f)
        if len(disk) - e_count + len(faces) != 1:
            newly.append(root)
    s.fixed[newly] = True
    return len(newly)


def _adjacency_faces(n: int, t: np.ndarray):
    src = t.reshape(-1)
    order = np.argsort(src, kind="stable")
    row = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(src, minlength=n), out=row[1:])
    return row, order // 3


# ---------------------------------------------------------------------------
# Contraction
# ---------------------------------------------------------------------------


def _cotan_weights(x: np.ndarray, t: np.ndarray, edges: np.ndarray, side: np.ndarray, max_weight: float):
    w = np.zeros(len(edges))
    p = x[t]
    for k in range(3):
        u = p[:, (k + 1) % 3] - p[:, k]
        v = p[:, (k + 2) % 3] - p[:, k]
        cot = np.einsum("ij,ij->i", u, v) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1.0e-30)
        # Corner k is opposite side (k + 1) % 3.
        np.add.at(w, side[:, (k + 1) % 3], 0.5 * cot)
    return np.clip(w, 0.0, max_weight)


def _laplacian_squared(n: int, edges: np.ndarray, w: np.ndarray):
    """COO entries (rows, cols, vals) of L @ L for the symmetric Laplacian with edge weights ``w``."""
    diag = -(np.bincount(edges[:, 0], weights=w, minlength=n) + np.bincount(edges[:, 1], weights=w, minlength=n))
    r = np.concatenate([edges[:, 0], edges[:, 1], np.arange(n)])
    c = np.concatenate([edges[:, 1], edges[:, 0], np.arange(n)])
    val = np.concatenate([w, w, diag])
    order = np.argsort(r, kind="stable")
    r, c, val = r[order], c[order], val[order]
    cnt = np.bincount(r, minlength=n)
    start = np.cumsum(cnt) - cnt
    # All pairs of entries within the same row k: (L^2)_{ij} += L_{ki} L_{kj} (L symmetric).
    d = cnt[r]
    rep = np.repeat(np.arange(len(r)), d)
    offs = np.arange(len(rep)) - np.repeat(np.cumsum(d) - d, d)
    partner = start[r[rep]] + offs
    keys = c[rep] * n + c[partner]
    vals = val[rep] * val[partner]
    uk, inv = np.unique(keys, return_inverse=True)
    return uk // n, uk % n, np.bincount(inv, weights=vals)


def _contract(s: _State, w_h: float, w_m: float, max_weight: float, device):
    n = len(s.x)
    edges, side = _edges(s.t)
    w = _cotan_weights(s.x, s.t, edges, side, max_weight)
    if _FORMULATION == "ls":
        rr, cc, vv = _laplacian_squared(n, edges, w)
    else:
        wsum = np.bincount(edges[:, 0], weights=w, minlength=n) + np.bincount(edges[:, 1], weights=w, minlength=n)
        rr = np.concatenate([edges[:, 0], edges[:, 1], np.arange(n)])
        cc = np.concatenate([edges[:, 1], edges[:, 0], np.arange(n)])
        vv = _LAMBDA * np.concatenate([-w, -w, wsum])
    wh = np.where(s.fixed, 0.0, w_h * w_h)
    wm = np.where(s.fixed | ~s.has_pole, 0.0, w_m * w_m)
    on_diag = rr == cc
    diag = np.bincount(rr[on_diag], weights=vv[on_diag], minlength=n) + wh + wm
    rhs = wh[:, None] * s.x + wm[:, None] * s.pole
    mx = diag[:, None] * s.x
    off = ~on_diag
    for k in range(3):
        mx[:, k] += np.bincount(rr[off], weights=vv[off] * s.x[cc[off], k], minlength=n)
    res = rhs - mx
    free = ~s.fixed
    if not free.any():
        return
    idx = np.full(n, -1, dtype=np.int64)
    idx[free] = np.arange(int(free.sum()))
    keep = off & free[rr] & free[cc]
    r2, c2, v2 = idx[rr[keep]], idx[cc[keep]], vv[keep]
    order = np.lexsort((c2, r2))
    r2, c2, v2 = r2[order], c2[order], v2[order]
    nf = int(free.sum())
    row = np.zeros(nf + 1, dtype=np.int32)
    np.cumsum(np.bincount(r2, minlength=nf), out=row[1:])
    # Scale to unit diagonal range for float32 PCG.
    scale = float(np.abs(res[free]).max())
    if scale <= 0.0:
        return
    if _SOLVER == "dense":
        a = np.zeros((nf, nf))
        a[r2, c2] = v2
        a[np.arange(nf), np.arange(nf)] = diag[free]
        s.x[free] += np.linalg.solve(a, res[free])
        return
    dx = _pcg(
        row, c2.astype(np.int32), v2, diag[free], res[free] / scale, device, max_iterations=3000, tolerance=_CG_TOL
    )
    s.x[free] += dx * scale


def _area(x: np.ndarray, t: np.ndarray) -> float:
    return 0.5 * float(np.linalg.norm(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), axis=1).sum())


# ---------------------------------------------------------------------------
# Contracted mesh to curve skeleton
# ---------------------------------------------------------------------------


def _collapse_to_graph(x: np.ndarray, t: np.ndarray, owner: np.ndarray):
    """Collapse the shortest edges with incident triangles until none are left (CGAL's conversion).

    Returns node positions, node edges and, per input vertex, its node.
    """
    n = len(x)
    x = x.copy()
    adj: list[set[int]] = [set() for _ in range(n)]
    vtri: list[set[int]] = [set() for _ in range(n)]
    tris = [list(f) for f in t.tolist()]
    for f, (a, b, c) in enumerate(tris):
        for u, w in ((a, b), (b, c), (c, a)):
            adj[u].add(w)
            adj[w].add(u)
        vtri[a].add(f)
        vtri[b].add(f)
        vtri[c].add(f)
    alive = np.ones(n, dtype=bool)
    merged = np.arange(n)
    heap = []
    for a in range(n):
        for b in adj[a]:
            if a < b:
                heap.append((float(np.linalg.norm(x[a] - x[b])), a, b))
    heapq.heapify(heap)
    weight = np.bincount(owner, minlength=n).astype(np.float64) + 1.0e-3
    while heap:
        _, a, b = heapq.heappop(heap)
        if not (alive[a] and alive[b]) or b not in adj[a]:
            continue
        shared = vtri[a] & vtri[b]
        if not shared:
            continue
        x[a] = (weight[a] * x[a] + weight[b] * x[b]) / (weight[a] + weight[b])
        weight[a] += weight[b]
        for f in shared:
            for u in tris[f]:
                vtri[u].discard(f)
            tris[f] = None
        for f in vtri[b]:
            tris[f] = [a if u == b else u for u in tris[f]]
            vtri[a].add(f)
        vtri[b].clear()
        for u in adj[b]:
            adj[u].discard(b)
            if u != a:
                adj[u].add(a)
                adj[a].add(u)
        adj[b].clear()
        alive[b] = False
        merged[b] = a
        for u in adj[a]:
            heapq.heappush(heap, (float(np.linalg.norm(x[a] - x[u])), min(a, u), max(a, u)))
    # Resolve merge chains.
    while True:
        nxt = merged[merged]
        if np.array_equal(nxt, merged):
            break
        merged = nxt
    nodes = np.nonzero(alive)[0]
    remap = np.full(n, -1, dtype=np.int64)
    remap[nodes] = np.arange(len(nodes))
    pairs = np.asarray([(remap[a], remap[b]) for a in nodes for b in adj[a] if a < b], dtype=np.int64).reshape(-1, 2)
    return x[nodes], pairs, remap[merged[owner]]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def compute_mesh_skeleton_mcf(
    vertices,
    indices,
    *,
    target_vertices: int = 4000,
    min_edge_length: float = 0.004,
    omega_h: float = 0.1,
    omega_m: float = 0.2,
    max_iterations: int = 100,
    area_variation: float = 1.0e-4,
    max_weight: float = 100.0,
    prune_length: float = 0.05,
    prune_ratio: float = 1.0,
    joint_spacing: float = 4.0,
    simplify_tolerance: float = 0.5,
    device=None,
    return_debug: bool = False,
):
    """Extract an animation skeleton with mean curvature skeletons [Tagliasacchi et al. 2012].

    Args:
        vertices: Mesh vertex positions [m], shape [vertex_count, 3].
        indices: Triangle vertex indices, shape [triangle_count, 3] or flat.
        target_vertices: The surface is remeshed to about this many vertices before the flow.
        min_edge_length: Edges shorter than this fraction of the bounding-box diagonal are
            collapsed during the flow; also the radius of the degeneracy test.
        omega_h: Weight of the positional constraint (velocity of the flow).
        omega_m: Weight of the attraction to the medial points.
        max_iterations: Maximum number of flow iterations.
        area_variation: The flow stops when the area changes by less than this fraction of
            the initial area between iterations.
        prune_length, prune_ratio, joint_spacing, simplify_tolerance: As in
            :func:`compute_mesh_skeleton`.
        device: Warp device.
        return_debug: Also return a dict of intermediate results.

    Returns:
        The extracted skeleton (and the debug dict if requested).
    """
    device = wp.get_device(device)
    timings = {}
    t0 = time.perf_counter()
    v, t = _as_mesh(vertices, indices)
    diag0 = float(np.linalg.norm(np.ptp(v, axis=0)))
    v, t = _weld(v, t, 1.0e-6 * diag0)
    v, t = _largest_component(v, t)
    t = _drop_nonmanifold(t)
    v, t, _ = _compact(v, t)
    t = _orient(t)
    v, t = _fill_holes(v, t)
    if _signed_volume(v, t) < 0.0:
        t = t[:, ::-1].copy()
    diag = float(np.linalg.norm(np.ptp(v, axis=0)))
    area = _area(v, t)
    # Remesh to about target_vertices: refine coarse meshes, then collapse short edges.
    edge_target = np.sqrt(area / (0.866 * target_vertices))
    v, t = _refine(v, t, 1.5 * edge_target)
    timings["preprocess"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    mesh = wp.Mesh(
        points=wp.array(v.astype(np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(t.reshape(-1).astype(np.int32), dtype=wp.int32, device=device),
    )
    pole_in, _ball_in, has_in = _medial_points(v, t, mesh, diag, device)
    timings["medial"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    s = _State(v.copy(), t.copy(), pole_in.copy(), has_in.copy(), np.arange(len(v)))
    _collapse_short_edges(s, 0.75 * edge_target)
    # Medial point of a working vertex: mean over the input vertices it absorbed.
    cnt = np.bincount(s.owner, weights=has_in.astype(float), minlength=len(s.x))
    acc = np.stack([np.bincount(s.owner, weights=pole_in[:, k] * has_in, minlength=len(s.x)) for k in range(3)], 1)
    s.has_pole = cnt > 0
    s.pole[s.has_pole] = acc[s.has_pole] / cnt[s.has_pole, None]
    timings["decimate"] = time.perf_counter() - t0
    n_start = len(s.x)

    t0 = time.perf_counter()
    area0 = _area(s.x, s.t)
    prev = area0
    min_edge = min_edge_length * diag
    it = 0
    for it in range(1, max_iterations + 1):
        _contract(s, omega_h, omega_m, max_weight, device)
        _collapse_short_edges(s, min_edge)
        _split_obtuse(s)
        _detect_degeneracies(s, min_edge)
        a = _area(s.x, s.t)
        logger.debug("MCF iteration %d: %d vertices, %d fixed, area %.4g", it, len(s.x), int(s.fixed.sum()), a / area0)
        if abs(prev - a) < area_variation * area0:
            break
        prev = a
    timings["flow"] = time.perf_counter() - t0
    logger.debug("MCF: %d iterations, %d -> %d vertices", it, n_start, len(s.x))

    t0 = time.perf_counter()
    gx, pairs, node_of = _collapse_to_graph(s.x, s.t, s.owner)
    # Recenter nodes at the mean medial point of the input vertices they absorbed.
    m = len(gx)
    w = has_in.astype(float)
    cnt = np.bincount(node_of, weights=w, minlength=m)
    pos = gx.copy()
    has = cnt > 0
    if _RECENTER:
        for k in range(3):
            pos[has, k] = np.bincount(node_of, weights=w * pole_in[:, k], minlength=m)[has] / cnt[has]
    # Smooth chains (degree-2 nodes) of the graph to remove the noise of the medial points.
    deg = np.bincount(pairs.reshape(-1), minlength=m)
    inner = deg == 2
    for _ in range(_SMOOTH):
        acc = np.zeros_like(pos)
        np.add.at(acc, pairs[:, 0], pos[pairs[:, 1]])
        np.add.at(acc, pairs[:, 1], pos[pairs[:, 0]])
        pos[inner] = 0.5 * pos[inner] + 0.25 * acc[inner]
    # Radius: distance to the surface (radius of the inscribed ball).
    rad = _surface_distance(mesh, pos, 2.0 * diag, device)
    timings["graph"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    crosses = _segment_crossing_test(mesh, 1.0e-3 * diag, device)
    joint_pos, joint_parent, joint_rad = _graph_to_skeleton(
        pos,
        rad,
        pairs,
        prune_length=prune_length * diag,
        prune_ratio=prune_ratio,
        joint_spacing=joint_spacing,
        simplify_tolerance=simplify_tolerance,
        min_bone_length=prune_length * diag,
        segments_cross=crosses,
    )
    joint_pos, joint_parent, joint_rad = _fix_crossing_bones(joint_pos, joint_parent, joint_rad, crosses)
    skeleton = _merge_short_bones(joint_pos, joint_parent, joint_rad, crosses)
    timings["joints"] = time.perf_counter() - t0
    if return_debug:
        return skeleton, {
            "iterations": it,
            "work_vertices": n_start,
            "final_vertices": len(s.x),
            "contracted": (s.x, s.t, s.fixed),
            "graph": (gx, pos, pairs),
            "timings": timings,
        }
    return skeleton
