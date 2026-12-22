# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Automatic skeleton extraction and skinning weights for triangle meshes.

Both steps work on the surface only; no voxelization or tetrahedral mesh is
needed, and the mesh does not have to be watertight or manifold.

The skeleton is the Reeb graph of the average geodesic distance [Hilaga et
al. 2001], which is low in the middle of the shape and grows toward its
extremities, independent of the pose. The contour loops of its level sets and
the surface regions between them become graph nodes, placed inside the shape
at the mean midpoint of the chords along the inward surface normals. Limbs are
routed into wide junction regions along geodesic rings, and the graph is
reduced to a tree of joints whose bones all stay inside the mesh.

The skinning weights are computed by heat diffusion from the bones [Baran and
Popovic 2007]: each vertex is heated by its closest bone that it can see
through the interior, and the heat is diffused over the surface with the
cotangent Laplacian. The resulting weights are non-negative, smooth and sum to
one.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass

import numpy as np
import warp as wp

logger = logging.getLogger(__name__)


@dataclass
class MeshSkeleton:
    """A tree of joints embedded in a mesh, used to deform it.

    Joints are stored so that every parent precedes its children. The rest
    frame of each joint has its origin at :attr:`joint_positions` and the world
    orientation (identity rotation). Each non-root joint ``j`` defines a bone
    from ``joint_positions[joint_parents[j]]`` to ``joint_positions[j]``; the
    bone moves with its parent joint.

    .. experimental::
    """

    joint_positions: np.ndarray
    """Rest positions of the joints in the mesh frame [m], shape [joint_count, 3]."""
    joint_parents: np.ndarray
    """Parent joint index per joint, ``-1`` for the root, shape [joint_count]."""
    joint_radii: np.ndarray
    """Mean distance from each joint to the surrounding surface [m], shape [joint_count]."""
    joint_names: list[str] | None = None
    """Optional joint names, for example from a template fit; ``None`` for a purely geometric skeleton."""

    @property
    def joint_count(self) -> int:
        """Number of joints."""
        return len(self.joint_parents)

    def bone_segments(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the bone segments, one per non-root joint.

        Returns:
            Start points (parent joints) and end points (child joints) [m],
            each of shape [joint_count - 1, 3].
        """
        child = np.nonzero(self.joint_parents >= 0)[0]
        return self.joint_positions[self.joint_parents[child]], self.joint_positions[child]


# ---------------------------------------------------------------------------
# Mesh helpers
# ---------------------------------------------------------------------------


def _as_mesh(vertices, indices) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if len(t) == 0:
        raise ValueError("The mesh has no triangles.")
    if t.min() < 0 or t.max() >= len(v):
        raise ValueError("Triangle indices are out of range.")
    return v, t


def _refine(v: np.ndarray, tris: np.ndarray, max_edge: float, max_triangles: int = 200_000):
    """Split every triangle into four at its edge midpoints until most edges are at most ``max_edge`` long.

    Low-poly meshes have too few edges for accurate geodesics, contours and
    diffusion. A few long edges (slivers, hole fills) do not trigger a
    refinement: the 90th percentile of the edge lengths is tested. The
    original vertices keep their indices.
    """
    while len(tris) * 4 <= max_triangles:
        edges, side_edge = _edges(tris)
        if np.percentile(np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1), 90.0) <= max_edge:
            break
        mid = len(v) + side_edge  # midpoint vertex of each triangle side
        v = np.concatenate([v, 0.5 * (v[edges[:, 0]] + v[edges[:, 1]])])
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        ab, bc, ca = mid[:, 0], mid[:, 1], mid[:, 2]
        tris = np.concatenate([np.stack(t, axis=1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return v, tris


def _enclosed_volume(v: np.ndarray, tris: np.ndarray) -> float:
    """Absolute signed volume enclosed by the triangles [m^3]; near zero for flat or sheet-like meshes."""
    p = v[tris]
    return abs(float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum()) / 6.0)


def _components(n: int, pairs: np.ndarray) -> np.ndarray:
    """Connected-component ids in ``[0, count)`` of ``n`` items joined by ``pairs``."""
    lab = np.arange(n)
    if len(pairs):
        a, b = pairs[:, 0], pairs[:, 1]
        while True:
            m = np.minimum(lab[a], lab[b])
            new = lab.copy()
            np.minimum.at(new, a, m)
            np.minimum.at(new, b, m)
            while True:
                jumped = new[new]
                if np.array_equal(jumped, new):
                    break
                new = jumped
            if np.array_equal(new, lab):
                break
            lab = new
    return np.unique(lab, return_inverse=True)[1]


def _edges(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique undirected edges and, per triangle side, the index of its edge."""
    half = np.sort(tris[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    edges, side_edge = np.unique(half, axis=0, return_inverse=True)
    return edges, side_edge.reshape(-1, 3)


@wp.kernel
def _relax_kernel(
    row: wp.array[wp.int32],
    col: wp.array[wp.int32],
    length: wp.array[float],
    active: wp.array2d[wp.uint8],
    dist: wp.array2d[float],
    changed: wp.array[wp.int32],
):
    s, v = wp.tid()
    if active[s, v] == wp.uint8(0):
        return
    d = dist[s, v]
    best = d
    for e in range(row[v], row[v + 1]):
        cand = dist[s, col[e]] + length[e]
        if cand < best:
            best = cand
    if best < d * (1.0 - 1.0e-6):
        dist[s, v] = best
        changed[0] = 1


@wp.kernel
def _interior_point_kernel(
    mesh: wp.uint64,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    offset: float,
    max_length: float,
    min_clearance: float,
    centers: wp.array[wp.vec3],
    radii: wp.array[float],
):
    """Midpoint and half length of the chord along the inward normal of a surface point.

    Near a tip the chord runs along the limb instead of across it; its
    midpoint is then much closer to the surface than its half length. Such
    chords, and points without a chord, get radius 0 and are not used.
    """
    v = wp.tid()
    n = normals[v]
    p = points[v]
    centers[v] = p
    radii[v] = 0.0
    if wp.length(n) < 0.5:
        return
    q = wp.mesh_query_ray(mesh, p - n * offset, -n, max_length)
    if not q.result:
        return
    r = 0.5 * (q.t + offset)
    mid = p - n * r
    near = wp.mesh_query_point_no_sign(mesh, mid, r)
    if near.result:
        if wp.length(wp.mesh_eval_position(mesh, near.face, near.u, near.v) - mid) < min_clearance * r:
            return
    centers[v] = mid
    radii[v] = r


@wp.kernel
def _surface_distance_kernel(mesh: wp.uint64, points: wp.array[wp.vec3], max_dist: float, out: wp.array[float]):
    i = wp.tid()
    q = wp.mesh_query_point_no_sign(mesh, points[i], max_dist)
    out[i] = max_dist
    if q.result:
        out[i] = wp.length(wp.mesh_eval_position(mesh, q.face, q.u, q.v) - points[i])


def _surface_distance(mesh: wp.Mesh, points: np.ndarray, max_dist: float, device) -> np.ndarray:
    """Unsigned distance from each point to the mesh surface [m]."""
    out = wp.zeros(len(points), dtype=float, device=device)
    wp.launch(
        _surface_distance_kernel,
        dim=len(points),
        inputs=[mesh.id, wp.array(np.asarray(points, dtype=np.float32), dtype=wp.vec3, device=device), max_dist],
        outputs=[out],
        device=device,
    )
    return out.numpy().astype(np.float64)


def _csr(n: int, edges: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    val = np.concatenate([values, values])
    order = np.argsort(src, kind="stable")
    row = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(np.bincount(src, minlength=n), out=row[1:])
    return row, dst[order].astype(np.int32), val[order]


def _edge_geodesic(
    n: int, edges: np.ndarray, lengths: np.ndarray, sources: np.ndarray, device, active: np.ndarray | None = None
) -> np.ndarray:
    """Shortest-path distances along mesh edges, shape [row_count, n].

    ``sources`` is either a vertex index per row or a boolean source mask of
    shape [row_count, n]. Paths of a row only pass through its ``active``
    vertices (all by default). Computed by parallel Bellman-Ford relaxation;
    unreachable vertices get ``inf``.
    """
    row, col, val = _csr(n, edges, lengths)
    sources = np.asarray(sources)
    if sources.ndim == 2:
        dist_np = np.where(sources, 0.0, np.inf).astype(np.float32)
    else:
        sources = np.atleast_1d(sources.astype(np.int64))
        dist_np = np.full((len(sources), n), np.inf, dtype=np.float32)
        dist_np[np.arange(len(sources)), sources] = 0.0
    if active is None:
        active = np.ones(dist_np.shape, dtype=np.uint8)
    active_wp = wp.array(np.asarray(active, dtype=np.uint8), dtype=wp.uint8, device=device)
    row_wp = wp.array(row, dtype=wp.int32, device=device)
    col_wp = wp.array(col, dtype=wp.int32, device=device)
    len_wp = wp.array(val.astype(np.float32), dtype=float, device=device)
    dist = wp.array(dist_np, dtype=float, device=device)
    changed = wp.zeros(1, dtype=wp.int32, device=device)
    for _ in range(n):
        changed.zero_()
        for _ in range(16):
            wp.launch(
                _relax_kernel, dim=dist.shape, inputs=[row_wp, col_wp, len_wp, active_wp, dist, changed], device=device
            )
        if changed.numpy()[0] == 0:
            break
    return dist.numpy().astype(np.float64)


def _interior_points(mesh: wp.Mesh, v: np.ndarray, normals: np.ndarray, offset: float, max_length: float, device):
    """Interior points and half-thicknesses at surface points; radius 0 where none is reliable."""
    centers = wp.zeros(len(v), dtype=wp.vec3, device=device)
    radii = wp.zeros(len(v), dtype=float, device=device)
    wp.launch(
        _interior_point_kernel,
        dim=len(v),
        inputs=[
            mesh.id,
            wp.array(v.astype(np.float32), dtype=wp.vec3, device=device),
            wp.array(normals.astype(np.float32), dtype=wp.vec3, device=device),
            offset,
            max_length,
            0.15,
        ],
        outputs=[centers, radii],
        device=device,
    )
    return centers.numpy().astype(np.float64), radii.numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# Skeleton extraction
# ---------------------------------------------------------------------------


def _reeb_graph(v: np.ndarray, tris: np.ndarray, level: np.ndarray, centers: np.ndarray, radii: np.ndarray):
    """Discrete Reeb graph of a piecewise-linear function given in level units.

    Contour loops at integer levels and the surface regions between them are
    the graph nodes; a loop is connected to the regions directly below and
    above it. Nodes are placed at the mean of the per-vertex interior points
    ``centers`` over their contour or region, weighted by length or area, so
    that they lie inside the shape; ``radii`` give the local half-thickness.

    Returns:
        Node positions, node radii, node index pairs of the graph edges, and
        the triangles of every loop and region piece.
    """
    m = len(tris)
    edges, side_edge = _edges(tris)
    fl = np.floor(level)
    e_lo = np.minimum(fl[edges[:, 0]], fl[edges[:, 1]]).astype(np.int64)
    e_hi = np.maximum(fl[edges[:, 0]], fl[edges[:, 1]]).astype(np.int64)
    t_lo = fl[tris].min(axis=1).astype(np.int64)
    t_hi = fl[tris].max(axis=1).astype(np.int64)

    # Region pieces (t, band) for band in [t_lo, t_hi]; loop pieces (t, k) for k in (t_lo, t_hi].
    reg_count = t_hi - t_lo + 1
    reg_off = np.concatenate([[0], np.cumsum(reg_count)])
    loop_count = t_hi - t_lo
    loop_off = np.concatenate([[0], np.cumsum(loop_count)])

    # Triangles sharing an edge (non-manifold edges join all their triangles to the first).
    tri_of_side = np.repeat(np.arange(m), 3)
    side_flat = side_edge.reshape(-1)
    order = np.argsort(side_flat, kind="stable")
    se, st = side_flat[order], tri_of_side[order]
    first = np.ones(len(se), dtype=bool)
    first[1:] = se[1:] != se[:-1]
    first_tri = st[np.maximum.accumulate(np.where(first, np.arange(len(se)), 0))]
    shared = ~first
    pe, pa, pb = se[shared], first_tri[shared], st[shared]

    def _piece_pairs(lo_k, cnt, base, off, t_low):
        rep = np.repeat(np.arange(len(cnt)), cnt)
        k = lo_k[rep] + (np.arange(rep.size) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        a = off[pa[rep]] + (k - t_low[pa[rep]])
        b = off[pb[rep]] + (k - t_low[pb[rep]])
        return np.stack([a, b], axis=1) + base

    reg_pairs = _piece_pairs(e_lo[pe], e_hi[pe] - e_lo[pe] + 1, 0, reg_off, t_lo)
    loop_pairs = _piece_pairs(e_lo[pe] + 1, e_hi[pe] - e_lo[pe], 0, loop_off, t_lo + 1)
    reg_comp = _components(int(reg_off[-1]), reg_pairs)
    loop_comp = _components(int(loop_off[-1]), loop_pairs)
    region_count = int(reg_comp.max()) + 1 if len(reg_comp) else 0
    loop_total = int(loop_comp.max()) + 1 if len(loop_comp) else 0

    # Contour segment of every loop piece, with interpolated interior centers and radii.
    lp_tri = np.repeat(np.arange(m), loop_count)
    lp_k = t_lo[lp_tri] + 1 + (np.arange(lp_tri.size) - np.repeat(loop_off[:-1], loop_count))
    srt = np.argsort(level[tris], axis=1)
    tv = np.take_along_axis(tris, srt, axis=1)[lp_tri]
    lv = level[tv]
    attr = np.concatenate([v, centers, radii[:, None]], axis=1)[tv]

    def _cross(i, j):
        t = (lp_k - lv[:, i]) / np.maximum(lv[:, j] - lv[:, i], 1.0e-12)
        return attr[:, i] + np.clip(t, 0.0, 1.0)[:, None] * (attr[:, j] - attr[:, i])

    a_long = _cross(0, 2)
    a_short = np.where((lp_k <= lv[:, 1])[:, None], _cross(0, 1), _cross(1, 2))
    seg_len = np.linalg.norm(a_short[:, :3] - a_long[:, :3], axis=1)
    seg_attr = 0.5 * (a_short + a_long)
    loop_pos, loop_rad = _weighted_centers(loop_comp, loop_total, seg_len, seg_attr)

    # Loop-region adjacency: loop piece (t, k) touches region pieces (t, k - 1) and (t, k).
    lp_reg_below = reg_comp[reg_off[lp_tri] + (lp_k - 1 - t_lo[lp_tri])]
    lp_reg_above = reg_comp[reg_off[lp_tri] + (lp_k - t_lo[lp_tri])]
    adj = np.unique(
        np.concatenate([np.stack([loop_comp, lp_reg_below], 1), np.stack([loop_comp, lp_reg_above], 1)]),
        axis=0,
    )

    # Region nodes: area-weighted interior centers of their triangles (a triangle is split evenly
    # among the bands it spans).
    rp_tri = np.repeat(np.arange(m), reg_count)
    area = 0.5 * np.linalg.norm(np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]]), axis=1)
    tri_attr = np.concatenate([v, centers, radii[:, None]], axis=1)[tris].mean(axis=1)
    reg_pos, reg_rad = _weighted_centers(reg_comp, region_count, area[rp_tri] / reg_count[rp_tri], tri_attr[rp_tri])
    # At a tip the chords run along the limb; place end caps at the centroid of their surface patch,
    # which lies just inside the tip, with the thickness of their loop.
    deg = np.bincount(adj[:, 1], minlength=region_count)
    cap = np.nonzero(deg == 1)[0]
    cap_loop = np.zeros(region_count, dtype=np.int64)
    cap_loop[adj[:, 1]] = adj[:, 0]
    w_cap = area[rp_tri] / reg_count[rp_tri]
    surf_sum = np.bincount(reg_comp, weights=w_cap, minlength=region_count) + 1.0e-30
    surf = np.stack(
        [np.bincount(reg_comp, weights=w_cap * tri_attr[rp_tri, a], minlength=region_count) for a in range(3)], 1
    )
    reg_pos[cap] = surf[cap] / surf_sum[cap, None]
    reg_rad[cap] = loop_rad[cap_loop[cap]]

    pos = np.concatenate([loop_pos, reg_pos])
    rad = np.concatenate([loop_rad, reg_rad])
    pairs = np.stack([adj[:, 0], adj[:, 1] + loop_total], axis=1)
    pieces = {
        "region_of_piece": reg_comp,
        "region_piece_tri": rp_tri,
        "loop_of_piece": loop_comp,
        "loop_piece_tri": lp_tri,
        "loop_total": loop_total,
        "region_degree": deg,
    }
    return pos, rad, pairs, pieces


def _route_junctions(
    v: np.ndarray,
    tris: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    pos: np.ndarray,
    rad: np.ndarray,
    pairs: np.ndarray,
    pieces: dict,
    segments_cross,
    device,
):
    """Replace edges between contour loops and wide regions by interior paths.

    A junction region (three or more loops) is one node at its centroid, but it
    can extend far down its limbs: the torso band of a quadruped can hold the
    upper legs. A straight bone from the loop to the centroid then cuts through
    the outside. Instead, the region is cut into geodesic rings around the loop,
    and each ring contributes a node at the mean interior point of its vertices,
    which runs up the limb and turns into the body at the hip or shoulder. The
    path ends where it stops approaching the junction node. The same is done
    for any loop whose straight edge to its region leaves the mesh.
    """
    loop_total = pieces["loop_total"]
    region_of_edge = pairs[:, 1] - loop_total
    far = np.linalg.norm(pos[pairs[:, 0]] - pos[pairs[:, 1]], axis=1) > 2.0 * rad[pairs[:, 0]]
    route_mask = (pieces["region_degree"][region_of_edge] >= 3) & far
    route_mask |= segments_cross(pos[pairs[:, 0]], pos[pairs[:, 1]])
    route = np.nonzero(route_mask)[0]
    if len(route) == 0:
        return pos, rad, pairs
    junction = np.unique(region_of_edge[route])
    is_junction = np.zeros(len(pieces["region_degree"]), dtype=bool)
    is_junction[junction] = True
    n = len(v)
    reg_tri_of = pieces["region_of_piece"]
    loop_tri_of = pieces["loop_of_piece"]
    region_verts: dict[int, np.ndarray] = {}
    for r in junction:
        region_verts[int(r)] = np.zeros(n, dtype=bool)
    sel = is_junction[reg_tri_of]
    for r, t in zip(reg_tri_of[sel], pieces["region_piece_tri"][sel], strict=True):
        region_verts[int(r)][tris[t]] = True
    loop_ids = np.unique(pairs[route, 0])
    loop_verts = {int(lp): np.zeros(n, dtype=bool) for lp in loop_ids}
    sel = np.isin(loop_tri_of, loop_ids)
    for lp, t in zip(loop_tri_of[sel], pieces["loop_piece_tri"][sel], strict=True):
        loop_verts[int(lp)][tris[t]] = True

    edges, _ = _edges(tris)
    lengths = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    src = np.stack([loop_verts[int(pairs[e, 0])] for e in route])
    active = np.stack([region_verts[int(pairs[e, 1] - loop_total)] | loop_verts[int(pairs[e, 0])] for e in route])
    dist = _edge_geodesic(n, edges, lengths, src, device, active=active.astype(np.uint8))

    vertex_area = np.zeros(n)
    area = 0.5 * np.linalg.norm(np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]]), axis=1)
    for k in range(3):
        np.add.at(vertex_area, tris[:, k], area / 3.0)
    weight = vertex_area * (radii > 0.0)
    mean_edge = float(lengths.mean())

    new_pos, new_rad, new_pairs, removed = [pos], [rad], [], np.zeros(len(pairs), dtype=bool)
    count = len(pos)
    for row, e in enumerate(route):
        loop, node = int(pairs[e, 0]), int(pairs[e, 1])
        d = dist[row]
        inside = np.isfinite(d) & active[row]
        # Rings half as wide as the limb, but at least one edge wide and at most 256 rings.
        width = max(0.5 * float(rad[loop]), mean_edge, float(d[inside].max()) / 256.0, 1.0e-12)
        ring = np.minimum(np.floor(d[inside] / width), 256).astype(np.int64)
        w = weight[inside]
        w_sum = np.bincount(ring, weights=w)
        valid = w_sum > 0.0
        ring_pos = np.stack([np.bincount(ring, weights=w * centers[inside, a]) for a in range(3)], 1)
        ring_rad = np.bincount(ring, weights=w * radii[inside])
        ring_pos, ring_rad = ring_pos[valid] / w_sum[valid, None], ring_rad[valid] / w_sum[valid]
        # Follow the rings while they approach the junction node.
        to_node = np.linalg.norm(ring_pos - pos[node], axis=1)
        stop = len(to_node)
        for i in range(1, len(to_node)):
            if to_node[i] >= to_node[i - 1]:
                stop = i
                break
        ring_pos, ring_rad = ring_pos[:stop], ring_rad[:stop]
        if len(ring_pos) == 0:
            continue
        ids = np.arange(count, count + len(ring_pos))
        count += len(ring_pos)
        new_pos.append(ring_pos)
        new_rad.append(ring_rad)
        chain = np.concatenate([[loop], ids, [node]])
        new_pairs.append(np.stack([chain[:-1], chain[1:]], axis=1))
        removed[e] = True
    pairs = np.concatenate([pairs[~removed], *new_pairs]) if new_pairs else pairs
    return np.concatenate(new_pos), np.concatenate(new_rad), pairs


def _weighted_centers(comp: np.ndarray, count: int, measure: np.ndarray, attr: np.ndarray):
    """Per component, the ``measure``-weighted mean interior point and radius.

    Samples without an interior point (radius 0) are skipped; a component
    without any falls back to the centroid of its surface samples, with radius
    0 (filled in later from the distance to the surface).
    """
    valid = attr[:, 6] > 0.0
    w = measure * valid
    w_sum = np.bincount(comp, weights=w, minlength=count)
    pos = np.stack([np.bincount(comp, weights=w * attr[:, 3 + a], minlength=count) for a in range(3)], 1)
    rad = np.bincount(comp, weights=w * attr[:, 6], minlength=count)
    m_sum = np.bincount(comp, weights=measure, minlength=count) + 1.0e-30
    surf = np.stack([np.bincount(comp, weights=measure * attr[:, a], minlength=count) for a in range(3)], 1)
    good = w_sum > 1.0e-12 * m_sum
    pos = np.where(good[:, None], pos / np.where(good, w_sum, 1.0)[:, None], surf / m_sum[:, None])
    rad = np.where(good, rad / np.where(good, w_sum, 1.0), 0.0)
    return pos, rad


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[rb] = ra
        return True


def _rdp(points: np.ndarray, tol: float) -> list[int]:
    """Ramer-Douglas-Peucker simplification of a polyline in any dimension; returns kept indices."""
    keep = {0, len(points) - 1}
    stack = [(0, len(points) - 1)]
    while stack:
        s, e = stack.pop()
        if e <= s + 1:
            continue
        seg = points[e] - points[s]
        seg_len = np.linalg.norm(seg)
        rel = points[s + 1 : e] - points[s]
        if seg_len > 1.0e-12:
            u = seg / seg_len
            d = np.linalg.norm(rel - np.outer(rel @ u, u), axis=1)
        else:
            d = np.linalg.norm(rel, axis=1)
        i = int(np.argmax(d))
        if d[i] > tol:
            keep.add(s + 1 + i)
            stack.append((s, s + 1 + i))
            stack.append((s + 1 + i, e))
    return sorted(keep)


def _graph_to_skeleton(
    pos: np.ndarray,
    rad: np.ndarray,
    pairs: np.ndarray,
    *,
    prune_length: float,
    prune_ratio: float,
    joint_spacing: float,
    simplify_tolerance: float,
    min_bone_length: float,
    segments_cross=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(pos)
    # Spanning tree; cycles come from handles of the surface or from discretization.
    lengths = np.linalg.norm(pos[pairs[:, 0]] - pos[pairs[:, 1]], axis=1)
    uf = _UnionFind(n)
    adj: list[set[int]] = [set() for _ in range(n)]
    for e in np.argsort(lengths, kind="stable"):
        a, b = int(pairs[e, 0]), int(pairs[e, 1])
        if uf.union(a, b):
            adj[a].add(b)
            adj[b].add(a)

    def dist(a: int, b: int) -> float:
        return float(np.linalg.norm(pos[a] - pos[b]))

    # Keep the largest tree.
    comp = np.array([uf.find(i) for i in range(n)])
    ids, counts = np.unique(comp, return_counts=True)
    alive = comp == ids[np.argmax(counts)]
    for i in np.nonzero(~alive)[0]:
        adj[i].clear()

    # Prune short side branches in rounds (all branches of a round against the same graph).
    while True:
        doomed_at: dict[int, list[tuple[float, list[int]]]] = {}
        for leaf in np.nonzero(alive)[0]:
            if len(adj[leaf]) != 1:
                continue
            chain = [int(leaf)]
            prev, cur = int(leaf), next(iter(adj[leaf]))
            length = dist(prev, cur)
            while len(adj[cur]) == 2:
                chain.append(cur)
                nxt = next(x for x in adj[cur] if x != prev)
                length += dist(cur, nxt)
                prev, cur = cur, nxt
            if len(adj[cur]) >= 3 and length < max(prune_ratio * rad[cur], prune_length):
                doomed_at.setdefault(cur, []).append((length, chain))
        doomed: list[int] = []
        for cur, found in doomed_at.items():
            # Never strip a node down to a leaf: keep its longest branch (twin tips).
            branches = sorted(found, key=lambda b: b[0])[:-1] if len(adj[cur]) - len(found) < 2 else found
            for _, chain in branches:
                doomed.extend(chain)
        if not doomed:
            break
        for node in doomed:
            for other in list(adj[node]):
                adj[other].discard(node)
            adj[node].clear()
            alive[node] = False

    # Root at the center of the tree (middle of its longest path), which is stable under noise.
    nodes = np.nonzero(alive)[0]

    def farthest(src: int) -> tuple[int, dict[int, int], dict[int, float]]:
        prev, dist, stack = {src: -1}, {src: 0.0}, [src]
        while stack:
            a = stack.pop()
            for b in adj[a]:
                if b not in prev:
                    prev[b], dist[b] = a, dist[a] + float(np.linalg.norm(pos[a] - pos[b]))
                    stack.append(b)
        return max(dist, key=dist.get), prev, dist

    end_a, _, _ = farthest(int(nodes[0]))
    end_b, prev, dist = farthest(end_a)
    root, half = end_b, 0.5 * dist[end_b]
    while prev[root] >= 0 and dist[root] > half:
        root = prev[root]

    # Split the tree into chains between junctions and leaves, in depth-first order.
    chains: list[list[int]] = []
    stack = [(root, nbr) for nbr in sorted(adj[root])]
    while stack:
        key, first = stack.pop()
        chain = [key]
        prev, cur = key, first
        while True:
            chain.append(cur)
            if len(adj[cur]) != 2:
                break
            prev, cur = cur, next(x for x in adj[cur] if x != prev)
        chains.append(chain)
        for nbr in sorted(adj[cur]):
            if nbr != prev:
                stack.append((cur, nbr))

    # Pick joints along each chain: simplify in position and thickness, then subdivide long bones.
    picks: list[list[int]] = []
    for c in range(len(chains)):
        chain = chains[c]
        # Drop nodes that step back along the chain (centers retreating into a rounded tip).
        axis = pos[chain[-1]] - pos[chain[0]]
        axis_len = float(np.linalg.norm(axis))
        if axis_len > 1.0e-12 and len(chain) > 2:
            t = (pos[chain] - pos[chain[0]]) @ (axis / axis_len)
            tol = 0.25 * rad[chain]
            keep_node = [0]
            for i in range(1, len(chain) - 1):
                if t[keep_node[-1]] - tol[i] <= t[i] <= t[-1] + tol[i]:
                    keep_node.append(i)
            keep_node.append(len(chain) - 1)
            chain = [chain[i] for i in keep_node]
            chains[c] = chain
        pts, r = pos[chain], rad[chain]
        mean_r = float(r.mean())
        keep = _rdp(np.concatenate([pts, r[:, None]], axis=1), simplify_tolerance * mean_r)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        target = max(joint_spacing * mean_r, min_bone_length, 1.0e-12)
        picked = [0]
        for s, e in itertools.pairwise(keep):
            n_seg = max(1, round((arc[e] - arc[s]) / target))
            for t in range(1, n_seg + 1):
                idx = e if t == n_seg else int(np.argmin(np.abs(arc - (arc[s] + (arc[e] - arc[s]) * t / n_seg))))
                if idx <= picked[-1]:
                    continue
                if idx != len(chain) - 1 and np.linalg.norm(pts[idx] - pts[picked[-1]]) < min_bone_length:
                    continue
                picked.append(idx)
        picks.append(picked)

    # Bones must stay inside the mesh: split any bone that crosses the surface at the chain node
    # farthest from it, until no bone crosses (the chain itself runs through interior nodes).
    if segments_cross is not None:
        while True:
            todo = [
                (c, k)
                for c, picked in enumerate(picks)
                for k in range(len(picked) - 1)
                if picked[k + 1] - picked[k] >= 2
            ]
            if not todo:
                break
            a = np.asarray([pos[chains[c][picks[c][k]]] for c, k in todo])
            b = np.asarray([pos[chains[c][picks[c][k + 1]]] for c, k in todo])
            crossing = segments_cross(a, b)
            if not crossing.any():
                break
            for (c, k), hit in sorted(zip(todo, crossing, strict=True), reverse=True):
                if not hit:
                    continue
                s, e = picks[c][k], picks[c][k + 1]
                inner = pos[chains[c][s + 1 : e]]
                seg = pos[chains[c][e]] - pos[chains[c][s]]
                u = seg / max(float(np.linalg.norm(seg)), 1.0e-12)
                rel = inner - pos[chains[c][s]]
                d = np.linalg.norm(rel - np.outer(rel @ u, u), axis=1)
                picks[c].insert(k + 1, s + 1 + int(np.argmax(d)))

    joint_pos: list[np.ndarray] = [pos[root]]
    joint_parent: list[int] = [-1]
    joint_rad: list[float] = [float(rad[root])]
    joint_of_node = {root: 0}
    for chain, picked in zip(chains, picks, strict=True):
        parent_joint = joint_of_node[chain[0]]
        for idx in picked[1:]:
            joint_pos.append(pos[chain[idx]])
            joint_parent.append(parent_joint)
            joint_rad.append(float(rad[chain[idx]]))
            parent_joint = len(joint_pos) - 1
        joint_of_node[chain[-1]] = parent_joint

    return np.asarray(joint_pos, dtype=np.float64), np.asarray(joint_parent), np.asarray(joint_rad, dtype=np.float64)


@wp.kernel
def _segment_cross_kernel(
    mesh: wp.uint64,
    start: wp.array[wp.vec3],
    end: wp.array[wp.vec3],
    margin: float,
    out: wp.array[wp.int32],
):
    i = wp.tid()
    d = end[i] - start[i]
    length = wp.length(d)
    out[i] = 0
    if length > 2.0 * margin:
        d = d / length
        q = wp.mesh_query_ray(mesh, start[i] + d * margin, d, length - 2.0 * margin)
        if q.result:
            out[i] = 1


def _segment_crossing_test(mesh: wp.Mesh, margin: float, device):
    def crosses(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out = wp.zeros(len(a), dtype=wp.int32, device=device)
        wp.launch(
            _segment_cross_kernel,
            dim=len(a),
            inputs=[
                mesh.id,
                wp.array(a.astype(np.float32), dtype=wp.vec3, device=device),
                wp.array(b.astype(np.float32), dtype=wp.vec3, device=device),
                margin,
            ],
            outputs=[out],
            device=device,
        )
        return out.numpy() != 0

    return crosses


def _fix_crossing_bones(p: np.ndarray, parent: np.ndarray, rad: np.ndarray, segments_cross, samples: int = 64):
    """Bend bones that leave the mesh by inserting a joint on the axis of the child limb.

    A limb can attach to a hub node deep inside the body, with the straight bone
    to the hub passing outside the mesh (legs under a torso). Extending the limb
    axis from the child joint toward the body finds the point where the bone can
    turn toward the hub while staying inside, such as a hip or shoulder.
    """
    p, parent, rad = list(p), list(parent), list(rad)
    children: dict[int, list[int]] = {}
    for j, q in enumerate(parent):
        if q >= 0:
            children.setdefault(q, []).append(j)
    bones = [j for j in range(len(p)) if parent[j] >= 0]
    if not bones:
        return np.asarray(p), np.asarray(parent), np.asarray(rad)
    crossing = segments_cross(np.asarray([p[parent[j]] for j in bones]), np.asarray([p[j] for j in bones]))
    t = np.linspace(0.0, 1.0, samples + 1)[1:]
    for j in [j for j, hit in zip(bones, crossing, strict=True) if hit]:
        kids = children.get(j, [])
        if not kids:
            continue
        axis = p[j] - np.mean([p[c] for c in kids], axis=0)
        axis_len = float(np.linalg.norm(axis))
        hub = p[parent[j]]
        reach = float(np.linalg.norm(hub - p[j]))
        if axis_len < 1.0e-12 or reach < 1.0e-12:
            continue
        cand = p[j] + (t * reach)[:, None] * (axis / axis_len)
        ok = ~segments_cross(cand, np.repeat(hub[None], len(cand), axis=0))
        ok &= ~segments_cross(np.repeat(p[j][None], len(cand), axis=0), cand)
        if not ok.any():
            continue
        k = int(np.argmax(ok))
        p.append(cand[k])
        rad.append(float(rad[j]))
        parent.append(parent[j])
        parent[j] = len(p) - 1
    return np.asarray(p), np.asarray(parent), np.asarray(rad)


def _merge_short_bones(
    p: np.ndarray, parent: np.ndarray, rad: np.ndarray, segments_cross=None, ratio: float = 0.5
) -> MeshSkeleton:
    """Collapse inner bones much shorter than the local thickness into their parent joint.

    A bone is kept if collapsing it would make a bone of one of its children leave the mesh.
    """
    parent = parent.copy()
    alive = np.ones(len(p), dtype=bool)
    children: list[list[int]] = [[] for _ in range(len(p))]
    for j in range(1, len(p)):
        children[parent[j]].append(j)
    for j in range(1, len(p)):
        pj = parent[j]
        if children[j] and np.linalg.norm(p[j] - p[pj]) < ratio * max(rad[j], rad[pj]):
            if segments_cross is not None:
                kids = np.asarray(children[j])
                if segments_cross(p[kids], np.repeat(p[pj][None], len(kids), axis=0)).any():
                    continue
            for c in children[j]:
                parent[c] = pj
                children[pj].append(c)
            children[pj].remove(j)
            children[j] = []
            alive[j] = False
    # Re-index in breadth-first order so parents precede children.
    order = [0]
    for j in order:
        order.extend(children[j])
    remap = np.full(len(p), -1)
    remap[order] = np.arange(len(order))
    new_parent = np.array([-1 if j == 0 else remap[parent[j]] for j in order], dtype=np.int32)
    return MeshSkeleton(
        joint_positions=p[order].astype(np.float32),
        joint_parents=new_parent,
        joint_radii=rad[order].astype(np.float32),
    )


def compute_mesh_skeleton(
    vertices,
    indices,
    *,
    level_count: int = 64,
    sample_count: int = 32,
    prune_length: float = 0.05,
    prune_ratio: float = 2.0,
    joint_spacing: float = 4.0,
    simplify_tolerance: float = 0.5,
    refine_edge: float = 0.02,
    method: str = "reeb",
    device=None,
) -> MeshSkeleton:
    """Extract an animation skeleton from a triangle mesh.

    The average geodesic distance to sample points is computed along the mesh
    edges, and the connected contour loops of its level sets become skeleton
    nodes (a discrete Reeb graph). Each node is centered in the interior using
    the midpoints of the chords along the inward normals of its contour, and
    the chord half-lengths give the local thickness. Limbs that join a wide
    region, such as legs under a torso, are routed into it along geodesic
    rings, which places hip and shoulder joints. Short side branches are
    pruned, the root is placed at the thickest node, and joints are placed at
    branch points, ends, bends, and at regular intervals along long chains.
    Bones are kept inside the mesh: a bone that would cross the surface is
    split at an interior node instead.

    The mesh need be neither watertight nor manifold; only its largest
    connected part is used. The result does not depend on the orientation or
    scale of the mesh.

    .. experimental::

    Args:
        vertices: Mesh vertex positions [m], shape [vertex_count, 3].
        indices: Triangle vertex indices, shape [triangle_count, 3] or flat.
        level_count: Number of level sets of the average geodesic distance.
        sample_count: Number of sample points for the average geodesic distance.
        prune_length: Side branches shorter than this fraction of the
            bounding-box diagonal are removed.
        prune_ratio: Side branches shorter than this multiple of the thickness
            at their attachment are removed.
        joint_spacing: Target bone length as a multiple of the local thickness;
            longer chains are subdivided.
        simplify_tolerance: Chains are simplified while staying within this
            multiple of the local thickness of the extracted centerline.
        refine_edge: Coarse meshes are subdivided internally until 90% of the
            edges are at most this fraction of the bounding-box diagonal long
            (up to 200k triangles).
        method: ``"reeb"`` for the method described above (default), or
            ``"mcf"`` (opt-in) for mean curvature skeletons [Tagliasacchi et
            al. 2012], which contract the surface by mean curvature flow. MCF
            gives smoother centerlines for trunks and limbs but drops short
            features such as fingers, ears and short tails, and is 2-4 times
            slower. It needs a closed volume: for flat meshes, or when it
            fails, the default method is used instead.
        device: Warp device for the geodesic distance computation.

    Returns:
        The extracted skeleton.
    """
    device = wp.get_device(device)
    v, tris = _as_mesh(vertices, indices)
    if method == "mcf":
        from .mesh_skeleton_mcf import compute_mesh_skeleton_mcf  # noqa: PLC0415

        try:
            skeleton = compute_mesh_skeleton_mcf(
                v,
                tris,
                prune_length=prune_length,
                joint_spacing=joint_spacing,
                simplify_tolerance=simplify_tolerance,
                device=device,
            )
            if skeleton.joint_count >= 3 and _enclosed_volume(v, tris) > 1.0e-3 * float(np.prod(np.ptp(v, axis=0))):
                return skeleton
            logger.warning("Mean curvature skeleton is degenerate for this mesh; using the Reeb graph method.")
        except Exception as error:  # robustness fallback for the opt-in method
            logger.warning("Mean curvature skeleton failed (%s); using the Reeb graph method.", error)
    elif method != "reeb":
        raise ValueError(f"Unknown skeleton method {method!r}; expected 'reeb' or 'mcf'.")
    v, tris = _refine(v, tris, refine_edge * float(np.linalg.norm(np.ptp(v, axis=0))))
    pos, rad, pairs, diag, crosses = _skeleton_graph(v, tris, level_count, sample_count, device)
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
    logger.debug("Extracted a skeleton with %d joints from %d Reeb graph nodes.", skeleton.joint_count, len(pos))
    return skeleton


def _skeleton_graph(v: np.ndarray, tris: np.ndarray, level_count: int, sample_count: int, device):
    """Reeb graph of the average geodesic distance with nodes centered by inward chords."""
    edges, _ = _edges(tris)
    lengths = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)

    vcomp = _components(len(v), edges)
    used = np.zeros(len(v), dtype=bool)
    used[tris.reshape(-1)] = True
    sizes = np.bincount(vcomp[used], minlength=int(vcomp.max()) + 1)
    main = vcomp == np.argmax(sizes)
    keep = main[tris[:, 0]]

    # Average geodesic distance from area-uniform samples [Hilaga et al. 2001].
    area = np.linalg.norm(np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]]), axis=1)
    vertex_area = np.zeros(len(v))
    for k in range(3):
        np.add.at(vertex_area, tris[keep, k], area[keep])
    candidates = np.nonzero(main & (vertex_area > 0.0))[0]
    rng = np.random.default_rng(0)
    p = vertex_area[candidates] / vertex_area[candidates].sum()
    sample = rng.choice(candidates, size=min(sample_count, len(candidates)), replace=False, p=p)
    g = _edge_geodesic(len(v), edges, lengths, sample, device).mean(axis=0)
    # Smooth away spurious extrema from the anisotropy of edge paths (fans around poles etc.).
    nbr_sum_w = np.bincount(edges[:, 0], minlength=len(v)) + np.bincount(edges[:, 1], minlength=len(v))
    for _ in range(10):
        acc = np.bincount(edges[:, 0], weights=g[edges[:, 1]], minlength=len(v))
        acc += np.bincount(edges[:, 1], weights=g[edges[:, 0]], minlength=len(v))
        g = np.where(main & (nbr_sum_w > 0), 0.5 * g + 0.5 * acc / np.maximum(nbr_sum_w, 1), g)
    g_min, g_max = float(g[main].min()), float(g[main].max())
    if g_max <= g_min:
        raise ValueError("The mesh has zero extent.")
    level = np.where(main, (g - g_min) * (level_count / (g_max - g_min)), 0.0)
    # Keep vertices off integer levels so that contours never pass through a vertex.
    level = np.where(np.abs(level - np.round(level)) < 1.0e-6, level + 2.0e-6, level)

    diag = float(np.linalg.norm(v[main].max(axis=0) - v[main].min(axis=0)))
    mesh = wp.Mesh(
        points=wp.array(v.astype(np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(tris[keep].reshape(-1).astype(np.int32), dtype=wp.int32, device=device),
    )
    offset = 1.0e-4 * diag
    # Interior points at the face centroids along the face normals (exact on flat faces such as
    # voxel art, where vertex normals point diagonally), averaged per vertex by area.
    kt = tris[keep]
    fn = np.cross(v[kt[:, 1]] - v[kt[:, 0]], v[kt[:, 2]] - v[kt[:, 0]])
    f_area = np.linalg.norm(fn, axis=1)
    fn = fn / np.maximum(f_area, 1.0e-30)[:, None]
    f_center, f_radius = _interior_points(mesh, v[kt].mean(axis=1), fn, offset, 2.0 * diag, device)
    w = f_area * (f_radius > 0.0)
    w_sum = np.zeros(len(v))
    centers = np.zeros_like(v)
    radii = np.zeros(len(v))
    for k in range(3):
        np.add.at(w_sum, kt[:, k], w)
        np.add.at(centers, kt[:, k], w[:, None] * f_center)
        np.add.at(radii, kt[:, k], w * f_radius)
    hit = w_sum > 0.0
    centers[hit] /= w_sum[hit, None]
    radii[hit] /= w_sum[hit]
    centers[~hit] = v[~hit]
    pos, rad, pairs, pieces = _reeb_graph(v, tris[keep], level, centers, radii)
    crosses = _segment_crossing_test(mesh, 1.0e-3 * diag, device)
    pos, rad, pairs = _route_junctions(v, tris[keep], centers, radii, pos, rad, pairs, pieces, crosses, device)
    missing = rad <= 0.0
    if missing.any():
        rad[missing] = _surface_distance(mesh, pos[missing], 2.0 * diag, device)
    return pos, rad, pairs, diag, crosses


# ---------------------------------------------------------------------------
# Skinning weights (bone heat)
# ---------------------------------------------------------------------------


@wp.kernel
def _bone_heat_source_kernel(
    mesh: wp.uint64,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    seg_a: wp.array[wp.vec3],
    seg_b: wp.array[wp.vec3],
    seg_handle: wp.array[wp.int32],
    offset: float,
    use_visibility: int,
    heat: wp.array[float],
    source: wp.array2d[float],
):
    v = wp.tid()
    p = points[v] - normals[v] * offset
    seg_count = seg_a.shape[0]
    best = float(1.0e30)
    for s in range(seg_count):
        a = seg_a[s]
        ab = seg_b[s] - a
        t = wp.clamp(wp.dot(p - a, ab) / wp.max(wp.dot(ab, ab), 1.0e-20), 0.0, 1.0)
        d = a + ab * t - p
        dist = wp.length(d)
        if dist >= best:
            continue
        if use_visibility != 0 and dist > offset:
            if wp.mesh_query_ray_anyhit(mesh, p, d / dist, dist - offset):
                continue
        best = dist
    if best >= 1.0e29:
        heat[v] = 0.0
        return
    best = wp.max(best, offset)
    heat[v] = 1.0 / (best * best)
    # Share the source among the visible bones nearly as close as the closest one, with weights
    # falling smoothly to zero at 25 % farther. A hard switch to the closest bone makes the
    # weights jump where two bones are about equally close (between legs, at junctions).
    band = 0.25 * best
    total = float(0.0)
    for _pass in range(2):
        for s in range(seg_count):
            a = seg_a[s]
            ab = seg_b[s] - a
            t = wp.clamp(wp.dot(p - a, ab) / wp.max(wp.dot(ab, ab), 1.0e-20), 0.0, 1.0)
            d = a + ab * t - p
            dist = wp.max(wp.length(d), offset)
            if dist >= best + band:
                continue
            if use_visibility != 0 and dist > offset:
                if wp.mesh_query_ray_anyhit(mesh, p, wp.normalize(d), dist - offset):
                    continue
            x = wp.clamp((best + band - dist) / band, 0.0, 1.0)
            w = x * x * (3.0 - 2.0 * x)
            if _pass == 0:
                total += w
            else:
                h = seg_handle[s]
                source[v, h] = source[v, h] + w / total


@wp.kernel
def _spmv_kernel(
    row: wp.array[wp.int32],
    col: wp.array[wp.int32],
    val: wp.array[float],
    diag: wp.array[float],
    x: wp.array2d[float],
    y: wp.array2d[float],
):
    i, c = wp.tid()
    acc = diag[i] * x[i, c]
    for e in range(row[i], row[i + 1]):
        acc += val[e] * x[col[e], c]
    y[i, c] = acc


@wp.kernel
def _column_dot_kernel(
    a: wp.array2d[float],
    b: wp.array2d[float],
    scale: wp.array[float],
    chunk: int,
    out: wp.array[float],
):
    blk, c = wp.tid()
    start = blk * chunk
    end = wp.min(start + chunk, a.shape[0])
    acc = float(0.0)
    for i in range(start, end):
        acc += a[i, c] * b[i, c] * scale[i]
    wp.atomic_add(out, c, acc)


@wp.kernel
def _pcg_step_kernel(
    rz: wp.array[float],
    pap: wp.array[float],
    p: wp.array2d[float],
    ap: wp.array2d[float],
    x: wp.array2d[float],
    r: wp.array2d[float],
):
    i, c = wp.tid()
    if pap[c] > 0.0:
        alpha = rz[c] / pap[c]
        x[i, c] = x[i, c] + alpha * p[i, c]
        r[i, c] = r[i, c] - alpha * ap[i, c]


@wp.kernel
def _pcg_direction_kernel(
    rz_new: wp.array[float],
    rz_old: wp.array[float],
    inv_diag: wp.array[float],
    r: wp.array2d[float],
    p: wp.array2d[float],
):
    i, c = wp.tid()
    beta = float(0.0)
    if rz_old[c] > 0.0:
        beta = rz_new[c] / rz_old[c]
    p[i, c] = r[i, c] * inv_diag[i] + beta * p[i, c]


def _solve_spd_columns(row, col, val, diag, rhs: np.ndarray, device, max_iterations: int, tolerance: float):
    """Jacobi-preconditioned conjugate gradients for ``(offdiag + diag) X = rhs``, all columns at once."""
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
    rz = wp.zeros(columns, dtype=float, device=device)
    rz_new = wp.zeros(columns, dtype=float, device=device)
    pap = wp.zeros(columns, dtype=float, device=device)
    rr = wp.zeros(columns, dtype=float, device=device)
    chunk = 256
    blocks = (n + chunk - 1) // chunk

    def dot(a, b, scale, out):
        out.zero_()
        wp.launch(_column_dot_kernel, dim=(blocks, columns), inputs=[a, b, scale, chunk], outputs=[out], device=device)

    zero = wp.zeros(columns, dtype=float, device=device)
    wp.launch(_pcg_direction_kernel, dim=dims, inputs=[zero, zero, inv_diag, r, p], device=device)
    dot(r, r, inv_diag, rz)
    dot(r, r, ones, rr)
    threshold = tolerance**2 * np.maximum(rr.numpy(), 1.0e-30)
    it = 0
    for it in range(1, max_iterations + 1):
        wp.launch(_spmv_kernel, dim=dims, inputs=[row_wp, col_wp, val_wp, diag_wp, p], outputs=[ap], device=device)
        dot(p, ap, ones, pap)
        wp.launch(_pcg_step_kernel, dim=dims, inputs=[rz, pap, p, ap], outputs=[x, r], device=device)
        dot(r, r, inv_diag, rz_new)
        wp.launch(_pcg_direction_kernel, dim=dims, inputs=[rz_new, rz, inv_diag, r, p], device=device)
        rz, rz_new = rz_new, rz
        if it % 32 == 0:
            dot(r, r, ones, rr)
            if np.all(rr.numpy() <= threshold):
                break
    logger.debug("Bone heat solve: %d PCG iterations for %d vertices and %d bones.", it, n, columns)
    return x.numpy().astype(np.float64)


def compute_mesh_skinning_weights(
    vertices,
    indices,
    skeleton: MeshSkeleton,
    *,
    max_influences: int = 8,
    min_weight: float = 0.01,
    refine_edge: float = 0.02,
    max_iterations: int = 2000,
    tolerance: float = 1.0e-5,
    method: str = "heat",
    device=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute skinning weights for a mesh and skeleton by bone heat diffusion.

    Every joint with at least one child owns the bones to its children. Each
    vertex is heated by the closest bone that it can see through the interior,
    with a strength that decays with the squared distance, and the heat of each
    joint is diffused over the surface [Baran and Popovic 2007]. The weights
    are non-negative and sum to one. Mesh parts that see no bone are bound to
    their closest bone regardless of visibility.

    .. experimental::

    Args:
        vertices: Mesh vertex positions [m], shape [vertex_count, 3].
        indices: Triangle vertex indices, shape [triangle_count, 3] or flat.
        skeleton: Skeleton embedded in the mesh, for example from
            :func:`compute_mesh_skeleton`.
        max_influences: Number of joints kept per vertex.
        min_weight: Weights below this value are removed. Kept weights are
            lowered by this value or by the largest removed weight, whichever
            is larger, and renormalized, so that the weights stay continuous
            over the surface.
        refine_edge: Coarse meshes are subdivided internally until 90% of the
            edges are at most this fraction of the bounding-box diagonal long
            (up to 200k triangles); the weights of the input vertices are
            returned.
        max_iterations: Conjugate-gradient iteration limit.
        tolerance: Relative residual at which the solve stops.
        method: ``"heat"`` for bone heat as described above (default), or
            ``"smooth"`` (opt-in) for two passes of bone heat diffusion with
            the bone attachment faded out near the joints. Its weights are
            smoother where the closest bone changes (C1 instead of C0), which
            gives slightly rounder joints, at about 1.5 times the cost; joints
            with short bones get weaker peak weights.
        device: Warp device for the computations.

    Returns:
        Joint indices and weights per vertex, each of shape
        [vertex_count, max_influences]. Weights are non-negative and sum to
        one per vertex; unused slots have weight zero.
    """
    if method == "smooth":
        from .mesh_skin_weights import compute_mesh_skinning_weights_smooth  # noqa: PLC0415

        return compute_mesh_skinning_weights_smooth(
            vertices,
            indices,
            skeleton,
            max_influences=max_influences,
            min_weight=min_weight,
            refine_edge=refine_edge,
            max_iterations=max_iterations,
            tolerance=tolerance,
            device=device,
        )
    if method != "heat":
        raise ValueError(f"Unknown weight method {method!r}; expected 'heat' or 'smooth'.")
    device = wp.get_device(device)
    v, tris = _as_mesh(vertices, indices)
    input_count = len(v)
    v, tris = _refine(v, tris, refine_edge * float(np.linalg.norm(np.ptp(v, axis=0))))
    n = len(v)
    parents = np.asarray(skeleton.joint_parents)
    joints = np.asarray(skeleton.joint_positions, dtype=np.float64)
    children = np.nonzero(parents >= 0)[0]
    if len(children) == 0:
        raise ValueError("The skeleton has no bones.")
    handle_joints = np.unique(parents[children])
    handle_of_joint = np.full(skeleton.joint_count, -1, dtype=np.int64)
    handle_of_joint[handle_joints] = np.arange(len(handle_joints))
    columns = len(handle_joints)

    # Cotangent Laplacian with non-negative weights (keeps the maximum principle) and lumped areas.
    e01 = v[tris[:, 1]] - v[tris[:, 0]]
    e02 = v[tris[:, 2]] - v[tris[:, 0]]
    area2 = np.linalg.norm(np.cross(e01, e02), axis=1)
    edges, side_edge = _edges(tris)
    cot_w = np.zeros(len(edges))
    for k in range(3):
        a, b, o = tris[:, k], tris[:, (k + 1) % 3], tris[:, (k + 2) % 3]
        u, w = v[a] - v[o], v[b] - v[o]
        cot = np.einsum("ij,ij->i", u, w) / np.maximum(area2, 1.0e-30)
        np.add.at(cot_w, side_edge[:, k], 0.5 * np.clip(cot, 0.0, 1.0e3))
    mass = np.zeros(n)
    for k in range(3):
        np.add.at(mass, tris[:, k], area2 / 6.0)
    mean_edge = float(np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1).mean())
    mass = np.maximum(mass, 1.0e-6 * mean_edge**2)

    # Heat sources from the closest visible bone.
    fn = np.cross(e01, e02)
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1.0e-30)
    mesh = wp.Mesh(
        points=wp.array(v.astype(np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(tris.reshape(-1).astype(np.int32), dtype=wp.int32, device=device),
    )
    seg_a = wp.array(joints[parents[children]].astype(np.float32), dtype=wp.vec3, device=device)
    seg_b = wp.array(joints[children].astype(np.float32), dtype=wp.vec3, device=device)
    seg_handle = wp.array(handle_of_joint[parents[children]].astype(np.int32), dtype=wp.int32, device=device)
    points_wp = wp.array(v.astype(np.float32), dtype=wp.vec3, device=device)
    normals_wp = wp.array(vn.astype(np.float32), dtype=wp.vec3, device=device)
    offset = 1.0e-3 * mean_edge

    def sources(use_visibility: int) -> tuple[np.ndarray, np.ndarray]:
        heat = wp.zeros(n, dtype=float, device=device)
        src = wp.zeros((n, columns), dtype=float, device=device)
        wp.launch(
            _bone_heat_source_kernel,
            dim=n,
            inputs=[mesh.id, points_wp, normals_wp, seg_a, seg_b, seg_handle, offset, use_visibility],
            outputs=[heat, src],
            device=device,
        )
        return heat.numpy().astype(np.float64), src.numpy().astype(np.float64)

    heat, src = sources(1)
    # Connected parts that see no bone at all would have no source: drop visibility there.
    vcomp = _components(n, edges)
    lit = np.bincount(vcomp, weights=(heat > 0.0).astype(np.float64), minlength=int(vcomp.max()) + 1)
    dark = lit[vcomp] == 0.0
    if dark.any():
        heat_nv, src_nv = sources(0)
        heat[dark], src[dark] = heat_nv[dark], src_nv[dark]

    # (L + M H) w = M H p
    row, col, off = _csr(n, edges, -cot_w)
    diag = np.zeros(n)
    np.add.at(diag, edges[:, 0], cot_w)
    np.add.at(diag, edges[:, 1], cot_w)
    diag += mass * heat
    diag = np.maximum(diag, 1.0e-12)
    rhs = (mass * heat)[:, None] * src
    w = _solve_spd_columns(row, col, off, diag, rhs, device, max_iterations, tolerance)
    w = np.clip(w[:input_count], 0.0, None)
    w_sum = w.sum(axis=1, keepdims=True)
    w = np.where(w_sum > 1.0e-12, w / np.maximum(w_sum, 1.0e-12), 1.0 / columns)

    k = min(max_influences, columns)
    order = np.argsort(-w, axis=1, kind="stable")
    top = order[:, :k]
    top_w = np.take_along_axis(w, top, axis=1)
    # Truncate without jumps: lower the kept weights by the largest dropped one (and by the
    # negligible-weight threshold), so a joint fades out before it is replaced in the top k.
    # The largest weight always stays positive. Weights then stay continuous over the surface;
    # a plain top-k cut makes visible creases where the ranking of joints changes.
    dropped = np.take_along_axis(w, order[:, k : k + 1], axis=1) if k < columns else np.zeros((len(w), 1))
    cut = np.minimum(np.maximum(dropped, min_weight), 0.5 * top_w[:, :1])
    top_w = np.maximum(top_w - cut, 0.0)
    top_w /= np.maximum(top_w.sum(axis=1, keepdims=True), 1.0e-12)
    influence_joints = handle_joints[top].astype(np.int32)
    influence_weights = top_w.astype(np.float32)
    if k < max_influences:
        pad = max_influences - k
        influence_joints = np.pad(influence_joints, ((0, 0), (0, pad)), constant_values=int(handle_joints[0]))
        influence_weights = np.pad(influence_weights, ((0, 0), (0, pad)))
    return influence_joints, influence_weights
