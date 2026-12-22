# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fit named biped and quadruped skeleton templates to a geometric mesh skeleton.

The curve skeleton of :func:`~newton.geometry.compute_mesh_skeleton` follows
the shape but not the anatomy: a wide torso becomes a hub with long diagonal
bones, and fingers, toes, ears and horns become small branches. The template
fit reads the limbs off that tree instead: short side branches are pruned,
the remaining ends near the ground are classified as feet, and the pelvis,
chest, neck, head, tail, hands and limb joints are placed along the tree paths
between the ends, at bends near their anatomical proportions. All joints lie
on the curve skeleton, so the bones stay inside the mesh.
"""

from __future__ import annotations

import itertools
import logging

import numpy as np
import warp as wp

from .mesh_rigging import MeshSkeleton, _as_mesh, _segment_crossing_test, _surface_distance

logger = logging.getLogger(__name__)

_TEMPLATES = ("auto", "biped", "quadruped")


class _FitError(Exception):
    """Raised when a template cannot be fitted."""


# ---------------------------------------------------------------------------
# Tree helpers
# ---------------------------------------------------------------------------


class _Tree:
    """Undirected tree of skeleton joints with weighted edges.

    ``crosses(a, b)`` tells whether segments leave the mesh; it is used to
    straighten paths through the tree.
    """

    def __init__(self, pos: np.ndarray, rad: np.ndarray, parent: np.ndarray, crosses):
        self.pos = pos
        self.rad = rad
        self.crosses = crosses
        self.adj: list[set[int]] = [set() for _ in range(len(pos))]
        for j, q in enumerate(parent):
            if q >= 0:
                self.adj[j].add(int(q))
                self.adj[int(q)].add(j)
        self.alive = np.ones(len(pos), dtype=bool)
        self.diam = self.diameter()

    def length(self, a: int, b: int) -> float:
        return float(np.linalg.norm(self.pos[a] - self.pos[b]))

    def leaves(self) -> list[int]:
        return [j for j in range(len(self.pos)) if self.alive[j] and len(self.adj[j]) == 1]

    def distances(self, src: int) -> tuple[np.ndarray, np.ndarray]:
        """Tree distances and predecessors from ``src``."""
        dist = np.full(len(self.pos), np.inf)
        pred = np.full(len(self.pos), -1)
        dist[src] = 0.0
        stack = [src]
        while stack:
            a = stack.pop()
            for b in self.adj[a]:
                if not np.isfinite(dist[b]):
                    dist[b] = dist[a] + self.length(a, b)
                    pred[b] = a
                    stack.append(b)
        return dist, pred

    def path(self, a: int, b: int) -> list[int]:
        _, pred = self.distances(a)
        out = [b]
        while out[-1] != a:
            out.append(int(pred[out[-1]]))
            if out[-1] < 0:
                raise _FitError("The skeleton is not connected.")
        return out[::-1]

    def diameter(self) -> float:
        start = int(np.flatnonzero(self.alive)[0])
        d, _ = self.distances(start)
        far = int(np.argmax(np.where(np.isfinite(d), d, -1.0)))
        d, _ = self.distances(far)
        return float(np.max(d[np.isfinite(d)]))

    def leaf_branch(self, leaf: int) -> list[int]:
        """Nodes from a leaf up to (and including) the first junction."""
        out = [leaf]
        prev, cur = -1, leaf
        while True:
            nxt = [b for b in self.adj[cur] if b != prev]
            if len(nxt) != 1:
                return out
            prev, cur = cur, nxt[0]
            out.append(cur)
            if len(self.adj[cur]) != 2:
                return out

    def prune(self, min_length: float) -> None:
        """Iteratively remove the shortest leaf branch while it is shorter than ``min_length``."""
        while True:
            best, best_len = None, min_length
            for leaf in self.leaves():
                branch = self.leaf_branch(leaf)
                if len(self.adj[branch[-1]]) < 3:
                    continue  # the tree is a single chain
                length = sum(self.length(branch[k], branch[k + 1]) for k in range(len(branch) - 1))
                if length < best_len:
                    best, best_len = branch, length
            if best is None:
                return
            for j in best[:-1]:
                for b in self.adj[j]:
                    self.adj[b].discard(j)
                self.adj[j] = set()
                self.alive[j] = False

    def meeting_node(self, a: int, b: int, c: int) -> int:
        """Node where the paths between three nodes meet (the median of ``a``, ``b``, ``c``)."""
        da, _ = self.distances(a)
        db, _ = self.distances(b)
        dc, _ = self.distances(c)
        total = da + db + dc
        return int(np.argmin(np.where(self.alive, total, np.inf)))


class _Path:
    """Polyline through interior points with per-point radii, parameterized by arc length."""

    def __init__(self, pos: np.ndarray, rad: np.ndarray):
        keep = np.concatenate([[True], np.linalg.norm(np.diff(pos, axis=0), axis=1) > 1.0e-12])
        self.pos = np.asarray(pos, dtype=np.float64)[keep]
        self.rad = np.asarray(rad, dtype=np.float64)[keep]
        seg = np.linalg.norm(np.diff(self.pos, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.s[-1])

    def at(self, s: float) -> tuple[np.ndarray, float]:
        s = float(np.clip(s, 0.0, self.length))
        p = np.array([np.interp(s, self.s, self.pos[:, k]) for k in range(3)])
        return p, float(np.interp(s, self.s, self.rad))

    def bend(self, s: np.ndarray, reach: float) -> np.ndarray:
        """Turning angle [rad] of the polyline at arc lengths ``s`` over ``reach`` on each side."""
        a = np.stack([np.interp(s - reach, self.s, self.pos[:, k]) for k in range(3)], axis=-1)
        m = np.stack([np.interp(s, self.s, self.pos[:, k]) for k in range(3)], axis=-1)
        b = np.stack([np.interp(s + reach, self.s, self.pos[:, k]) for k in range(3)], axis=-1)
        u, w = m - a, b - m
        nu, nw = np.linalg.norm(u, axis=1), np.linalg.norm(w, axis=1)
        cos = np.einsum("ij,ij->i", u, w) / np.maximum(nu * nw, 1.0e-30)
        ang = np.arccos(np.clip(cos, -1.0, 1.0))
        return np.where((nu > 1.0e-12) & (nw > 1.0e-12), ang, 0.0)


def _place(path: _Path, fractions, snap, start: float = 0.0, window: float = 0.12, min_bend: float = 0.35):
    """Arc lengths of joints along a path near prior fractions, snapped to the strongest bend nearby.

    Args:
        path: The path.
        fractions: Prior position of each joint as a fraction of the path length.
        snap: Per joint, whether to move it to the strongest bend within ``window``.
        start: Arc length the first joint must lie beyond.
        window: Search window for bends as a fraction of the path length.
        min_bend: Smallest turning angle [rad] that counts as a bend.

    Returns:
        Arc length of each joint, increasing.
    """
    length = path.length
    gap = 0.04 * length
    reach = 0.08 * length
    out = []
    prev = start
    count = len(fractions)
    for k, (f, sn) in enumerate(zip(fractions, snap, strict=True)):
        hi = length - gap * (count - k)
        target = float(np.clip(f * length, prev + gap, hi))
        if sn:
            lo_w, hi_w = max(prev + gap, target - window * length), min(hi, target + window * length)
            if hi_w > lo_w:
                s = np.linspace(lo_w, hi_w, 49)
                ang = path.bend(s, reach)
                # Prefer bends close to the prior position.
                score = ang * (1.0 - 0.5 * np.abs(s - target) / (window * length))
                i = int(np.argmax(score))
                if ang[i] > min_bend:
                    target = float(s[i])
        out.append(target)
        prev = target
    return out


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


class _Rig:
    """Named joints collected in parent-first order."""

    def __init__(self):
        self.names: list[str] = []
        self.pos: list[np.ndarray] = []
        self.rad: list[float] = []
        self.parent: list[int] = []
        # Path and arc length that a joint was placed on, for repairs.
        self.track: list[tuple[_Path, float] | None] = []

    def add(self, name: str, parent: str | None, pos, rad: float, track=None) -> None:
        self.names.append(name)
        self.pos.append(np.asarray(pos, dtype=np.float64))
        self.rad.append(float(rad))
        self.parent.append(-1 if parent is None else self.names.index(parent))
        self.track.append(track)

    def chain(self, path: _Path, parent: str, names, fractions, snap, end: str | None = None) -> None:
        """Add joints along a path and, optionally, an end joint at its tip."""
        s = _place(path, fractions, snap)
        prev = parent
        for name, sk in zip(names, s, strict=True):
            p, r = path.at(sk)
            self.add(name, prev, p, r, (path, sk))
            prev = name
        if end is not None:
            p, r = path.at(path.length)
            self.add(end, prev, p, r, (path, path.length))


def _limb_path(tree: _Tree, hub: int, leaf: int, start=None) -> _Path:
    """Path through the tree from ``hub`` to ``leaf``, optionally starting at ``(position, radius, index)``."""
    nodes = tree.path(hub, leaf)
    pos, rad = tree.pos[nodes], tree.rad[nodes]
    if start is not None:
        pos = np.concatenate([[start[0]], pos[start[2] :]])
        rad = np.concatenate([[start[1]], rad[start[2] :]])
    pos, rad = _straighten(pos, rad, tree.crosses)
    return _Path(pos, rad)


def _straighten(pos: np.ndarray, rad: np.ndarray, crosses, ratio: float = 1.5):
    """Cut detours of a polyline, where it is ``ratio`` times longer than a chord that stays inside."""
    n = len(pos)
    if n < 3:
        return pos, rad
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))])
    i_idx, k_idx = np.triu_indices(n, 2)
    chord = np.linalg.norm(pos[k_idx] - pos[i_idx], axis=1)
    detour = (arc[k_idx] - arc[i_idx]) / np.maximum(chord, 1.0e-30)
    cand = np.flatnonzero(detour > ratio)
    if len(cand) == 0:
        return pos, rad
    inside = np.zeros(len(i_idx), dtype=bool)
    inside[cand] = ~crosses(pos[i_idx[cand]], pos[k_idx[cand]])
    keep = [0]
    i = 0
    while i < n - 1:
        sel = np.flatnonzero((i_idx == i) & inside)
        if len(sel):
            k = int(k_idx[sel[np.argmax(detour[sel])]])
        else:
            k = i + 1
        keep.append(k)
        i = k
    return pos[keep], rad[keep]


def _limb_root(tree: _Tree, hub: int, leaf: int, ratio: float = 0.75) -> int:
    """Index along the hub-to-leaf path where the limb leaves the thick hub region."""
    nodes = tree.path(hub, leaf)
    r0 = tree.rad[hub]
    for k in range(1, len(nodes) - 1):
        if tree.rad[nodes[k]] < ratio * r0:
            return k
    return 1


def _horizontal(x: np.ndarray, up: np.ndarray) -> np.ndarray:
    return x - np.outer(x @ up, up) if x.ndim == 2 else x - (x @ up) * up


def _unit(x: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(x))
    if n < 1.0e-12:
        raise _FitError("Degenerate direction.")
    return x / n


def _split_hubs(tree: _Tree, hub_a: int, hub_b: int, legs_a, legs_b):
    """Separate two limb pairs that attach at the same hub (a star-shaped torso).

    Each pair gets its own hub at the midpoint of the points where its limbs
    leave the thick hub region; the spine runs from one to the other through
    the shared hub. Returns the spine path and the start of each limb path.
    """

    def roots(hub, legs):
        out = []
        for leaf in legs:
            k = _limb_root(tree, hub, leaf)
            out.append((tree.pos[tree.path(hub, leaf)[k]], k))
        return out

    ra, rb = roots(hub_a, legs_a), roots(hub_b, legs_b)
    pa = 0.5 * (ra[0][0] + ra[1][0])
    pb = 0.5 * (rb[0][0] + rb[1][0])
    hub_pos = tree.pos[hub_a]
    pts = np.stack([pa, hub_pos, pb])
    return pts, ra, rb


def _junction(tree: _Tree, nodes: list[int]) -> int:
    """Node where the tree paths between ``nodes`` meet (the minimizer of the summed tree distance)."""
    dist = sum(tree.distances(j)[0] for j in nodes)
    return int(np.argmin(np.where(tree.alive, dist, np.inf)))


def _fit_biped(tree: _Tree, feet: list[int], up: np.ndarray, rig_radius) -> _Rig:
    others = [j for j in tree.leaves() if j not in feet]
    if len(others) < 3:
        raise _FitError(f"A biped needs two hands and a head besides the feet, found {len(others)} other ends.")
    pos = tree.pos
    lateral = _unit(_horizontal(pos[feet[1]] - pos[feet[0]], up))
    center = 0.5 * (pos[feet[0]] + pos[feet[1]])
    lat = (pos - center) @ lateral
    height = pos @ up

    # Hands: a mirror-symmetric pair of ends whose paths meet closest to the pelvis.
    side = np.cross(up, lateral)
    pelvis = None
    best = None
    for i in range(len(others)):
        for k in range(i + 1, len(others)):
            a, b = others[i], others[k]
            spread = abs(lat[a] - lat[b])
            if lat[a] * lat[b] >= 0.0:
                continue
            mirror = np.array([lat[a] + lat[b], height[a] - height[b], (pos[a] - pos[b]) @ side])
            asym = float(np.linalg.norm(mirror)) / spread
            if asym > 0.5:
                continue
            pelvis_ab = tree.meeting_node(feet[0], feet[1], a)
            node = tree.meeting_node(a, b, pelvis_ab)
            d_feet, _ = tree.distances(pelvis_ab)
            key = (round(float(d_feet[node]) / max(tree.diam, 1.0e-12), 1), asym)
            if best is None or key < best[0]:
                best = (key, a, b, node)
                pelvis = pelvis_ab
    if best is None:
        raise _FitError("No symmetric pair of hands was found.")
    _, hand_a, hand_b, chest = best

    rest = [j for j in others if j not in (hand_a, hand_b)]
    above = [j for j in rest if height[j] > height[chest]]
    if not above:
        raise _FitError("No head end above the shoulders was found.")
    # Ears and horns come in mirrored pairs; the head ends on the middle plane.
    lat_mid = 0.5 * (lat[hand_a] + lat[hand_b])
    lat_tol = 0.15 * abs(lat[hand_a] - lat[hand_b])
    middle = [j for j in above if abs(lat[j] - lat_mid) < lat_tol]
    head_leaf = max(middle, key=lambda j: height[j]) if middle else _junction(tree, [chest, *above])
    # A tail is a middle end below the chest that joins the spine near the pelvis.
    tail_leaf = None
    for j in sorted(rest, key=lambda j: -_branch_mass(tree, pelvis, j)):
        if j in above or abs(lat[j] - lat_mid) > lat_tol:
            continue
        d_pelvis, _ = tree.distances(pelvis)
        if d_pelvis[tree.meeting_node(j, pelvis, chest)] < 0.5 * d_pelvis[chest]:
            tail_leaf = j
            break

    # Forward: the toes point forward from the ankles.
    fwd = np.zeros(3)
    for f in feet:
        path = _limb_path(tree, pelvis, f)
        fwd += path.at(path.length)[0] - path.at(0.8 * path.length)[0]
    fwd = _horizontal(fwd, up)
    fwd -= (fwd @ lateral) * lateral
    if np.linalg.norm(fwd) < 1.0e-6 * tree.diam:
        fwd = np.cross(lateral, up)
    fwd = _unit(fwd)
    left = np.cross(up, fwd)
    feet = sorted(feet, key=lambda j: -(pos[j] @ left))
    hands = sorted([hand_a, hand_b], key=lambda j: -(pos[j] @ left))

    rig = _Rig()
    leg_start = arm_start = None
    spine_len = float(tree.distances(pelvis)[0][chest]) if pelvis != chest else 0.0
    leg_len = float(tree.distances(pelvis)[0][feet[0]])
    if spine_len < 0.15 * leg_len:
        hub = pelvis
        pts, roots_l, roots_a = _split_hubs(tree, hub, hub, feet, hands)
        spine = _Path(pts, rig_radius(pts))
        leg_start = [(pts[0], rig_radius(pts[:1])[0], r[1]) for r in roots_l]
        arm_start = [(pts[-1], rig_radius(pts[-1:])[0], r[1]) for r in roots_a]
        pelvis_hub = chest_hub = hub
    else:
        spine = _limb_path(tree, pelvis, chest)
        pelvis_hub, chest_hub = pelvis, chest

    p, r = spine.at(0.0)
    rig.add("hips", None, p, r, (spine, 0.0))
    rig.chain(spine, "hips", ["spine", "chest", "upper_chest"], [0.3, 0.6, 0.85], [False] * 3)
    p, r = spine.at(spine.length)
    rig.add("neck", "upper_chest", p, r, (spine, spine.length))

    head = _limb_path(tree, chest_hub, head_leaf, None if arm_start is None else (pts[-1], spine.rad[-1], 1))
    rig.chain(head, "neck", ["head"], [0.3], [True], end="head_end")
    if tail_leaf is not None:
        tail = _limb_path(tree, pelvis_hub, tail_leaf, None if leg_start is None else (pts[0], spine.rad[0], 1))
        rig.chain(tail, "hips", ["tail", "tail1", "tail2"], [0.15, 0.45, 0.72], [False, True, True], end="tail_end")
    for k, side in enumerate(("left", "right")):
        arm = _limb_path(tree, chest_hub, hands[k], None if arm_start is None else arm_start[k])
        rig.chain(
            arm,
            "upper_chest",
            [f"{side}_shoulder", f"{side}_upper_arm", f"{side}_lower_arm", f"{side}_hand"],
            [0.06, 0.2, 0.52, 0.82],
            [False, False, True, False],
            end=f"{side}_hand_end",
        )
    for k, side in enumerate(("left", "right")):
        leg = _limb_path(tree, pelvis_hub, feet[k], None if leg_start is None else leg_start[k])
        s = _place(leg, [0.1, 0.48, 0.86], [False, True, True])
        s.append(s[-1] + 0.55 * (leg.length - s[-1]))
        prev = "hips"
        for name, sk in zip(("upper_leg", "lower_leg", "foot", "toe"), s, strict=True):
            p, r = leg.at(sk)
            rig.add(f"{side}_{name}", prev, p, r, (leg, sk))
            prev = f"{side}_{name}"
        p, r = leg.at(leg.length)
        rig.add(f"{side}_toe_end", prev, p, r, (leg, leg.length))
    return rig


def _branch_mass(tree: _Tree, hub: int, leaf: int) -> float:
    nodes = tree.path(hub, leaf)
    mass = 0.0
    for a, b in itertools.pairwise(nodes):
        r = 0.5 * (tree.rad[a] + tree.rad[b])
        mass += r * r * tree.length(a, b)
    return mass


def _fit_quadruped(tree: _Tree, feet: list[int], up: np.ndarray, rig_radius) -> _Rig:
    pos = tree.pos
    flat = _horizontal(pos[feet], up)
    flat -= flat.mean(axis=0)
    axis = _unit(_horizontal(np.linalg.svd(flat, full_matrices=False)[2][0], up))
    proj = pos @ axis
    order = sorted(feet, key=lambda j: proj[j])
    end_a, end_b = order[:2], order[2:]
    hub_a = tree.meeting_node(end_a[0], end_a[1], end_b[0])
    hub_b = tree.meeting_node(end_b[0], end_b[1], end_a[0])
    mid = 0.5 * (proj[order[1]] + proj[order[2]])

    others = [j for j in tree.leaves() if j not in feet]
    group_a = [j for j in others if proj[j] < mid]
    group_b = [j for j in others if proj[j] >= mid]
    mass_a = {j: _branch_mass(tree, hub_a, j) for j in group_a}
    mass_b = {j: _branch_mass(tree, hub_b, j) for j in group_b}
    best_a = max(mass_a.values(), default=0.0)
    best_b = max(mass_b.values(), default=0.0)
    if best_a == 0.0 and best_b == 0.0:
        raise _FitError("A quadruped needs a head besides the four feet.")
    if best_a > best_b:
        axis = -axis
        end_a, end_b, hub_a, hub_b = end_b, end_a, hub_b, hub_a
        group_a, group_b, mass_a, mass_b = group_b, group_a, mass_b, mass_a
    # Now end_b is the front, with the head; end_a is the back.
    head_leaf = max(mass_b, key=mass_b.get)
    tail_leaf = max(mass_a, key=mass_a.get) if mass_a else None
    left = np.cross(up, axis)
    front = sorted(end_b, key=lambda j: -(pos[j] @ left))
    hind = sorted(end_a, key=lambda j: -(pos[j] @ left))
    # The chest is where the fore legs and the neck meet, and the hips where the
    # hind legs and the rest of the body (or the tail) meet.
    hub_b = tree.meeting_node(front[0], front[1], head_leaf)
    hub_a = tree.meeting_node(hind[0], hind[1], head_leaf if tail_leaf is None else tail_leaf)
    if tail_leaf is not None and hub_a == hub_b:
        hub_a = tree.meeting_node(hind[0], hind[1], head_leaf)

    hind_start = front_start = None
    leg_len = float(tree.distances(hub_a)[0][hind[0]])
    spine_len = float(tree.distances(hub_a)[0][hub_b])
    if spine_len < 0.3 * leg_len:
        pts, roots_h, roots_f = _split_hubs(tree, hub_a, hub_b, hind, front)
        if np.linalg.norm(pts[0] - pts[-1]) < 0.3 * leg_len:
            raise _FitError("The fore and hind legs attach at the same point.")
        spine = _Path(pts, rig_radius(pts))
        hind_start = [(pts[0], rig_radius(pts[:1])[0], r[1]) for r in roots_h]
        front_start = [(pts[-1], rig_radius(pts[-1:])[0], r[1]) for r in roots_f]
    else:
        spine = _limb_path(tree, hub_a, hub_b)

    rig = _Rig()
    p, r = spine.at(0.0)
    rig.add("hips", None, p, r, (spine, 0.0))
    rig.chain(spine, "hips", ["spine", "spine1"], [0.33, 0.67], [False, False])
    p, r = spine.at(spine.length)
    rig.add("chest", "spine1", p, r, (spine, spine.length))

    head = _limb_path(tree, hub_b, head_leaf, None if front_start is None else (pts[-1], spine.rad[-1], 1))
    rig.chain(head, "chest", ["neck", "head"], [0.12, 0.55], [False, True], end="head_end")
    if tail_leaf is not None:
        tail = _limb_path(tree, hub_a, tail_leaf, None if hind_start is None else (pts[0], spine.rad[0], 1))
        rig.chain(tail, "hips", ["tail", "tail1", "tail2"], [0.15, 0.45, 0.72], [False, True, True], end="tail_end")
    for pair, hub, start, part, fr, parent in (
        (front, hub_b, front_start, "front", [0.15, 0.42, 0.72, 0.9], "chest"),
        (hind, hub_a, hind_start, "hind", [0.12, 0.4, 0.7, 0.9], "hips"),
    ):
        for k, side in enumerate(("left", "right")):
            leg = _limb_path(tree, hub, pair[k], None if start is None else start[k])
            names = [f"{side}_{part}_{n}" for n in ("upper_leg", "lower_leg", "foot", "toe")]
            rig.chain(leg, parent, names, fr, [False, True, True, False], end=f"{side}_{part}_toe_end")
    return rig


def _in_tube(a: np.ndarray, b: np.ndarray, skeleton: MeshSkeleton, ratio: float = 0.5, samples: int = 16):
    """Whether segments stay within ``ratio`` times the local radius of the bones of ``skeleton``."""
    q0, q1 = skeleton.bone_segments()
    q0, q1 = q0.astype(np.float64), q1.astype(np.float64)
    child = np.flatnonzero(skeleton.joint_parents >= 0)
    r0 = skeleton.joint_radii[skeleton.joint_parents[child]].astype(np.float64)
    r1 = skeleton.joint_radii[child].astype(np.float64)
    t = np.linspace(0.0, 1.0, samples + 1)
    x = a[:, None, :] + t[None, :, None] * (b - a)[:, None, :]  # [n, samples+1, 3]
    d = q1 - q0
    dd = np.maximum(np.einsum("ij,ij->i", d, d), 1.0e-30)
    u = np.clip(np.einsum("nsk,mk->nsm", x, d) - np.einsum("mk,mk->m", q0, d)[None, None], 0.0, None) / dd
    u = np.clip(u, 0.0, 1.0)
    closest = q0[None, None] + u[..., None] * d[None, None]
    dist = np.linalg.norm(x[:, :, None, :] - closest, axis=-1)
    rad = r0[None, None] + u * (r1 - r0)[None, None]
    return np.all(np.any(dist <= ratio * rad, axis=2), axis=1)


def _repair(rig: _Rig, crosses, diag: float) -> int:
    """Move joints along their paths until no bone crosses the surface; return the number of bad bones left."""
    pos = np.asarray(rig.pos)
    parent = np.asarray(rig.parent)
    bones = np.flatnonzero(parent >= 0)
    children = {j: np.flatnonzero(parent == j) for j in range(len(pos))}
    for _ in range(3):
        bad = bones[crosses(pos[parent[bones]], pos[bones])]
        if len(bad) == 0:
            break
        for j in bad:
            # Try moving the child, then the parent, along its path.
            for k in (j, parent[j]):
                track = rig.track[k]
                if track is None:
                    continue
                path, s0 = track
                cand_s = s0 + np.linspace(-0.15, 0.15, 31) * path.length
                cand_s = cand_s[np.argsort(np.abs(cand_s - s0))]
                cand_s = np.clip(cand_s, 0.0, path.length)
                cand = np.stack([path.at(s)[0] for s in cand_s])
                others = [parent[k]] if parent[k] >= 0 else []
                others += list(children[k])
                ok = np.ones(len(cand), dtype=bool)
                for o in others:
                    ok &= ~crosses(cand, np.repeat(pos[o][None], len(cand), axis=0))
                ok &= np.min([np.linalg.norm(cand - pos[o], axis=1) for o in others], axis=0) > 1.0e-3 * diag
                if ok.any():
                    i = int(np.argmax(ok))
                    pos[k] = cand[i]
                    rig.pos[k] = cand[i]
                    rig.rad[k] = path.at(cand_s[i])[1]
                    rig.track[k] = (path, float(cand_s[i]))
                    break
    bad = bones[crosses(pos[parent[bones]], pos[bones])]
    bad = [j for j in bad if not _inherited(rig, j, crosses)]
    if bad:
        graze = _outside_fraction(pos[parent[bad]], pos[bad], crosses) <= 0.15
        bad = [j for j, g in zip(bad, graze, strict=True) if not g]
    return len(bad)


def _outside_fraction(a: np.ndarray, b: np.ndarray, crosses, samples: int = 20) -> np.ndarray:
    """Upper bound of the fraction of each segment between its first surface hits from either end."""
    t = np.linspace(0.0, 1.0, samples + 1)[1:]
    x = a[:, None] + t[None, :, None] * (b - a)[:, None]
    n = len(a)
    from_a = crosses(np.repeat(a, samples, axis=0), x.reshape(-1, 3)).reshape(n, samples)
    y = b[:, None] + t[None, :, None] * (a - b)[:, None]
    from_b = crosses(np.repeat(b, samples, axis=0), y.reshape(-1, 3)).reshape(n, samples)
    # First sample beyond the hit, from each end.
    ta = np.where(from_a.any(axis=1), t[np.argmax(from_a, axis=1)] - 1.0 / samples, 1.0)
    tb = np.where(from_b.any(axis=1), t[np.argmax(from_b, axis=1)] - 1.0 / samples, 1.0)
    return np.clip(1.0 - ta - tb, 0.0, 1.0) + 2.0 / samples


def _inherited(rig: _Rig, j: int, crosses) -> bool:
    """Whether the path that a bone shortcuts crosses the surface itself."""
    a, b = rig.track[rig.parent[j]], rig.track[j]
    if a is None or b is None or a[0] is not b[0]:
        return False
    path, s0, s1 = a[0], min(a[1], b[1]), max(a[1], b[1])
    inner = path.s[(path.s > s0) & (path.s < s1)]
    pts = np.stack([path.at(s)[0] for s in [s0, *inner, s1]])
    return bool(crosses(pts[:-1], pts[1:]).any())


def fit_skeleton_template(
    vertices,
    indices,
    skeleton: MeshSkeleton,
    *,
    template: str = "auto",
    up_axis=(0.0, 0.0, 1.0),
    prune_ratio: float = 0.1,
    foot_height: float = 0.2,
    device=None,
) -> MeshSkeleton | None:
    """Fit a named biped or quadruped skeleton to a geometric mesh skeleton.

    The tree of ``skeleton``, typically from
    :func:`~newton.geometry.compute_mesh_skeleton`, is simplified by pruning
    side branches shorter than ``prune_ratio`` times its longest path, which
    drops fingers, toes, ears and horns. The remaining ends within
    ``foot_height`` of the bottom of the mesh are feet: two make a biped, four
    a quadruped. The pelvis and chest are placed where the paths of the leg
    and arm (or fore leg) pairs meet, the spine runs between them, and the
    neck, head, tail and limb joints are placed along the paths to the ends
    near anatomical proportions, snapped to bends of the paths such as knees
    and elbows. Left and right follow from ``up_axis`` and the forward
    direction (the direction the toes point for a biped, toward the head for a
    quadruped): left is ``cross(up, forward)``.

    Joint names follow the template, for example ``"hips"``, ``"spine"``,
    ``"chest"``, ``"neck"``, ``"head"``, ``"left_upper_arm"``,
    ``"left_lower_leg"`` for a biped and ``"left_front_upper_leg"``,
    ``"right_hind_foot"``, ``"tail"`` for a quadruped. The root is
    ``"hips"``, and joints ending in ``"_end"`` mark the tips of the end
    bones.

    .. experimental::

    Args:
        vertices: Mesh vertex positions [m], shape [vertex_count, 3].
        indices: Triangle vertex indices, shape [triangle_count, 3] or flat.
        skeleton: Geometric skeleton of the mesh.
        template: ``"biped"``, ``"quadruped"``, or ``"auto"`` to choose by the
            number of feet.
        up_axis: Up direction of the mesh.
        prune_ratio: Side branches shorter than this fraction of the longest
            path through the skeleton are ignored.
        foot_height: Ends below this fraction of the mesh height above its
            lowest point are feet.
        device: Warp device for the inside tests.

    Returns:
        The fitted skeleton with :attr:`~newton.geometry.MeshSkeleton.joint_names`
        set, or ``None`` if ``template`` is ``"auto"`` and the shape matches
        neither template.

    Raises:
        ValueError: If ``template`` is unknown, or if the requested template
            cannot be fitted.
    """
    if template not in _TEMPLATES:
        raise ValueError(f"Unknown skeleton template {template!r}; expected one of {_TEMPLATES}.")
    try:
        return _fit(vertices, indices, skeleton, template, up_axis, prune_ratio, foot_height, device)
    except _FitError as e:
        if template == "auto":
            logger.debug("No skeleton template fits: %s", e)
            return None
        raise ValueError(f"Cannot fit the {template} template: {e}") from e


def _fit(vertices, indices, skeleton, template, up_axis, prune_ratio, foot_height, device) -> MeshSkeleton:
    device = wp.get_device(device)
    v, tris = _as_mesh(vertices, indices)
    up = np.asarray(up_axis, dtype=np.float64).reshape(3)
    if np.linalg.norm(up) < 1.0e-12:
        raise ValueError("up_axis must be nonzero.")
    up = up / np.linalg.norm(up)
    diag = float(np.linalg.norm(np.ptp(v, axis=0)))
    mesh = wp.Mesh(
        points=wp.array(v.astype(np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(tris.reshape(-1).astype(np.int32), dtype=wp.int32, device=device),
    )
    surface_crossing = _segment_crossing_test(mesh, 1.0e-3 * diag, device)

    def rig_radius(points: np.ndarray) -> np.ndarray:
        return _surface_distance(mesh, np.asarray(points, dtype=np.float64), diag, device)

    if skeleton.joint_count < 5:
        raise _FitError("The skeleton has too few joints.")

    def crosses(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # Bones that cross the surface only where the geometric skeleton itself
        # runs close to it are accepted.
        hit = surface_crossing(a, b)
        if hit.any():
            hit[hit] = ~_in_tube(a[hit], b[hit], skeleton)
        return hit

    tree = _Tree(
        np.asarray(skeleton.joint_positions, dtype=np.float64),
        np.asarray(skeleton.joint_radii, dtype=np.float64),
        np.asarray(skeleton.joint_parents),
        crosses,
    )
    tree.prune(prune_ratio * tree.diam)

    height = v @ up
    low, span = float(height.min()), float(np.ptp(height))
    leaves = tree.leaves()
    feet = [j for j in leaves if tree.pos[j] @ up < low + foot_height * span]
    kind = template
    if kind == "auto":
        kind = {2: "biped", 4: "quadruped"}.get(len(feet))
        if kind is None:
            raise _FitError(f"Found {len(feet)} feet; expected 2 (biped) or 4 (quadruped).")
    need = 2 if kind == "biped" else 4
    if len(feet) < need:
        raise _FitError(f"Found {len(feet)} feet; a {kind} needs {need}.")
    feet = sorted(feet, key=lambda j: tree.pos[j] @ up)[:need]

    fit = _fit_biped if kind == "biped" else _fit_quadruped
    rig = fit(tree, feet, up, rig_radius)
    # Legs stand on the feet: they must point downward.
    for name in rig.names:
        if name.endswith("upper_leg"):
            hip = rig.pos[rig.names.index(name)]
            ankle = rig.pos[rig.names.index(name.replace("upper_leg", "foot"))]
            if (hip - ankle) @ up < 0.25 * np.linalg.norm(hip - ankle):
                raise _FitError(f"The {name.replace('_upper_leg', '')} leg does not point downward.")

    pos = np.asarray(rig.pos)
    parent = np.asarray(rig.parent)
    child = np.flatnonzero(parent >= 0)
    if np.min(np.linalg.norm(pos[child] - pos[parent[child]], axis=1)) < 1.0e-3 * diag:
        raise _FitError("The fit produced a zero-length bone.")
    bad = _repair(rig, crosses, diag)
    if bad:
        raise _FitError(f"{bad} bones of the fitted {kind} leave the mesh.")
    logger.debug("Fitted a %s template with %d joints.", kind, len(rig.names))
    return MeshSkeleton(
        joint_positions=np.asarray(rig.pos, dtype=np.float32),
        joint_parents=np.asarray(rig.parent, dtype=np.int32),
        joint_radii=np.asarray(rig.rad, dtype=np.float32),
        joint_names=list(rig.names),
    )
