# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Smooth automatic skinning weights by repeated bone heat diffusion on the surface.

Bone heat [Baran and Popovic 2007] solves, per joint, the screened Poisson
equation ``(L + H) w = H p`` on the surface: ``L`` is the cotangent
Laplacian, ``p`` pulls every vertex toward its closest visible bone and ``H``
is the attachment strength, proportional to the inverse squared distance to
that bone. The weights are non-negative, sum to one and are smooth away from
the sources, but only C0 where the closest bone changes (at joints, between
limbs): the posed surface creases there.

Bounded biharmonic weights [Jacobson et al. 2011], also in their mesh-free
form [Dodik et al. 2025], minimize the squared Laplacian instead, which makes
the weights C1. They need a volume discretization (a tetrahedral mesh, or
ray-traced samples of the interior), and on the surface alone the biharmonic
energy overshoots: the clamped negative lobes create new creases.

This module keeps the surface-only bone heat operator and applies it twice::

    (L + H) w1 = H p,    (L + H) w2 = H w1

The composed filter decays like the screened biharmonic one, so ``w2`` is C1
across the source discontinuities, yet both solves are M-matrix systems: the
weights stay non-negative and sum to one without clamping, and each solve
converges as fast as bone heat. The attachment fades out within a joint radius
of every articulated joint, where assigning a vertex to the parent or the
child bone is ambiguous, so the weights blend there by diffusion alone.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from .mesh_rigging import MeshSkeleton, _as_mesh, _components, _csr, _edges, _refine, _solve_spd_columns

_MIN_CONFIDENCE = 0.05
"""Attachment strength kept at articulated joints, as a fraction of the full strength."""


@wp.func
def _segment_parameter(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    ab = b - a
    return wp.clamp(wp.dot(p - a, ab) / wp.max(wp.dot(ab, ab), 1.0e-20), 0.0, 1.0)


@wp.func
def _end_confidence(s: float, blend: float):
    # Smooth ramp from 0 at an articulated joint to 1 at ``blend`` along the bone.
    if blend <= 0.0:
        return 1.0
    x = wp.clamp(s / blend, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@wp.kernel
def _bone_attachment_kernel(
    mesh: wp.uint64,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    seg_a: wp.array[wp.vec3],
    seg_b: wp.array[wp.vec3],
    seg_handle: wp.array[wp.int32],
    seg_blend_a: wp.array[float],
    seg_blend_b: wp.array[float],
    offset: float,
    use_visibility: int,
    dist: wp.array[float],
    confidence: wp.array[float],
    source: wp.array2d[float],
):
    v = wp.tid()
    p = points[v] - normals[v] * offset
    seg_count = seg_a.shape[0]
    best = float(1.0e30)
    for s in range(seg_count):
        a = seg_a[s]
        d = a + (seg_b[s] - a) * _segment_parameter(p, a, seg_b[s]) - p
        dd = wp.length(d)
        if dd >= best:
            continue
        if use_visibility != 0 and dd > offset:
            if wp.mesh_query_ray_anyhit(mesh, p, d / dd, dd - offset):
                continue
        best = dd
    if best >= 1.0e29:
        dist[v] = 0.0
        confidence[v] = 0.0
        return
    best = wp.max(best, offset)
    dist[v] = best
    # Share the source among the visible bones nearly as close as the closest one, with weights
    # falling smoothly to zero at 25 % farther, and blend their attachment confidences alike.
    band = 0.25 * best
    total = float(0.0)
    conf = float(0.0)
    for _pass in range(2):
        for s in range(seg_count):
            a = seg_a[s]
            ab = seg_b[s] - a
            t = _segment_parameter(p, a, seg_b[s])
            d = a + ab * t - p
            dd = wp.max(wp.length(d), offset)
            if dd >= best + band:
                continue
            if use_visibility != 0 and dd > offset:
                if wp.mesh_query_ray_anyhit(mesh, p, wp.normalize(d), dd - offset):
                    continue
            x = wp.clamp((best + band - dd) / band, 0.0, 1.0)
            w = x * x * (3.0 - 2.0 * x)
            if _pass == 0:
                total += w
            else:
                h = seg_handle[s]
                source[v, h] = source[v, h] + w / total
                length = wp.length(ab)
                c = _end_confidence(t * length, seg_blend_a[s]) * _end_confidence((1.0 - t) * length, seg_blend_b[s])
                conf += c * w / total
    confidence[v] = conf


def _truncate(w: np.ndarray, handle_joints: np.ndarray, max_influences: int, min_weight: float):
    """Keep the ``max_influences`` largest weights per vertex without creating jumps over the surface."""
    columns = w.shape[1]
    k = min(max_influences, columns)
    order = np.argsort(-w, axis=1, kind="stable")
    top = order[:, :k]
    top_w = np.take_along_axis(w, top, axis=1)
    # Lower the kept weights by the largest dropped one (and by the negligible-weight threshold),
    # so that a joint fades out before it is replaced in the top k. The largest weight stays positive.
    dropped = np.take_along_axis(w, order[:, k : k + 1], axis=1) if k < columns else np.zeros((len(w), 1))
    cut = np.minimum(np.maximum(dropped, min_weight), 0.5 * top_w[:, :1])
    top_w = np.maximum(top_w - cut, 0.0)
    top_w /= np.maximum(top_w.sum(axis=1, keepdims=True), 1.0e-12)
    joints = handle_joints[top].astype(np.int32)
    weights = top_w.astype(np.float32)
    if k < max_influences:
        pad = max_influences - k
        joints = np.pad(joints, ((0, 0), (0, pad)), constant_values=int(handle_joints[0]))
        weights = np.pad(weights, ((0, 0), (0, pad)))
    return joints, weights


def compute_mesh_skinning_weights_smooth(
    vertices,
    indices,
    skeleton: MeshSkeleton,
    *,
    max_influences: int = 8,
    min_weight: float = 0.01,
    refine_edge: float = 0.02,
    smoothing_passes: int = 2,
    stiffness: float = 2.0,
    joint_blend: float = 1.0,
    max_iterations: int = 2000,
    tolerance: float = 1.0e-5,
    device=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth skinning weights for a mesh and skeleton by repeated bone heat diffusion.

    Every joint with at least one child owns the bones to its children. Each
    vertex is attached to the closest bone that it can see through the
    interior, with a strength that decays with the squared distance and fades
    out around articulated joints. The attachment sources are diffused over
    the surface ``smoothing_passes`` times with the same screened Poisson
    operator, which makes the weights smooth (C1 for two passes) where the
    closest bone changes, unlike single-pass bone heat [Baran and Popovic
    2007]. The weights are non-negative and sum to one. Mesh parts that see
    no bone are bound to their closest bone regardless of visibility.

    .. experimental::

    Args:
        vertices: Mesh vertex positions [m], shape [vertex_count, 3].
        indices: Triangle vertex indices, shape [triangle_count, 3] or flat.
        skeleton: Skeleton embedded in the mesh, for example from
            :func:`~newton.geometry.compute_mesh_skeleton`.
        max_influences: Number of joints kept per vertex.
        min_weight: Weights below this value are removed. Kept weights are
            lowered by this value or by the largest removed weight, whichever
            is larger, and renormalized, so that the weights stay continuous
            over the surface.
        refine_edge: Coarse meshes are subdivided internally until 90% of the
            edges are at most this fraction of the bounding-box diagonal long
            (up to 200k triangles); the weights of the input vertices are
            returned.
        smoothing_passes: Number of diffusion passes; 1 is plain bone heat.
        stiffness: Attachment strength per pass, as a multiple of the inverse
            squared distance to the bone [dimensionless]. Larger values give
            narrower transitions; two passes at 2 spread about as far as one
            pass at 1.
        joint_blend: Length of the region on each side of an articulated
            joint in which the attachment fades out, as a multiple of the
            joint radius [dimensionless]; 0 disables the fade.
        max_iterations: Conjugate-gradient iteration limit per pass.
        tolerance: Relative residual at which each solve stops.
        device: Warp device for the computations.

    Returns:
        Joint indices and weights per vertex, each of shape
        [vertex_count, max_influences]. Weights are non-negative and sum to
        one per vertex; unused slots have weight zero.
    """
    if smoothing_passes < 1:
        raise ValueError("smoothing_passes must be at least 1.")
    device = wp.get_device(device)
    v, tris = _as_mesh(vertices, indices)
    input_count = len(v)
    v, tris = _refine(v, tris, refine_edge * float(np.linalg.norm(np.ptp(v, axis=0))))
    n = len(v)
    parents = np.asarray(skeleton.joint_parents)
    joints = np.asarray(skeleton.joint_positions, dtype=np.float64)
    radii = np.asarray(skeleton.joint_radii, dtype=np.float64)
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
    fn = np.cross(e01, e02)
    area2 = np.linalg.norm(fn, axis=1)
    edges, side_edge = _edges(tris)
    cot_w = np.zeros(len(edges))
    for k in range(3):
        a, b, o = tris[:, k], tris[:, (k + 1) % 3], tris[:, (k + 2) % 3]
        cot = np.einsum("ij,ij->i", v[a] - v[o], v[b] - v[o]) / np.maximum(area2, 1.0e-30)
        np.add.at(cot_w, side_edge[:, k], 0.5 * np.clip(cot, 0.0, 1.0e3))
    mass = np.zeros(n)
    for k in range(3):
        np.add.at(mass, tris[:, k], area2 / 6.0)
    mean_edge = float(np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1).mean())
    mass = np.maximum(mass, 1.0e-6 * mean_edge**2)

    # Bone attachment: source, distance and confidence per vertex.
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1.0e-30)
    mesh = wp.Mesh(
        points=wp.array(v.astype(np.float32), dtype=wp.vec3, device=device),
        indices=wp.array(tris.reshape(-1).astype(np.int32), dtype=wp.int32, device=device),
    )
    start, end = parents[children], children
    # A bone end is articulated where the bones of another joint meet it: at its start unless the
    # start joint is the root, at its end if the end joint has bones of its own.
    has_children = np.zeros(skeleton.joint_count, dtype=bool)
    has_children[start] = True
    blend_a = np.where(parents[start] >= 0, joint_blend * radii[start], 0.0)
    blend_b = np.where(has_children[end], joint_blend * radii[end], 0.0)
    # Keep a fully attached core on every bone, so that every joint dominates somewhere.
    length = np.linalg.norm(joints[end] - joints[start], axis=1)
    shrink = np.minimum(1.0, 0.7 * length / np.maximum(blend_a + blend_b, 1.0e-12))
    blend_a *= shrink
    blend_b *= shrink

    def warr(a, dtype=float):
        return wp.array(np.asarray(a), dtype=dtype, device=device)

    seg_inputs = [
        warr(joints[start].astype(np.float32), wp.vec3),
        warr(joints[end].astype(np.float32), wp.vec3),
        warr(handle_of_joint[start].astype(np.int32), wp.int32),
        warr(blend_a.astype(np.float32)),
        warr(blend_b.astype(np.float32)),
    ]
    points_wp = warr(v.astype(np.float32), wp.vec3)
    normals_wp = warr(vn.astype(np.float32), wp.vec3)
    offset = 1.0e-3 * mean_edge

    def attach(use_visibility: int):
        dist = wp.zeros(n, dtype=float, device=device)
        conf = wp.zeros(n, dtype=float, device=device)
        src = wp.zeros((n, columns), dtype=float, device=device)
        wp.launch(
            _bone_attachment_kernel,
            dim=n,
            inputs=[mesh.id, points_wp, normals_wp, *seg_inputs, offset, use_visibility],
            outputs=[dist, conf, src],
            device=device,
        )
        return [a.numpy().astype(np.float64) for a in (dist, conf, src)]

    dist, conf, src = attach(1)
    # Connected parts that see no bone at all are attached regardless of visibility.
    vcomp = _components(n, edges)
    lit = np.bincount(vcomp, weights=(dist > 0.0).astype(np.float64), minlength=int(vcomp.max()) + 1)
    dark = lit[vcomp] == 0.0
    if dark.any():
        dist_nv, conf_nv, src_nv = attach(0)
        dist[dark], conf[dark], src[dark] = dist_nv[dark], conf_nv[dark], src_nv[dark]

    # (L + M H) w_k = M H w_{k-1}, w_0 = p
    attached = dist > 0.0
    strength = np.zeros(n)
    c = _MIN_CONFIDENCE + (1.0 - _MIN_CONFIDENCE) * conf[attached]
    strength[attached] = stiffness * mass[attached] * c / dist[attached] ** 2
    row, col, off = _csr(n, edges, -cot_w)
    diag = np.zeros(n)
    np.add.at(diag, edges[:, 0], cot_w)
    np.add.at(diag, edges[:, 1], cot_w)
    diag = np.maximum(diag + strength, 1.0e-12)
    w = src
    for _ in range(smoothing_passes):
        w = _solve_spd_columns(row, col, off, diag, strength[:, None] * w, device, max_iterations, tolerance)
    w = np.clip(w[:input_count], 0.0, None)
    w_sum = w.sum(axis=1, keepdims=True)
    w = np.where(w_sum > 1.0e-12, w / np.maximum(w_sum, 1.0e-12), 1.0 / columns)
    return _truncate(w, handle_joints, max_influences, min_weight)
