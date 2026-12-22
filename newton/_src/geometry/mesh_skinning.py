# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Real-time skeletal deformation of triangle meshes on the GPU."""

from __future__ import annotations

from enum import IntEnum

import numpy as np
import warp as wp

from .mesh_rigging import MeshSkeleton

# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


@wp.kernel
def _forward_kinematics_kernel(
    joint_count: int,
    rest_positions: wp.array[wp.vec3],
    parents: wp.array[wp.int32],
    rotations: wp.array[wp.quat],
    root_value: wp.transform,
    root_array: wp.array[wp.transform],
    out_transforms: wp.array[wp.transform],
):
    # Joints are few and parents precede children, so one thread walks the tree.
    root_transform = wp.transform_multiply(root_value, root_array[0])
    for j in range(joint_count):
        p = parents[j]
        if p < 0:
            local = wp.transform(rest_positions[j], rotations[j])
            out_transforms[j] = wp.transform_multiply(root_transform, local)
        else:
            local = wp.transform(rest_positions[j] - rest_positions[p], rotations[j])
            out_transforms[j] = wp.transform_multiply(out_transforms[p], local)


@wp.func
def _skin_point(X: wp.transform, rest: wp.vec3, x: wp.vec3):
    # S_j(x) = X_j * T(-rest_j) x
    return wp.transform_point(X, x - rest)


@wp.kernel
def _linear_blend_kernel(
    rest_vertices: wp.array[wp.vec3],
    joints: wp.array2d[wp.int32],
    weights: wp.array2d[float],
    joint_rest: wp.array[wp.vec3],
    transforms: wp.array[wp.transform],
    out_vertices: wp.array[wp.vec3],
):
    i = wp.tid()
    x = rest_vertices[i]
    acc = wp.vec3(0.0)
    for k in range(joints.shape[1]):
        w = weights[i, k]
        if w > 0.0:
            j = joints[i, k]
            acc += w * _skin_point(transforms[j], joint_rest[j], x)
    out_vertices[i] = acc


@wp.func
def _blend_quaternions(
    i: int,
    joints: wp.array2d[wp.int32],
    weights: wp.array2d[float],
    transforms: wp.array[wp.transform],
):
    """Weighted sum of joint rotations with signs aligned to the first influence."""
    q0 = wp.transform_get_rotation(transforms[joints[i, 0]])
    acc = wp.vec4(0.0)
    for k in range(joints.shape[1]):
        w = weights[i, k]
        if w > 0.0:
            q = wp.transform_get_rotation(transforms[joints[i, k]])
            if wp.dot(q, q0) < 0.0:
                w = -w
            acc += w * wp.vec4(q[0], q[1], q[2], q[3])
    return acc


@wp.kernel
def _dual_quaternion_kernel(
    rest_vertices: wp.array[wp.vec3],
    joints: wp.array2d[wp.int32],
    weights: wp.array2d[float],
    joint_rest: wp.array[wp.vec3],
    transforms: wp.array[wp.transform],
    out_vertices: wp.array[wp.vec3],
):
    i = wp.tid()
    x = rest_vertices[i]
    q0 = wp.transform_get_rotation(transforms[joints[i, 0]])
    real = wp.vec4(0.0)
    dual = wp.vec4(0.0)
    for k in range(joints.shape[1]):
        w = weights[i, k]
        if w > 0.0:
            j = joints[i, k]
            X = transforms[j]
            q = wp.transform_get_rotation(X)
            # Translation of the skinning transform S_j = X_j * T(-rest_j).
            t = wp.transform_point(X, -joint_rest[j])
            if wp.dot(q, q0) < 0.0:
                w = -w
            d = 0.5 * (wp.quat(t[0], t[1], t[2], 0.0) * q)
            real += w * wp.vec4(q[0], q[1], q[2], q[3])
            dual += w * wp.vec4(d[0], d[1], d[2], d[3])
    n = wp.length(real)
    if n < 1.0e-12:
        out_vertices[i] = x
        return
    real = real / n
    dual = dual / n
    qr = wp.quat(real[0], real[1], real[2], real[3])
    qd = wp.quat(dual[0], dual[1], dual[2], dual[3])
    # Translation of a unit dual quaternion: the vector part of 2 * qd * conj(qr).
    tq = 2.0 * (qd * wp.quat_inverse(qr))
    out_vertices[i] = wp.quat_rotate(qr, x) + wp.vec3(tq[0], tq[1], tq[2])


@wp.kernel
def _center_of_rotation_kernel(
    rest_vertices: wp.array[wp.vec3],
    centers: wp.array[wp.vec3],
    joints: wp.array2d[wp.int32],
    weights: wp.array2d[float],
    joint_rest: wp.array[wp.vec3],
    transforms: wp.array[wp.transform],
    out_vertices: wp.array[wp.vec3],
):
    i = wp.tid()
    x = rest_vertices[i]
    c = centers[i]
    acc = wp.vec3(0.0)
    for k in range(joints.shape[1]):
        w = weights[i, k]
        if w > 0.0:
            j = joints[i, k]
            acc += w * _skin_point(transforms[j], joint_rest[j], c)
    qv = _blend_quaternions(i, joints, weights, transforms)
    n = wp.length(qv)
    if n < 1.0e-12:
        out_vertices[i] = x
        return
    q = wp.normalize(wp.quat(qv[0], qv[1], qv[2], qv[3]))
    out_vertices[i] = wp.quat_rotate(q, x - c) + acc


@wp.kernel
def _rotation_centers_kernel(
    rest_vertices: wp.array[wp.vec3],
    joints: wp.array2d[wp.int32],
    weights: wp.array2d[float],
    pair_id: wp.array2d[wp.int32],
    hist_area: wp.array3d[float],
    hist_moment: wp.array3d[wp.vec3],
    sigma: float,
    out_centers: wp.array[wp.vec3],
):
    """Optimized center of rotation per vertex [Le and Hodgins 2016].

    The center is the mean of the triangle centroids weighted by area and by
    the similarity of the triangle's skinning weights to the vertex's. The
    similarity is a sum over joint pairs shared by both; per pair, the
    triangles are pre-accumulated in a histogram over their two weights, and
    the similarity kernel is evaluated at the bin centers.
    """
    i = wp.tid()
    K = joints.shape[1]
    B = hist_area.shape[1]
    inv_b = 1.0 / float(B)
    num = wp.vec3(0.0)
    den = float(0.0)
    for a in range(K):
        wa = weights[i, a]
        if wa <= 0.0:
            continue
        for b in range(a + 1, K):
            wb = weights[i, b]
            if wb <= 0.0:
                continue
            ja = joints[i, a]
            jb = joints[i, b]
            wj = wa
            wk = wb
            if ja > jb:
                wj = wb
                wk = wa
            pid = pair_id[wp.min(ja, jb), wp.max(ja, jb)]
            if pid < 0:
                continue
            for x in range(B):
                cj = (float(x) + 0.5) * inv_b
                for y in range(B):
                    h = hist_area[pid, x, y]
                    if h > 0.0:
                        ck = (float(y) + 0.5) * inv_b
                        e = (wj * ck - wk * cj) / sigma
                        s = wj * wk * wp.exp(-e * e)
                        num += s * hist_moment[pid, x, y]
                        den += s * h
    if den > 1.0e-20:
        out_centers[i] = num / den
    else:
        out_centers[i] = rest_vertices[i]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class MeshSkinning:
    """Deforms a triangle mesh with a skeleton in real time on the GPU.

    The mesh follows the skeleton through per-vertex joint weights, for
    example from :func:`~newton.geometry.compute_mesh_skinning_weights`. A joint
    moves the vertices bound to it rigidly with its frame: in the rest pose,
    every joint frame sits at its rest position with identity rotation, and a
    joint transform ``X_j`` maps a rest vertex ``x`` to
    ``X_j * (x - joint_positions[j])``. The deformed vertex blends these
    positions according to :attr:`method`.

    The rig is precomputed once on construction. At runtime,
    :meth:`compute_joint_transforms` and :meth:`deform` each launch a single
    Warp kernel; with output arrays passed in they neither allocate nor
    synchronize, so a whole animation step can be captured in a CUDA graph.

    .. experimental::

    Example:

        .. code-block:: python

            skeleton = newton.geometry.compute_mesh_skeleton(vertices, indices)
            joints, weights = newton.geometry.compute_mesh_skinning_weights(vertices, indices, skeleton)
            skinning = newton.geometry.MeshSkinning(vertices, indices, skeleton, joints, weights)

            rotations = wp.array(local_rotations, dtype=wp.quat)  # one per joint
            transforms = skinning.compute_joint_transforms(rotations)
            points = skinning.deform(transforms)
    """

    class Method(IntEnum):
        """How the joint transforms are blended per vertex."""

        LINEAR_BLEND = 0
        """Linear blend skinning: average of the transformed positions; fastest, but joints collapse
        when bent or twisted (candy-wrapper artifact)."""

        DUAL_QUATERNION = 1
        """Dual quaternion skinning [Kavan et al. 2008]: no collapse, but joints bulge when bent."""

        CENTER_OF_ROTATION = 2
        """Skinning with optimized centers of rotation [Le and Hodgins 2016]: rotations are blended as
        quaternions about a precomputed center per vertex, which avoids both collapse and bulging."""

    def __init__(
        self,
        rest_vertices,
        indices,
        skeleton: MeshSkeleton,
        influence_joints,
        influence_weights,
        *,
        method: MeshSkinning.Method = Method.CENTER_OF_ROTATION,
        center_sigma: float = 0.1,
        device=None,
    ):
        """Create the deformer and precompute the rotation centers.

        Args:
            rest_vertices: Rest vertex positions [m], shape [vertex_count, 3].
            indices: Triangle vertex indices, shape [triangle_count, 3] or flat.
            skeleton: Skeleton in the rest pose of the mesh.
            influence_joints: Joint index per vertex and influence, shape
                [vertex_count, influence_count].
            influence_weights: Weight per vertex and influence, shape
                [vertex_count, influence_count]; non-negative, summing to one
                per vertex.
            method: Blending method; it can be changed later through
                :attr:`method`.
            center_sigma: Width of the weight-similarity kernel of the
                rotation centers [dimensionless].
            device: Warp device for all arrays and kernels.
        """
        self.device = wp.get_device(device)
        v = np.asarray(rest_vertices, dtype=np.float32).reshape(-1, 3)
        tris = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
        joints = np.asarray(influence_joints, dtype=np.int32)
        weights = np.asarray(influence_weights, dtype=np.float32)
        if joints.shape != weights.shape or joints.ndim != 2 or joints.shape[0] != len(v):
            raise ValueError("Influence joints and weights must both have shape [vertex_count, influence_count].")
        parents = np.asarray(skeleton.joint_parents, dtype=np.int32)
        if np.any(parents >= np.arange(len(parents))):
            raise ValueError("Skeleton joints must be ordered so that every parent precedes its children.")
        if joints.size and (joints.min() < 0 or joints.max() >= len(parents)):
            raise ValueError("Influence joint indices are out of range.")
        # Put the largest weight first (used to align quaternion signs).
        order = np.argsort(-weights, axis=1, kind="stable")
        joints = np.take_along_axis(joints, order, axis=1)
        weights = np.take_along_axis(weights, order, axis=1)

        self._joint_count = len(parents)
        self._method = MeshSkinning.Method(method)
        self.rest_vertices = wp.array(v, dtype=wp.vec3, device=self.device)
        """Rest vertex positions [m], shape [vertex_count]."""
        self.indices = wp.array(tris.reshape(-1), dtype=wp.int32, device=self.device)
        """Flat triangle vertex indices, shape [triangle_count * 3]."""
        self.joint_rest_positions = wp.array(
            np.asarray(skeleton.joint_positions, dtype=np.float32), dtype=wp.vec3, device=self.device
        )
        """Rest joint positions [m], shape [joint_count]."""
        self.joint_parents = wp.array(parents, dtype=wp.int32, device=self.device)
        """Parent joint index per joint, ``-1`` for a root, shape [joint_count]."""
        self.influence_joints = wp.array(joints, dtype=wp.int32, device=self.device)
        """Joint index per vertex and influence, shape [vertex_count, influence_count]."""
        self.influence_weights = wp.array(weights, dtype=float, device=self.device)
        """Weight per vertex and influence, shape [vertex_count, influence_count]."""
        self._identity_root = wp.array([wp.transform_identity()], dtype=wp.transform, device=self.device)
        self.rotation_centers = self._compute_rotation_centers(v, tris, joints, weights, center_sigma)
        """Precomputed center of rotation per vertex [m], shape [vertex_count]."""

    @property
    def joint_count(self) -> int:
        """Number of joints."""
        return self._joint_count

    @property
    def vertex_count(self) -> int:
        """Number of mesh vertices."""
        return self.rest_vertices.shape[0]

    @property
    def method(self) -> MeshSkinning.Method:
        """Blending method used by :meth:`deform`."""
        return self._method

    @method.setter
    def method(self, value: MeshSkinning.Method):
        self._method = MeshSkinning.Method(value)

    def _compute_rotation_centers(self, v, tris, joints, weights, sigma, bins: int = 64) -> wp.array[wp.vec3]:
        n, K = joints.shape
        J = self._joint_count
        if len(tris) == 0 or K < 2:
            return wp.array(v, dtype=wp.vec3, device=self.device)
        # Joint pairs used by some vertex.
        pa, pb = np.triu_indices(K, 1)
        ja, jb = joints[:, pa].reshape(-1), joints[:, pb].reshape(-1)
        both = (weights[:, pa] > 0.0).reshape(-1) & (weights[:, pb] > 0.0).reshape(-1) & (ja != jb)
        lo, hi = np.minimum(ja, jb)[both], np.maximum(ja, jb)[both]
        pairs = np.unique(lo.astype(np.int64) * J + hi)
        if len(pairs) == 0:
            return wp.array(v, dtype=wp.vec3, device=self.device)
        pair_id = np.full((J, J), -1, dtype=np.int32)
        pair_id[pairs // J, pairs % J] = np.arange(len(pairs), dtype=np.int32)

        # Triangle weights: the mean of their vertex weights, as sparse (triangle, joint, weight).
        rows = np.repeat(np.arange(len(tris)), 3 * K)
        cols = joints[tris].reshape(-1)
        vals = weights[tris].reshape(-1).astype(np.float64) / 3.0
        keep = vals > 0.0
        key = rows[keep].astype(np.int64) * J + cols[keep]
        uniq, inv = np.unique(key, return_inverse=True)
        tw = np.bincount(inv, weights=vals[keep])
        tt, tj = uniq // J, uniq % J
        start = np.concatenate([[0], np.cumsum(np.bincount(tt, minlength=len(tris)))])
        counts = np.diff(start)
        # All joint pairs within each triangle (sparse rows are sorted by joint).
        pair_t, pair_a, pair_b = [], [], []
        for c in range(int(counts.max())):
            for d in range(c + 1, int(counts.max())):
                has = counts > d
                pair_t.append(np.nonzero(has)[0])
                pair_a.append(start[:-1][has] + c)
                pair_b.append(start[:-1][has] + d)
        pt, ia, ib = np.concatenate(pair_t), np.concatenate(pair_a), np.concatenate(pair_b)
        pid = pair_id[tj[ia], tj[ib]]
        used = pid >= 0
        pt, ia, ib, pid = pt[used], ia[used], ib[used], pid[used]

        p = v[tris].astype(np.float64)
        centroid = p.mean(axis=1)
        area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        bx = np.minimum((tw[ia] * bins).astype(np.int64), bins - 1)
        by = np.minimum((tw[ib] * bins).astype(np.int64), bins - 1)
        cell = (pid.astype(np.int64) * bins + bx) * bins + by
        mass = area[pt] * tw[ia] * tw[ib]
        size = len(pairs) * bins * bins
        h_area = np.bincount(cell, weights=mass, minlength=size)
        h_moment = np.stack([np.bincount(cell, weights=mass * centroid[pt, a], minlength=size) for a in range(3)], 1)

        dev = self.device
        out = wp.zeros(n, dtype=wp.vec3, device=dev)
        wp.launch(
            _rotation_centers_kernel,
            dim=n,
            inputs=[
                self.rest_vertices,
                self.influence_joints,
                self.influence_weights,
                wp.array(pair_id, dtype=wp.int32, device=dev),
                wp.array(h_area.reshape(len(pairs), bins, bins).astype(np.float32), dtype=float, device=dev),
                wp.array(h_moment.reshape(len(pairs), bins, bins, 3).astype(np.float32), dtype=wp.vec3, device=dev),
                float(sigma),
            ],
            outputs=[out],
            device=dev,
        )
        return out

    def rest_joint_rotations(self) -> wp.array[wp.quat]:
        """Return identity local rotations for all joints (the rest pose).

        Returns:
            Array of identity quaternions, shape [joint_count].
        """
        return wp.array(np.tile([0.0, 0.0, 0.0, 1.0], (self._joint_count, 1)), dtype=wp.quat, device=self.device)

    def compute_joint_transforms(
        self,
        joint_rotations: wp.array[wp.quat],
        root_transform: wp.transform | wp.array[wp.transform] | None = None,
        out_transforms: wp.array[wp.transform] | None = None,
    ) -> wp.array[wp.transform]:
        """Compute world joint transforms from local joint rotations (forward kinematics).

        Each joint rotates about its rest position relative to its parent; the
        root transform places the skeleton in the world. With
        ``out_transforms`` given, this launches one kernel and can be captured
        in a CUDA graph; pass the root transform as a device array to change it
        between graph launches.

        Args:
            joint_rotations: Rotation of each joint relative to its parent,
                shape [joint_count]; identity gives the rest pose.
            root_transform: World transform applied to root joints, either a
                value or a device array of shape [1]; identity by default.
            out_transforms: Output array, shape [joint_count]; allocated if
                ``None``.

        Returns:
            World transform of each joint frame, for :meth:`deform`.
        """
        if joint_rotations.shape[0] != self._joint_count:
            raise ValueError(f"Expected {self._joint_count} joint rotations, got {joint_rotations.shape[0]}.")
        if out_transforms is None:
            out_transforms = wp.empty(self._joint_count, dtype=wp.transform, device=self.device)
        if root_transform is None:
            root_value, root_array = wp.transform_identity(), self._identity_root
        elif isinstance(root_transform, wp.array):
            if root_transform.shape != (1,) or root_transform.dtype != wp.transform:
                raise ValueError("A root transform array must have shape [1] and dtype wp.transform.")
            root_value, root_array = wp.transform_identity(), root_transform
        else:
            root_value, root_array = wp.transform(*root_transform), self._identity_root
        wp.launch(
            _forward_kinematics_kernel,
            dim=1,
            inputs=[
                self._joint_count,
                self.joint_rest_positions,
                self.joint_parents,
                joint_rotations,
                root_value,
                root_array,
            ],
            outputs=[out_transforms],
            device=self.device,
        )
        return out_transforms

    def deform(
        self,
        joint_transforms: wp.array[wp.transform],
        out_vertices: wp.array[wp.vec3] | None = None,
    ) -> wp.array[wp.vec3]:
        """Deform the mesh for the given joint transforms.

        With ``out_vertices`` given, this launches one kernel and can be
        captured in a CUDA graph (one graph per :attr:`method`).

        Args:
            joint_transforms: World transform of each joint frame, shape
                [joint_count], for example from
                :meth:`compute_joint_transforms`. The rest pose has the joint
                rest positions as translations and identity rotations.
            out_vertices: Output array, shape [vertex_count]; allocated if
                ``None``.

        Returns:
            Deformed vertex positions [m].
        """
        if joint_transforms.shape[0] != self._joint_count:
            raise ValueError(f"Expected {self._joint_count} joint transforms, got {joint_transforms.shape[0]}.")
        if out_vertices is None:
            out_vertices = wp.empty(self.vertex_count, dtype=wp.vec3, device=self.device)
        common = [self.influence_joints, self.influence_weights, self.joint_rest_positions, joint_transforms]
        if self._method == MeshSkinning.Method.LINEAR_BLEND:
            kernel, inputs = _linear_blend_kernel, [self.rest_vertices, *common]
        elif self._method == MeshSkinning.Method.DUAL_QUATERNION:
            kernel, inputs = _dual_quaternion_kernel, [self.rest_vertices, *common]
        else:
            kernel, inputs = _center_of_rotation_kernel, [self.rest_vertices, self.rotation_centers, *common]
        wp.launch(kernel, dim=self.vertex_count, inputs=inputs, outputs=[out_vertices], device=self.device)
        return out_vertices

    def compute_normals(
        self,
        points: wp.array[wp.vec3],
        out_normals: wp.array[wp.vec3] | None = None,
    ) -> wp.array[wp.vec3]:
        """Compute smooth, area-weighted unit vertex normals of the deformed mesh.

        With ``out_normals`` given, this neither allocates nor synchronizes and
        can be captured in a CUDA graph.

        Args:
            points: Deformed vertex positions [m], shape [vertex_count], for
                example from :meth:`deform`.
            out_normals: Output array, shape [vertex_count]; allocated if
                ``None``.

        Returns:
            Unit vertex normals.
        """
        from ..utils.mesh import compute_vertex_normals  # noqa: PLC0415

        if out_normals is None:
            out_normals = wp.empty(self.vertex_count, dtype=wp.vec3, device=self.device)
        return compute_vertex_normals(points, self.indices, out_normals, device=self.device)
