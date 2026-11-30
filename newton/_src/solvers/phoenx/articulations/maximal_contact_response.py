# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Factored contact mobility and impulse response for maximal joint trees."""

from __future__ import annotations

import numpy as np
import warp as wp

from newton._src.solvers.phoenx.articulations.maximal_projector import (
    _TREE_WIDTH,
    MaximalTreeProjector,
    MaximalTreeProjectorData,
    _shift_from_parent,
    _shift_to_parent,
    _solve_spd6,
    _sync_tree_lanes,
)
from newton._src.solvers.phoenx.body import BodyContainer
from newton._src.solvers.phoenx.helpers.lane_collectives import sync_block


@wp.func
def _inverse_spd6(matrix: wp.spatial_matrixf):
    result = wp.spatial_matrixf(0.0)
    for column in range(6):
        basis = wp.spatial_vectorf(0.0)
        basis[column] = wp.float32(1.0)
        solution = _solve_spd6(matrix, basis)
        for row in range(6):
            result[row, column] = solution[row]
    return result


@wp.struct
class MaximalContactResponseData:
    body_articulation: wp.array[wp.int32]
    body_lane: wp.array[wp.int32]
    conditional_map: wp.array2d[wp.spatial_matrixf]
    mobility: wp.array2d[wp.spatial_matrixf]
    impulse: wp.array2d[wp.spatial_vectorf]
    contact_active: wp.array[wp.int32]
    rhs: wp.array2d[wp.spatial_vectorf]
    parent_rhs: wp.array2d[wp.spatial_vectorf]
    velocity: wp.array2d[wp.spatial_vectorf]
    joint_velocity: wp.array2d[wp.float32]
    delassus_dirty: wp.array[wp.int32]
    """Per tree, whether its cached contact-space Delassus block is stale (set by every mobility update)."""


@wp.func
def _offset_wrench(
    point: wp.vec3f,
    direction: wp.vec3f,
):
    lever = point
    torque = wp.cross(lever, direction)
    return wp.spatial_vectorf(
        direction[0],
        direction[1],
        direction[2],
        torque[0],
        torque[1],
        torque[2],
    )


@wp.func
def _point_wrench(
    bodies: BodyContainer,
    body: wp.int32,
    point: wp.vec3f,
    direction: wp.vec3f,
):
    lever = point - bodies.position[body]
    torque = wp.cross(lever, direction)
    return wp.spatial_vectorf(
        direction[0],
        direction[1],
        direction[2],
        torque[0],
        torque[1],
        torque[2],
    )


@wp.func
def maximal_contact_wrench_cross_mobility(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    bodies: BodyContainer,
    body0: wp.int32,
    point0: wp.vec3f,
    direction0: wp.vec3f,
    body1: wp.int32,
    point1: wp.vec3f,
    direction1: wp.vec3f,
):
    """Return one bilinear block of the joint-constrained mobility."""
    if body0 < wp.int32(0) or body1 < wp.int32(0):
        return wp.float32(0.0)
    articulation = response.body_articulation[body0]
    if articulation < wp.int32(0) or response.body_articulation[body1] != articulation:
        return wp.float32(0.0)

    node0 = response.body_lane[body0]
    node1 = response.body_lane[body1]
    wrench0 = _point_wrench(bodies, body0, point0, direction0)
    wrench1 = _point_wrench(bodies, body1, point1, direction1)
    if node0 == node1:
        return wp.dot(wrench0, response.mobility[articulation, node0] @ wrench1)

    depth0 = tree.depth[articulation, node0]
    depth1 = tree.depth[articulation, node1]
    while depth0 > depth1:
        wrench0 = wp.transpose(response.conditional_map[articulation, node0]) @ wrench0
        node0 = tree.parent[articulation, node0]
        depth0 -= wp.int32(1)
    while depth1 > depth0:
        wrench1 = wp.transpose(response.conditional_map[articulation, node1]) @ wrench1
        node1 = tree.parent[articulation, node1]
        depth1 -= wp.int32(1)
    while node0 != node1:
        wrench0 = wp.transpose(response.conditional_map[articulation, node0]) @ wrench0
        wrench1 = wp.transpose(response.conditional_map[articulation, node1]) @ wrench1
        node0 = tree.parent[articulation, node0]
        node1 = tree.parent[articulation, node1]
    return wp.dot(wrench0, response.mobility[articulation, node0] @ wrench1)


@wp.func
def maximal_contact_point_impulse_velocity(
    response: MaximalContactResponseData,
    body: wp.int32,
    point_offset: wp.vec3f,
    impulse_offset: wp.vec3f,
    impulse: wp.vec3f,
):
    """Return the exact constrained point velocity from a same-body impulse."""
    articulation = response.body_articulation[body]
    lane = response.body_lane[body]
    torque = wp.cross(impulse_offset, impulse)
    wrench = wp.spatial_vectorf(
        impulse[0],
        impulse[1],
        impulse[2],
        torque[0],
        torque[1],
        torque[2],
    )
    velocity = response.mobility[articulation, lane] @ wrench
    return wp.spatial_top(velocity) + wp.cross(wp.spatial_bottom(velocity), point_offset)


@wp.func
def maximal_contact_pair_cross_inverse_mass_offsets(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    bodies: BodyContainer,
    body0: wp.int32,
    offset0: wp.vec3f,
    direction00: wp.vec3f,
    direction01: wp.vec3f,
    body1: wp.int32,
    offset1: wp.vec3f,
    direction10: wp.vec3f,
    direction11: wp.vec3f,
):
    """Return paired-row mobility using the prepared center-of-mass offsets."""
    articulation0 = wp.int32(-1)
    articulation1 = wp.int32(-1)
    node0 = wp.int32(-1)
    node1 = wp.int32(-1)
    wrench00 = wp.spatial_vectorf(0.0)
    wrench01 = wp.spatial_vectorf(0.0)
    wrench10 = wp.spatial_vectorf(0.0)
    wrench11 = wp.spatial_vectorf(0.0)
    if body0 >= wp.int32(0):
        articulation0 = response.body_articulation[body0]
        node0 = response.body_lane[body0]
        if articulation0 >= wp.int32(0):
            wrench00 = _offset_wrench(offset0, direction00)
            wrench01 = _offset_wrench(offset0, direction01)
    if body1 >= wp.int32(0):
        articulation1 = response.body_articulation[body1]
        node1 = response.body_lane[body1]
        if articulation1 >= wp.int32(0):
            wrench10 = _offset_wrench(offset1, direction10)
            wrench11 = _offset_wrench(offset1, direction11)

    result = wp.float32(0.0)
    if articulation0 >= wp.int32(0) and articulation0 == articulation1:
        # Each traversed joint contributes an independent conditional mobility.
        # At the common ancestor, combine the wrenches before applying its
        # mobility. Internal contacts then cancel common floating-root motion
        # before any large quadratic terms are formed.
        while node0 != node1:
            if tree.depth[articulation0, node0] >= tree.depth[articulation0, node1]:
                motion = tree.motion[articulation0, node0]
                result += tree.inverse_d[articulation0, node0] * wp.dot(motion, wrench00) * wp.dot(motion, wrench01)
                mapping = wp.transpose(response.conditional_map[articulation0, node0])
                wrench00 = mapping @ wrench00
                wrench01 = mapping @ wrench01
                node0 = tree.parent[articulation0, node0]
            else:
                motion = tree.motion[articulation0, node1]
                result += tree.inverse_d[articulation0, node1] * wp.dot(motion, wrench10) * wp.dot(motion, wrench11)
                mapping = wp.transpose(response.conditional_map[articulation0, node1])
                wrench10 = mapping @ wrench10
                wrench11 = mapping @ wrench11
                node1 = tree.parent[articulation0, node1]
        result += wp.dot(wrench00 + wrench10, response.mobility[articulation0, node0] @ (wrench01 + wrench11))
    else:
        if articulation0 >= wp.int32(0):
            result += wp.dot(wrench00, response.mobility[articulation0, node0] @ wrench01)
        if articulation1 >= wp.int32(0):
            result += wp.dot(wrench10, response.mobility[articulation1, node1] @ wrench11)
    return result


@wp.func
def maximal_contact_pair_cross_inverse_mass(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    bodies: BodyContainer,
    body0: wp.int32,
    point0: wp.vec3f,
    direction00: wp.vec3f,
    direction01: wp.vec3f,
    body1: wp.int32,
    point1: wp.vec3f,
    direction10: wp.vec3f,
    direction11: wp.vec3f,
):
    offset0 = point0
    offset1 = point1
    if body0 >= 0:
        offset0 -= bodies.position[body0]
    if body1 >= 0:
        offset1 -= bodies.position[body1]
    return maximal_contact_pair_cross_inverse_mass_offsets(
        tree,
        response,
        bodies,
        body0,
        offset0,
        direction00,
        direction01,
        body1,
        offset1,
        direction10,
        direction11,
    )


@wp.func
def maximal_contact_pair_inverse_mass(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    bodies: BodyContainer,
    body0: wp.int32,
    point0: wp.vec3f,
    direction0: wp.vec3f,
    body1: wp.int32,
    point1: wp.vec3f,
    direction1: wp.vec3f,
):
    """Return the nonnegative tree-constrained response of a two-body row."""
    return maximal_contact_pair_cross_inverse_mass(
        tree, response, bodies, body0, point0, direction0, direction0, body1, point1, direction1, direction1
    )


@wp.func
def _conditional_mobility(
    motion: wp.spatial_vectorf,
    articulated_motion: wp.spatial_vectorf,
    inverse_d: wp.float32,
    shift: wp.vec3f,
    parent_mobility: wp.spatial_matrixf,
):
    """Return a joint's conditional map ``G`` and its body's mobility ``G M G^T + d s s^T``.

    With the shift transform ``T`` (identity but ``skew(shift)`` in its upper
    right block), the motion ``s``, ``u = A s`` and ``d = 1 / (s^T u)``,
    ``G = (I - d s u^T) T = T - s w^T`` for ``w = d T^T u``. Both congruences
    then reduce to block shifts and rank-one updates instead of four general
    6x6 products; ``M`` is the symmetric parent mobility.
    """
    skew = wp.skew(shift)
    u_top = wp.vec3f(articulated_motion[0], articulated_motion[1], articulated_motion[2])
    u_bottom = wp.vec3f(articulated_motion[3], articulated_motion[4], articulated_motion[5])
    w_bottom = inverse_d * (wp.transpose(skew) @ u_top + u_bottom)
    w = wp.spatial_vectorf(
        inverse_d * u_top[0], inverse_d * u_top[1], inverse_d * u_top[2], w_bottom[0], w_bottom[1], w_bottom[2]
    )
    mapping = wp.spatial_matrixf(0.0)
    for row in range(6):
        mapping[row, row] = wp.float32(1.0)
    for row in range(3):
        for column in range(3):
            mapping[row, column + 3] = skew[row, column]
    mapping = mapping - wp.outer(motion, w)
    # G M = T M - s (M w)^T: T M adds skew times the lower rows to the upper rows.
    shifted = parent_mobility
    for row in range(3):
        for column in range(6):
            shifted[row, column] = (
                parent_mobility[row, column]
                + skew[row, 0] * parent_mobility[3, column]
                + skew[row, 1] * parent_mobility[4, column]
                + skew[row, 2] * parent_mobility[5, column]
            )
    left = shifted - wp.outer(motion, parent_mobility @ w)
    # (G M) G^T = (G M) T^T - (G M w) s^T.
    result = left
    for row in range(6):
        for column in range(3):
            result[row, column] = (
                left[row, column]
                + left[row, 3] * skew[column, 0]
                + left[row, 4] * skew[column, 1]
                + left[row, 5] * skew[column, 2]
            )
    return mapping, result - wp.outer(left @ w, motion) + inverse_d * wp.outer(motion, motion)


@wp.kernel(enable_backward=False)
def _compute_maximal_contact_mobility_kernel(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    skip_unchanged: wp.bool,
    root_only: wp.bool,
):
    tid = wp.tid()
    articulation = tid // wp.int32(_TREE_WIDTH)
    lane = tid - articulation * wp.int32(_TREE_WIDTH)
    if skip_unchanged and tree.refactor[articulation] == wp.int32(0):
        return
    if root_only:
        if lane == wp.int32(0):
            response.mobility[articulation, lane] = _inverse_spd6(tree.articulated[articulation, lane])
        return
    body_count = tree.body_count[articulation]
    max_depth = tree.max_depth[articulation]

    identity = wp.spatial_matrixf(0.0)
    for diagonal in range(6):
        identity[diagonal, diagonal] = wp.float32(1.0)
    if lane == wp.int32(0):
        response.delassus_dirty[articulation] = wp.int32(1)
        response.mobility[articulation, lane] = _inverse_spd6(tree.articulated[articulation, lane])
        response.conditional_map[articulation, lane] = identity
    sync_block()

    current_depth = wp.int32(1)
    while current_depth <= max_depth:
        if lane < body_count and tree.depth[articulation, lane] == current_depth:
            mapping, mobility = _conditional_mobility(
                tree.motion[articulation, lane],
                tree.articulated_motion[articulation, lane],
                tree.inverse_d[articulation, lane],
                tree.shift[articulation, lane],
                response.mobility[articulation, tree.parent[articulation, lane]],
            )
            response.conditional_map[articulation, lane] = mapping
            response.mobility[articulation, lane] = mobility
        sync_block()
        current_depth += wp.int32(1)


@wp.func
def apply_maximal_contact_impulse_thread(
    articulation: wp.int32,
    lane: wp.int32,
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    tree_width: wp.int32,
    start_depth: wp.int32,
):
    """Propagate ``response.impulse`` through the tree into body velocity changes.

    Lanes below ``start_depth`` carry no impulse, so the upward pass starts there.
    """
    body_count = tree.body_count[articulation]
    max_depth = tree.max_depth[articulation]

    if lane < body_count:
        response.rhs[articulation, lane] = wp.spatial_vectorf(0.0)
        response.parent_rhs[articulation, lane] = wp.spatial_vectorf(0.0)
        response.velocity[articulation, lane] = wp.spatial_vectorf(0.0)
        response.joint_velocity[articulation, lane] = wp.float32(0.0)
    _sync_tree_lanes(tree_width)

    current_depth = wp.min(max_depth, start_depth)
    while current_depth >= wp.int32(0):
        if lane < body_count and tree.depth[articulation, lane] == current_depth:
            rhs = response.impulse[articulation, lane]
            begin = tree.child_start[articulation, lane]
            end = tree.child_start[articulation, lane + wp.int32(1)]
            for cursor in range(begin, end):
                rhs += response.parent_rhs[articulation, tree.child_index[articulation, cursor]]
            response.rhs[articulation, lane] = rhs
            if lane != wp.int32(0):
                motion = tree.motion[articulation, lane]
                u = tree.articulated_motion[articulation, lane]
                projected_rhs = rhs - tree.inverse_d[articulation, lane] * wp.dot(motion, rhs) * u
                response.parent_rhs[articulation, lane] = _shift_to_parent(
                    projected_rhs, tree.shift[articulation, lane]
                )
        _sync_tree_lanes(tree_width)
        current_depth -= wp.int32(1)

    if lane == wp.int32(0):
        response.velocity[articulation, lane] = response.mobility[articulation, lane] @ response.rhs[articulation, lane]
    _sync_tree_lanes(tree_width)

    current_depth = wp.int32(1)
    while current_depth <= max_depth:
        if lane < body_count and tree.depth[articulation, lane] == current_depth:
            base = _shift_from_parent(
                response.velocity[articulation, tree.parent[articulation, lane]], tree.shift[articulation, lane]
            )
            motion = tree.motion[articulation, lane]
            # s^T A v = (A s)^T v: the stored articulated motion replaces the 6x6 inertia.
            joint_velocity = tree.inverse_d[articulation, lane] * (
                wp.dot(motion, response.rhs[articulation, lane])
                - wp.dot(tree.articulated_motion[articulation, lane], base)
            )
            response.joint_velocity[articulation, lane] = joint_velocity
            response.velocity[articulation, lane] = base + joint_velocity * motion
        _sync_tree_lanes(tree_width)
        current_depth += wp.int32(1)


@wp.kernel(enable_backward=False)
def _apply_maximal_contact_impulse_kernel(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
):
    tid = wp.tid()
    articulation = tid // wp.int32(_TREE_WIDTH)
    lane = tid - articulation * wp.int32(_TREE_WIDTH)
    apply_maximal_contact_impulse_thread(
        articulation, lane, tree, response, wp.int32(_TREE_WIDTH), tree.max_depth[articulation]
    )


class MaximalContactResponse:
    """Exact reusable mobility for a factored free-root revolute forest."""

    def __init__(self, projector: MaximalTreeProjector):
        self.projector = projector
        shape = projector.data.body_slot.shape
        device = projector.model.device
        data = MaximalContactResponseData()
        body_articulation = np.full(int(projector.bodies.position.shape[0]), -1, dtype=np.int32)
        body_lane = np.full_like(body_articulation, -1)
        body_count = projector.data.body_count.numpy()
        body_slot = projector.data.body_slot.numpy()
        for articulation, count in enumerate(body_count):
            for lane, slot in enumerate(body_slot[articulation, : int(count)]):
                body_articulation[int(slot)] = articulation
                body_lane[int(slot)] = lane
        data.body_articulation = wp.array(body_articulation, device=device)
        data.body_lane = wp.array(body_lane, device=device)
        data.conditional_map = wp.empty(shape, dtype=wp.spatial_matrixf, device=device)
        data.mobility = wp.empty(shape, dtype=wp.spatial_matrixf, device=device)
        data.impulse = wp.zeros(shape, dtype=wp.spatial_vectorf, device=device)
        data.contact_active = wp.zeros(shape[0], dtype=wp.int32, device=device)
        data.rhs = wp.empty(shape, dtype=wp.spatial_vectorf, device=device)
        data.parent_rhs = wp.empty(shape, dtype=wp.spatial_vectorf, device=device)
        data.velocity = wp.empty(shape, dtype=wp.spatial_vectorf, device=device)
        data.joint_velocity = wp.empty(shape, dtype=wp.float32, device=device)
        data.delassus_dirty = wp.ones(shape[0], dtype=wp.int32, device=device)
        self.data = data

    def compute_mobility(self, *, skip_unchanged: bool = False, root_only: bool = False) -> None:
        """Compute exact diagonal and path-factor mobility from tree factors.

        Args:
            skip_unchanged: Skip the trees that
                :meth:`MaximalTreeProjector.factor_contact_response` with
                ``skip_unchanged`` left unfactored.
            root_only: Update only the root mobility, which the tree impulse
                pass reads, and keep the cached Delassus blocks, path
                mobilities and conditional maps (and their effective masses)
                of the last full update.
        """
        wp.launch(
            _compute_maximal_contact_mobility_kernel,
            dim=self.projector.launch_dim,
            block_dim=self.projector.block_dim,
            inputs=[self.projector.data, self.data, wp.bool(skip_unchanged), wp.bool(root_only)],
            device=self.projector.model.device,
        )

    def solve_impulses(self) -> None:
        """Apply the factored constrained response to :attr:`data.impulse`."""
        wp.launch(
            _apply_maximal_contact_impulse_kernel,
            dim=self.projector.launch_dim,
            block_dim=self.projector.block_dim,
            inputs=[self.projector.data, self.data],
            device=self.projector.model.device,
        )


__all__ = [
    "MaximalContactResponse",
    "apply_maximal_contact_impulse_thread",
    "maximal_contact_pair_cross_inverse_mass",
    "maximal_contact_pair_inverse_mass",
    "maximal_contact_point_impulse_velocity",
    "maximal_contact_wrench_cross_mobility",
]
