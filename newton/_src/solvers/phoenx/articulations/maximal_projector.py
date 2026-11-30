# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exact joint-tree projection for maximal-coordinate robot bodies."""

from __future__ import annotations

import numpy as np
import warp as wp

from newton._src.sim import JointType, Model
from newton._src.solvers.phoenx.body import (
    BodyContainer,
    inertia_sym6,
    mat33_from_sym6,
    sym6_from_mat33,
)
from newton._src.solvers.phoenx.constraints.constraint_container import (
    ConstraintContainer,
    read_vec3,
)
from newton._src.solvers.phoenx.constraints.constraint_joint import (
    _OFF_LA1_B1,
    _OFF_LA1_B2,
    _OFF_LA2_B1,
    _OFF_LA2_B2,
)
from newton._src.solvers.phoenx.simulation_kernels import _rotation_quaternion

_TREE_WIDTH = 64

_SYNC_WARP_CUDA = """__syncwarp();"""


@wp.func_native(_SYNC_WARP_CUDA)
def _sync_warp(): ...


@wp.func_native("__syncthreads();")
def _sync_tree(): ...


@wp.func
def _sync_tree_lanes(tree_width: wp.int32):
    """Synchronize the lanes of one tree: its warp when it fits one, else its block."""
    if tree_width <= wp.int32(32):
        _sync_warp()
    else:
        _sync_tree()


@wp.func
def _solve_spd6(a: wp.spatial_matrixf, b: wp.spatial_vectorf):
    lower = wp.spatial_matrixf(0.0)
    diagonal = wp.spatial_vectorf(0.0)
    for i in range(6):
        value = a[i, i]
        for k in range(i):
            value -= lower[i, k] * lower[i, k] * diagonal[k]
        diagonal[i] = value
        lower[i, i] = wp.float32(1.0)
        for j in range(i + 1, 6):
            value = a[j, i]
            for k in range(i):
                value -= lower[j, k] * lower[i, k] * diagonal[k]
            lower[j, i] = value / diagonal[i]

    forward = wp.spatial_vectorf(0.0)
    for i in range(6):
        value = b[i]
        for k in range(i):
            value -= lower[i, k] * forward[k]
        forward[i] = value

    scaled = wp.spatial_vectorf(0.0)
    for i in range(6):
        scaled[i] = forward[i] / diagonal[i]

    result = wp.spatial_vectorf(0.0)
    for reverse_i in range(6):
        i = wp.int32(5) - reverse_i
        value = scaled[i]
        for k in range(i + 1, 6):
            value -= lower[k, i] * result[k]
        result[i] = value
    return result


@wp.func
def _make_spatial_mass(body_mass: wp.float32, body_inertia: inertia_sym6):
    result = wp.spatial_matrixf(0.0)
    inertia = mat33_from_sym6(body_inertia)
    for row in range(3):
        result[row, row] = body_mass
        for column in range(3):
            result[row + wp.int32(3), column + wp.int32(3)] = inertia[row, column]
    return result


@wp.func
def _make_spatial_shift_transform(shift: wp.vec3f):
    result = wp.spatial_matrixf(0.0)
    shift_matrix = wp.skew(shift)
    for row in range(6):
        result[row, row] = wp.float32(1.0)
    for row in range(3):
        for column in range(3):
            result[row, column + wp.int32(3)] = shift_matrix[row, column]
    return result


@wp.func
def _shift_to_parent(value: wp.spatial_vectorf, shift: wp.vec3f) -> wp.spatial_vectorf:
    """``transpose(_make_spatial_shift_transform(shift)) @ value`` without the 6x6 product."""
    top = wp.vec3f(value[0], value[1], value[2])
    bottom = wp.vec3f(value[3], value[4], value[5]) + wp.cross(top, shift)
    return wp.spatial_vectorf(top[0], top[1], top[2], bottom[0], bottom[1], bottom[2])


@wp.func
def _shift_from_parent(value: wp.spatial_vectorf, shift: wp.vec3f) -> wp.spatial_vectorf:
    """``_make_spatial_shift_transform(shift) @ value`` without the 6x6 product."""
    bottom = wp.vec3f(value[3], value[4], value[5])
    top = wp.vec3f(value[0], value[1], value[2]) + wp.cross(shift, bottom)
    return wp.spatial_vectorf(top[0], top[1], top[2], bottom[0], bottom[1], bottom[2])


@wp.func_native("""
// transpose(T) @ p @ T for T = _make_spatial_shift_transform(shift), with
// the fused multiply-adds of the two general 6x6 products in their order:
// T is identity except for skew(shift) in its upper-right block, so only
// the lower rows of transpose(T) @ p and the right columns of its product
// with T differ from their inputs. The skipped terms add exact zeros.
const float s[3][3] = {
    {0.0f, -shift[2], shift[1]},
    {shift[2], 0.0f, -shift[0]},
    {-shift[1], shift[0], 0.0f},
};
wp::mat_t<6, 6, float> q = p;
for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 6; ++j)
        q.data[3 + i][j] = fmaf(1.0f, p.data[3 + i][j],
            fmaf(s[2][i], p.data[2][j], fmaf(s[1][i], p.data[1][j], fmaf(s[0][i], p.data[0][j], 0.0f))));
wp::mat_t<6, 6, float> r = q;
for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 3; ++j)
        r.data[i][3 + j] = fmaf(q.data[i][3 + j], 1.0f,
            fmaf(q.data[i][2], s[2][j], fmaf(q.data[i][1], s[1][j], fmaf(q.data[i][0], s[0][j], 0.0f))));
return r;
""")
def _shift_congruence(p: wp.spatial_matrixf, shift: wp.vec3f) -> wp.spatial_matrixf: ...


@wp.struct
class MaximalTreeProjectorData:
    body_count: wp.array[wp.int32]
    max_depth: wp.array[wp.int32]
    joint_index: wp.array2d[wp.int32]
    body_slot: wp.array2d[wp.int32]
    depth: wp.array2d[wp.int32]
    parent: wp.array2d[wp.int32]
    child_start: wp.array2d[wp.int32]
    child_index: wp.array2d[wp.int32]
    shift: wp.array2d[wp.vec3f]
    motion: wp.array2d[wp.spatial_vectorf]
    affine_offset: wp.array2d[wp.spatial_vectorf]
    body_mass: wp.array2d[wp.float32]
    body_inertia: wp.array2d[inertia_sym6]
    velocity_in: wp.array2d[wp.spatial_vectorf]
    articulated: wp.array2d[wp.spatial_matrixf]
    articulated_motion: wp.array2d[wp.spatial_vectorf]
    """Articulated inertia times the joint motion, ``articulated @ motion``, of the last factorization."""
    bias: wp.array2d[wp.spatial_vectorf]
    inverse_d: wp.array2d[wp.float32]
    parent_articulated: wp.array2d[wp.spatial_matrixf]
    parent_bias: wp.array2d[wp.spatial_vectorf]
    velocity_out: wp.array2d[wp.spatial_vectorf]
    reaction: wp.array2d[wp.spatial_vectorf]
    generalized_mass: wp.array2d[wp.float32]
    dynamic_row: wp.array2d[wp.int32]
    refactor: wp.array[wp.int32]
    """Per tree, set by a change-tracking generalized-mass gather when the mass or its row changed."""


@wp.kernel(enable_backward=False)
def _gather_maximal_tree_generalized_mass_kernel(
    joint_dynamic_row: wp.array[wp.int32],
    dynamic_mass: wp.array[wp.float32],
    data: MaximalTreeProjectorData,
    track_change: wp.bool,
):
    tid = wp.tid()
    articulation = tid // wp.int32(_TREE_WIDTH)
    lane = tid - articulation * wp.int32(_TREE_WIDTH)
    if lane >= data.body_count[articulation]:
        return
    joint = data.joint_index[articulation, lane]
    row = wp.int32(-1)
    if joint >= wp.int32(0):
        row = joint_dynamic_row[joint]
    mass = wp.float32(0.0)
    if row >= wp.int32(0):
        mass = dynamic_mass[row]
    if track_change:
        if mass != data.generalized_mass[articulation, lane] or row != data.dynamic_row[articulation, lane]:
            data.refactor[articulation] = wp.int32(1)
    data.generalized_mass[articulation, lane] = mass
    data.dynamic_row[articulation, lane] = row


@wp.kernel(enable_backward=False)
def _gather_maximal_tree_kernel(
    use_bias: wp.bool,
    joint_parent: wp.array[wp.int32],
    joint_x_p: wp.array[wp.transform],
    joint_x_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_qd_start: wp.array[wp.int32],
    bodies: BodyContainer,
    data: MaximalTreeProjectorData,
):
    tid = wp.tid()
    articulation = tid // wp.int32(_TREE_WIDTH)
    lane = tid - articulation * wp.int32(_TREE_WIDTH)
    if lane >= data.body_count[articulation]:
        return

    joint = data.joint_index[articulation, lane]
    body = data.body_slot[articulation, lane]
    linear = bodies.velocity[body]
    angular = bodies.angular_velocity[body]
    data.velocity_in[articulation, lane] = wp.spatial_vectorf(
        linear[0], linear[1], linear[2], angular[0], angular[1], angular[2]
    )
    if not use_bias:
        # PhoenX freezes inertia and prepared joint geometry until relax ends.
        data.affine_offset[articulation, lane] = wp.spatial_vectorf(0.0)
        return

    inverse_mass = bodies.inverse_mass[body]
    body_mass = wp.float32(1.0) / inverse_mass
    inertia = wp.inverse(mat33_from_sym6(bodies.inverse_inertia_world[body]))
    data.body_mass[articulation, lane] = body_mass
    data.body_inertia[articulation, lane] = sym6_from_mat33(inertia)

    joint_shift = wp.vec3f(0.0)
    joint_motion = wp.spatial_vectorf(0.0)
    if lane > wp.int32(0):
        parent = joint_parent[joint] + wp.int32(1)
        parent_orientation = bodies.orientation[parent]
        child_orientation = bodies.orientation[body]
        r_parent = wp.quat_rotate(
            parent_orientation, wp.transform_get_translation(joint_x_p[joint]) - bodies.body_com[parent]
        )
        r_child = wp.quat_rotate(
            child_orientation, wp.transform_get_translation(joint_x_c[joint]) - bodies.body_com[body]
        )
        axis = wp.normalize(
            wp.quat_rotate(
                parent_orientation * wp.transform_get_rotation(joint_x_p[joint]), joint_axis[joint_qd_start[joint]]
            )
        )
        linear_motion = wp.cross(r_child, axis)
        joint_shift = r_child - r_parent
        joint_motion = wp.spatial_vectorf(
            linear_motion[0], linear_motion[1], linear_motion[2], axis[0], axis[1], axis[2]
        )

    data.shift[articulation, lane] = joint_shift
    data.motion[articulation, lane] = joint_motion
    data.affine_offset[articulation, lane] = wp.spatial_vectorf(0.0)


@wp.kernel(enable_backward=False)
def _gather_direct_contact_tree_kernel(
    joint_parent: wp.array[wp.int32],
    joint_x_p: wp.array[wp.transform],
    joint_x_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_qd_start: wp.array[wp.int32],
    bodies: BodyContainer,
    data: MaximalTreeProjectorData,
):
    articulation = wp.tid() // wp.int32(_TREE_WIDTH)
    lane = wp.tid() - articulation * wp.int32(_TREE_WIDTH)
    if lane >= data.body_count[articulation]:
        return
    body = data.body_slot[articulation, lane]
    data.body_mass[articulation, lane] = wp.float32(1.0) / bodies.inverse_mass[body]
    data.body_inertia[articulation, lane] = sym6_from_mat33(
        wp.inverse(mat33_from_sym6(bodies.inverse_inertia_world[body]))
    )
    data.velocity_in[articulation, lane] = wp.spatial_vectorf(0.0)
    data.affine_offset[articulation, lane] = wp.spatial_vectorf(0.0)
    shift = wp.vec3f(0.0)
    motion = wp.spatial_vectorf(0.0)
    if lane > wp.int32(0):
        joint = data.joint_index[articulation, lane]
        parent = joint_parent[joint] + wp.int32(1)
        parent_orientation = bodies.orientation[parent]
        child_orientation = bodies.orientation[body]
        r_parent = wp.quat_rotate(
            parent_orientation, wp.transform_get_translation(joint_x_p[joint]) - bodies.body_com[parent]
        )
        r_child = wp.quat_rotate(
            child_orientation, wp.transform_get_translation(joint_x_c[joint]) - bodies.body_com[body]
        )
        axis = wp.normalize(
            wp.quat_rotate(
                parent_orientation * wp.transform_get_rotation(joint_x_p[joint]), joint_axis[joint_qd_start[joint]]
            )
        )
        linear_motion = wp.cross(r_child, axis)
        shift = r_child - r_parent
        motion = wp.spatial_vectorf(linear_motion[0], linear_motion[1], linear_motion[2], axis[0], axis[1], axis[2])
    data.shift[articulation, lane] = shift
    data.motion[articulation, lane] = motion


@wp.func
def _gather_position_lane(
    joint_to_cid: wp.array[wp.int32],
    constraints: ConstraintContainer,
    bodies: BodyContainer,
    data: MaximalTreeProjectorData,
    articulation: wp.int32,
    lane: wp.int32,
):
    """Gather pass for the position-level projection (one lane, ``lane < body_count``).

    Like :func:`_gather_maximal_tree_kernel` with ``use_bias=True`` except the
    input twist is zero and the affine targets are the FULL position errors
    recomputed at the CURRENT (post-integrate) pose from body-local anchors.
    """
    joint = data.joint_index[articulation, lane]
    body = data.body_slot[articulation, lane]
    data.velocity_in[articulation, lane] = wp.spatial_vectorf(0.0)

    inverse_mass = bodies.inverse_mass[body]
    body_mass = wp.float32(1.0) / inverse_mass
    inertia = wp.inverse(mat33_from_sym6(bodies.inverse_inertia_world[body]))
    data.body_mass[articulation, lane] = body_mass
    data.body_inertia[articulation, lane] = sym6_from_mat33(inertia)

    joint_shift = wp.vec3f(0.0)
    joint_motion = wp.spatial_vectorf(0.0)
    affine_offset = wp.spatial_vectorf(0.0)
    if lane > wp.int32(0):
        cid = joint_to_cid[joint]
        parent_body = data.body_slot[articulation, data.parent[articulation, lane]]
        orientation1 = bodies.orientation[parent_body]
        orientation2 = bodies.orientation[body]
        position1 = bodies.position[parent_body]
        position2 = bodies.position[body]
        r1_b1 = wp.quat_rotate(orientation1, read_vec3(constraints, _OFF_LA1_B1, cid))
        r1_b2 = wp.quat_rotate(orientation2, read_vec3(constraints, _OFF_LA1_B2, cid))
        r2_b1 = wp.quat_rotate(orientation1, read_vec3(constraints, _OFF_LA2_B1, cid))
        r2_b2 = wp.quat_rotate(orientation2, read_vec3(constraints, _OFF_LA2_B2, cid))
        p1_b1 = position1 + r1_b1
        p1_b2 = position2 + r1_b2
        p2_b1 = position1 + r2_b1
        p2_b2 = position2 + r2_b2

        # Reconstruct the current-pose hinge axis from its anchor pair.
        hinge_vec = p2_b2 - p1_b2
        hinge_len2 = wp.dot(hinge_vec, hinge_vec)
        axis = wp.vec3f(1.0, 0.0, 0.0)
        if hinge_len2 > wp.float32(1.0e-20):
            axis = hinge_vec / wp.sqrt(hinge_len2)

        joint_shift = r1_b2 - r1_b1
        linear_motion = wp.cross(r1_b2, axis)
        joint_motion = wp.spatial_vectorf(
            linear_motion[0], linear_motion[1], linear_motion[2], axis[0], axis[1], axis[2]
        )

        # Full anchor errors — no Baumgarte scaling / cap.
        target1 = p1_b1 - p1_b2
        drift2 = p2_b2 - p2_b1
        target2_tangent = wp.dot(drift2, axis) * axis - drift2
        target1_tangent = target1 - wp.dot(target1, axis) * axis
        tangent_delta = target2_tangent - target1_tangent
        lever_length = wp.dot(r2_b2 - r1_b2, axis)
        locked_angular = wp.vec3f(0.0, 0.0, 0.0)
        if wp.abs(lever_length) > wp.float32(1.0e-8):
            locked_angular = wp.cross(axis, tangent_delta) / lever_length
        locked_linear = target1 + wp.cross(r1_b2, locked_angular)
        affine_offset = wp.spatial_vectorf(
            locked_linear[0],
            locked_linear[1],
            locked_linear[2],
            locked_angular[0],
            locked_angular[1],
            locked_angular[2],
        )

    data.shift[articulation, lane] = joint_shift
    data.motion[articulation, lane] = joint_motion
    data.affine_offset[articulation, lane] = affine_offset


@wp.func
def _project_tree_velocities(
    data: MaximalTreeProjectorData,
    articulation: wp.int32,
    lane: wp.int32,
    body_count: wp.int32,
    max_depth: wp.int32,
):
    """Warp-cooperative tree solve: articulated inertia recursion to ``velocity_out``.

    All lanes of the articulation block must call this together — the
    ``lane < body_count`` guards sit INSIDE the depth loops with the warp syncs
    outside so every lane reaches every :func:`_sync_tree`.
    """
    if lane < body_count:
        spatial_mass = _make_spatial_mass(data.body_mass[articulation, lane], data.body_inertia[articulation, lane])
        data.articulated[articulation, lane] = spatial_mass
        data.bias[articulation, lane] = spatial_mass @ data.velocity_in[articulation, lane]
        data.parent_articulated[articulation, lane] = wp.spatial_matrixf(0.0)
        data.parent_bias[articulation, lane] = wp.spatial_vectorf(0.0)
        data.inverse_d[articulation, lane] = wp.float32(0.0)
    _sync_tree()

    current_depth = max_depth
    while current_depth >= wp.int32(0):
        if lane < body_count and data.depth[articulation, lane] == current_depth:
            body_articulated = data.articulated[articulation, lane]
            body_bias = data.bias[articulation, lane]
            begin = data.child_start[articulation, lane]
            end = data.child_start[articulation, lane + wp.int32(1)]
            for cursor in range(begin, end):
                child = data.child_index[articulation, cursor]
                body_articulated += data.parent_articulated[articulation, child]
                body_bias += data.parent_bias[articulation, child]
            data.articulated[articulation, lane] = body_articulated
            data.bias[articulation, lane] = body_bias
            if lane != wp.int32(0):
                joint_motion = data.motion[articulation, lane]
                u = body_articulated @ joint_motion
                data.articulated_motion[articulation, lane] = u
                reciprocal_d = wp.float32(1.0) / wp.dot(joint_motion, u)
                data.inverse_d[articulation, lane] = reciprocal_d
                projected = body_articulated - reciprocal_d * wp.outer(u, u)
                projected_bias = body_bias - reciprocal_d * wp.dot(joint_motion, body_bias) * u
                joint_transform = _make_spatial_shift_transform(data.shift[articulation, lane])
                offset = data.affine_offset[articulation, lane]
                data.parent_articulated[articulation, lane] = (
                    wp.transpose(joint_transform) @ projected @ joint_transform
                )
                data.parent_bias[articulation, lane] = wp.transpose(joint_transform) @ (
                    projected_bias - projected @ offset
                )
        _sync_tree()
        current_depth -= wp.int32(1)

    if lane == wp.int32(0):
        data.velocity_out[articulation, lane] = _solve_spd6(
            data.articulated[articulation, lane], data.bias[articulation, lane]
        )
    _sync_tree()

    current_depth = wp.int32(1)
    while current_depth <= max_depth:
        if lane < body_count and data.depth[articulation, lane] == current_depth:
            parent = data.parent[articulation, lane]
            joint_transform = _make_spatial_shift_transform(data.shift[articulation, lane])
            base = joint_transform @ data.velocity_out[articulation, parent] + data.affine_offset[articulation, lane]
            joint_motion = data.motion[articulation, lane]
            joint_velocity = data.inverse_d[articulation, lane] * wp.dot(
                joint_motion,
                data.bias[articulation, lane] - data.articulated[articulation, lane] @ base,
            )
            data.velocity_out[articulation, lane] = base + joint_velocity * joint_motion
        _sync_tree()
        current_depth += wp.int32(1)


@wp.func
def _project_tree_reactions(
    data: MaximalTreeProjectorData,
    articulation: wp.int32,
    lane: wp.int32,
    body_count: wp.int32,
    max_depth: wp.int32,
):
    """Recover per-joint reaction impulses from ``velocity_out`` (velocity path only)."""
    current_depth = max_depth
    while current_depth >= wp.int32(0):
        if lane < body_count and data.depth[articulation, lane] == current_depth:
            spatial_mass = _make_spatial_mass(data.body_mass[articulation, lane], data.body_inertia[articulation, lane])
            impulse = spatial_mass @ (data.velocity_out[articulation, lane] - data.velocity_in[articulation, lane])
            begin = data.child_start[articulation, lane]
            end = data.child_start[articulation, lane + wp.int32(1)]
            for cursor in range(begin, end):
                child = data.child_index[articulation, cursor]
                child_transform = _make_spatial_shift_transform(data.shift[articulation, child])
                impulse += wp.transpose(child_transform) @ data.reaction[articulation, child]
            data.reaction[articulation, lane] = impulse
        _sync_tree()
        current_depth -= wp.int32(1)


@wp.kernel(enable_backward=False)
def _project_maximal_tree_kernel(data: MaximalTreeProjectorData):
    tid = wp.tid()
    articulation = tid // wp.int32(_TREE_WIDTH)
    lane = tid - articulation * wp.int32(_TREE_WIDTH)
    body_count = data.body_count[articulation]
    max_depth = data.max_depth[articulation]
    _project_tree_velocities(
        data,
        articulation,
        lane,
        body_count,
        max_depth,
    )
    _project_tree_reactions(data, articulation, lane, body_count, max_depth)


@wp.func
def _factor_tree_response(
    data: MaximalTreeProjectorData,
    articulation: wp.int32,
    lane: wp.int32,
    body_count: wp.int32,
    max_depth: wp.int32,
):
    """Warp-cooperative articulated inertia recursion with the joints' generalized mass.

    The inward pass of :func:`_project_tree_velocities` without its bias and
    outward velocity passes: the contact response reads only ``articulated``,
    ``articulated_motion`` and ``inverse_d``.
    """
    if lane < body_count:
        data.articulated[articulation, lane] = _make_spatial_mass(
            data.body_mass[articulation, lane], data.body_inertia[articulation, lane]
        )
        data.inverse_d[articulation, lane] = wp.float32(0.0)
    _sync_tree()

    current_depth = max_depth
    while current_depth >= wp.int32(0):
        if lane < body_count and data.depth[articulation, lane] == current_depth:
            body_articulated = data.articulated[articulation, lane]
            begin = data.child_start[articulation, lane]
            end = data.child_start[articulation, lane + wp.int32(1)]
            for cursor in range(begin, end):
                body_articulated += data.parent_articulated[articulation, data.child_index[articulation, cursor]]
            data.articulated[articulation, lane] = body_articulated
            if lane != wp.int32(0):
                joint_motion = data.motion[articulation, lane]
                u = body_articulated @ joint_motion
                data.articulated_motion[articulation, lane] = u
                reciprocal_d = wp.float32(1.0) / (wp.dot(joint_motion, u) + data.generalized_mass[articulation, lane])
                data.inverse_d[articulation, lane] = reciprocal_d
                projected = body_articulated - reciprocal_d * wp.outer(u, u)
                data.parent_articulated[articulation, lane] = _shift_congruence(
                    projected, data.shift[articulation, lane]
                )
        _sync_tree()
        current_depth -= wp.int32(1)


@wp.kernel(enable_backward=False)
def _factor_maximal_tree_response_kernel(data: MaximalTreeProjectorData, skip_unchanged: wp.bool):
    tid = wp.tid()
    articulation = tid // wp.int32(_TREE_WIDTH)
    lane = tid - articulation * wp.int32(_TREE_WIDTH)
    if skip_unchanged and data.refactor[articulation] == wp.int32(0):
        return
    _factor_tree_response(
        data,
        articulation,
        lane,
        data.body_count[articulation],
        data.max_depth[articulation],
    )


@wp.kernel(enable_backward=False)
def _publish_maximal_tree_kernel(
    use_bias: wp.bool,
    joint_to_cid: wp.array[wp.int32],
    constraints: ConstraintContainer,
    bodies: BodyContainer,
    data: MaximalTreeProjectorData,
):
    tid = wp.tid()
    articulation = tid // wp.int32(_TREE_WIDTH)
    lane = tid - articulation * wp.int32(_TREE_WIDTH)
    if lane >= data.body_count[articulation]:
        return

    body = data.body_slot[articulation, lane]
    velocity = data.velocity_out[articulation, lane]
    bodies.velocity[body] = wp.vec3f(velocity[0], velocity[1], velocity[2])
    bodies.angular_velocity[body] = wp.vec3f(velocity[3], velocity[4], velocity[5])
    if lane == wp.int32(0):
        return

    joint = data.joint_index[articulation, lane]
    cid = joint_to_cid[joint]
    impulse = data.reaction[articulation, lane]
    if use_bias:
        constraints.d6.reaction_wrench[cid] = impulse
    else:
        constraints.d6.reaction_wrench[cid] += impulse


@wp.func
def _apply_position_lane(
    bodies: BodyContainer,
    data: MaximalTreeProjectorData,
    articulation: wp.int32,
    lane: wp.int32,
):
    """Apply ``velocity_out`` as a position displacement twist (one lane).

    Mirrors ``_integrate_velocities_kernel``'s pose update with ``dt = 1``.
    Velocities and accumulated joint impulses stay untouched;
    ``inverse_inertia_world`` refreshes later via ``_refresh_world_inertia``.
    """
    body = data.body_slot[articulation, lane]
    displacement = data.velocity_out[articulation, lane]
    linear = wp.vec3f(displacement[0], displacement[1], displacement[2])
    angular = wp.vec3f(displacement[3], displacement[4], displacement[5])
    bodies.position[body] = bodies.position[body] + linear
    q_rot = _rotation_quaternion(angular, wp.float32(1.0))
    bodies.orientation[body] = wp.normalize(q_rot * bodies.orientation[body])


@wp.kernel(enable_backward=False)
def _project_maximal_tree_positions_kernel(
    joint_to_cid: wp.array[wp.int32],
    constraints: ConstraintContainer,
    bodies: BodyContainer,
    data: MaximalTreeProjectorData,
):
    """Fused position-level projection: 3 Newton iterations in one launch.

    Each iteration runs gather -> tree solve -> pose apply entirely
    warp-locally (every body belongs to exactly one free-root tree), with
    :func:`_sync_tree` between phases so iteration ``k+1`` reads the poses
    written by iteration ``k``. The reaction recursion is skipped — the
    position path never publishes joint impulses.
    """
    tid = wp.tid()
    articulation = tid // wp.int32(_TREE_WIDTH)
    lane = tid - articulation * wp.int32(_TREE_WIDTH)
    body_count = data.body_count[articulation]
    max_depth = data.max_depth[articulation]

    for _newton_iter in range(3):
        if lane < body_count:
            _gather_position_lane(joint_to_cid, constraints, bodies, data, articulation, lane)
        _sync_tree()
        _project_tree_velocities(
            data,
            articulation,
            lane,
            body_count,
            max_depth,
        )
        if lane < body_count:
            _apply_position_lane(bodies, data, articulation, lane)
        _sync_tree()


def find_full_coordinate_revolute_trees(model: Model) -> tuple[tuple[int, ...], ...]:
    """Find free-root revolute trees from enabled full-coordinate joints.

    The graph, joint types, body dynamics, and world ownership are the only
    inputs. Newton articulation ranges are deliberately not consulted because
    they describe a reduced-coordinate decomposition and may omit loop-closing
    joints.
    """
    joint_count = int(model.joint_count)
    if joint_count == 0 or not model.device.is_cuda:
        return ()

    joint_type = np.asarray(model.joint_type.numpy(), dtype=np.int32)
    joint_parent = np.asarray(model.joint_parent.numpy(), dtype=np.int32)
    joint_child = np.asarray(model.joint_child.numpy(), dtype=np.int32)
    joint_enabled = (
        np.asarray(model.joint_enabled.numpy(), dtype=bool)
        if model.joint_enabled is not None
        else np.ones(joint_count, dtype=bool)
    )
    body_inv_mass = np.asarray(model.body_inv_mass.numpy())
    body_world = np.asarray(model.body_world.numpy(), dtype=np.int32)
    active = [joint for joint in range(joint_count) if joint_enabled[joint] and joint_child[joint] >= 0]
    adjacency: dict[int, list[int]] = {}
    candidate_bodies: set[int] = set()
    for joint in active:
        parent = int(joint_parent[joint])
        child = int(joint_child[joint])
        candidate_bodies.add(child)
        if parent >= 0:
            candidate_bodies.add(parent)
            adjacency.setdefault(parent, []).append(child)
            adjacency.setdefault(child, []).append(parent)

    components: list[set[int]] = []
    visited: set[int] = set()
    for seed in sorted(candidate_bodies):
        if seed in visited:
            continue
        component: set[int] = set()
        stack = [seed]
        while stack:
            body = stack.pop()
            if body in visited:
                continue
            visited.add(body)
            component.add(body)
            stack.extend(adjacency.get(body, ()))
        components.append(component)

    body_component = {
        body: component_index for component_index, component in enumerate(components) for body in component
    }
    roots_by_component: list[list[int]] = [[] for _ in components]
    internal_by_component: list[list[int]] = [[] for _ in components]
    for joint in active:
        child_component = body_component[int(joint_child[joint])]
        if joint_parent[joint] < 0:
            roots_by_component[child_component].append(joint)
        else:
            internal_by_component[child_component].append(joint)

    trees: list[tuple[int, ...]] = []
    for component_index, component in enumerate(components):
        if len(component) < 2 or len(component) > _TREE_WIDTH:
            continue
        roots = roots_by_component[component_index]
        internal = internal_by_component[component_index]
        if len(roots) != 1 or len(internal) != len(component) - 1:
            continue
        root_joint = roots[0]
        root_body = int(joint_child[root_joint])
        if int(joint_type[root_joint]) != int(JointType.FREE):
            continue
        if any(not np.isfinite(body_inv_mass[body]) or body_inv_mass[body] <= 0.0 for body in component):
            continue
        world = int(body_world[root_body])
        if any(int(body_world[body]) != world for body in component):
            continue

        children: dict[int, list[tuple[int, int]]] = {}
        incoming: set[int] = set()
        supported = True
        for joint in internal:
            parent = int(joint_parent[joint])
            child = int(joint_child[joint])
            if int(joint_type[joint]) != int(JointType.REVOLUTE) or child == root_body or child in incoming:
                supported = False
                break
            incoming.add(child)
            children.setdefault(parent, []).append((joint, child))
        if not supported or incoming != component - {root_body}:
            continue

        ordered = [root_joint]
        visited = {root_body}
        queue = [root_body]
        queue_index = 0
        while queue_index < len(queue):
            parent = queue[queue_index]
            queue_index += 1
            for joint, child in sorted(children.get(parent, ()), key=lambda edge: edge[0]):
                if child in visited:
                    supported = False
                    break
                visited.add(child)
                ordered.append(joint)
                queue.append(child)
            if not supported:
                break
        if supported and visited == component:
            trees.append(tuple(ordered))

    return tuple(trees)


class MaximalTreeProjector:
    """Mass-metric projector for free-root revolute articulation trees."""

    @staticmethod
    def supports_model(model: Model) -> bool:
        """Return whether every model articulation has a supported topology."""
        articulation_count = int(model.articulation_count)
        if articulation_count <= 0 or not model.device.is_cuda:
            return False
        starts = model.articulation_start.numpy()
        joint_articulation = model.joint_articulation.numpy()
        joint_type = model.joint_type.numpy()
        joint_parent = model.joint_parent.numpy()
        joint_child = model.joint_child.numpy()
        joint_enabled = model.joint_enabled.numpy() if model.joint_enabled is not None else None
        body_inv_mass = model.body_inv_mass.numpy()
        body_world = model.body_world.numpy()
        claimed_bodies: set[int] = set()
        for articulation in range(articulation_count):
            start = int(starts[articulation])
            end = int(starts[articulation + 1])
            owned_joints = [joint for joint in range(start, end) if int(joint_articulation[joint]) == articulation]
            if len(owned_joints) < 2 or len(owned_joints) > _TREE_WIDTH:
                return False
            root_joint = owned_joints[0]
            root = int(joint_child[root_joint])
            if (
                int(joint_type[root_joint]) != int(JointType.FREE)
                or int(joint_parent[root_joint]) >= 0
                or root < 0
                or root in claimed_bodies
                or not np.isfinite(body_inv_mass[root])
                or body_inv_mass[root] <= 0.0
                or (joint_enabled is not None and not bool(joint_enabled[root_joint]))
            ):
                return False
            world = int(body_world[root])
            bodies = {root}
            for joint in owned_joints[1:]:
                if int(joint_type[joint]) != int(JointType.REVOLUTE):
                    return False
                parent = int(joint_parent[joint])
                child = int(joint_child[joint])
                if (
                    parent not in bodies
                    or child in bodies
                    or child in claimed_bodies
                    or int(body_world[child]) != world
                    or not np.isfinite(body_inv_mass[child])
                    or body_inv_mass[child] <= 0.0
                    or (joint_enabled is not None and not bool(joint_enabled[joint]))
                ):
                    return False
                bodies.add(child)
            claimed_bodies.update(bodies)
        for joint in range(int(model.joint_count)):
            if joint_enabled is not None and not bool(joint_enabled[joint]):
                continue
            if int(joint_articulation[joint]) >= 0:
                continue
            if int(joint_parent[joint]) in claimed_bodies or int(joint_child[joint]) in claimed_bodies:
                return False
        return True

    def __init__(
        self,
        model: Model,
        constraints: ConstraintContainer,
        bodies: BodyContainer,
        joint_to_cid: wp.array[wp.int32],
        joint_trees: tuple[tuple[int, ...], ...] | None = None,
    ):
        if joint_trees is None:
            if not self.supports_model(model):
                raise ValueError("maximal tree projector requires CUDA free-root revolute trees with 2-64 bodies")
            starts = model.articulation_start.numpy()
            joint_articulation = model.joint_articulation.numpy()
            joint_trees = tuple(
                tuple(
                    joint
                    for joint in range(int(starts[articulation]), int(starts[articulation + 1]))
                    if int(joint_articulation[joint]) == articulation
                )
                for articulation in range(int(model.articulation_count))
            )
        elif not model.device.is_cuda or not joint_trees:
            raise ValueError("full-coordinate tree projector requires at least one CUDA joint tree")

        self.model = model
        self.constraints = constraints
        self.bodies = bodies
        self.joint_to_cid = joint_to_cid
        self.articulation_count = len(joint_trees)
        self.launch_dim = self.articulation_count * _TREE_WIDTH
        self.block_dim = _TREE_WIDTH

        joint_parent = model.joint_parent.numpy()
        joint_child = model.joint_child.numpy()
        joint_to_cid_np = joint_to_cid.numpy()
        shape = (self.articulation_count, _TREE_WIDTH)
        body_count = np.zeros(self.articulation_count, dtype=np.int32)
        max_depth = np.zeros(self.articulation_count, dtype=np.int32)
        joint_index = np.full(shape, -1, dtype=np.int32)
        body_slot = np.full(shape, -1, dtype=np.int32)
        depth = np.full(shape, -1, dtype=np.int32)
        parent = np.full(shape, -1, dtype=np.int32)
        child_start = np.zeros((self.articulation_count, _TREE_WIDTH + 1), dtype=np.int32)
        child_index = np.full(shape, -1, dtype=np.int32)

        for articulation, owned_joints in enumerate(joint_trees):
            count = len(owned_joints)
            body_count[articulation] = count
            body_to_lane: dict[int, int] = {}
            children: list[list[int]] = [[] for _ in range(count)]
            for lane, joint in enumerate(owned_joints):
                child = int(joint_child[joint])
                joint_index[articulation, lane] = joint
                body_slot[articulation, lane] = child + 1
                body_to_lane[child] = lane
                if lane == 0:
                    depth[articulation, lane] = 0
                else:
                    cid = int(joint_to_cid_np[joint])
                    if cid < 0:
                        raise ValueError(f"projected revolute joint {joint} has no maximal joint constraint column")
                    parent_lane = body_to_lane[int(joint_parent[joint])]
                    parent[articulation, lane] = parent_lane
                    depth[articulation, lane] = depth[articulation, parent_lane] + 1
                    children[parent_lane].append(lane)
            max_depth[articulation] = int(np.max(depth[articulation, :count]))
            flat_children: list[int] = []
            for lane, lane_children in enumerate(children):
                flat_children.extend(lane_children)
                child_start[articulation, lane + 1] = len(flat_children)
            child_index[articulation, : len(flat_children)] = flat_children
            child_start[articulation, count + 1 :] = len(flat_children)

        self.block_dim = _TREE_WIDTH
        # Contact runs sweep each tree on one warp when every tree fits in one:
        # warp syncs replace block barriers and twice as many trees stay resident.
        self.contact_tree_width = 32 if int(body_count.max(initial=0)) <= 32 else _TREE_WIDTH
        self.contact_launch_dim = self.articulation_count * self.contact_tree_width

        device = model.device
        data = MaximalTreeProjectorData()
        data.body_count = wp.array(body_count, device=device)
        data.max_depth = wp.array(max_depth, device=device)
        data.joint_index = wp.array(joint_index, device=device)
        data.body_slot = wp.array(body_slot, device=device)
        data.depth = wp.array(depth, device=device)
        data.parent = wp.array(parent, device=device)
        data.child_start = wp.array(child_start, device=device)
        data.child_index = wp.array(child_index, device=device)
        data.shift = wp.empty(shape, dtype=wp.vec3f, device=device)
        data.motion = wp.empty(shape, dtype=wp.spatial_vectorf, device=device)
        data.affine_offset = wp.empty(shape, dtype=wp.spatial_vectorf, device=device)
        data.body_mass = wp.empty(shape, dtype=wp.float32, device=device)
        data.body_inertia = wp.empty(shape, dtype=inertia_sym6, device=device)
        data.velocity_in = wp.empty(shape, dtype=wp.spatial_vectorf, device=device)
        data.articulated = wp.empty(shape, dtype=wp.spatial_matrixf, device=device)
        data.articulated_motion = wp.zeros(shape, dtype=wp.spatial_vectorf, device=device)
        data.bias = wp.empty(shape, dtype=wp.spatial_vectorf, device=device)
        data.inverse_d = wp.empty(shape, dtype=wp.float32, device=device)
        data.parent_articulated = wp.empty(shape, dtype=wp.spatial_matrixf, device=device)
        data.parent_bias = wp.empty(shape, dtype=wp.spatial_vectorf, device=device)
        data.velocity_out = wp.empty(shape, dtype=wp.spatial_vectorf, device=device)
        data.reaction = wp.empty(shape, dtype=wp.spatial_vectorf, device=device)
        data.generalized_mass = wp.zeros(shape, dtype=wp.float32, device=device)
        data.dynamic_row = wp.full(shape, -1, dtype=wp.int32, device=device)
        data.refactor = wp.zeros(self.articulation_count, dtype=wp.int32, device=device)
        self.data = data
        self._joint_dynamic_row = wp.full(int(model.joint_count), -1, dtype=wp.int32, device=device)
        self._dynamic_mass = wp.zeros(1, dtype=wp.float32, device=device)
        self.dynamic_accumulated_impulse = wp.zeros(1, dtype=wp.float32, device=device)

    def bind_direct_dynamic_state(
        self,
        row_joint: np.ndarray,
        row_dynamic: np.ndarray,
        dynamic_mass: wp.array[wp.float32],
        dynamic_accumulated_impulse: wp.array[wp.float32],
    ) -> None:
        """Bind the direct generalized mass and reaction-impulse state."""
        joint_dynamic_row = np.full(int(self.model.joint_count), -1, dtype=np.int32)
        projected_joints = {int(joint) for joint in self.data.joint_index.numpy().ravel() if joint >= 0}
        for row in np.flatnonzero(row_dynamic):
            joint = int(row_joint[row])
            if joint not in projected_joints:
                continue
            if joint_dynamic_row[joint] >= 0:
                raise ValueError(f"projected revolute joint {joint} has multiple dynamic rows")
            joint_dynamic_row[joint] = int(row)
        self._joint_dynamic_row = wp.array(joint_dynamic_row, dtype=wp.int32, device=self.model.device)
        self._dynamic_mass = dynamic_mass
        self.dynamic_accumulated_impulse = dynamic_accumulated_impulse

    def factor_contact_response(self, *, skip_unchanged: bool = False) -> None:
        """Factor the current tree mobility without changing body velocities.

        Args:
            skip_unchanged: Refactor only the trees whose generalized mass or its
                row changed since their last factor. Valid only when the bodies'
                poses, masses and inertia are also unchanged since then.
        """
        if skip_unchanged:
            self.data.refactor.zero_()
        wp.launch(
            _gather_direct_contact_tree_kernel,
            dim=self.launch_dim,
            block_dim=self.block_dim,
            inputs=[
                self.model.joint_parent,
                self.model.joint_X_p,
                self.model.joint_X_c,
                self.model.joint_axis,
                self.model.joint_qd_start,
                self.bodies,
                self.data,
            ],
            device=self.model.device,
        )
        wp.launch(
            _gather_maximal_tree_generalized_mass_kernel,
            dim=self.launch_dim,
            block_dim=self.block_dim,
            inputs=[
                self._joint_dynamic_row,
                self._dynamic_mass,
                self.data,
                wp.bool(skip_unchanged),
            ],
            device=self.model.device,
        )
        wp.launch(
            _factor_maximal_tree_response_kernel,
            dim=self.launch_dim,
            block_dim=self.block_dim,
            inputs=[self.data, wp.bool(skip_unchanged)],
            device=self.model.device,
        )

    def project(self, *, use_bias: bool, idt: float | None = None) -> None:
        """Project body twists and publish the recovered joint reactions."""
        wp.launch(
            _gather_maximal_tree_kernel,
            dim=self.launch_dim,
            block_dim=self.block_dim,
            inputs=[
                use_bias,
                self.model.joint_parent,
                self.model.joint_X_p,
                self.model.joint_X_c,
                self.model.joint_axis,
                self.model.joint_qd_start,
                self.bodies,
                self.data,
            ],
            device=self.model.device,
        )
        wp.launch(
            _project_maximal_tree_kernel,
            dim=self.launch_dim,
            block_dim=self.block_dim,
            inputs=[self.data],
            device=self.model.device,
        )
        wp.launch(
            _publish_maximal_tree_kernel,
            dim=self.launch_dim,
            block_dim=self.block_dim,
            inputs=[use_bias, self.joint_to_cid, self.constraints, self.bodies, self.data],
            device=self.model.device,
        )

    def project_positions(self) -> None:
        """Project post-integrate body poses back onto the joint manifold.

        Runs the mass-metric tree recursion on a zero input twist with the
        full current-pose anchor errors as affine targets, then applies the
        resulting twist as a rigid displacement. Momentum-free for free-root
        trees (zero net internal reaction); velocities are untouched. Three
        Newton iterations: each pass solves the linearized manifold
        projection, and the linearization residual dominates at large
        per-substep drift (few substeps) — 3 iterations bring the G1 3-substep
        anchor RMS from 5e-2 (no pass) to 2e-7.
        """
        wp.launch(
            _project_maximal_tree_positions_kernel,
            dim=self.launch_dim,
            block_dim=self.block_dim,
            inputs=[self.joint_to_cid, self.constraints, self.bodies, self.data],
            device=self.model.device,
        )


__all__ = ["MaximalTreeProjector", "MaximalTreeProjectorData", "find_full_coordinate_revolute_trees"]
