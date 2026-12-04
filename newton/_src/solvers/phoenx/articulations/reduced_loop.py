# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Loop closures backed by reduced articulation inverse mass.

Loops whose bodies all belong to one reduced tree assemble the tree's loop Delassus
matrix one column per thread and solve it directly per tree, see
:func:`_solve_reduced_loop_trees_direct_kernel`. Other loops assemble tiled Schur blocks
and sweep in topology-scheduled colors.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from newton._src.sim import JointType, Model
from newton._src.solvers.phoenx.articulations.reduced_contact_block import (
    _CACHED_PAGE_COUNT as _CONTACT_CACHED_PAGE_COUNT,
)
from newton._src.solvers.phoenx.articulations.reduced_contact_block import (
    _MAX_ROWS as _CONTACT_MAX_ROWS,
)
from newton._src.solvers.phoenx.articulations.reduced_contact_block import (
    _store_point_row_effective_mass,
)
from newton._src.solvers.phoenx.body import MOTION_ARTICULATED, BodyContainer, mat33_from_sym6
from newton._src.solvers.phoenx.constraints.constraint_container import (
    DEFAULT_DAMPING_RATIO,
    DEFAULT_HERTZ_LINEAR,
    soft_constraint_coefficients,
)
from newton._src.solvers.phoenx.constraints.contact_container import ContactContainer
from newton._src.solvers.phoenx.constraints.contact_endpoint import (
    _articulation_pair_wrench_response,
    _articulation_scratch_response,
)
from newton._src.solvers.phoenx.helpers.lane_collectives import sync_block
from newton._src.solvers.phoenx.helpers.math_helpers import apply_body_spatial_impulse, create_orthonormal

_MAX_ROWS = 6
_SCHUR_BLOCK_DIM = 32
_vec6 = wp.types.vector(length=6, dtype=wp.float32)
_ivec6 = wp.types.vector(length=6, dtype=wp.int32)
_mat66 = wp.types.matrix(shape=(6, 6), dtype=wp.float32)


@wp.func
def _pseudoinverse_symmetric6(matrix: _mat66, size: wp.int32) -> _mat66:
    """Invert an independent row basis of a positive semidefinite block."""
    factor = _mat66(0.0)
    residual = _vec6(0.0)
    permutation = _ivec6(0)
    largest = wp.float32(0.0)
    for row in range(_MAX_ROWS):
        permutation[row] = wp.int32(row)
        if wp.int32(row) < size:
            residual[row] = wp.max(matrix[row, row], wp.float32(0.0))
            largest = wp.max(largest, residual[row])
    threshold = wp.max(wp.float32(1.0e-7) * largest, wp.float32(1.0e-10))

    rank = wp.int32(0)
    for column in range(_MAX_ROWS):
        if wp.int32(column) < size:
            pivot = wp.int32(column)
            pivot_value = residual[column]
            for candidate in range(_MAX_ROWS):
                if wp.int32(candidate) > wp.int32(column) and wp.int32(candidate) < size:
                    if residual[candidate] > pivot_value:
                        pivot = wp.int32(candidate)
                        pivot_value = residual[candidate]
            if pivot_value > threshold:
                if pivot != wp.int32(column):
                    temporary_index = permutation[column]
                    permutation[column] = permutation[pivot]
                    permutation[pivot] = temporary_index
                    temporary_residual = residual[column]
                    residual[column] = residual[pivot]
                    residual[pivot] = temporary_residual
                    for previous in range(_MAX_ROWS):
                        if wp.int32(previous) < wp.int32(column):
                            temporary_factor = factor[column, previous]
                            factor[column, previous] = factor[pivot, previous]
                            factor[pivot, previous] = temporary_factor

                factor[column, column] = wp.sqrt(residual[column])
                for row in range(_MAX_ROWS):
                    if wp.int32(row) > wp.int32(column) and wp.int32(row) < size:
                        value = matrix[permutation[row], permutation[column]]
                        for previous in range(_MAX_ROWS):
                            if wp.int32(previous) < wp.int32(column):
                                value -= factor[row, previous] * factor[column, previous]
                        factor[row, column] = value / factor[column, column]
                        residual[row] = wp.max(
                            residual[row] - factor[row, column] * factor[row, column],
                            wp.float32(0.0),
                        )
                rank += wp.int32(1)

    inverse = _mat66(0.0)
    for basis_column in range(_MAX_ROWS):
        if wp.int32(basis_column) < rank:
            forward = _vec6(0.0)
            solution = _vec6(0.0)
            for row in range(_MAX_ROWS):
                if wp.int32(row) < rank:
                    value = wp.float32(1.0) if row == basis_column else wp.float32(0.0)
                    for previous in range(_MAX_ROWS):
                        if wp.int32(previous) < wp.int32(row):
                            value -= factor[row, previous] * forward[previous]
                    forward[row] = value / factor[row, row]
            for reverse in range(_MAX_ROWS):
                row = _MAX_ROWS - 1 - reverse
                if wp.int32(row) < rank:
                    value = forward[row]
                    for following in range(_MAX_ROWS):
                        if wp.int32(following) > wp.int32(row) and wp.int32(following) < rank:
                            value -= factor[following, row] * solution[following]
                    solution[row] = value / factor[row, row]
            for row in range(_MAX_ROWS):
                if wp.int32(row) < rank:
                    inverse[permutation[row], permutation[basis_column]] = solution[row]
    return inverse


@wp.func
def _body_origin_transform(bodies: BodyContainer, body: wp.int32) -> wp.transform:
    if body <= wp.int32(0):
        return wp.transform_identity()
    rotation = bodies.orientation[body]
    origin = bodies.position[body] - wp.quat_rotate(rotation, bodies.body_com[body])
    return wp.transform(origin, rotation)


@wp.func
def _body_origin_twist(bodies: BodyContainer, body: wp.int32) -> wp.spatial_vector:
    if body <= wp.int32(0):
        return wp.spatial_vector()
    omega = bodies.angular_velocity[body]
    velocity_origin = bodies.velocity[body] - wp.cross(omega, bodies.position[body])
    return wp.spatial_vector(velocity_origin, omega)


@wp.func
def _tile_spatial_add(a: wp.spatial_vector, b: wp.spatial_vector) -> wp.spatial_vector:
    return a + b


@wp.func
def _tile_spatial_negate(a: wp.spatial_vector) -> wp.spatial_vector:
    return -a


@wp.func
def _tile_wrench_about_origin(wrench: wp.spatial_vector, origin: wp.vec3) -> wp.spatial_vector:
    force = wp.spatial_top(wrench)
    return wp.spatial_vector(force, wp.spatial_bottom(wrench) - wp.cross(origin, force))


@wp.func
def _tile_spatial_dot(a: wp.spatial_vector, b: wp.spatial_vector) -> wp.float32:
    return wp.dot(a, b)


@wp.func
def _tile_spatial_scale_add(
    a: wp.spatial_vector,
    scale: wp.float32,
    direction: wp.spatial_vector,
) -> wp.spatial_vector:
    return a + scale * direction


@wp.func
def _tile_rigid_wrench_response(
    wrench: wp.spatial_vector,
    position_com: wp.vec3,
    inverse_mass: wp.float32,
    inverse_inertia: wp.mat33,
) -> wp.spatial_vector:
    force = wp.spatial_top(wrench)
    torque_com = wp.spatial_bottom(wrench) - wp.cross(position_com, force)
    velocity_com = inverse_mass * force
    omega = inverse_inertia * torque_com
    return wp.spatial_vector(velocity_com - wp.cross(omega, position_com), omega)


@wp.func
def _apply_rigid_wrench(bodies: BodyContainer, body: wp.int32, wrench: wp.spatial_vector):
    if body <= wp.int32(0) or bodies.inverse_mass[body] == wp.float32(0.0):
        return
    force = wp.spatial_top(wrench)
    torque_com = wp.spatial_bottom(wrench) - wp.cross(bodies.position[body], force)
    velocity, omega = apply_body_spatial_impulse(
        bodies.velocity[body],
        bodies.angular_velocity[body],
        bodies.inverse_mass[body],
        mat33_from_sym6(bodies.inverse_inertia_world[body]),
        force,
        torque_com,
    )
    bodies.velocity[body] = velocity
    bodies.angular_velocity[body] = omega


@wp.func
def _apply_pair_wrench(
    bodies: BodyContainer,
    body0: wp.int32,
    wrench0: wp.spatial_vector,
    body1: wp.int32,
    wrench1: wp.spatial_vector,
):
    articulation0 = bodies.reduced.body_articulation[body0]
    articulation1 = bodies.reduced.body_articulation[body1]
    if bodies.motion_type[body0] != MOTION_ARTICULATED:
        _apply_rigid_wrench(bodies, body0, wrench0)
    if bodies.motion_type[body1] != MOTION_ARTICULATED:
        _apply_rigid_wrench(bodies, body1, wrench1)

    for group in range(2):
        articulation = articulation0
        if group == 1:
            articulation = articulation1
        if articulation < wp.int32(0) or (group == 1 and articulation == articulation0):
            continue
        slot0 = wp.int32(-1)
        slot1 = wp.int32(-1)
        group_wrench0 = wp.spatial_vector()
        group_wrench1 = wp.spatial_vector()
        if articulation0 == articulation:
            slot0 = body0
            group_wrench0 = wrench0
        if articulation1 == articulation:
            if slot0 < wp.int32(0):
                slot0 = body1
                group_wrench0 = wrench1
            else:
                slot1 = body1
                group_wrench1 = wrench1
        _articulation_pair_wrench_response(
            bodies,
            slot0,
            group_wrench0,
            slot1,
            group_wrench1,
            wp.bool(True),
        )


@wp.func
def _quat_log(q: wp.quat) -> wp.vec3:
    if q[3] < wp.float32(0.0):
        q = wp.quat(-q[0], -q[1], -q[2], -q[3])
    xyz = wp.vec3(q[0], q[1], q[2])
    length = wp.length(xyz)
    if length < wp.float32(1.0e-8):
        return wp.float32(2.0) * xyz
    return xyz * (wp.float32(2.0) * wp.atan2(length, q[3]) / length)


@wp.func
def _set_point_row(
    loop: wp.int32,
    row: wp.int32,
    point0: wp.vec3,
    point1: wp.vec3,
    direction: wp.vec3,
    error: wp.float32,
    bias_rate: wp.float32,
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    row_bias: wp.array2d[wp.float32],
):
    force0 = -direction
    force1 = direction
    row_wrench0[loop, row] = wp.spatial_vector(force0, wp.cross(point0, force0))
    row_wrench1[loop, row] = wp.spatial_vector(force1, wp.cross(point1, force1))
    row_bias[loop, row] = bias_rate * error


@wp.func
def _set_angular_row(
    loop: wp.int32,
    row: wp.int32,
    direction: wp.vec3,
    error: wp.float32,
    bias_rate: wp.float32,
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    row_bias: wp.array2d[wp.float32],
):
    row_wrench0[loop, row] = wp.spatial_vector(wp.vec3(0.0), -direction)
    row_wrench1[loop, row] = wp.spatial_vector(wp.vec3(0.0), direction)
    row_bias[loop, row] = bias_rate * error


@wp.func
def _prepare_loop_rows(
    loop: wp.int32,
    joint: wp.int32,
    joint_type: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_x_p: wp.array[wp.transform],
    joint_x_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    bodies: BodyContainer,
    bias_rate: wp.float32,
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    row_bias: wp.array2d[wp.float32],
) -> wp.int32:
    parent = joint_parent[joint] + wp.int32(1)
    child = joint_child[joint] + wp.int32(1)
    x_wpj = _body_origin_transform(bodies, parent) * joint_x_p[joint]
    x_wcj = _body_origin_transform(bodies, child) * joint_x_c[joint]
    point0 = wp.transform_get_translation(x_wpj)
    point1 = wp.transform_get_translation(x_wcj)
    q0 = wp.transform_get_rotation(x_wpj)
    q1 = wp.transform_get_rotation(x_wcj)
    kind = joint_type[joint]

    for row in range(_MAX_ROWS):
        row_wrench0[loop, row] = wp.spatial_vector()
        row_wrench1[loop, row] = wp.spatial_vector()
        row_bias[loop, row] = wp.float32(0.0)

    if kind == JointType.BALL or kind == JointType.REVOLUTE or kind == JointType.FIXED:
        error = point1 - point0
        for row in range(3):
            direction = wp.vec3(0.0)
            direction[row] = wp.float32(1.0)
            _set_point_row(
                loop,
                wp.int32(row),
                point0,
                point1,
                direction,
                error[row],
                bias_rate,
                row_wrench0,
                row_wrench1,
                row_bias,
            )
        if kind == JointType.BALL:
            return wp.int32(3)

    if kind == JointType.REVOLUTE or kind == JointType.PRISMATIC:
        local_axis = joint_axis[joint_qd_start[joint]]
        axis0 = wp.normalize(wp.quat_rotate(q0, local_axis))
        axis1 = wp.normalize(wp.quat_rotate(q1, local_axis))
        tangent0 = create_orthonormal(axis0)
        tangent1 = wp.cross(axis0, tangent0)
        alignment_error = wp.cross(axis0, axis1)
        if kind == JointType.REVOLUTE:
            _set_angular_row(
                loop,
                wp.int32(3),
                tangent0,
                wp.dot(alignment_error, tangent0),
                bias_rate,
                row_wrench0,
                row_wrench1,
                row_bias,
            )
            _set_angular_row(
                loop,
                wp.int32(4),
                tangent1,
                wp.dot(alignment_error, tangent1),
                bias_rate,
                row_wrench0,
                row_wrench1,
                row_bias,
            )
            return wp.int32(5)

        error = point1 - point0
        _set_point_row(
            loop,
            wp.int32(0),
            point0,
            point1,
            tangent0,
            wp.dot(error, tangent0),
            bias_rate,
            row_wrench0,
            row_wrench1,
            row_bias,
        )
        _set_point_row(
            loop,
            wp.int32(1),
            point0,
            point1,
            tangent1,
            wp.dot(error, tangent1),
            bias_rate,
            row_wrench0,
            row_wrench1,
            row_bias,
        )
        rotation_error = _quat_log(q1 * wp.quat_inverse(q0))
        axis_x = wp.quat_rotate(q0, wp.vec3(1.0, 0.0, 0.0))
        axis_y = wp.quat_rotate(q0, wp.vec3(0.0, 1.0, 0.0))
        axis_z = wp.quat_rotate(q0, wp.vec3(0.0, 0.0, 1.0))
        _set_angular_row(
            loop,
            wp.int32(2),
            axis_x,
            wp.dot(rotation_error, axis_x),
            bias_rate,
            row_wrench0,
            row_wrench1,
            row_bias,
        )
        _set_angular_row(
            loop,
            wp.int32(3),
            axis_y,
            wp.dot(rotation_error, axis_y),
            bias_rate,
            row_wrench0,
            row_wrench1,
            row_bias,
        )
        _set_angular_row(
            loop,
            wp.int32(4),
            axis_z,
            wp.dot(rotation_error, axis_z),
            bias_rate,
            row_wrench0,
            row_wrench1,
            row_bias,
        )
        return wp.int32(5)

    rotation_error = _quat_log(q1 * wp.quat_inverse(q0))
    for row in range(3):
        direction = wp.quat_rotate(
            q0,
            wp.vec3(
                wp.float32(1.0) if row == 0 else wp.float32(0.0),
                wp.float32(1.0) if row == 1 else wp.float32(0.0),
                wp.float32(1.0) if row == 2 else wp.float32(0.0),
            ),
        )
        _set_angular_row(
            loop,
            wp.int32(row + 3),
            direction,
            wp.dot(rotation_error, direction),
            bias_rate,
            row_wrench0,
            row_wrench1,
            row_bias,
        )
    return wp.int32(6)


@wp.func
def _accumulate_articulation_schur_tile(
    bodies: BodyContainer,
    articulation: wp.int32,
    body0: wp.int32,
    body1: wp.int32,
    loop: wp.int32,
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    schur_matrix: wp.array3d[wp.float32],
    body_work: wp.array2d[wp.spatial_vector],
    joint_work: wp.array2d[wp.float32],
    body_response: wp.array2d[wp.spatial_vector],
):
    """Accumulate six Schur columns with one cooperative tiled ABA traversal."""
    data = bodies.reduced
    start = data.articulation_start[articulation]
    end = data.articulation_end[articulation]
    articulation0 = data.body_articulation[body0]
    articulation1 = data.body_articulation[body1]
    zero_spatial = wp.tile_zeros(shape=_MAX_ROWS, dtype=wp.spatial_vector, storage="register")

    for joint in range(start, end):
        child = data.joint_child[joint]
        wp.tile_store(body_work[child], zero_spatial)
        wp.tile_store(body_response[child], zero_spatial)

    if articulation0 == articulation:
        target = body0 - wp.int32(1)
        wrench = wp.tile_load(row_wrench0[loop], shape=_MAX_ROWS, storage="register")
        wrench = wp.tile_map(_tile_wrench_about_origin, wrench, data.articulation_origin[articulation])
        current = wp.tile_load(body_work[target], shape=_MAX_ROWS, storage="register")
        wp.tile_store(
            body_work[target], wp.tile_map(_tile_spatial_add, current, wp.tile_map(_tile_spatial_negate, wrench))
        )
    if articulation1 == articulation:
        target = body1 - wp.int32(1)
        wrench = wp.tile_load(row_wrench1[loop], shape=_MAX_ROWS, storage="register")
        wrench = wp.tile_map(_tile_wrench_about_origin, wrench, data.articulation_origin[articulation])
        current = wp.tile_load(body_work[target], shape=_MAX_ROWS, storage="register")
        wp.tile_store(
            body_work[target], wp.tile_map(_tile_spatial_add, current, wp.tile_map(_tile_spatial_negate, wrench))
        )

    for reverse in range(end - start):
        joint = end - wp.int32(1) - reverse
        parent = data.joint_parent[joint]
        child = data.joint_child[joint]
        dof_start = data.joint_qd_start[joint]
        dof_end = data.joint_qd_start[joint + wp.int32(1)]
        dof_count = dof_end - dof_start
        p_tile = wp.tile_load(body_work[child], shape=_MAX_ROWS, storage="register")
        propagated = p_tile
        for row in range(_MAX_ROWS):
            if wp.int32(row) < dof_count:
                dof = dof_start + wp.int32(row)
                reduced_force = -wp.tile_map(_tile_spatial_dot, p_tile, data.joint_s[dof])
                wp.tile_store(joint_work[dof], reduced_force)
        for row in range(_MAX_ROWS):
            if wp.int32(row) < dof_count:
                dof = dof_start + wp.int32(row)
                d_inv_u = wp.tile_zeros(shape=_MAX_ROWS, dtype=wp.float32, storage="register")
                for column in range(_MAX_ROWS):
                    if wp.int32(column) < dof_count:
                        source = wp.tile_load(joint_work[dof_start + wp.int32(column)], shape=_MAX_ROWS)
                        d_inv_u += data.joint_d_inv[dof_start + wp.int32(row), column] * source
                propagated = wp.tile_map(
                    _tile_spatial_scale_add,
                    propagated,
                    d_inv_u,
                    data.joint_u[dof],
                )
        if parent >= wp.int32(0):
            parent_work = wp.tile_load(body_work[parent], shape=_MAX_ROWS, storage="register")
            wp.tile_store(body_work[parent], wp.tile_map(_tile_spatial_add, parent_work, propagated))

    for joint in range(start, end):
        parent = data.joint_parent[joint]
        child = data.joint_child[joint]
        dof_start = data.joint_qd_start[joint]
        dof_end = data.joint_qd_start[joint + wp.int32(1)]
        dof_count = dof_end - dof_start
        parent_response = wp.tile_zeros(shape=_MAX_ROWS, dtype=wp.spatial_vector, storage="register")
        if parent >= wp.int32(0):
            parent_response = wp.tile_load(body_response[parent], shape=_MAX_ROWS, storage="register")
        child_response = parent_response
        for row in range(_MAX_ROWS):
            if wp.int32(row) < dof_count:
                dof = dof_start + wp.int32(row)
                response = wp.tile_zeros(shape=_MAX_ROWS, dtype=wp.float32, storage="register")
                for column in range(_MAX_ROWS):
                    if wp.int32(column) < dof_count:
                        source_rhs = wp.tile_load(joint_work[dof_start + wp.int32(column)], shape=_MAX_ROWS)
                        source_rhs -= wp.tile_map(
                            _tile_spatial_dot,
                            parent_response,
                            data.joint_u[dof_start + wp.int32(column)],
                        )
                        response += data.joint_d_inv[dof_start + wp.int32(row), column] * source_rhs
                child_response = wp.tile_map(
                    _tile_spatial_scale_add,
                    child_response,
                    response,
                    data.joint_s[dof],
                )
        wp.tile_store(body_response[child], child_response)

    for row in range(_MAX_ROWS):
        contribution = wp.tile_zeros(shape=_MAX_ROWS, dtype=wp.float32, storage="register")
        if articulation0 == articulation:
            response0 = wp.tile_load(body_response[body0 - wp.int32(1)], shape=_MAX_ROWS, storage="register")
            local_wrench0 = _tile_wrench_about_origin(row_wrench0[loop, row], data.articulation_origin[articulation])
            contribution += wp.tile_map(_tile_spatial_dot, response0, local_wrench0)
        if articulation1 == articulation:
            response1 = wp.tile_load(body_response[body1 - wp.int32(1)], shape=_MAX_ROWS, storage="register")
            local_wrench1 = _tile_wrench_about_origin(row_wrench1[loop, row], data.articulation_origin[articulation])
            contribution += wp.tile_map(_tile_spatial_dot, response1, local_wrench1)
        current_schur = wp.tile_load(schur_matrix[loop, row], shape=_MAX_ROWS, storage="register")
        wp.tile_store(schur_matrix[loop, row], current_schur + contribution)


@wp.kernel(enable_backward=False)
def _prepare_reduced_loop_rows_flat_kernel(
    loop_joint: wp.array[wp.int32],
    joint_type: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_x_p: wp.array[wp.transform],
    joint_x_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    bodies: BodyContainer,
    idt: wp.float32,
    row_count: wp.array[wp.int32],
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    row_bias: wp.array2d[wp.float32],
):
    loop = wp.tid()
    bias_rate, _mass_coeff, _impulse_coeff = soft_constraint_coefficients(
        DEFAULT_HERTZ_LINEAR,
        DEFAULT_DAMPING_RATIO,
        wp.float32(1.0) / idt,
    )
    row_count[loop] = _prepare_loop_rows(
        loop,
        loop_joint[loop],
        joint_type,
        joint_parent,
        joint_child,
        joint_qd_start,
        joint_x_p,
        joint_x_c,
        joint_axis,
        bodies,
        bias_rate,
        row_wrench0,
        row_wrench1,
        row_bias,
    )


@wp.kernel(enable_backward=False, module="reduced_loop_tile")
def _assemble_reduced_loop_schur_tile_kernel(
    scheduled_loops: wp.array[wp.int32],
    schedule_start: wp.int32,
    loop_joint: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    bodies: BodyContainer,
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    schur_matrix: wp.array3d[wp.float32],
    body_work: wp.array2d[wp.spatial_vector],
    joint_work: wp.array2d[wp.float32],
    body_response: wp.array2d[wp.spatial_vector],
):
    loop = scheduled_loops[schedule_start + wp.tid()]
    joint = loop_joint[loop]
    body0 = joint_parent[joint] + wp.int32(1)
    body1 = joint_child[joint] + wp.int32(1)
    articulation0 = bodies.reduced.body_articulation[body0]
    articulation1 = bodies.reduced.body_articulation[body1]

    for row in range(_MAX_ROWS):
        value = wp.tile_zeros(shape=_MAX_ROWS, dtype=wp.float32, storage="register")
        if bodies.motion_type[body0] != MOTION_ARTICULATED and bodies.inverse_mass[body0] > wp.float32(0.0):
            wrench0 = wp.tile_load(row_wrench0[loop], shape=_MAX_ROWS, storage="register")
            response0 = wp.tile_map(
                _tile_rigid_wrench_response,
                wrench0,
                bodies.position[body0],
                bodies.inverse_mass[body0],
                mat33_from_sym6(bodies.inverse_inertia_world[body0]),
            )
            value += wp.tile_map(_tile_spatial_dot, response0, row_wrench0[loop, row])
        if bodies.motion_type[body1] != MOTION_ARTICULATED and bodies.inverse_mass[body1] > wp.float32(0.0):
            wrench1 = wp.tile_load(row_wrench1[loop], shape=_MAX_ROWS, storage="register")
            response1 = wp.tile_map(
                _tile_rigid_wrench_response,
                wrench1,
                bodies.position[body1],
                bodies.inverse_mass[body1],
                mat33_from_sym6(bodies.inverse_inertia_world[body1]),
            )
            value += wp.tile_map(_tile_spatial_dot, response1, row_wrench1[loop, row])
        wp.tile_store(schur_matrix[loop, row], value)

    for group in range(2):
        articulation = articulation0 if group == 0 else articulation1
        if articulation >= wp.int32(0) and (group == 0 or articulation != articulation0):
            _accumulate_articulation_schur_tile(
                bodies,
                articulation,
                body0,
                body1,
                loop,
                row_wrench0,
                row_wrench1,
                schur_matrix,
                body_work,
                joint_work,
                body_response,
            )


@wp.kernel(enable_backward=False)
def _assemble_reduced_loop_tree_columns_kernel(
    loop_joint: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    bodies: BodyContainer,
    row_count: wp.array[wp.int32],
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    loop_tree: wp.array[wp.int32],
    loop_slot: wp.array[wp.int32],
    tree_start: wp.array[wp.int32],
    tree_loops: wp.array[wp.int32],
    max_tree_loops: wp.int32,
    body_work: wp.array[wp.spatial_vector],
    body_response: wp.array[wp.spatial_vector],
    joint_work: wp.array[wp.float32],
    joint_response: wp.array[wp.float32],
    schur_matrix: wp.array3d[wp.float32],
    coupling: wp.array3d[wp.float32],
):
    """Assemble one column of a tree's loop Delassus matrix per thread.

    The thread of loop ``l``'s unit impulse ``c`` solves the tree's response in its own
    scratch copy and stores how the rows of every loop of the tree answer it:
    ``coupling[l * max_tree_loops + slot, row, c]``, ``l``'s own block also in
    ``schur_matrix``.
    """
    thread = wp.tid()
    loop = thread // _MAX_ROWS
    column = thread - loop * _MAX_ROWS
    first = tree_start[loop_tree[loop]]
    tree_count = tree_start[loop_tree[loop] + wp.int32(1)] - first
    own_slot = loop_slot[loop]
    if column >= row_count[loop]:
        for slot in range(tree_count):
            for row in range(_MAX_ROWS):
                coupling[loop * max_tree_loops + slot, row, column] = wp.float32(0.0)
        for row in range(_MAX_ROWS):
            schur_matrix[loop, row, column] = wp.float32(0.0)
        return

    data = bodies.reduced
    joint = loop_joint[loop]
    body0 = joint_parent[joint] + wp.int32(1)
    body1 = joint_child[joint] + wp.int32(1)
    articulation = wp.max(data.body_articulation[body0], data.body_articulation[body1])
    origin = data.articulation_origin[articulation]
    # The columns of a tree's loops interleave their scratch copies.
    copies = _MAX_ROWS * max_tree_loops
    copy = own_slot * _MAX_ROWS + column
    for tree_joint in range(data.articulation_start[articulation], data.articulation_end[articulation]):
        body_work[data.joint_child[tree_joint] * copies + copy] = wp.spatial_vector()
    if data.body_articulation[body0] == articulation:
        body_work[(body0 - wp.int32(1)) * copies + copy] -= _tile_wrench_about_origin(row_wrench0[loop, column], origin)
    if data.body_articulation[body1] == articulation:
        body_work[(body1 - wp.int32(1)) * copies + copy] -= _tile_wrench_about_origin(row_wrench1[loop, column], origin)
    _articulation_scratch_response(
        bodies, articulation, body_work, body_response, joint_work, joint_response, copies, copy
    )

    for slot in range(tree_count):
        other = tree_loops[first + slot]
        other_joint = loop_joint[other]
        other0 = joint_parent[other_joint] + wp.int32(1)
        other1 = joint_child[other_joint] + wp.int32(1)
        response0 = wp.spatial_vector()
        response1 = wp.spatial_vector()
        if data.body_articulation[other0] == articulation:
            response0 = body_response[(other0 - wp.int32(1)) * copies + copy]
        if data.body_articulation[other1] == articulation:
            response1 = body_response[(other1 - wp.int32(1)) * copies + copy]
        for row in range(_MAX_ROWS):
            value = wp.dot(response0, _tile_wrench_about_origin(row_wrench0[other, row], origin)) + wp.dot(
                response1, _tile_wrench_about_origin(row_wrench1[other, row], origin)
            )
            coupling[loop * max_tree_loops + slot, row, column] = value
            if slot == own_slot:
                schur_matrix[loop, row, column] = value


@wp.func
def _apply_loop_delta(
    loop: wp.int32,
    count: wp.int32,
    body0: wp.int32,
    body1: wp.int32,
    delta: _vec6,
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    bodies: BodyContainer,
):
    wrench0 = wp.spatial_vector()
    wrench1 = wp.spatial_vector()
    for row in range(_MAX_ROWS):
        if wp.int32(row) < count:
            wrench0 += delta[row] * row_wrench0[loop, row]
            wrench1 += delta[row] * row_wrench1[loop, row]
    _apply_pair_wrench(bodies, body0, wrench0, body1, wrench1)


@wp.kernel(enable_backward=False)
def _factor_warmstart_reduced_loops_kernel(
    scheduled_loops: wp.array[wp.int32],
    schedule_start: wp.int32,
    loop_joint: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    bodies: BodyContainer,
    warmstart: wp.bool,
    row_count: wp.array[wp.int32],
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    inverse_mass: wp.array3d[wp.float32],
    multiplier: wp.array2d[wp.float32],
):
    loop = scheduled_loops[schedule_start + wp.tid()]
    count = row_count[loop]
    matrix = _mat66(0.0)
    for row in range(_MAX_ROWS):
        for column in range(_MAX_ROWS):
            matrix[row, column] = inverse_mass[loop, row, column]
    matrix_inverse = _pseudoinverse_symmetric6(matrix, count)
    for row in range(_MAX_ROWS):
        for column in range(_MAX_ROWS):
            inverse_mass[loop, row, column] = matrix_inverse[row, column]
        if wp.int32(row) < count and matrix_inverse[row, row] == wp.float32(0.0):
            multiplier[loop, row] = wp.float32(0.0)

    if warmstart:
        joint = loop_joint[loop]
        body0 = joint_parent[joint] + wp.int32(1)
        body1 = joint_child[joint] + wp.int32(1)
        accumulated = _vec6(0.0)
        for row in range(_MAX_ROWS):
            if wp.int32(row) < count:
                accumulated[row] = multiplier[loop, row]
        _apply_loop_delta(loop, count, body0, body1, accumulated, row_wrench0, row_wrench1, bodies)


@wp.kernel(enable_backward=False)
def _iterate_reduced_loops_kernel(
    scheduled_loops: wp.array[wp.int32],
    schedule_start: wp.int32,
    loop_joint: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    bodies: BodyContainer,
    idt: wp.float32,
    sor_boost: wp.float32,
    use_bias: wp.bool,
    row_count: wp.array[wp.int32],
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    row_bias: wp.array2d[wp.float32],
    inverse_mass: wp.array3d[wp.float32],
    multiplier: wp.array2d[wp.float32],
):
    loop = scheduled_loops[schedule_start + wp.tid()]
    joint = loop_joint[loop]
    body0 = joint_parent[joint] + wp.int32(1)
    body1 = joint_child[joint] + wp.int32(1)
    count = row_count[loop]
    twist0 = _body_origin_twist(bodies, body0)
    twist1 = _body_origin_twist(bodies, body1)
    rhs = _vec6(0.0)
    old_multiplier = _vec6(0.0)
    for row in range(_MAX_ROWS):
        if wp.int32(row) < count:
            rhs[row] = wp.dot(row_wrench0[loop, row], twist0) + wp.dot(row_wrench1[loop, row], twist1)
            if use_bias:
                rhs[row] += row_bias[loop, row]
            old_multiplier[row] = multiplier[loop, row]

    delta_unsoftened = _vec6(0.0)
    for row in range(_MAX_ROWS):
        if wp.int32(row) < count:
            for column in range(_MAX_ROWS):
                if wp.int32(column) < count:
                    delta_unsoftened[row] -= inverse_mass[loop, row, column] * rhs[column]
    _bias_rate, mass_coeff, impulse_coeff = soft_constraint_coefficients(
        DEFAULT_HERTZ_LINEAR,
        DEFAULT_DAMPING_RATIO,
        wp.float32(1.0) / idt,
    )
    if not use_bias:
        # The relax phase solves the rows rigidly: their softness only scales the
        # position correction, so applied here it would leave a velocity that the
        # pose never integrates.
        mass_coeff = wp.float32(1.0)
        impulse_coeff = wp.float32(0.0)
    delta = _vec6(0.0)
    for row in range(_MAX_ROWS):
        if wp.int32(row) < count:
            delta[row] = sor_boost * (mass_coeff * delta_unsoftened[row] - impulse_coeff * old_multiplier[row])
            multiplier[loop, row] = old_multiplier[row] + delta[row]
    _apply_loop_delta(loop, count, body0, body1, delta, row_wrench0, row_wrench1, bodies)


_DIRECT_BLOCK_DIM = 32
# Largest padded loop-row count of one tree for the direct solve.
_MAX_DIRECT_ROWS = 96
# Relative pivot below which a loop row counts as dependent in the direct solve.
_DIRECT_PIVOT_TOLERANCE = wp.constant(wp.float32(1.0e-5))


@wp.kernel(enable_backward=False)
def _solve_reduced_loop_trees_direct_kernel(
    tree_start: wp.array[wp.int32],
    tree_loops: wp.array[wp.int32],
    max_tree_loops: wp.int32,
    row_capacity: wp.int32,
    loop_joint: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    bodies: BodyContainer,
    idt: wp.float32,
    use_bias: wp.bool,
    warmstart: wp.bool,
    row_count: wp.array[wp.int32],
    row_wrench0: wp.array2d[wp.spatial_vector],
    row_wrench1: wp.array2d[wp.spatial_vector],
    row_bias: wp.array2d[wp.float32],
    inverse_mass: wp.array3d[wp.float32],
    coupling: wp.array3d[wp.float32],
    multiplier: wp.array2d[wp.float32],
    body_response: wp.array[wp.spatial_vector],
    joint_response: wp.array[wp.float32],
    active_rows: wp.array2d[wp.int32],
    system: wp.array3d[wp.float32],
    rhs: wp.array2d[wp.float32],
    pivots: wp.array2d[wp.float32],
):
    """Solve one tree's loop rows rigidly: ``A delta = -(v + b)``.

    ``A`` is the tree's loop Delassus matrix through the tree's implicit factor (drives
    included), ``v`` the row velocities, ``b`` the positional bias and ``delta`` the change
    of the loop impulses; with a warm start ``v`` also takes ``A lambda`` of the impulses
    held from the last step, and ``delta`` then holds them too. The rows carry no softness:
    the soft block sweeps this solve replaced converge to ``(A + g D) delta = -(v + b + g D
    lambda)``, a stiff spring at the Nyquist rate that a driven closed chain under load
    stretches by about ``dt^2`` times its force (0.3-0.7 mm in DR Legs' ankles, which then
    folded). An exact solve needs no softness to stay stable. Rows that their loop's own block
    drops as dependent keep a zero impulse and stay out of the system, and a row whose pivot
    falls to roundoff of its diagonal depends on earlier rows and keeps a zero impulse too.

    One block of :data:`_DIRECT_BLOCK_DIM` lanes solves each tree in its ``system`` scratch
    and applies the impulses through the joint and link responses that
    :func:`_assemble_reduced_loop_tree_columns_kernel` left for every column.
    """
    thread = wp.tid()
    tree = thread // _DIRECT_BLOCK_DIM
    lane = thread - tree * _DIRECT_BLOCK_DIM
    first = tree_start[tree]
    tree_count = tree_start[tree + wp.int32(1)] - first
    # Lane loops keep uniform trip counts: every lane must reach every block barrier.
    row_iterations = (row_capacity + _DIRECT_BLOCK_DIM - wp.int32(1)) // _DIRECT_BLOCK_DIM

    # Gather the active rows, slot-major, as padded indices ``slot * _MAX_ROWS + row``.
    for iteration in range(row_iterations):
        padded = lane + iteration * _DIRECT_BLOCK_DIM
        slot = padded // _MAX_ROWS
        row = padded - slot * _MAX_ROWS
        if padded < row_capacity:
            active = wp.int32(0)
            if slot < tree_count:
                loop = tree_loops[first + slot]
                if row < row_count[loop] and inverse_mass[loop, row, row] != wp.float32(0.0):
                    active = wp.int32(1)
            active_rows[tree, padded] = active
    sync_block()
    if lane == wp.int32(0):
        size = wp.int32(0)
        for padded in range(row_capacity):
            if active_rows[tree, padded] != wp.int32(0):
                active_rows[tree, size] = padded
                size += wp.int32(1)
        for padded in range(size, row_capacity):
            active_rows[tree, padded] = wp.int32(-1)
    sync_block()

    for iteration in range(row_iterations):
        index = lane + iteration * _DIRECT_BLOCK_DIM
        if index < row_capacity:
            padded = active_rows[tree, index]
            if padded >= wp.int32(0):
                slot = padded // _MAX_ROWS
                row = padded - slot * _MAX_ROWS
                loop = tree_loops[first + slot]
                joint = loop_joint[loop]
                twist0 = _body_origin_twist(bodies, joint_parent[joint] + wp.int32(1))
                twist1 = _body_origin_twist(bodies, joint_child[joint] + wp.int32(1))
                value = wp.dot(row_wrench0[loop, row], twist0) + wp.dot(row_wrench1[loop, row], twist1)
                if use_bias:
                    value += row_bias[loop, row]
                for column_index in range(row_capacity):
                    column_padded = active_rows[tree, column_index]
                    if column_padded < wp.int32(0):
                        break
                    column_slot = column_padded // _MAX_ROWS
                    column = column_padded - column_slot * _MAX_ROWS
                    other = tree_loops[first + column_slot]
                    response = coupling[other * max_tree_loops + slot, row, column]
                    if warmstart:
                        # The warm start's impulses reach the bodies after this solve.
                        value += response * multiplier[other, column]
                    if column_index <= index:
                        system[tree, index, column_index] = response
                        if column_index == index:
                            pivots[tree, index] = response
                rhs[tree, index] = -value
    sync_block()
    size = row_capacity
    for index in range(row_capacity):
        if size == row_capacity and active_rows[tree, index] < wp.int32(0):
            size = index

    # Cholesky factor of the lower triangle, then both triangular solves. Like the loop
    # blocks' own factors, a row whose pivot falls to roundoff of its diagonal depends on
    # earlier rows across loops and keeps a zero impulse.
    for pivot in range(size):
        squared = system[tree, pivot, pivot]
        diagonal = wp.float32(0.0)
        inverse = wp.float32(0.0)
        if squared > _DIRECT_PIVOT_TOLERANCE * pivots[tree, pivot]:
            diagonal = wp.sqrt(squared)
            inverse = wp.float32(1.0) / diagonal
        sync_block()
        for iteration in range(row_iterations):
            index = lane + iteration * _DIRECT_BLOCK_DIM
            if index == pivot:
                pivots[tree, pivot] = diagonal
                # The diagonal also stays in the factor, for the contact row projection.
                system[tree, pivot, pivot] = diagonal
            elif index > pivot and index < size:
                system[tree, index, pivot] = system[tree, index, pivot] * inverse
        sync_block()
        for iteration in range(row_iterations):
            index = lane + iteration * _DIRECT_BLOCK_DIM
            if index > pivot and index < size:
                factor = system[tree, index, pivot]
                for column_index in range(pivot + 1, index + 1):
                    system[tree, index, column_index] = (
                        system[tree, index, column_index] - factor * system[tree, column_index, pivot]
                    )
        sync_block()
    for pivot in range(size):
        solution = wp.float32(0.0)
        if pivots[tree, pivot] > wp.float32(0.0):
            solution = rhs[tree, pivot] / pivots[tree, pivot]
        sync_block()
        for iteration in range(row_iterations):
            index = lane + iteration * _DIRECT_BLOCK_DIM
            if index == pivot:
                rhs[tree, pivot] = solution
            elif index > pivot and index < size:
                rhs[tree, index] = rhs[tree, index] - system[tree, index, pivot] * solution
        sync_block()
    for reverse in range(size):
        pivot = size - wp.int32(1) - reverse
        solution = wp.float32(0.0)
        if pivots[tree, pivot] > wp.float32(0.0):
            solution = rhs[tree, pivot] / pivots[tree, pivot]
        sync_block()
        for iteration in range(row_iterations):
            index = lane + iteration * _DIRECT_BLOCK_DIM
            if index == pivot:
                rhs[tree, pivot] = solution
            elif index < pivot:
                rhs[tree, index] = rhs[tree, index] - system[tree, pivot, index] * solution
        sync_block()

    # Scatter the impulses to padded rows: the change, or with a warm start the whole
    # multiplier, which the bodies have not felt yet. Dropped rows change by zero.
    for iteration in range(row_iterations):
        padded = lane + iteration * _DIRECT_BLOCK_DIM
        if padded < row_capacity:
            pivots[tree, padded] = wp.float32(0.0)
    sync_block()
    for iteration in range(row_iterations):
        index = lane + iteration * _DIRECT_BLOCK_DIM
        if index < size:
            padded = active_rows[tree, index]
            slot = padded // _MAX_ROWS
            row = padded - slot * _MAX_ROWS
            loop = tree_loops[first + slot]
            multiplier[loop, row] = multiplier[loop, row] + rhs[tree, index]
            pivots[tree, padded] = rhs[tree, index]
    sync_block()
    if warmstart:
        for iteration in range(row_iterations):
            padded = lane + iteration * _DIRECT_BLOCK_DIM
            slot = padded // _MAX_ROWS
            row = padded - slot * _MAX_ROWS
            if padded < row_capacity and slot < tree_count:
                loop = tree_loops[first + slot]
                if row < row_count[loop]:
                    pivots[tree, padded] = multiplier[loop, row]
        sync_block()
    if tree_count == wp.int32(0):
        return

    # The assembly left every column's joint and link response in its scratch copy, so
    # the impulses reach the tree as dense sums, one joint or link per lane.
    data = bodies.reduced
    joint = loop_joint[tree_loops[first]]
    articulation = wp.max(
        data.body_articulation[joint_parent[joint] + wp.int32(1)],
        data.body_articulation[joint_child[joint] + wp.int32(1)],
    )
    start = data.articulation_start[articulation]
    end = data.articulation_end[articulation]
    dof_start = data.joint_qd_start[start]
    for dof in range(dof_start + lane, data.joint_qd_start[end], _DIRECT_BLOCK_DIM):
        joint_change = wp.float32(0.0)
        for copy in range(row_capacity):
            joint_change += pivots[tree, copy] * joint_response[dof * row_capacity + copy]
        data.joint_qd[dof] += joint_change
    for tree_joint in range(start + lane, end, _DIRECT_BLOCK_DIM):
        child = data.joint_child[tree_joint]
        link_change = wp.spatial_vector()
        for copy in range(row_capacity):
            link_change += pivots[tree, copy] * body_response[child * row_capacity + copy]
        body = child + wp.int32(1)
        omega = wp.spatial_bottom(link_change)
        local_com_position = wp.transform_get_translation(data.body_q_com[child])
        bodies.angular_velocity[body] = bodies.angular_velocity[body] + omega
        bodies.velocity[body] = (
            bodies.velocity[body] + wp.spatial_top(link_change) + wp.cross(omega, local_com_position)
        )


@wp.kernel(enable_backward=False)
def _solve_loop_projector_columns_kernel(
    tree_articulation: wp.array[wp.int32],
    row_capacity: wp.int32,
    active_rows: wp.array2d[wp.int32],
    system: wp.array3d[wp.float32],
    loop_joint_response: wp.array[wp.float32],
    bodies: BodyContainer,
    solved: wp.array3d[wp.float32],
):
    """Solve ``A g = Y^T e_i`` for one tree DOF ``i``: column ``i`` of ``A^-1 Y^T``.

    ``A`` is the factor :func:`_solve_reduced_loop_trees_direct_kernel` left in ``system``
    (dependent rows keep zero) and row ``k`` of ``Y^T`` holds how DOF ``i`` answers loop row
    ``k``'s unit impulse.
    """
    tree, local = wp.tid()
    data = bodies.reduced
    articulation = tree_articulation[tree]
    dof_start = data.joint_qd_start[data.articulation_start[articulation]]
    if local >= data.joint_qd_start[data.articulation_end[articulation]] - dof_start:
        return
    dof = dof_start + local
    size = wp.int32(0)
    for index in range(row_capacity):
        if active_rows[tree, index] < wp.int32(0):
            break
        size += wp.int32(1)
    for index in range(size):
        diagonal = system[tree, index, index]
        value = wp.float32(0.0)
        if diagonal > wp.float32(0.0):
            value = loop_joint_response[dof * row_capacity + active_rows[tree, index]]
            for column in range(index):
                value -= system[tree, index, column] * solved[tree, column, local]
            value /= diagonal
        solved[tree, index, local] = value
    for reverse in range(size):
        index = size - wp.int32(1) - reverse
        diagonal = system[tree, index, index]
        value = wp.float32(0.0)
        if diagonal > wp.float32(0.0):
            value = solved[tree, index, local]
            for column in range(index + wp.int32(1), size):
                value -= system[tree, column, index] * solved[tree, column, local]
            value /= diagonal
        solved[tree, index, local] = value


@wp.kernel(enable_backward=False)
def _form_loop_projector_kernel(
    tree_articulation: wp.array[wp.int32],
    row_capacity: wp.int32,
    active_rows: wp.array2d[wp.int32],
    loop_joint_response: wp.array[wp.float32],
    bodies: BodyContainer,
    solved: wp.array3d[wp.float32],
    projector: wp.array3d[wp.float32],
):
    """Form one entry of a tree's loop projector ``K = Y A^-1 Y^T``."""
    tree, row, column = wp.tid()
    data = bodies.reduced
    articulation = tree_articulation[tree]
    dof_start = data.joint_qd_start[data.articulation_start[articulation]]
    dof_count = data.joint_qd_start[data.articulation_end[articulation]] - dof_start
    if row >= dof_count or column >= dof_count:
        return
    value = wp.float32(0.0)
    for index in range(row_capacity):
        padded = active_rows[tree, index]
        if padded < wp.int32(0):
            break
        value += loop_joint_response[(dof_start + row) * row_capacity + padded] * solved[tree, index, column]
    projector[tree, row, column] = value


@wp.func
def _loop_projected_row(
    articulation_loop_tree: wp.array[wp.int32],
    enabled: wp.array[wp.int32],
    row_count_array: wp.array[wp.int32],
    max_page_count: wp.array[wp.int32],
    page_index: wp.array[wp.int32],
    prepare: wp.bool,
    articulation: wp.int32,
    row: wp.int32,
) -> wp.vec2i:
    """Return ``(packed articulation, packed row)`` of a contact row to project, or ``-1`` entries.

    Rows that the row build kept from an earlier pass at this pose (cached pages without
    ``prepare``) are projected already and stay as they are.
    """
    skip = wp.vec2i(-1, -1)
    if articulation_loop_tree[articulation] < wp.int32(0) or enabled[articulation] == wp.int32(0):
        return skip
    page = page_index[0]
    if not prepare and (
        page == wp.int32(0) or (page == wp.int32(1) and max_page_count[0] <= wp.int32(_CONTACT_CACHED_PAGE_COUNT))
    ):
        return skip
    storage_page = wp.min(page, wp.int32(_CONTACT_CACHED_PAGE_COUNT - 1))
    packed_articulation = articulation * wp.int32(_CONTACT_CACHED_PAGE_COUNT) + storage_page
    if row >= row_count_array[packed_articulation]:
        return skip
    return wp.vec2i(packed_articulation, storage_page * wp.int32(_CONTACT_MAX_ROWS) + row)


@wp.kernel(enable_backward=False)
def _project_contact_rows_on_loops_kernel(
    articulation_loop_tree: wp.array[wp.int32],
    projector: wp.array3d[wp.float32],
    bodies: BodyContainer,
    enabled: wp.array[wp.int32],
    row_count_array: wp.array[wp.int32],
    max_page_count: wp.array[wp.int32],
    page_index: wp.array[wp.int32],
    prepare: wp.bool,
    packed_jacobian: wp.array2d[wp.float32],
    packed_response: wp.array2d[wp.float32],
):
    """Project one DOF of a tree's contact row response onto the motions its loops allow.

    The contact rows answer an impulse through the tree alone, ``R = M^-1 J^T``. With the
    tree's loop rows held, the impulse answers as ``R - K J^T`` with the tree's loop
    projector ``K = Y A^-1 Y^T``: ``Y`` are the loop columns' joint responses and ``A`` the
    loop Delassus matrix that :func:`_solve_reduced_loop_trees_direct_kernel` factored at
    this pose, dependent rows left out. The contact sweeps then see the closed chain's
    mobility, so they converge on the same rigid system as the loop solve instead of
    alternating with it: without the projection each sweep pushes the tree as if it were
    open and the next loop solve takes much of the push back, and with rigid loop rows that
    alternation lets DR Legs' feet slide and the robot blow up within 2 s.

    One thread per DOF, so a warp reads each Jacobian entry once for all its lanes.
    """
    articulation, row, local = wp.tid()
    rows = _loop_projected_row(
        articulation_loop_tree, enabled, row_count_array, max_page_count, page_index, prepare, articulation, row
    )
    if rows[0] < wp.int32(0):
        return
    data = bodies.reduced
    dof_start = data.joint_qd_start[data.articulation_start[articulation]]
    dof_count = data.joint_qd_start[data.articulation_end[articulation]] - dof_start
    if local >= dof_count:
        return
    tree = articulation_loop_tree[articulation]
    packed_row = rows[1]
    response = packed_response[packed_row, dof_start + local]
    for column in range(dof_count):
        response -= projector[tree, column, local] * packed_jacobian[packed_row, dof_start + column]
    packed_response[packed_row, dof_start + local] = response


@wp.kernel(enable_backward=False)
def _store_loop_projected_row_mass_kernel(
    articulation_loop_tree: wp.array[wp.int32],
    bodies: BodyContainer,
    cc: ContactContainer,
    enabled: wp.array[wp.int32],
    row_count_array: wp.array[wp.int32],
    row_body: wp.array2d[wp.int32],
    row_wrench: wp.array2d[wp.spatial_vector],
    row_body_pair: wp.array2d[wp.int32],
    row_wrench_pair: wp.array2d[wp.spatial_vector],
    point_contact: wp.array2d[wp.int32],
    max_page_count: wp.array[wp.int32],
    page_index: wp.array[wp.int32],
    prepare: wp.bool,
    packed_jacobian: wp.array2d[wp.float32],
    packed_response: wp.array2d[wp.float32],
):
    """Store a projected point row's effective mass from its projected response."""
    articulation, row = wp.tid()
    rows = _loop_projected_row(
        articulation_loop_tree, enabled, row_count_array, max_page_count, page_index, prepare, articulation, row
    )
    if rows[0] < wp.int32(0):
        return
    data = bodies.reduced
    dof_start = data.joint_qd_start[data.articulation_start[articulation]]
    dof_end = data.joint_qd_start[data.articulation_end[articulation]]
    packed_articulation = rows[0]
    packed_row = rows[1]
    inverse_mass = wp.float32(0.0)
    for dof in range(dof_start, dof_end):
        inverse_mass += packed_jacobian[packed_row, dof] * packed_response[packed_row, dof]
    _store_point_row_effective_mass(
        bodies,
        cc,
        point_contact,
        packed_articulation,
        row,
        row_body[packed_articulation, row],
        row_wrench[packed_articulation, row],
        row_body_pair[packed_articulation, row],
        row_wrench_pair[packed_articulation, row],
        inverse_mass,
        False,
    )


class ReducedLoopSystem:
    """Graph-stable dense block solver for loop joints touching reduced trees."""

    _SUPPORTED_TYPES = (
        int(JointType.BALL),
        int(JointType.REVOLUTE),
        int(JointType.PRISMATIC),
        int(JointType.FIXED),
    )

    def __init__(self, model: Model, body_is_reduced: np.ndarray):
        joint_articulation = model.joint_articulation.numpy()
        parent = model.joint_parent.numpy()
        child = model.joint_child.numpy()
        body_world = model.body_world.numpy()
        joint_type = model.joint_type.numpy()
        loops: list[tuple[int, int]] = []
        for joint in range(int(model.joint_count)):
            if int(joint_articulation[joint]) >= 0:
                continue
            parent_reduced = int(parent[joint]) >= 0 and bool(body_is_reduced[int(parent[joint])])
            child_reduced = int(child[joint]) >= 0 and bool(body_is_reduced[int(child[joint])])
            if not (parent_reduced or child_reduced):
                continue
            kind = int(joint_type[joint])
            if kind not in self._SUPPORTED_TYPES:
                raise NotImplementedError(f"reduced PhoenX loop joint {joint} has unsupported JointType value {kind}")
            endpoint = int(child[joint]) if int(child[joint]) >= 0 else int(parent[joint])
            world = max(0, int(body_world[endpoint]))
            loops.append((world, joint))

        loops.sort()
        self.count = len(loops)
        self.device = model.device
        self.joint_indices_np = np.asarray([joint for _world, joint in loops], dtype=np.int32)

        body_articulation = np.full(int(model.body_count), -1, dtype=np.int32)
        articulation_start = model.articulation_start.numpy()
        articulation_end = model.articulation_end.numpy()
        for articulation in range(int(model.articulation_count)):
            start = int(articulation_start[articulation])
            end = int(articulation_end[articulation])
            body_articulation[child[start:end]] = articulation

        # Loops in one color touch disjoint trees/bodies, so their tiled ABA
        # scratch and their PGS velocity updates are race-free.
        dependency_colors: dict[int, set[int]] = {}
        loop_colors = np.zeros(self.count, dtype=np.int32)
        color_count = 0
        dependency_body_offset = int(model.articulation_count)
        for loop, joint in enumerate(self.joint_indices_np):
            dependencies: set[int] = set()
            for body in (int(parent[joint]), int(child[joint])):
                if body < 0:
                    continue
                articulation = int(body_articulation[body])
                dependency = articulation if articulation >= 0 else dependency_body_offset + body
                dependencies.add(dependency)
            forbidden: set[int] = set()
            for dependency in dependencies:
                forbidden.update(dependency_colors.get(dependency, ()))
            color = 0
            while color in forbidden:
                color += 1
            loop_colors[loop] = color
            color_count = max(color_count, color + 1)
            for dependency in dependencies:
                dependency_colors.setdefault(dependency, set()).add(color)

        loops_by_color = [np.flatnonzero(loop_colors == color) for color in range(color_count)]
        color_starts = np.zeros(color_count + 1, dtype=np.int32)
        for color, color_loops in enumerate(loops_by_color):
            color_starts[color + 1] = color_starts[color] + len(color_loops)
        scheduled_loops = np.concatenate(loops_by_color).astype(np.int32) if loops_by_color else np.empty(0, np.int32)
        self.color_count = color_count
        self.color_starts_np = color_starts
        self.scheduled_loops = wp.array(scheduled_loops, dtype=wp.int32, device=self.device)
        self.loop_joint = wp.array(self.joint_indices_np, dtype=wp.int32, device=self.device)
        capacity = max(1, self.count)
        self.row_count = wp.zeros(capacity, dtype=wp.int32, device=self.device)
        self.row_wrench0 = wp.zeros((capacity, _MAX_ROWS), dtype=wp.spatial_vector, device=self.device)
        self.row_wrench1 = wp.zeros((capacity, _MAX_ROWS), dtype=wp.spatial_vector, device=self.device)
        self.row_bias = wp.zeros((capacity, _MAX_ROWS), dtype=wp.float32, device=self.device)
        self.inverse_mass = wp.zeros((capacity, _MAX_ROWS, _MAX_ROWS), dtype=wp.float32, device=self.device)
        self.multiplier = wp.zeros((capacity, _MAX_ROWS), dtype=wp.float32, device=self.device)

        # Loops whose bodies all belong to one reduced tree are solved directly, one block
        # per tree, see _solve_reduced_loop_trees_direct_kernel; other loops, and trees
        # with more loop rows than _MAX_DIRECT_ROWS, keep the color sweeps through the bodies.
        loop_tree_articulation = np.full(self.count, -1, dtype=np.int32)
        contact_space = self.count > 0
        for loop, joint in enumerate(self.joint_indices_np):
            touched = set()
            for body in (int(parent[joint]), int(child[joint])):
                if body < 0:
                    continue
                if not bool(body_is_reduced[body]) or int(body_articulation[body]) < 0:
                    contact_space = False
                touched.add(int(body_articulation[body]))
            if len(touched) != 1:
                contact_space = False
            else:
                loop_tree_articulation[loop] = touched.pop()
        self.contact_space = contact_space
        if contact_space:
            trees = sorted(set(loop_tree_articulation.tolist()))
            tree_of_articulation = {articulation: index for index, articulation in enumerate(trees)}
            members: list[list[int]] = [[] for _ in trees]
            for loop in scheduled_loops.tolist():
                members[tree_of_articulation[int(loop_tree_articulation[loop])]].append(int(loop))
            tree_start = np.zeros(len(trees) + 1, dtype=np.int32)
            for index, tree_members in enumerate(members):
                tree_start[index + 1] = tree_start[index] + len(tree_members)
            loop_tree = np.zeros(self.count, dtype=np.int32)
            for loop in range(self.count):
                loop_tree[loop] = tree_of_articulation[int(loop_tree_articulation[loop])]
            self.max_tree_loops = max(len(tree_members) for tree_members in members)
            contact_space = _MAX_ROWS * self.max_tree_loops <= _MAX_DIRECT_ROWS
            self.contact_space = contact_space
        loop_slot = np.zeros(capacity, dtype=np.int32)
        if contact_space:
            for tree_members in members:
                loop_slot[tree_members] = np.arange(len(tree_members), dtype=np.int32)
            self.tree_count = len(trees)
            self.tree_start = wp.array(tree_start, dtype=wp.int32, device=self.device)
            self.tree_loops = wp.array(np.concatenate(members).astype(np.int32), dtype=wp.int32, device=self.device)
            self.loop_tree = wp.array(loop_tree, dtype=wp.int32, device=self.device)
        else:
            self.tree_count = 0
            self.max_tree_loops = 1
            self.tree_start = wp.zeros(1, dtype=wp.int32, device=self.device)
            self.tree_loops = wp.zeros(1, dtype=wp.int32, device=self.device)
            self.loop_tree = wp.zeros(capacity, dtype=wp.int32, device=self.device)
        self.coupling = wp.zeros(
            (capacity * self.max_tree_loops if contact_space else 1, _MAX_ROWS, _MAX_ROWS),
            dtype=wp.float32,
            device=self.device,
        )
        self.loop_slot = wp.array(loop_slot, dtype=wp.int32, device=self.device)
        body_rows = max(1, int(model.body_count))
        dof_rows = max(1, int(model.joint_dof_count))
        if contact_space:
            # Every column of a tree's loop Delassus matrix assembles in its own scratch copy.
            copies = _MAX_ROWS * self.max_tree_loops
            self.column_body_work = wp.zeros(copies * body_rows, dtype=wp.spatial_vector, device=self.device)
            self.column_body_response = wp.zeros_like(self.column_body_work)
            self.column_joint_work = wp.zeros(copies * dof_rows, dtype=wp.float32, device=self.device)
            self.column_joint_response = wp.zeros_like(self.column_joint_work)
            body_rows = dof_rows = 1
        self.tile_body_work = wp.zeros((body_rows, _MAX_ROWS), dtype=wp.spatial_vector, device=self.device)
        self.tile_joint_work = wp.zeros((dof_rows, _MAX_ROWS), dtype=wp.float32, device=self.device)
        self.tile_body_response = wp.zeros_like(self.tile_body_work)
        direct_rows = _MAX_ROWS * self.max_tree_loops if contact_space else 1
        self.direct_system = wp.zeros(
            (max(1, self.tree_count), direct_rows, direct_rows), dtype=wp.float32, device=self.device
        )
        self.direct_rhs = wp.zeros((max(1, self.tree_count), direct_rows), dtype=wp.float32, device=self.device)
        self.direct_pivots = wp.zeros_like(self.direct_rhs)
        self.direct_active_rows = wp.zeros((max(1, self.tree_count), direct_rows), dtype=wp.int32, device=self.device)
        # Per articulation, the tree whose loop factor projects its contact rows, or -1; the
        # trees' projectors K = Y A^-1 Y^T and their scratch, see project_contact_rows.
        articulation_loop_tree = np.full(max(1, int(model.articulation_count)), -1, dtype=np.int32)
        tree_articulation = np.zeros(max(1, self.tree_count), dtype=np.int32)
        self.max_tree_dofs = 1
        if contact_space:
            joint_qd_start = model.joint_qd_start.numpy()
            for articulation, index in tree_of_articulation.items():
                articulation_loop_tree[articulation] = index
                tree_articulation[index] = articulation
                dof_count = int(joint_qd_start[int(articulation_end[articulation])]) - int(
                    joint_qd_start[int(articulation_start[articulation])]
                )
                self.max_tree_dofs = max(self.max_tree_dofs, dof_count)
        self.articulation_loop_tree = wp.array(articulation_loop_tree, dtype=wp.int32, device=self.device)
        self.tree_articulation = wp.array(tree_articulation, dtype=wp.int32, device=self.device)
        projector_trees = max(1, self.tree_count) if contact_space else 1
        self.contact_projector = wp.zeros(
            (projector_trees, self.max_tree_dofs, self.max_tree_dofs), dtype=wp.float32, device=self.device
        )
        self.contact_projector_solved = wp.zeros(
            (projector_trees, direct_rows, self.max_tree_dofs), dtype=wp.float32, device=self.device
        )

    def solve(
        self,
        model: Model,
        bodies: BodyContainer,
        idt: wp.float32,
        sor_boost: float,
        iterations: int,
        *,
        use_bias: bool,
        warmstart: bool,
    ) -> None:
        if self.count == 0 or iterations <= 0:
            return
        wp.launch(
            _prepare_reduced_loop_rows_flat_kernel,
            dim=self.count,
            inputs=[
                self.loop_joint,
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_qd_start,
                model.joint_X_p,
                model.joint_X_c,
                model.joint_axis,
                bodies,
                idt,
            ],
            outputs=[
                self.row_count,
                self.row_wrench0,
                self.row_wrench1,
                self.row_bias,
            ],
            device=self.device,
        )
        if self.contact_space:
            wp.launch(
                _assemble_reduced_loop_tree_columns_kernel,
                dim=self.count * _MAX_ROWS,
                inputs=[
                    self.loop_joint,
                    model.joint_parent,
                    model.joint_child,
                    bodies,
                    self.row_count,
                    self.row_wrench0,
                    self.row_wrench1,
                    self.loop_tree,
                    self.loop_slot,
                    self.tree_start,
                    self.tree_loops,
                    wp.int32(self.max_tree_loops),
                ],
                outputs=[
                    self.column_body_work,
                    self.column_body_response,
                    self.column_joint_work,
                    self.column_joint_response,
                    self.inverse_mass,
                    self.coupling,
                ],
                device=self.device,
            )
            # Tree-local loops apply no warm start here, so they all factor at once.
            launch_ranges = [(0, self.count)]
        else:
            launch_ranges = [
                (int(self.color_starts_np[c]), int(self.color_starts_np[c + 1])) for c in range(self.color_count)
            ]
            for color_start, color_end in launch_ranges:
                wp.launch_tiled(
                    _assemble_reduced_loop_schur_tile_kernel,
                    dim=[color_end - color_start],
                    inputs=[
                        self.scheduled_loops,
                        wp.int32(color_start),
                        self.loop_joint,
                        model.joint_parent,
                        model.joint_child,
                        bodies,
                        self.row_wrench0,
                        self.row_wrench1,
                    ],
                    outputs=[
                        self.inverse_mass,
                        self.tile_body_work,
                        self.tile_joint_work,
                        self.tile_body_response,
                    ],
                    block_dim=_SCHUR_BLOCK_DIM,
                    device=self.device,
                )
        for color_start, color_end in launch_ranges:
            wp.launch(
                _factor_warmstart_reduced_loops_kernel,
                dim=color_end - color_start,
                inputs=[
                    self.scheduled_loops,
                    wp.int32(color_start),
                    self.loop_joint,
                    model.joint_parent,
                    model.joint_child,
                    bodies,
                    # The direct tree solve applies the warm start itself.
                    wp.bool(warmstart and not self.contact_space),
                    self.row_count,
                    self.row_wrench0,
                    self.row_wrench1,
                    self.inverse_mass,
                    self.multiplier,
                ],
                device=self.device,
            )
        if self.contact_space:
            self._solve_trees_direct(model, bodies, idt, use_bias=use_bias, warmstart=warmstart)
            return
        for iteration in range(iterations):
            for color_offset in range(self.color_count):
                color = color_offset if (iteration & 1) == 0 else self.color_count - 1 - color_offset
                color_start = int(self.color_starts_np[color])
                color_end = int(self.color_starts_np[color + 1])
                wp.launch(
                    _iterate_reduced_loops_kernel,
                    dim=color_end - color_start,
                    inputs=[
                        self.scheduled_loops,
                        wp.int32(color_start),
                        self.loop_joint,
                        model.joint_parent,
                        model.joint_child,
                        bodies,
                        idt,
                        wp.float32(sor_boost),
                        wp.bool(use_bias),
                        self.row_count,
                        self.row_wrench0,
                        self.row_wrench1,
                        self.row_bias,
                        self.inverse_mass,
                        self.multiplier,
                    ],
                    device=self.device,
                )

    def _solve_trees_direct(
        self, model: Model, bodies: BodyContainer, idt: wp.float32, *, use_bias: bool, warmstart: bool
    ):
        wp.launch(
            _solve_reduced_loop_trees_direct_kernel,
            dim=self.tree_count * _DIRECT_BLOCK_DIM,
            inputs=[
                self.tree_start,
                self.tree_loops,
                wp.int32(self.max_tree_loops),
                wp.int32(_MAX_ROWS * self.max_tree_loops),
                self.loop_joint,
                model.joint_parent,
                model.joint_child,
                bodies,
                idt,
                wp.bool(use_bias),
                wp.bool(warmstart),
                self.row_count,
                self.row_wrench0,
                self.row_wrench1,
                self.row_bias,
                self.inverse_mass,
                self.coupling,
                self.multiplier,
                self.column_body_response,
                self.column_joint_response,
                self.direct_active_rows,
                self.direct_system,
                self.direct_rhs,
                self.direct_pivots,
            ],
            block_dim=_DIRECT_BLOCK_DIM,
            device=self.device,
        )

    def project_contact_rows(self, contact, bodies: BodyContainer, cc: ContactContainer, prepare: bool) -> None:
        """Project the contact rows of :class:`ReducedContactBlockSystem` ``contact`` onto the loops.

        Runs after the contact rows of the current page are built and after :meth:`solve`
        factored the loop system at the same pose, so the contacts that follow the loop solve
        keep the loops closed. Forms each tree's projector ``K = Y A^-1 Y^T`` from that factor,
        then updates every row, see :func:`_project_contact_rows_on_loops_kernel`.
        """
        if not self.contact_space or self.tree_count == 0:
            return
        row_capacity = wp.int32(_MAX_ROWS * self.max_tree_loops)
        wp.launch(
            _solve_loop_projector_columns_kernel,
            dim=(self.tree_count, self.max_tree_dofs),
            inputs=[
                self.tree_articulation,
                row_capacity,
                self.direct_active_rows,
                self.direct_system,
                self.column_joint_response,
                bodies,
            ],
            outputs=[self.contact_projector_solved],
            device=self.device,
        )
        wp.launch(
            _form_loop_projector_kernel,
            dim=(self.tree_count, self.max_tree_dofs, self.max_tree_dofs),
            inputs=[
                self.tree_articulation,
                row_capacity,
                self.direct_active_rows,
                self.column_joint_response,
                bodies,
                self.contact_projector_solved,
            ],
            outputs=[self.contact_projector],
            device=self.device,
        )
        wp.launch(
            _project_contact_rows_on_loops_kernel,
            dim=(self.articulation_loop_tree.shape[0], _CONTACT_MAX_ROWS, self.max_tree_dofs),
            inputs=[
                self.articulation_loop_tree,
                self.contact_projector,
                bodies,
                contact.enabled,
                contact.row_count,
                contact.max_page_count,
                contact.page_index,
                wp.bool(prepare),
                contact.packed_jacobian,
            ],
            outputs=[contact.packed_response],
            device=self.device,
        )
        if contact.patch_rows:
            return
        wp.launch(
            _store_loop_projected_row_mass_kernel,
            dim=(self.articulation_loop_tree.shape[0], _CONTACT_MAX_ROWS),
            inputs=[
                self.articulation_loop_tree,
                bodies,
                cc,
                contact.enabled,
                contact.row_count,
                contact.row_body,
                contact.row_wrench,
                contact.row_body_pair,
                contact.row_wrench_pair,
                contact.point_contact,
                contact.max_page_count,
                contact.page_index,
                wp.bool(prepare),
                contact.packed_jacobian,
                contact.packed_response,
            ],
            device=self.device,
        )


__all__ = ["ReducedLoopSystem"]
