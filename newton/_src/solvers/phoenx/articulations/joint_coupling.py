# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Soft bilateral rows that couple two joint coordinates: mimic joints and MuJoCo joint equalities.

Each row holds ``C = q_follower - p(q_leader) = 0`` as a PhoenX soft row with the
stiff default linear spring and damping ratio one, like the loop joints. Its
Jacobian is ``e_follower - p'(q_leader) e_leader`` in joint space. A row is
solved in the coordinates that own its joints:

- Reduced trees apply the row's generalized impulse through the tree's
  articulated-body factor, so the row's effective mass is exact.
- Maximal joints apply the row's joint-space impulse across each of its joints:
  the child turns about (or slides along) the joint axis as if pinned to the
  parent at the joint anchor, and the parent takes the opposite linear and
  angular momentum, so momentum is conserved and the joints stay assembled.
  The row's mobility is the rate change those velocity changes produce, which
  approximates the jointed mechanism; free-body mobility would overstate it
  several times and leave the soft row that much weaker under load. The rows
  run just before the joint and contact sweeps of each solve and relax phase,
  which then correct the remaining joint errors.

One thread sweeps the rows of one world in order; worlds are independent.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from newton._src.sim import JointType, Model
from newton._src.solvers.phoenx.articulations.reduced_loop import _body_origin_transform
from newton._src.solvers.phoenx.body import BodyContainer, mat33_from_sym6
from newton._src.solvers.phoenx.constraints.constraint_container import (
    DEFAULT_DAMPING_RATIO,
    DEFAULT_HERTZ_LINEAR,
    soft_constraint_coefficients,
)
from newton._src.solvers.phoenx.helpers.math_helpers import extract_rotation_angle
from newton._src.solvers.phoenx.model_adapter import JointCouplingRows

__all__ = ["MaximalJointCouplingSystem", "ReducedJointCouplingSystem"]

_vec6 = wp.types.vector(length=6, dtype=wp.float32)


@wp.struct
class JointCouplingData:
    """Device view of the rows of one coupling system, grouped by world."""

    group_start: wp.array[wp.int32]
    follower_joint: wp.array[wp.int32]
    leader_joint: wp.array[wp.int32]
    follower_dof: wp.array[wp.int32]
    leader_dof: wp.array[wp.int32]
    follower_coord: wp.array[wp.int32]
    leader_coord: wp.array[wp.int32]
    equality: wp.array[wp.int32]
    multiplier: wp.array[wp.float32]
    joint_enabled: wp.array[wp.bool]
    joint_mimic_coeffs: wp.array[wp.vec2]
    equality_enabled: wp.array[wp.bool]
    equality_polycoef: wp.array2d[wp.float32]


@wp.func
def coupling_row_active(rows: JointCouplingData, row: wp.int32) -> wp.bool:
    """Whether a row and both of its joints are enabled."""
    equality = rows.equality[row]
    if equality >= wp.int32(0):
        if not rows.equality_enabled[equality]:
            return False
    if not rows.joint_enabled[rows.follower_joint[row]]:
        return False
    leader = rows.leader_joint[row]
    if leader >= wp.int32(0):
        if not rows.joint_enabled[leader]:
            return False
    return True


@wp.func
def coupling_target(rows: JointCouplingData, row: wp.int32, leader_q: wp.float32):
    """Return the follower target ``p(q_leader)`` and its slope ``p'(q_leader)``."""
    equality = rows.equality[row]
    if equality < wp.int32(0):
        coeffs = rows.joint_mimic_coeffs[rows.follower_joint[row]]
        return coeffs[0] + coeffs[1] * leader_q, coeffs[1]
    c0 = rows.equality_polycoef[equality, 0]
    if rows.leader_joint[row] < wp.int32(0):
        return c0, wp.float32(0.0)
    c1 = rows.equality_polycoef[equality, 1]
    c2 = rows.equality_polycoef[equality, 2]
    c3 = rows.equality_polycoef[equality, 3]
    c4 = rows.equality_polycoef[equality, 4]
    x = leader_q
    target = c0 + x * (c1 + x * (c2 + x * (c3 + x * c4)))
    slope = c1 + x * (wp.float32(2.0) * c2 + x * (wp.float32(3.0) * c3 + x * wp.float32(4.0) * c4))
    return target, slope


# ---------------------------------------------------------------------------
# Reduced coordinates
# ---------------------------------------------------------------------------


@wp.func
def _reduced_unit_response(
    bodies: BodyContainer,
    articulation: wp.int32,
    dof0: wp.int32,
    weight0: wp.float32,
    dof1: wp.int32,
    weight1: wp.float32,
) -> wp.float32:
    """Store ``H^-1 tau`` for ``tau = weight0 e_dof0 + weight1 e_dof1`` and return ``tau^T H^-1 tau``.

    Runs the articulated-body recurrences of ``articulation`` with joint forces only;
    ``bodies.reduced.generalized_response`` receives the generalized response.
    """
    data = bodies.reduced
    start = data.articulation_start[articulation]
    end = data.articulation_end[articulation]
    for joint in range(start, end):
        child = data.joint_child[joint]
        data.body_work[child] = wp.spatial_vector()
        data.body_acceleration[child] = wp.spatial_vector()

    for reverse in range(end - start):
        joint = end - wp.int32(1) - reverse
        parent = data.joint_parent[joint]
        child = data.joint_child[joint]
        dof_start = data.joint_qd_start[joint]
        dof_count = data.joint_qd_start[joint + wp.int32(1)] - dof_start
        p = data.body_work[child]
        reduced_force = _vec6(0.0)
        d_inv_u = _vec6(0.0)
        for row in range(6):
            if wp.int32(row) < dof_count:
                dof = dof_start + wp.int32(row)
                force = -wp.dot(data.joint_s[dof], p)
                if dof == dof0:
                    force += weight0
                if dof == dof1:
                    force += weight1
                reduced_force[row] = force
                data.joint_work[dof] = force
        for row in range(6):
            if wp.int32(row) < dof_count:
                for column in range(6):
                    if wp.int32(column) < dof_count:
                        d_inv_u[row] += data.joint_d_inv[dof_start + wp.int32(row), column] * reduced_force[column]
        propagated = p
        for column in range(6):
            if wp.int32(column) < dof_count:
                propagated += data.joint_u[dof_start + wp.int32(column)] * d_inv_u[column]
        if parent >= wp.int32(0):
            data.body_work[parent] = data.body_work[parent] + propagated

    effective_inverse_mass = wp.float32(0.0)
    for joint in range(start, end):
        parent = data.joint_parent[joint]
        child = data.joint_child[joint]
        dof_start = data.joint_qd_start[joint]
        dof_count = data.joint_qd_start[joint + wp.int32(1)] - dof_start
        parent_acceleration = wp.spatial_vector()
        if parent >= wp.int32(0):
            parent_acceleration = data.body_acceleration[parent]
        rhs = _vec6(0.0)
        response = _vec6(0.0)
        for row in range(6):
            if wp.int32(row) < dof_count:
                dof = dof_start + wp.int32(row)
                rhs[row] = data.joint_work[dof] - wp.dot(data.joint_u[dof], parent_acceleration)
        for row in range(6):
            if wp.int32(row) < dof_count:
                for column in range(6):
                    if wp.int32(column) < dof_count:
                        response[row] += data.joint_d_inv[dof_start + wp.int32(row), column] * rhs[column]
        child_acceleration = parent_acceleration
        for row in range(6):
            if wp.int32(row) < dof_count:
                dof = dof_start + wp.int32(row)
                data.generalized_response[dof] = response[row]
                child_acceleration += data.joint_s[dof] * response[row]
                if dof == dof0:
                    effective_inverse_mass += weight0 * response[row]
                if dof == dof1:
                    effective_inverse_mass += weight1 * response[row]
        data.body_acceleration[child] = child_acceleration
    return effective_inverse_mass


@wp.func
def _reduced_apply_response(bodies: BodyContainer, articulation: wp.int32, scale: wp.float32):
    """Add ``scale`` times the stored generalized response to the tree's rates and link twists."""
    data = bodies.reduced
    start = data.articulation_start[articulation]
    end = data.articulation_end[articulation]
    for joint in range(start, end):
        dof_start = data.joint_qd_start[joint]
        dof_end = data.joint_qd_start[joint + wp.int32(1)]
        for dof in range(dof_start, dof_end):
            data.joint_qd[dof] += scale * data.generalized_response[dof]
    for joint in range(start, end):
        parent = data.joint_parent[joint]
        child = data.joint_child[joint]
        twist = wp.spatial_vector()
        if parent >= wp.int32(0):
            twist = data.body_acceleration[parent]
        dof_start = data.joint_qd_start[joint]
        dof_end = data.joint_qd_start[joint + wp.int32(1)]
        for dof in range(dof_start, dof_end):
            twist += data.joint_s[dof] * data.joint_qd[dof]
        data.body_acceleration[child] = twist
        slot = child + wp.int32(1)
        omega = wp.spatial_bottom(twist)
        bodies.angular_velocity[slot] = omega
        local_com_position = wp.transform_get_translation(data.body_q_com[child])
        bodies.velocity[slot] = wp.spatial_top(twist) + wp.cross(omega, local_com_position)


@wp.func
def _reduced_row_impulse(
    rows: JointCouplingData,
    bodies: BodyContainer,
    articulation: wp.int32,
    row: wp.int32,
    slope: wp.float32,
    impulse: wp.float32,
):
    if impulse == wp.float32(0.0):
        return
    leader_dof = rows.leader_dof[row]
    _reduced_unit_response(bodies, articulation, rows.follower_dof[row], wp.float32(1.0), leader_dof, -slope)
    _reduced_apply_response(bodies, articulation, impulse)


@wp.kernel(enable_backward=False)
def _solve_reduced_joint_couplings_kernel(
    rows: JointCouplingData,
    row_articulation: wp.array[wp.int32],
    bodies: BodyContainer,
    joint_q: wp.array[wp.float32],
    idt: wp.float32,
    sor_boost: wp.float32,
    iterations: wp.int32,
    use_bias: wp.bool,
    warmstart: wp.bool,
):
    group = wp.tid()
    first = rows.group_start[group]
    last = rows.group_start[group + wp.int32(1)]
    bias_rate, mass_coeff, impulse_coeff = soft_constraint_coefficients(
        DEFAULT_HERTZ_LINEAR, DEFAULT_DAMPING_RATIO, wp.float32(1.0) / idt
    )
    if not use_bias:
        # The relax phase solves the rows rigidly: their softness only scales the
        # position correction, so applied here it would leave a velocity that the
        # pose never integrates.
        mass_coeff = wp.float32(1.0)
        impulse_coeff = wp.float32(0.0)
    data = bodies.reduced
    for row in range(first, last):
        if not coupling_row_active(rows, row):
            rows.multiplier[row] = wp.float32(0.0)
        elif warmstart:
            leader_coord = rows.leader_coord[row]
            leader_q = wp.float32(0.0)
            if leader_coord >= wp.int32(0):
                leader_q = joint_q[leader_coord]
            _target, slope = coupling_target(rows, row, leader_q)
            _reduced_row_impulse(rows, bodies, row_articulation[row], row, slope, rows.multiplier[row])
    for _iteration in range(iterations):
        for row in range(first, last):
            if not coupling_row_active(rows, row):
                continue
            articulation = row_articulation[row]
            leader_coord = rows.leader_coord[row]
            leader_dof = rows.leader_dof[row]
            leader_q = wp.float32(0.0)
            leader_rate = wp.float32(0.0)
            if leader_coord >= wp.int32(0):
                leader_q = joint_q[leader_coord]
                leader_rate = data.joint_qd[leader_dof]
            target, slope = coupling_target(rows, row, leader_q)
            follower_dof = rows.follower_dof[row]
            inverse_mass = _reduced_unit_response(
                bodies, articulation, follower_dof, wp.float32(1.0), leader_dof, -slope
            )
            if inverse_mass <= wp.float32(0.0):
                continue
            rhs = data.joint_qd[follower_dof] - slope * leader_rate
            if use_bias:
                rhs += bias_rate * (joint_q[rows.follower_coord[row]] - target)
            old = rows.multiplier[row]
            delta = sor_boost * (-mass_coeff * rhs / inverse_mass - impulse_coeff * old)
            rows.multiplier[row] = old + delta
            _reduced_apply_response(bodies, articulation, delta)


# ---------------------------------------------------------------------------
# Maximal coordinates
# ---------------------------------------------------------------------------


@wp.func
def _maximal_endpoint(
    bodies: BodyContainer,
    joint: wp.int32,
    dof: wp.int32,
    joint_type: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_x_p: wp.array[wp.transform],
    joint_x_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
):
    """Return a scalar joint's coordinate, rate, world axis and child anchor.

    A revolute coordinate is the principal angle in ``(-pi, pi]``, as maximal
    coordinates report it.
    """
    parent = joint_parent[joint] + wp.int32(1)
    child = joint_child[joint] + wp.int32(1)
    x_wpj = _body_origin_transform(bodies, parent) * joint_x_p[joint]
    x_wcj = _body_origin_transform(bodies, child) * joint_x_c[joint]
    q0 = wp.transform_get_rotation(x_wpj)
    axis = wp.normalize(wp.quat_rotate(q0, joint_axis[dof]))
    anchor = wp.transform_get_translation(x_wcj)
    coordinate = wp.float32(0.0)
    rate = wp.float32(0.0)
    if joint_type[joint] == JointType.REVOLUTE:
        coordinate = extract_rotation_angle(wp.transform_get_rotation(x_wcj) * wp.quat_inverse(q0), axis)
        if child > wp.int32(0):
            rate += wp.dot(axis, bodies.angular_velocity[child])
        if parent > wp.int32(0):
            rate -= wp.dot(axis, bodies.angular_velocity[parent])
    else:
        coordinate = wp.dot(axis, anchor - wp.transform_get_translation(x_wpj))
        if child > wp.int32(0):
            rate += wp.dot(
                axis,
                bodies.velocity[child] + wp.cross(bodies.angular_velocity[child], anchor - bodies.position[child]),
            )
        if parent > wp.int32(0):
            rate -= wp.dot(
                axis,
                bodies.velocity[parent] + wp.cross(bodies.angular_velocity[parent], anchor - bodies.position[parent]),
            )
    return coordinate, rate, axis, anchor


@wp.func
def _joint_unit_response(
    bodies: BodyContainer,
    joint: wp.int32,
    revolute: wp.bool,
    axis: wp.vec3,
    anchor: wp.vec3,
    weight: wp.float32,
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
):
    """Velocity changes of a joint-space impulse ``weight`` across one joint.

    The child moves as if pinned to the parent at the joint: it turns about the
    joint axis through the anchor (revolute) or slides along the axis
    (prismatic), so the joint stays assembled. The parent takes the opposite
    linear and angular momentum about the anchor as a free body, so momentum is
    conserved. A static or kinematic child swaps the roles. Returns the child
    slot and twist change, then the parent slot and twist change; a slot is -1
    when its body does not respond.
    """
    child = joint_child[joint] + wp.int32(1)
    parent = joint_parent[joint] + wp.int32(1)
    sign = weight
    if child <= wp.int32(0) or bodies.inverse_mass[child] <= wp.float32(0.0):
        child = parent
        parent = wp.int32(-1)
        sign = -weight
    if child <= wp.int32(0) or bodies.inverse_mass[child] <= wp.float32(0.0):
        return wp.int32(-1), wp.vec3(0.0), wp.vec3(0.0), wp.int32(-1), wp.vec3(0.0), wp.vec3(0.0)
    mass = wp.float32(1.0) / bodies.inverse_mass[child]
    lever = bodies.position[child] - anchor
    child_dv = wp.vec3(0.0)
    child_dw = wp.vec3(0.0)
    momentum = wp.vec3(0.0)
    angular_momentum = wp.vec3(0.0)
    if revolute:
        inertia = wp.inverse(mat33_from_sym6(bodies.inverse_inertia_world[child]))
        arm = wp.cross(axis, lever)
        axis_inertia = wp.dot(axis, inertia * axis) + mass * wp.dot(arm, arm)
        child_dw = (sign / wp.max(axis_inertia, wp.float32(1.0e-12))) * axis
        child_dv = wp.cross(child_dw, lever)
        momentum = mass * child_dv
        # Angular momentum about the anchor; off-axis parts are the joint's reaction.
        angular_momentum = inertia * child_dw + wp.cross(lever, momentum)
    else:
        child_dv = (sign / mass) * axis
        momentum = sign * axis
        angular_momentum = wp.cross(lever, momentum)
    if parent <= wp.int32(0) or bodies.inverse_mass[parent] <= wp.float32(0.0):
        return child, child_dv, child_dw, wp.int32(-1), wp.vec3(0.0), wp.vec3(0.0)
    parent_lever = anchor - bodies.position[parent]
    parent_dv = -bodies.inverse_mass[parent] * momentum
    parent_dw = mat33_from_sym6(bodies.inverse_inertia_world[parent]) * (
        -angular_momentum - wp.cross(parent_lever, momentum)
    )
    return child, child_dv, child_dw, parent, parent_dv, parent_dw


@wp.func
def _endpoint_rate_change(
    bodies: BodyContainer,
    slot: wp.int32,
    dv: wp.vec3,
    dw: wp.vec3,
    joint: wp.int32,
    revolute: wp.bool,
    axis: wp.vec3,
    anchor: wp.vec3,
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
) -> wp.float32:
    """Change of a joint's rate from one body's twist change."""
    if slot < wp.int32(0):
        return wp.float32(0.0)
    sign = wp.float32(0.0)
    if slot == joint_child[joint] + wp.int32(1):
        sign += wp.float32(1.0)
    if slot == joint_parent[joint] + wp.int32(1):
        sign -= wp.float32(1.0)
    if sign == wp.float32(0.0):
        return wp.float32(0.0)
    if revolute:
        return sign * wp.dot(axis, dw)
    return sign * wp.dot(axis, dv + wp.cross(dw, anchor - bodies.position[slot]))


@wp.func
def _row_rate_change(
    bodies: BodyContainer,
    slot: wp.int32,
    dv: wp.vec3,
    dw: wp.vec3,
    follower: wp.int32,
    follower_revolute: wp.bool,
    follower_axis: wp.vec3,
    follower_anchor: wp.vec3,
    leader: wp.int32,
    leader_revolute: wp.bool,
    leader_axis: wp.vec3,
    leader_anchor: wp.vec3,
    slope: wp.float32,
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
) -> wp.float32:
    """Change of the row rate ``qd_follower - slope * qd_leader`` from one body's twist change."""
    change = _endpoint_rate_change(
        bodies, slot, dv, dw, follower, follower_revolute, follower_axis, follower_anchor, joint_parent, joint_child
    )
    if leader >= wp.int32(0):
        change -= slope * _endpoint_rate_change(
            bodies, slot, dv, dw, leader, leader_revolute, leader_axis, leader_anchor, joint_parent, joint_child
        )
    return change


@wp.func
def _add_twist(bodies: BodyContainer, slot: wp.int32, dv: wp.vec3, dw: wp.vec3, scale: wp.float32):
    if slot >= wp.int32(0):
        bodies.velocity[slot] = bodies.velocity[slot] + scale * dv
        bodies.angular_velocity[slot] = bodies.angular_velocity[slot] + scale * dw


@wp.func
def _row_geometry(
    rows: JointCouplingData,
    row: wp.int32,
    bodies: BodyContainer,
    joint_type: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_x_p: wp.array[wp.transform],
    joint_x_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
):
    """Return the row's error, rate and slope, and the axis and anchor of both of its joints."""
    follower_q, follower_rate, follower_axis, follower_anchor = _maximal_endpoint(
        bodies,
        rows.follower_joint[row],
        rows.follower_dof[row],
        joint_type,
        joint_parent,
        joint_child,
        joint_x_p,
        joint_x_c,
        joint_axis,
    )
    leader_q = wp.float32(0.0)
    leader_rate = wp.float32(0.0)
    leader_axis = wp.vec3(0.0)
    leader_anchor = wp.vec3(0.0)
    if rows.leader_joint[row] >= wp.int32(0):
        leader_q, leader_rate, leader_axis, leader_anchor = _maximal_endpoint(
            bodies,
            rows.leader_joint[row],
            rows.leader_dof[row],
            joint_type,
            joint_parent,
            joint_child,
            joint_x_p,
            joint_x_c,
            joint_axis,
        )
    target, slope = coupling_target(rows, row, leader_q)
    return (
        follower_q - target,
        follower_rate - slope * leader_rate,
        slope,
        follower_axis,
        follower_anchor,
        leader_axis,
        leader_anchor,
    )


@wp.kernel(enable_backward=False)
def _solve_maximal_joint_couplings_kernel(
    rows: JointCouplingData,
    bodies: BodyContainer,
    joint_type: wp.array[wp.int32],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_x_p: wp.array[wp.transform],
    joint_x_c: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    idt: wp.float32,
    sor_boost: wp.float32,
    iterations: wp.int32,
    use_bias: wp.bool,
    warmstart: wp.bool,
    pass_start: wp.array[wp.float32],
):
    """Sweep one world's rows on the pinned child motions, then give the parents their reactions.

    During the sweeps each row moves only the children of its joints, as if pinned
    to their parents, so every sweep sees the mobility it assumed. The parents'
    equal and opposite momentum for the pass's whole impulse follows the sweeps;
    the joint sweeps that run next correct the joints for it.
    """
    group = wp.tid()
    first = rows.group_start[group]
    last = rows.group_start[group + wp.int32(1)]
    bias_rate, mass_coeff, impulse_coeff = soft_constraint_coefficients(
        DEFAULT_HERTZ_LINEAR, DEFAULT_DAMPING_RATIO, wp.float32(1.0) / idt
    )
    if not use_bias:
        # Rigid relax rows, as in the reduced kernel.
        mass_coeff = wp.float32(1.0)
        impulse_coeff = wp.float32(0.0)
    for row in range(first, last):
        if not coupling_row_active(rows, row):
            rows.multiplier[row] = wp.float32(0.0)
        pass_start[row] = rows.multiplier[row]
        if warmstart:
            # The pass applies the warm start with its own impulse.
            pass_start[row] = wp.float32(0.0)
    for sweep in range(iterations + wp.int32(1)):
        for row in range(first, last):
            if not coupling_row_active(rows, row):
                continue
            follower = rows.follower_joint[row]
            leader = rows.leader_joint[row]
            error, rate, slope, follower_axis, follower_anchor, leader_axis, leader_anchor = _row_geometry(
                rows, row, bodies, joint_type, joint_parent, joint_child, joint_x_p, joint_x_c, joint_axis
            )
            f_child, f_dv, f_dw, _f_parent, _f_parent_dv, _f_parent_dw = _joint_unit_response(
                bodies,
                follower,
                joint_type[follower] == JointType.REVOLUTE,
                follower_axis,
                follower_anchor,
                wp.float32(1.0),
                joint_parent,
                joint_child,
            )
            l_child = wp.int32(-1)
            l_dv = wp.vec3(0.0)
            l_dw = wp.vec3(0.0)
            if leader >= wp.int32(0):
                l_child, l_dv, l_dw, _l_parent, _l_parent_dv, _l_parent_dw = _joint_unit_response(
                    bodies,
                    leader,
                    joint_type[leader] == JointType.REVOLUTE,
                    leader_axis,
                    leader_anchor,
                    -slope,
                    joint_parent,
                    joint_child,
                )
            follower_revolute = joint_type[follower] == JointType.REVOLUTE
            leader_revolute = wp.bool(False)
            if leader >= wp.int32(0):
                leader_revolute = joint_type[leader] == JointType.REVOLUTE
            impulse = wp.float32(0.0)
            if sweep == 0:
                if warmstart:
                    impulse = rows.multiplier[row]
            else:
                inverse_mass = _row_rate_change(
                    bodies,
                    f_child,
                    f_dv,
                    f_dw,
                    follower,
                    follower_revolute,
                    follower_axis,
                    follower_anchor,
                    leader,
                    leader_revolute,
                    leader_axis,
                    leader_anchor,
                    slope,
                    joint_parent,
                    joint_child,
                ) + _row_rate_change(
                    bodies,
                    l_child,
                    l_dv,
                    l_dw,
                    follower,
                    follower_revolute,
                    follower_axis,
                    follower_anchor,
                    leader,
                    leader_revolute,
                    leader_axis,
                    leader_anchor,
                    slope,
                    joint_parent,
                    joint_child,
                )
                if inverse_mass <= wp.float32(0.0):
                    continue
                rhs = rate
                if use_bias:
                    rhs += bias_rate * error
                old = rows.multiplier[row]
                impulse = sor_boost * (-mass_coeff * rhs / inverse_mass - impulse_coeff * old)
                rows.multiplier[row] = old + impulse
            if impulse != wp.float32(0.0):
                _add_twist(bodies, f_child, f_dv, f_dw, impulse)
                _add_twist(bodies, l_child, l_dv, l_dw, impulse)
    for row in range(first, last):
        total = rows.multiplier[row] - pass_start[row]
        if total == wp.float32(0.0) or not coupling_row_active(rows, row):
            continue
        follower = rows.follower_joint[row]
        leader = rows.leader_joint[row]
        _error, _rate, slope, follower_axis, follower_anchor, leader_axis, leader_anchor = _row_geometry(
            rows, row, bodies, joint_type, joint_parent, joint_child, joint_x_p, joint_x_c, joint_axis
        )
        _f_child, _f_dv, _f_dw, f_parent, f_parent_dv, f_parent_dw = _joint_unit_response(
            bodies,
            follower,
            joint_type[follower] == JointType.REVOLUTE,
            follower_axis,
            follower_anchor,
            wp.float32(1.0),
            joint_parent,
            joint_child,
        )
        _add_twist(bodies, f_parent, f_parent_dv, f_parent_dw, total)
        if leader >= wp.int32(0):
            _l_child, _l_dv, _l_dw, l_parent, l_parent_dv, l_parent_dw = _joint_unit_response(
                bodies,
                leader,
                joint_type[leader] == JointType.REVOLUTE,
                leader_axis,
                leader_anchor,
                -slope,
                joint_parent,
                joint_child,
            )
            _add_twist(bodies, l_parent, l_parent_dv, l_parent_dw, total)


# ---------------------------------------------------------------------------
# Host systems
# ---------------------------------------------------------------------------


class _JointCouplingSystem:
    """Shared host state: grouped rows, persistent multipliers and the model's coefficient arrays."""

    def __init__(self, model: Model, rows: JointCouplingRows):
        self.model = model
        self.rows = rows
        self.device = model.device
        worlds = rows.world
        boundaries = np.flatnonzero(np.diff(worlds)) + 1
        group_start = np.concatenate(([0], boundaries, [rows.count])).astype(np.int32)
        self.group_count = int(group_start.shape[0] - 1)
        self._group_start = wp.array(group_start, dtype=wp.int32, device=self.device)
        self._arrays = {
            name: wp.array(getattr(rows, name), dtype=wp.int32, device=self.device)
            for name in (
                "follower_joint",
                "leader_joint",
                "follower_dof",
                "leader_dof",
                "follower_coord",
                "leader_coord",
                "equality",
            )
        }
        self.multiplier = wp.zeros(rows.count, dtype=wp.float32, device=self.device)
        self._pass_start = wp.zeros(rows.count, dtype=wp.float32, device=self.device)
        self._mimic_fallback = wp.zeros(1, dtype=wp.vec2, device=self.device)
        self._enabled_fallback = wp.zeros(1, dtype=wp.bool, device=self.device)
        self._polycoef_fallback = wp.zeros((1, 5), dtype=wp.float32, device=self.device)
        self._joint_enabled_fallback = wp.ones(max(1, int(model.joint_count)), dtype=wp.bool, device=self.device)

    def data(self) -> JointCouplingData:
        """Bind the rows to the model's current coefficient arrays."""
        data = JointCouplingData()
        data.group_start = self._group_start
        for name, array in self._arrays.items():
            setattr(data, name, array)
        data.multiplier = self.multiplier
        model = self.model
        data.joint_enabled = model.joint_enabled if model.joint_enabled is not None else self._joint_enabled_fallback
        data.joint_mimic_coeffs = (
            model.joint_mimic_coeffs if model.joint_mimic_coeffs is not None else self._mimic_fallback
        )
        mujoco = getattr(model, "mujoco", None)
        enabled = getattr(mujoco, "equality_constraint_enabled", None) if mujoco is not None else None
        polycoef = getattr(mujoco, "equality_constraint_polycoef", None) if mujoco is not None else None
        # A model without equality rows may carry empty one-dimensional placeholders.
        has_rows = polycoef is not None and polycoef.ndim == 2 and enabled is not None and enabled.shape[0] > 0
        data.equality_enabled = enabled if has_rows else self._enabled_fallback
        data.equality_polycoef = polycoef if has_rows else self._polycoef_fallback
        return data

    def reset_multipliers(self) -> None:
        """Forget the warm-start impulses."""
        self.multiplier.zero_()


class ReducedJointCouplingSystem(_JointCouplingSystem):
    """Coupling rows whose joints belong to one reduced tree, solved through its articulated-body factor.

    Args:
        model: The reduced articulation's model.
        rows: Rows whose two joints are tree joints of one reduced articulation.
        row_articulation: Reduced articulation of each row.
    """

    def __init__(self, model: Model, rows: JointCouplingRows, row_articulation: np.ndarray):
        super().__init__(model, rows)
        self._row_articulation = wp.array(row_articulation.astype(np.int32), dtype=wp.int32, device=self.device)

    def solve(
        self,
        bodies: BodyContainer,
        joint_q: wp.array[wp.float32],
        idt: wp.float32,
        sor_boost: float,
        iterations: int,
        *,
        use_bias: bool,
        warmstart: bool,
    ) -> None:
        """Run ``iterations`` sweeps over the rows at the tree's current factor.

        Args:
            bodies: PhoenX bodies holding the reduced tree data.
            joint_q: Generalized coordinates of the substep's start pose.
            idt: Inverse substep [1/s].
            sor_boost: Over-relaxation factor of the sweeps.
            iterations: Number of sweeps.
            use_bias: Whether rows correct their position error.
            warmstart: Whether to apply the accumulated impulses first.
        """
        if iterations <= 0:
            return
        wp.launch(
            _solve_reduced_joint_couplings_kernel,
            dim=self.group_count,
            inputs=[
                self.data(),
                self._row_articulation,
                bodies,
                joint_q,
                idt,
                wp.float32(sor_boost),
                wp.int32(iterations),
                wp.bool(use_bias),
                wp.bool(warmstart),
            ],
            device=self.device,
        )


class MaximalJointCouplingSystem(_JointCouplingSystem):
    """Coupling rows between maximal-coordinate REVOLUTE or PRISMATIC joints.

    Args:
        model: The solver's model.
        rows: Rows whose joints maximal coordinates own.

    Raises:
        NotImplementedError: If a row names a joint that is not REVOLUTE or PRISMATIC.
    """

    _SUPPORTED_TYPES = (int(JointType.REVOLUTE), int(JointType.PRISMATIC))

    def __init__(self, model: Model, rows: JointCouplingRows):
        joint_type = model.joint_type.numpy()
        for joint in np.unique(np.concatenate((rows.follower_joint, rows.leader_joint[rows.leader_joint >= 0]))):
            if int(joint_type[joint]) not in self._SUPPORTED_TYPES:
                raise NotImplementedError(
                    f"SolverPhoenX couples maximal-coordinate REVOLUTE and PRISMATIC joints only; joint {int(joint)} "
                    f"is {JointType(int(joint_type[joint])).name}. Use joint_mode='reduced' for D6 couplings."
                )
        super().__init__(model, rows)

    def solve(self, bodies: BodyContainer, idt: wp.float32, sor_boost: float, iterations: int, *, relax: bool) -> None:
        """Run ``iterations`` sweeps over the rows; a biased phase first applies the accumulated impulses.

        Args:
            bodies: PhoenX bodies.
            idt: Inverse substep [1/s].
            sor_boost: Over-relaxation factor of the sweeps.
            iterations: Number of sweeps.
            relax: Whether this is the bias-free relax phase.
        """
        if iterations <= 0:
            return
        model = self.model
        wp.launch(
            _solve_maximal_joint_couplings_kernel,
            dim=self.group_count,
            inputs=[
                self.data(),
                bodies,
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_X_p,
                model.joint_X_c,
                model.joint_axis,
                idt,
                wp.float32(sor_boost),
                wp.int32(iterations),
                wp.bool(not relax),
                wp.bool(not relax),
                self._pass_start,
            ],
            device=self.device,
        )
