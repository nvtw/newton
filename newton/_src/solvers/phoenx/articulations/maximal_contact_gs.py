# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Articulation-run contact GS for factored maximal joint trees."""

from __future__ import annotations

import warp as wp

from newton._src.solvers.phoenx.articulations.dense_tree import (
    _load,
    _load_int,
    _make_shared_base,
    _shared_handle,
    _store,
    _store_int,
)
from newton._src.solvers.phoenx.articulations.maximal_contact_response import (
    MaximalContactResponse,
    MaximalContactResponseData,
    maximal_contact_pair_cross_inverse_mass_offsets,
)
from newton._src.solvers.phoenx.articulations.maximal_projector import (
    _TREE_WIDTH,
    MaximalTreeProjectorData,
    _shift_from_parent,
    _shift_to_parent,
    _sync_tree_lanes,
)
from newton._src.solvers.phoenx.body import BodyContainer
from newton._src.solvers.phoenx.constraints.constraint_block import (
    BLOCK_LAMBDA_INF,
    block_solve_accumulated_inverse_bounded_1,
)
from newton._src.solvers.phoenx.constraints.constraint_contact import (
    ContactColumnContainer,
    contact_get_body1,
    contact_get_body2,
    contact_get_contact_count,
    contact_get_contact_first,
    contact_get_friction,
    contact_get_friction_dynamic,
)
from newton._src.solvers.phoenx.constraints.constraint_container import (
    DEFAULT_DAMPING_RATIO,
    DEFAULT_HERTZ_CONTACT,
    soft_constraint_coefficients,
)
from newton._src.solvers.phoenx.constraints.contact_container import (
    ContactContainer,
    cc_get_bias,
    cc_get_bias_t1,
    cc_get_bias_t2,
    cc_get_eff_n,
    cc_get_normal,
    cc_get_normal_lambda,
    cc_get_pd_bias,
    cc_get_pd_eff_soft,
    cc_get_pd_gamma,
    cc_get_r0,
    cc_get_r1,
    cc_get_surface_target,
    cc_get_tangent1,
    cc_get_tangent1_lambda,
    cc_get_tangent2_lambda,
    cc_set_normal_lambda,
    cc_set_tangent1_lambda,
    cc_set_tangent2_lambda,
)
from newton._src.solvers.phoenx.constraints.contact_projection import (
    contact_project_friction_metric,
    contact_project_normal_velocity_update,
)
from newton._src.solvers.phoenx.helpers.scan_and_sort import sort_variable_length_int64

_INT64_MAX = 0x7FFFFFFFFFFFFFFF


@wp.kernel(enable_backward=False)
def _build_maximal_contact_schedule_kernel(
    columns: ContactColumnContainer,
    bodies: BodyContainer,
    response: MaximalContactResponseData,
    num_columns: wp.array[wp.int32],
    key_stride: wp.int64,
    keys: wp.array[wp.int64],
    scheduled_column: wp.array[wp.int32],
    section_end: wp.array[wp.int32],
    reset_owner: wp.bool,
):
    column = wp.tid()
    scheduled_column[column] = column
    if reset_owner:
        columns.articulation_owner[column] = wp.int32(-1)
    if column >= num_columns[0]:
        keys[column] = wp.int64(_INT64_MAX)
        return
    body0 = contact_get_body1(columns, column)
    body1 = contact_get_body2(columns, column)
    articulation0 = response.body_articulation[body0]
    articulation1 = response.body_articulation[body1]
    owner = wp.int32(-1)
    if articulation0 >= wp.int32(0):
        if articulation1 == articulation0 or (
            articulation1 < wp.int32(0) and bodies.inverse_mass[body1] == wp.float32(0.0)
        ):
            owner = articulation0
    if articulation1 >= wp.int32(0):
        if articulation0 == articulation1 or (
            articulation0 < wp.int32(0) and bodies.inverse_mass[body0] == wp.float32(0.0)
        ):
            owner = articulation1
    if owner < wp.int32(0):
        keys[column] = wp.int64(_INT64_MAX)
        return
    columns.articulation_owner[column] = owner
    keys[column] = wp.int64(owner) * key_stride + wp.int64(column)
    wp.atomic_add(section_end, owner, wp.int32(1))


@wp.func
def _impulse_depth(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    articulation: wp.int32,
    body0: wp.int32,
    body1: wp.int32,
):
    """Return the deepest tree level that :func:`_add_spatial_impulse` writes for a body pair, or -1."""
    depth = wp.int32(-1)
    if body0 >= wp.int32(0):
        lane0 = response.body_lane[body0]
        if lane0 >= wp.int32(0) and response.body_articulation[body0] == articulation:
            depth = tree.depth[articulation, lane0]
    if body1 >= wp.int32(0):
        lane1 = response.body_lane[body1]
        if lane1 >= wp.int32(0) and response.body_articulation[body1] == articulation:
            depth = wp.max(depth, tree.depth[articulation, lane1])
    return depth


# Each tree sweeps its contact points with its per-point impulse scratch in
# shared memory: every tree level reads values another lane wrote one barrier
# earlier, which from global memory costs an L2 round trip per level.
#: Shared words per tree lane: impulse, rhs, parent rhs and velocity (6 each), joint velocity.
_SCRATCH_LANE_WORDS = 25
#: Most contact points a tree solves in contact space, three rows each.
_DELASSUS_POINTS = 32
_DELASSUS_ROWS = 3 * _DELASSUS_POINTS
# Shared words per tree after its lanes: 0-2 the point's row velocities, 3 the
# impulse flag, 4-6 the point's row impulses, then the contact-space row
# velocities and each point's contact and column.
_TREE_ROWS = 8
_TREE_POINT_CONTACT = _TREE_ROWS + _DELASSUS_ROWS
_TREE_POINT_COLUMN = _TREE_POINT_CONTACT + _DELASSUS_POINTS
#: Most distinct contact bodies of a tree in contact space; tree word 7 holds their count.
_DELASSUS_BODIES = 8
_TREE_POINT_SLOT = _TREE_POINT_COLUMN + _DELASSUS_POINTS
_TREE_SLOT_LANE = _TREE_POINT_SLOT + _DELASSUS_POINTS
_TREE_ROW_WRENCH = _TREE_SLOT_LANE + _DELASSUS_BODIES
_SCRATCH_TREE_WORDS = _TREE_ROW_WRENCH + 6 * _DELASSUS_ROWS
# Per-tree point table in global memory: whether the tree sweeps in contact
# space, its point count, and each point's contact and column.
_TABLE_STATE = 0
_TABLE_POINTS = 1
_TABLE_SLOTS = 2
_TABLE_CONTACT = 3
_TABLE_COLUMN = _TABLE_CONTACT + _DELASSUS_POINTS
_TABLE_POINT_SLOT = _TABLE_COLUMN + _DELASSUS_POINTS
_TABLE_SLOT_LANE = _TABLE_POINT_SLOT + _DELASSUS_POINTS
_TABLE_WIDTH = _TABLE_SLOT_LANE + _DELASSUS_BODIES
#: Lanes of the contact-space sweep per tree: the point loop needs one warp.
CONTACT_SPACE_SWEEP_WIDTH = 32
_SCRATCH_IMPULSE = 0
_SCRATCH_RHS = 1
_SCRATCH_PARENT_RHS = 2
_SCRATCH_VELOCITY = 3
_scratch_base = _make_shared_base(_SCRATCH_LANE_WORDS * _TREE_WIDTH + 2 * _SCRATCH_TREE_WORDS)


@wp.func
def _scratch_offset(tid: wp.int32, tree_width: wp.int32):
    """Return the first shared word of the tree that thread ``tid`` sweeps (blocks of ``_TREE_WIDTH`` threads)."""
    block_lane = tid - (tid // wp.int32(_TREE_WIDTH)) * wp.int32(_TREE_WIDTH)
    return (block_lane // tree_width) * (wp.int32(_SCRATCH_LANE_WORDS) * tree_width + wp.int32(_SCRATCH_TREE_WORDS))


@wp.func
def _scratch_index(offset: wp.int32, tree_width: wp.int32, field: wp.int32, lane: wp.int32):
    return offset + field * wp.int32(6) * tree_width + lane


@wp.func
def _load_spatial(base: _shared_handle, index: wp.int32, tree_width: wp.int32):
    return wp.spatial_vectorf(
        _load(base, index),
        _load(base, index + tree_width),
        _load(base, index + wp.int32(2) * tree_width),
        _load(base, index + wp.int32(3) * tree_width),
        _load(base, index + wp.int32(4) * tree_width),
        _load(base, index + wp.int32(5) * tree_width),
    )


@wp.func
def _store_spatial(base: _shared_handle, index: wp.int32, tree_width: wp.int32, value: wp.spatial_vectorf):
    for component in range(6):
        _store(base, index + wp.int32(component) * tree_width, value[component])


@wp.func
def _joint_velocity_index(offset: wp.int32, tree_width: wp.int32, lane: wp.int32):
    return offset + wp.int32(24) * tree_width + lane


@wp.func
def _tree_word(offset: wp.int32, tree_width: wp.int32, word: wp.int32):
    """Return a per-tree word: 0-2 hold the contact row velocities, 3 the impulse flag."""
    return offset + wp.int32(_SCRATCH_LANE_WORDS) * tree_width + word


@wp.func
def _zero_scratch_impulse(
    tree: MaximalTreeProjectorData,
    base: _shared_handle,
    offset: wp.int32,
    articulation: wp.int32,
    lane: wp.int32,
    tree_width: wp.int32,
):
    if lane < tree.body_count[articulation]:
        _store_spatial(
            base,
            _scratch_index(offset, tree_width, wp.int32(_SCRATCH_IMPULSE), lane),
            tree_width,
            wp.spatial_vectorf(0.0),
        )


@wp.func
def _add_spatial_impulse(
    base: _shared_handle,
    offset: wp.int32,
    tree_width: wp.int32,
    response: MaximalContactResponseData,
    articulation: wp.int32,
    body: wp.int32,
    force: wp.vec3f,
    torque: wp.vec3f,
):
    if body < wp.int32(0):
        return
    lane = response.body_lane[body]
    if lane >= wp.int32(0) and response.body_articulation[body] == articulation:
        index = _scratch_index(offset, tree_width, wp.int32(_SCRATCH_IMPULSE), lane)
        value = _load_spatial(base, index, tree_width)
        _store_spatial(
            base,
            index,
            tree_width,
            value + wp.spatial_vectorf(force[0], force[1], force[2], torque[0], torque[1], torque[2]),
        )


@wp.func
def _apply_scratch_impulse(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    bodies: BodyContainer,
    dynamic_accumulated_impulse: wp.array[wp.float32],
    base: _shared_handle,
    offset: wp.int32,
    articulation: wp.int32,
    lane: wp.int32,
    tree_width: wp.int32,
    start_depth: wp.int32,
):
    """Propagate the scratch impulse through the tree and add the velocity changes to the bodies.

    The same arithmetic as ``apply_maximal_contact_impulse_thread``; lanes below
    ``start_depth`` carry no impulse, so the upward pass starts there.
    """
    body_count = tree.body_count[articulation]
    max_depth = tree.max_depth[articulation]
    rhs_index = _scratch_index(offset, tree_width, wp.int32(_SCRATCH_RHS), lane)
    parent_rhs_index = _scratch_index(offset, tree_width, wp.int32(_SCRATCH_PARENT_RHS), lane)
    velocity_index = _scratch_index(offset, tree_width, wp.int32(_SCRATCH_VELOCITY), lane)
    joint_velocity_index = _joint_velocity_index(offset, tree_width, lane)
    if lane < body_count:
        zero = wp.spatial_vectorf(0.0)
        _store_spatial(base, rhs_index, tree_width, zero)
        _store_spatial(base, parent_rhs_index, tree_width, zero)
        _store_spatial(base, velocity_index, tree_width, zero)
        _store(base, joint_velocity_index, wp.float32(0.0))
    _sync_tree_lanes(tree_width)

    current_depth = wp.min(max_depth, start_depth)
    while current_depth >= wp.int32(0):
        if lane < body_count and tree.depth[articulation, lane] == current_depth:
            rhs = _load_spatial(base, _scratch_index(offset, tree_width, wp.int32(_SCRATCH_IMPULSE), lane), tree_width)
            begin = tree.child_start[articulation, lane]
            end = tree.child_start[articulation, lane + wp.int32(1)]
            for cursor in range(begin, end):
                child = tree.child_index[articulation, cursor]
                rhs += _load_spatial(
                    base, _scratch_index(offset, tree_width, wp.int32(_SCRATCH_PARENT_RHS), child), tree_width
                )
            _store_spatial(base, rhs_index, tree_width, rhs)
            if lane != wp.int32(0):
                motion = tree.motion[articulation, lane]
                u = tree.articulated_motion[articulation, lane]
                projected_rhs = rhs - tree.inverse_d[articulation, lane] * wp.dot(motion, rhs) * u
                _store_spatial(
                    base, parent_rhs_index, tree_width, _shift_to_parent(projected_rhs, tree.shift[articulation, lane])
                )
        _sync_tree_lanes(tree_width)
        current_depth -= wp.int32(1)

    if lane == wp.int32(0):
        _store_spatial(
            base,
            velocity_index,
            tree_width,
            response.mobility[articulation, lane] @ _load_spatial(base, rhs_index, tree_width),
        )
    _sync_tree_lanes(tree_width)

    current_depth = wp.int32(1)
    while current_depth <= max_depth:
        if lane < body_count and tree.depth[articulation, lane] == current_depth:
            parent_velocity = _load_spatial(
                base,
                _scratch_index(offset, tree_width, wp.int32(_SCRATCH_VELOCITY), tree.parent[articulation, lane]),
                tree_width,
            )
            base_velocity = _shift_from_parent(parent_velocity, tree.shift[articulation, lane])
            motion = tree.motion[articulation, lane]
            # s^T A v = (A s)^T v: the stored articulated motion replaces the 6x6 inertia.
            joint_velocity = tree.inverse_d[articulation, lane] * (
                wp.dot(motion, _load_spatial(base, rhs_index, tree_width))
                - wp.dot(tree.articulated_motion[articulation, lane], base_velocity)
            )
            _store(base, joint_velocity_index, joint_velocity)
            _store_spatial(base, velocity_index, tree_width, base_velocity + joint_velocity * motion)
        _sync_tree_lanes(tree_width)
        current_depth += wp.int32(1)

    if lane < body_count:
        row = tree.dynamic_row[articulation, lane]
        if row >= wp.int32(0):
            # Preserve the virtual generalized momentum used by the direct
            # equality row when a constrained contact changes joint velocity.
            dynamic_accumulated_impulse[row] -= tree.generalized_mass[articulation, lane] * _load(
                base, joint_velocity_index
            )
        body = tree.body_slot[articulation, lane]
        delta = _load_spatial(base, velocity_index, tree_width)
        bodies.velocity[body] += wp.spatial_top(delta)
        bodies.angular_velocity[body] += wp.spatial_bottom(delta)
    _sync_tree_lanes(tree_width)


@wp.func
def _contact_velocity_branch(
    tree: MaximalTreeProjectorData,
    bodies: BodyContainer,
    articulation: wp.int32,
    lane: wp.int32,
    force: wp.vec3f,
    torque: wp.vec3f,
):
    parent = tree.parent[articulation, lane]
    body = tree.body_slot[articulation, lane]
    parent_body = tree.body_slot[articulation, parent]
    motion = tree.motion[articulation, lane]
    axis = wp.vec3f(motion[3], motion[4], motion[5])
    linear = wp.vec3f(motion[0], motion[1], motion[2])
    joint_speed = wp.dot(axis, bodies.angular_velocity[body] - bodies.angular_velocity[parent_body])
    velocity = (wp.dot(linear, force) + wp.dot(axis, torque)) * joint_speed
    return torque - wp.cross(tree.shift[articulation, lane], force), velocity


@wp.func
def _contact_row_velocity(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    bodies: BodyContainer,
    body0: wp.int32,
    body1: wp.int32,
    r0: wp.vec3f,
    r1: wp.vec3f,
    direction: wp.vec3f,
):
    """Evaluate a contact row in joint coordinates without large velocity cancellation.

    Summing joint-speed terms along the tree path keeps float32 accurate: on G1
    contact states (rows up to 2 m/s) it matches a float64 walk to 1.2e-7 m/s.
    """
    force0 = -direction
    force1 = direction
    torque0 = wp.cross(r0, force0)
    torque1 = wp.cross(r1, force1)
    lane0 = response.body_lane[body0]
    lane1 = response.body_lane[body1]
    articulation0 = response.body_articulation[body0]
    articulation1 = response.body_articulation[body1]
    velocity = wp.float32(0.0)
    if lane0 >= wp.int32(0) and lane1 >= wp.int32(0) and articulation0 == articulation1:
        while lane0 != lane1:
            if tree.depth[articulation0, lane0] >= tree.depth[articulation0, lane1]:
                torque0, increment = _contact_velocity_branch(tree, bodies, articulation0, lane0, force0, torque0)
                velocity += increment
                lane0 = tree.parent[articulation0, lane0]
            else:
                torque1, increment = _contact_velocity_branch(tree, bodies, articulation0, lane1, force1, torque1)
                velocity += increment
                lane1 = tree.parent[articulation0, lane1]
        common_body = tree.body_slot[articulation0, lane0]
        velocity += wp.dot(force0 + force1, bodies.velocity[common_body])
        velocity += wp.dot(torque0 + torque1, bodies.angular_velocity[common_body])
    else:
        while lane0 > wp.int32(0):
            torque0, increment = _contact_velocity_branch(tree, bodies, articulation0, lane0, force0, torque0)
            velocity += increment
            lane0 = tree.parent[articulation0, lane0]
        while lane1 > wp.int32(0):
            torque1, increment = _contact_velocity_branch(tree, bodies, articulation1, lane1, force1, torque1)
            velocity += increment
            lane1 = tree.parent[articulation1, lane1]
        source0 = body0
        source1 = body1
        if lane0 >= wp.int32(0):
            source0 = tree.body_slot[articulation0, lane0]
        if lane1 >= wp.int32(0):
            source1 = tree.body_slot[articulation1, lane1]
        velocity += wp.dot(force0, bodies.velocity[source0]) + wp.dot(torque0, bodies.angular_velocity[source0])
        velocity += wp.dot(force1, bodies.velocity[source1]) + wp.dot(torque1, bodies.angular_velocity[source1])
    return velocity


@wp.func
def _write_exact_contact_mobility(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    bodies: BodyContainer,
    contacts: ContactContainer,
    body0: wp.int32,
    body1: wp.int32,
    contact: wp.int32,
    mobility: wp.array2d[wp.float32],
):
    normal = cc_get_normal(contacts, contact)
    tangent0 = cc_get_tangent1(contacts, contact)
    tangent1 = wp.cross(normal, tangent0)
    r0 = cc_get_r0(contacts, contact)
    r1 = cc_get_r1(contacts, contact)
    # Reconstructing world points here rounds the levers differently from
    # the torque applied below, particularly for nearly blocked contacts.
    inverse_n = maximal_contact_pair_cross_inverse_mass_offsets(
        tree, response, bodies, body0, r0, -normal, -normal, body1, r1, normal, normal
    )
    inverse_t0 = maximal_contact_pair_cross_inverse_mass_offsets(
        tree, response, bodies, body0, r0, -tangent0, -tangent0, body1, r1, tangent0, tangent0
    )
    inverse_t1 = maximal_contact_pair_cross_inverse_mass_offsets(
        tree, response, bodies, body0, r0, -tangent1, -tangent1, body1, r1, tangent1, tangent1
    )
    inverse_nt0 = maximal_contact_pair_cross_inverse_mass_offsets(
        tree,
        response,
        bodies,
        body0,
        r0,
        -normal,
        -tangent0,
        body1,
        r1,
        normal,
        tangent0,
    )
    inverse_nt1 = maximal_contact_pair_cross_inverse_mass_offsets(
        tree,
        response,
        bodies,
        body0,
        r0,
        -normal,
        -tangent1,
        body1,
        r1,
        normal,
        tangent1,
    )
    inverse_t01 = maximal_contact_pair_cross_inverse_mass_offsets(
        tree,
        response,
        bodies,
        body0,
        r0,
        -tangent0,
        -tangent1,
        body1,
        r1,
        tangent0,
        tangent1,
    )
    effective_n = wp.float32(0.0)
    effective_t0 = wp.float32(0.0)
    effective_t1 = wp.float32(0.0)
    if inverse_n > wp.float32(1.0e-12):
        effective_n = wp.float32(1.0) / inverse_n
    if inverse_t0 > wp.float32(1.0e-12):
        effective_t0 = wp.float32(1.0) / inverse_t0
    if inverse_t1 > wp.float32(1.0e-12):
        effective_t1 = wp.float32(1.0) / inverse_t1
    mobility[0, contact] = effective_n
    mobility[1, contact] = effective_t0
    mobility[2, contact] = effective_t1
    mobility[3, contact] = inverse_nt0
    mobility[4, contact] = inverse_nt1
    mobility[5, contact] = inverse_t01


@wp.kernel(enable_backward=False)
def refresh_maximal_contact_mobility_kernel(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    bodies: BodyContainer,
    columns: ContactColumnContainer,
    contacts: ContactContainer,
    scheduled_column: wp.array[wp.int32],
    section_end: wp.array[wp.int32],
    mobility: wp.array2d[wp.float32],
    tree_width: wp.int32,
):
    tid = wp.tid()
    articulation = tid // tree_width
    lane = tid - articulation * tree_width
    begin = wp.int32(0)
    if articulation > wp.int32(0):
        begin = section_end[articulation - wp.int32(1)]
    end = section_end[articulation]
    for scheduled in range(begin, end):
        column = scheduled_column[scheduled]
        body0 = contact_get_body1(columns, column)
        body1 = contact_get_body2(columns, column)
        first = contact_get_contact_first(columns, column)
        count = contact_get_contact_count(columns, column)
        # Contact slots are disjoint; factor and geometry inputs are read-only.
        for offset in range(lane, count, tree_width):
            _write_exact_contact_mobility(
                tree,
                response,
                bodies,
                contacts,
                body0,
                body1,
                first + offset,
                mobility,
            )


@wp.func
def _project_contact_point(
    contacts: ContactContainer,
    contact: wp.int32,
    mobility: wp.array2d[wp.float32],
    normal_velocity: wp.float32,
    tangent_velocity0: wp.float32,
    tangent_velocity1: wp.float32,
    use_bias: wp.bool,
    mass_coeff: wp.float32,
    impulse_coeff: wp.float32,
    sor_boost: wp.float32,
    friction_static: wp.float32,
    friction_dynamic: wp.float32,
):
    """Project one point's coupled normal and friction rows.

    Returns:
        The world impulse on the second body and the normal and two tangent row impulses.
    """
    normal = cc_get_normal(contacts, contact)
    tangent0 = cc_get_tangent1(contacts, contact)
    tangent1 = wp.cross(normal, tangent0)
    impulse = wp.vec3f(0.0)
    row_impulse = wp.vec3f(0.0)
    bias = cc_get_bias(contacts, contact)
    speculative = bias > wp.float32(0.0)
    if not use_bias:
        bias = wp.float32(0.0)
    elif bias < wp.float32(0.0) and mobility[0, contact] > wp.float32(1.0e-12):
        # Project the unconstrained recovery impulse through the joints.
        # Enforcing the full recovery speed along a nearly blocked normal
        # turns small overlaps into large joint motions. Physical velocity
        # impulses below still use the constrained effective mass.
        bias *= wp.min(wp.float32(1.0), cc_get_eff_n(contacts, contact) / mobility[0, contact])
    if use_bias or not speculative:
        row_mass_coeff = mass_coeff
        row_impulse_coeff = impulse_coeff
        if speculative or not use_bias:
            row_mass_coeff = wp.float32(1.0)
            row_impulse_coeff = wp.float32(0.0)

        pd_eff = cc_get_pd_eff_soft(contacts, contact)
        pd_gamma = cc_get_pd_gamma(contacts, contact)
        pd_bias = cc_get_pd_bias(contacts, contact)
        if pd_eff > wp.float32(0.0):
            pd_eff = wp.float32(0.0)
            if mobility[0, contact] > wp.float32(1.0e-12):
                projected_inverse_mass = wp.float32(1.0) / mobility[0, contact]
                pd_eff = wp.float32(1.0) / (projected_inverse_mass + pd_gamma)
        surface_target = cc_get_surface_target(contacts, contact)
        normal_impulse = -cc_get_normal_lambda(contacts, contact) * normal
        if mobility[0, contact] > wp.float32(1.0e-12):
            normal_impulse = contact_project_normal_velocity_update(
                contacts,
                contact,
                normal,
                normal_velocity + surface_target[2],
                mobility[0, contact],
                bias,
                row_mass_coeff,
                row_impulse_coeff,
                sor_boost,
                pd_eff,
                pd_gamma,
                pd_bias,
            )
        else:
            cc_set_normal_lambda(contacts, contact, wp.float32(0.0))
        normal_delta = wp.dot(normal_impulse, normal)
        normal_load = cc_get_normal_lambda(contacts, contact)

        rhs0 = tangent_velocity0 + surface_target[0] + mobility[3, contact] * normal_delta
        rhs1 = tangent_velocity1 + surface_target[1] + mobility[4, contact] * normal_delta
        if use_bias:
            rhs0 += cc_get_bias_t1(contacts, contact)
            rhs1 += cc_get_bias_t2(contacts, contact)

        effective0 = mobility[1, contact]
        effective1 = mobility[2, contact]
        inverse00 = wp.float32(0.0)
        inverse11 = wp.float32(0.0)
        if effective0 > wp.float32(1.0e-12):
            inverse00 = wp.float32(1.0) / effective0
        if effective1 > wp.float32(1.0e-12):
            inverse11 = wp.float32(1.0) / effective1
        inverse01 = mobility[5, contact]
        lambda0 = cc_get_tangent1_lambda(contacts, contact)
        lambda1 = cc_get_tangent2_lambda(contacts, contact)
        tangents = contact_project_friction_metric(
            inverse00,
            inverse01,
            inverse11,
            sor_boost * rhs0,
            sor_boost * rhs1,
            lambda0,
            lambda1,
            friction_static * normal_load,
            friction_dynamic * normal_load,
        )
        cc_set_tangent1_lambda(contacts, contact, tangents[0])
        cc_set_tangent2_lambda(contacts, contact, tangents[1])
        delta0 = tangents[0] - lambda0
        delta1 = tangents[1] - lambda1
        impulse = normal_impulse + delta0 * tangent0 + delta1 * tangent1
        row_impulse = wp.vec3f(normal_delta, delta0, delta1)
    return impulse, row_impulse


@wp.func
def _tree_lane(response: MaximalContactResponseData, articulation: wp.int32, body: wp.int32):
    """Return the lane of ``body`` in tree ``articulation``, or -1."""
    lane = wp.int32(-1)
    if body >= wp.int32(0):
        if response.body_articulation[body] == articulation:
            lane = response.body_lane[body]
    return lane


@wp.func
def _row_direction(contacts: ContactContainer, contact: wp.int32, component: wp.int32):
    normal = cc_get_normal(contacts, contact)
    tangent0 = cc_get_tangent1(contacts, contact)
    direction = normal
    if component == wp.int32(1):
        direction = tangent0
    elif component == wp.int32(2):
        direction = wp.cross(normal, tangent0)
    return direction


@wp.func
def _row_lane_wrench(
    response: MaximalContactResponseData,
    columns: ContactColumnContainer,
    contacts: ContactContainer,
    articulation: wp.int32,
    contact: wp.int32,
    column: wp.int32,
    component: wp.int32,
):
    """Return the tree lane and wrench of a contact row's one tree body (lane -1 if none)."""
    direction = _row_direction(contacts, contact, component)
    lane = _tree_lane(response, articulation, contact_get_body1(columns, column))
    wrench = wp.spatial_vectorf(0.0)
    if lane >= wp.int32(0):
        force = -direction
        torque = wp.cross(cc_get_r0(contacts, contact), force)
        wrench = wp.spatial_vectorf(force[0], force[1], force[2], torque[0], torque[1], torque[2])
    else:
        lane = _tree_lane(response, articulation, contact_get_body2(columns, column))
        if lane >= wp.int32(0):
            torque = wp.cross(cc_get_r1(contacts, contact), direction)
            wrench = wp.spatial_vectorf(direction[0], direction[1], direction[2], torque[0], torque[1], torque[2])
    return lane, wrench


@wp.func
def _store_point_impulse(
    base: _shared_handle, offset: wp.int32, tree_width: wp.int32, point: wp.int32, impulse: wp.vec3f
):
    """Keep a point's summed world impulse where the Delassus rebuild staged its row wrenches."""
    index = _tree_word(offset, tree_width, wp.int32(_TREE_ROW_WRENCH) + wp.int32(3) * point)
    _store(base, index, impulse[0])
    _store(base, index + wp.int32(1), impulse[1])
    _store(base, index + wp.int32(2), impulse[2])


@wp.func
def _load_point_impulse(base: _shared_handle, offset: wp.int32, tree_width: wp.int32, point: wp.int32):
    index = _tree_word(offset, tree_width, wp.int32(_TREE_ROW_WRENCH) + wp.int32(3) * point)
    return wp.vec3f(_load(base, index), _load(base, index + wp.int32(1)), _load(base, index + wp.int32(2)))


@wp.func
def _load_row_wrench(base: _shared_handle, offset: wp.int32, tree_width: wp.int32, row: wp.int32):
    index = _tree_word(offset, tree_width, wp.int32(_TREE_ROW_WRENCH) + row)
    return wp.spatial_vectorf(
        _load(base, index),
        _load(base, index + wp.int32(_DELASSUS_ROWS)),
        _load(base, index + wp.int32(2 * _DELASSUS_ROWS)),
        _load(base, index + wp.int32(3 * _DELASSUS_ROWS)),
        _load(base, index + wp.int32(4 * _DELASSUS_ROWS)),
        _load(base, index + wp.int32(5 * _DELASSUS_ROWS)),
    )


@wp.func
def _lane_pair_cross_mobility(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    articulation: wp.int32,
    node0: wp.int32,
    node1: wp.int32,
):
    """Return ``K`` with ``wrench0 . M^-1 wrench1 = wrench0 . K wrench1`` for wrenches on two tree lanes."""
    if node0 == node1:
        return response.mobility[articulation, node0]
    map0 = wp.identity(n=6, dtype=wp.float32)
    map1 = wp.identity(n=6, dtype=wp.float32)
    depth0 = tree.depth[articulation, node0]
    depth1 = tree.depth[articulation, node1]
    while depth0 > depth1:
        map0 = wp.transpose(response.conditional_map[articulation, node0]) @ map0
        node0 = tree.parent[articulation, node0]
        depth0 -= wp.int32(1)
    while depth1 > depth0:
        map1 = wp.transpose(response.conditional_map[articulation, node1]) @ map1
        node1 = tree.parent[articulation, node1]
        depth1 -= wp.int32(1)
    while node0 != node1:
        map0 = wp.transpose(response.conditional_map[articulation, node0]) @ map0
        map1 = wp.transpose(response.conditional_map[articulation, node1]) @ map1
        node0 = tree.parent[articulation, node0]
        node1 = tree.parent[articulation, node1]
    return wp.spatial_matrixf(wp.transpose(map0) @ response.mobility[articulation, node0] @ map1)


@wp.kernel(enable_backward=False)
def prepare_maximal_contact_space_kernel(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    bodies: BodyContainer,
    columns: ContactColumnContainer,
    contacts: ContactContainer,
    scheduled_column: wp.array[wp.int32],
    section_end: wp.array[wp.int32],
    delassus: wp.array2d[wp.float32],
    delassus_pairs: wp.array2d[wp.spatial_matrixf],
    point_table: wp.array2d[wp.int32],
    mobility: wp.array2d[wp.float32],
    write_mobility: wp.bool,
    tree_width: wp.int32,
):
    tid = wp.tid()
    articulation = tid // tree_width
    lane = tid - articulation * tree_width
    scratch = _scratch_base()
    scratch_offset = _scratch_offset(tid, tree_width)
    if response.delassus_dirty[articulation] == wp.int32(0):
        return
    begin = wp.int32(0)
    if articulation > wp.int32(0):
        begin = section_end[articulation - wp.int32(1)]
    end = section_end[articulation]

    # Trees whose points each touch one tree body sweep in contact space; this
    # pass caches their point table and Delassus block after every mobility
    # update or schedule rebuild.
    points = wp.int32(0)
    contact_space = wp.bool(True)
    for scheduled in range(begin, end):
        column = scheduled_column[scheduled]
        if _tree_lane(response, articulation, contact_get_body1(columns, column)) >= wp.int32(0) and _tree_lane(
            response, articulation, contact_get_body2(columns, column)
        ) >= wp.int32(0):
            contact_space = False
        points += contact_get_contact_count(columns, column)
    if points > wp.int32(_DELASSUS_POINTS):
        contact_space = False

    if contact_space and points > wp.int32(0):
        rows = wp.int32(3) * points
        if lane == wp.int32(0):
            point = wp.int32(0)
            slots = wp.int32(0)
            for scheduled in range(begin, end):
                column = scheduled_column[scheduled]
                first = contact_get_contact_first(columns, column)
                body_lane = _tree_lane(response, articulation, contact_get_body1(columns, column))
                if body_lane < wp.int32(0):
                    body_lane = _tree_lane(response, articulation, contact_get_body2(columns, column))
                # Slot of the column's tree body among the tree's distinct contact bodies.
                slot = wp.int32(0)
                while slot < slots:
                    if (
                        _load_int(scratch, _tree_word(scratch_offset, tree_width, wp.int32(_TREE_SLOT_LANE) + slot))
                        == body_lane
                    ):
                        break
                    slot += wp.int32(1)
                if slot == slots:
                    if slots < wp.int32(_DELASSUS_BODIES):
                        _store_int(
                            scratch, _tree_word(scratch_offset, tree_width, wp.int32(_TREE_SLOT_LANE) + slot), body_lane
                        )
                        point_table[articulation, wp.int32(_TABLE_SLOT_LANE) + slot] = body_lane
                    slots += wp.int32(1)
                for offset in range(contact_get_contact_count(columns, column)):
                    _store_int(
                        scratch,
                        _tree_word(scratch_offset, tree_width, wp.int32(_TREE_POINT_CONTACT) + point),
                        first + offset,
                    )
                    _store_int(
                        scratch, _tree_word(scratch_offset, tree_width, wp.int32(_TREE_POINT_COLUMN) + point), column
                    )
                    _store_int(
                        scratch, _tree_word(scratch_offset, tree_width, wp.int32(_TREE_POINT_SLOT) + point), slot
                    )
                    point_table[articulation, wp.int32(_TABLE_CONTACT) + point] = first + offset
                    point_table[articulation, wp.int32(_TABLE_COLUMN) + point] = column
                    point_table[articulation, wp.int32(_TABLE_POINT_SLOT) + point] = slot
                    point += wp.int32(1)
            _store_int(scratch, _tree_word(scratch_offset, tree_width, wp.int32(7)), slots)
            point_table[articulation, wp.int32(_TABLE_SLOTS)] = slots
        _sync_tree_lanes(tree_width)
        slots = _load_int(scratch, _tree_word(scratch_offset, tree_width, wp.int32(7)))
        if slots > wp.int32(_DELASSUS_BODIES):
            # Too many contact bodies for the pair table: the per-point sweep below handles this tree.
            contact_space = False

    if contact_space and points > wp.int32(0):
        rows = wp.int32(3) * points
        for pair in range(lane, slots * slots, tree_width):
            slot0 = pair // slots
            slot1 = pair - slot0 * slots
            if slot1 >= slot0:
                cross = _lane_pair_cross_mobility(
                    tree,
                    response,
                    articulation,
                    _load_int(scratch, _tree_word(scratch_offset, tree_width, wp.int32(_TREE_SLOT_LANE) + slot0)),
                    _load_int(scratch, _tree_word(scratch_offset, tree_width, wp.int32(_TREE_SLOT_LANE) + slot1)),
                )
                delassus_pairs[articulation, pair] = cross
                delassus_pairs[articulation, slot1 * slots + slot0] = wp.transpose(cross)
        # Each row's wrench on its tree body, once, for the bilinear entries below.
        for row in range(lane, rows, tree_width):
            point = row // wp.int32(3)
            _row_lane, wrench = _row_lane_wrench(
                response,
                columns,
                contacts,
                articulation,
                _load_int(scratch, _tree_word(scratch_offset, tree_width, wp.int32(_TREE_POINT_CONTACT) + point)),
                _load_int(scratch, _tree_word(scratch_offset, tree_width, wp.int32(_TREE_POINT_COLUMN) + point)),
                row - wp.int32(3) * point,
            )
            for component in range(6):
                _store(
                    scratch,
                    _tree_word(
                        scratch_offset,
                        tree_width,
                        wp.int32(_TREE_ROW_WRENCH) + wp.int32(component * _DELASSUS_ROWS) + row,
                    ),
                    wrench[component],
                )
        _sync_tree_lanes(tree_width)
        for entry in range(lane, rows * rows, tree_width):
            row_i = entry // rows
            row_j = entry - row_i * rows
            if row_j >= row_i:
                wrench_i = _load_row_wrench(scratch, scratch_offset, tree_width, row_i)
                wrench_j = _load_row_wrench(scratch, scratch_offset, tree_width, row_j)
                slot_i = _load_int(
                    scratch,
                    _tree_word(scratch_offset, tree_width, wp.int32(_TREE_POINT_SLOT) + row_i // wp.int32(3)),
                )
                slot_j = _load_int(
                    scratch,
                    _tree_word(scratch_offset, tree_width, wp.int32(_TREE_POINT_SLOT) + row_j // wp.int32(3)),
                )
                value = wp.dot(wrench_i, delassus_pairs[articulation, slot_i * slots + slot_j] @ wrench_j)
                delassus[articulation, row_i * rows + row_j] = value
                delassus[articulation, row_j * rows + row_i] = value
    _sync_tree_lanes(tree_width)
    if write_mobility:
        # The points' effective masses: the diagonal 3x3 blocks of the Delassus
        # block in contact space, the refresh pass's tree walks otherwise.
        if contact_space and points > wp.int32(0):
            rows = wp.int32(3) * points
            for point in range(lane, points, tree_width):
                contact = _load_int(
                    scratch, _tree_word(scratch_offset, tree_width, wp.int32(_TREE_POINT_CONTACT) + point)
                )
                base = wp.int32(3) * point * (rows + wp.int32(1))
                for component in range(3):
                    inverse = delassus[articulation, base + wp.int32(component) * (rows + wp.int32(1))]
                    effective = wp.float32(0.0)
                    if inverse > wp.float32(1.0e-12):
                        effective = wp.float32(1.0) / inverse
                    mobility[component, contact] = effective
                mobility[3, contact] = delassus[articulation, base + wp.int32(1)]
                mobility[4, contact] = delassus[articulation, base + wp.int32(2)]
                mobility[5, contact] = delassus[articulation, base + rows + wp.int32(2)]
        else:
            for scheduled in range(begin, end):
                column = scheduled_column[scheduled]
                first = contact_get_contact_first(columns, column)
                for offset in range(lane, contact_get_contact_count(columns, column), tree_width):
                    _write_exact_contact_mobility(
                        tree,
                        response,
                        bodies,
                        contacts,
                        contact_get_body1(columns, column),
                        contact_get_body2(columns, column),
                        first + offset,
                        mobility,
                    )
    if lane == wp.int32(0):
        point_table[articulation, wp.int32(_TABLE_POINTS)] = points
        point_table[articulation, wp.int32(_TABLE_STATE)] = wp.where(
            contact_space and points > wp.int32(0), wp.int32(1), wp.int32(0)
        )
        response.delassus_dirty[articulation] = wp.int32(0)


# The contact-space sweep caches each point's constant row data and its
# three accumulated impulses in words the sweep does not otherwise use: the
# per-lane scratch (fields below _CACHE_LANE_FIELDS) and the row-wrench words
# of the Delassus preparation past the points' summed impulses. Field ``f`` of point ``p`` is word ``32 f + p``.
_CACHE_NORMAL = 0
_CACHE_TANGENT = 3
_CACHE_BIAS = 6
#: 0: the sweep leaves the point alone; 1: soft rows; 2: rigid rows (unit mass, no impulse coefficient).
_CACHE_MODE = 7
_CACHE_PD = 8
_CACHE_SURFACE = 11
_CACHE_MOBILITY = 14
_CACHE_TANGENT_BIAS = 20
_CACHE_FRICTION = 22
_CACHE_LAMBDA_NORMAL = 24
_CACHE_LAMBDA_TANGENT = 25
_CACHE_LANE_FIELDS = _SCRATCH_LANE_WORDS
assert _CACHE_LAMBDA_NORMAL < _CACHE_LANE_FIELDS and 5 * _DELASSUS_POINTS <= 6 * _DELASSUS_ROWS


@wp.func
def _cache_index(offset: wp.int32, field: wp.int32, point: wp.int32):
    if field < wp.int32(_CACHE_LANE_FIELDS):
        return offset + field * wp.int32(CONTACT_SPACE_SWEEP_WIDTH) + point
    return _tree_word(
        offset,
        wp.int32(CONTACT_SPACE_SWEEP_WIDTH),
        wp.int32(_TREE_ROW_WRENCH + 3 * _DELASSUS_POINTS)
        + (field - wp.int32(_CACHE_LANE_FIELDS)) * wp.int32(_DELASSUS_POINTS)
        + point,
    )


@wp.func
def _cache_vec3(base: _shared_handle, offset: wp.int32, field: wp.int32, point: wp.int32):
    return wp.vec3f(
        _load(base, _cache_index(offset, field, point)),
        _load(base, _cache_index(offset, field + wp.int32(1), point)),
        _load(base, _cache_index(offset, field + wp.int32(2), point)),
    )


@wp.func
def _cache_point(
    base: _shared_handle,
    offset: wp.int32,
    point: wp.int32,
    contacts: ContactContainer,
    contact: wp.int32,
    columns: ContactColumnContainer,
    column: wp.int32,
    mobility: wp.array2d[wp.float32],
    use_bias: wp.bool,
):
    """Store the sweep-invariant inputs of :func:`_project_contact_point` for one point."""
    normal = cc_get_normal(contacts, contact)
    tangent0 = cc_get_tangent1(contacts, contact)
    for component in range(3):
        _store(base, _cache_index(offset, wp.int32(_CACHE_NORMAL + component), point), normal[component])
        _store(base, _cache_index(offset, wp.int32(_CACHE_TANGENT + component), point), tangent0[component])
    bias = cc_get_bias(contacts, contact)
    speculative = bias > wp.float32(0.0)
    if not use_bias:
        bias = wp.float32(0.0)
    elif bias < wp.float32(0.0) and mobility[0, contact] > wp.float32(1.0e-12):
        bias *= wp.min(wp.float32(1.0), cc_get_eff_n(contacts, contact) / mobility[0, contact])
    _store(base, _cache_index(offset, wp.int32(_CACHE_BIAS), point), bias)
    mode = wp.float32(0.0)
    if use_bias or not speculative:
        mode = wp.where(speculative or not use_bias, wp.float32(2.0), wp.float32(1.0))
    _store(base, _cache_index(offset, wp.int32(_CACHE_MODE), point), mode)
    pd_eff = cc_get_pd_eff_soft(contacts, contact)
    pd_gamma = cc_get_pd_gamma(contacts, contact)
    if pd_eff > wp.float32(0.0):
        pd_eff = wp.float32(0.0)
        if mobility[0, contact] > wp.float32(1.0e-12):
            projected_inverse_mass = wp.float32(1.0) / mobility[0, contact]
            pd_eff = wp.float32(1.0) / (projected_inverse_mass + pd_gamma)
    _store(base, _cache_index(offset, wp.int32(_CACHE_PD), point), pd_eff)
    _store(base, _cache_index(offset, wp.int32(_CACHE_PD + 1), point), pd_gamma)
    _store(base, _cache_index(offset, wp.int32(_CACHE_PD + 2), point), cc_get_pd_bias(contacts, contact))
    surface_target = cc_get_surface_target(contacts, contact)
    effective0 = mobility[1, contact]
    effective1 = mobility[2, contact]
    inverse00 = wp.float32(0.0)
    inverse11 = wp.float32(0.0)
    if effective0 > wp.float32(1.0e-12):
        inverse00 = wp.float32(1.0) / effective0
    if effective1 > wp.float32(1.0e-12):
        inverse11 = wp.float32(1.0) / effective1
    for component in range(3):
        _store(base, _cache_index(offset, wp.int32(_CACHE_SURFACE + component), point), surface_target[component])
    _store(base, _cache_index(offset, wp.int32(_CACHE_MOBILITY), point), mobility[0, contact])
    _store(base, _cache_index(offset, wp.int32(_CACHE_MOBILITY + 1), point), mobility[3, contact])
    _store(base, _cache_index(offset, wp.int32(_CACHE_MOBILITY + 2), point), mobility[4, contact])
    _store(base, _cache_index(offset, wp.int32(_CACHE_MOBILITY + 3), point), inverse00)
    _store(base, _cache_index(offset, wp.int32(_CACHE_MOBILITY + 4), point), inverse11)
    _store(base, _cache_index(offset, wp.int32(_CACHE_MOBILITY + 5), point), mobility[5, contact])
    bias_t1 = wp.float32(0.0)
    bias_t2 = wp.float32(0.0)
    if use_bias:
        bias_t1 = cc_get_bias_t1(contacts, contact)
        bias_t2 = cc_get_bias_t2(contacts, contact)
    _store(base, _cache_index(offset, wp.int32(_CACHE_TANGENT_BIAS), point), bias_t1)
    _store(base, _cache_index(offset, wp.int32(_CACHE_TANGENT_BIAS + 1), point), bias_t2)
    _store(base, _cache_index(offset, wp.int32(_CACHE_FRICTION), point), contact_get_friction(columns, column))
    _store(
        base,
        _cache_index(offset, wp.int32(_CACHE_FRICTION + 1), point),
        contact_get_friction_dynamic(columns, column),
    )
    _store(base, _cache_index(offset, wp.int32(_CACHE_LAMBDA_NORMAL), point), cc_get_normal_lambda(contacts, contact))
    _store(
        base, _cache_index(offset, wp.int32(_CACHE_LAMBDA_TANGENT), point), cc_get_tangent1_lambda(contacts, contact)
    )
    _store(
        base,
        _cache_index(offset, wp.int32(_CACHE_LAMBDA_TANGENT + 1), point),
        cc_get_tangent2_lambda(contacts, contact),
    )


@wp.func
def _project_cached_point(
    base: _shared_handle,
    offset: wp.int32,
    point: wp.int32,
    normal_velocity: wp.float32,
    tangent_velocity0: wp.float32,
    tangent_velocity1: wp.float32,
    use_bias: wp.bool,
    mass_coeff: wp.float32,
    impulse_coeff: wp.float32,
    sor_boost: wp.float32,
):
    """:func:`_project_contact_point` from the cached point data; updates the cached impulses."""
    impulse = wp.vec3f(0.0)
    row_impulse = wp.vec3f(0.0)
    mode = _load(base, _cache_index(offset, wp.int32(_CACHE_MODE), point))
    if mode != wp.float32(0.0):
        normal = _cache_vec3(base, offset, wp.int32(_CACHE_NORMAL), point)
        tangent0 = _cache_vec3(base, offset, wp.int32(_CACHE_TANGENT), point)
        tangent1 = wp.cross(normal, tangent0)
        row_mass_coeff = mass_coeff
        row_impulse_coeff = impulse_coeff
        if mode == wp.float32(2.0):
            row_mass_coeff = wp.float32(1.0)
            row_impulse_coeff = wp.float32(0.0)
        surface_target = _cache_vec3(base, offset, wp.int32(_CACHE_SURFACE), point)
        mobility0 = _load(base, _cache_index(offset, wp.int32(_CACHE_MOBILITY), point))
        lambda_old = _load(base, _cache_index(offset, wp.int32(_CACHE_LAMBDA_NORMAL), point))
        normal_impulse = -lambda_old * normal
        lambda_normal = wp.float32(0.0)
        if mobility0 > wp.float32(1.0e-12):
            # contact_project_normal_velocity_update with the cached inputs.
            inverse_response = mobility0
            rhs = (normal_velocity + surface_target[2]) + _load(
                base, _cache_index(offset, wp.int32(_CACHE_BIAS), point)
            )
            pd_eff = _load(base, _cache_index(offset, wp.int32(_CACHE_PD), point))
            if pd_eff > wp.float32(0.0):
                inverse_response = pd_eff
                rhs = (
                    (normal_velocity + surface_target[2])
                    - _load(base, _cache_index(offset, wp.int32(_CACHE_PD + 2), point))
                    + _load(base, _cache_index(offset, wp.int32(_CACHE_PD + 1), point)) * lambda_old
                )
                row_mass_coeff = wp.float32(1.0)
                row_impulse_coeff = wp.float32(0.0)
            update = block_solve_accumulated_inverse_bounded_1(
                inverse_response,
                rhs,
                lambda_old,
                row_mass_coeff,
                row_impulse_coeff,
                sor_boost,
                wp.float32(0.0),
                BLOCK_LAMBDA_INF,
            )
            lambda_normal = update.lambda_new
            normal_impulse = update.delta * normal
        _store(base, _cache_index(offset, wp.int32(_CACHE_LAMBDA_NORMAL), point), lambda_normal)
        normal_delta = wp.dot(normal_impulse, normal)

        rhs0 = (
            tangent_velocity0
            + surface_target[0]
            + _load(base, _cache_index(offset, wp.int32(_CACHE_MOBILITY + 1), point)) * normal_delta
        )
        rhs1 = (
            tangent_velocity1
            + surface_target[1]
            + _load(base, _cache_index(offset, wp.int32(_CACHE_MOBILITY + 2), point)) * normal_delta
        )
        if use_bias:
            rhs0 += _load(base, _cache_index(offset, wp.int32(_CACHE_TANGENT_BIAS), point))
            rhs1 += _load(base, _cache_index(offset, wp.int32(_CACHE_TANGENT_BIAS + 1), point))
        lambda0 = _load(base, _cache_index(offset, wp.int32(_CACHE_LAMBDA_TANGENT), point))
        lambda1 = _load(base, _cache_index(offset, wp.int32(_CACHE_LAMBDA_TANGENT + 1), point))
        tangents = contact_project_friction_metric(
            _load(base, _cache_index(offset, wp.int32(_CACHE_MOBILITY + 3), point)),
            _load(base, _cache_index(offset, wp.int32(_CACHE_MOBILITY + 5), point)),
            _load(base, _cache_index(offset, wp.int32(_CACHE_MOBILITY + 4), point)),
            sor_boost * rhs0,
            sor_boost * rhs1,
            lambda0,
            lambda1,
            _load(base, _cache_index(offset, wp.int32(_CACHE_FRICTION), point)) * lambda_normal,
            _load(base, _cache_index(offset, wp.int32(_CACHE_FRICTION + 1), point)) * lambda_normal,
        )
        _store(base, _cache_index(offset, wp.int32(_CACHE_LAMBDA_TANGENT), point), tangents[0])
        _store(base, _cache_index(offset, wp.int32(_CACHE_LAMBDA_TANGENT + 1), point), tangents[1])
        delta0 = tangents[0] - lambda0
        delta1 = tangents[1] - lambda1
        impulse = normal_impulse + delta0 * tangent0 + delta1 * tangent1
        row_impulse = wp.vec3f(normal_delta, delta0, delta1)
    return impulse, row_impulse


@wp.kernel(enable_backward=False)
def iterate_maximal_contact_space_kernel(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    bodies: BodyContainer,
    dynamic_accumulated_impulse: wp.array[wp.float32],
    columns: ContactColumnContainer,
    contacts: ContactContainer,
    inverse_dt: wp.float32,
    sor_boost: wp.float32,
    mobility: wp.array2d[wp.float32],
    delassus: wp.array2d[wp.float32],
    point_table: wp.array2d[wp.int32],
    slot_wrench: wp.array2d[wp.spatial_vectorf],
    use_bias: wp.bool,
    sweeps: wp.int32,
    tree_width: wp.int32,
):
    tid = wp.tid()
    articulation = tid // tree_width
    lane = tid - articulation * tree_width
    scratch = _scratch_base()
    scratch_offset = _scratch_offset(tid, tree_width)
    dt = wp.float32(1.0) / inverse_dt
    _, mass_coeff, impulse_coeff = soft_constraint_coefficients(DEFAULT_HERTZ_CONTACT, DEFAULT_DAMPING_RATIO, dt)
    # In exact arithmetic this is the per-point tree sweep: the points' row
    # velocities follow the cached Delassus block and the summed impulse
    # reaches the bodies once.
    if point_table[articulation, wp.int32(_TABLE_STATE)] != wp.int32(1):
        return
    points = point_table[articulation, wp.int32(_TABLE_POINTS)]
    rows = wp.int32(3) * points
    for point in range(lane, points, tree_width):
        _store_int(
            scratch,
            _tree_word(scratch_offset, tree_width, wp.int32(_TREE_POINT_CONTACT) + point),
            point_table[articulation, wp.int32(_TABLE_CONTACT) + point],
        )
        _store_int(
            scratch,
            _tree_word(scratch_offset, tree_width, wp.int32(_TREE_POINT_COLUMN) + point),
            point_table[articulation, wp.int32(_TABLE_COLUMN) + point],
        )
    _sync_tree_lanes(tree_width)
    for row in range(lane, rows, tree_width):
        point = row // wp.int32(3)
        contact = _load_int(scratch, _tree_word(scratch_offset, tree_width, wp.int32(_TREE_POINT_CONTACT) + point))
        column = _load_int(scratch, _tree_word(scratch_offset, tree_width, wp.int32(_TREE_POINT_COLUMN) + point))
        row_velocity = _contact_row_velocity(
            tree,
            response,
            bodies,
            contact_get_body1(columns, column),
            contact_get_body2(columns, column),
            cc_get_r0(contacts, contact),
            cc_get_r1(contacts, contact),
            _row_direction(contacts, contact, row - wp.int32(3) * point),
        )
        _store(scratch, _tree_word(scratch_offset, tree_width, wp.int32(_TREE_ROWS) + row), row_velocity)
    for point in range(lane, points, tree_width):
        _store_point_impulse(scratch, scratch_offset, tree_width, point, wp.vec3f(0.0))
        _cache_point(
            scratch,
            scratch_offset,
            point,
            contacts,
            _load_int(scratch, _tree_word(scratch_offset, tree_width, wp.int32(_TREE_POINT_CONTACT) + point)),
            columns,
            _load_int(scratch, _tree_word(scratch_offset, tree_width, wp.int32(_TREE_POINT_COLUMN) + point)),
            mobility,
            use_bias,
        )
    _sync_tree_lanes(tree_width)

    # Consecutive sweeps stay in contact space: the rows keep their velocities
    # and the bodies receive the summed impulse once, after the last sweep.
    for _sweep in range(sweeps):
        for point in range(points):
            if lane == wp.int32(0):
                row = wp.int32(_TREE_ROWS) + wp.int32(3) * point
                impulse, row_impulse = _project_cached_point(
                    scratch,
                    scratch_offset,
                    point,
                    _load(scratch, _tree_word(scratch_offset, tree_width, row)),
                    _load(scratch, _tree_word(scratch_offset, tree_width, row + wp.int32(1))),
                    _load(scratch, _tree_word(scratch_offset, tree_width, row + wp.int32(2))),
                    use_bias,
                    mass_coeff,
                    impulse_coeff,
                    sor_boost,
                )
                for component in range(3):
                    _store(
                        scratch, _tree_word(scratch_offset, tree_width, wp.int32(4 + component)), row_impulse[component]
                    )
                _store_point_impulse(
                    scratch,
                    scratch_offset,
                    tree_width,
                    point,
                    _load_point_impulse(scratch, scratch_offset, tree_width, point) + impulse,
                )
            _sync_tree_lanes(tree_width)
            normal_delta = _load(scratch, _tree_word(scratch_offset, tree_width, wp.int32(4)))
            tangent_delta0 = _load(scratch, _tree_word(scratch_offset, tree_width, wp.int32(5)))
            tangent_delta1 = _load(scratch, _tree_word(scratch_offset, tree_width, wp.int32(6)))
            if (
                normal_delta != wp.float32(0.0)
                or tangent_delta0 != wp.float32(0.0)
                or tangent_delta1 != wp.float32(0.0)
            ):
                source = wp.int32(3) * point * rows
                for row in range(lane, rows, tree_width):
                    index = _tree_word(scratch_offset, tree_width, wp.int32(_TREE_ROWS) + row)
                    _store(
                        scratch,
                        index,
                        _load(scratch, index)
                        + delassus[articulation, source + row] * normal_delta
                        + delassus[articulation, source + rows + row] * tangent_delta0
                        + delassus[articulation, source + wp.int32(2) * rows + row] * tangent_delta1,
                    )
            _sync_tree_lanes(tree_width)

    # Publish the swept impulses of the points, and stage each point's
    # wrench on its tree body (and its slot) for the slot sums below in
    # cached words the sweep no longer needs.
    for point in range(lane, points, tree_width):
        contact = _load_int(scratch, _tree_word(scratch_offset, tree_width, wp.int32(_TREE_POINT_CONTACT) + point))
        column = _load_int(scratch, _tree_word(scratch_offset, tree_width, wp.int32(_TREE_POINT_COLUMN) + point))
        slot = point_table[articulation, wp.int32(_TABLE_POINT_SLOT) + point]
        impulse = _load_point_impulse(scratch, scratch_offset, tree_width, point)
        wrench = wp.spatial_vectorf(0.0)
        if (
            _tree_lane(response, articulation, contact_get_body1(columns, column))
            == point_table[articulation, wp.int32(_TABLE_SLOT_LANE) + slot]
        ):
            torque = -wp.cross(cc_get_r0(contacts, contact), impulse)
            wrench = wp.spatial_vectorf(-impulse[0], -impulse[1], -impulse[2], torque[0], torque[1], torque[2])
        else:
            torque = wp.cross(cc_get_r1(contacts, contact), impulse)
            wrench = wp.spatial_vectorf(impulse[0], impulse[1], impulse[2], torque[0], torque[1], torque[2])
        if _load(scratch, _cache_index(scratch_offset, wp.int32(_CACHE_MODE), point)) != wp.float32(0.0):
            cc_set_normal_lambda(
                contacts, contact, _load(scratch, _cache_index(scratch_offset, wp.int32(_CACHE_LAMBDA_NORMAL), point))
            )
            cc_set_tangent1_lambda(
                contacts,
                contact,
                _load(scratch, _cache_index(scratch_offset, wp.int32(_CACHE_LAMBDA_TANGENT), point)),
            )
            cc_set_tangent2_lambda(
                contacts,
                contact,
                _load(scratch, _cache_index(scratch_offset, wp.int32(_CACHE_LAMBDA_TANGENT + 1), point)),
            )
        for component in range(6):
            _store(scratch, _cache_index(scratch_offset, wp.int32(_CACHE_NORMAL + component), point), wrench[component])
        _store_int(scratch, _cache_index(scratch_offset, wp.int32(_CACHE_MODE), point), slot)
    _sync_tree_lanes(tree_width)

    # Each contact body sums its points' wrenches, in point order, for
    # :func:`apply_maximal_contact_space_kernel`.
    slots = point_table[articulation, wp.int32(_TABLE_SLOTS)]
    if lane < slots:
        total = wp.spatial_vectorf(0.0)
        for point in range(points):
            if _load_int(scratch, _cache_index(scratch_offset, wp.int32(_CACHE_MODE), point)) == lane:
                total = total + wp.spatial_vectorf(
                    _load(scratch, _cache_index(scratch_offset, wp.int32(_CACHE_NORMAL), point)),
                    _load(scratch, _cache_index(scratch_offset, wp.int32(_CACHE_NORMAL + 1), point)),
                    _load(scratch, _cache_index(scratch_offset, wp.int32(_CACHE_NORMAL + 2), point)),
                    _load(scratch, _cache_index(scratch_offset, wp.int32(_CACHE_NORMAL + 3), point)),
                    _load(scratch, _cache_index(scratch_offset, wp.int32(_CACHE_NORMAL + 4), point)),
                    _load(scratch, _cache_index(scratch_offset, wp.int32(_CACHE_NORMAL + 5), point)),
                )
        slot_wrench[articulation, lane] = total


@wp.kernel(enable_backward=False)
def apply_maximal_contact_space_kernel(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    bodies: BodyContainer,
    dynamic_accumulated_impulse: wp.array[wp.float32],
    point_table: wp.array2d[wp.int32],
    slot_wrench: wp.array2d[wp.spatial_vectorf],
    tree_width: wp.int32,
):
    """Push the contact bodies' wrenches of :func:`iterate_maximal_contact_space_kernel` through their trees."""
    tid = wp.tid()
    articulation = tid // tree_width
    lane = tid - articulation * tree_width
    scratch = _scratch_base()
    scratch_offset = _scratch_offset(tid, tree_width)
    if point_table[articulation, wp.int32(_TABLE_STATE)] != wp.int32(1):
        return
    _zero_scratch_impulse(tree, scratch, scratch_offset, articulation, lane, tree_width)
    _sync_tree_lanes(tree_width)
    if lane < point_table[articulation, wp.int32(_TABLE_SLOTS)]:
        _store_spatial(
            scratch,
            _scratch_index(
                scratch_offset,
                tree_width,
                wp.int32(_SCRATCH_IMPULSE),
                point_table[articulation, wp.int32(_TABLE_SLOT_LANE) + lane],
            ),
            tree_width,
            slot_wrench[articulation, lane],
        )
    _sync_tree_lanes(tree_width)
    _apply_scratch_impulse(
        tree,
        response,
        bodies,
        dynamic_accumulated_impulse,
        scratch,
        scratch_offset,
        articulation,
        lane,
        tree_width,
        tree.max_depth[articulation],
    )


@wp.kernel(enable_backward=False)
def iterate_maximal_contact_runs_kernel(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    bodies: BodyContainer,
    dynamic_accumulated_impulse: wp.array[wp.float32],
    columns: ContactColumnContainer,
    contacts: ContactContainer,
    inverse_dt: wp.float32,
    sor_boost: wp.float32,
    scheduled_column: wp.array[wp.int32],
    section_end: wp.array[wp.int32],
    mobility: wp.array2d[wp.float32],
    point_table: wp.array2d[wp.int32],
    use_bias: wp.bool,
    sweeps: wp.int32,
    tree_width: wp.int32,
):
    """Run ``sweeps`` per-point sweeps of the trees outside contact space.

    Trees touch only their own bodies, so consecutive sweeps need no grid barrier.
    """
    tid = wp.tid()
    articulation = tid // tree_width
    lane = tid - articulation * tree_width
    scratch = _scratch_base()
    scratch_offset = _scratch_offset(tid, tree_width)
    if point_table[articulation, wp.int32(_TABLE_STATE)] == wp.int32(1):
        # :func:`iterate_maximal_contact_space_kernel` sweeps this tree.
        return
    begin = wp.int32(0)
    if articulation > wp.int32(0):
        begin = section_end[articulation - wp.int32(1)]
    end = section_end[articulation]
    dt = wp.float32(1.0) / inverse_dt
    _, mass_coeff, impulse_coeff = soft_constraint_coefficients(DEFAULT_HERTZ_CONTACT, DEFAULT_DAMPING_RATIO, dt)

    for _sweep in range(sweeps):
        for scheduled in range(begin, end):
            column = scheduled_column[scheduled]
            body0 = contact_get_body1(columns, column)
            body1 = contact_get_body2(columns, column)
            friction_static = contact_get_friction(columns, column)
            friction_dynamic = contact_get_friction_dynamic(columns, column)
            first = contact_get_contact_first(columns, column)
            count = contact_get_contact_count(columns, column)
            impulse_depth = _impulse_depth(tree, response, articulation, body0, body1)
            # Apply each correction before visiting the next row. Reconstructing
            # every previous point response costs quadratic work per manifold and
            # subtracts large common-root terms for internal contacts.
            for offset in range(count):
                contact = first + offset
                _zero_scratch_impulse(tree, scratch, scratch_offset, articulation, lane, tree_width)
                if lane < wp.int32(3):
                    # Lanes 0-2 walk the normal and tangent rows together.
                    row_velocity = _contact_row_velocity(
                        tree,
                        response,
                        bodies,
                        body0,
                        body1,
                        cc_get_r0(contacts, contact),
                        cc_get_r1(contacts, contact),
                        _row_direction(contacts, contact, lane),
                    )
                    _store(scratch, _tree_word(scratch_offset, tree_width, lane), row_velocity)
                _sync_tree_lanes(tree_width)
                if lane == wp.int32(0):
                    impulse, _row_impulse = _project_contact_point(
                        contacts,
                        contact,
                        mobility,
                        _load(scratch, _tree_word(scratch_offset, tree_width, wp.int32(0))),
                        _load(scratch, _tree_word(scratch_offset, tree_width, wp.int32(1))),
                        _load(scratch, _tree_word(scratch_offset, tree_width, wp.int32(2))),
                        use_bias,
                        mass_coeff,
                        impulse_coeff,
                        sor_boost,
                        friction_static,
                        friction_dynamic,
                    )
                    r0 = cc_get_r0(contacts, contact)
                    r1 = cc_get_r1(contacts, contact)
                    _store_int(
                        scratch,
                        _tree_word(scratch_offset, tree_width, wp.int32(3)),
                        wp.int32(
                            impulse[0] != wp.float32(0.0)
                            or impulse[1] != wp.float32(0.0)
                            or impulse[2] != wp.float32(0.0)
                        ),
                    )
                    _add_spatial_impulse(
                        scratch,
                        scratch_offset,
                        tree_width,
                        response,
                        articulation,
                        body0,
                        -impulse,
                        -wp.cross(r0, impulse),
                    )
                    _add_spatial_impulse(
                        scratch,
                        scratch_offset,
                        tree_width,
                        response,
                        articulation,
                        body1,
                        impulse,
                        wp.cross(r1, impulse),
                    )
                _sync_tree_lanes(tree_width)
                if _load_int(scratch, _tree_word(scratch_offset, tree_width, wp.int32(3))) != wp.int32(0):
                    _apply_scratch_impulse(
                        tree,
                        response,
                        bodies,
                        dynamic_accumulated_impulse,
                        scratch,
                        scratch_offset,
                        articulation,
                        lane,
                        tree_width,
                        impulse_depth,
                    )
        _sync_tree_lanes(tree_width)


@wp.kernel(enable_backward=False)
def warm_start_maximal_contact_runs_kernel(
    tree: MaximalTreeProjectorData,
    response: MaximalContactResponseData,
    bodies: BodyContainer,
    dynamic_accumulated_impulse: wp.array[wp.float32],
    columns: ContactColumnContainer,
    contacts: ContactContainer,
    scheduled_column: wp.array[wp.int32],
    section_end: wp.array[wp.int32],
    tree_width: wp.int32,
):
    tid = wp.tid()
    articulation = tid // tree_width
    lane = tid - articulation * tree_width
    scratch = _scratch_base()
    scratch_offset = _scratch_offset(tid, tree_width)
    begin = wp.int32(0)
    if articulation > wp.int32(0):
        begin = section_end[articulation - wp.int32(1)]
    end = section_end[articulation]
    # Cached impulses do not depend on the velocities they produce, so the
    # points' wrenches add up first and reach the tree in one pass.
    _zero_scratch_impulse(tree, scratch, scratch_offset, articulation, lane, tree_width)
    _sync_tree_lanes(tree_width)
    if lane == wp.int32(0):
        any_impulse = wp.int32(0)
        for scheduled in range(begin, end):
            column = scheduled_column[scheduled]
            body0 = contact_get_body1(columns, column)
            body1 = contact_get_body2(columns, column)
            first = contact_get_contact_first(columns, column)
            for offset in range(contact_get_contact_count(columns, column)):
                contact = first + offset
                normal = cc_get_normal(contacts, contact)
                tangent = cc_get_tangent1(contacts, contact)
                impulse = (
                    cc_get_normal_lambda(contacts, contact) * normal
                    + cc_get_tangent1_lambda(contacts, contact) * tangent
                    + cc_get_tangent2_lambda(contacts, contact) * wp.cross(normal, tangent)
                )
                if impulse[0] != wp.float32(0.0) or impulse[1] != wp.float32(0.0) or impulse[2] != wp.float32(0.0):
                    any_impulse = wp.int32(1)
                r0 = cc_get_r0(contacts, contact)
                r1 = cc_get_r1(contacts, contact)
                _add_spatial_impulse(
                    scratch, scratch_offset, tree_width, response, articulation, body0, -impulse, -wp.cross(r0, impulse)
                )
                _add_spatial_impulse(
                    scratch, scratch_offset, tree_width, response, articulation, body1, impulse, wp.cross(r1, impulse)
                )
        _store_int(scratch, _tree_word(scratch_offset, tree_width, wp.int32(3)), any_impulse)
    _sync_tree_lanes(tree_width)
    if _load_int(scratch, _tree_word(scratch_offset, tree_width, wp.int32(3))) != wp.int32(0):
        _apply_scratch_impulse(
            tree,
            response,
            bodies,
            dynamic_accumulated_impulse,
            scratch,
            scratch_offset,
            articulation,
            lane,
            tree_width,
            tree.max_depth[articulation],
        )


class MaximalContactRunSchedule:
    """Deterministic articulation runs for rigid contact columns."""

    def __init__(self, response: MaximalContactResponse, column_capacity: int, contact_capacity: int):
        self.response = response
        self.projector = response.projector
        self.capacity = max(1, int(column_capacity))
        device = self.projector.model.device
        self.keys = wp.empty(2 * self.capacity, dtype=wp.int64, device=device)
        self.columns = wp.empty(2 * self.capacity, dtype=wp.int32, device=device)
        self.section_end = wp.zeros(
            self.projector.articulation_count,
            dtype=wp.int32,
            device=device,
        )
        #: Per tree, the contact-space Delassus block of its points' rows (row-major,
        #: ``3 * points`` rows), rebuilt by the sweep when ``delassus_dirty`` is set.
        self.delassus = wp.zeros(
            (self.projector.articulation_count, _DELASSUS_ROWS * _DELASSUS_ROWS),
            dtype=wp.float32,
            device=device,
        )
        #: Per tree, the 6x6 cross mobilities of its contact body pairs behind ``delassus``.
        self.delassus_pairs = wp.zeros(
            (self.projector.articulation_count, _DELASSUS_BODIES * _DELASSUS_BODIES),
            dtype=wp.spatial_matrixf,
            device=device,
        )
        #: Per tree, the cached contact-space state and point table (see ``_TABLE_*``).
        self.point_table = wp.zeros((self.projector.articulation_count, _TABLE_WIDTH), dtype=wp.int32, device=device)
        #: Per tree and contact body slot, the wrench a contact-space sweep leaves for its apply pass.
        self.slot_wrench = wp.zeros(
            (self.projector.articulation_count, _DELASSUS_BODIES), dtype=wp.spatial_vectorf, device=device
        )
        self.mobility = wp.zeros(
            (6, max(1, int(contact_capacity))),
            dtype=wp.float32,
            device=device,
        )

    def build(
        self,
        columns: ContactColumnContainer,
        bodies: BodyContainer,
        num_columns: wp.array[wp.int32],
        *,
        reset_owner: bool = True,
    ) -> None:
        """Group immutable rigid contacts by articulation."""
        self.section_end.zero_()
        # New point order: every tree rebuilds its Delassus block.
        self.response.data.delassus_dirty.fill_(1)
        wp.launch(
            _build_maximal_contact_schedule_kernel,
            dim=self.capacity,
            inputs=[
                columns,
                bodies,
                self.response.data,
                num_columns,
                wp.int64(self.capacity + 1),
                self.keys,
                self.columns,
                self.section_end,
                wp.bool(reset_owner),
            ],
            device=self.projector.model.device,
        )
        sort_variable_length_int64(self.keys, self.columns, num_columns)
        wp.utils.array_scan(self.section_end, self.section_end, inclusive=True)


__all__ = [
    "CONTACT_SPACE_SWEEP_WIDTH",
    "MaximalContactRunSchedule",
    "apply_maximal_contact_space_kernel",
    "iterate_maximal_contact_runs_kernel",
    "iterate_maximal_contact_space_kernel",
    "prepare_maximal_contact_space_kernel",
    "refresh_maximal_contact_mobility_kernel",
    "warm_start_maximal_contact_runs_kernel",
]
