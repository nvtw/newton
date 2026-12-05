# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contacts between cloth and rigid bodies solved through the cloth's response.

A contact row on a cloth particle sees only that particle's mass. A rigid body
that is thousands of times heavier then moves one particle's worth of momentum
per Gauss-Seidel iteration, and a heavy body falls through a light cloth.

This module takes such contact columns out of the colour sweep (they are still
prepared there) and solves them through the cloth's linearized constrained
mobility, as the articulation contact solvers do with their mechanisms:

* Each substep owns the rows that can touch within the substep and whose body
  outweighs the cloth contact point by :data:`MASS_RATIO`; lighter contacts
  converge in the colour sweep and keep it. Without owned rows nothing else
  runs (graph conditionals).
* Once per substep, the cloth triangle rows are linearized at the current
  positions, and the triangle multipliers' response to a unit impulse on each
  contacted particle DOF is computed in constraint space:
  ``(J W J^T + alpha~) y = J W e`` (matrix-free block-Jacobi-preconditioned
  conjugate gradients, one block per column). Only the triangles within
  :data:`REGION_RINGS` rings of the contacted particles respond. The
  particles' velocity response is ``W (e - J^T y)``, which is
  ``(M + J^T alpha~^-1 J)^-1 e`` for those triangles.
* Each sweep, one block runs a projected Gauss-Seidel pass over the owned
  contact rows. Rows act on the contact DOFs (the contacted particles and the
  rigid bodies), whose mobility is the response restricted to the contacted
  particles plus each body's inverse mass and inertia.
* The cloth receives the impulses through the response: the triangle
  multipliers change by ``d_lambda = -h y p`` and every particle moves by
  ``W (h p + J^T d_lambda)``. The triangle rows then see an unchanged
  residual, and the particles' momentum changes by exactly the contact
  impulse, however accurate the response is. Solving in constraint space keeps
  stiff cloth well conditioned: an inexact ``y`` changes the motion only
  through ``W J^T``, never through the large ``alpha~^-1``.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from newton._src.solvers.phoenx.access_mode import (
    ACCESS_MODE_POSITION_LEVEL,
    ACCESS_MODE_STATIC,
)
from newton._src.solvers.phoenx.body import MOTION_DYNAMIC, BodyContainer, mat33_from_sym6
from newton._src.solvers.phoenx.constraints.constraint_cloth_triangle import (
    cloth_triangle_add_multipliers,
    cloth_triangle_linearize,
)
from newton._src.solvers.phoenx.constraints.constraint_contact import (
    ContactColumnContainer,
    ContactViews,
    contact_get_body1,
    contact_get_body2,
    contact_get_contact_count,
    contact_get_contact_first,
    contact_get_friction,
    contact_get_friction_dynamic,
    contact_get_side0_kind,
    contact_get_side0_nodes_extra,
    contact_get_side1_kind,
    contact_get_side1_nodes_extra,
)
from newton._src.solvers.phoenx.constraints.constraint_container import ConstraintContainer
from newton._src.solvers.phoenx.constraints.contact_container import (
    ContactContainer,
    cc_get_bias,
    cc_get_bias_t1,
    cc_get_bias_t2,
    cc_get_frame,
    cc_get_normal_lambda,
    cc_get_side0_bary,
    cc_get_side1_bary,
    cc_get_tangent1_lambda,
    cc_get_tangent2_lambda,
    cc_set_normal_lambda,
    cc_set_tangent1_lambda,
    cc_set_tangent2_lambda,
    cc_soft_coefficients,
)
from newton._src.solvers.phoenx.contact_endpoints import SHAPE_ENDPOINT_KIND_CLOTH_TRIANGLE
from newton._src.solvers.phoenx.helpers.lane_collectives import sync_block
from newton._src.solvers.phoenx.particle import ParticleContainer

__all__ = ["CLOTH_CONTACT_OWNER", "ClothContactResponse"]

#: ``articulation_owner`` of a contact column solved by :class:`ClothContactResponse`.
CLOTH_CONTACT_OWNER = wp.constant(wp.int32(0x3FFFFFFF))

#: Owned contact rows, contacted particles and rigid bodies per substep.
MAX_ROWS = 128
MAX_PARTICLES = 64
MAX_BODIES = 8
#: Candidate rows collected per step.
_MAX_CANDIDATES = 1024
_BLOCK_DIM = 128
#: Conjugate-gradient iterations of the response columns.
CG_ITERATIONS = 16
#: Rings of particles around the contacted ones whose triangles respond.
REGION_RINGS = 8
#: A row is solved through the response when the body outweighs the cloth
#: contact point (``1 / sum(b_i^2 w_i)``) by this factor; lighter contacts
#: converge in the colour sweep.
MASS_RATIO = 10.0
#: Projected Gauss-Seidel passes over the owned rows per sweep.
GS_PASSES = 1

_SOLVE_ITERATE = wp.constant(wp.int32(0))
_SOLVE_RELAX = wp.constant(wp.int32(1))
_SOLVE_WARM_START = wp.constant(wp.int32(2))

# Friction rows switch off beyond this gap [m], as in the colour sweep.
_FRICTION_GAP = wp.constant(wp.float32(0.002))
# Speculative rows within this gap [m] are owned even when nothing closes it.
_NEAR_GAP = wp.constant(wp.float32(0.002))

# Shared scratch of the row solve, in floats.
_PARTICLE_DOFS = 3 * MAX_PARTICLES
_DOFS = _PARTICLE_DOFS + 6 * MAX_BODIES
_ROW_STRIDE = 36
_SH_W = 0
_SH_DLAM = _DOFS
_SH_ROW = _SH_DLAM + 3 * MAX_ROWS
_SH_STEP = _SH_ROW + _ROW_STRIDE * MAX_ROWS
_SH_BODY = _SH_STEP + 8
_SHARED_FLOATS = _SH_BODY + 7 * MAX_BODIES
# Row record: direction n, t1, t2; biases; friction; sign; body slot; lever;
# particle slots; barycentric weights; the 3x3 Delassus block (upper
# triangle); velocity of the row's fixed particles.
_R_DIR = 0
_R_BIAS = 9
_R_FRICTION = 12
_R_SIGN = 14
_R_BODY = 15
_R_LEVER = 16
_R_SLOT = 19
_R_BARY = 22
_R_G = 25
_R_FIXED = 31


@wp.func_native(
    f"""
#if defined(__CUDA_ARCH__)
    __shared__ float cloth_contact_shared[{_SHARED_FLOATS}];
    if (mode == 1) cloth_contact_shared[index] = value;
    else if (mode == 2) cloth_contact_shared[index] += value;
    return cloth_contact_shared[index];
#else
    return value;
#endif
"""
)
def _shared(index: wp.int32, value: wp.float32, mode: wp.int32) -> wp.float32:
    """Read (0), write (1) or add to (2) one float of the block's shared scratch."""
    ...


@wp.func
def _sh(index: wp.int32) -> wp.float32:
    return _shared(index, wp.float32(0.0), wp.int32(0))


@wp.func
def _sh_set(index: wp.int32, value: wp.float32):
    _shared(index, value, wp.int32(1))


@wp.func
def _sh_add(index: wp.int32, value: wp.float32):
    _shared(index, value, wp.int32(2))


@wp.func
def _sh_vec(index: wp.int32) -> wp.vec3f:
    return wp.vec3f(_sh(index), _sh(index + 1), _sh(index + 2))


@wp.func
def _sh_set_vec(index: wp.int32, value: wp.vec3f):
    _sh_set(index, value[0])
    _sh_set(index + 1, value[1])
    _sh_set(index + 2, value[2])


@wp.func
def _sh_add_vec(index: wp.int32, value: wp.vec3f):
    _sh_add(index, value[0])
    _sh_add(index + 1, value[1])
    _sh_add(index + 2, value[2])


@wp.func
def _particle_velocity(particles: ParticleContainer, p: wp.int32, idt: wp.float32) -> wp.vec3f:
    if particles.access_mode[p] == ACCESS_MODE_POSITION_LEVEL:
        return (particles.position[p] - particles.position_prev_substep[p]) * idt
    return particles.velocity[p]


@wp.func
def _particle_position(particles: ParticleContainer, p: wp.int32, dt: wp.float32) -> wp.vec3f:
    mode = particles.access_mode[p]
    if mode == ACCESS_MODE_POSITION_LEVEL or mode == ACCESS_MODE_STATIC:
        return particles.position[p]
    return particles.position_prev_substep[p] + dt * particles.velocity[p]


@wp.kernel(enable_backward=False)
def _mark_columns_kernel(
    columns: ContactColumnContainer,
    num_columns: wp.array[wp.int32],
    bodies: BodyContainer,
    contacts: ContactViews,
    num_bodies: wp.int32,
    column_rows: wp.array[wp.int32],
):
    """Count the rows of each column a cloth response may own; release all ownership."""
    column = wp.tid()
    rows = wp.int32(0)
    columns.articulation_owner[column] = wp.int32(-1)
    if column < num_columns[0] and columns.static_owner[column] == wp.int32(-1):
        kind0 = contact_get_side0_kind(columns, column)
        kind1 = contact_get_side1_kind(columns, column)
        cloth = wp.int32(SHAPE_ENDPOINT_KIND_CLOTH_TRIANGLE)
        body = wp.int32(-1)
        if kind0 == cloth and kind1 == wp.int32(0):
            body = contact_get_body2(columns, column)
        elif kind1 == cloth and kind0 == wp.int32(0):
            body = contact_get_body1(columns, column)
        if body >= wp.int32(0) and body < num_bodies:
            if bodies.inverse_mass[body] > wp.float32(0.0) and bodies.motion_type[body] == MOTION_DYNAMIC:
                rows = contact_get_contact_count(columns, column)
                first = contact_get_contact_first(columns, column)
                # Soft-contact springs keep their own rows.
                for i in range(rows):
                    k = first + i
                    if contacts.rigid_contact_stiffness.shape[0] > k:
                        if contacts.rigid_contact_stiffness[k] > wp.float32(0.0):
                            rows = wp.int32(0)
                    if contacts.rigid_contact_damping.shape[0] > k:
                        if contacts.rigid_contact_damping[k] > wp.float32(0.0):
                            rows = wp.int32(0)
    column_rows[column] = rows


@wp.kernel(enable_backward=False)
def _emit_candidates_kernel(
    columns: ContactColumnContainer,
    column_rows: wp.array[wp.int32],
    column_offset: wp.array[wp.int32],
    candidate_contact: wp.array[wp.int32],
    candidate_column: wp.array[wp.int32],
    candidate_count: wp.array[wp.int32],
):
    column = wp.tid()
    rows = column_rows[column]
    if rows == wp.int32(0):
        return
    offset = column_offset[column]
    if offset + rows > candidate_contact.shape[0]:
        return
    first = contact_get_contact_first(columns, column)
    for i in range(rows):
        candidate_contact[offset + i] = first + i
        candidate_column[offset + i] = column
    wp.atomic_max(candidate_count, 0, offset + rows)


@wp.func
def _cloth_side_nodes(columns: ContactColumnContainer, column: wp.int32, num_bodies: wp.int32):
    """Particle ids of the cloth endpoint, the rigid body, and whether the cloth is side 1."""
    if contact_get_side0_kind(columns, column) == wp.int32(SHAPE_ENDPOINT_KIND_CLOTH_TRIANGLE):
        extra = contact_get_side0_nodes_extra(columns, column)
        first = contact_get_body1(columns, column)
        return (
            wp.vec3i(first - num_bodies, extra[0] - num_bodies, extra[1] - num_bodies),
            contact_get_body2(columns, column),
            False,
        )
    extra = contact_get_side1_nodes_extra(columns, column)
    first = contact_get_body2(columns, column)
    return (
        wp.vec3i(first - num_bodies, extra[0] - num_bodies, extra[1] - num_bodies),
        contact_get_body1(columns, column),
        True,
    )


@wp.kernel(enable_backward=False)
def _own_candidates_kernel(
    columns: ContactColumnContainer,
    candidate_column: wp.array[wp.int32],
    candidate_count: wp.array[wp.int32],
):
    """Keep candidate columns out of the colour sweep; each substep releases the ones it does not solve."""
    i = wp.tid()
    if i < candidate_count[0]:
        columns.articulation_owner[candidate_column[i]] = CLOTH_CONTACT_OWNER


@wp.func
def _row_bary(cc: ContactContainer, k: wp.int32, side1: wp.bool) -> wp.vec3f:
    if side1:
        return cc_get_side1_bary(cc, k)
    return cc_get_side0_bary(cc, k)


@wp.func
def _apply_cached_impulse(
    cc: ContactContainer,
    particles: ParticleContainer,
    bodies: BodyContainer,
    k: wp.int32,
    nodes: wp.vec3i,
    body: wp.int32,
    side1: wp.bool,
    dt: wp.float32,
):
    """Warm-start a released row as the colour sweep's prepare would have."""
    n, t1 = cc_get_frame(cc, k)
    impulse = (
        cc_get_normal_lambda(cc, k) * n
        + cc_get_tangent1_lambda(cc, k) * t1
        + cc_get_tangent2_lambda(cc, k) * wp.cross(n, t1)
    )
    sign = wp.float32(-1.0)
    if side1:
        sign = wp.float32(1.0)
    bary = _row_bary(cc, k, side1)
    point = wp.vec3f(0.0)
    for c in range(3):
        p = nodes[c]
        if bary[c] != wp.float32(0.0) and p >= wp.int32(0):
            point += bary[c] * _particle_position(particles, p, dt)
            inv_mass = particles.inverse_mass[p]
            if inv_mass > wp.float32(0.0):
                dv = (sign * bary[c] * inv_mass) * impulse
                if particles.access_mode[p] == ACCESS_MODE_POSITION_LEVEL:
                    particles.position[p] = particles.position[p] + dt * dv
                else:
                    particles.velocity[p] = particles.velocity[p] + dv
    body_impulse = -sign * impulse
    inv_inertia = mat33_from_sym6(bodies.inverse_inertia_world[body])
    bodies.velocity[body] = bodies.velocity[body] + bodies.inverse_mass[body] * body_impulse
    bodies.angular_velocity[body] = bodies.angular_velocity[body] + inv_inertia @ wp.cross(
        point - bodies.position[body], body_impulse
    )


@wp.kernel(enable_backward=False)
def _select_rows_kernel(
    columns: ContactColumnContainer,
    cc: ContactContainer,
    particles: ParticleContainer,
    bodies: BodyContainer,
    num_bodies: wp.int32,
    dt: wp.float32,
    mass_ratio: wp.float32,
    candidate_contact: wp.array[wp.int32],
    candidate_column: wp.array[wp.int32],
    candidate_count: wp.array[wp.int32],
    candidate_state: wp.array[wp.int32],
    candidate_particles: wp.array[wp.vec3i],
    candidate_body: wp.array[wp.int32],
    particle_slot: wp.array[wp.int32],
    slot_particle: wp.array[wp.int32],
    slot_count: wp.array[wp.int32],
    body_slot_body: wp.array[wp.int32],
    body_count: wp.array[wp.int32],
    row_contact: wp.array[wp.int32],
    row_column: wp.array[wp.int32],
    row_body_slot: wp.array[wp.int32],
    row_count: wp.array[wp.int32],
):
    """Choose this substep's rows (one block).

    A column is owned when one of its rows can touch within the substep, its
    body outweighs the cloth contact point by :data:`MASS_RATIO`, and its
    rows, particles and body still fit; columns are taken in order. The
    other candidates go back to the colour sweep, with their warm start.
    """
    _block, lane = wp.tid()
    count = candidate_count[0]
    # Per candidate row: whether it can touch, and its free particles.
    for i in range(lane, count, wp.block_dim()):
        k = candidate_contact[i]
        nodes, body, side1 = _cloth_side_nodes(columns, candidate_column[i], num_bodies)
        bary = _row_bary(cc, k, side1)
        body_speed = wp.length(bodies.velocity[body])
        reach = body_speed
        free = wp.vec3i(-1, -1, -1)
        point_inv_mass = wp.float32(0.0)
        for c in range(3):
            p = nodes[c]
            if bary[c] != wp.float32(0.0) and p >= wp.int32(0):
                reach = wp.max(reach, body_speed + wp.length(particles.velocity[p]))
                inv_mass = particles.inverse_mass[p]
                if inv_mass > wp.float32(0.0):
                    free[c] = p
                    point_inv_mass += bary[c] * bary[c] * inv_mass
        near = wp.int32(0)
        heavy = point_inv_mass >= mass_ratio * bodies.inverse_mass[body]
        if heavy and cc_get_bias(cc, k) * dt <= wp.float32(2.0) * dt * reach + _NEAR_GAP:
            near = wp.int32(1)
        candidate_state[i] = near
        candidate_particles[i] = free
        candidate_body[i] = body
    for s in range(lane, slot_count[0], wp.block_dim()):
        particle_slot[slot_particle[s]] = wp.int32(-1)
    sync_block()
    if lane == 0:
        slots = wp.int32(0)
        rows = wp.int32(0)
        num_body_slots = wp.int32(0)
        i = wp.int32(0)
        while i < count:
            column = candidate_column[i]
            near = candidate_state[i]
            end = i + 1
            while end < count:
                if candidate_column[end] != column:
                    break
                near = wp.max(near, candidate_state[end])
                end += 1
            owned = wp.int32(0)
            body = candidate_body[i]
            body_slot = wp.int32(-1)
            for b in range(num_body_slots):
                if body_slot_body[b] == body:
                    body_slot = b
            if body_slot < wp.int32(0) and num_body_slots < body_slot_body.shape[0]:
                body_slot = num_body_slots
            if near != wp.int32(0) and body_slot >= wp.int32(0) and rows + (end - i) <= row_contact.shape[0]:
                added = wp.int32(0)
                for j in range(i, end):
                    free = candidate_particles[j]
                    for c in range(3):
                        if free[c] >= wp.int32(0):
                            if particle_slot[free[c]] < wp.int32(0):
                                added += 1
                if slots + added <= slot_particle.shape[0]:
                    owned = wp.int32(1)
                    if body_slot == num_body_slots:
                        body_slot_body[body_slot] = body
                        num_body_slots += 1
                    for j in range(i, end):
                        free = candidate_particles[j]
                        for c in range(3):
                            p = free[c]
                            if p >= wp.int32(0):
                                if particle_slot[p] < wp.int32(0):
                                    particle_slot[p] = slots
                                    slot_particle[slots] = p
                                    slots += 1
                        row_contact[rows] = candidate_contact[j]
                        row_column[rows] = column
                        row_body_slot[rows] = body_slot
                        rows += 1
            for j in range(i, end):
                candidate_state[j] = owned
            i = end
        slot_count[0] = slots
        body_count[0] = num_body_slots
        row_count[0] = rows
    sync_block()
    for i in range(lane, count, wp.block_dim()):
        if candidate_state[i] == wp.int32(0):
            columns.articulation_owner[candidate_column[i]] = wp.int32(-1)
    # Warm-start the released rows in order, as the prepare sweep would have.
    if lane == 0:
        for i in range(count):
            if candidate_state[i] == wp.int32(0):
                k = candidate_contact[i]
                cached = wp.abs(cc_get_normal_lambda(cc, k)) + wp.abs(cc_get_tangent1_lambda(cc, k))
                cached += wp.abs(cc_get_tangent2_lambda(cc, k))
                if cached != wp.float32(0.0):
                    nodes, body, side1 = _cloth_side_nodes(columns, candidate_column[i], num_bodies)
                    _apply_cached_impulse(cc, particles, bodies, k, nodes, body, side1, dt)


@wp.kernel(enable_backward=False)
def _prepare_rows_kernel(
    columns: ContactColumnContainer,
    cc: ContactContainer,
    particles: ParticleContainer,
    bodies: BodyContainer,
    num_bodies: wp.int32,
    dt: wp.float32,
    row_contact: wp.array[wp.int32],
    row_column: wp.array[wp.int32],
    row_count: wp.array[wp.int32],
    particle_slot: wp.array[wp.int32],
    row_nodes: wp.array[wp.vec3i],
    row_slots: wp.array[wp.vec3i],
    row_bary: wp.array[wp.vec3f],
    row_dir: wp.array2d[wp.vec3f],
    row_bias: wp.array[wp.vec3f],
    row_friction: wp.array[wp.vec2f],
    row_body: wp.array[wp.int32],
    row_sign: wp.array[wp.float32],
    row_lever: wp.array[wp.vec3f],
    row_fixed_velocity: wp.array[wp.vec3f],
    lam: wp.array[wp.float32],
):
    r = wp.tid()
    if r >= row_count[0]:
        return
    k = row_contact[r]
    column = row_column[r]
    nodes, body, side1 = _cloth_side_nodes(columns, column, num_bodies)
    bary = _row_bary(cc, k, side1)
    sign = wp.float32(-1.0)
    if side1:
        sign = wp.float32(1.0)
    n, t1 = cc_get_frame(cc, k)
    slots = wp.vec3i(-1, -1, -1)
    point = wp.vec3f(0.0)
    fixed = wp.vec3f(0.0)
    for c in range(3):
        p = nodes[c]
        if bary[c] != wp.float32(0.0) and p >= wp.int32(0):
            point += bary[c] * _particle_position(particles, p, dt)
            if particles.inverse_mass[p] > wp.float32(0.0):
                slots[c] = particle_slot[p]
            else:
                # Pinned and kinematic particles keep their velocity in the substep.
                fixed += bary[c] * particles.velocity[p]
    row_nodes[r] = nodes
    row_slots[r] = slots
    row_bary[r] = bary
    row_dir[r, 0] = n
    row_dir[r, 1] = t1
    row_dir[r, 2] = wp.cross(n, t1)
    row_bias[r] = wp.vec3f(cc_get_bias(cc, k), cc_get_bias_t1(cc, k), cc_get_bias_t2(cc, k))
    row_friction[r] = wp.vec2f(contact_get_friction(columns, column), contact_get_friction_dynamic(columns, column))
    row_body[r] = body
    row_sign[r] = sign
    row_lever[r] = point - bodies.position[body]
    row_fixed_velocity[r] = fixed
    lam[3 * r + 0] = cc_get_normal_lambda(cc, k)
    lam[3 * r + 1] = cc_get_tangent1_lambda(cc, k)
    lam[3 * r + 2] = cc_get_tangent2_lambda(cc, k)


@wp.kernel(enable_backward=False)
def _linearize_kernel(
    constraints: ConstraintContainer,
    particles: ParticleContainer,
    row_count: wp.array[wp.int32],
    triangle_cid0: wp.int32,
    triangles: wp.array[wp.vec3i],
    dt: wp.float32,
    tri_grad: wp.array2d[wp.vec3f],
    tri_stiffness: wp.array[wp.vec2f],
):
    t = wp.tid()
    if row_count[0] == wp.int32(0):
        return
    nodes = triangles[t]
    lin = cloth_triangle_linearize(
        constraints,
        triangle_cid0 + t,
        _particle_position(particles, nodes[0], dt),
        _particle_position(particles, nodes[1], dt),
        _particle_position(particles, nodes[2], dt),
    )
    tri_grad[t, 0] = lin.grad_lambda_a
    tri_grad[t, 1] = lin.grad_lambda_b
    tri_grad[t, 2] = lin.grad_lambda_c
    tri_grad[t, 3] = lin.grad_mu_a
    tri_grad[t, 4] = lin.grad_mu_b
    tri_grad[t, 5] = lin.grad_mu_c
    # alpha~^-1 = h^2 / alpha.
    tri_stiffness[t] = wp.vec2f(dt * dt / lin.alpha_lambda, dt * dt / lin.alpha_mu)


@wp.func
def _cw_div(a: wp.vec3f, b: wp.vec3f) -> wp.vec3f:
    return wp.vec3f(a[0] / b[0], a[1] / b[1], a[2] / b[2])


@wp.kernel(enable_backward=False)
def _region_seed_kernel(
    particle_slot: wp.array[wp.int32],
    rings: wp.int32,
    distance: wp.array[wp.int32],
):
    i = wp.tid()
    d = rings + 1
    if particle_slot[i] >= wp.int32(0):
        d = wp.int32(0)
    distance[i] = d


@wp.kernel(enable_backward=False)
def _region_grow_kernel(
    neighbor_start: wp.array[wp.int32],
    neighbors: wp.array[wp.int32],
    distance_in: wp.array[wp.int32],
    distance_out: wp.array[wp.int32],
):
    """One ring of a breadth-first search from the contacted particles."""
    i = wp.tid()
    d = distance_in[i]
    for e in range(neighbor_start[i], neighbor_start[i + 1]):
        d = wp.min(d, distance_in[neighbors[e]] + 1)
    distance_out[i] = d


@wp.kernel(enable_backward=False)
def _region_flags_kernel(
    triangles: wp.array[wp.vec3i],
    distance: wp.array[wp.int32],
    rings: wp.int32,
    tri_flag: wp.array[wp.int32],
):
    """A triangle responds when one of its corners lies within ``rings - 1`` rings."""
    t = wp.tid()
    nodes = triangles[t]
    d = wp.min(distance[nodes[0]], wp.min(distance[nodes[1]], distance[nodes[2]]))
    flag = wp.int32(0)
    if d < rings:
        flag = wp.int32(1)
    tri_flag[t] = flag


@wp.kernel(enable_backward=False)
def _region_particle_flags_kernel(distance: wp.array[wp.int32], rings: wp.int32, particle_flag: wp.array[wp.int32]):
    i = wp.tid()
    flag = wp.int32(0)
    if distance[i] <= rings:
        flag = wp.int32(1)
    particle_flag[i] = flag


@wp.kernel(enable_backward=False)
def _compact_kernel(flag: wp.array[wp.int32], items: wp.array[wp.int32], count: wp.array[wp.int32]):
    """Indices of the set flags in order (one block; no allocation, so it runs in graph conditionals)."""
    _block, lane = wp.tid()
    n = flag.shape[0]
    chunk = (n + wp.block_dim() - 1) // wp.block_dim()
    start = wp.min(lane * chunk, n)
    end = wp.min(start + chunk, n)
    local = wp.int32(0)
    for i in range(start, end):
        local += flag[i]
    counts = wp.tile(local)
    offset = wp.untile(wp.tile_scan_exclusive(counts))
    total = wp.tile_sum(counts)[0]
    for i in range(start, end):
        if flag[i] != wp.int32(0):
            items[offset] = i
            offset += 1
    if lane == 0:
        count[0] = total


@wp.kernel(enable_backward=False)
def _preconditioner_kernel(
    particles: ParticleContainer,
    row_count: wp.array[wp.int32],
    triangles: wp.array[wp.vec3i],
    tri_grad: wp.array2d[wp.vec3f],
    tri_stiffness: wp.array[wp.vec2f],
    tri_preconditioner: wp.array[wp.vec3f],
):
    """Inverse of each triangle's 2x2 block of ``J W J^T + alpha~``."""
    t = wp.tid()
    if row_count[0] == wp.int32(0):
        return
    nodes = triangles[t]
    s = tri_stiffness[t]
    a11 = wp.float32(1.0) / s[0]
    a12 = wp.float32(0.0)
    a22 = wp.float32(1.0) / s[1]
    for v in range(3):
        w = particles.inverse_mass[nodes[v]]
        g1 = tri_grad[t, v]
        g2 = tri_grad[t, 3 + v]
        a11 += w * wp.dot(g1, g1)
        a12 += w * wp.dot(g1, g2)
        a22 += w * wp.dot(g2, g2)
    inv_det = wp.float32(1.0) / (a11 * a22 - a12 * a12)
    tri_preconditioner[t] = wp.vec3f(a22 * inv_det, -a12 * inv_det, a11 * inv_det)


@wp.func
def _precondition(m: wp.vec3f, r: wp.vec2f) -> wp.vec2f:
    return wp.vec2f(m[0] * r[0] + m[1] * r[1], m[1] * r[0] + m[2] * r[1])


@wp.kernel(enable_backward=False)
def _response_columns_kernel(
    particles: ParticleContainer,
    slot_count: wp.array[wp.int32],
    slot_particle: wp.array[wp.int32],
    triangles: wp.array[wp.vec3i],
    particle_tri_start: wp.array[wp.int32],
    particle_tri: wp.array[wp.int32],
    tri_grad: wp.array2d[wp.vec3f],
    tri_stiffness: wp.array[wp.vec2f],
    tri_preconditioner: wp.array[wp.vec3f],
    tri_flag: wp.array[wp.int32],
    region_tris: wp.array[wp.int32],
    region_tri_count: wp.array[wp.int32],
    region_particles: wp.array[wp.int32],
    region_particle_count: wp.array[wp.int32],
    iterations: wp.int32,
    response: wp.array2d[wp.vec2f],
    residual: wp.array2d[wp.vec2f],
    direction: wp.array2d[wp.vec2f],
    product: wp.array2d[wp.vec2f],
    particle_scratch: wp.array2d[wp.vec3f],
):
    """Block-Jacobi-preconditioned CG on ``(J W J^T + alpha~) y = J W e``, one column per block.

    ``y`` is the triangle multipliers' response to a unit impulse on one
    contacted particle DOF; the particles' velocity response is
    ``W (e - J^T y)``.
    """
    column, lane = wp.tid()
    slot = column // 3
    if slot >= slot_count[0]:
        return
    component = column - 3 * slot
    source = slot_particle[slot]
    source_inv_mass = particles.inverse_mass[source]
    num_triangles = region_tri_count[0]
    num_particles = region_particle_count[0]
    rz_local = wp.float32(0.0)
    for item in range(lane, num_triangles, wp.block_dim()):
        t = region_tris[item]
        nodes = triangles[t]
        b = wp.vec2f(0.0)
        for v in range(3):
            if nodes[v] == source:
                b = source_inv_mass * wp.vec2f(tri_grad[t, v][component], tri_grad[t, 3 + v][component])
        response[column, t] = wp.vec2f(0.0)
        residual[column, t] = b
        z = _precondition(tri_preconditioner[t], b)
        direction[column, t] = z
        rz_local += wp.dot(b, z)
    rz = wp.tile_sum(wp.tile(rz_local))[0]
    for _it in range(iterations):
        if rz <= wp.float32(1.0e-30):
            break
        sync_block()
        # q = W J^T d
        for item in range(lane, num_particles, wp.block_dim()):
            i = region_particles[item]
            q = wp.vec3f(0.0)
            inv_mass = particles.inverse_mass[i]
            if inv_mass > wp.float32(0.0):
                for e in range(particle_tri_start[i], particle_tri_start[i + 1]):
                    entry = particle_tri[e]
                    t = entry // 3
                    if tri_flag[t] != wp.int32(0):
                        v = entry - 3 * t
                        d = direction[column, t]
                        q += d[0] * tri_grad[t, v] + d[1] * tri_grad[t, 3 + v]
                q = inv_mass * q
            particle_scratch[column, i] = q
        sync_block()
        dad_local = wp.float32(0.0)
        for item in range(lane, num_triangles, wp.block_dim()):
            t = region_tris[item]
            nodes = triangles[t]
            qa = particle_scratch[column, nodes[0]]
            qb = particle_scratch[column, nodes[1]]
            qc = particle_scratch[column, nodes[2]]
            s = tri_stiffness[t]
            d = direction[column, t]
            ad = wp.vec2f(
                wp.dot(tri_grad[t, 0], qa) + wp.dot(tri_grad[t, 1], qb) + wp.dot(tri_grad[t, 2], qc) + d[0] / s[0],
                wp.dot(tri_grad[t, 3], qa) + wp.dot(tri_grad[t, 4], qb) + wp.dot(tri_grad[t, 5], qc) + d[1] / s[1],
            )
            product[column, t] = ad
            dad_local += wp.dot(d, ad)
        dad = wp.tile_sum(wp.tile(dad_local))[0]
        if dad <= wp.float32(0.0):
            break
        alpha = rz / dad
        rz_new_local = wp.float32(0.0)
        for item in range(lane, num_triangles, wp.block_dim()):
            t = region_tris[item]
            response[column, t] = response[column, t] + alpha * direction[column, t]
            r = residual[column, t] - alpha * product[column, t]
            residual[column, t] = r
            z = _precondition(tri_preconditioner[t], r)
            product[column, t] = z
            rz_new_local += wp.dot(r, z)
        rz_new = wp.tile_sum(wp.tile(rz_new_local))[0]
        beta = rz_new / rz
        rz = rz_new
        for item in range(lane, num_triangles, wp.block_dim()):
            t = region_tris[item]
            direction[column, t] = product[column, t] + beta * direction[column, t]


@wp.kernel(enable_backward=False)
def _contact_mobility_kernel(
    particles: ParticleContainer,
    slot_count: wp.array[wp.int32],
    slot_particle: wp.array[wp.int32],
    particle_tri_start: wp.array[wp.int32],
    particle_tri: wp.array[wp.int32],
    tri_grad: wp.array2d[wp.vec3f],
    response: wp.array2d[wp.vec2f],
    tri_flag: wp.array[wp.int32],
    mobility: wp.array2d[wp.float32],
):
    """``mobility[j, i]``: velocity of contacted DOF ``i`` per unit impulse on DOF ``j``, ``W (e_j - J^T y_j)``."""
    j, i = wp.tid()
    n = 3 * slot_count[0]
    if i >= n or j >= n:
        return
    slot = i // 3
    component = i - 3 * slot
    p = slot_particle[slot]
    value = wp.float32(0.0)
    if i == j:
        value = wp.float32(1.0)
    for e in range(particle_tri_start[p], particle_tri_start[p + 1]):
        entry = particle_tri[e]
        t = entry // 3
        if tri_flag[t] != wp.int32(0):
            v = entry - 3 * t
            y = response[j, t]
            value -= y[0] * tri_grad[t, v][component] + y[1] * tri_grad[t, 3 + v][component]
    mobility[j, i] = particles.inverse_mass[p] * value


@wp.func
def _cloth_block(
    mobility: wp.array2d[wp.float32],
    slots_a: wp.vec3i,
    bary_a: wp.vec3f,
    dir_a: wp.vec3f,
    slots_b: wp.vec3i,
    bary_b: wp.vec3f,
    dir_b: wp.vec3f,
) -> wp.float32:
    g = wp.float32(0.0)
    for k in range(3):
        sa = slots_a[k]
        if sa >= wp.int32(0) and bary_a[k] != wp.float32(0.0):
            for l in range(3):
                sb = slots_b[l]
                if sb >= wp.int32(0) and bary_b[l] != wp.float32(0.0):
                    acc = wp.float32(0.0)
                    for p in range(3):
                        for q in range(3):
                            acc += dir_a[p] * mobility[3 * sb + q, 3 * sa + p] * dir_b[q]
                    g += bary_a[k] * bary_b[l] * acc
    return g


@wp.kernel(enable_backward=False)
def _row_blocks_kernel(
    bodies: BodyContainer,
    row_count: wp.array[wp.int32],
    row_slots: wp.array[wp.vec3i],
    row_bary: wp.array[wp.vec3f],
    row_dir: wp.array2d[wp.vec3f],
    row_body: wp.array[wp.int32],
    row_lever: wp.array[wp.vec3f],
    mobility: wp.array2d[wp.float32],
    row_block: wp.array2d[wp.float32],
):
    """Each row's 3x3 Delassus block (normal and tangents), upper triangle."""
    r = wp.tid()
    if r >= row_count[0]:
        return
    slots = row_slots[r]
    bary = row_bary[r]
    body = row_body[r]
    lever = row_lever[r]
    inv_mass = bodies.inverse_mass[body]
    inv_inertia = mat33_from_sym6(bodies.inverse_inertia_world[body])
    e = wp.int32(0)
    for a in range(3):
        for b in range(a, 3):
            dir_a = row_dir[r, a]
            dir_b = row_dir[r, b]
            g = _cloth_block(mobility, slots, bary, dir_a, slots, bary, dir_b)
            g += inv_mass * wp.dot(dir_a, dir_b) + wp.dot(wp.cross(lever, dir_a), inv_inertia @ wp.cross(lever, dir_b))
            row_block[r, e] = g
            e += 1


@wp.kernel(enable_backward=False)
def _solve_rows_kernel(
    mode: wp.int32,
    passes: wp.int32,
    idt: wp.float32,
    particles: ParticleContainer,
    bodies: BodyContainer,
    cc: ContactContainer,
    row_contact: wp.array[wp.int32],
    row_count: wp.array[wp.int32],
    row_slots: wp.array[wp.vec3i],
    row_bary: wp.array[wp.vec3f],
    row_dir: wp.array2d[wp.vec3f],
    row_bias: wp.array[wp.vec3f],
    row_friction: wp.array[wp.vec2f],
    row_body_slot: wp.array[wp.int32],
    row_sign: wp.array[wp.float32],
    row_lever: wp.array[wp.vec3f],
    row_fixed_velocity: wp.array[wp.vec3f],
    row_block: wp.array2d[wp.float32],
    lam: wp.array[wp.float32],
    slot_count: wp.array[wp.int32],
    slot_particle: wp.array[wp.int32],
    body_count: wp.array[wp.int32],
    body_slot_body: wp.array[wp.int32],
    mobility: wp.array2d[wp.float32],
    slot_impulse: wp.array[wp.vec3f],
):
    """Project the owned rows on the contact DOFs and apply the impulses to the bodies.

    The contact DOFs are the contacted particles' and the bodies' velocities.
    Each row reads them, projects its impulse, and updates them through the
    particles' response and the body's mobility.
    """
    _block, lane = wp.tid()
    n = row_count[0]
    if n == wp.int32(0):
        return
    num_slots = slot_count[0]
    particle_dofs = 3 * num_slots
    num_bodies = body_count[0]
    # Rows, contact DOF velocities and body mobilities into shared memory.
    for r in range(lane, n, wp.block_dim()):
        base = wp.static(_SH_ROW) + wp.static(_ROW_STRIDE) * r
        _sh_set_vec(base + wp.static(_R_DIR), row_dir[r, 0])
        _sh_set_vec(base + wp.static(_R_DIR) + 3, row_dir[r, 1])
        _sh_set_vec(base + wp.static(_R_DIR) + 6, row_dir[r, 2])
        _sh_set_vec(base + wp.static(_R_BIAS), row_bias[r])
        friction = row_friction[r]
        _sh_set(base + wp.static(_R_FRICTION), friction[0])
        _sh_set(base + wp.static(_R_FRICTION) + 1, friction[1])
        _sh_set(base + wp.static(_R_SIGN), row_sign[r])
        _sh_set(base + wp.static(_R_BODY), wp.float32(row_body_slot[r]))
        _sh_set_vec(base + wp.static(_R_LEVER), row_lever[r])
        slots = row_slots[r]
        _sh_set_vec(
            base + wp.static(_R_SLOT), wp.vec3f(wp.float32(slots[0]), wp.float32(slots[1]), wp.float32(slots[2]))
        )
        _sh_set_vec(base + wp.static(_R_BARY), row_bary[r])
        for e in range(6):
            _sh_set(base + wp.static(_R_G) + e, row_block[r, e])
        _sh_set_vec(base + wp.static(_R_FIXED), row_fixed_velocity[r])
        for e in range(3):
            if mode == _SOLVE_WARM_START:
                _sh_set(wp.static(_SH_DLAM) + 3 * r + e, lam[3 * r + e])
            else:
                _sh_set(wp.static(_SH_DLAM) + 3 * r + e, wp.float32(0.0))
    for s in range(lane, num_slots, wp.block_dim()):
        _sh_set_vec(wp.static(_SH_W) + 3 * s, _particle_velocity(particles, slot_particle[s], idt))
    for b in range(lane, num_bodies, wp.block_dim()):
        body = body_slot_body[b]
        w_base = wp.static(_SH_W) + particle_dofs + 6 * b
        _sh_set_vec(w_base, bodies.velocity[body])
        _sh_set_vec(w_base + 3, bodies.angular_velocity[body])
        s6 = bodies.inverse_inertia_world[body]
        m_base = wp.static(_SH_BODY) + 7 * b
        _sh_set(m_base, bodies.inverse_mass[body])
        for e in range(6):
            _sh_set(m_base + 1 + e, s6[e])
    sync_block()
    if mode != _SOLVE_WARM_START:
        _bias_rate, mass_coeff, impulse_coeff = cc_soft_coefficients(cc, idt)
        friction_gap_rate = idt * _FRICTION_GAP * cc.length_scale
        for _pass in range(passes):
            for r in range(n):
                base = wp.static(_SH_ROW) + wp.static(_ROW_STRIDE) * r
                if lane == 0:
                    d_n = wp.float32(0.0)
                    d_t1 = wp.float32(0.0)
                    d_t2 = wp.float32(0.0)
                    bias = _sh_vec(base + wp.static(_R_BIAS))
                    speculative = bias[0] > wp.float32(0.0)
                    if not (mode == _SOLVE_RELAX and speculative):
                        n_dir = _sh_vec(base + wp.static(_R_DIR))
                        t1_dir = _sh_vec(base + wp.static(_R_DIR) + 3)
                        t2_dir = _sh_vec(base + wp.static(_R_DIR) + 6)
                        sign = _sh(base + wp.static(_R_SIGN))
                        body_slot = wp.int32(_sh(base + wp.static(_R_BODY)))
                        lever = _sh_vec(base + wp.static(_R_LEVER))
                        slots_f = _sh_vec(base + wp.static(_R_SLOT))
                        bary = _sh_vec(base + wp.static(_R_BARY))
                        # Relative velocity of the cloth point to the body point.
                        v = _sh_vec(base + wp.static(_R_FIXED))
                        for c in range(3):
                            s = wp.int32(slots_f[c])
                            if s >= wp.int32(0):
                                v += bary[c] * _sh_vec(wp.static(_SH_W) + 3 * s)
                        w_base = wp.static(_SH_W) + particle_dofs + 6 * body_slot
                        v -= _sh_vec(w_base) + wp.cross(_sh_vec(w_base + 3), lever)
                        jv_n = sign * wp.dot(v, n_dir)
                        jv_t1 = sign * wp.dot(v, t1_dir)
                        jv_t2 = sign * wp.dot(v, t2_dir)
                        mc = mass_coeff
                        ic = impulse_coeff
                        b_n = bias[0]
                        b_t1 = bias[1]
                        b_t2 = bias[2]
                        if mode == _SOLVE_RELAX or speculative:
                            mc = wp.float32(1.0)
                            ic = wp.float32(0.0)
                        if mode == _SOLVE_RELAX:
                            b_n = wp.float32(0.0)
                            b_t1 = wp.float32(0.0)
                            b_t2 = wp.float32(0.0)
                        g00 = _sh(base + wp.static(_R_G))
                        g01 = _sh(base + wp.static(_R_G) + 1)
                        g02 = _sh(base + wp.static(_R_G) + 2)
                        g11 = _sh(base + wp.static(_R_G) + 3)
                        g12 = _sh(base + wp.static(_R_G) + 4)
                        g22 = _sh(base + wp.static(_R_G) + 5)
                        dl = wp.static(_SH_DLAM) + 3 * r
                        lam_n = lam[3 * r] + _sh(dl)
                        d_n = -(mc * (jv_n + b_n)) / g00 - ic * lam_n
                        d_n = wp.max(lam_n + d_n, wp.float32(0.0)) - lam_n
                        lam_n += d_n
                        friction = wp.vec2f(_sh(base + wp.static(_R_FRICTION)), _sh(base + wp.static(_R_FRICTION) + 1))
                        if speculative and bias[0] > friction_gap_rate:
                            friction = wp.vec2f(0.0)
                        lam_t1 = lam[3 * r + 1] + _sh(dl + 1)
                        lam_t2 = lam[3 * r + 2] + _sh(dl + 2)
                        jv_t1 += g01 * d_n
                        jv_t2 += g02 * d_n
                        # Coupled 2x2 tangent solve, softened like the normal row.
                        det = g11 * g22 - g12 * g12
                        rhs1 = -(mc * (jv_t1 + b_t1))
                        rhs2 = -(mc * (jv_t2 + b_t2))
                        raw1 = rhs1 / g11
                        raw2 = rhs2 / g22
                        if det > wp.float32(1.0e-6) * g11 * g22:
                            raw1 = (g22 * rhs1 - g12 * rhs2) / det
                            raw2 = (g11 * rhs2 - g12 * rhs1) / det
                        new_t1 = lam_t1 + raw1 - ic * lam_t1
                        new_t2 = lam_t2 + raw2 - ic * lam_t2
                        norm = wp.sqrt(new_t1 * new_t1 + new_t2 * new_t2)
                        if norm > friction[0] * lam_n:
                            scale = friction[1] * lam_n / wp.max(norm, wp.float32(1.0e-30))
                            new_t1 *= scale
                            new_t2 *= scale
                        d_t1 = new_t1 - lam_t1
                        d_t2 = new_t2 - lam_t2
                        _sh_add(dl, d_n)
                        _sh_add(dl + 1, d_t1)
                        _sh_add(dl + 2, d_t2)
                        impulse = d_n * n_dir + d_t1 * t1_dir + d_t2 * t2_dir
                        # The body's share; the particles' follows below.
                        body_impulse = -sign * impulse
                        m_base = wp.static(_SH_BODY) + 7 * body_slot
                        inv_inertia = mat33_from_sym6(
                            wp.vector(
                                _sh(m_base + 1),
                                _sh(m_base + 2),
                                _sh(m_base + 3),
                                _sh(m_base + 4),
                                _sh(m_base + 5),
                                _sh(m_base + 6),
                                dtype=wp.float32,
                            )
                        )
                        _sh_add_vec(w_base, _sh(m_base) * body_impulse)
                        _sh_add_vec(w_base + 3, inv_inertia @ wp.cross(lever, body_impulse))
                        _sh_set_vec(wp.static(_SH_STEP), sign * impulse)
                    else:
                        _sh_set_vec(wp.static(_SH_STEP), wp.vec3f(0.0))
                sync_block()
                impulse = _sh_vec(wp.static(_SH_STEP))
                if wp.length_sq(impulse) > wp.float32(0.0):
                    slots_f = _sh_vec(base + wp.static(_R_SLOT))
                    bary = _sh_vec(base + wp.static(_R_BARY))
                    for e in range(lane, particle_dofs, wp.block_dim()):
                        dw = wp.float32(0.0)
                        for c in range(3):
                            s = wp.int32(slots_f[c])
                            if s >= wp.int32(0):
                                p_imp = bary[c] * impulse
                                dw += (
                                    mobility[3 * s + 0, e] * p_imp[0]
                                    + mobility[3 * s + 1, e] * p_imp[1]
                                    + mobility[3 * s + 2, e] * p_imp[2]
                                )
                        _sh_add(wp.static(_SH_W) + e, dw)
                sync_block()
    # Impulses on the contacted particles, gathered per particle for a fixed order.
    for s in range(lane, num_slots, wp.block_dim()):
        impulse = wp.vec3f(0.0)
        for r in range(n):
            base = wp.static(_SH_ROW) + wp.static(_ROW_STRIDE) * r
            slots_f = _sh_vec(base + wp.static(_R_SLOT))
            for c in range(3):
                if wp.int32(slots_f[c]) == s:
                    dl = wp.static(_SH_DLAM) + 3 * r
                    d = (
                        _sh(dl) * _sh_vec(base + wp.static(_R_DIR))
                        + _sh(dl + 1) * _sh_vec(base + wp.static(_R_DIR) + 3)
                        + _sh(dl + 2) * _sh_vec(base + wp.static(_R_DIR) + 6)
                    )
                    impulse += _sh(base + wp.static(_R_SIGN)) * _sh(base + wp.static(_R_BARY) + c) * d
        slot_impulse[s] = impulse
    # Body impulses, one lane per body, summed in row order.
    for b in range(lane, num_bodies, wp.block_dim()):
        linear = wp.vec3f(0.0)
        angular = wp.vec3f(0.0)
        for r in range(n):
            base = wp.static(_SH_ROW) + wp.static(_ROW_STRIDE) * r
            if wp.int32(_sh(base + wp.static(_R_BODY))) == b:
                dl = wp.static(_SH_DLAM) + 3 * r
                d = (
                    _sh(dl) * _sh_vec(base + wp.static(_R_DIR))
                    + _sh(dl + 1) * _sh_vec(base + wp.static(_R_DIR) + 3)
                    + _sh(dl + 2) * _sh_vec(base + wp.static(_R_DIR) + 6)
                )
                impulse = -_sh(base + wp.static(_R_SIGN)) * d
                linear += impulse
                angular += wp.cross(_sh_vec(base + wp.static(_R_LEVER)), impulse)
        body = body_slot_body[b]
        inv_inertia = mat33_from_sym6(bodies.inverse_inertia_world[body])
        bodies.velocity[body] = bodies.velocity[body] + bodies.inverse_mass[body] * linear
        bodies.angular_velocity[body] = bodies.angular_velocity[body] + inv_inertia @ angular
    for r in range(lane, n, wp.block_dim()):
        if mode != _SOLVE_WARM_START:
            for e in range(3):
                lam[3 * r + e] = lam[3 * r + e] + _sh(wp.static(_SH_DLAM) + 3 * r + e)
        k = row_contact[r]
        cc_set_normal_lambda(cc, k, lam[3 * r + 0])
        cc_set_tangent1_lambda(cc, k, lam[3 * r + 1])
        cc_set_tangent2_lambda(cc, k, lam[3 * r + 2])


@wp.kernel(enable_backward=False)
def _response_multiplier_kernel(
    constraints: ConstraintContainer,
    row_count: wp.array[wp.int32],
    triangle_cid0: wp.int32,
    dt: wp.float32,
    slot_count: wp.array[wp.int32],
    slot_impulse: wp.array[wp.vec3f],
    response: wp.array2d[wp.vec2f],
    region_tris: wp.array[wp.int32],
    region_tri_count: wp.array[wp.int32],
    tri_multiplier_change: wp.array[wp.vec2f],
):
    """Each responding triangle's multiplier change, ``d_lambda = -h y p``."""
    item = wp.tid()
    if item >= region_tri_count[0]:
        return
    t = region_tris[item]
    d_lambda = wp.vec2f(0.0)
    for s in range(slot_count[0]):
        impulse = slot_impulse[s]
        d_lambda -= impulse[0] * response[3 * s + 0, t] + impulse[1] * response[3 * s + 1, t]
        d_lambda -= impulse[2] * response[3 * s + 2, t]
    d_lambda = dt * d_lambda
    tri_multiplier_change[t] = d_lambda
    cloth_triangle_add_multipliers(constraints, triangle_cid0 + t, d_lambda)


@wp.kernel(enable_backward=False)
def _response_position_kernel(
    particles: ParticleContainer,
    row_count: wp.array[wp.int32],
    dt: wp.float32,
    particle_slot: wp.array[wp.int32],
    slot_impulse: wp.array[wp.vec3f],
    particle_tri_start: wp.array[wp.int32],
    particle_tri: wp.array[wp.int32],
    tri_grad: wp.array2d[wp.vec3f],
    tri_flag: wp.array[wp.int32],
    region_particles: wp.array[wp.int32],
    region_particle_count: wp.array[wp.int32],
    tri_multiplier_change: wp.array[wp.vec2f],
):
    """Move each particle by ``W (h p + J^T d_lambda)``."""
    item = wp.tid()
    if item >= region_particle_count[0]:
        return
    i = region_particles[item]
    inv_mass = particles.inverse_mass[i]
    if inv_mass == wp.float32(0.0):
        return
    mode = particles.access_mode[i]
    if mode == ACCESS_MODE_STATIC:
        return
    force = wp.vec3f(0.0)
    slot = particle_slot[i]
    if slot >= wp.int32(0):
        force = dt * slot_impulse[slot]
    for e in range(particle_tri_start[i], particle_tri_start[i + 1]):
        entry = particle_tri[e]
        t = entry // 3
        if tri_flag[t] != wp.int32(0):
            v = entry - 3 * t
            d_lambda = tri_multiplier_change[t]
            force += d_lambda[0] * tri_grad[t, v] + d_lambda[1] * tri_grad[t, 3 + v]
    dx = inv_mass * force
    if mode == ACCESS_MODE_POSITION_LEVEL:
        particles.position[i] = particles.position[i] + dx
    else:
        particles.velocity[i] = particles.velocity[i] + dx / dt


class ClothContactResponse:
    """Owns cloth-rigid contact columns and solves them through the cloth's response.

    Args:
        world: The :class:`PhoenXWorld` whose cloth triangles and contacts are solved.
        triangles: Triangle particle indices ``[num_triangles, 3]`` in the world's
            triangle row order.
    """

    def __init__(self, world, triangles: np.ndarray):
        device = world.device
        self.device = device
        self.world = world
        triangles = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
        num_particles = int(world.num_particles)
        num_triangles = int(triangles.shape[0])
        self.num_particles = num_particles
        self.num_triangles = num_triangles
        self.triangle_cid0 = int(world.num_joints)
        self.triangles = wp.array(triangles, dtype=wp.vec3i, device=device)
        # Particle -> (triangle, corner) incidence, sorted by particle.
        entries = np.arange(3 * num_triangles, dtype=np.int32)
        owners = triangles.reshape(-1)
        order = np.argsort(owners, kind="stable")
        counts = np.bincount(owners, minlength=num_particles)
        start = np.zeros(num_particles + 1, dtype=np.int32)
        start[1:] = np.cumsum(counts)
        self.particle_tri_start = wp.array(start, dtype=wp.int32, device=device)
        self.particle_tri = wp.array(entries[order], dtype=wp.int32, device=device)
        # Particle neighbours through triangle edges, for the response region.
        edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
        edges = np.unique(np.concatenate([edges, edges[:, ::-1]]), axis=0)
        neighbor_start = np.zeros(num_particles + 1, dtype=np.int32)
        neighbor_start[1:] = np.cumsum(np.bincount(edges[:, 0], minlength=num_particles))
        self.neighbor_start = wp.array(neighbor_start, dtype=wp.int32, device=device)
        self.neighbors = wp.array(edges[:, 1].astype(np.int32), dtype=wp.int32, device=device)
        self.region_rings = REGION_RINGS
        self.mass_ratio = MASS_RATIO
        self.distance = wp.zeros(num_particles, dtype=wp.int32, device=device)
        self._distance_next = wp.zeros(num_particles, dtype=wp.int32, device=device)
        self.tri_flag = wp.zeros(num_triangles, dtype=wp.int32, device=device)
        self._particle_flag = wp.zeros(num_particles, dtype=wp.int32, device=device)
        self.region_tris = wp.zeros(num_triangles, dtype=wp.int32, device=device)
        self.region_tri_count = wp.zeros(1, dtype=wp.int32, device=device)
        self.region_particles = wp.zeros(num_particles, dtype=wp.int32, device=device)
        self.region_particle_count = wp.zeros(1, dtype=wp.int32, device=device)

        columns = int(world.max_contact_columns)
        self.column_rows = wp.zeros(max(1, columns), dtype=wp.int32, device=device)
        self.column_offset = wp.zeros(max(1, columns), dtype=wp.int32, device=device)
        self.candidate_contact = wp.zeros(_MAX_CANDIDATES, dtype=wp.int32, device=device)
        self.candidate_column = wp.zeros(_MAX_CANDIDATES, dtype=wp.int32, device=device)
        self.candidate_count = wp.zeros(1, dtype=wp.int32, device=device)
        self._candidate_state = wp.zeros(_MAX_CANDIDATES, dtype=wp.int32, device=device)
        self._candidate_particles = wp.zeros(_MAX_CANDIDATES, dtype=wp.vec3i, device=device)
        self._candidate_body = wp.zeros(_MAX_CANDIDATES, dtype=wp.int32, device=device)
        self.particle_slot = wp.full(num_particles, -1, dtype=wp.int32, device=device)
        self.slot_particle = wp.zeros(MAX_PARTICLES, dtype=wp.int32, device=device)
        self.slot_count = wp.zeros(1, dtype=wp.int32, device=device)
        self.body_slot_body = wp.zeros(MAX_BODIES, dtype=wp.int32, device=device)
        self.body_count = wp.zeros(1, dtype=wp.int32, device=device)
        self.row_contact = wp.zeros(MAX_ROWS, dtype=wp.int32, device=device)
        self.row_column = wp.zeros(MAX_ROWS, dtype=wp.int32, device=device)
        self.row_body_slot = wp.zeros(MAX_ROWS, dtype=wp.int32, device=device)
        self.row_count = wp.zeros(1, dtype=wp.int32, device=device)

        self.row_nodes = wp.zeros(MAX_ROWS, dtype=wp.vec3i, device=device)
        self.row_slots = wp.zeros(MAX_ROWS, dtype=wp.vec3i, device=device)
        self.row_bary = wp.zeros(MAX_ROWS, dtype=wp.vec3f, device=device)
        self.row_dir = wp.zeros((MAX_ROWS, 3), dtype=wp.vec3f, device=device)
        self.row_bias = wp.zeros(MAX_ROWS, dtype=wp.vec3f, device=device)
        self.row_friction = wp.zeros(MAX_ROWS, dtype=wp.vec2f, device=device)
        self.row_body = wp.zeros(MAX_ROWS, dtype=wp.int32, device=device)
        self.row_sign = wp.zeros(MAX_ROWS, dtype=wp.float32, device=device)
        self.row_lever = wp.zeros(MAX_ROWS, dtype=wp.vec3f, device=device)
        self.row_fixed_velocity = wp.zeros(MAX_ROWS, dtype=wp.vec3f, device=device)
        self.row_block = wp.zeros((MAX_ROWS, 6), dtype=wp.float32, device=device)
        self.lam = wp.zeros(3 * MAX_ROWS, dtype=wp.float32, device=device)
        self.mobility = wp.zeros((_PARTICLE_DOFS, _PARTICLE_DOFS), dtype=wp.float32, device=device)
        self.slot_impulse = wp.zeros(MAX_PARTICLES, dtype=wp.vec3f, device=device)

        self.tri_grad = wp.zeros((num_triangles, 6), dtype=wp.vec3f, device=device)
        self.tri_stiffness = wp.zeros(num_triangles, dtype=wp.vec2f, device=device)
        self.tri_multiplier_change = wp.zeros(num_triangles, dtype=wp.vec2f, device=device)
        self.tri_preconditioner = wp.zeros(num_triangles, dtype=wp.vec3f, device=device)
        # Multiplier response of every triangle per unit impulse on each contacted DOF.
        shape = (_PARTICLE_DOFS, num_triangles)
        self.response = wp.zeros(shape, dtype=wp.vec2f, device=device)
        self._residual = wp.zeros(shape, dtype=wp.vec2f, device=device)
        self._direction = wp.zeros(shape, dtype=wp.vec2f, device=device)
        self._product = wp.zeros(shape, dtype=wp.vec2f, device=device)
        self._particle_scratch = wp.zeros((_PARTICLE_DOFS, num_particles), dtype=wp.vec3f, device=device)
        self.cg_iterations = CG_ITERATIONS
        self.gs_passes = GS_PASSES

    # ------------------------------------------------------------------
    # Per step: candidates.
    # ------------------------------------------------------------------

    def select(self) -> None:
        """Collect the cloth-rigid contact columns of the freshly ingested contacts."""
        w = self.world
        columns = int(w.max_contact_columns)
        if columns == 0:
            return
        wp.launch(
            _mark_columns_kernel,
            dim=columns,
            inputs=[
                w._contact_cols,
                w._ingest_scratch.num_contact_columns,
                w.bodies,
                w._active_contact_views(),
                wp.int32(w.num_bodies),
            ],
            outputs=[self.column_rows],
            device=self.device,
        )
        wp.utils.array_scan(self.column_rows, self.column_offset, inclusive=False)
        self.candidate_count.zero_()
        wp.launch(
            _emit_candidates_kernel,
            dim=columns,
            inputs=[w._contact_cols, self.column_rows, self.column_offset],
            outputs=[self.candidate_contact, self.candidate_column, self.candidate_count],
            device=self.device,
        )

    # ------------------------------------------------------------------
    # Per substep: response.
    # ------------------------------------------------------------------

    def begin_substep(self) -> None:
        """Keep every candidate column out of the prepare sweep's warm start."""
        wp.launch(
            _own_candidates_kernel,
            dim=_MAX_CANDIDATES,
            inputs=[self.world._contact_cols, self.candidate_column, self.candidate_count],
            device=self.device,
        )

    def prepare(self, idt: float) -> None:
        """Choose the rows, build the response and warm-start the owned rows.

        Runs after the prepare sweep, which prepared the rows' geometry.
        """
        w = self.world
        dt = wp.float32(1.0 / float(idt))
        wp.launch_tiled(
            _select_rows_kernel,
            dim=[1],
            inputs=[
                w._contact_cols,
                w._contact_container,
                w.particles,
                w.bodies,
                wp.int32(w.num_bodies),
                dt,
                wp.float32(self.mass_ratio),
                self.candidate_contact,
                self.candidate_column,
                self.candidate_count,
                self._candidate_state,
                self._candidate_particles,
                self._candidate_body,
            ],
            outputs=[
                self.particle_slot,
                self.slot_particle,
                self.slot_count,
                self.body_slot_body,
                self.body_count,
                self.row_contact,
                self.row_column,
                self.row_body_slot,
                self.row_count,
            ],
            block_dim=_BLOCK_DIM,
            device=self.device,
        )
        wp.capture_if(self.row_count, on_true=self._prepare_owned, idt=float(idt))

    def _prepare_owned(self, idt: float) -> None:
        w = self.world
        dt = wp.float32(1.0 / float(idt))
        wp.launch(
            _prepare_rows_kernel,
            dim=MAX_ROWS,
            inputs=[
                w._contact_cols,
                w._contact_container,
                w.particles,
                w.bodies,
                wp.int32(w.num_bodies),
                dt,
                self.row_contact,
                self.row_column,
                self.row_count,
                self.particle_slot,
            ],
            outputs=[
                self.row_nodes,
                self.row_slots,
                self.row_bary,
                self.row_dir,
                self.row_bias,
                self.row_friction,
                self.row_body,
                self.row_sign,
                self.row_lever,
                self.row_fixed_velocity,
                self.lam,
            ],
            device=self.device,
        )
        wp.launch(
            _linearize_kernel,
            dim=self.num_triangles,
            inputs=[w.constraints, w.particles, self.row_count, wp.int32(self.triangle_cid0), self.triangles, dt],
            outputs=[self.tri_grad, self.tri_stiffness],
            device=self.device,
        )
        self._build_region()
        wp.launch(
            _preconditioner_kernel,
            dim=self.num_triangles,
            inputs=[w.particles, self.row_count, self.triangles, self.tri_grad, self.tri_stiffness],
            outputs=[self.tri_preconditioner],
            device=self.device,
        )
        wp.launch_tiled(
            _response_columns_kernel,
            dim=[_PARTICLE_DOFS],
            inputs=[
                w.particles,
                self.slot_count,
                self.slot_particle,
                self.triangles,
                self.particle_tri_start,
                self.particle_tri,
                self.tri_grad,
                self.tri_stiffness,
                self.tri_preconditioner,
                self.tri_flag,
                self.region_tris,
                self.region_tri_count,
                self.region_particles,
                self.region_particle_count,
                wp.int32(self.cg_iterations),
            ],
            outputs=[self.response, self._residual, self._direction, self._product, self._particle_scratch],
            block_dim=_BLOCK_DIM,
            device=self.device,
        )
        wp.launch(
            _contact_mobility_kernel,
            dim=(_PARTICLE_DOFS, _PARTICLE_DOFS),
            inputs=[
                w.particles,
                self.slot_count,
                self.slot_particle,
                self.particle_tri_start,
                self.particle_tri,
                self.tri_grad,
                self.response,
                self.tri_flag,
            ],
            outputs=[self.mobility],
            device=self.device,
        )
        wp.launch(
            _row_blocks_kernel,
            dim=MAX_ROWS,
            inputs=[
                w.bodies,
                self.row_count,
                self.row_slots,
                self.row_bary,
                self.row_dir,
                self.row_body,
                self.row_lever,
                self.mobility,
            ],
            outputs=[self.row_block],
            device=self.device,
        )
        self._solve(idt, int(_SOLVE_WARM_START))

    def _build_region(self) -> None:
        """Ring distances from the contacted particles and the triangles that respond."""
        rings = wp.int32(self.region_rings)
        wp.launch(
            _region_seed_kernel,
            dim=self.num_particles,
            inputs=[self.particle_slot, rings],
            outputs=[self.distance],
            device=self.device,
        )
        # An even number of passes leaves the result in ``self.distance``.
        passes = self.region_rings + (self.region_rings & 1)
        source, target = self.distance, self._distance_next
        for _ in range(passes):
            wp.launch(
                _region_grow_kernel,
                dim=self.num_particles,
                inputs=[self.neighbor_start, self.neighbors, source],
                outputs=[target],
                device=self.device,
            )
            source, target = target, source
        wp.launch(
            _region_flags_kernel,
            dim=self.num_triangles,
            inputs=[self.triangles, self.distance, rings],
            outputs=[self.tri_flag],
            device=self.device,
        )
        wp.launch(
            _region_particle_flags_kernel,
            dim=self.num_particles,
            inputs=[self.distance, rings],
            outputs=[self._particle_flag],
            device=self.device,
        )
        wp.launch_tiled(
            _compact_kernel,
            dim=[1],
            inputs=[self.tri_flag],
            outputs=[self.region_tris, self.region_tri_count],
            block_dim=256,
            device=self.device,
        )
        wp.launch_tiled(
            _compact_kernel,
            dim=[1],
            inputs=[self._particle_flag],
            outputs=[self.region_particles, self.region_particle_count],
            block_dim=256,
            device=self.device,
        )

    def iterate(self, idt: float, *, relax: bool = False) -> None:
        """One projected pass over the owned rows, applied through the response."""
        mode = int(_SOLVE_RELAX) if relax else int(_SOLVE_ITERATE)
        wp.capture_if(self.row_count, on_true=self._solve, idt=float(idt), mode=mode)

    def _solve(self, idt: float, mode: int) -> None:
        w = self.world
        dt = 1.0 / float(idt)
        wp.launch_tiled(
            _solve_rows_kernel,
            dim=[1],
            inputs=[
                wp.int32(mode),
                wp.int32(self.gs_passes),
                wp.float32(idt),
                w.particles,
                w.bodies,
                w._contact_container,
                self.row_contact,
                self.row_count,
                self.row_slots,
                self.row_bary,
                self.row_dir,
                self.row_bias,
                self.row_friction,
                self.row_body_slot,
                self.row_sign,
                self.row_lever,
                self.row_fixed_velocity,
                self.row_block,
                self.lam,
                self.slot_count,
                self.slot_particle,
                self.body_count,
                self.body_slot_body,
                self.mobility,
            ],
            outputs=[self.slot_impulse],
            block_dim=_BLOCK_DIM,
            device=self.device,
        )
        wp.launch(
            _response_multiplier_kernel,
            dim=self.num_triangles,
            inputs=[
                w.constraints,
                self.row_count,
                wp.int32(self.triangle_cid0),
                wp.float32(dt),
                self.slot_count,
                self.slot_impulse,
                self.response,
                self.region_tris,
                self.region_tri_count,
            ],
            outputs=[self.tri_multiplier_change],
            device=self.device,
        )
        wp.launch(
            _response_position_kernel,
            dim=self.num_particles,
            inputs=[
                w.particles,
                self.row_count,
                wp.float32(dt),
                self.particle_slot,
                self.slot_impulse,
                self.particle_tri_start,
                self.particle_tri,
                self.tri_grad,
                self.tri_flag,
                self.region_particles,
                self.region_particle_count,
                self.tri_multiplier_change,
            ],
            device=self.device,
        )
