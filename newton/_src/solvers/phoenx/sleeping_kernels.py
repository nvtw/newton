# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sleeping-pipeline kernels for the PhoenX solver.

The pipeline keeps a persistent ``BodyContainer.island_root`` per body
(``-1`` = awake; any non-negative value is the lowest body id in the
island at the moment of sleep). Each step:

1. AABB fanin per body (for the angular score term).
2. Self-wake: sleeping bodies whose own predicted score is high (host-
   side velocity or force injection) flag their root for wake.
3. Apply wake flags.
4. Detect *active* sleeping islands -- any sleeping body sharing a
   constraint with an awake dynamic body marks its island as active.
5. Inject chain edges ``(b, root)`` for every body in an active
   island. These artificial edges pull the entire sleeping island back
   into the live union-find, so the awake body bridging it gets merged
   with every member. Inactive sleeping islands stay filtered out --
   they cost nothing in the live build.
6. Copy ``_elements`` to the 2D union-find buffer, dropping inactive
   sleeping bodies to ``-1`` and keeping active sleeping bodies (so the
   chain edges land correctly).
7. Union-find build (regular elements + chain edges).
8. Per-compact-island lowest body id, used to stamp new sleepers.
9. Per-island max velocity score; mark sleeping islands.
10. Propagate: a sleeping body in an awake compact island (i.e. the
    external bridge lifted the score) clears ``island_root`` -- whole
    island wakes atomically. An awake body whose island has been below
    threshold for ``sleeping_frames_required`` consecutive frames stamps
    ``island_root`` with the compact island's lowest body id.
11. Collapse ``_elements``: rewrite sleeping body slots to ``-1`` so
    the partitioner drops them from the solve.

External pre-collide wake (``PhoenXWorld.wake_on_external_input``) uses
the same fan + apply pattern but runs before ``model.collide`` so the
broad phase keeps the supporting contacts on the wake frame.

This module is intentionally separate from
:mod:`newton._src.solvers.phoenx.islands.island_builder` (the
``UnionFindIslandBuilder`` primitive) -- the builder stays generic;
all sleep-aware orchestration lives here.
"""

import warp as wp

from newton._src.geometry.flags import MeshProperties
from newton._src.solvers.phoenx.body import (
    MOTION_ARTICULATED,
    MOTION_DYNAMIC,
    MOTION_KINEMATIC,
    MOTION_STATIC,
    BodyContainer,
    mat33_from_sym6,
    sym6_from_mat33,
)
from newton._src.solvers.phoenx.constraints.constraint_contact import (
    ContactColumnContainer,
    ContactViews,
    contact_get_body1,
    contact_get_body2,
)
from newton._src.solvers.phoenx.constraints.contact_container import (
    ContactContainer,
    cc_set_normal_lambda,
    cc_set_tangent1_lambda,
    cc_set_tangent2_lambda,
)
from newton._src.solvers.phoenx.graph_coloring.graph_coloring_common import (
    MAX_BODIES,
    ElementInteractionData,
)
from newton._src.solvers.phoenx.islands.island_builder import MAX_BODIES_PER_INTERACTION

__all__ = [
    "_phoenx_activity_wake_kernel",
    "_phoenx_apply_island_wake_kernel",
    "_phoenx_apply_wake_flag_kernel",
    "_phoenx_begin_sleeping_pass_kernel",
    "_phoenx_clear_quiet_contact_warmstart_kernel",
    "_phoenx_collapse_sleeping_elements_kernel",
    "_phoenx_contact_motion_wake_kernel",
    "_phoenx_copy_elements_to_int2d_kernel",
    "_phoenx_detect_active_islands_kernel",
    "_phoenx_finalize_body_aabb_diagonal_kernel",
    "_phoenx_freeze_sleepers_kernel",
    "_phoenx_inject_chain_edges_kernel",
    "_phoenx_island_max_velocity_kernel",
    "_phoenx_island_root_and_activity_kernel",
    "_phoenx_joint_activity_kernel",
    "_phoenx_kinematic_contact_wake_kernel",
    "_phoenx_propagate_sleep_to_bodies_kernel",
    "_phoenx_seed_uf_num_interactions_kernel",
    "_phoenx_self_wake_fanin_kernel",
    "_phoenx_shape_aabb_fanin_kernel",
    "_phoenx_surface_activity_kernel",
    "_phoenx_thaw_sleepers_kernel",
]


_AABB_INIT_LARGE = wp.constant(wp.float32(1.0e30))


_SURFACE_VELOCITY = wp.constant(wp.int32(int(MeshProperties.SURFACE_VELOCITY)))


@wp.func
def _body_needs_cold_contact_start(bodies: BodyContainer, body: wp.int32) -> wp.bool:
    if body < 0 or body >= bodies.motion_type.shape[0]:
        return False
    if bodies.motion_type[body] != MOTION_DYNAMIC or bodies.inverse_mass[body] == 0.0:
        return False
    return bodies.island_root[body] >= 0


@wp.func
def _body_awake_dynamic(bodies: BodyContainer, body: wp.int32) -> wp.bool:
    if body < 0 or body >= bodies.motion_type.shape[0]:
        return False
    if bodies.motion_type[body] != MOTION_DYNAMIC or bodies.inverse_mass[body] == 0.0:
        return False
    return bodies.island_root[body] < 0


@wp.func
def _contact_needs_cold_start(bodies: BodyContainer, body0: wp.int32, body1: wp.int32, per_body: wp.int32) -> wp.bool:
    """Whether a contact touching a sleeper restarts cold.

    Island sleeping clears every such contact. Per-body sleeping keeps the
    impulses of contacts with an awake body: they are solved every step, so
    their impulses stay current.
    """
    if not (_body_needs_cold_contact_start(bodies, body0) or _body_needs_cold_contact_start(bodies, body1)):
        return False
    if per_body != wp.int32(0):
        return not (_body_awake_dynamic(bodies, body0) or _body_awake_dynamic(bodies, body1))
    return True


@wp.kernel(enable_backward=False)
def _phoenx_clear_quiet_contact_warmstart_kernel(
    bodies: BodyContainer,
    contacts: ContactViews,
    cc: ContactContainer,
    columns: ContactColumnContainer,
    num_columns: wp.array[wp.int32],
    patch_enabled: wp.int32,
    per_body: wp.int32,
):
    """Clear dormant impulses after sleep classification, retaining friction anchors.

    Awake contacts retain matched impulses throughout their quiet dwell: removing
    their load-bearing warm starts can excite motion before they reach sleep.
    Dormant rows are cleared even when solving skips them, so waking cannot
    resurrect a cached pre-sleep impulse.
    """
    index = wp.tid()
    if index < contacts.rigid_contact_count[0] and index < cc.impulses.shape[1]:
        body0 = contacts.shape_body[contacts.rigid_contact_shape0[index]]
        body1 = contacts.shape_body[contacts.rigid_contact_shape1[index]]
        if _contact_needs_cold_start(bodies, body0, body1, per_body):
            cc_set_normal_lambda(cc, index, 0.0)
            cc_set_tangent1_lambda(cc, index, 0.0)
            cc_set_tangent2_lambda(cc, index, 0.0)
    if patch_enabled != 0 and index < num_columns[0] and index < columns.patch.impulse_world.shape[0]:
        if _contact_needs_cold_start(
            bodies, contact_get_body1(columns, index), contact_get_body2(columns, index), per_body
        ):
            columns.patch.impulse_world[index] = wp.vec3(0.0)
            columns.patch.torsion[index] = wp.float32(0.0)


# ---------------------------------------------------------------------------
# Per-body union AABB (for the angular term of the max-velocity score).
# ---------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def _phoenx_begin_sleeping_pass_kernel(
    forced_awake: wp.array[wp.int32],
    num_bodies: wp.int32,
    # out
    activity: wp.array[wp.int32],
    island_max_velocity: wp.array[wp.float32],
    wake_flag: wp.array[wp.int32],
    island_active: wp.array[wp.int32],
    island_root_per_compact: wp.array[wp.int32],
    belt_island: wp.array[wp.int32],
    body_aabb_lower: wp.array2d[wp.float32],
    body_aabb_upper: wp.array2d[wp.float32],
):
    """Reset every per-body accumulator of the sleeping pass.

    Activity restarts from the forced-awake bodies, the AABB bounds from
    ±large so the fan-in's atomic min/max converges to the union AABB of
    every attached shape, and the per-island lowest root from
    ``num_bodies``, above every body id.
    """
    b = wp.tid()
    activity[b] = forced_awake[b]
    island_max_velocity[b] = wp.float32(0.0)
    wake_flag[b] = wp.int32(0)
    island_active[b] = wp.int32(0)
    island_root_per_compact[b] = num_bodies
    belt_island[b] = wp.int32(0)
    for axis in range(3):
        body_aabb_lower[b, axis] = _AABB_INIT_LARGE
        body_aabb_upper[b, axis] = -_AABB_INIT_LARGE


@wp.kernel(enable_backward=False)
def _phoenx_shape_aabb_fanin_kernel(
    shape_aabb_lower: wp.array[wp.vec3f],
    shape_aabb_upper: wp.array[wp.vec3f],
    shape_body_phoenx: wp.array[wp.int32],
    body_aabb_lower: wp.array2d[wp.float32],
    body_aabb_upper: wp.array2d[wp.float32],
):
    """Union every attached shape's world-frame AABB into the body's AABB.
    ``shape_body_phoenx`` is PhoenX-shifted; slot 0 (anchor) is skipped."""
    s = wp.tid()
    nb = shape_body_phoenx[s]
    if nb <= 0:
        return
    lo = shape_aabb_lower[s]
    hi = shape_aabb_upper[s]
    wp.atomic_min(body_aabb_lower, nb, 0, lo[0])
    wp.atomic_min(body_aabb_lower, nb, 1, lo[1])
    wp.atomic_min(body_aabb_lower, nb, 2, lo[2])
    wp.atomic_max(body_aabb_upper, nb, 0, hi[0])
    wp.atomic_max(body_aabb_upper, nb, 1, hi[1])
    wp.atomic_max(body_aabb_upper, nb, 2, hi[2])


@wp.kernel(enable_backward=False)
def _phoenx_finalize_body_aabb_diagonal_kernel(
    body_aabb_lower: wp.array2d[wp.float32],
    body_aabb_upper: wp.array2d[wp.float32],
    body_aabb_diagonal: wp.array[wp.float32],
):
    """Per-body: diagonal = length(upper - lower); bodies with no shapes
    collapse the spin term to zero."""
    b = wp.tid()
    ux = body_aabb_upper[b, 0]
    uy = body_aabb_upper[b, 1]
    uz = body_aabb_upper[b, 2]
    lx = body_aabb_lower[b, 0]
    ly = body_aabb_lower[b, 1]
    lz = body_aabb_lower[b, 2]
    if ux < lx:
        body_aabb_diagonal[b] = wp.float32(0.0)
        return
    dx = ux - lx
    dy = uy - ly
    dz = uz - lz
    body_aabb_diagonal[b] = wp.sqrt(dx * dx + dy * dy + dz * dz)


# ---------------------------------------------------------------------------
# Active-island detection + chain-edge injection.
# ---------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def _phoenx_detect_active_islands_kernel(
    bodies: BodyContainer,
    elements: wp.array[ElementInteractionData],
    num_active_constraints: wp.array[wp.int32],
    num_bodies: wp.int32,
    contact_row_start: wp.int32,
    # out: island_active[root] = 1 if some sleeping member of that island
    # shares a constraint with an awake dynamic body this step.
    island_active: wp.array[wp.int32],
):
    """A sleeping island is *active* this step iff at least one of its
    members shares a constraint with an awake source -- either an
    awake DYNAMIC body or a KINEMATIC body (user-driven mover, e.g. a
    camera collider). STATIC bodies (ground anchor) do NOT count as an
    awake source: they're always in contact with everything that
    settled on them, so treating them as awake would prevent any
    island from ever sleeping.

    Rows from ``contact_row_start`` on are contacts. Per-body sleeping passes
    the first contact row: a body moving on a sleeper wakes it through
    :func:`_phoenx_contact_motion_wake_kernel` instead.
    """
    tid = wp.tid()
    if tid >= num_active_constraints[0] or tid >= contact_row_start:
        return
    el = elements[tid]
    has_awake = wp.int32(0)
    has_sleeping = wp.int32(0)
    for j in range(MAX_BODIES):
        b = el.bodies[j]
        if b < 0:
            break
        if b >= num_bodies:
            continue
        mt = bodies.motion_type[b]
        if mt == MOTION_STATIC:
            continue
        if mt != MOTION_DYNAMIC:
            # KINEMATIC body (or any non-static, non-dynamic motion
            # type): always treated as an awake source.
            has_awake = wp.int32(1)
            continue
        if bodies.island_root[b] >= wp.int32(0):
            has_sleeping = wp.int32(1)
        else:
            has_awake = wp.int32(1)
    if has_awake == wp.int32(0) or has_sleeping == wp.int32(0):
        return
    for j in range(MAX_BODIES):
        b = el.bodies[j]
        if b < 0:
            break
        if b >= num_bodies:
            continue
        if bodies.motion_type[b] != MOTION_DYNAMIC:
            continue
        root = bodies.island_root[b]
        if root >= wp.int32(0):
            wp.atomic_max(island_active, root, wp.int32(1))


@wp.func
def _is_load_bearing(load_bearing: wp.array[wp.int32], body: wp.int32) -> wp.bool:
    """Whether ``body`` is a link of an actuated reduced articulation; empty without sleeping."""
    return body < load_bearing.shape[0] and load_bearing[body] != wp.int32(0)


@wp.func
def _reduced_column_body(columns: ContactColumnContainer, column: wp.int32, side: wp.int32) -> wp.int32:
    if side == 0:
        return contact_get_body1(columns, column)
    return contact_get_body2(columns, column)


@wp.kernel(enable_backward=False)
def _phoenx_detect_active_islands_reduced_kernel(
    bodies: BodyContainer,
    columns: ContactColumnContainer,
    num_columns: wp.array[wp.int32],
    num_active_constraints: wp.array[wp.int32],
    contact_offset: wp.int32,
    num_bodies: wp.int32,
    island_active: wp.array[wp.int32],
):
    """:func:`_phoenx_detect_active_islands_kernel` for the contact columns a reduced
    articulation solves, which are ordered after the regular constraints."""
    column = wp.tid() + num_active_constraints[0] - contact_offset
    if column >= num_columns[0]:
        return
    has_awake = wp.int32(0)
    has_sleeping = wp.int32(0)
    for side in range(2):
        b = _reduced_column_body(columns, column, side)
        if b < 0 or b >= num_bodies:
            continue
        mt = bodies.motion_type[b]
        if mt == MOTION_STATIC:
            continue
        if mt != MOTION_DYNAMIC or bodies.island_root[b] < wp.int32(0):
            has_awake = wp.int32(1)
        else:
            has_sleeping = wp.int32(1)
    if has_awake == wp.int32(0) or has_sleeping == wp.int32(0):
        return
    for side in range(2):
        b = _reduced_column_body(columns, column, side)
        if b < 0 or b >= num_bodies or bodies.motion_type[b] != MOTION_DYNAMIC:
            continue
        root = bodies.island_root[b]
        if root >= wp.int32(0):
            wp.atomic_max(island_active, root, wp.int32(1))


@wp.kernel(enable_backward=False)
def _phoenx_inject_reduced_contact_edges_kernel(
    bodies: BodyContainer,
    columns: ContactColumnContainer,
    num_columns: wp.array[wp.int32],
    num_active_constraints: wp.array[wp.int32],
    contact_offset: wp.int32,
    num_bodies: wp.int32,
    island_active: wp.array[wp.int32],
    interaction_capacity: wp.int32,
    load_bearing: wp.array[wp.int32],
    # inout
    interaction_bodies: wp.array2d[wp.int32],
    uf_num_interactions: wp.array[wp.int32],
):
    """Append the reduced-articulation contact columns to the union-find input.

    These columns are solved by the reduced articulation, after the regular
    constraints, so they are not elements; with the endpoint rules of
    :func:`_phoenx_copy_elements_to_int2d_kernel` a moving or load-bearing
    link joins the island of the free body it touches.
    """
    column = wp.tid() + num_active_constraints[0] - contact_offset
    if column >= num_columns[0]:
        return
    row = wp.vec2i(-1, -1)
    count = wp.int32(0)
    for side in range(2):
        b = _reduced_column_body(columns, column, side)
        if b < 0 or b >= num_bodies:
            continue
        mt = bodies.motion_type[b]
        if mt != MOTION_DYNAMIC and mt != MOTION_KINEMATIC and mt != MOTION_ARTICULATED:
            continue
        if (
            mt != MOTION_DYNAMIC
            and not _is_load_bearing(load_bearing, b)
            and wp.length_sq(bodies.velocity[b]) == 0.0
            and wp.length_sq(bodies.angular_velocity[b]) == 0.0
        ):
            continue
        if mt == MOTION_DYNAMIC:
            root = bodies.island_root[b]
            if root >= wp.int32(0) and island_active[root] == wp.int32(0):
                continue
        row[count] = b
        count += wp.int32(1)
    if count < wp.int32(2):
        return
    slot = wp.atomic_add(uf_num_interactions, 0, wp.int32(1))
    if slot >= interaction_capacity:
        return
    interaction_bodies[slot, 0] = row[0]
    interaction_bodies[slot, 1] = row[1]
    for j in range(2, MAX_BODIES_PER_INTERACTION):
        interaction_bodies[slot, j] = wp.int32(-1)


@wp.kernel(enable_backward=False)
def _phoenx_seed_uf_num_interactions_kernel(
    num_active_constraints: wp.array[wp.int32],
    uf_num_interactions: wp.array[wp.int32],
):
    """Copy ``num_active_constraints[0] -> uf_num_interactions[0]`` so the
    chain-edge injection can ``atomic_add`` past it. Single-threaded."""
    tid = wp.tid()
    if tid != 0:
        return
    uf_num_interactions[0] = num_active_constraints[0]


@wp.kernel(enable_backward=False)
def _phoenx_inject_chain_edges_kernel(
    bodies: BodyContainer,
    island_active: wp.array[wp.int32],
    interaction_capacity: wp.int32,
    # inout
    interaction_bodies: wp.array2d[wp.int32],
    uf_num_interactions: wp.array[wp.int32],
):
    """For each sleeping body in an active island, append an artificial
    edge ``(body, island_root)`` to the union-find input. The unite
    kernel then merges every active sleeping body with its root (and
    transitively with whichever awake body is bridging the island), so
    the live compact island ends up containing every sleeping member.

    Skips the root body's own slot (``b == root`` -> self-edge would be
    redundant). Inactive sleeping islands and awake bodies contribute
    nothing here.
    """
    b = wp.tid()
    if bodies.motion_type[b] != MOTION_DYNAMIC:
        return
    root = bodies.island_root[b]
    if root < wp.int32(0):
        return  # awake
    if root == b:
        return  # self-edge would be a no-op
    if island_active[root] == wp.int32(0):
        return  # island not touched this step; leave it ignored
    slot = wp.atomic_add(uf_num_interactions, 0, wp.int32(1))
    if slot >= interaction_capacity:
        # Capacity exhausted; rare. Drop the edge -- the body wakes
        # next frame via the contact path instead.
        return
    interaction_bodies[slot, 0] = b
    interaction_bodies[slot, 1] = root
    for j in range(2, MAX_BODIES_PER_INTERACTION):
        interaction_bodies[slot, j] = wp.int32(-1)


# ---------------------------------------------------------------------------
# Element -> 2D UF input.
# ---------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def _phoenx_copy_elements_to_int2d_kernel(
    elements: wp.array[ElementInteractionData],
    num_active_constraints: wp.array[wp.int32],
    num_bodies: wp.int32,
    bodies: BodyContainer,
    island_active: wp.array[wp.int32],
    contact_row_start: wp.int32,
    load_bearing: wp.array[wp.int32],
    interaction_bodies: wp.array2d[wp.int32],
):
    """Pack dynamic bodies and moving kinematic or articulated bodies into each active interaction row.

    Reduced articulations move their links like prescribed movers, so a moving
    link joins the islands it touches and a stationary one does not, like a
    kinematic body. A load-bearing link, of an actuated articulation, always
    joins them: the articulation never sleeps, and a body frozen asleep in a
    robot's grip would drop its load from the links, which then move against it.

    Sleeping (dynamic) bodies whose root is **not** active stay filtered
    (cost nothing in the live UF). Sleeping bodies in **active** islands
    are kept -- their chain edges to ``root`` (injected separately) then
    merge them with the bridging body. Moving kinematics are kept so a
    kinematic mover (e.g. a camera collider) sharing an element with a
    sleeping brick lands in the same compact island; the per-island
    score kernel reads kinematic velocity and lifts the score above
    threshold, waking the island.

    Per-body sleeping passes the first contact row as ``contact_row_start``
    and leaves the contact rows out: only joints group bodies, so a body in
    contact counts its sleep frames on its own.
    """
    tid = wp.tid()
    if tid >= num_active_constraints[0]:
        # The union-find reads only the rows below its interaction count:
        # these elements and the chain edges, which write whole rows.
        return
    el = elements[tid]
    write_idx = wp.int32(0)
    for j in range(MAX_BODIES):
        b = el.bodies[j]
        if b < 0 or b >= num_bodies:
            continue
        mt = bodies.motion_type[b]
        if mt != MOTION_DYNAMIC and mt != MOTION_KINEMATIC and mt != MOTION_ARTICULATED:
            continue
        if (
            mt != MOTION_DYNAMIC
            and not _is_load_bearing(load_bearing, b)
            and wp.length_sq(bodies.velocity[b]) == 0.0
            and wp.length_sq(bodies.angular_velocity[b]) == 0.0
        ):
            # Independent loads on a stationary prescribed support can sleep separately.
            continue
        if mt == MOTION_DYNAMIC:
            root = bodies.island_root[b]
            if root >= wp.int32(0) and island_active[root] == wp.int32(0):
                # Sleeping dynamic body whose island is inactive: skip.
                continue
        interaction_bodies[tid, write_idx] = b
        write_idx = write_idx + wp.int32(1)
    if tid >= contact_row_start:
        write_idx = wp.int32(0)
    for j in range(write_idx, MAX_BODIES):
        interaction_bodies[tid, j] = wp.int32(-1)


# ---------------------------------------------------------------------------
# Per-island scoring + sleep marking.
# ---------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def _phoenx_island_max_velocity_kernel(
    bodies: BodyContainer,
    body_aabb_diagonal: wp.array[wp.float32],
    island_of_body: wp.array[wp.int32],
    step_dt: wp.float32,
    sleeping_velocity_threshold: wp.float32,
    island_max_velocity: wp.array[wp.float32],
):
    """Score = ``length(v_pred) + 0.5 * diag * length(w_pred)``, where
    ``v_pred`` folds one step of pending external wrench into velocity.
    Atomic-max into the body's compact island slot.

    Awake dynamic bodies contribute their own predicted velocity (force
    is folded in via ``v_pred = v + force * invm * dt``). Sleeping
    dynamic bodies are skipped -- their integration is paused so they
    always score 0; self-wake handles fresh force injection on them.

    KINEMATIC and ARTICULATED bodies contribute their velocity; kinematic ones their inferred velocity (set by
    :func:`_kinematic_prepare_step_kernel` from pose-target delta or
    user-set body_qd). They have inv_mass==0 so force/torque can't
    accelerate them, but a moving kinematic mover (camera collider,
    scripted prop) must lift the island score so the compact island
    containing it wakes the sleeping bodies it's pressing against.
    """
    b = wp.tid()
    mt = bodies.motion_type[b]
    if mt != MOTION_DYNAMIC and mt != MOTION_KINEMATIC and mt != MOTION_ARTICULATED:
        return
    if bodies.island_root[b] >= wp.int32(0):
        return
    island = island_of_body[b]
    if island < 0:
        return
    if mt == MOTION_DYNAMIC:
        inv_mass = bodies.inverse_mass[b]
        if inv_mass == 0.0:
            return
        force = bodies.force[b]
        torque = bodies.torque[b]
        v_pred = bodies.velocity[b] + force * (inv_mass * step_dt)
        w_pred = bodies.angular_velocity[b] + (mat33_from_sym6(bodies.inverse_inertia_world[b]) * torque) * step_dt
    else:
        # KINEMATIC: inv_mass / inv_inertia are zero so external wrench
        # can't change velocity; use the inferred pose-derivative directly.
        force = wp.vec3f(0.0)
        torque = wp.vec3f(0.0)
        v_pred = bodies.velocity[b]
        w_pred = bodies.angular_velocity[b]
    score = wp.length(v_pred) + 0.5 * body_aabb_diagonal[b] * wp.length(w_pred)
    if score > island_max_velocity[island]:
        wp.atomic_max(island_max_velocity, island, score)


@wp.kernel(enable_backward=False)
def _phoenx_island_root_and_activity_kernel(
    bodies: BodyContainer,
    set_nr: wp.array[wp.int32],
    activity: wp.array[wp.int32],
    load_bearing: wp.array[wp.int32],
    threshold: wp.float32,
    island_root_per_compact: wp.array[wp.int32],
    island_max_velocity: wp.array[wp.float32],
):
    """Per-island lowest awake dynamic body and forced activity.

    ``atomic_min(island_root_per_compact[set_nr[b]], b)`` for every awake
    dynamic body; the propagate kernel stamps it as a stable body-id label
    when a body's hysteresis saturates. An active body (driven mechanism or
    moving surface contact) lifts its island's score to twice the threshold, and so
    does a load-bearing articulation link: what it holds stays awake with it.
    """
    b = wp.tid()
    nr = set_nr[b]
    if nr < 0:
        return
    if activity[b] != 0 or _is_load_bearing(load_bearing, b):
        wp.atomic_max(island_max_velocity, nr, threshold * 2.0)
    if bodies.motion_type[b] != MOTION_DYNAMIC:
        return
    if bodies.island_root[b] >= wp.int32(0):
        return
    wp.atomic_min(island_root_per_compact, nr, b)


@wp.kernel(enable_backward=False)
def _phoenx_propagate_sleep_to_bodies_kernel(
    bodies: BodyContainer,
    island_of_body: wp.array[wp.int32],
    island_max_velocity: wp.array[wp.float32],
    threshold: wp.float32,
    island_root_per_compact: wp.array[wp.int32],
    sleeping_frames_required: wp.int32,
):
    """Three-way hysteresis dispatch:

    * Awake body, island awake: counter reset to 0.
    * Awake body, island below threshold: counter++ saturating; on
      saturation stamp ``island_root`` with
      ``island_root_per_compact[set_nr]`` (lowest awake body id in
      the compact island) and zero the body's velocity.
    * Sleeping body, island awake: clear ``island_root`` -- the
      external bridge + chain edges merged this island with a moving
      body, so every member wakes atomically.
    * Sleeping body, island below threshold: stay sleeping (counter
      pinned at the saturated value).
    """
    b = wp.tid()
    if bodies.motion_type[b] != MOTION_DYNAMIC:
        bodies.frames_below_threshold[b] = wp.int32(0)
        return
    if bodies.inverse_mass[b] == 0.0:
        bodies.frames_below_threshold[b] = wp.int32(0)
        return
    island = island_of_body[b]
    sleeping = bodies.island_root[b] >= wp.int32(0)
    if island < 0:
        # Body had no row in the union-find input. Only happens for
        # sleeping bodies in inactive islands (filtered out): leave
        # them sleeping. Awake bodies always get a singleton compact
        # id at minimum.
        if sleeping:
            bodies.frames_below_threshold[b] = sleeping_frames_required
        else:
            bodies.frames_below_threshold[b] = wp.int32(0)
        return
    island_awake = not (island_max_velocity[island] < threshold)
    if island_awake:
        # The compact island contains a moving body. Wake everyone in
        # it atomically.
        bodies.frames_below_threshold[b] = wp.int32(0)
        if sleeping:
            bodies.island_root[b] = wp.int32(-1)
        return
    if sleeping:
        # Already sleeping, island still quiet. Stay sleeping.
        bodies.frames_below_threshold[b] = sleeping_frames_required
        return
    # Awake body, compact island below threshold. Saturating increment.
    c = bodies.frames_below_threshold[b] + wp.int32(1)
    if c > sleeping_frames_required:
        c = sleeping_frames_required
    bodies.frames_below_threshold[b] = c
    if c >= sleeping_frames_required:
        bodies.island_root[b] = island_root_per_compact[island]
        # A dormant body is at rest: its residual twist must not wake it next
        # frame or launch it when its island wakes.
        bodies.velocity[b] = wp.vec3f(0.0)
        bodies.angular_velocity[b] = wp.vec3f(0.0)


# ---------------------------------------------------------------------------
# Wake paths: self-wake (in-step) and external input (pre-collide).
# ---------------------------------------------------------------------------


@wp.func
def _self_wake_body(
    b: int,
    bodies: BodyContainer,
    body_aabb_diagonal: wp.array[wp.float32],
    sleeping_velocity_threshold: wp.float32,
    wake_flag: wp.array[wp.int32],
):
    """Wake sleeping islands with an applied wrench or an above-threshold body velocity."""
    if bodies.motion_type[b] != MOTION_DYNAMIC:
        return
    root = bodies.island_root[b]
    if root < wp.int32(0):
        return
    if bodies.inverse_mass[b] == 0.0:
        return
    score = wp.length(bodies.velocity[b]) + 0.5 * body_aabb_diagonal[b] * wp.length(bodies.angular_velocity[b])
    has_wrench = wp.length_sq(bodies.force[b]) > 0.0 or wp.length_sq(bodies.torque[b]) > 0.0
    if score >= sleeping_velocity_threshold or has_wrench:
        wp.atomic_max(wake_flag, root, wp.int32(1))


@wp.kernel(enable_backward=False)
def _phoenx_self_wake_fanin_kernel(
    bodies: BodyContainer,
    body_aabb_diagonal: wp.array[wp.float32],
    sleeping_velocity_threshold: wp.float32,
    wake_flag: wp.array[wp.int32],
):
    _self_wake_body(wp.tid(), bodies, body_aabb_diagonal, sleeping_velocity_threshold, wake_flag)


@wp.kernel(enable_backward=False)
def _phoenx_apply_wake_flag_kernel(
    bodies: BodyContainer,
    wake_flag: wp.array[wp.int32],
):
    """Clear ``island_root`` for every body whose root is flagged. Atomic
    across the whole root group: one body triggering wake takes the
    whole sleeping island awake in one frame."""
    b = wp.tid()
    root = bodies.island_root[b]
    if root < wp.int32(0):
        return
    if wake_flag[root] != wp.int32(0):
        bodies.island_root[b] = wp.int32(-1)
        bodies.frames_below_threshold[b] = wp.int32(0)


@wp.kernel(enable_backward=False)
def _phoenx_kinematic_contact_wake_kernel(
    bodies: BodyContainer,
    columns: ContactColumnContainer,
    num_columns: wp.array[wp.int32],
    island_has_external: wp.array[wp.int32],
):
    """Wake old contact islands before a moving support can leave broad phase."""
    cid = wp.tid()
    if cid >= num_columns[0]:
        return
    first = contact_get_body1(columns, cid)
    second = contact_get_body2(columns, cid)
    for side in range(2):
        mover, supported = first, second
        if side == 1:
            mover, supported = second, first
        if (
            mover < 0
            or supported < 0
            or mover >= bodies.motion_type.shape[0]
            or supported >= bodies.motion_type.shape[0]
        ):
            continue
        if bodies.motion_type[mover] != MOTION_KINEMATIC and bodies.motion_type[mover] != MOTION_ARTICULATED:
            continue
        root = bodies.island_root[supported]
        if root < 0:
            continue
        moving = False
        if bodies.kinematic_target_valid[mover] != 0:
            delta = bodies.kinematic_target_pos[mover] - bodies.position[mover]
            q = bodies.orientation[mover]
            target = bodies.kinematic_target_orient[mover]
            # Ignore roundoff in COM/frame conversion and quaternion sign flips.
            rotation_error = wp.min(wp.dot(target - q, target - q), wp.dot(target + q, target + q))
            moving = wp.length_sq(delta) > 1.0e-12 or rotation_error > 1.0e-12
        else:
            moving = wp.length_sq(bodies.velocity[mover]) > 0.0 or wp.length_sq(bodies.angular_velocity[mover]) > 0.0
        if moving:
            wp.atomic_max(island_has_external, root, wp.int32(1))


@wp.kernel(enable_backward=False)
def _phoenx_apply_island_wake_kernel(
    bodies: BodyContainer,
    island_has_external: wp.array[wp.int32],
):
    """Pre-collide variant of ``_phoenx_apply_wake_flag_kernel``."""
    b = wp.tid()
    root = bodies.island_root[b]
    if root < wp.int32(0):
        return
    if island_has_external[root] != wp.int32(0):
        bodies.island_root[b] = wp.int32(-1)
        bodies.frames_below_threshold[b] = wp.int32(0)


# ---------------------------------------------------------------------------
# Element collapse for the partitioner / colorer.
# ---------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def _phoenx_collapse_sleeping_elements_kernel(
    bodies: BodyContainer,
    num_active_constraints: wp.array[wp.int32],
    num_bodies: wp.int32,
    elements: wp.array[ElementInteractionData],
):
    """Compact the endpoints the solve writes after building the sleeping islands.

    A row whose endpoints are all asleep or not dynamic is skipped by the solve
    and keeps none. A row with an awake endpoint is solved and also writes its
    sleeping endpoints, so it keeps them: two such rows sharing a sleeping body
    must not share a color, or they race on its velocity. Kinematic endpoints
    connect islands for waking, but their read-only state must not serialize
    independent contacts during graph coloring.
    """
    tid = wp.tid()
    if tid >= num_active_constraints[0]:
        return
    el = elements[tid]
    awake = wp.bool(False)
    for j in range(MAX_BODIES):
        b = el.bodies[j]
        if b >= num_bodies or (
            b >= 0 and bodies.island_root[b] < wp.int32(0) and bodies.motion_type[b] == MOTION_DYNAMIC
        ):
            awake = True
    count = wp.int32(0)
    for j in range(MAX_BODIES):
        b = el.bodies[j]
        if b < 0:
            continue
        if b < num_bodies:
            if bodies.motion_type[b] == MOTION_KINEMATIC or (bodies.island_root[b] >= wp.int32(0) and not awake):
                continue
        el.bodies[count] = b
        count += wp.int32(1)
    for j in range(count, MAX_BODIES):
        el.bodies[j] = wp.int32(-1)
    elements[tid] = el


@wp.kernel(enable_backward=False)
def _phoenx_joint_activity_kernel(
    bodies: BodyContainer,
    enabled: wp.array[wp.bool],
    dof_start: wp.array[wp.int32],
    stiffness: wp.array[wp.float32],
    damping: wp.array[wp.float32],
    parent: wp.array[wp.int32],
    child: wp.array[wp.int32],
    coord_start: wp.array[wp.int32],
    target_q: wp.array[wp.float32],
    target_qd: wp.array[wp.float32],
    previous_q: wp.array[wp.float32],
    previous_qd: wp.array[wp.float32],
    activity: wp.array[wp.int32],
):
    """Wake servo islands whose drive command changes or moves the joint.

    A drive holding a constant target is resting load, like a support
    contact; the sleep score still sees any motion it causes. Empty target
    arrays (no control) keep every driven island awake.
    """
    joint = wp.tid()
    commanded = target_q.shape[0] == 0
    if not commanded:
        for k in range(coord_start[joint], coord_start[joint + 1]):
            if target_q[k] != previous_q[k]:
                commanded = True
            previous_q[k] = target_q[k]
        for dof in range(dof_start[joint], dof_start[joint + 1]):
            if target_qd[dof] != 0.0 or target_qd[dof] != previous_qd[dof]:
                commanded = True
            previous_qd[dof] = target_qd[dof]
    if not enabled[joint] or not commanded:
        return
    driven = bool(False)
    for dof in range(dof_start[joint], dof_start[joint + 1]):
        if stiffness[dof] > 0.0 or damping[dof] > 0.0:
            driven = True
    if driven:
        for endpoint in range(2):
            body = parent[joint] + 1
            if endpoint == 1:
                body = child[joint] + 1
            # Reduced articulation slots never sleep and may retain joint gains
            # after removal. Only independent dynamic bodies are sleep eligible.
            if body > 0 and bodies.motion_type[body] == MOTION_DYNAMIC:
                wp.atomic_max(activity, body, 1)


@wp.kernel(enable_backward=False)
def _phoenx_surface_activity_kernel(contacts: ContactViews, activity: wp.array[wp.int32]):
    i = wp.tid()
    if i >= contacts.rigid_contact_count[0]:
        return
    if contacts.rigid_contact_surface_velocity.shape[0] == 0:
        return
    if wp.length_sq(contacts.rigid_contact_surface_velocity[i]) == 0.0:
        return
    a = contacts.rigid_contact_shape0[i]
    b = contacts.rigid_contact_shape1[i]
    if a < 0 or b < 0:
        return
    for shape in range(2):
        body = contacts.shape_body[a]
        if shape == 1:
            body = contacts.shape_body[b]
        if body > 0:
            wp.atomic_max(activity, body, 1)


@wp.kernel(enable_backward=False)
def _phoenx_belt_island_kernel(
    contacts: ContactViews,
    shape_mesh_properties: wp.array[wp.int32],
    bodies: BodyContainer,
    belt_island: wp.array[wp.int32],
):
    """Flag sleeping islands that touch a surface-velocity mesh, moving or stopped."""
    i = wp.tid()
    if i >= contacts.rigid_contact_count[0]:
        return
    a = contacts.rigid_contact_shape0[i]
    b = contacts.rigid_contact_shape1[i]
    if a < 0 or b < 0:
        return
    surface = _SURFACE_VELOCITY
    for side in range(2):
        belt = a
        other = b
        if side == 1:
            belt = b
            other = a
        if (shape_mesh_properties[belt] & surface) == 0:
            continue
        body = contacts.shape_body[other]
        if body > 0:
            root = bodies.island_root[body]
            if root >= 0:
                belt_island[root] = wp.int32(1)


@wp.kernel(enable_backward=False)
def _phoenx_activity_wake_kernel(bodies: BodyContainer, activity: wp.array[wp.int32], wake: wp.array[wp.int32]):
    body = wp.tid()
    root = bodies.island_root[body]
    if activity[body] != 0 and root >= 0:
        wp.atomic_max(wake, root, 1)


# ---------------------------------------------------------------------------
# Per-body sleeping: frozen sleepers, wake by moving contacts.
# ---------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def _phoenx_freeze_sleepers_kernel(
    bodies: BodyContainer,
    inverse_mass: wp.array[wp.float32],
    inverse_inertia: wp.array[wp.mat33f],
):
    """Make sleeping bodies immovable for the substeps of one step.

    A sleeper rests in equilibrium among quiet neighbors, so its awake
    neighbors see it as a support at rest: a kinematic body with zero
    velocity. Its contacts with other sleepers and static geometry are not
    detected, so a finite mass would let the load of an awake body push it
    without support (and wake it). The mass properties return in
    :func:`_phoenx_thaw_sleepers_kernel` after the substeps.
    """
    b = wp.tid()
    if bodies.motion_type[b] != MOTION_DYNAMIC or bodies.island_root[b] < wp.int32(0):
        return
    inverse_mass[b] = bodies.inverse_mass[b]
    inverse_inertia[b] = bodies.inverse_inertia[b]
    bodies.inverse_mass[b] = wp.float32(0.0)
    bodies.inverse_inertia[b] = wp.mat33f(0.0)
    bodies.inverse_inertia_world[b] = sym6_from_mat33(wp.mat33f(0.0))
    bodies.velocity[b] = wp.vec3f(0.0)
    bodies.angular_velocity[b] = wp.vec3f(0.0)


@wp.kernel(enable_backward=False)
def _phoenx_thaw_sleepers_kernel(
    bodies: BodyContainer,
    inverse_mass: wp.array[wp.float32],
    inverse_inertia: wp.array[wp.mat33f],
):
    """Restore the mass properties that :func:`_phoenx_freeze_sleepers_kernel` set aside.

    The end-of-step inertia refresh rebuilds the world inverse inertia.
    """
    b = wp.tid()
    if bodies.motion_type[b] != MOTION_DYNAMIC or bodies.island_root[b] < wp.int32(0):
        return
    bodies.inverse_mass[b] = inverse_mass[b]
    bodies.inverse_inertia[b] = inverse_inertia[b]


@wp.kernel(enable_backward=False)
def _phoenx_contact_motion_wake_kernel(
    contacts: ContactViews,
    bodies: BodyContainer,
    activity: wp.array[wp.int32],
    threshold: wp.float32,
    wake_flag: wp.array[wp.int32],
):
    """Flag sleepers whose contact point on an awake body moves.

    A sleeper is an immovable body at rest. That is exact for an awake
    neighbor whose contact point rests on it, and wrong once the point
    moves: a neighbor pushing in would need the sleeper to yield, one
    sliding underneath would drag it along, and one moving away may be its
    support. The point's speed is the neighbor's velocity at the contact
    point, so a body spinning about the contact normal leaves the sleeper
    asleep. Driven bodies always wake their neighbors. Contacts exist while
    the shapes are within their contact gap, so a body moving toward a
    sleeper usually wakes it before they touch.
    """
    i = wp.tid()
    if i >= contacts.rigid_contact_count[0]:
        return
    shape0 = contacts.rigid_contact_shape0[i]
    shape1 = contacts.rigid_contact_shape1[i]
    if shape0 < 0 or shape1 < 0:
        return
    body0 = contacts.shape_body[shape0]
    body1 = contacts.shape_body[shape1]
    count = bodies.motion_type.shape[0]
    if body0 <= 0 or body1 <= 0 or body0 >= count or body1 >= count:
        return
    point0 = contacts.rigid_contact_point0[i]
    point1 = contacts.rigid_contact_point1[i]
    for side in range(2):
        sleeper, mover, point = body1, body0, point0
        if side == 1:
            sleeper, mover, point = body0, body1, point1
        if bodies.motion_type[sleeper] != MOTION_DYNAMIC:
            continue
        root = bodies.island_root[sleeper]
        if root < wp.int32(0):
            continue
        motion = bodies.motion_type[mover]
        if motion == MOTION_STATIC or (motion == MOTION_DYNAMIC and bodies.island_root[mover] >= wp.int32(0)):
            continue
        lever = wp.quat_rotate(bodies.orientation[mover], point - bodies.body_com[mover])
        velocity = bodies.velocity[mover] + wp.cross(bodies.angular_velocity[mover], lever)
        if wp.length_sq(velocity) >= threshold * threshold or activity[mover] != wp.int32(0):
            wp.atomic_max(wake_flag, root, wp.int32(1))
