# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""PhoenX adapter for penetration-free rigid-rigid motion certification.

PhoenX advances maximal-coordinate rigid poses once per substep, in
:func:`_integrate_velocities_kernel`. The adapter certifies that update
against the half-space constraints and motion budgets produced by
:class:`~newton.CollisionPipeline` and commits only the admissible fraction of
each body's screw motion. Truncated bodies keep the TGS invariant
``x1 = x0 + v dt`` by scaling their velocities with the same fraction.

Before integration, a velocity limiter removes the part of each dynamic
body's velocity that would carry a constrained feature past its limit, and
pushes features closer than :data:`LIMITER_RESERVE` of the tolerance to their
limit back out with a pseudo-velocity that is removed after integration.
Unlike truncation, it keeps tangential and rotational motion, so resting piles
slide and topple instead of jamming. Truncation stays the rigorous
certificate for whatever the limiter's linearization misses.

Reduced-coordinate trees (``reduced`` and ``hybrid`` joint modes with
``reduced_backend="aba"``) integrate in joint space. Their substep is
certified after integration: every link's start-to-end screw motion is
checked, and the tree is republished at the smallest admissible fraction of
its joint-space motion with its rates scaled alike. The fused dense substep
has no hook for this and is rejected.

Kinematic bodies follow prescribed targets and cannot be truncated. Their
substep motion is checked after interpolation and violations are recorded in
the status mask.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from newton._src.geometry.penetration_free import (
    STATUS_BUDGET_EXHAUSTED,
    STATUS_FATAL_MASK,
    STATUS_KINEMATIC_VIOLATION,
    STATUS_REFERENCE_MISMATCH,
    Constraints,
    PenetrationFreeData,
    feature_support_point,
    feature_support_slack,
    launch_limit_motion,
    launch_place_limits,
    motion_budget_fraction,
    pair_count,
    screw_motion_delta,
    screw_motion_interpolate,
    screw_motion_travel,
    side_normal,
)
from newton._src.solvers.phoenx.body import (
    MOTION_ARTICULATED,
    MOTION_DYNAMIC,
    MOTION_KINEMATIC,
    BodyContainer,
    mat33_from_sym6,
    sym6_from_mat33,
)
from newton._src.solvers.phoenx.helpers.math_helpers import rotate_inertia

__all__ = ["PhoenXPenetrationFree"]

# Relative pose tolerance for matching an imported state against the last committed pose.
_REFERENCE_POSITION_TOLERANCE = 1.0e-5
_REFERENCE_ROTATION_TOLERANCE = 1.0e-5

LIMITER_RESERVE = 0.1
"""Fraction of the tolerance the velocity limiter keeps between a feature and its limit."""

STATISTIC_CONSTRAINT_TRUNCATIONS = wp.constant(0)
STATISTIC_BUDGET_TRUNCATIONS = wp.constant(1)
STATISTIC_COUNT = 2

LIMITER_PROJECT_EVERY = 2
"""Limiter passes between projections of the joint velocity constraints."""

LIMITER_ITERATIONS = 8
"""Passes of the velocity limiter per substep; each applies the most needed correction of every body."""


@wp.kernel(enable_backward=False)
def _reset_fraction_kernel(fraction: wp.array[wp.float32]):
    fraction[wp.tid()] = 1.0


@wp.kernel(enable_backward=False)
def _check_reference_kernel(
    body_q: wp.array[wp.transform],
    tracked_q: wp.array[wp.transform],
    motion_type: wp.array[wp.int32],
    # output
    status: wp.array[wp.int32],
):
    """Flag states whose non-kinematic poses differ from the last certified commit."""
    b = wp.tid()
    if motion_type[b + 1] == MOTION_KINEMATIC:
        return
    a = body_q[b]
    t = tracked_q[b]
    pa = wp.transform_get_translation(a)
    pt = wp.transform_get_translation(t)
    scale = 1.0 + wp.length(pt)
    if wp.length(pa - pt) > _REFERENCE_POSITION_TOLERANCE * scale:
        wp.atomic_or(status, 0, STATUS_REFERENCE_MISMATCH)
        return
    qa = wp.transform_get_rotation(a)
    qt = wp.transform_get_rotation(t)
    if wp.abs(wp.dot(qa, qt)) < 1.0 - _REFERENCE_ROTATION_TOLERANCE:
        wp.atomic_or(status, 0, STATUS_REFERENCE_MISMATCH)


@wp.func
def _limited_body(bodies: BodyContainer, slot: int) -> bool:
    return bodies.motion_type[slot] == MOTION_DYNAMIC and bodies.island_root[slot] < 0


@wp.func
def _limiter_row(
    constraints: Constraints,
    bodies: BodyContainer,
    c: int,
    side: int,
    k: int,
    dt: float,
    reserve: float,
    velocity: wp.vec3,
    w: wp.vec3,
):
    """Return ``(real, pseudo, n, rn)`` normal impulses for one support point of one pair side.

    Support point ``k = 0`` is extremal at the current orientation and ``k = 1``
    at the orientation predicted for the end of the substep; a resting face
    has many extremal points. The real impulse removes approach beyond the
    room left above ``limit - reserve``; the pseudo impulse moves a feature
    inside the reserve back out to ``limit - reserve``.
    """
    slot = constraints.body[c][side] + 1
    q = bodies.orientation[slot]
    n = side_normal(constraints, c, side)
    q_support = q
    if k == 1:
        q_support = wp.normalize(wp.quat_from_axis_angle(wp.normalize(w + wp.vec3(1.0e-12)), wp.length(w) * dt) * q)
    r = wp.quat_rotate(q, feature_support_point(constraints.feature[c, side], wp.quat_rotate_inv(q_support, n)))
    # Match the conservative support used by the final motion certificate.
    room = (
        constraints.limit[c][side]
        - reserve
        - feature_support_slack(constraints.feature[c, side])
        - wp.dot(n, bodies.position[slot] + r)
    )
    rn = wp.cross(r, n)
    mass = bodies.inverse_mass[slot] + wp.dot(rn, mat33_from_sym6(bodies.inverse_inertia_world[slot]) * rn)
    real = float(0.0)
    pseudo = float(0.0)
    if mass > 0.0:
        u = wp.dot(n, velocity) + wp.dot(rn, w)
        real = wp.max(u - wp.max(room, 0.0) / dt, 0.0) / mass
        if room < 0.0:
            pseudo = wp.max(wp.min(u - real * mass, 0.0) - room / dt, 0.0) / mass
    return real, pseudo, n, rn, mass


@wp.func
def _limiter_key(
    constraints: Constraints,
    bodies: BodyContainer,
    c: int,
    side: int,
    k: int,
    dt: float,
    reserve: float,
    velocity: wp.vec3,
    w: wp.vec3,
):
    """Return a per-body unique key ordering rows by the velocity correction they need, or 0 if none."""
    real, pseudo, _n, _rn, mass = _limiter_row(constraints, bodies, c, side, k, dt, reserve, velocity, w)
    correction = (real + pseudo) * mass
    if correction <= 0.0:
        return wp.uint64(0)
    level = wp.uint64(wp.min(correction * 1.0e7, 2.0e9)) + wp.uint64(1)
    return (level << wp.uint64(32)) | wp.uint64((c * 2 + side) * 2 + k)


@wp.kernel(enable_backward=False)
def _count_body_rows_kernel(constraints: Constraints, bodies: BodyContainer, counts: wp.array[wp.int32]):
    """Count the limiter rows of every limited body."""
    c, side = wp.tid()
    if c >= pair_count(constraints):
        return
    slot = constraints.body[c][side] + 1
    if slot > 0 and _limited_body(bodies, slot):
        wp.atomic_add(counts, slot, 1)


@wp.kernel(enable_backward=False)
def _fill_body_rows_kernel(
    constraints: Constraints,
    bodies: BodyContainer,
    row_start: wp.array[wp.int32],
    # outputs
    cursor: wp.array[wp.int32],
    rows: wp.array[wp.int32],
):
    """List the constraint sides of every limited body, ``c * 2 + side``."""
    c, side = wp.tid()
    if c >= pair_count(constraints):
        return
    slot = constraints.body[c][side] + 1
    if slot > 0 and _limited_body(bodies, slot):
        rows[row_start[slot] + wp.atomic_add(cursor, slot, 1)] = c * 2 + side


LIMITER_LANES = 32
"""Threads that share one body's rows in :func:`_limit_bodies_kernel`: one warp."""


@wp.kernel(enable_backward=False)
def _limit_bodies_kernel(
    constraints: Constraints,
    bodies: BodyContainer,
    row_start: wp.array[wp.int32],
    rows: wp.array[wp.int32],
    dt: float,
    reserve: float,
    iterations: int,
    # outputs
    pseudo_v: wp.array[wp.vec3],
    pseudo_w: wp.array[wp.vec3],
    fraction: wp.array[wp.float32],
    group_alpha: wp.array[wp.float32],
    group_velocity: wp.array[wp.float32],
    group_budget: wp.array[wp.float32],
):
    """Limit each body's velocity against its own rows, applying the most needed correction per pass.

    A row depends only on its body's velocity, so the passes run in sequence
    inside the block instead of across launches. One warp serves each body:
    its lanes evaluate the rows in parallel and agree on the most needed
    correction through a reduction, then every lane applies it to its own copy
    of the velocity, which keeps the copies identical without a broadcast. The
    launch also resets the motion fractions that the commit of this substep
    lowers, which saves separate reset launches.
    """
    slot, lane = wp.tid()
    if lane == 0:
        fraction[slot] = 1.0
        group_alpha[slot] = 1.0
        group_velocity[slot] = 1.0
        group_budget[slot] = 1.0
    # Every lane of a block takes these branches together, so the reductions below are uniform.
    if slot == 0 or not _limited_body(bodies, slot):
        return
    first = row_start[slot]
    count = 2 * (row_start[slot + 1] - first)
    if count == 0:
        return
    inv_inertia = mat33_from_sym6(bodies.inverse_inertia_world[slot])
    inv_mass = bodies.inverse_mass[slot]
    velocity = bodies.velocity[slot]
    angular_velocity = bodies.angular_velocity[slot]
    pseudo_velocity = wp.vec3(0.0)
    pseudo_angular = wp.vec3(0.0)
    for _ in range(iterations):
        best = wp.uint64(0)
        for entry in range(lane, count, LIMITER_LANES):
            row = rows[first + entry // 2]
            key = _limiter_key(
                constraints, bodies, row // 2, row % 2, entry % 2, dt, reserve, velocity, angular_velocity
            )
            if key > best:
                best = key
        best = wp.tile_reduce(wp.max, wp.tile(best))[0]
        if best == wp.uint64(0):
            break
        best_row = int(best & wp.uint64(0xFFFFFFFF))
        c = best_row // 4
        side = (best_row // 2) % 2
        k = best_row % 2
        real, pseudo, n, rn, _mass = _limiter_row(
            constraints, bodies, c, side, k, dt, reserve, velocity, angular_velocity
        )
        dpv = -inv_mass * pseudo * n
        dpw = -pseudo * (inv_inertia * rn)
        velocity = velocity - inv_mass * real * n + dpv
        angular_velocity = angular_velocity - real * (inv_inertia * rn) + dpw
        pseudo_velocity = pseudo_velocity + dpv
        pseudo_angular = pseudo_angular + dpw
    if lane == 0:
        bodies.velocity[slot] = velocity
        bodies.angular_velocity[slot] = angular_velocity
        pseudo_v[slot] = pseudo_v[slot] + pseudo_velocity
        pseudo_w[slot] = pseudo_w[slot] + pseudo_angular


@wp.func
def _body_alpha(
    bodies: BodyContainer,
    i: int,
    fraction: wp.array[wp.float32],
    status: wp.array[wp.int32],
    body_budget: wp.array[wp.float32],
    body_radius: wp.array[wp.float32],
    body_used: wp.array[wp.float32],
    body_blocked: wp.array[wp.int32],
):
    """Return ``(alpha, travel, budget_fraction)`` of one body's own substep motion."""
    b = i - 1
    dx, _axis, angle = screw_motion_delta(
        bodies.position_prev_substep[i], bodies.orientation_prev_substep[i], bodies.position[i], bodies.orientation[i]
    )
    travel = screw_motion_travel(dx, angle, body_radius[b])
    budget_fraction = motion_budget_fraction(body_used[b], body_budget[b], travel)
    alpha = wp.min(fraction[i], budget_fraction)
    if (status[0] & STATUS_FATAL_MASK) != 0 or body_blocked[b] != 0:
        alpha = 0.0
    return alpha, travel, budget_fraction


@wp.kernel(enable_backward=False)
def _group_fraction_kernel(
    bodies: BodyContainer,
    fraction: wp.array[wp.float32],
    status: wp.array[wp.int32],
    body_budget: wp.array[wp.float32],
    body_radius: wp.array[wp.float32],
    body_used: wp.array[wp.float32],
    body_blocked: wp.array[wp.int32],
    body_group: wp.array[wp.int32],
    # outputs
    group_alpha: wp.array[wp.float32],
    group_velocity: wp.array[wp.float32],
    group_budget: wp.array[wp.float32],
):
    """Take the smallest admissible fraction over each group of jointed bodies."""
    i = wp.tid()
    if i == 0 or not _limited_body(bodies, i):
        return
    alpha, _travel, budget_fraction = _body_alpha(
        bodies, i, fraction, status, body_budget, body_radius, body_used, body_blocked
    )
    g = body_group[i]
    wp.atomic_min(group_alpha, g, alpha)
    wp.atomic_min(group_velocity, g, wp.min(fraction[i], 1.0))
    wp.atomic_min(group_budget, g, budget_fraction)


@wp.kernel(enable_backward=False)
def _commit_dynamic_kernel(
    bodies: BodyContainer,
    fraction: wp.array[wp.float32],
    status: wp.array[wp.int32],
    body_budget: wp.array[wp.float32],
    body_radius: wp.array[wp.float32],
    body_used: wp.array[wp.float32],
    body_blocked: wp.array[wp.int32],
    pseudo_v: wp.array[wp.vec3],
    pseudo_w: wp.array[wp.vec3],
    body_group: wp.array[wp.int32],
    group_alpha: wp.array[wp.float32],
    group_velocity: wp.array[wp.float32],
    group_budget: wp.array[wp.float32],
    use_groups: int,
    # output
    statistics: wp.array[wp.int32],
):
    """Commit the admissible fraction of each dynamic body's substep motion and drop limiter pseudo-velocity.

    Bodies joined to each other commit one common fraction, so a truncation
    keeps their relative joint motion instead of tearing the joints.
    """
    i = wp.tid()
    if i == 0 or not _limited_body(bodies, i):
        return
    bodies.velocity[i] = bodies.velocity[i] - pseudo_v[i]
    bodies.angular_velocity[i] = bodies.angular_velocity[i] - pseudo_w[i]
    pseudo_v[i] = wp.vec3(0.0)
    pseudo_w[i] = wp.vec3(0.0)
    b = i - 1
    x0 = bodies.position_prev_substep[i]
    q0 = bodies.orientation_prev_substep[i]
    dx, axis, angle = screw_motion_delta(x0, q0, bodies.position[i], bodies.orientation[i])
    alpha, travel, budget_fraction = _body_alpha(
        bodies, i, fraction, status, body_budget, body_radius, body_used, body_blocked
    )
    velocity_fraction = fraction[i]
    if use_groups != 0:
        g = body_group[i]
        alpha = group_alpha[g]
        velocity_fraction = group_velocity[g]
        budget_fraction = group_budget[g]
    if alpha < 1.0:
        if budget_fraction < velocity_fraction:
            wp.atomic_add(statistics, STATISTIC_BUDGET_TRUNCATIONS, 1)
        else:
            wp.atomic_add(statistics, STATISTIC_CONSTRAINT_TRUNCATIONS, 1)
        if budget_fraction < 1.0:
            wp.atomic_or(status, 0, STATUS_BUDGET_EXHAUSTED)
        x, q = screw_motion_interpolate(x0, q0, dx, axis, angle, alpha)
        bodies.position[i] = x
        bodies.orientation[i] = q
        # Only a constraint removes approach velocity. A budget cut keeps the
        # velocity so the next detection grants a budget matching the motion.
        velocity_scale = wp.min(velocity_fraction, 1.0)
        bodies.velocity[i] = bodies.velocity[i] * velocity_scale
        bodies.angular_velocity[i] = bodies.angular_velocity[i] * velocity_scale
        bodies.inverse_inertia_world[i] = sym6_from_mat33(
            rotate_inertia(wp.quat_to_matrix(q), bodies.inverse_inertia[i])
        )
    body_used[b] = body_used[b] + alpha * travel


@wp.kernel(enable_backward=False)
def _snapshot_articulated_kernel(bodies: BodyContainer, fraction: wp.array[wp.float32]):
    """Start the certification of reduced links: remember their pose and reset the fractions."""
    slot = wp.tid()
    fraction[slot] = 1.0
    if slot == 0 or bodies.motion_type[slot] != MOTION_ARTICULATED:
        return
    bodies.position_prev_substep[slot] = bodies.position[slot]
    bodies.orientation_prev_substep[slot] = bodies.orientation[slot]


@wp.kernel(enable_backward=False)
def _articulation_fraction_kernel(
    bodies: BodyContainer,
    articulation_start: wp.array[wp.int32],
    articulation_end: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    fraction: wp.array[wp.float32],
    status: wp.array[wp.int32],
    body_budget: wp.array[wp.float32],
    body_radius: wp.array[wp.float32],
    body_blocked: wp.array[wp.int32],
    # in/out
    body_used: wp.array[wp.float32],
    # outputs
    articulation_fraction: wp.array[wp.float32],
    statistics: wp.array[wp.int32],
):
    """Take the smallest admissible motion fraction over the links of each reduced tree."""
    a = wp.tid()
    alpha = float(1.0)
    budget_alpha = float(1.0)
    for joint in range(articulation_start[a], articulation_end[a]):
        i = joint_child[joint] + 1
        link_alpha, _travel, budget_fraction = _body_alpha(
            bodies, i, fraction, status, body_budget, body_radius, body_used, body_blocked
        )
        alpha = wp.min(alpha, link_alpha)
        budget_alpha = wp.min(budget_alpha, budget_fraction)
    for joint in range(articulation_start[a], articulation_end[a]):
        i = joint_child[joint] + 1
        dx, _axis, angle = screw_motion_delta(
            bodies.position_prev_substep[i],
            bodies.orientation_prev_substep[i],
            bodies.position[i],
            bodies.orientation[i],
        )
        travel = screw_motion_travel(dx, angle, body_radius[i - 1])
        body_used[i - 1] = body_used[i - 1] + alpha * travel
    if alpha < 1.0:
        if budget_alpha < 1.0:
            wp.atomic_or(status, 0, STATUS_BUDGET_EXHAUSTED)
            wp.atomic_add(statistics, STATISTIC_BUDGET_TRUNCATIONS, 1)
        else:
            wp.atomic_add(statistics, STATISTIC_CONSTRAINT_TRUNCATIONS, 1)
    articulation_fraction[a] = alpha


@wp.kernel(enable_backward=False)
def _verify_kinematic_kernel(
    bodies: BodyContainer,
    fraction: wp.array[wp.float32],
    status: wp.array[wp.int32],
    body_budget: wp.array[wp.float32],
    body_radius: wp.array[wp.float32],
    body_used: wp.array[wp.float32],
):
    """Record kinematic substep motion and flag motion that violates a constraint or budget."""
    i = wp.tid()
    if i == 0 or bodies.motion_type[i] != MOTION_KINEMATIC:
        return
    b = i - 1
    dx, _axis, angle = screw_motion_delta(
        bodies.position_prev_substep[i],
        bodies.orientation_prev_substep[i],
        bodies.position[i],
        bodies.orientation[i],
    )
    used = body_used[b] + screw_motion_travel(dx, angle, body_radius[b])
    body_used[b] = used
    if fraction[i] < 1.0 or used > body_budget[b]:
        wp.atomic_or(status, 0, STATUS_KINEMATIC_VIOLATION)


class PhoenXPenetrationFree:
    """Per-world scratch and launches for penetration-free substep certification."""

    def __init__(self, num_bodies: int, device, body_group: np.ndarray | None = None):
        self.device = device
        self.num_bodies = int(num_bodies)
        n = max(self.num_bodies, 1)
        self.use_groups = False
        self.body_group = wp.zeros(n, dtype=wp.int32, device=device)
        self.group_alpha = wp.ones(n, dtype=wp.float32, device=device)
        self.group_velocity = wp.ones(n, dtype=wp.float32, device=device)
        self.group_budget = wp.ones(n, dtype=wp.float32, device=device)
        if body_group is not None:
            self.set_groups(body_group)
        self.articulation_fraction = None
        self.statistics = wp.zeros(STATISTIC_COUNT, dtype=wp.int32, device=device)
        """Body-substeps truncated by a constraint and by the motion budget since construction."""
        self.fraction = wp.ones(n, dtype=wp.float32, device=device)
        self.pseudo_v = wp.zeros(n, dtype=wp.vec3, device=device)
        self.pseudo_w = wp.zeros(n, dtype=wp.vec3, device=device)
        # Per body, the constraint sides that limit it, as a CSR list built once per step.
        self._row_count = wp.zeros(n + 1, dtype=wp.int32, device=device)
        self._row_cursor = wp.zeros(n + 1, dtype=wp.int32, device=device)
        self._row_start = wp.zeros(n + 1, dtype=wp.int32, device=device)
        self._rows = None

    def set_groups(self, body_group: np.ndarray) -> None:
        """Commit one common motion fraction per group of bodies joined to each other.

        Args:
            body_group: Group id per body slot (slot 0 is the world), each below the slot count.
        """
        groups = np.asarray(body_group, dtype=np.int32)
        if groups.shape != (max(self.num_bodies, 1),):
            raise ValueError(f"body_group must have shape ({max(self.num_bodies, 1)},), got {groups.shape}")
        self.body_group.assign(groups)
        # Groups of one body commit on their own; skip the extra pass when no group has two members.
        self.use_groups = bool(np.any(np.bincount(groups[1:], minlength=1) > 1)) if groups.size > 1 else False

    def check_reference(self, data: PenetrationFreeData, body_q: wp.array, bodies: BodyContainer) -> None:
        """Flag a state that does not continue from the last certified commit."""
        if data.body_count == 0:
            return
        wp.launch(
            _check_reference_kernel,
            dim=data.body_count,
            inputs=[body_q, data.body_tracked_q, bodies.motion_type],
            outputs=[data.status],
            device=self.device,
        )

    def track(self, data: PenetrationFreeData, body_q: wp.array) -> None:
        """Remember the exported poses as the start of the next certified step."""
        if data.body_count == 0:
            return
        wp.copy(data.body_tracked_q, body_q, count=data.body_count)

    def _limit(self, data: PenetrationFreeData, bodies: BodyContainer, reset: bool = True) -> None:
        if reset:
            wp.launch(_reset_fraction_kernel, dim=self.num_bodies, outputs=[self.fraction], device=self.device)
        launch_limit_motion(
            data,
            bodies.position_prev_substep,
            bodies.orientation_prev_substep,
            bodies.position,
            bodies.orientation,
            1,
            self.fraction,
        )

    def begin_step(self, data: PenetrationFreeData, bodies: BodyContainer) -> None:
        """List the limiter rows of every body; the constraint set only changes with the collision update."""
        if self.num_bodies <= 1 or data.body_count == 0:
            return
        capacity = data.constraints.body.shape[0]
        if self._rows is None or self._rows.shape[0] < 2 * capacity:
            self._rows = wp.zeros(2 * capacity, dtype=wp.int32, device=self.device)
        self._row_count.zero_()
        self._row_cursor.zero_()
        wp.launch(
            _count_body_rows_kernel,
            dim=(capacity, 2),
            inputs=[data.constraints, bodies],
            outputs=[self._row_count],
            device=self.device,
            max_blocks=data.max_blocks,
        )
        wp.utils.array_scan(self._row_count, self._row_start, inclusive=False)
        wp.launch(
            _fill_body_rows_kernel,
            dim=(capacity, 2),
            inputs=[data.constraints, bodies, self._row_start],
            outputs=[self._row_cursor, self._rows],
            device=self.device,
            max_blocks=data.max_blocks,
        )

    def limit_velocities(self, data: PenetrationFreeData, bodies: BodyContainer, dt: float, project=None) -> None:
        """Re-place the pair limits, then remove velocity that would carry dynamic features past them.

        This is a velocity-space projection onto the half-spaces in the mass metric. With ``project``,
        the limiter alternates with a projection onto the joint constraints, so a correction on one
        body reaches the bodies it is joined to instead of tearing the joint.
        """
        if self.num_bodies <= 1 or data.body_count == 0:
            return
        launch_place_limits(
            data,
            bodies.position,
            bodies.orientation,
            bodies.velocity,
            bodies.angular_velocity,
            bodies.motion_type,
            int(MOTION_KINEMATIC),
            1,
            dt,
        )
        reserve = LIMITER_RESERVE * float(data.config.tolerance)
        stages = 1
        if project is not None:
            stages = max(LIMITER_ITERATIONS // LIMITER_PROJECT_EVERY, 1)
        for stage in range(stages):
            wp.launch_tiled(
                _limit_bodies_kernel,
                dim=[self.num_bodies],
                block_dim=LIMITER_LANES,
                inputs=[
                    data.constraints,
                    bodies,
                    self._row_start,
                    self._rows,
                    float(dt),
                    reserve,
                    LIMITER_ITERATIONS // stages,
                ],
                outputs=[
                    self.pseudo_v,
                    self.pseudo_w,
                    self.fraction,
                    self.group_alpha,
                    self.group_velocity,
                    self.group_budget,
                ],
                device=self.device,
            )
            if project is not None:
                # Joints carry each limiter correction to the bodies they connect to.
                project(stage + 1 == stages)

    def constrain_dynamic(self, data: PenetrationFreeData, bodies: BodyContainer) -> None:
        """Truncate the integrated substep motion of dynamic bodies."""
        if self.num_bodies <= 1 or data.body_count == 0:
            return
        self._limit(data, bodies, reset=False)
        if self.use_groups:
            wp.launch(
                _group_fraction_kernel,
                dim=self.num_bodies,
                inputs=[
                    bodies,
                    self.fraction,
                    data.status,
                    data.body_budget,
                    data.body_radius,
                    data.body_used,
                    data.constraints.body_blocked,
                    self.body_group,
                ],
                outputs=[self.group_alpha, self.group_velocity, self.group_budget],
                device=self.device,
            )
        wp.launch(
            _commit_dynamic_kernel,
            dim=self.num_bodies,
            inputs=[
                bodies,
                self.fraction,
                data.status,
                data.body_budget,
                data.body_radius,
                data.body_used,
                data.constraints.body_blocked,
                self.pseudo_v,
                self.pseudo_w,
                self.body_group,
                self.group_alpha,
                self.group_velocity,
                self.group_budget,
                int(self.use_groups),
            ],
            outputs=[self.statistics],
            device=self.device,
        )

    def begin_reduced_substep(self, data: PenetrationFreeData, bodies: BodyContainer, reduced) -> None:
        """Remember the poses and coordinates of reduced trees before their substep integration."""
        if self.num_bodies <= 1 or data.body_count == 0:
            return
        wp.launch(
            _snapshot_articulated_kernel,
            dim=self.num_bodies,
            inputs=[bodies],
            outputs=[self.fraction],
            device=self.device,
        )
        reduced.snapshot_configuration()

    def constrain_reduced(self, data: PenetrationFreeData, bodies: BodyContainer, reduced, dt: float) -> None:
        """Certify the integrated substep of every reduced tree and republish the admissible fraction.

        All links of a tree commit one common fraction of their joint-space motion, the smallest
        any link needs. The certificate interpolates each link along the screw between its start
        and end pose, while the republished motion follows the joint-space path, so the two differ
        by the path's curvature within the substep; the tolerance reserve and the limit's slack
        absorb it.
        """
        if self.num_bodies <= 1 or data.body_count == 0:
            return
        count = int(reduced.model.articulation_count)
        if self.articulation_fraction is None or self.articulation_fraction.shape[0] < count:
            self.articulation_fraction = wp.ones(max(count, 1), dtype=wp.float32, device=self.device)
        launch_limit_motion(
            data,
            bodies.position_prev_substep,
            bodies.orientation_prev_substep,
            bodies.position,
            bodies.orientation,
            1,
            self.fraction,
        )
        wp.launch(
            _articulation_fraction_kernel,
            dim=count,
            inputs=[
                bodies,
                reduced.model.articulation_start,
                reduced.model.articulation_end,
                reduced.model.joint_child,
                self.fraction,
                data.status,
                data.body_budget,
                data.body_radius,
                data.constraints.body_blocked,
            ],
            outputs=[data.body_used, self.articulation_fraction, self.statistics],
            device=self.device,
        )
        reduced.truncate_substep(self.articulation_fraction, dt)

    def verify_kinematic(self, data: PenetrationFreeData, bodies: BodyContainer) -> None:
        """Check the interpolated substep motion of kinematic bodies."""
        if self.num_bodies <= 1 or data.body_count == 0:
            return
        self._limit(data, bodies)
        wp.launch(
            _verify_kinematic_kernel,
            dim=self.num_bodies,
            inputs=[bodies, self.fraction, data.status, data.body_budget, data.body_radius, data.body_used],
            device=self.device,
        )
