# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Penetration-free rigid-rigid motion certification.

The collision pipeline turns every rigid shape pair that could meet during the
next update into *half-space constraints*. Each constraint states that the
support of one collision feature along a fixed world direction ``n`` must stay
at or below a limit ``L``:

.. math::

    h(t) = n \\cdot c(t) + h_F(R(t)^T n) + m \\le L,

where ``c`` and ``R`` are the owning body's center-of-mass position and
orientation, ``h_F`` is the feature support function in the body frame and
``m`` is the shape margin. The two constraints of a pair use opposite
directions and limits whose difference is at most the configured tolerance, so
the pair can never overlap by more than that tolerance along ``n``. The minimum
overlap over all directions is the penetration depth, so the same bound holds
for the penetration depth.

Pairs without constraints are covered by per-body *motion budgets*. Every body
receives a budget ``beta`` and the broad phase finds all pairs whose distance
is at most ``beta_a + beta_b``. As long as no point of a body travels more than
``beta`` from the detection reference, pairs that the broad phase rejected
cannot meet.

A solver certifies a candidate motion from ``(c0, q0)`` to ``(c1, q1)`` along
the screw path that translates the center of mass linearly and rotates about a
fixed axis through it. For a feature within radius ``rho`` of the center of
mass, the height of each of its points has second derivative at most
``theta^2 rho`` along that path. Exact samples of ``h`` combined with that
curvature bound certify the whole path (see :func:`halfspace_motion_fraction`). Solvers commit only the admissible fraction
of each motion, which also keeps the accumulated travel within the budget.

This module holds solver-independent pieces: the configuration, the buffers
attached to :class:`~newton.Contacts`, the generation kernels launched by
:class:`~newton.CollisionPipeline`, and the Warp functions solvers use to limit
and commit motion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

from ..sim.enums import BodyFlags
from ..utils.heightfield import HeightfieldData, get_triangle_shape_from_heightfield
from .collision_core import get_triangle_shape_from_mesh
from .flags import ShapeFlags
from .mpr import create_solve_mpr
from .simplex_solver import create_solve_closest_distance
from .support_function import (
    TRIANGLE_PRISM_EXTRUSION,
    GenericShapeData,
    GeoTypeEx,
    SupportMapDataProvider,
    extract_shape_data,
    support_map,
)
from .types import GeoType

__all__ = [
    "ConstraintFeature",
    "Constraints",
    "PenetrationFreeConfig",
    "PenetrationFreeData",
]

# Status bits stored in ``PenetrationFreeData.status``.
STATUS_CONSTRAINT_OVERFLOW = wp.constant(1 << 0)
STATUS_WORK_OVERFLOW = wp.constant(1 << 1)
STATUS_BROAD_PHASE_OVERFLOW = wp.constant(1 << 2)
STATUS_UNSUPPORTED_GEOMETRY = wp.constant(1 << 3)
STATUS_REFERENCE_MISMATCH = wp.constant(1 << 4)
STATUS_KINEMATIC_VIOLATION = wp.constant(1 << 5)
STATUS_BUDGET_EXHAUSTED = wp.constant(1 << 6)

STATUS_FATAL_MASK = wp.constant((1 << 2) | (1 << 3) | (1 << 4))
"""Status bits after which no constraint set is complete; solvers must stop all motion.

Constraint and triangle work overflow are not fatal: they block only the
bodies of the dropped pairs (``Constraints.body_blocked``) until the next
detection.
"""

_STATUS_NAMES = {
    1 << 0: "constraint buffer overflow (affected bodies held until the next detection)",
    1 << 1: "triangle work buffer overflow (affected bodies held until the next detection)",
    1 << 2: "broad-phase pair buffer overflow",
    1 << 3: "unsupported geometry",
    1 << 4: "state does not match the detection reference",
    1 << 5: "kinematic body violated a constraint",
    1 << 6: "motion budget exhausted",
}

# Relative slack absorbing float32 roundoff in support evaluations.
_SUPPORT_RELATIVE_SLACK = wp.constant(4.0e-6)
_SUPPORT_ABSOLUTE_SLACK = wp.constant(1.0e-7)
_SMALL_ANGLE = wp.constant(1.0e-9)
# Extra separation [m] when probing an overlapping pair's closest features with GJK.
_SEPARATION_PROBE = wp.constant(1.0e-3)
_UNBOUNDED = wp.constant(1.0e30)

RESEARCH_OVERLAP = wp.constant(0.5)
"""Overlap along a pair's direction, as a fraction of the tolerance, above which placement searches a new one."""

MIN_ROOM_SHARE = wp.constant(0.25)
"""Smallest share of a pair's room a moving side receives at each placement."""

RELEASE_OVERLAP = wp.constant(0.5)
"""Overlap beyond the tolerance, as a fraction of it, at which a pair is released to the force contacts."""

MOTION_SAMPLES = wp.constant(4)
"""Number of intervals over which a substep motion's support height is certified."""

MOTION_BISECTIONS = wp.constant(8)
"""Bisection steps locating the admissible prefix of the first uncertified interval."""

TRUNCATION_BACKOFF = wp.constant(0.9)
"""Fraction of the remaining room a truncated motion may use."""

_SUPPORTED_GEO_TYPES = frozenset(
    {
        int(GeoType.PLANE),
        int(GeoType.HFIELD),
        int(GeoType.SPHERE),
        int(GeoType.CAPSULE),
        int(GeoType.ELLIPSOID),
        int(GeoType.CYLINDER),
        int(GeoType.BOX),
        int(GeoType.MESH),
        int(GeoType.CONE),
        int(GeoType.CONVEX_MESH),
        int(GeoType.TRIANGLE),
        int(GeoType.TETRAHEDRON),
    }
)


@dataclass
class PenetrationFreeConfig:
    """Configuration for penetration-free rigid-rigid collision handling.

    Passing an instance to :class:`~newton.CollisionPipeline` makes the
    pipeline produce certified half-space constraints and motion budgets in
    addition to the regular contacts. Solvers that support the mode limit every
    rigid-body position update so that no pair of colliding rigid shapes
    penetrates deeper than :attr:`tolerance`, measured along the certified
    separating direction of the pair. Solvers without support reject the
    resulting :class:`~newton.Contacts` buffer.

    The certified shapes include their :attr:`~newton.ModelBuilder.ShapeConfig.margin`.
    Real geometry therefore never overlaps (strict mode) when the two margins of
    every pair sum to at least :attr:`tolerance`: the overlap of the margin-inflated
    shapes is then at most the tolerance, so the underlying shapes keep a
    clearance of ``margin_a + margin_b - overlap >= 0``. With zero margins the
    real shapes may overlap by up to :attr:`tolerance`.

    The guarantee covers pairs that overlap by at most :attr:`tolerance` at
    detection time. A pair up to half a tolerance beyond it, such as one that
    rests at its limit and rounds past it, stays certified without room to
    approach. Pairs that already overlap more, for example bodies created
    interpenetrating, are released to the solver's contacts and counted in
    :attr:`PenetrationFreeData.recovery_count` until a later detection finds
    them within the tolerance.

    Every body is limited on its own, against its share of the room of each
    pair, so the certificate holds whatever the other bodies do. The price is
    that a limit removes velocity from one body without an opposite impulse on
    its partner: energy and momentum are not conserved while a limit acts, and
    a fast body can lose speed even while its partner recedes. Nothing changes
    for motion that stays inside the limits. Call
    :meth:`~newton.CollisionPipeline.collide` with the positive ``dt`` the
    solver advances before the next collision update; the motion budgets
    derive from it.

    :class:`~newton.solvers.SolverPhoenX` supports the mode for
    maximal-coordinate rigid bodies in every joint mode, and for
    reduced-coordinate articulations (``joint_mode="reduced"`` or
    ``"hybrid"``) with ``reduced_backend="aba"``; ``"auto"`` picks it when the
    pipeline is passed to the solver. Bodies joined to each other
    truncate together so joints do not tear.

    .. experimental::

        The penetration-free mode is experimental and its configuration may
        change without prior notice.
    """

    tolerance: float = 5.0e-3
    """Maximum penetration depth [m] permitted between two shapes.

    Choose it above the penetration the solver's contact model settles at
    under load; PhoenX contacts rest about 0.5-1 mm deep in a stack of 0.2 m
    boxes. Contacts that rest at the tolerance keep their bodies at their
    limits, where truncation slows sliding and toppling.
    """

    strict: bool = False
    """Require that real geometry can never overlap.

    The certificate bounds the overlap of margin-inflated shapes by :attr:`tolerance`. With
    ``strict`` the pipeline rejects models in which a collidable shape has a
    :attr:`~newton.ModelBuilder.ShapeConfig.margin` below half the tolerance, because the two
    margins of a pair then no longer sum to the tolerance and the underlying shapes could
    overlap. Static shapes need the margin too, since they pair with dynamic ones.
    """

    budget_velocity_scale: float = 2.0
    """Multiplier on the predicted travel ``(|v| + |omega| r) dt`` that sets each body's motion budget [unitless]."""

    min_motion_budget: float = 0.01
    """Lower bound on the motion budget of every body [m]."""

    max_motion_budget: float = 1.0
    """Upper bound on the motion budget of every body [m]."""

    max_constraints: int | None = None
    """Capacity of the half-space constraint buffer, or ``None`` to size it from the model."""

    max_triangle_work: int | None = None
    """Capacity of the mesh and heightfield triangle work buffer, or ``None`` to size it from the model."""

    def validate(self) -> None:
        """Raise :class:`ValueError` if any setting is out of range."""
        if not np.isfinite(self.tolerance) or self.tolerance < 0.0:
            raise ValueError(f"tolerance must be a non-negative finite number, got {self.tolerance!r}")
        if not np.isfinite(self.budget_velocity_scale) or self.budget_velocity_scale < 1.0:
            raise ValueError(f"budget_velocity_scale must be at least 1, got {self.budget_velocity_scale!r}")
        if not np.isfinite(self.min_motion_budget) or self.min_motion_budget <= 0.0:
            raise ValueError(f"min_motion_budget must be positive, got {self.min_motion_budget!r}")
        if not np.isfinite(self.max_motion_budget) or self.max_motion_budget < self.min_motion_budget:
            raise ValueError("max_motion_budget must be finite and at least min_motion_budget")
        for name in ("max_constraints", "max_triangle_work"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive or None, got {value!r}")


@wp.struct
class ConstraintFeature:
    """Collision feature of a half-space constraint in its body's center-of-mass frame."""

    local_pos: wp.vec3
    local_rot: wp.quat
    shape_type: int
    scale: wp.vec3
    aux: wp.vec3
    margin: float
    reach: float
    """Radius [m] about the center of mass bounding the feature minus its spherical rounding."""


@wp.struct
class Constraints:
    """Certified feature pairs of one detection.

    Pair ``c`` separates side 0 (feature ``A``) from side 1 (feature ``B``)
    along ``normal[c]``, pointing from ``A`` to ``B``. Side ``k`` must keep its
    support along its side normal (``normal`` for side 0, ``-normal`` for
    side 1) at or below ``limit[c][k]``. The two limits always sum to at most
    the tolerance, which bounds the pair's overlap along ``normal``. Static
    sides (``body = -1``) keep the fixed support ``fixed_support[c][k]``.
    """

    count: wp.array[wp.int32]
    status: wp.array[wp.int32]
    recovery_count: wp.array[wp.int32]
    body: wp.array[wp.vec2i]
    normal: wp.array[wp.vec3]
    limit: wp.array[wp.vec2]
    fixed_support: wp.array[wp.vec2]
    feature: wp.array2d[ConstraintFeature]
    body_blocked: wp.array[wp.int32]
    """Nonzero for bodies that lost a pair to a full buffer; they must not move until the next detection."""


class PenetrationFreeData:
    """Device buffers describing the certified motion limits of one detection.

    Allocated by :meth:`~newton.CollisionPipeline.contacts` when the pipeline
    has a :class:`PenetrationFreeConfig`, and refreshed by every
    :meth:`~newton.CollisionPipeline.collide`. Constraint geometry is stored in
    each body's center-of-mass frame so solvers evaluate it from their native
    center-of-mass pose without access to model shape arrays.
    """

    def __init__(self, config: PenetrationFreeConfig, body_count: int, max_constraints: int, max_work: int, device):
        self.config = config
        self.body_count = int(body_count)
        self.max_constraints = int(max_constraints)
        self.max_work = int(max_work)
        self.device = device
        sm_count = getattr(wp.get_device(device), "sm_count", 0) or 0
        self.max_blocks = 8 * sm_count if sm_count > 0 else 0
        """Grid cap for kernels sized by buffer capacity; their threads stride over mostly empty slots."""
        nb = max(self.body_count, 1)
        nw = max(self.max_work, 1)
        with wp.ScopedDevice(device):
            c = Constraints()
            c.count = wp.zeros(1, dtype=wp.int32)
            c.status = wp.zeros(1, dtype=wp.int32)
            c.recovery_count = wp.zeros(1, dtype=wp.int32)
            nc = max(self.max_constraints, 1)
            c.body = wp.zeros(nc, dtype=wp.vec2i)
            c.normal = wp.zeros(nc, dtype=wp.vec3)
            c.limit = wp.zeros(nc, dtype=wp.vec2)
            c.fixed_support = wp.zeros(nc, dtype=wp.vec2)
            c.feature = wp.zeros((nc, 2), dtype=ConstraintFeature)
            c.body_blocked = wp.zeros(nb, dtype=wp.int32)
            self.constraints = c
            # Triangle work lists: (pair, source triangle, source is shape b, other triangle).
            self.work_count = wp.zeros(2, dtype=wp.int32)
            self.work_items = wp.zeros(nw, dtype=wp.vec4i)
            self.work_pairs = wp.zeros(nw, dtype=wp.vec4i)

            self.body_tracked_q = wp.zeros(nb, dtype=wp.transform)
            """Body origin poses last committed by the consuming solver; detection resets them."""
            self.body_budget = wp.zeros(nb, dtype=wp.float32)
            """Maximum travel [m] of any point of the body since detection."""
            self.body_radius = wp.zeros(nb, dtype=wp.float32)
            """Radius [m] about the center of mass enclosing every collision shape of the body."""
            self.body_used = wp.zeros(nb, dtype=wp.float32)
            """Accumulated travel bound [m] committed since detection."""

    @property
    def status(self) -> wp.array:
        """Bit mask of ``STATUS_*`` flags raised since the last detection."""
        return self.constraints.status

    @property
    def constraint_count(self) -> wp.array:
        """Number of emitted feature pairs; on overflow it stops near capacity and :attr:`status` reports it."""
        return self.constraints.count

    @property
    def recovery_count(self) -> wp.array:
        """Number of feature pairs released because they overlapped by more than the tolerance."""
        return self.constraints.recovery_count

    def reset(self) -> None:
        """Clear the counters before a detection."""
        self.constraints.count.zero_()
        self.constraints.status.zero_()
        self.constraints.recovery_count.zero_()
        self.constraints.body_blocked.zero_()
        self.work_count.zero_()

    def status_messages(self) -> list[str]:
        """Return readable descriptions of the raised status bits. Synchronizes with the device."""
        status = int(self.status.numpy()[0])
        return [name for bit, name in _STATUS_NAMES.items() if status & bit]


def penetration_free_capacities(model, config: PenetrationFreeConfig) -> tuple[int, int]:
    """Return default ``(max_constraints, max_triangle_work)`` capacities for ``model``.

    Triangle pairs dominate mesh-heavy scenes, so the defaults grow with the
    number of triangles on moving mesh shapes.
    """
    shape_body = model.shape_body.numpy() if model.shape_count else []
    shape_type = model.shape_type.numpy() if model.shape_count else []
    moving_triangles = sum(
        len(src.indices) // 3
        for src, t, b in zip(model.shape_source, shape_type, shape_body, strict=False)
        if int(t) == int(GeoType.MESH) and int(b) >= 0 and src is not None
    )
    default = max(4096, 128 * int(model.shape_count), 128 * moving_triangles)
    return int(config.max_constraints or default), int(config.max_triangle_work or default)


def validate_penetration_free_model(model, config: PenetrationFreeConfig | None = None) -> None:
    """Raise :class:`ValueError` if ``model`` contains collision geometry the mode cannot certify.

    With ``config.strict`` every collidable shape must also carry a margin of at least half the tolerance.
    """
    if model.shape_count == 0:
        return
    shape_margin = model.shape_margin.numpy()
    shape_type = model.shape_type.numpy()
    shape_body = model.shape_body.numpy()
    shape_scale = model.shape_scale.numpy()
    shape_flags = model.shape_flags.numpy()
    for s in range(int(model.shape_count)):
        if not (int(shape_flags[s]) & int(ShapeFlags.COLLIDE_SHAPES)):
            continue
        t = int(shape_type[s])
        if t not in _SUPPORTED_GEO_TYPES:
            raise ValueError(f"penetration-free collisions do not support shape {s} of type {GeoType(t).name}")
        infinite_plane = t == int(GeoType.PLANE) and shape_scale[s][0] == 0.0 and shape_scale[s][1] == 0.0
        if infinite_plane and int(shape_body[s]) >= 0:
            raise ValueError(f"penetration-free collisions require infinite plane shape {s} to be static")
        if config is not None and config.strict and float(shape_margin[s]) < 0.5 * config.tolerance * (1.0 - 1.0e-5):
            raise ValueError(
                f"strict penetration-free collisions require every shape margin to be at least half the tolerance "
                f"({0.5 * config.tolerance:g} m); shape {s} has margin {float(shape_margin[s]):g} m"
            )


# ---------------------------------------------------------------------------
# Motion certification shared by solvers
# ---------------------------------------------------------------------------


@wp.func
def screw_motion_delta(x0: wp.vec3, q0: wp.quat, x1: wp.vec3, q1: wp.quat):
    """Return ``(dx, axis, angle)`` of the screw path from ``(x0, q0)`` to ``(x1, q1)``.

    The path translates the center of mass linearly and rotates by the
    shortest arc about a fixed world axis through it, so ``angle`` lies in
    ``[0, pi]``.
    """
    dq = q1 * wp.quat_inverse(q0)
    if dq[3] < 0.0:
        dq = -dq
    xyz = wp.vec3(dq[0], dq[1], dq[2])
    s = wp.length(xyz)
    axis = wp.vec3(1.0, 0.0, 0.0)
    angle = float(0.0)
    if s > _SMALL_ANGLE:
        axis = xyz / s
        angle = 2.0 * wp.atan2(s, wp.clamp(dq[3], -1.0, 1.0))
    return x1 - x0, axis, angle


@wp.func
def screw_motion_interpolate(x0: wp.vec3, q0: wp.quat, dx: wp.vec3, axis: wp.vec3, angle: float, alpha: float):
    """Return the pose at fraction ``alpha`` of a screw path from :func:`screw_motion_delta`."""
    q = wp.normalize(wp.quat_from_axis_angle(axis, alpha * angle) * q0)
    return x0 + alpha * dx, q


@wp.func
def screw_motion_travel(dx: wp.vec3, angle: float, radius: float) -> float:
    """Return an upper bound [m] on the travel of any point within ``radius`` of the center of mass."""
    return wp.length(dx) + radius * angle


@wp.func
def motion_budget_fraction(used: float, budget: float, travel: float) -> float:
    """Return the largest fraction of a motion with bound ``travel`` that keeps ``used`` within ``budget``."""
    if travel <= 0.0:
        return 1.0
    return wp.clamp((budget - used) / travel, 0.0, 1.0)


@wp.func
def _support(geom: GenericShapeData, rot: wp.quat, direction: wp.vec3) -> float:
    """Return ``max_x dot(direction, x)`` over a shape rotated by ``rot`` about its origin."""
    d_local = wp.quat_rotate_inv(rot, direction)
    return wp.dot(support_map(geom, d_local, SupportMapDataProvider()), d_local)


@wp.func
def _feature_geom(f: ConstraintFeature) -> GenericShapeData:
    geom = GenericShapeData()
    geom.shape_type = f.shape_type
    geom.scale = f.scale
    geom.auxiliary = f.aux
    return geom


@wp.func
def feature_support_slack(f: ConstraintFeature) -> float:
    """Return the direction-independent support roundoff allowance [m]."""
    magnitude = wp.length(f.local_pos) + f.reach + wp.length(f.scale) + wp.abs(f.margin)
    return _SUPPORT_RELATIVE_SLACK * magnitude + _SUPPORT_ABSOLUTE_SLACK


@wp.func
def feature_support(f: ConstraintFeature, direction_body: wp.vec3) -> float:
    """Return the feature's support along a body-frame direction, relative to the center of mass.

    Includes the margin and a conservative float32 roundoff slack.
    """
    value = wp.dot(direction_body, f.local_pos) + _support(_feature_geom(f), f.local_rot, direction_body) + f.margin
    return value + feature_support_slack(f)


@wp.func
def feature_support_point(f: ConstraintFeature, direction_body: wp.vec3) -> wp.vec3:
    """Return a feature point of maximal support along a body-frame direction, relative to the center of mass."""
    d_local = wp.quat_rotate_inv(f.local_rot, direction_body)
    p = support_map(_feature_geom(f), d_local, SupportMapDataProvider())
    return f.local_pos + wp.quat_rotate(f.local_rot, p) + direction_body * f.margin


@wp.func
def _feature_height(
    f: ConstraintFeature, normal: wp.vec3, x0: wp.vec3, q0: wp.quat, dx: wp.vec3, axis: wp.vec3, angle: float, t: float
) -> float:
    """Return the feature's world support along ``normal`` at fraction ``t`` of a screw motion."""
    x, q = screw_motion_interpolate(x0, q0, dx, axis, angle, t)
    return wp.dot(normal, x) + feature_support(f, wp.quat_rotate_inv(q, normal))


@wp.func
def halfspace_motion_fraction(
    f: ConstraintFeature,
    normal: wp.vec3,
    limit: float,
    x0: wp.vec3,
    q0: wp.quat,
    dx: wp.vec3,
    axis: wp.vec3,
    angle: float,
) -> float:
    """Return the admissible fraction of a screw motion for one half-space constraint.

    Along the screw path, the height ``n . x(t)`` of every feature point within
    ``rho`` of the center of mass has second derivative at most
    ``M = theta^2 rho`` (translation is linear in ``t``). The support height
    ``h(t)`` is their maximum, so on an interval of length ``s`` it is bounded
    by the larger endpoint value plus ``M s^2 / 8``. ``h`` is evaluated exactly
    at :data:`MOTION_SAMPLES` + 1 fractions; the first interval that may exceed
    ``limit`` is bisected, aiming at :data:`TRUNCATION_BACKOFF` of the
    remaining room so truncated bodies keep slack for later motion.

    A feature that starts at or above its limit, such as a pair that already
    overlapped by more than the tolerance at detection, may move as long as
    its sampled heights never rise above ``h(0)``. Between samples it may then
    exceed ``h(0)`` by at most ``M delta^2 / 8``, a second-order excursion that
    does not accumulate because every substep restarts from exact heights.
    Without this, any rotation would freeze such a feature permanently.
    """
    curvature = 0.125 * angle * angle * f.reach
    h_start = _feature_height(f, normal, x0, q0, dx, axis, angle, 0.0)
    bound = limit
    if h_start >= limit:
        bound = h_start
        curvature = 0.0
    delta = 1.0 / float(MOTION_SAMPLES)
    h_prev = h_start
    for i in range(MOTION_SAMPLES):
        t0 = float(i) * delta
        h_next = _feature_height(f, normal, x0, q0, dx, axis, angle, t0 + delta)
        if wp.max(h_prev, h_next) + curvature * delta * delta > bound:
            target = h_prev + TRUNCATION_BACKOFF * (bound - h_prev)
            lo = float(0.0)
            hi = delta
            for _ in range(MOTION_BISECTIONS):
                mid = 0.5 * (lo + hi)
                h_mid = _feature_height(f, normal, x0, q0, dx, axis, angle, t0 + mid)
                if wp.max(h_prev, h_mid) + curvature * mid * mid <= target:
                    lo = mid
                else:
                    hi = mid
            return t0 + lo
        h_prev = h_next
    return 1.0


@wp.func
def side_normal(constraints: Constraints, c: int, side: int) -> wp.vec3:
    """Return the world direction along which side ``side`` of pair ``c`` must keep its support bounded."""
    if side == 0:
        return constraints.normal[c]
    return -constraints.normal[c]


@wp.func
def pair_count(constraints: Constraints) -> int:
    return wp.min(constraints.count[0], constraints.body.shape[0])


@wp.kernel(enable_backward=False)
def place_limits_kernel(
    constraints: Constraints,
    positions: wp.array[wp.vec3],
    orientations: wp.array[wp.quat],
    velocities: wp.array[wp.vec3],
    angular_velocities: wp.array[wp.vec3],
    motion_type: wp.array[wp.int32],
    prescribed: int,
    slot_offset: int,
    tolerance: float,
    dt: float,
):
    """Re-certify each pair's direction at the current poses and re-divide its room.

    The new direction is the best of the current separating directions and
    the previous one, so the overlap along it never exceeds the overlap the
    previous limits allowed. The room ``tolerance - overlap`` then goes to the
    sides in proportion to their approach speeds, so a side moving away or
    sliding along the plane is never truncated. A prescribed side (slots whose
    ``motion_type`` equals ``prescribed``) facing a moving one acts as a moving
    wall: it is granted its predicted travel over ``dt`` and the other side
    must keep clear of it. Overlap far beyond the tolerance releases the pair.
    """
    c = wp.tid()
    if c >= pair_count(constraints):
        return
    bodies = constraints.body[c]
    posed_a = _posed_feature(constraints.feature[c, 0], wp.vec3(0.0), wp.quat_identity())
    posed_b = _posed_feature(constraints.feature[c, 1], wp.vec3(0.0), wp.quat_identity())
    if bodies[0] >= 0:
        slot = bodies[0] + slot_offset
        posed_a = _posed_feature(constraints.feature[c, 0], positions[slot], orientations[slot])
    if bodies[1] >= 0:
        slot = bodies[1] + slot_offset
        posed_b = _posed_feature(constraints.feature[c, 1], positions[slot], orientations[slot])
    # A direction only needs replacing once it leaves little room. Search when
    # the pair overlaps along it by more than half the tolerance.
    normal = constraints.normal[c]
    if _world_support(posed_a, normal) + _world_support(posed_b, -normal) > RESEARCH_OVERLAP * tolerance:
        normal, _s_a, _s_b = _best_direction(posed_a, posed_b, normal, tolerance)
        constraints.normal[c] = normal

    height = wp.vec2(0.0)
    approach = wp.vec2(0.0)
    for side in range(2):
        n = side_normal(constraints, c, side)
        f = constraints.feature[c, side]
        b = bodies[side]
        if b < 0:
            if _is_infinite_plane(_feature_geom(f)) != 0:
                height[side] = constraints.fixed_support[c][side]
            else:
                height[side] = feature_support(f, n)
        else:
            slot = b + slot_offset
            q = orientations[slot]
            n_body = wp.quat_rotate_inv(q, n)
            height[side] = wp.dot(n, positions[slot]) + feature_support(f, n_body)
            r = wp.quat_rotate(q, feature_support_point(f, n_body))
            speed = wp.dot(n, velocities[slot] + wp.cross(angular_velocities[slot], r))
            approach[side] = wp.max(speed, 0.0)
    room = tolerance - height[0] - height[1]
    if room < -RELEASE_OVERLAP * tolerance:
        # Overlap far beyond the tolerance cannot come from certified motion,
        # only from prescribed motion or a reset; release the pair.
        constraints.limit[c] = wp.vec2(_UNBOUNDED, _UNBOUNDED)
        return
    room = wp.max(room, 0.0)
    share = 0.5
    if bodies[0] < 0:
        share = 0.0
    elif bodies[1] < 0:
        share = 1.0
    elif approach[0] + approach[1] > 0.0:
        # Each moving side keeps a quarter of the room: a side at rest must be
        # able to start moving, or the other side's jitter would pin it.
        share = MIN_ROOM_SHARE + (1.0 - 2.0 * MIN_ROOM_SHARE) * approach[0] / (approach[0] + approach[1])
    limit = wp.vec2(height[0] + share * room, height[1] + (1.0 - share) * room)
    if bodies[0] >= 0 and bodies[1] >= 0:
        prescribed_a = motion_type[bodies[0] + slot_offset] == prescribed
        prescribed_b = motion_type[bodies[1] + slot_offset] == prescribed
        if prescribed_a != prescribed_b:
            p = 0
            if prescribed_b:
                p = 1
            # The prescribed side keeps its predicted travel plus the usual
            # minimum share of the room left after it.
            travel = dt * approach[p]
            limit[p] = height[p] + travel + MIN_ROOM_SHARE * wp.max(room - travel, 0.0)
            limit[1 - p] = tolerance - limit[p]
    constraints.limit[c] = limit


def launch_place_limits(
    data: PenetrationFreeData,
    positions: wp.array,
    orientations: wp.array,
    velocities: wp.array,
    angular_velocities: wp.array,
    motion_type: wp.array,
    prescribed: int,
    slot_offset: int,
    dt: float,
) -> None:
    """Re-place every pair's limits at the given center-of-mass poses and velocities.

    Call once per position update of length ``dt``, before limiting the
    motion; see :func:`place_limits_kernel`.
    """
    wp.launch(
        place_limits_kernel,
        dim=data.constraints.body.shape[0],
        inputs=[
            data.constraints,
            positions,
            orientations,
            velocities,
            angular_velocities,
            motion_type,
            int(prescribed),
            int(slot_offset),
            float(data.config.tolerance),
            float(dt),
        ],
        device=data.device,
        max_blocks=data.max_blocks,
    )


@wp.kernel(enable_backward=False)
def limit_motion_kernel(
    constraints: Constraints,
    position_start: wp.array[wp.vec3],
    orientation_start: wp.array[wp.quat],
    position_end: wp.array[wp.vec3],
    orientation_end: wp.array[wp.quat],
    slot_offset: int,
    # output
    fraction: wp.array[wp.float32],
):
    """Lower each body's admissible fraction by every pair side it owns.

    Body poses are center-of-mass poses in the solver's slot layout, where
    Newton body ``b`` lives in slot ``b + slot_offset``. ``fraction`` must be
    initialized to ``1`` before the launch.
    """
    c, side = wp.tid()
    if c >= pair_count(constraints):
        return
    b = constraints.body[c][side]
    if b < 0:
        return
    slot = b + slot_offset
    x0 = position_start[slot]
    q0 = orientation_start[slot]
    dx, axis, angle = screw_motion_delta(x0, q0, position_end[slot], orientation_end[slot])
    t = halfspace_motion_fraction(
        constraints.feature[c, side],
        side_normal(constraints, c, side),
        constraints.limit[c][side],
        x0,
        q0,
        dx,
        axis,
        angle,
    )
    if t < 1.0:
        wp.atomic_min(fraction, slot, t)


def launch_limit_motion(
    data: PenetrationFreeData,
    position_start: wp.array,
    orientation_start: wp.array,
    position_end: wp.array,
    orientation_end: wp.array,
    slot_offset: int,
    fraction: wp.array,
) -> None:
    """Lower ``fraction`` per body slot so the motion start -> end respects every constraint.

    ``fraction`` must be initialized to ``1`` by the caller, which applies
    budgets and commits the motion in its native representation.
    """
    wp.launch(
        limit_motion_kernel,
        dim=(data.constraints.body.shape[0], 2),
        inputs=[data.constraints, position_start, orientation_start, position_end, orientation_end, int(slot_offset)],
        outputs=[fraction],
        device=data.device,
        max_blocks=data.max_blocks,
    )


# ---------------------------------------------------------------------------
# Generation (collision pipeline)
# ---------------------------------------------------------------------------

_solve_gjk = create_solve_closest_distance(support_map)
_solve_mpr = create_solve_mpr(support_map)


@wp.struct
class GenerationScene:
    """Read-only inputs of the constraint generation kernels."""

    pairs: wp.array[wp.vec2i]
    pair_count: wp.array[wp.int32]
    shape_count: int
    tolerance: float
    geom_transform: wp.array[wp.transform]
    geom_data: wp.array[wp.vec4]
    shape_type: wp.array[int]
    shape_source_ptr: wp.array[wp.uint64]
    shape_body: wp.array[int]
    shape_aabb_lower_local: wp.array[wp.vec3]
    shape_aabb_upper_local: wp.array[wp.vec3]
    aabb_lower: wp.array[wp.vec3]
    aabb_upper: wp.array[wp.vec3]
    shape_gap: wp.array[float]
    heightfield_index: wp.array[wp.int32]
    heightfield_data: wp.array[HeightfieldData]
    heightfield_elevations: wp.array[wp.float32]
    body_q: wp.array[wp.transform]
    body_com: wp.array[wp.vec3]
    body_budget: wp.array[wp.float32]


@wp.struct
class _Feature:
    """A convex feature in world space plus its body-frame constraint descriptor."""

    geom: GenericShapeData
    pos: wp.vec3
    rot: wp.quat
    body: int
    budget: float
    infinite_plane: int
    face_normal: wp.vec3
    """Outward unit normal of a triangle feature, zero for other features."""
    local: ConstraintFeature


@wp.func
def _shape_core_radius(geom: GenericShapeData, local_aabb_lower: wp.vec3, local_aabb_upper: wp.vec3) -> float:
    """Return the radius about the shape origin of the shape minus its spherical rounding."""
    t = geom.shape_type
    s = geom.scale
    if t == GeoType.SPHERE:
        return 0.0
    if t == GeoType.CAPSULE:
        return s[1]
    if t == GeoType.ELLIPSOID:
        return wp.max(s[0], wp.max(s[1], s[2]))
    if t == GeoType.CYLINDER:
        radius = s[0]
        if s[2] >= s[1] and s[2] > 0.0:
            radius += (s[1] * s[1]) / (s[2] + wp.sqrt(s[2] * s[2] - s[1] * s[1]))
        return wp.sqrt(radius * radius + s[1] * s[1])
    if t == GeoType.CONE or t == GeoType.PLANE:
        return wp.sqrt(s[0] * s[0] + s[1] * s[1])
    if t == GeoType.BOX:
        return wp.length(s)
    if t == GeoType.TRIANGLE or t == GeoType.TETRAHEDRON:
        return wp.max(wp.max(s[0], wp.sqrt(s[1] * s[1] + s[2] * s[2])), wp.length(geom.auxiliary))
    return wp.length(wp.max(wp.abs(local_aabb_lower), wp.abs(local_aabb_upper)))


@wp.func
def _is_infinite_plane(geom: GenericShapeData) -> int:
    if geom.shape_type == GeoType.PLANE and geom.scale[0] == 0.0 and geom.scale[1] == 0.0:
        return 1
    return 0


@wp.func
def _face_normal(geom: GenericShapeData, rot: wp.quat) -> wp.vec3:
    """Return the outward unit normal of a mesh or heightfield triangle, zero for other features."""
    if geom.shape_type != GeoTypeEx.TRIANGLE and geom.shape_type != GeoTypeEx.TRIANGLE_PRISM:
        return wp.vec3(0.0)
    face = wp.cross(geom.scale, geom.auxiliary)
    if wp.length(face) <= 0.0:
        return wp.vec3(0.0)
    return wp.quat_rotate(rot, wp.normalize(face))


@wp.func
def _posed_feature(f: ConstraintFeature, x: wp.vec3, q: wp.quat) -> _Feature:
    """Return a constraint feature placed at the center-of-mass pose ``(x, q)`` of its body."""
    p = _Feature()
    p.geom = _feature_geom(f)
    p.pos = x + wp.quat_rotate(q, f.local_pos)
    p.rot = q * f.local_rot
    p.infinite_plane = _is_infinite_plane(p.geom)
    p.face_normal = _face_normal(p.geom, p.rot)
    p.local = f
    return p


@wp.func
def _make_feature(
    scene: GenerationScene, shape: int, geom: GenericShapeData, pos: wp.vec3, rot: wp.quat, core_radius: float
) -> _Feature:
    """Attach the owning body's frame, budget and margin to a world-space feature."""
    f = _Feature()
    f.geom = geom
    f.pos = pos
    f.rot = rot
    b = scene.shape_body[shape]
    f.body = b
    f.budget = 0.0
    com = wp.vec3(0.0)
    rb = wp.quat_identity()
    if b >= 0:
        f.budget = scene.body_budget[b]
        X = scene.body_q[b]
        com = wp.transform_point(X, scene.body_com[b])
        rb = wp.transform_get_rotation(X)
    f.infinite_plane = _is_infinite_plane(geom)
    f.face_normal = _face_normal(geom, rot)
    local = ConstraintFeature()
    local.local_pos = wp.quat_rotate_inv(rb, pos - com)
    local.local_rot = wp.quat_inverse(rb) * rot
    local.shape_type = geom.shape_type
    local.scale = geom.scale
    local.aux = geom.auxiliary
    local.margin = scene.geom_data[shape][3]
    local.reach = wp.length(local.local_pos) + core_radius
    f.local = local
    return f


@wp.func
def _shape_feature(scene: GenerationScene, shape: int) -> _Feature:
    pos, rot, geom, _scale, _margin = extract_shape_data(
        shape, scene.geom_transform, scene.shape_type, scene.geom_data, scene.shape_source_ptr
    )
    core = _shape_core_radius(geom, scene.shape_aabb_lower_local[shape], scene.shape_aabb_upper_local[shape])
    return _make_feature(scene, shape, geom, pos, rot, core)


@wp.func
def _triangle_feature(scene: GenerationScene, shape: int, tri: int) -> _Feature:
    """Return a mesh triangle, or a heightfield cell's solid triangle prism, as a convex feature."""
    X_ws = scene.geom_transform[shape]
    geom = GenericShapeData()
    v0 = wp.vec3(0.0)
    rot = wp.quat_identity()
    extrusion = float(0.0)
    if scene.shape_type[shape] == GeoType.HFIELD:
        hfd = scene.heightfield_data[scene.heightfield_index[shape]]
        geom, v0 = get_triangle_shape_from_heightfield(hfd, scene.heightfield_elevations, X_ws, tri)
        rot = wp.transform_get_rotation(X_ws)
        extrusion = TRIANGLE_PRISM_EXTRUSION
    else:
        data = scene.geom_data[shape]
        geom, v0 = get_triangle_shape_from_mesh(
            scene.shape_source_ptr[shape], wp.vec3(data[0], data[1], data[2]), X_ws, tri
        )
    # Core radius about the feature origin v0, which _make_feature offsets by |v0 - com|.
    down = wp.vec3(0.0, 0.0, -extrusion)
    core = wp.max(
        wp.max(wp.length(geom.scale), wp.length(geom.auxiliary)),
        wp.max(wp.length(down), wp.max(wp.length(geom.scale + down), wp.length(geom.auxiliary + down))),
    )
    return _make_feature(scene, shape, geom, v0, rot, core)


@wp.func
def _world_support(f: _Feature, direction: wp.vec3) -> float:
    """Return ``max_x dot(direction, x)`` over the feature in its world pose, margin included."""
    return wp.dot(direction, f.pos) + _support(f.geom, f.rot, direction) + f.local.margin


@wp.func
def _block_bodies(body_a: int, body_b: int, out: Constraints):
    if body_a >= 0:
        out.body_blocked[body_a] = 1
    if body_b >= 0:
        out.body_blocked[body_b] = 1


@wp.func
def _emit_pair(a: _Feature, b: _Feature, normal: wp.vec3, height: wp.vec2, limit: wp.vec2, out: Constraints):
    if (a.body >= 0 and a.infinite_plane != 0) or (b.body >= 0 and b.infinite_plane != 0):
        wp.atomic_or(out.status, 0, STATUS_UNSUPPORTED_GEOMETRY)
        return
    # Once full, the buffer stops counting, so the int32 counter cannot wrap to a negative index.
    idx = out.body.shape[0]
    if out.count[0] < out.body.shape[0]:
        idx = wp.atomic_add(out.count, 0, 1)
    if idx >= out.body.shape[0]:
        wp.atomic_or(out.status, 0, STATUS_CONSTRAINT_OVERFLOW)
        _block_bodies(a.body, b.body, out)
        return
    out.body[idx] = wp.vec2i(a.body, b.body)
    out.normal[idx] = normal
    out.limit[idx] = limit
    out.fixed_support[idx] = height
    out.feature[idx, 0] = a.local
    out.feature[idx, 1] = b.local


@wp.func
def _best_direction(a: _Feature, b: _Feature, hint: wp.vec3, tolerance: float):
    """Return ``(normal, s_a, s_b)``: the direction from ``A`` to ``B`` with the largest separation.

    ``s_a`` is ``A``'s upper and ``s_b`` is ``B``'s lower support along it.
    Candidates are the GJK/MPR direction, a GJK refinement of shallow
    overlaps, triangle face normals, and ``hint`` (an earlier certified
    direction, so re-certification never increases the overlap). When no
    candidate separates the pair by more than the tolerance, a face normal
    that separates within it wins: along it the overlap bounds how deep the
    other feature's vertices sink below the surface, which a lateral
    direction would not.
    """
    if a.infinite_plane != 0:
        # An infinite plane is a half-space; its support along its own normal is its offset.
        normal = wp.quat_rotate(a.rot, wp.vec3(0.0, 0.0, 1.0))
        return normal, wp.dot(normal, a.pos) + a.local.margin, -_world_support(b, -normal)
    if b.infinite_plane != 0:
        normal = -wp.quat_rotate(b.rot, wp.vec3(0.0, 0.0, 1.0))
        return normal, _world_support(a, normal), wp.dot(normal, b.pos) - b.local.margin

    provider = SupportMapDataProvider()
    overlap, _gjk_distance, _gjk_point, n = _solve_gjk(a.geom, b.geom, a.rot, b.rot, a.pos, b.pos, 0.0, provider)
    refined = wp.vec3(0.0)
    if overlap:
        _hit, signed_distance, _mpr_point, n_mpr = _solve_mpr(a.geom, b.geom, a.rot, b.rot, a.pos, b.pos, 0.0, provider)
        n = n_mpr
        # MPR normals of shallow overlaps are approximate. Separate B along
        # the estimate and let exact GJK find the closest features.
        if wp.length(n) > 0.5:
            shift = wp.normalize(n) * (2.0 * wp.max(-signed_distance, 0.0) + _SEPARATION_PROBE)
            separated, _d, _p, n_sep = _solve_gjk(a.geom, b.geom, a.rot, b.rot, a.pos, b.pos + shift, 0.0, provider)
            if not separated:
                refined = n_sep
    if wp.length(n) <= 0.5:
        # The direction between the features, normalized: the length test below rejects short vectors.
        n = b.pos - a.pos
        if wp.length(n) > 1.0e-9:
            n = wp.normalize(n)

    normal = wp.vec3(0.0, 0.0, 1.0)
    s_a = float(0.0)
    s_b = float(0.0)
    best_gap = float(-1.0e30)
    face_normal = wp.vec3(0.0)
    face_a = float(0.0)
    face_b = float(0.0)
    best_face_gap = float(-1.0e30)
    for k in range(7):
        candidate = n
        if k == 2 or k == 3:
            candidate = refined
        elif k == 4:
            candidate = a.face_normal
        elif k == 5:
            candidate = -b.face_normal
        elif k == 6:
            candidate = hint
        if wp.length(candidate) > 0.5:
            candidate = wp.normalize(candidate)
            if k == 1 or k == 3:
                candidate = -candidate
            c_a = _world_support(a, candidate)
            c_b = -_world_support(b, -candidate)
            gap = c_b - c_a
            if gap > best_gap:
                best_gap = gap
                normal = candidate
                s_a = c_a
                s_b = c_b
            if (k == 4 or k == 5) and gap > best_face_gap:
                best_face_gap = gap
                face_normal = candidate
                face_a = c_a
                face_b = c_b
    # Only touching or crossing triangles need the face normal; a clearly
    # separating direction must stay free, or a triangle could never move past
    # the infinite extension of a face it is beside.
    if best_gap <= tolerance and best_face_gap >= -tolerance:
        return face_normal, face_a, face_b
    return normal, s_a, s_b


@wp.func
def _process_feature_pair(a: _Feature, b: _Feature, tolerance: float, out: Constraints):
    """Certify a direction separating two convex features and emit them as a pair.

    The initial limits split the clearance along the direction in proportion
    to the bodies' motion budgets; solvers re-place them every update.
    """
    if (a.body < 0 and b.body < 0) or (a.infinite_plane != 0 and b.infinite_plane != 0):
        return
    normal, s_a, s_b = _best_direction(a, b, wp.vec3(0.0), tolerance)
    gap = s_b - s_a
    if gap > a.budget + b.budget:
        return  # The motion budgets alone keep this pair apart.
    available = gap + tolerance
    if available < -RELEASE_OVERLAP * tolerance:
        # Released to the force contacts until a later detection certifies it again. A pair a little
        # beyond the tolerance, such as one that rests exactly at its limit and rounds past it, stays
        # certified without room, the same slack that re-placing the limits grants.
        wp.atomic_add(out.recovery_count, 0, 1)
        return
    available = wp.max(available, 0.0)
    w_a = float(0.5)
    if a.budget + b.budget > 0.0:
        w_a = a.budget / (a.budget + b.budget)
    height = wp.vec2(s_a, -s_b)
    _emit_pair(a, b, normal, height, height + wp.vec2(w_a * available, (1.0 - w_a) * available), out)


@wp.func
def _is_triangle_source(t: int) -> bool:
    return t == GeoType.MESH or t == GeoType.HFIELD


@wp.func
def _push_work(
    scene: GenerationScene,
    items: wp.array[wp.vec4i],
    counts: wp.array[wp.int32],
    list_id: int,
    item: wp.vec4i,
    out: Constraints,
):
    # Once full, a list stops counting: dense meshes push billions of overflowing items in
    # one detection, and an int32 counter that wraps to a negative index writes out of bounds.
    idx = items.shape[0]
    if counts[list_id] < items.shape[0]:
        idx = wp.atomic_add(counts, list_id, 1)
    if idx >= items.shape[0]:
        wp.atomic_or(out.status, 0, STATUS_WORK_OVERFLOW)
        pair = scene.pairs[item[0]]
        _block_bodies(scene.shape_body[pair[0]], scene.shape_body[pair[1]], out)
        return
    items[idx] = item


@wp.func
def _enumerate_triangles(
    scene: GenerationScene,
    shape: int,
    lower: wp.vec3,
    upper: wp.vec3,
    item: wp.vec4i,
    slot: int,
    items: wp.array[wp.vec4i],
    counts: wp.array[wp.int32],
    list_id: int,
    out: Constraints,
):
    """Push ``item`` with component ``slot`` set to every triangle of ``shape`` overlapping a world AABB."""
    X_inv = wp.transform_inverse(scene.geom_transform[shape])
    is_heightfield = scene.shape_type[shape] == GeoType.HFIELD
    data = scene.geom_data[shape]
    scale = wp.vec3(1.0)
    if not is_heightfield:
        scale = wp.vec3(data[0], data[1], data[2])
    lo = wp.vec3(1.0e30)
    hi = wp.vec3(-1.0e30)
    for i in range(8):
        corner = lower
        if (i & 1) != 0:
            corner[0] = upper[0]
        if (i & 2) != 0:
            corner[1] = upper[1]
        if (i & 4) != 0:
            corner[2] = upper[2]
        p = wp.cw_div(wp.transform_point(X_inv, corner), scale)
        lo = wp.min(lo, p)
        hi = wp.max(hi, p)

    if is_heightfield:
        hfd = scene.heightfield_data[scene.heightfield_index[shape]]
        # Terrain is solid below its surface, so only its top bounds the query.
        if hfd.nrow <= 1 or hfd.ncol <= 1 or lo[2] > hfd.max_z:
            return
        if hi[0] < -hfd.hx or lo[0] > hfd.hx or hi[1] < -hfd.hy or lo[1] > hfd.hy:
            return
        dx = 2.0 * hfd.hx / float(hfd.ncol - 1)
        dy = 2.0 * hfd.hy / float(hfd.nrow - 1)
        c0 = wp.max(int(wp.floor((lo[0] + hfd.hx) / dx)), 0)
        c1 = wp.min(int(wp.floor((hi[0] + hfd.hx) / dx)), hfd.ncol - 2)
        r0 = wp.max(int(wp.floor((lo[1] + hfd.hy) / dy)), 0)
        r1 = wp.min(int(wp.floor((hi[1] + hfd.hy) / dy)), hfd.nrow - 2)
        for row in range(r0, r1 + 1):
            for col in range(c0, c1 + 1):
                for sub in range(2):
                    item[slot] = (row * (hfd.ncol - 1) + col) * 2 + sub
                    _push_work(scene, items, counts, list_id, item, out)
    else:
        query = wp.mesh_query_aabb(scene.shape_source_ptr[shape], lo, hi)
        tri = int(0)
        while wp.mesh_query_aabb_next(query, tri):
            item[slot] = tri
            _push_work(scene, items, counts, list_id, item, out)


@wp.func
def _pair_shapes(scene: GenerationScene, item: wp.vec4i):
    """Return ``(source, other)`` shapes of a triangle work item."""
    pair = scene.pairs[item[0]]
    if item[2] != 0:
        return pair[1], pair[0]
    return pair[0], pair[1]


@wp.func
def _shape_budget(scene: GenerationScene, shape: int) -> float:
    b = scene.shape_body[shape]
    if b < 0:
        return 0.0
    return scene.body_budget[b]


@wp.func
def _search_growth(scene: GenerationScene, shape: int) -> float:
    """Return how far a shape's features may reach beyond its geometry during the update."""
    return scene.geom_data[shape][3] + scene.tolerance + _shape_budget(scene, shape)


@wp.func
def _geometry_aabb(scene: GenerationScene, shape: int):
    """Return the broad-phase AABB without the force-contact detection gap; it still bounds shape and margin."""
    gap = wp.vec3(scene.shape_gap[shape])
    return scene.aabb_lower[shape] + gap, scene.aabb_upper[shape] - gap


@wp.func
def _aabb_distance(lo_a: wp.vec3, hi_a: wp.vec3, lo_b: wp.vec3, hi_b: wp.vec3) -> float:
    """Return a lower bound on the distance between the contents of two AABBs."""
    d = wp.max(wp.max(lo_a - hi_b, lo_b - hi_a), wp.vec3(0.0))
    return wp.length(d)


@wp.func
def _process_ordered(src: _Feature, other: _Feature, source_is_b: int, tolerance: float, out: Constraints):
    if source_is_b != 0:
        _process_feature_pair(other, src, tolerance, out)
    else:
        _process_feature_pair(src, other, tolerance, out)


@wp.kernel(enable_backward=False)
def generate_pair_constraints_kernel(
    scene: GenerationScene,
    out: Constraints,
    work_items: wp.array[wp.vec4i],
    work_count: wp.array[wp.int32],
):
    """Emit constraints for convex pairs and source-triangle work items for mesh and heightfield pairs."""
    tid = wp.tid()
    count = scene.pair_count[0]
    if tid == 0 and count > scene.pairs.shape[0]:
        wp.atomic_or(out.status, 0, STATUS_BROAD_PHASE_OVERFLOW)
    if tid >= wp.min(count, scene.pairs.shape[0]):
        return
    pair = scene.pairs[tid]
    sa = pair[0]
    sb = pair[1]
    if sa >= scene.shape_count or sb >= scene.shape_count:
        return
    if scene.shape_body[sa] < 0 and scene.shape_body[sb] < 0:
        return
    # Pairs the motion budgets alone keep apart need neither directions nor triangles.
    lo_a, hi_a = _geometry_aabb(scene, sa)
    lo_b, hi_b = _geometry_aabb(scene, sb)
    if _aabb_distance(lo_a, hi_a, lo_b, hi_b) > _shape_budget(scene, sa) + _shape_budget(scene, sb):
        return
    if _is_triangle_source(scene.shape_type[sa]) or _is_triangle_source(scene.shape_type[sb]):
        item = wp.vec4i(tid, 0, 0, -1)
        if not _is_triangle_source(scene.shape_type[sa]):
            item[2] = 1
        src, other = _pair_shapes(scene, item)
        lower, upper = _geometry_aabb(scene, other)
        grow = wp.vec3(_search_growth(scene, src) + _shape_budget(scene, other))
        lower = lower - grow
        upper = upper + grow
        _enumerate_triangles(scene, src, lower, upper, item, 1, work_items, work_count, 0, out)
        return
    _process_feature_pair(_shape_feature(scene, sa), _shape_feature(scene, sb), scene.tolerance, out)


@wp.kernel(enable_backward=False)
def generate_triangle_constraints_kernel(
    scene: GenerationScene,
    out: Constraints,
    work_items: wp.array[wp.vec4i],
    work_pairs: wp.array[wp.vec4i],
    work_count: wp.array[wp.int32],
):
    """Emit constraints for source triangles against convex shapes, or enumerate triangle-triangle pairs."""
    tid = wp.tid()
    if tid >= wp.min(work_count[0], work_items.shape[0]):
        return
    item = work_items[tid]
    src, other = _pair_shapes(scene, item)
    ft = _triangle_feature(scene, src, item[1])
    lower = wp.vec3(0.0)
    upper = wp.vec3(0.0)
    for axis in range(3):
        d = wp.vec3(0.0)
        d[axis] = 1.0
        upper[axis] = _world_support(ft, d)
        lower[axis] = -_world_support(ft, -d)
    if not _is_triangle_source(scene.shape_type[other]):
        lo_o, hi_o = _geometry_aabb(scene, other)
        if _aabb_distance(lower, upper, lo_o, hi_o) <= ft.budget + _shape_budget(scene, other):
            _process_ordered(ft, _shape_feature(scene, other), item[2], scene.tolerance, out)
        return
    if scene.shape_type[src] == GeoType.HFIELD and scene.shape_type[other] == GeoType.HFIELD:
        wp.atomic_or(out.status, 0, STATUS_UNSUPPORTED_GEOMETRY)
        return
    grow = wp.vec3(ft.budget + _search_growth(scene, other))
    _enumerate_triangles(scene, other, lower - grow, upper + grow, item, 3, work_pairs, work_count, 1, out)


@wp.kernel(enable_backward=False)
def generate_triangle_pair_constraints_kernel(
    scene: GenerationScene,
    out: Constraints,
    work_pairs: wp.array[wp.vec4i],
    work_count: wp.array[wp.int32],
):
    """Emit constraints for triangle-triangle pairs."""
    tid = wp.tid()
    if tid >= wp.min(work_count[1], work_pairs.shape[0]):
        return
    item = work_pairs[tid]
    src, other = _pair_shapes(scene, item)
    _process_ordered(
        _triangle_feature(scene, src, item[1]), _triangle_feature(scene, other, item[3]), item[2], scene.tolerance, out
    )


@wp.kernel(enable_backward=False)
def body_radius_kernel(
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_flags: wp.array[wp.int32],
    shape_collision_radius: wp.array[float],
    shape_aabb_lower_local: wp.array[wp.vec3],
    shape_aabb_upper_local: wp.array[wp.vec3],
    shape_margin: wp.array[float],
    body_com: wp.array[wp.vec3],
    # output
    body_radius: wp.array[wp.float32],
):
    """Accumulate the radius about each body's center of mass that encloses its collision shapes."""
    s = wp.tid()
    b = shape_body[s]
    if b < 0 or (shape_flags[s] & ShapeFlags.COLLIDE_SHAPES) == 0:
        return
    offset = wp.length(wp.transform_get_translation(shape_transform[s]) - body_com[b])
    furthest = wp.max(wp.abs(shape_aabb_lower_local[s]), wp.abs(shape_aabb_upper_local[s]))
    wp.atomic_max(body_radius, b, offset + wp.max(wp.length(furthest), shape_collision_radius[s]) + shape_margin[s])


@wp.kernel(enable_backward=False)
def body_budget_kernel(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_flags: wp.array[wp.int32],
    body_radius: wp.array[wp.float32],
    dt: float,
    velocity_scale: float,
    min_budget: float,
    max_budget: float,
    # outputs
    body_budget: wp.array[wp.float32],
    body_used: wp.array[wp.float32],
    body_tracked_q: wp.array[wp.transform],
):
    """Set each body's motion budget from its predicted travel and snapshot the detection reference.

    Kinematic bodies follow targets that detection cannot predict from their
    velocity, so they receive the largest budget.
    """
    b = wp.tid()
    twist = body_qd[b]
    speed = wp.length(wp.spatial_top(twist)) + wp.length(wp.spatial_bottom(twist)) * body_radius[b]
    budget = wp.clamp(velocity_scale * speed * dt, min_budget, max_budget)
    if (body_flags[b] & BodyFlags.KINEMATIC) != 0:
        budget = max_budget
    body_budget[b] = budget
    body_used[b] = 0.0
    body_tracked_q[b] = body_q[b]


@wp.kernel(enable_backward=False)
def expand_aabbs_kernel(
    shape_body: wp.array[int],
    body_budget: wp.array[wp.float32],
    sign: float,
    # outputs
    aabb_lower: wp.array[wp.vec3],
    aabb_upper: wp.array[wp.vec3],
):
    """Grow (``sign=1``) or shrink (``sign=-1``) every moving shape's AABB by its body's motion budget."""
    s = wp.tid()
    b = shape_body[s]
    if b < 0:
        return
    e = wp.vec3(sign * body_budget[b])
    aabb_lower[s] = aabb_lower[s] - e
    aabb_upper[s] = aabb_upper[s] + e
