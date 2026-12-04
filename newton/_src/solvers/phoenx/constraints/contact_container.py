# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Per-contact persistent + per-substep state, keyed by sorted-buffer index k.

* ``impulses`` -- mutable accumulated normal/tangent impulse rows.
* ``lambdas`` -- read-mostly persistent contact manifold data (normal, tangent,
  barycentrics).
* ``derived`` -- per-substep scratch (eff masses, biases); rebuilt every prepare.

Current geometry and prepared data store sixteen nearby contacts per tile.
Within a tile, fields form groups of four dwords; each group holds its four
fields of every contact side by side, ``[tile, group, k % 16, field % 4]``.
A thread that solves the rows of a contact column reads each group of a row
with one 16-byte load from the lines of its neighbouring rows, and a warp
whose lanes take consecutive rows still reads whole lines. Impulses and
history use ``[dword, k]``. Both layouts use the same logical contact index
``k``.
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from newton._src.solvers.phoenx.constraints.constraint_container import (
    DEFAULT_DAMPING_RATIO,
    DEFAULT_HERTZ_CONTACT,
    contact_soft_coefficient_values,
    contact_spring_omega_dt,
    soft_constraint_coefficients,
)
from newton._src.solvers.phoenx.helpers.array_access import read2d_f32, read2d_vec4f, write2d_f32, write2d_vec4f

__all__ = [
    "CC_DERIVED_DWORDS_PER_CONTACT",
    "CC_DWORDS_PER_CONTACT",
    "CC_GROUP_LEVER0",
    "CC_GROUP_LEVER1",
    "CC_GROUP_MASSES",
    "CC_GROUP_TANGENT_TERMS",
    "CC_IMPULSE_DWORDS_PER_CONTACT",
    "CC_RIGID_DWORDS_PER_CONTACT",
    "ContactContainer",
    "cc_get_bias",
    "cc_get_bias_t1",
    "cc_get_bias_t2",
    "cc_get_derived_group",
    "cc_get_eff_n",
    "cc_get_eff_t1",
    "cc_get_eff_t2",
    "cc_get_frame",
    "cc_get_friction_anchor0",
    "cc_get_friction_anchor1",
    "cc_get_friction_anchors",
    "cc_get_mobility_nt1",
    "cc_get_mobility_nt2",
    "cc_get_mobility_t1t2",
    "cc_get_normal",
    "cc_get_normal_lambda",
    "cc_get_normal_lambdas",
    "cc_get_pd_bias",
    "cc_get_pd_eff_soft",
    "cc_get_pd_gamma",
    "cc_get_prev_normal",
    "cc_get_prev_normal_lambda",
    "cc_get_prev_tangent1",
    "cc_get_prev_tangent1_lambda",
    "cc_get_prev_tangent2_lambda",
    "cc_get_r0",
    "cc_get_r1",
    "cc_get_row_solve",
    "cc_get_side0_bary",
    "cc_get_side1_bary",
    "cc_get_start_gap",
    "cc_get_surface_target",
    "cc_get_tangent1",
    "cc_get_tangent1_lambda",
    "cc_get_tangent2_lambda",
    "cc_prepare_surface_target",
    "cc_set_bias",
    "cc_set_bias_t1",
    "cc_set_bias_t2",
    "cc_set_derived_group",
    "cc_set_eff_n",
    "cc_set_eff_t1",
    "cc_set_eff_t2",
    "cc_set_friction_anchor0",
    "cc_set_friction_anchor1",
    "cc_set_geometry",
    "cc_set_mobility_nt1",
    "cc_set_mobility_nt2",
    "cc_set_mobility_t1t2",
    "cc_set_normal",
    "cc_set_normal_lambda",
    "cc_set_pd_bias",
    "cc_set_pd_eff_soft",
    "cc_set_pd_gamma",
    "cc_set_r0",
    "cc_set_r1",
    "cc_set_side0_bary",
    "cc_set_side1_bary",
    "cc_set_start_gap",
    "cc_set_tangent1",
    "cc_set_tangent1_lambda",
    "cc_set_tangent2_lambda",
    "cc_soft_coefficients",
    "contact_container_clear_reset_worlds",
    "contact_container_copy_current_to_prev",
    "contact_container_set_sweeps",
    "contact_container_zeros",
    "contact_solve_container_zeros",
    "contact_tile_copy",
    "contact_tile_copy_anchors",
    "contact_tile_rows_numpy",
    "contact_tile_shape",
    "pack_contact_tiles",
]


#: Dwords of mutable persistent impulse per contact: normal + two tangents.
CC_IMPULSE_DWORDS_PER_CONTACT: int = 3

#: 12 = normal(3) + tangent1(3) + side0_bary(3) + side1_bary(3). The two
#: ``bary`` slots are populated by contact ingest when a side is a cloth triangle;
#: rigid sides use the same slots for body-local material friction anchors.
CC_DWORDS_PER_CONTACT: int = 12

#: Frame directions plus two body-local friction anchors. Collision witnesses
#: remain canonical geometry and are never changed by a friction-anchor reset.
CC_RIGID_DWORDS_PER_CONTACT: int = 12

#: 19 = eff_n + eff_t1 + eff_t2 + bias + bias_t1 + bias_t2 + mobility(3) + r0(3) +
#: r1(3) + pd_eff_soft + pd_gamma + pd_bias + start_gap. pd_* are non-zero only
#: for soft contacts (user K/D); pd_eff_soft > 0 switches the normal row to
#: absolute PD spring-damper. Rigid-contact prepare caches lever arms for the
#: velocity sweeps. Three slots cache the off-diagonal rigid contact-frame mobility terms reused
#: by every velocity sweep. The final slot stores the generation-time gap for
#: current contacts only; it is written by ingest and consumed by prepare.
#: Canonical eff_t1/eff_t2 contain inverse tangent mobility. Packed rigid solve
#: rows store tangent mobility directly; their prepare/projector factories
#: must both select tangent_mobility_layout.
CC_DERIVED_DWORDS_PER_CONTACT: int = 19


# Compile-time dword offsets.
_CC_OFF_NORMAL_LAMBDA = wp.constant(0)
_CC_OFF_TANGENT1_LAMBDA = wp.constant(1)
_CC_OFF_TANGENT2_LAMBDA = wp.constant(2)
_CC_OFF_NORMAL_X = wp.constant(0)
_CC_OFF_NORMAL_Y = wp.constant(1)
_CC_OFF_NORMAL_Z = wp.constant(2)
_CC_OFF_TANGENT1_X = wp.constant(3)
_CC_OFF_TANGENT1_Y = wp.constant(4)
_CC_OFF_TANGENT1_Z = wp.constant(5)
_CC_OFF_SIDE0_BARY_X = wp.constant(6)
_CC_OFF_SIDE0_BARY_Y = wp.constant(7)
_CC_OFF_SIDE0_BARY_Z = wp.constant(8)
_CC_OFF_SIDE1_BARY_X = wp.constant(9)
_CC_OFF_SIDE1_BARY_Y = wp.constant(10)
_CC_OFF_SIDE1_BARY_Z = wp.constant(11)

# Derived fields form groups of four that the rigid velocity sweeps load
# together (:func:`cc_get_row_solve`): masses and normal bias; tangent biases
# and normal-tangent mobilities; tangent-tangent mobility and r0; r1 and the
# soft-contact switch; the soft-contact terms and the generation gap.
_CC_OFF_EFF_N = wp.constant(0)
_CC_OFF_EFF_T1 = wp.constant(1)
_CC_OFF_EFF_T2 = wp.constant(2)
_CC_OFF_BIAS = wp.constant(3)
_CC_OFF_BIAS_T1 = wp.constant(4)
_CC_OFF_BIAS_T2 = wp.constant(5)
_CC_OFF_MOBILITY_NT1 = wp.constant(6)
_CC_OFF_MOBILITY_NT2 = wp.constant(7)
_CC_OFF_MOBILITY_T1T2 = wp.constant(8)
_CC_OFF_R0_X = wp.constant(9)
_CC_OFF_R0_Y = wp.constant(10)
_CC_OFF_R0_Z = wp.constant(11)
_CC_OFF_R1_X = wp.constant(12)
_CC_OFF_R1_Y = wp.constant(13)
_CC_OFF_R1_Z = wp.constant(14)
# Soft-contact PD plumbing. pd_eff_soft == 0 = opt-out (Box2D path).
_CC_OFF_PD_EFF_SOFT = wp.constant(15)
_CC_OFF_PD_GAMMA = wp.constant(16)
_CC_OFF_PD_BIAS = wp.constant(17)
_CC_OFF_START_GAP = wp.constant(18)


@wp.struct
class ContactContainer:
    """Persistent and prepared contact data in logical Newton contact order."""

    impulses: wp.array2d[wp.float32]
    prev_impulses: wp.array2d[wp.float32]
    #: Current geometry in sixteen-contact tiles.
    lambdas: wp.array2d[wp.float32]
    prev_lambdas: wp.array2d[wp.float32]
    #: Prepared per-contact data in sixteen-contact tiles.
    derived: wp.array2d[wp.float32]
    #: Target velocity of conveyor-surface contacts along (t1, t2, normal) [m/s]; empty unless
    #: the collision pipeline generates surface velocities, so other scenes never touch it.
    #: See :func:`cc_prepare_surface_target` and :func:`cc_get_surface_target`.
    surface_target: wp.array[wp.vec3f]
    #: Signed normal gap [m] of each prepared row, advanced by the rigid motion
    #: of every substep that reuses the prepared rows; empty when every
    #: substep prepares its rows.
    gap: wp.array[wp.float32]
    #: Ratio of physical to split inverse normal effective mass. Temporal
    #: overflow contacts retain physical spring compliance while splitting
    #: inertia for the solve. Empty for other schedules; rebuilt by prepare.
    normal_compliance_scale: wp.array[wp.float32]
    #: Relaxation factor for all rows of a contact column, indexed by its first row, see
    #: :func:`~newton._src.solvers.phoenx.temporal_contacts.temporal_sweep_relaxation_kernel`.
    #: Empty for other schedules.
    sweep_relaxation: wp.array[wp.float32]
    #: Minimum speculative bias [m/s] and maximum lever lengths [m] at each four-row group start.
    #: Valid only between a temporal gap update and its biased rigid sweep.
    separation_bounds: wp.array[wp.vec4f]
    #: Nonzero when the sweep schedule or a requested contact frequency caps
    #: the maximal contact spring below the Nyquist limit
    #: (:func:`contact_container_set_sweeps`). The capped
    #: spring's bias rate times the substep ``dt``, mass and impulse
    #: coefficients follow as launch constants; uncapped rows keep the
    #: Nyquist-limited :data:`DEFAULT_HERTZ_CONTACT` spring.
    soft_capped: wp.int32
    soft_bias_dt: wp.float32
    soft_mass_coeff: wp.float32
    soft_impulse_coeff: wp.float32
    #: Requested contact frequency [Hz], or zero when none was requested.
    hertz: wp.float32
    #: Biased and relax sweeps per substep, and the stiffest spring ``omega * dt``
    #: they keep stable at the default damping ratio, before any requested
    #: frequency. Authored contact springs are checked against them.
    spring_sweeps: wp.int32
    spring_relax: wp.int32
    spring_omega_dt: wp.float32
    #: Scene length units per metre. Scales the contact rows' few metric
    #: constants (push-out speed cap, friction slop and engagement gaps).
    length_scale: wp.float32


@wp.func
def cc_soft_coefficients(cc: ContactContainer, idt: wp.float32):
    """Return ``(bias_rate, mass_coeff, impulse_coeff)`` of the contact rows at substep rate ``idt``."""
    if cc.soft_capped == 0:
        return soft_constraint_coefficients(DEFAULT_HERTZ_CONTACT, DEFAULT_DAMPING_RATIO, wp.float32(1.0) / idt)
    return cc.soft_bias_dt * idt, cc.soft_mass_coeff, cc.soft_impulse_coeff


@wp.func
def cc_reduced_soft_coefficients(cc: ContactContainer, idt: wp.float32):
    """Return ``(bias_rate, mass_coeff, impulse_coeff)`` of contact rows solved in reduced coordinates.

    The rows keep the Nyquist-limited :data:`DEFAULT_HERTZ_CONTACT` spring,
    softened only to a requested contact frequency. The sweep-schedule cap of
    :func:`cc_soft_coefficients` bounds the slow modes of maximal-coordinate
    stacks, which the reduced solve does not have.
    """
    # Two calls keep the default spring's constants folded at compile time.
    if cc.hertz > 0.0:
        return soft_constraint_coefficients(cc.hertz, DEFAULT_DAMPING_RATIO, wp.float32(1.0) / idt)
    return soft_constraint_coefficients(DEFAULT_HERTZ_CONTACT, DEFAULT_DAMPING_RATIO, wp.float32(1.0) / idt)


@wp.func
def cc_lagged_soft_coefficients(cc: ContactContainer, idt: wp.float32, point_count: wp.int32):
    """Return ``(bias_rate, mass_coeff, impulse_coeff)`` of contact rows whose push-out acts a substep late.

    The contacts between fused trees stop an approach at once, but the push-out of their
    spring enters the next substep as a force. A spring of angular frequency ``omega`` and
    damping ratio ``zeta`` that acts ``dt`` late stays damped while ``omega dt < 2 zeta``;
    stiffer ones pump the rocking of stacked trees. The ``point_count`` points of one column
    press on the same bodies and their stiffnesses add, so the bound holds for the column:
    its rows take ``omega dt = zeta pi / (2 sqrt(point_count))``, or a lower requested contact
    frequency. Stacks of boxes and of hinged chains rest at that value and rock from 1.3
    times it.
    """
    hertz = DEFAULT_DAMPING_RATIO * idt * wp.float32(0.25) / wp.sqrt(wp.float32(wp.max(point_count, 1)))
    if cc.hertz > 0.0:
        hertz = wp.min(hertz, cc.hertz)
    return soft_constraint_coefficients(hertz, DEFAULT_DAMPING_RATIO, wp.float32(1.0) / idt)


def contact_container_set_sweeps(
    cc: ContactContainer,
    solver_iterations: int,
    velocity_iterations: int,
    contact_hertz: float | None = None,
    dt: float = 0.0,
    step_dt: float = 0.0,
) -> None:
    """Set the contact spring for a sweep schedule and substep ``dt`` [s].

    The spring is the stiffest one the sweeps keep stable
    (:func:`contact_spring_omega_dt`), softened to ``contact_hertz`` [Hz]
    when that is given and lower. A fixed frequency gives each contact a
    stiffness that does not change with the substep count.

    Contact gaps are measured once per ``step_dt`` [s] and only extrapolated
    by its substeps. A spring that oscillates many times between two
    measurements corrects the extrapolation error of curved, moving contacts
    faster than it is measured and pumps energy into them (the analog-digital
    clock's gears hop at 900 Hz with 120 Hz steps, and rest at 480 Hz), so
    the spring stays within twice the step rate. Up to four substeps per step
    the sweep bound is the lower one.
    """
    omega_dt = contact_spring_omega_dt(solver_iterations, velocity_iterations)
    if step_dt > 0.0 and dt > 0.0:
        omega_dt = min(omega_dt, 4.0 * math.pi * float(dt) / float(step_dt))
    cc.spring_sweeps = int(solver_iterations)
    cc.spring_relax = int(velocity_iterations)
    cc.spring_omega_dt = float(omega_dt)
    if contact_hertz is not None:
        omega_dt = min(omega_dt, 2.0 * math.pi * float(contact_hertz) * float(dt))
    cc.hertz = 0.0 if contact_hertz is None else float(contact_hertz)
    cc.soft_capped = int(omega_dt < math.pi)
    cc.soft_bias_dt, cc.soft_mass_coeff, cc.soft_impulse_coeff = contact_soft_coefficient_values(omega_dt)


_CONTACT_TILE_WIDTH = wp.constant(16)
_CONTACT_GROUP_WIDTH = wp.constant(4)


@wp.func
def _contact_tile_column(field: int, contact: int) -> int:
    group = field // _CONTACT_GROUP_WIDTH
    return (group * _CONTACT_TILE_WIDTH + contact % _CONTACT_TILE_WIDTH) * _CONTACT_GROUP_WIDTH + (
        field % _CONTACT_GROUP_WIDTH
    )


@wp.func
def _read_contact_tile(rows: wp.array2d[wp.float32], field: int, contact: int) -> wp.float32:
    return read2d_f32(rows, contact // _CONTACT_TILE_WIDTH, _contact_tile_column(field, contact))


@wp.func
def _write_contact_tile(rows: wp.array2d[wp.float32], field: int, contact: int, value: wp.float32):
    write2d_f32(rows, contact // _CONTACT_TILE_WIDTH, _contact_tile_column(field, contact), value)


@wp.func
def _read_contact_group(rows: wp.array2d[wp.float32], group: int, contact: int) -> wp.vec4f:
    """Read fields ``4 * group`` to ``4 * group + 3`` of a contact with one 16-byte load."""
    return read2d_vec4f(
        rows, contact // _CONTACT_TILE_WIDTH, _contact_tile_column(group * _CONTACT_GROUP_WIDTH, contact)
    )


@wp.func
def _write_contact_group(rows: wp.array2d[wp.float32], group: int, contact: int, value: wp.vec4f):
    """Write fields ``4 * group`` to ``4 * group + 3`` of a contact with one 16-byte store."""
    write2d_vec4f(
        rows, contact // _CONTACT_TILE_WIDTH, _contact_tile_column(group * _CONTACT_GROUP_WIDTH, contact), value
    )


@wp.func
def contact_tile_copy(
    source: wp.array2d[wp.float32], source_k: int, destination: wp.array2d[wp.float32], destination_k: int, fields: int
):
    """Copy the first ``fields`` fields of a contact, rounded up to whole groups of four."""
    for group in range((fields + _CONTACT_GROUP_WIDTH - 1) // _CONTACT_GROUP_WIDTH):
        _write_contact_group(destination, group, destination_k, _read_contact_group(source, group, source_k))


@wp.kernel(enable_backward=False)
def _contact_container_copy_current_to_prev_kernel(cc: ContactContainer, valid_count: wp.array[wp.int32]):
    k = wp.tid()
    # Newton packs live contacts into [0, count); slots at or beyond the prior
    # solve's count hold no warm-start state, so skip them. The launch still
    # spans the full capacity (graph-stable dim); the early-out elides the copy
    # traffic for the typically large inactive tail.
    if k >= valid_count[0]:
        return
    for row in range(CC_IMPULSE_DWORDS_PER_CONTACT):
        cc.prev_impulses[row, k] = cc.impulses[row, k]
    for row in range(CC_RIGID_DWORDS_PER_CONTACT):
        cc.prev_lambdas[row, k] = _read_contact_tile(cc.lambdas, row, k)


@wp.kernel(enable_backward=False)
def _contact_container_clear_reset_worlds_kernel(
    dones: wp.array[wp.float32],
    shape_world: wp.array[wp.int32],
    rigid_contact_shape0: wp.array[wp.int32],
    rigid_contact_shape1: wp.array[wp.int32],
    cc: ContactContainer,
    cid_of_contact_cur: wp.array[wp.int32],
    cid_of_contact_prev: wp.array[wp.int32],
):
    k = wp.tid()

    world = wp.int32(-1)
    shape0 = rigid_contact_shape0[k]
    if shape0 >= wp.int32(0) and shape0 < shape_world.shape[0]:
        world0 = shape_world[shape0]
        if world0 >= wp.int32(0):
            world = world0

    shape1 = rigid_contact_shape1[k]
    if world < wp.int32(0) and shape1 >= wp.int32(0) and shape1 < shape_world.shape[0]:
        world1 = shape_world[shape1]
        if world1 >= wp.int32(0):
            world = world1

    if world < wp.int32(0) or world >= dones.shape[0] or dones[world] <= wp.float32(0.5):
        return

    for row in range(CC_IMPULSE_DWORDS_PER_CONTACT):
        cc.impulses[row, k] = wp.float32(0.0)
        cc.prev_impulses[row, k] = wp.float32(0.0)
    for row in range(CC_DWORDS_PER_CONTACT):
        _write_contact_tile(cc.lambdas, row, k, wp.float32(0.0))
    for row in range(CC_RIGID_DWORDS_PER_CONTACT):
        cc.prev_lambdas[row, k] = wp.float32(0.0)
    for row in range(CC_DERIVED_DWORDS_PER_CONTACT):
        _write_contact_tile(cc.derived, row, k, wp.float32(0.0))

    cid_of_contact_cur[k] = wp.int32(-1)
    cid_of_contact_prev[k] = wp.int32(-1)


# Mutable impulse accessors keyed by contact index k.


@wp.func
def cc_get_normal_lambda(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return read2d_f32(cc.impulses, _CC_OFF_NORMAL_LAMBDA, k)


@wp.func
def cc_get_normal_lambdas(cc: ContactContainer) -> wp.array[wp.float32]:
    """Return the normal-impulse row without copying its values."""
    return cc.impulses[_CC_OFF_NORMAL_LAMBDA]


@wp.func
def cc_set_normal_lambda(cc: ContactContainer, k: wp.int32, v: wp.float32):
    write2d_f32(cc.impulses, _CC_OFF_NORMAL_LAMBDA, k, v)


@wp.func
def cc_get_tangent1_lambda(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return read2d_f32(cc.impulses, _CC_OFF_TANGENT1_LAMBDA, k)


@wp.func
def cc_set_tangent1_lambda(cc: ContactContainer, k: wp.int32, v: wp.float32):
    write2d_f32(cc.impulses, _CC_OFF_TANGENT1_LAMBDA, k, v)


@wp.func
def cc_get_tangent2_lambda(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return read2d_f32(cc.impulses, _CC_OFF_TANGENT2_LAMBDA, k)


@wp.func
def cc_set_tangent2_lambda(cc: ContactContainer, k: wp.int32, v: wp.float32):
    write2d_f32(cc.impulses, _CC_OFF_TANGENT2_LAMBDA, k, v)


@wp.func
def cc_get_normal(cc: ContactContainer, k: wp.int32) -> wp.vec3f:
    group = _read_contact_group(cc.lambdas, 0, k)
    return wp.vec3f(group[0], group[1], group[2])


@wp.func
def cc_set_normal(cc: ContactContainer, k: wp.int32, v: wp.vec3f):
    _write_contact_tile(cc.lambdas, _CC_OFF_NORMAL_X, k, v[0])
    _write_contact_tile(cc.lambdas, _CC_OFF_NORMAL_Y, k, v[1])
    _write_contact_tile(cc.lambdas, _CC_OFF_NORMAL_Z, k, v[2])


@wp.func
def cc_get_tangent1(cc: ContactContainer, k: wp.int32) -> wp.vec3f:
    return wp.vec3f(
        _read_contact_tile(cc.lambdas, _CC_OFF_TANGENT1_X, k),
        _read_contact_tile(cc.lambdas, _CC_OFF_TANGENT1_Y, k),
        _read_contact_tile(cc.lambdas, _CC_OFF_TANGENT1_Z, k),
    )


@wp.func
def cc_set_tangent1(cc: ContactContainer, k: wp.int32, v: wp.vec3f):
    _write_contact_tile(cc.lambdas, _CC_OFF_TANGENT1_X, k, v[0])
    _write_contact_tile(cc.lambdas, _CC_OFF_TANGENT1_Y, k, v[1])
    _write_contact_tile(cc.lambdas, _CC_OFF_TANGENT1_Z, k, v[2])


# Per-side barycentric weights are populated only for deformable endpoints.
@wp.func
def cc_get_side0_bary(cc: ContactContainer, k: wp.int32) -> wp.vec3f:
    return wp.vec3f(
        _read_contact_tile(cc.lambdas, _CC_OFF_SIDE0_BARY_X, k),
        _read_contact_tile(cc.lambdas, _CC_OFF_SIDE0_BARY_Y, k),
        _read_contact_tile(cc.lambdas, _CC_OFF_SIDE0_BARY_Z, k),
    )


@wp.func
def cc_set_side0_bary(cc: ContactContainer, k: wp.int32, v: wp.vec3f):
    _write_contact_tile(cc.lambdas, _CC_OFF_SIDE0_BARY_X, k, v[0])
    _write_contact_tile(cc.lambdas, _CC_OFF_SIDE0_BARY_Y, k, v[1])
    _write_contact_tile(cc.lambdas, _CC_OFF_SIDE0_BARY_Z, k, v[2])


@wp.func
def cc_get_side1_bary(cc: ContactContainer, k: wp.int32) -> wp.vec3f:
    return wp.vec3f(
        _read_contact_tile(cc.lambdas, _CC_OFF_SIDE1_BARY_X, k),
        _read_contact_tile(cc.lambdas, _CC_OFF_SIDE1_BARY_Y, k),
        _read_contact_tile(cc.lambdas, _CC_OFF_SIDE1_BARY_Z, k),
    )


@wp.func
def cc_set_side1_bary(cc: ContactContainer, k: wp.int32, v: wp.vec3f):
    _write_contact_tile(cc.lambdas, _CC_OFF_SIDE1_BARY_X, k, v[0])
    _write_contact_tile(cc.lambdas, _CC_OFF_SIDE1_BARY_Y, k, v[1])
    _write_contact_tile(cc.lambdas, _CC_OFF_SIDE1_BARY_Z, k, v[2])


@wp.func
def cc_get_start_gap(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return _read_contact_tile(cc.derived, _CC_OFF_START_GAP, k)


@wp.func
def cc_set_start_gap(cc: ContactContainer, k: wp.int32, v: wp.float32):
    _write_contact_tile(cc.derived, _CC_OFF_START_GAP, k, v)


@wp.func
def cc_get_friction_anchor0(cc: ContactContainer, k: wp.int32) -> wp.vec3f:
    """Read the rigid material anchor stored in the endpoint's body frame."""
    return cc_get_side0_bary(cc, k)


@wp.func
def cc_set_friction_anchor0(cc: ContactContainer, k: wp.int32, point: wp.vec3f):
    """Store a rigid friction reference independently of collision witnesses."""
    cc_set_side0_bary(cc, k, point)


@wp.func
def cc_get_friction_anchor1(cc: ContactContainer, k: wp.int32) -> wp.vec3f:
    """Read the rigid material anchor stored in the endpoint's body frame."""
    return cc_get_side1_bary(cc, k)


@wp.func
def cc_set_friction_anchor1(cc: ContactContainer, k: wp.int32, point: wp.vec3f):
    """Store a rigid friction reference independently of collision witnesses."""
    cc_set_side1_bary(cc, k, point)


# ---- prev-step views ------------------------------------------------


@wp.func
def cc_get_prev_normal_lambda(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return read2d_f32(cc.prev_impulses, _CC_OFF_NORMAL_LAMBDA, k)


@wp.func
def cc_get_prev_tangent1_lambda(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return read2d_f32(cc.prev_impulses, _CC_OFF_TANGENT1_LAMBDA, k)


@wp.func
def cc_get_prev_tangent2_lambda(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return read2d_f32(cc.prev_impulses, _CC_OFF_TANGENT2_LAMBDA, k)


@wp.func
def cc_get_prev_normal(cc: ContactContainer, k: wp.int32) -> wp.vec3f:
    return wp.vec3f(
        read2d_f32(cc.prev_lambdas, _CC_OFF_NORMAL_X, k),
        read2d_f32(cc.prev_lambdas, _CC_OFF_NORMAL_Y, k),
        read2d_f32(cc.prev_lambdas, _CC_OFF_NORMAL_Z, k),
    )


@wp.func
def cc_get_prev_tangent1(cc: ContactContainer, k: wp.int32) -> wp.vec3f:
    return wp.vec3f(
        read2d_f32(cc.prev_lambdas, _CC_OFF_TANGENT1_X, k),
        read2d_f32(cc.prev_lambdas, _CC_OFF_TANGENT1_Y, k),
        read2d_f32(cc.prev_lambdas, _CC_OFF_TANGENT1_Z, k),
    )


# ---------------------------------------------------------------------------
# Derived (per-substep scratch) accessors -- keyed by contact index k.
# ---------------------------------------------------------------------------


@wp.func
def cc_get_eff_n(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return _read_contact_tile(cc.derived, _CC_OFF_EFF_N, k)


@wp.func
def cc_set_eff_n(cc: ContactContainer, k: wp.int32, v: wp.float32):
    _write_contact_tile(cc.derived, _CC_OFF_EFF_N, k, v)


@wp.func
def cc_get_eff_t1(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return _read_contact_tile(cc.derived, _CC_OFF_EFF_T1, k)


@wp.func
def cc_set_eff_t1(cc: ContactContainer, k: wp.int32, v: wp.float32):
    _write_contact_tile(cc.derived, _CC_OFF_EFF_T1, k, v)


@wp.func
def cc_get_eff_t2(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return _read_contact_tile(cc.derived, _CC_OFF_EFF_T2, k)


@wp.func
def cc_set_eff_t2(cc: ContactContainer, k: wp.int32, v: wp.float32):
    _write_contact_tile(cc.derived, _CC_OFF_EFF_T2, k, v)


@wp.func
def cc_get_mobility_nt1(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return _read_contact_tile(cc.derived, _CC_OFF_MOBILITY_NT1, k)


@wp.func
def cc_set_mobility_nt1(cc: ContactContainer, k: wp.int32, v: wp.float32):
    _write_contact_tile(cc.derived, _CC_OFF_MOBILITY_NT1, k, v)


@wp.func
def cc_get_mobility_nt2(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return _read_contact_tile(cc.derived, _CC_OFF_MOBILITY_NT2, k)


@wp.func
def cc_set_mobility_nt2(cc: ContactContainer, k: wp.int32, v: wp.float32):
    _write_contact_tile(cc.derived, _CC_OFF_MOBILITY_NT2, k, v)


@wp.func
def cc_get_mobility_t1t2(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return _read_contact_tile(cc.derived, _CC_OFF_MOBILITY_T1T2, k)


@wp.func
def cc_set_mobility_t1t2(cc: ContactContainer, k: wp.int32, v: wp.float32):
    _write_contact_tile(cc.derived, _CC_OFF_MOBILITY_T1T2, k, v)


@wp.func
def cc_get_bias(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return _read_contact_tile(cc.derived, _CC_OFF_BIAS, k)


@wp.func
def cc_set_bias(cc: ContactContainer, k: wp.int32, v: wp.float32):
    _write_contact_tile(cc.derived, _CC_OFF_BIAS, k, v)


@wp.func
def cc_get_bias_t1(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return _read_contact_tile(cc.derived, _CC_OFF_BIAS_T1, k)


@wp.func
def cc_set_bias_t1(cc: ContactContainer, k: wp.int32, v: wp.float32):
    _write_contact_tile(cc.derived, _CC_OFF_BIAS_T1, k, v)


@wp.func
def cc_get_bias_t2(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return _read_contact_tile(cc.derived, _CC_OFF_BIAS_T2, k)


@wp.func
def cc_set_bias_t2(cc: ContactContainer, k: wp.int32, v: wp.float32):
    _write_contact_tile(cc.derived, _CC_OFF_BIAS_T2, k, v)


@wp.func
def cc_get_pd_gamma(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return _read_contact_tile(cc.derived, _CC_OFF_PD_GAMMA, k)


@wp.func
def cc_set_pd_gamma(cc: ContactContainer, k: wp.int32, v: wp.float32):
    _write_contact_tile(cc.derived, _CC_OFF_PD_GAMMA, k, v)


@wp.func
def cc_get_pd_bias(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return _read_contact_tile(cc.derived, _CC_OFF_PD_BIAS, k)


@wp.func
def cc_set_pd_bias(cc: ContactContainer, k: wp.int32, v: wp.float32):
    _write_contact_tile(cc.derived, _CC_OFF_PD_BIAS, k, v)


@wp.func
def cc_get_pd_eff_soft(cc: ContactContainer, k: wp.int32) -> wp.float32:
    return _read_contact_tile(cc.derived, _CC_OFF_PD_EFF_SOFT, k)


@wp.func
def cc_set_pd_eff_soft(cc: ContactContainer, k: wp.int32, v: wp.float32):
    _write_contact_tile(cc.derived, _CC_OFF_PD_EFF_SOFT, k, v)


@wp.func
def cc_prepare_surface_target(
    cc: ContactContainer,
    k: wp.int32,
    surface_velocity: wp.array[wp.vec3f],
    source_k: wp.int32,
    tangent1: wp.vec3f,
    tangent2: wp.vec3f,
    normal: wp.vec3f,
) -> wp.vec3f:
    """Store and return the target slip of a conveyor contact along ``(tangent1, tangent2, normal)`` [m/s].

    ``surface_velocity`` holds the surface velocity of shape 1 minus that of shape 0 per
    contact. Returns zero and stores nothing unless the container carries targets and the
    contacts have surface velocities.
    """
    target = wp.vec3f(0.0)
    if cc.surface_target.shape[0] > 0 and surface_velocity.shape[0] > 0:
        velocity = surface_velocity[source_k]
        target = wp.vec3f(wp.dot(velocity, tangent1), wp.dot(velocity, tangent2), wp.dot(velocity, normal))
        cc.surface_target[k] = target
    return target


@wp.func
def cc_get_surface_target(cc: ContactContainer, k: wp.int32) -> wp.vec3f:
    """Return the prepared target slip of contact ``k``, zero without conveyor surfaces.

    Add this target to the relative contact velocity in both biased and relax sweeps.
    The normal component participates in unilateral contact; the tangential components
    participate in friction.
    """
    if cc.surface_target.shape[0] > 0:
        return cc.surface_target[k]
    return wp.vec3f(0.0)


@wp.func
def cc_get_r0(cc: ContactContainer, k: wp.int32) -> wp.vec3f:
    group = _read_contact_group(cc.derived, _CC_OFF_R0_X // _CONTACT_GROUP_WIDTH, k)
    return wp.vec3f(group[1], group[2], group[3])


@wp.func
def cc_set_r0(cc: ContactContainer, k: wp.int32, v: wp.vec3f):
    _write_contact_tile(cc.derived, _CC_OFF_R0_X, k, v[0])
    _write_contact_tile(cc.derived, _CC_OFF_R0_Y, k, v[1])
    _write_contact_tile(cc.derived, _CC_OFF_R0_Z, k, v[2])


@wp.func
def cc_get_r1(cc: ContactContainer, k: wp.int32) -> wp.vec3f:
    group = _read_contact_group(cc.derived, _CC_OFF_R1_X // _CONTACT_GROUP_WIDTH, k)
    return wp.vec3f(group[0], group[1], group[2])


#: Groups of four derived fields: ``(eff_n, eff_t1, eff_t2, bias)``,
#: ``(bias_t1, bias_t2, mobility_nt1, mobility_nt2)``, ``(mobility_t1t2, r0)`` and
#: ``(r1, pd_eff_soft)``; see :func:`cc_get_derived_group`.
CC_GROUP_MASSES = wp.constant(0)
CC_GROUP_TANGENT_TERMS = wp.constant(1)
CC_GROUP_LEVER0 = wp.constant(2)
CC_GROUP_LEVER1 = wp.constant(3)


@wp.func
def cc_get_derived_group(cc: ContactContainer, group: wp.int32, k: wp.int32) -> wp.vec4f:
    """Read one group of four prepared fields of contact ``k`` (``CC_GROUP_*``) with one 16-byte load."""
    return _read_contact_group(cc.derived, group, k)


@wp.func
def cc_set_derived_group(cc: ContactContainer, group: wp.int32, k: wp.int32, value: wp.vec4f):
    """Write one group of four prepared fields of contact ``k`` (``CC_GROUP_*``) with one 16-byte store."""
    _write_contact_group(cc.derived, group, k, value)


@wp.func
def cc_get_row_solve(cc: ContactContainer, k: wp.int32):
    """Return the prepared rigid-row terms of contact ``k`` from four 16-byte loads.

    Returns ``(masses, tangent_terms, r0, r1, mobility_t1t2, pd_eff_soft)``:
    ``masses`` is ``(eff_n, eff_t1, eff_t2, bias)`` and ``tangent_terms`` is
    ``(bias_t1, bias_t2, mobility_nt1, mobility_nt2)``.
    """
    masses = _read_contact_group(cc.derived, CC_GROUP_MASSES, k)
    tangent_terms = _read_contact_group(cc.derived, CC_GROUP_TANGENT_TERMS, k)
    lever0 = _read_contact_group(cc.derived, CC_GROUP_LEVER0, k)
    lever1 = _read_contact_group(cc.derived, CC_GROUP_LEVER1, k)
    return (
        masses,
        tangent_terms,
        wp.vec3f(lever0[1], lever0[2], lever0[3]),
        wp.vec3f(lever1[0], lever1[1], lever1[2]),
        lever0[0],
        lever1[3],
    )


@wp.func
def cc_set_geometry(
    cc: ContactContainer, k: wp.int32, normal: wp.vec3f, tangent1: wp.vec3f, anchor0: wp.vec3f, anchor1: wp.vec3f
):
    """Write the normal, first tangent and both friction anchors of contact ``k`` with three 16-byte stores."""
    _write_contact_group(cc.lambdas, 0, k, wp.vec4f(normal[0], normal[1], normal[2], tangent1[0]))
    _write_contact_group(cc.lambdas, 1, k, wp.vec4f(tangent1[1], tangent1[2], anchor0[0], anchor0[1]))
    _write_contact_group(cc.lambdas, 2, k, wp.vec4f(anchor0[2], anchor1[0], anchor1[1], anchor1[2]))


@wp.func
def cc_get_friction_anchors(cc: ContactContainer, k: wp.int32):
    """Return both rigid friction anchors of contact ``k`` from two 16-byte loads."""
    second = _read_contact_group(cc.lambdas, 1, k)
    third = _read_contact_group(cc.lambdas, 2, k)
    return wp.vec3f(second[2], second[3], third[0]), wp.vec3f(third[1], third[2], third[3])


@wp.func
def contact_tile_copy_anchors(
    source: wp.array2d[wp.float32], source_k: int, destination: wp.array2d[wp.float32], destination_k: int
):
    """Copy the friction anchors of a contact (fields 6 to 11) and keep its frame."""
    frame = _read_contact_group(destination, 1, destination_k)
    anchors = _read_contact_group(source, 1, source_k)
    _write_contact_group(destination, 1, destination_k, wp.vec4f(frame[0], frame[1], anchors[2], anchors[3]))
    _write_contact_group(destination, 2, destination_k, _read_contact_group(source, 2, source_k))


@wp.func
def cc_get_frame(cc: ContactContainer, k: wp.int32):
    """Return the normal and first tangent of contact ``k`` from two 16-byte loads."""
    first = _read_contact_group(cc.lambdas, 0, k)
    second = _read_contact_group(cc.lambdas, 1, k)
    return wp.vec3f(first[0], first[1], first[2]), wp.vec3f(first[3], second[0], second[1])


@wp.func
def cc_set_r1(cc: ContactContainer, k: wp.int32, v: wp.vec3f):
    _write_contact_tile(cc.derived, _CC_OFF_R1_X, k, v[0])
    _write_contact_tile(cc.derived, _CC_OFF_R1_Y, k, v[1])
    _write_contact_tile(cc.derived, _CC_OFF_R1_Z, k, v[2])


# ---------------------------------------------------------------------------
# Host-side factories.
# ---------------------------------------------------------------------------


def contact_tile_shape(fields: int, capacity: int) -> tuple[int, int]:
    """Return the storage shape of a tiled array with the given logical dimensions."""
    width = int(_CONTACT_TILE_WIDTH)
    group = int(_CONTACT_GROUP_WIDTH)
    return (capacity + width - 1) // width, (fields + group - 1) // group * group * width


def pack_contact_tiles(rows: np.ndarray) -> np.ndarray:
    """Pack host contact rows ``[field, contact]`` for tests and diagnostics."""
    fields, capacity = rows.shape
    tiles, stride = contact_tile_shape(fields, capacity)
    width = int(_CONTACT_TILE_WIDTH)
    group = int(_CONTACT_GROUP_WIDTH)
    padded = np.zeros((stride // width, tiles * width), dtype=rows.dtype)
    padded[:fields, :capacity] = rows
    grouped = padded.reshape(stride // (width * group), group, tiles, width).transpose(2, 0, 3, 1)
    return np.ascontiguousarray(grouped).reshape(tiles, stride)


def contact_tile_rows_numpy(cc: ContactContainer, field: str) -> np.ndarray:
    """Copy tiled contact data to host rows ``[field, contact]`` for diagnostics."""
    values = getattr(cc, field).numpy()
    tiles, stride = values.shape
    width = int(_CONTACT_TILE_WIDTH)
    group = int(_CONTACT_GROUP_WIDTH)
    fields = CC_DERIVED_DWORDS_PER_CONTACT if field == "derived" else stride // width
    capacity = cc.impulses.shape[1]
    grouped = values.reshape(tiles, stride // (width * group), width, group).transpose(1, 3, 0, 2)
    return grouped.reshape(stride // width, tiles * width)[:fields, :capacity]


def contact_container_zeros(
    rigid_contact_max: int,
    device: wp.DeviceLike = None,
    *,
    track_gap: bool = False,
    surface_velocity: bool = False,
    solver_iterations: int = 8,
    velocity_iterations: int = 1,
) -> ContactContainer:
    """Allocate a zero-initialised :class:`ContactContainer`. ``rigid_contact_max``
    must match Newton's Contacts buffer. ``track_gap`` allocates the row gaps
    needed when substeps reuse prepared rows and ``surface_velocity`` the
    target slips of conveyor contacts. The sweep counts set the contact
    spring (:func:`contact_container_set_sweeps`)."""
    n = max(1, int(rigid_contact_max))
    cc = ContactContainer()
    cc.length_scale = 1.0
    cc.impulses = wp.zeros((CC_IMPULSE_DWORDS_PER_CONTACT, n), dtype=wp.float32, device=device)
    cc.prev_impulses = wp.zeros((CC_IMPULSE_DWORDS_PER_CONTACT, n), dtype=wp.float32, device=device)
    cc.lambdas = wp.zeros(contact_tile_shape(CC_DWORDS_PER_CONTACT, n), dtype=wp.float32, device=device)
    cc.prev_lambdas = wp.zeros((CC_RIGID_DWORDS_PER_CONTACT, n), dtype=wp.float32, device=device)
    cc.derived = wp.zeros(contact_tile_shape(CC_DERIVED_DWORDS_PER_CONTACT, n), dtype=wp.float32, device=device)
    cc.surface_target = wp.zeros(n if surface_velocity else 0, dtype=wp.vec3f, device=device)
    cc.gap = wp.zeros(n if track_gap else 0, dtype=wp.float32, device=device)
    cc.normal_compliance_scale = wp.empty(0, dtype=wp.float32, device=device)
    cc.sweep_relaxation = wp.empty(0, dtype=wp.float32, device=device)
    contact_container_set_sweeps(cc, solver_iterations, velocity_iterations)
    return cc


def contact_solve_container_zeros(
    rigid_contact_max: int,
    device: wp.DeviceLike = None,
    *,
    rigid_only: bool = False,
    track_gap: bool = False,
    solver_iterations: int = 8,
    velocity_iterations: int = 1,
) -> ContactContainer:
    """Allocate only the rows consumed by rigid contact iterate/relax."""
    n = max(1, int(rigid_contact_max))
    cc = ContactContainer()
    cc.length_scale = 1.0
    cc.impulses = wp.zeros((CC_IMPULSE_DWORDS_PER_CONTACT, n), dtype=wp.float32, device=device)
    cc.prev_impulses = wp.zeros((1, 1), dtype=wp.float32, device=device)
    cc.prev_lambdas = wp.zeros((1, 1), dtype=wp.float32, device=device)
    # Prepare, iterate, and relax share this color-ordered state across
    # every substep, including manifold anchors needed by prepare.
    lambda_rows = CC_RIGID_DWORDS_PER_CONTACT if rigid_only else CC_DWORDS_PER_CONTACT
    cc.lambdas = wp.zeros(contact_tile_shape(lambda_rows, n), dtype=wp.float32, device=device)
    cc.derived = wp.zeros(contact_tile_shape(CC_DERIVED_DWORDS_PER_CONTACT, n), dtype=wp.float32, device=device)
    cc.surface_target = wp.empty(0, dtype=wp.vec3f, device=device)
    cc.gap = wp.zeros(n if track_gap else 0, dtype=wp.float32, device=device)
    cc.normal_compliance_scale = wp.empty(0, dtype=wp.float32, device=device)
    cc.sweep_relaxation = wp.empty(0, dtype=wp.float32, device=device)
    contact_container_set_sweeps(cc, solver_iterations, velocity_iterations)
    return cc


def contact_container_copy_current_to_prev(
    cc: ContactContainer, valid_count: wp.array[wp.int32], device: wp.DeviceLike = None
) -> None:
    """Copy current persistent contact state into prev buffers.

    Args:
        valid_count: Single-element device array with the number of live
            contact slots (the prior solve's contact count). Slots beyond it
            are skipped, since Newton packs contacts into ``[0, count)``.
    """
    device_obj = wp.get_device(device)
    max_blocks = max(1, int(getattr(device_obj, "sm_count", 1))) * 4
    wp.launch(
        _contact_container_copy_current_to_prev_kernel,
        dim=int(cc.impulses.shape[1]),
        inputs=[cc, valid_count],
        device=device,
        max_blocks=max_blocks,
    )


def contact_container_clear_reset_worlds(
    cc: ContactContainer,
    cid_of_contact_cur: wp.array[wp.int32],
    cid_of_contact_prev: wp.array[wp.int32],
    contacts,
    shape_world: wp.array[wp.int32],
    dones: wp.array[wp.float32],
    device: wp.DeviceLike = None,
) -> None:
    """Clear contact warm-start state for worlds whose reset flag is set."""
    wp.launch(
        _contact_container_clear_reset_worlds_kernel,
        dim=int(cc.impulses.shape[1]),
        inputs=[
            dones,
            shape_world,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
        ],
        outputs=[cc, cid_of_contact_cur, cid_of_contact_prev],
        device=device,
    )
