# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Rigid-rigid contact constraint.

One CONTACT column per (shape_a, shape_b) pair, storing only the index range
[contact_first, contact_first + contact_count) into Newton's sorted Contacts.
Per-contact state lives in :class:`ContactContainer`, keyed by sorted-buffer k.
PGS walks each pair's range serially (Gauss-Seidel within the pair).

Friction: two-tangent pyramidal PGS. Normal lambda_n >= 0; tangents clamped to
[-mu*lambda_n, +mu*lambda_n] with circular clamp (Coulomb cone approximation).
"""

from __future__ import annotations

import math

import warp as wp

from newton._src.geometry.types import GeoType
from newton._src.solvers.phoenx.body import (
    BodyContainer,
    body_load_inv_inertia_sym6,
    body_load_vw,
    body_store_vw,
    inertia_sym6,
    mat33_from_sym6,
)
from newton._src.solvers.phoenx.constraints.constraint_container import (
    DEFAULT_DAMPING_RATIO,
    ConstraintBodies,
    assert_constraint_header,
    constraint_bodies_make,
    contact_spring_stable,
    pd_coefficients,
)
from newton._src.solvers.phoenx.constraints.contact_container import (
    CC_DERIVED_DWORDS_PER_CONTACT,
    CC_DWORDS_PER_CONTACT,
    CC_IMPULSE_DWORDS_PER_CONTACT,
    CC_RIGID_DWORDS_PER_CONTACT,
    ContactContainer,
    _read_contact_tile,
    _write_contact_tile,
    cc_get_bias,
    cc_get_bias_t1,
    cc_get_bias_t2,
    cc_get_eff_n,
    cc_get_eff_t1,
    cc_get_eff_t2,
    cc_get_normal,
    cc_get_normal_lambda,
    cc_get_pd_bias,
    cc_get_pd_eff_soft,
    cc_get_pd_gamma,
    cc_get_r0,
    cc_get_r1,
    cc_get_start_gap,
    cc_get_surface_target,
    cc_get_tangent1,
    cc_get_tangent1_lambda,
    cc_get_tangent2_lambda,
    cc_set_r0,
    cc_set_r1,
    cc_set_start_gap,
    cc_soft_coefficients,
)
from newton._src.solvers.phoenx.constraints.contact_patch_friction import (
    ContactPatchFriction,
    contact_patch_friction_zeros,
)
from newton._src.solvers.phoenx.constraints.contact_projection import (
    contact_frame_velocity_update,
    contact_frame_velocity_update_no_soft_pd,
)
from newton._src.solvers.phoenx.helpers.array_access import read2d_f32, write2d_f32
from newton._src.solvers.phoenx.helpers.data_packing import (
    dword_offset_of,
    num_dwords,
    reinterpret_float_as_int,
    reinterpret_int_as_float,
)
from newton._src.solvers.phoenx.mass_splitting.copy_state import CopyStateContainer
from newton._src.solvers.phoenx.particle import ParticleContainer
from newton._src.solvers.phoenx.solver_config import PHOENX_BOOST_CONTACT_NORMAL
from newton._src.solvers.solver import contact_friction_mode

__all__ = [
    "CONTACT_DWORDS",
    "CONTACT_TIME_US_OFFSET",
    "ContactColumnContainer",
    "ContactConstraintData",
    "ContactViews",
    "contact_accumulate_time_us",
    "contact_angular_friction",
    "contact_build_colored_row_offsets",
    "contact_column_container_zeros",
    "contact_gather_colored_rows",
    "contact_get_body1",
    "contact_get_body2",
    "contact_get_contact_count",
    "contact_get_contact_first",
    "contact_get_count1",
    "contact_get_count2",
    "contact_get_friction",
    "contact_get_friction_dynamic",
    "contact_get_original_contact_first",
    "contact_get_side0_counts_extra",
    "contact_get_side0_kind",
    "contact_get_side0_nodes_extra",
    "contact_get_side0_slots_extra",
    "contact_get_side1_counts_extra",
    "contact_get_side1_kind",
    "contact_get_side1_nodes_extra",
    "contact_get_side1_slots_extra",
    "contact_get_slot1",
    "contact_get_slot2",
    "contact_iterate_at_multi",
    "contact_iterate_at_multi_no_soft_pd",
    "contact_iterate_multi",
    "contact_iterate_multi_no_soft_pd",
    "contact_owned_elsewhere",
    "contact_pack_colored_headers",
    "contact_pair_friction_mode",
    "contact_pair_wrench_kernel",
    "contact_per_contact_error_kernel",
    "contact_per_contact_wrench_kernel",
    "contact_per_k_error_at",
    "contact_per_k_wrench_at",
    "contact_scatter_colored_rows",
    "contact_set_body1",
    "contact_set_body2",
    "contact_set_contact_count",
    "contact_set_contact_first",
    "contact_set_count1",
    "contact_set_count2",
    "contact_set_friction",
    "contact_set_friction_dynamic",
    "contact_set_side0_counts_extra",
    "contact_set_side0_kind",
    "contact_set_side0_nodes_extra",
    "contact_set_side0_slots_extra",
    "contact_set_side1_counts_extra",
    "contact_set_side1_kind",
    "contact_set_side1_nodes_extra",
    "contact_set_side1_slots_extra",
    "contact_set_slot1",
    "contact_set_slot2",
    "contact_views_make",
    "contact_world_error",
    "contact_world_error_at",
    "contact_world_wrench",
    "contact_world_wrench_at",
    "rebase_owned_contact_levers_kernel",
]


# ---------------------------------------------------------------------------
# Column schema
# ---------------------------------------------------------------------------


@wp.struct
class ContactConstraintData:
    """Column schema for one ``(shape_a, shape_b)`` contact pair.

    The ``[contact_first, contact_first + contact_count)`` range covers
    every per-pair contact in the current step's sorted :class:`Contacts`
    buffer; per-contact state lives in :class:`ContactContainer` keyed
    by ``k``.
    """

    #: Constraint type tag (must be at dword 0 for header contract).
    constraint_type: wp.int32
    #: ``model.shape_body[shape_a]``.
    body1: wp.int32
    #: ``model.shape_body[shape_b]``.
    body2: wp.int32

    #: Static Coulomb friction coefficient (stick threshold).
    friction: wp.float32
    #: Kinetic friction coefficient (slip clamp). Typically <= static.
    friction_dynamic: wp.float32

    #: Start index into the sorted Contacts buffer.
    contact_first: wp.int32
    #: Number of contacts in this column.
    contact_count: wp.int32

    #: Mass-splitting slot cache for the first endpoint node on each side.
    slot1: wp.int32
    slot2: wp.int32
    #: Per-endpoint slot count used as Tonge's inverse-mass factor.
    #: ``1`` means no split / no slot.
    count1: wp.int32
    count2: wp.int32

    #: Endpoint kind per side: ``0`` = rigid body, ``1`` = cloth triangle,
    #: ``2`` = soft tetrahedron. ``body1`` / ``body2`` store the first
    #: unified body-or-particle index; ``*_nodes_extra`` holds the 2nd /
    #: 3rd / 4th element particles (``(-1, -1, -1)`` for rigid; the cloth
    #: path stores ``(extra0, extra1, -1)`` with the 4th slot as a sentinel;
    #: soft-tet fills all three).
    side0_kind: wp.int32
    side1_kind: wp.int32
    side0_nodes_extra: wp.vec3i
    side1_nodes_extra: wp.vec3i

    #: Slot cache for endpoint nodes 1..3 on each side. Rigid endpoints
    #: leave these at ``-1``.
    side0_slots_extra: wp.vec3i
    side1_slots_extra: wp.vec3i
    side0_counts_extra: wp.vec3i
    side1_counts_extra: wp.vec3i

    #: Opt-in per-column wall-clock accumulator (microseconds). Written
    #: atomically by the head/tail dispatch when
    #: :attr:`PhoenXWorld.enable_column_timers` is set; cleared at the
    #: start of every :meth:`PhoenXWorld.step`.
    time_us: wp.float32


assert_constraint_header(ContactConstraintData)


_OFF_BODY1 = wp.constant(dword_offset_of(ContactConstraintData, "body1"))
_OFF_BODY2 = wp.constant(dword_offset_of(ContactConstraintData, "body2"))
_OFF_FRICTION = wp.constant(dword_offset_of(ContactConstraintData, "friction"))
_OFF_FRICTION_DYNAMIC = wp.constant(dword_offset_of(ContactConstraintData, "friction_dynamic"))
_OFF_CONTACT_FIRST = wp.constant(dword_offset_of(ContactConstraintData, "contact_first"))
_OFF_CONTACT_COUNT = wp.constant(dword_offset_of(ContactConstraintData, "contact_count"))
_OFF_SIDE0_KIND = wp.constant(dword_offset_of(ContactConstraintData, "side0_kind"))
_OFF_SIDE1_KIND = wp.constant(dword_offset_of(ContactConstraintData, "side1_kind"))
_OFF_SIDE0_NODES_EXTRA = wp.constant(dword_offset_of(ContactConstraintData, "side0_nodes_extra"))
_OFF_SIDE1_NODES_EXTRA = wp.constant(dword_offset_of(ContactConstraintData, "side1_nodes_extra"))
_OFF_SLOT1 = wp.constant(dword_offset_of(ContactConstraintData, "slot1"))
_OFF_SLOT2 = wp.constant(dword_offset_of(ContactConstraintData, "slot2"))
_OFF_SIDE0_SLOTS_EXTRA = wp.constant(dword_offset_of(ContactConstraintData, "side0_slots_extra"))
_OFF_SIDE1_SLOTS_EXTRA = wp.constant(dword_offset_of(ContactConstraintData, "side1_slots_extra"))
_OFF_COUNT1 = wp.constant(dword_offset_of(ContactConstraintData, "count1"))
_OFF_COUNT2 = wp.constant(dword_offset_of(ContactConstraintData, "count2"))
_OFF_SIDE0_COUNTS_EXTRA = wp.constant(dword_offset_of(ContactConstraintData, "side0_counts_extra"))
_OFF_SIDE1_COUNTS_EXTRA = wp.constant(dword_offset_of(ContactConstraintData, "side1_counts_extra"))
CONTACT_TIME_US_OFFSET = wp.constant(dword_offset_of(ContactConstraintData, "time_us"))


#: Dwords per contact column. The per-pair layout drops every per-slot
#: field, leaving just the header (~22x smaller than the joint container).
CONTACT_DWORDS: int = num_dwords(ContactConstraintData)
# Rigid mass-splitting reads the prefix through ``count2``. Endpoint
# metadata occupies holes in that prefix but is compile-time dead in the
# rigid solve; retaining the original offsets avoids a second getter family.
_OFF_ORIGINAL_CONTACT_FIRST: int = int(_OFF_COUNT2) + 1
_OFF_PACKED_INV_MASS1: int = _OFF_ORIGINAL_CONTACT_FIRST + 1
_OFF_PACKED_INV_MASS2: int = _OFF_PACKED_INV_MASS1 + 1
_OFF_PACKED_INV_INERTIA1: int = _OFF_PACKED_INV_MASS2 + 1
_OFF_PACKED_INV_INERTIA2: int = _OFF_PACKED_INV_INERTIA1 + 6
RIGID_CONTACT_SOLVE_DWORDS: int = _OFF_PACKED_INV_INERTIA2 + 6


# ---------------------------------------------------------------------------
# ContactColumnContainer -- narrow sibling of ConstraintContainer for contact
# cids. ``local_cid = global_cid - num_joints``.
# ---------------------------------------------------------------------------


@wp.struct
class ContactColumnContainer:
    """Per-shape-pair column header storage for contacts.

    Shape ``(CONTACT_DWORDS, num_columns)``. Per-contact solver state
    (lambdas, eff masses, bias) lives in :class:`ContactContainer`
    keyed by ``k``.
    """

    data: wp.array2d[wp.float32]
    patch: ContactPatchFriction
    articulation_owner: wp.array[wp.int32]
    #: Dynamic body that solves this rigid contact against a static body on
    #: its full mass after each mass-splitting average, or ``-1``.
    static_owner: wp.array[wp.int32]
    #: Per column, the torsional and rolling friction coefficients [m] of the
    #: shape pair, or empty when no shape has either.
    angular_friction: wp.array[wp.vec2f]
    #: Per column, the world angular friction impulse accumulated in the substep.
    angular_impulse: wp.array[wp.vec3f]
    #: Per shape, the torsional and rolling friction coefficients [m]; a
    #: column takes the mean of its two shapes. Empty when every one is zero.
    shape_angular_friction: wp.array[wp.vec2f]
    #: Per rigid shape, its :class:`~newton.ShapeFrictionMode`. Empty when
    #: every shape is ``SLIDING``.
    shape_friction_mode: wp.array[wp.int32]


def contact_column_container_zeros(
    num_columns: int,
    device: wp.DeviceLike = None,
    *,
    enable_patch_friction: bool = False,
    data_dwords: int = CONTACT_DWORDS,
    angular_friction: bool = False,
) -> ContactColumnContainer:
    """Allocate a zero-initialised :class:`ContactColumnContainer`."""
    c = ContactColumnContainer()
    c.data = wp.zeros((int(data_dwords), int(num_columns)), dtype=wp.float32, device=device)
    c.articulation_owner = wp.full(int(num_columns), -1, dtype=wp.int32, device=device)
    c.static_owner = wp.full(int(num_columns), -1, dtype=wp.int32, device=device)
    angular_columns = int(num_columns) if angular_friction else 0
    c.angular_friction = wp.zeros(angular_columns, dtype=wp.vec2f, device=device)
    c.angular_impulse = wp.zeros(angular_columns, dtype=wp.vec3f, device=device)
    c.shape_angular_friction = wp.empty(0, dtype=wp.vec2f, device=device)
    c.shape_friction_mode = wp.empty(0, dtype=wp.int32, device=device)
    patch_capacity = num_columns if enable_patch_friction else 1
    c.patch = contact_patch_friction_zeros(patch_capacity, device=device)
    return c


@wp.func
def contact_owned_elsewhere(c: ContactColumnContainer, cid: wp.int32) -> wp.bool:
    """Whether the colored sweeps leave column ``cid`` to another solver or skip it as dormant."""
    # Both owners load unconditionally: this check heads the dependent load
    # chain of every colored contact solve.
    static = c.static_owner[cid]
    return wp.max(c.articulation_owner[cid], static) >= wp.int32(0) or static == CONTACT_COLUMN_DORMANT


#: ``static_owner`` of a column that cannot close within the step: it keeps its
#: rows and their preparation, but no colored sweep visits it.
CONTACT_COLUMN_DORMANT = wp.constant(wp.int32(-2))


# Column-local int/float read+write helpers, keyed by ``local_cid``.
@wp.func
def _col_read_int(c: ContactColumnContainer, off: wp.int32, local_cid: wp.int32) -> wp.int32:
    return reinterpret_float_as_int(read2d_f32(c.data, off, local_cid))


@wp.func
def _col_write_int(c: ContactColumnContainer, off: wp.int32, local_cid: wp.int32, v: wp.int32):
    write2d_f32(c.data, off, local_cid, reinterpret_int_as_float(v))


@wp.func
def contact_set_packed_body_properties(
    c: ContactColumnContainer,
    local_cid: wp.int32,
    inv_mass1: wp.float32,
    inv_mass2: wp.float32,
    inv_inertia1: inertia_sym6,
    inv_inertia2: inertia_sym6,
):
    c.data[_OFF_PACKED_INV_MASS1, local_cid] = inv_mass1
    c.data[_OFF_PACKED_INV_MASS2, local_cid] = inv_mass2
    for component in range(6):
        c.data[_OFF_PACKED_INV_INERTIA1 + component, local_cid] = inv_inertia1[component]
        c.data[_OFF_PACKED_INV_INERTIA2 + component, local_cid] = inv_inertia2[component]


@wp.func
def contact_get_packed_inv_mass1(c: ContactColumnContainer, local_cid: wp.int32) -> wp.float32:
    return c.data[_OFF_PACKED_INV_MASS1, local_cid]


@wp.func
def contact_get_packed_inv_mass2(c: ContactColumnContainer, local_cid: wp.int32) -> wp.float32:
    return c.data[_OFF_PACKED_INV_MASS2, local_cid]


@wp.func
def contact_get_packed_inv_inertia1(c: ContactColumnContainer, local_cid: wp.int32) -> inertia_sym6:
    return inertia_sym6(
        c.data[_OFF_PACKED_INV_INERTIA1 + 0, local_cid],
        c.data[_OFF_PACKED_INV_INERTIA1 + 1, local_cid],
        c.data[_OFF_PACKED_INV_INERTIA1 + 2, local_cid],
        c.data[_OFF_PACKED_INV_INERTIA1 + 3, local_cid],
        c.data[_OFF_PACKED_INV_INERTIA1 + 4, local_cid],
        c.data[_OFF_PACKED_INV_INERTIA1 + 5, local_cid],
    )


@wp.func
def contact_get_packed_inv_inertia2(c: ContactColumnContainer, local_cid: wp.int32) -> inertia_sym6:
    return inertia_sym6(
        c.data[_OFF_PACKED_INV_INERTIA2 + 0, local_cid],
        c.data[_OFF_PACKED_INV_INERTIA2 + 1, local_cid],
        c.data[_OFF_PACKED_INV_INERTIA2 + 2, local_cid],
        c.data[_OFF_PACKED_INV_INERTIA2 + 3, local_cid],
        c.data[_OFF_PACKED_INV_INERTIA2 + 4, local_cid],
        c.data[_OFF_PACKED_INV_INERTIA2 + 5, local_cid],
    )


@wp.func
def _col_read_float(c: ContactColumnContainer, off: wp.int32, local_cid: wp.int32) -> wp.float32:
    return read2d_f32(c.data, off, local_cid)


@wp.func
def contact_get_original_contact_first(c: ContactColumnContainer, local_cid: wp.int32) -> wp.int32:
    """Return the canonical first-contact index stored in a packed header."""
    return _col_read_int(c, wp.int32(_OFF_ORIGINAL_CONTACT_FIRST), local_cid)


@wp.kernel(enable_backward=False)
def _contact_pack_colored_headers_kernel(
    source: ContactColumnContainer,
    destination: ContactColumnContainer,
    element_ids_by_color: wp.array[wp.int32],
    num_active_constraints: wp.array[wp.int32],
    contact_offset: wp.int32,
):
    slot = wp.tid()
    if slot >= num_active_constraints[0]:
        return
    cid = element_ids_by_color[slot]
    if cid < contact_offset:
        return
    local_cid = cid - contact_offset
    destination.data[_OFF_BODY1, slot] = source.data[_OFF_BODY1, local_cid]
    destination.data[_OFF_BODY2, slot] = source.data[_OFF_BODY2, local_cid]
    destination.data[_OFF_FRICTION, slot] = source.data[_OFF_FRICTION, local_cid]
    destination.data[_OFF_FRICTION_DYNAMIC, slot] = source.data[_OFF_FRICTION_DYNAMIC, local_cid]
    destination.data[_OFF_CONTACT_FIRST, slot] = source.data[_OFF_CONTACT_FIRST, local_cid]
    destination.data[_OFF_CONTACT_COUNT, slot] = source.data[_OFF_CONTACT_COUNT, local_cid]
    destination.data[_OFF_SLOT1, slot] = source.data[_OFF_SLOT1, local_cid]
    destination.data[_OFF_SLOT2, slot] = source.data[_OFF_SLOT2, local_cid]
    destination.data[_OFF_COUNT1, slot] = source.data[_OFF_COUNT1, local_cid]
    destination.data[_OFF_COUNT2, slot] = source.data[_OFF_COUNT2, local_cid]
    destination.data[_OFF_ORIGINAL_CONTACT_FIRST, slot] = source.data[_OFF_CONTACT_FIRST, local_cid]


@wp.kernel(enable_backward=False)
def _contact_colored_row_counts_kernel(
    packed_headers: ContactColumnContainer,
    element_ids_by_color: wp.array[wp.int32],
    num_active_constraints: wp.array[wp.int32],
    contact_offset: wp.int32,
    counts: wp.array[wp.int32],
):
    slot = wp.tid()
    count = wp.int32(0)
    if slot < num_active_constraints[0]:
        cid = element_ids_by_color[slot] - contact_offset
        # Static-owned columns stay in canonical rows for their body's sweep.
        if cid >= wp.int32(0) and packed_headers.static_owner[cid] < wp.int32(0):
            count = contact_get_contact_count(packed_headers, slot)
    counts[slot] = count


@wp.kernel(enable_backward=False)
def _contact_build_colored_row_map_kernel(
    packed_headers: ContactColumnContainer,
    element_ids_by_color: wp.array[wp.int32],
    num_active_constraints: wp.array[wp.int32],
    contact_offset: wp.int32,
    offsets: wp.array[wp.int32],
    source_indices: wp.array[wp.int32],
    slots: wp.array[wp.int32],
):
    slot = wp.tid()
    if slot >= num_active_constraints[0]:
        return
    cid = element_ids_by_color[slot] - contact_offset
    if cid < wp.int32(0) or packed_headers.static_owner[cid] >= wp.int32(0):
        return
    source_first = reinterpret_float_as_int(packed_headers.data[_OFF_ORIGINAL_CONTACT_FIRST, slot])
    count = contact_get_contact_count(packed_headers, slot)
    destination_first = offsets[slot]
    for i in range(count):
        destination_k = destination_first + i
        source_indices[destination_k] = source_first + i
        slots[destination_k] = slot


@wp.kernel(enable_backward=False)
def _contact_colored_row_total_kernel(
    counts: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    num_active_constraints: wp.array[wp.int32],
    total: wp.array[wp.int32],
):
    active = num_active_constraints[0]
    if active > wp.int32(0):
        last = active - wp.int32(1)
        total[0] = offsets[last] + counts[last]
    else:
        total[0] = wp.int32(0)


@wp.kernel(enable_backward=False)
def _contact_gather_colored_rows_kernel(
    source: ContactContainer,
    destination: ContactContainer,
    packed_headers: ContactColumnContainer,
    offsets: wp.array[wp.int32],
    source_indices: wp.array[wp.int32],
    slots: wp.array[wp.int32],
    total: wp.array[wp.int32],
):
    destination_k = wp.tid()
    if destination_k >= total[0]:
        return
    source_k = source_indices[destination_k]
    slot = slots[destination_k]
    if destination_k == offsets[slot]:
        packed_headers.data[_OFF_CONTACT_FIRST, slot] = reinterpret_int_as_float(destination_k)
    for row in range(CC_IMPULSE_DWORDS_PER_CONTACT):
        destination.impulses[row, destination_k] = source.impulses[row, source_k]
    for row in range(CC_DWORDS_PER_CONTACT):
        _write_contact_tile(destination.lambdas, row, destination_k, _read_contact_tile(source.lambdas, row, source_k))
    for row in range(CC_DERIVED_DWORDS_PER_CONTACT):
        _write_contact_tile(destination.derived, row, destination_k, _read_contact_tile(source.derived, row, source_k))


@wp.kernel(enable_backward=False)
def _contact_gather_colored_rigid_rows_kernel(
    source: ContactContainer,
    destination: ContactContainer,
    packed_headers: ContactColumnContainer,
    offsets: wp.array[wp.int32],
    source_indices: wp.array[wp.int32],
    slots: wp.array[wp.int32],
    total: wp.array[wp.int32],
):
    """Gather only persistent rigid rows; prepare overwrites all other derived state."""
    destination_k = wp.tid()
    if destination_k >= total[0]:
        return
    source_k = source_indices[destination_k]
    slot = slots[destination_k]
    if destination_k == offsets[slot]:
        packed_headers.data[_OFF_CONTACT_FIRST, slot] = reinterpret_int_as_float(destination_k)
    for row in range(CC_IMPULSE_DWORDS_PER_CONTACT):
        destination.impulses[row, destination_k] = source.impulses[row, source_k]
    for row in range(CC_RIGID_DWORDS_PER_CONTACT):
        _write_contact_tile(destination.lambdas, row, destination_k, _read_contact_tile(source.lambdas, row, source_k))
    cc_set_start_gap(destination, destination_k, cc_get_start_gap(source, source_k))


@wp.kernel(enable_backward=False)
def _contact_scatter_colored_rows_kernel(
    source: ContactContainer,
    destination: ContactContainer,
    packed_headers: ContactColumnContainer,
    offsets: wp.array[wp.int32],
    source_indices: wp.array[wp.int32],
    slots: wp.array[wp.int32],
    total: wp.array[wp.int32],
    restore_headers: wp.bool,
):
    source_k = wp.tid()
    if source_k >= total[0]:
        return
    destination_k = source_indices[source_k]
    slot = slots[source_k]
    if restore_headers and source_k == offsets[slot]:
        original_first = reinterpret_float_as_int(packed_headers.data[_OFF_ORIGINAL_CONTACT_FIRST, slot])
        packed_headers.data[_OFF_CONTACT_FIRST, slot] = reinterpret_int_as_float(original_first)
    for row in range(CC_IMPULSE_DWORDS_PER_CONTACT):
        destination.impulses[row, destination_k] = source.impulses[row, source_k]
    # Prepare may reset material anchors while rows are in solve order.
    # Publish those references before the next matched-history snapshot.
    for row in range(6, 12):
        _write_contact_tile(destination.lambdas, row, destination_k, _read_contact_tile(source.lambdas, row, source_k))


def contact_pack_colored_headers(
    source: ContactColumnContainer,
    destination: ContactColumnContainer,
    element_ids_by_color: wp.array[wp.int32],
    num_active_constraints: wp.array[wp.int32],
    contact_offset: int,
    capacity: int,
    device: wp.DeviceLike = None,
) -> None:
    """Gather contact headers into the partitioner's color-slot order."""
    wp.launch(
        _contact_pack_colored_headers_kernel,
        dim=max(1, int(capacity)),
        inputs=[source, destination, element_ids_by_color, num_active_constraints, wp.int32(contact_offset)],
        device=device,
    )


def contact_build_colored_row_offsets(
    packed_headers: ContactColumnContainer,
    element_ids_by_color: wp.array[wp.int32],
    num_active_constraints: wp.array[wp.int32],
    contact_offset: int,
    counts: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    source_indices: wp.array[wp.int32],
    slots: wp.array[wp.int32],
    total: wp.array[wp.int32],
    capacity: int,
    device: wp.DeviceLike = None,
) -> None:
    """Build general exclusive row offsets for color-ordered contact columns."""
    wp.launch(
        _contact_colored_row_counts_kernel,
        dim=max(1, int(capacity)),
        inputs=[
            packed_headers,
            element_ids_by_color,
            num_active_constraints,
            wp.int32(contact_offset),
            counts,
        ],
        device=device,
    )
    wp.utils.array_scan(counts, offsets, inclusive=False)
    wp.launch(
        _contact_build_colored_row_map_kernel,
        dim=max(1, int(capacity)),
        inputs=[
            packed_headers,
            element_ids_by_color,
            num_active_constraints,
            wp.int32(contact_offset),
            offsets,
            source_indices,
            slots,
        ],
        device=device,
    )
    wp.launch(
        _contact_colored_row_total_kernel,
        dim=1,
        inputs=[counts, offsets, num_active_constraints, total],
        device=device,
    )


def contact_gather_colored_rows(
    source: ContactContainer,
    destination: ContactContainer,
    packed_headers: ContactColumnContainer,
    offsets: wp.array[wp.int32],
    source_indices: wp.array[wp.int32],
    slots: wp.array[wp.int32],
    total: wp.array[wp.int32],
    row_capacity: int,
    device: wp.DeviceLike = None,
    *,
    rigid_only: bool = False,
) -> None:
    """Gather iterate rows and switch packed headers to color-order indices."""
    wp.launch(
        _contact_gather_colored_rigid_rows_kernel if rigid_only else _contact_gather_colored_rows_kernel,
        dim=max(1, int(row_capacity)),
        inputs=[
            source,
            destination,
            packed_headers,
            offsets,
            source_indices,
            slots,
            total,
        ],
        device=device,
    )


def contact_scatter_colored_rows(
    source: ContactContainer,
    destination: ContactContainer,
    packed_headers: ContactColumnContainer,
    offsets: wp.array[wp.int32],
    source_indices: wp.array[wp.int32],
    slots: wp.array[wp.int32],
    total: wp.array[wp.int32],
    row_capacity: int,
    device: wp.DeviceLike = None,
    *,
    restore_headers: bool = True,
) -> None:
    """Scatter accumulated impulses to canonical rows.

    With ``restore_headers`` the packed headers switch back to canonical
    contact indices; a scatter between substeps keeps them in color order
    for the substeps that still solve the gathered rows.
    """
    wp.launch(
        _contact_scatter_colored_rows_kernel,
        dim=max(1, int(row_capacity)),
        inputs=[
            source,
            destination,
            packed_headers,
            offsets,
            source_indices,
            slots,
            total,
            wp.bool(restore_headers),
        ],
        device=device,
    )


@wp.func
def _col_write_float(c: ContactColumnContainer, off: wp.int32, local_cid: wp.int32, v: wp.float32):
    write2d_f32(c.data, off, local_cid, v)


@wp.func
def contact_accumulate_time_us(c: ContactColumnContainer, local_cid: wp.int32, t_us: wp.float32):
    """Atomic-add ``t_us`` microseconds into the column's ``time_us`` slot."""
    wp.atomic_add(c.data, CONTACT_TIME_US_OFFSET, local_cid, t_us)


# ---------------------------------------------------------------------------
# ContactViews -- bundle Newton Contacts arrays into a single wp.struct
# ---------------------------------------------------------------------------


@wp.struct
class ContactViews:
    """Kernel-visible view onto a Newton :class:`Contacts` buffer.

    Carries only the arrays consumed by the contact ingest / prepare /
    iterate / gather kernels. Soft-contact arrays (stiffness, damping,
    friction) may be zero-length sentinels for scenes without them.
    """

    rigid_contact_count: wp.array[wp.int32]

    #: Contact points in each shape's body frame.
    rigid_contact_point0: wp.array[wp.vec3f]
    rigid_contact_point1: wp.array[wp.vec3f]
    #: World-space normal, shape 0 -> shape 1, unit length.
    rigid_contact_normal: wp.array[wp.vec3f]

    rigid_contact_shape0: wp.array[wp.int32]
    rigid_contact_shape1: wp.array[wp.int32]

    #: Index of previous-frame matched contact, or MATCH_NOT_FOUND/MATCH_BROKEN.
    rigid_contact_match_index: wp.array[wp.int32]

    #: Surface thicknesses [m] folded into penetration depth.
    rigid_contact_margin0: wp.array[wp.float32]
    rigid_contact_margin1: wp.array[wp.float32]

    #: ``model.shape_body``.
    shape_body: wp.array[wp.int32]
    #: ``model.shape_type`` (or unified collision-pipeline shape types).
    shape_type: wp.array[wp.int32]

    #: Soft-contact stiffness [N/m] / damping [N·s/m]. ``0`` falls
    #: back to the legacy Box2D hertz-based normal row.
    rigid_contact_stiffness: wp.array[wp.float32]
    rigid_contact_damping: wp.array[wp.float32]
    #: Shape-authored (stiffness, damping), empty when all shapes use the defaults.
    shape_compliance: wp.array[wp.vec2f]
    default_shape_compliance: wp.vec2f
    #: Per-contact friction scale. ``0`` leaves material friction unchanged.
    rigid_contact_friction: wp.array[wp.float32]
    #: Surface velocity of shape 1 minus shape 0 [m/s] (conveyor surfaces), or empty.
    rigid_contact_surface_velocity: wp.array[wp.vec3f]
    #: Terminal normal velocity [m/s] and signed time until impact [s] for each source contact.
    restitution_target: wp.array[wp.vec2f]
    #: Per contact and side, the witness of a contact on a cylinder's curved side moved onto
    #: the cylinder's axis (xyz, body frame) and its distance to the axis [m] (w, zero for
    #: other contacts), or empty when no body carries a cylinder. See
    #: :func:`contact_side_witness`.
    side_witness0: wp.array[wp.vec4f]
    side_witness1: wp.array[wp.vec4f]


def contact_views_make(
    rigid_contact_count: wp.array,
    rigid_contact_point0: wp.array,
    rigid_contact_point1: wp.array,
    rigid_contact_normal: wp.array,
    rigid_contact_shape0: wp.array,
    rigid_contact_shape1: wp.array,
    rigid_contact_match_index: wp.array,
    rigid_contact_margin0: wp.array,
    rigid_contact_margin1: wp.array,
    shape_body: wp.array,
    shape_type: wp.array,
    rigid_contact_stiffness: wp.array,
    rigid_contact_damping: wp.array,
    rigid_contact_friction: wp.array,
    rigid_contact_surface_velocity: wp.array | None = None,
    side_witness0: wp.array | None = None,
    side_witness1: wp.array | None = None,
) -> ContactViews:
    """Build a :class:`ContactViews` from allocated Warp arrays.

    Soft-contact arrays are optional on Newton's Contacts; the caller
    must substitute a zero-length sentinel when unset.
    """
    v = ContactViews()
    v.rigid_contact_count = rigid_contact_count
    v.rigid_contact_point0 = rigid_contact_point0
    v.rigid_contact_point1 = rigid_contact_point1
    v.rigid_contact_normal = rigid_contact_normal
    v.rigid_contact_shape0 = rigid_contact_shape0
    v.rigid_contact_shape1 = rigid_contact_shape1
    v.rigid_contact_match_index = rigid_contact_match_index
    v.rigid_contact_margin0 = rigid_contact_margin0
    v.rigid_contact_margin1 = rigid_contact_margin1
    v.shape_body = shape_body
    v.shape_type = shape_type
    v.rigid_contact_stiffness = rigid_contact_stiffness
    v.rigid_contact_damping = rigid_contact_damping
    v.rigid_contact_friction = rigid_contact_friction
    v.rigid_contact_surface_velocity = (
        rigid_contact_surface_velocity
        if rigid_contact_surface_velocity is not None
        else wp.empty(0, dtype=wp.vec3f, device=rigid_contact_count.device)
    )
    empty_witness = None
    if side_witness0 is None or side_witness1 is None:
        empty_witness = wp.empty(0, dtype=wp.vec4f, device=rigid_contact_count.device)
    v.side_witness0 = side_witness0 if side_witness0 is not None else empty_witness
    v.side_witness1 = side_witness1 if side_witness1 is not None else empty_witness
    return v


@wp.func
def contact_pd_coefficients(
    views: ContactViews,
    row: wp.int32,
    depth: wp.float32,
    inverse_mass: wp.float32,
    dt: wp.float32,
    cc: ContactContainer,
):
    """Resolve an explicit contact override or the authored arithmetic-mean shape spring.

    An explicit stiffness without damping is damped at the default damping ratio.
    An authored spring the sweep schedule cannot keep stable on a resting stack
    (:func:`contact_spring_stable`) is replaced by the stiffest stable spring at
    the default damping ratio, never stiffer than authored.
    """
    k, d = wp.float32(0.0), wp.float32(0.0)
    if row < views.rigid_contact_stiffness.shape[0]:
        k = views.rigid_contact_stiffness[row]
    if row < views.rigid_contact_damping.shape[0]:
        d = views.rigid_contact_damping[row]
    if k > 0.0 or d > 0.0:
        if d <= 0.0 and inverse_mass > 0.0:
            # Zero damping means none was set (hydroelastic contacts carry only a stiffness).
            # An undamped row returns its whole penetration as separation speed, so damp the
            # spring the row applies (Nyquist-limited like pd_coefficients) at the default ratio.
            k_applied = wp.min(k, PHOENX_BOOST_CONTACT_NORMAL / (inverse_mass * dt * dt))
            d = wp.float32(2.0) * DEFAULT_DAMPING_RATIO * wp.sqrt(k_applied / inverse_mass)
        return pd_coefficients(k, d, depth, inverse_mass, dt, PHOENX_BOOST_CONTACT_NORMAL)

    count = views.shape_compliance.shape[0]
    if count > 0:
        a, b = views.rigid_contact_shape0[row], views.rigid_contact_shape1[row]
        if 0 <= a and a < count and 0 <= b and b < count:
            first, second = views.shape_compliance[a], views.shape_compliance[b]
            defaults = views.default_shape_compliance
            if wp.length_sq(first - defaults) != 0.0 or wp.length_sq(second - defaults) != 0.0:
                coefficients = 0.5 * (first + second)
                stiffness, damping = coefficients[0], coefficients[1]
                omega = wp.sqrt(wp.max(stiffness, wp.float32(0.0)) * inverse_mass)
                if omega > wp.float32(0.0) and not contact_spring_stable(
                    omega * dt, damping * inverse_mass / (wp.float32(2.0) * omega), cc.spring_sweeps, cc.spring_relax
                ):
                    omega = wp.min(omega, cc.spring_omega_dt / dt)
                    stiffness = omega * omega / inverse_mass
                    damping = wp.float32(2.0) * DEFAULT_DAMPING_RATIO * omega / inverse_mass
                # Preserve the physical static deflection F/k at every timestep.
                return pd_coefficients(stiffness, damping, depth, inverse_mass, dt, wp.float32(0.0))
    return wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)


@wp.func
def contact_side_witness(contacts: ContactViews, k: wp.int32, side: wp.int32):
    """Return a contact side's body-frame witness and the margin [m] it adds to the side's margin.

    The collision record places the witness of a contact on a cylinder's curved side on the
    surface. A solver step moves witnesses with their bodies, and a surface witness turns away
    from the contact as the cylinder rolls; the side is the Minkowski sum of the axis and the
    radius, so its witness on the axis, offset by its distance to the axis, describes the same
    contact and stays below the axis however the cylinder turns. Other witnesses are returned
    unchanged with no added margin.
    """
    point = contacts.rigid_contact_point0[k]
    if side == wp.int32(1):
        point = contacts.rigid_contact_point1[k]
    extra = wp.float32(0.0)
    if contacts.side_witness0.shape[0] > 0:
        witness = contacts.side_witness0[k]
        if side == wp.int32(1):
            witness = contacts.side_witness1[k]
        if witness[3] > wp.float32(0.0):
            point = wp.vec3f(witness[0], witness[1], witness[2])
            extra = witness[3]
    return point, extra


_SIDE_SINE = wp.constant(math.sin(math.radians(2.0)))
_SIDE_COSINE = wp.constant(math.cos(math.radians(2.0)))


@wp.func
def _cylinder_side_witness(
    point: wp.vec3f,
    outward_local: wp.vec3f,
    shape_transform: wp.transform,
    radius: wp.float32,
) -> wp.vec4f:
    """Axis witness and its distance to the axis for a witness on a cylinder's side, else zero."""
    axis = wp.quat_rotate(wp.transform_get_rotation(shape_transform), wp.vec3f(0.0, 0.0, 1.0))
    if wp.abs(wp.dot(axis, outward_local)) > _SIDE_SINE:
        return wp.vec4f(0.0)
    center = wp.transform_get_translation(shape_transform)
    offset = point - center
    along = wp.dot(offset, axis)
    radial = offset - along * axis
    distance = wp.length(radial)
    # The normal is radial: it leaves the axis through the witness.
    if distance < wp.float32(0.5) * radius or wp.dot(radial, outward_local) < _SIDE_COSINE * distance:
        return wp.vec4f(0.0)
    on_axis = center + along * axis
    return wp.vec4f(on_axis[0], on_axis[1], on_axis[2], distance)


@wp.kernel(enable_backward=False)
def derive_side_witness_kernel(
    contacts: ContactViews,
    body_orientation: wp.array[wp.quatf],
    shape_transform: wp.array[wp.transform],
    shape_scale: wp.array[wp.vec3f],
    side_witness0: wp.array[wp.vec4f],
    side_witness1: wp.array[wp.vec4f],
):
    """Classify each contact side at the pose the collision pass found it, see :func:`contact_side_witness`."""
    k = wp.tid()
    if k >= wp.min(contacts.rigid_contact_count[0], side_witness0.shape[0]):
        return
    normal = contacts.rigid_contact_normal[k]
    for side in range(2):
        shape = contacts.rigid_contact_shape0[k]
        point = contacts.rigid_contact_point0[k]
        outward = normal
        if side == 1:
            shape = contacts.rigid_contact_shape1[k]
            point = contacts.rigid_contact_point1[k]
            outward = -normal
        witness = wp.vec4f(0.0)
        if shape >= 0 and shape < shape_transform.shape[0]:
            body = contacts.shape_body[shape]
            if body > 0 and contacts.shape_type[shape] == wp.int32(GeoType.CYLINDER):
                outward_local = wp.quat_rotate_inv(body_orientation[body], outward)
                witness = _cylinder_side_witness(point, outward_local, shape_transform[shape], shape_scale[shape][0])
        if side == 0:
            side_witness0[k] = witness
        else:
            side_witness1[k] = witness


@wp.func
def _contact_uses_stale_anchor_start_gap(contacts: ContactViews, k: wp.int32) -> bool:
    shape0 = contacts.rigid_contact_shape0[k]
    shape1 = contacts.rigid_contact_shape1[k]
    shape_type_count = contacts.shape_type.shape[0]
    uses_start_gap = False
    if shape0 >= wp.int32(0) and shape0 < shape_type_count:
        type0 = contacts.shape_type[shape0]
        uses_start_gap = (
            type0 == wp.int32(GeoType.MESH)
            or type0 == wp.int32(GeoType.HFIELD)
            or type0 == wp.int32(GeoType.TETRAHEDRON)
        )
    if shape1 >= wp.int32(0) and shape1 < shape_type_count:
        type1 = contacts.shape_type[shape1]
        uses_start_gap = (
            uses_start_gap
            or type1 == wp.int32(GeoType.MESH)
            or type1 == wp.int32(GeoType.HFIELD)
            or type1 == wp.int32(GeoType.TETRAHEDRON)
        )
    return uses_start_gap


# ---------------------------------------------------------------------------
# Typed accessors -- header fields
# ---------------------------------------------------------------------------


@wp.func
def contact_get_body1(c: ContactColumnContainer, local_cid: wp.int32) -> wp.int32:
    return _col_read_int(c, _OFF_BODY1, local_cid)


@wp.func
def contact_set_body1(c: ContactColumnContainer, local_cid: wp.int32, v: wp.int32):
    _col_write_int(c, _OFF_BODY1, local_cid, v)


@wp.func
def contact_get_body2(c: ContactColumnContainer, local_cid: wp.int32) -> wp.int32:
    return _col_read_int(c, _OFF_BODY2, local_cid)


@wp.func
def contact_set_body2(c: ContactColumnContainer, local_cid: wp.int32, v: wp.int32):
    _col_write_int(c, _OFF_BODY2, local_cid, v)


@wp.func
def contact_get_friction(c: ContactColumnContainer, local_cid: wp.int32) -> wp.float32:
    return _col_read_float(c, _OFF_FRICTION, local_cid)


@wp.func
def contact_set_friction(c: ContactColumnContainer, local_cid: wp.int32, v: wp.float32):
    _col_write_float(c, _OFF_FRICTION, local_cid, v)


@wp.func
def contact_get_friction_dynamic(c: ContactColumnContainer, local_cid: wp.int32) -> wp.float32:
    return _col_read_float(c, _OFF_FRICTION_DYNAMIC, local_cid)


@wp.func
def contact_set_friction_dynamic(c: ContactColumnContainer, local_cid: wp.int32, v: wp.float32):
    _col_write_float(c, _OFF_FRICTION_DYNAMIC, local_cid, v)


@wp.func
def contact_get_contact_first(c: ContactColumnContainer, local_cid: wp.int32) -> wp.int32:
    return _col_read_int(c, _OFF_CONTACT_FIRST, local_cid)


@wp.func
def contact_set_contact_first(c: ContactColumnContainer, local_cid: wp.int32, v: wp.int32):
    _col_write_int(c, _OFF_CONTACT_FIRST, local_cid, v)


@wp.func
def contact_get_contact_count(c: ContactColumnContainer, local_cid: wp.int32) -> wp.int32:
    return _col_read_int(c, _OFF_CONTACT_COUNT, local_cid)


@wp.func
def contact_set_contact_count(c: ContactColumnContainer, local_cid: wp.int32, v: wp.int32):
    _col_write_int(c, _OFF_CONTACT_COUNT, local_cid, v)


# Per-side endpoint metadata for cloth-aware contact iterate.


@wp.func
def contact_get_side0_kind(c: ContactColumnContainer, local_cid: wp.int32) -> wp.int32:
    return _col_read_int(c, _OFF_SIDE0_KIND, local_cid)


@wp.func
def contact_set_side0_kind(c: ContactColumnContainer, local_cid: wp.int32, v: wp.int32):
    _col_write_int(c, _OFF_SIDE0_KIND, local_cid, v)


@wp.func
def contact_get_side1_kind(c: ContactColumnContainer, local_cid: wp.int32) -> wp.int32:
    return _col_read_int(c, _OFF_SIDE1_KIND, local_cid)


@wp.func
def contact_set_side1_kind(c: ContactColumnContainer, local_cid: wp.int32, v: wp.int32):
    _col_write_int(c, _OFF_SIDE1_KIND, local_cid, v)


@wp.func
def contact_get_side0_nodes_extra(c: ContactColumnContainer, local_cid: wp.int32) -> wp.vec3i:
    return wp.vec3i(
        _col_read_int(c, _OFF_SIDE0_NODES_EXTRA + wp.int32(0), local_cid),
        _col_read_int(c, _OFF_SIDE0_NODES_EXTRA + wp.int32(1), local_cid),
        _col_read_int(c, _OFF_SIDE0_NODES_EXTRA + wp.int32(2), local_cid),
    )


@wp.func
def contact_set_side0_nodes_extra(c: ContactColumnContainer, local_cid: wp.int32, v: wp.vec3i):
    _col_write_int(c, _OFF_SIDE0_NODES_EXTRA + wp.int32(0), local_cid, v[0])
    _col_write_int(c, _OFF_SIDE0_NODES_EXTRA + wp.int32(1), local_cid, v[1])
    _col_write_int(c, _OFF_SIDE0_NODES_EXTRA + wp.int32(2), local_cid, v[2])


@wp.func
def contact_get_side1_nodes_extra(c: ContactColumnContainer, local_cid: wp.int32) -> wp.vec3i:
    return wp.vec3i(
        _col_read_int(c, _OFF_SIDE1_NODES_EXTRA + wp.int32(0), local_cid),
        _col_read_int(c, _OFF_SIDE1_NODES_EXTRA + wp.int32(1), local_cid),
        _col_read_int(c, _OFF_SIDE1_NODES_EXTRA + wp.int32(2), local_cid),
    )


@wp.func
def contact_set_side1_nodes_extra(c: ContactColumnContainer, local_cid: wp.int32, v: wp.vec3i):
    _col_write_int(c, _OFF_SIDE1_NODES_EXTRA + wp.int32(0), local_cid, v[0])
    _col_write_int(c, _OFF_SIDE1_NODES_EXTRA + wp.int32(1), local_cid, v[1])
    _col_write_int(c, _OFF_SIDE1_NODES_EXTRA + wp.int32(2), local_cid, v[2])


@wp.func
def contact_get_side0_slots_extra(c: ContactColumnContainer, local_cid: wp.int32) -> wp.vec3i:
    return wp.vec3i(
        _col_read_int(c, _OFF_SIDE0_SLOTS_EXTRA + wp.int32(0), local_cid),
        _col_read_int(c, _OFF_SIDE0_SLOTS_EXTRA + wp.int32(1), local_cid),
        _col_read_int(c, _OFF_SIDE0_SLOTS_EXTRA + wp.int32(2), local_cid),
    )


@wp.func
def contact_set_side0_slots_extra(c: ContactColumnContainer, local_cid: wp.int32, v: wp.vec3i):
    _col_write_int(c, _OFF_SIDE0_SLOTS_EXTRA + wp.int32(0), local_cid, v[0])
    _col_write_int(c, _OFF_SIDE0_SLOTS_EXTRA + wp.int32(1), local_cid, v[1])
    _col_write_int(c, _OFF_SIDE0_SLOTS_EXTRA + wp.int32(2), local_cid, v[2])


@wp.func
def contact_get_side1_slots_extra(c: ContactColumnContainer, local_cid: wp.int32) -> wp.vec3i:
    return wp.vec3i(
        _col_read_int(c, _OFF_SIDE1_SLOTS_EXTRA + wp.int32(0), local_cid),
        _col_read_int(c, _OFF_SIDE1_SLOTS_EXTRA + wp.int32(1), local_cid),
        _col_read_int(c, _OFF_SIDE1_SLOTS_EXTRA + wp.int32(2), local_cid),
    )


@wp.func
def contact_set_side1_slots_extra(c: ContactColumnContainer, local_cid: wp.int32, v: wp.vec3i):
    _col_write_int(c, _OFF_SIDE1_SLOTS_EXTRA + wp.int32(0), local_cid, v[0])
    _col_write_int(c, _OFF_SIDE1_SLOTS_EXTRA + wp.int32(1), local_cid, v[1])
    _col_write_int(c, _OFF_SIDE1_SLOTS_EXTRA + wp.int32(2), local_cid, v[2])


@wp.func
def contact_get_slot1(c: ContactColumnContainer, local_cid: wp.int32) -> wp.int32:
    return _col_read_int(c, _OFF_SLOT1, local_cid)


@wp.func
def contact_set_slot1(c: ContactColumnContainer, local_cid: wp.int32, v: wp.int32):
    _col_write_int(c, _OFF_SLOT1, local_cid, v)


@wp.func
def contact_get_slot2(c: ContactColumnContainer, local_cid: wp.int32) -> wp.int32:
    return _col_read_int(c, _OFF_SLOT2, local_cid)


@wp.func
def contact_set_slot2(c: ContactColumnContainer, local_cid: wp.int32, v: wp.int32):
    _col_write_int(c, _OFF_SLOT2, local_cid, v)


@wp.func
def contact_get_count1(c: ContactColumnContainer, local_cid: wp.int32) -> wp.int32:
    return _col_read_int(c, _OFF_COUNT1, local_cid)


@wp.func
def contact_set_count1(c: ContactColumnContainer, local_cid: wp.int32, v: wp.int32):
    _col_write_int(c, _OFF_COUNT1, local_cid, v)


@wp.func
def contact_get_count2(c: ContactColumnContainer, local_cid: wp.int32) -> wp.int32:
    return _col_read_int(c, _OFF_COUNT2, local_cid)


@wp.func
def contact_set_count2(c: ContactColumnContainer, local_cid: wp.int32, v: wp.int32):
    _col_write_int(c, _OFF_COUNT2, local_cid, v)


@wp.func
def contact_get_side0_counts_extra(c: ContactColumnContainer, local_cid: wp.int32) -> wp.vec3i:
    return wp.vec3i(
        _col_read_int(c, _OFF_SIDE0_COUNTS_EXTRA + wp.int32(0), local_cid),
        _col_read_int(c, _OFF_SIDE0_COUNTS_EXTRA + wp.int32(1), local_cid),
        _col_read_int(c, _OFF_SIDE0_COUNTS_EXTRA + wp.int32(2), local_cid),
    )


@wp.func
def contact_set_side0_counts_extra(c: ContactColumnContainer, local_cid: wp.int32, v: wp.vec3i):
    _col_write_int(c, _OFF_SIDE0_COUNTS_EXTRA + wp.int32(0), local_cid, v[0])
    _col_write_int(c, _OFF_SIDE0_COUNTS_EXTRA + wp.int32(1), local_cid, v[1])
    _col_write_int(c, _OFF_SIDE0_COUNTS_EXTRA + wp.int32(2), local_cid, v[2])


@wp.func
def contact_get_side1_counts_extra(c: ContactColumnContainer, local_cid: wp.int32) -> wp.vec3i:
    return wp.vec3i(
        _col_read_int(c, _OFF_SIDE1_COUNTS_EXTRA + wp.int32(0), local_cid),
        _col_read_int(c, _OFF_SIDE1_COUNTS_EXTRA + wp.int32(1), local_cid),
        _col_read_int(c, _OFF_SIDE1_COUNTS_EXTRA + wp.int32(2), local_cid),
    )


@wp.func
def contact_set_side1_counts_extra(c: ContactColumnContainer, local_cid: wp.int32, v: wp.vec3i):
    _col_write_int(c, _OFF_SIDE1_COUNTS_EXTRA + wp.int32(0), local_cid, v[0])
    _col_write_int(c, _OFF_SIDE1_COUNTS_EXTRA + wp.int32(1), local_cid, v[1])
    _col_write_int(c, _OFF_SIDE1_COUNTS_EXTRA + wp.int32(2), local_cid, v[2])


# ---------------------------------------------------------------------------
# Prepare / iterate (rigid single-sweep) live in
# :mod:`constraint_contact_solve`. One factory there generates both rigid
# and cloth-aware variants via ``wp.static(cloth_support)``. This file
# keeps only the multi-sweep ``*_at_multi`` rigid-only path used by the
# fast-tail kernels (different register-caching pattern).
# ---------------------------------------------------------------------------


@wp.func
def contact_pair_friction_mode(constraints: ContactColumnContainer, shape_a: wp.int32, shape_b: wp.int32) -> wp.int32:
    """Return the :class:`~newton.ShapeFrictionMode` bits of a shape pair.

    Shape indices past the rigid shapes are deformable endpoints, which count as ``NONE``.
    """
    count = constraints.shape_friction_mode.shape[0]
    return contact_friction_mode(
        constraints.shape_friction_mode, wp.where(shape_a < count, shape_a, -1), wp.where(shape_b < count, shape_b, -1)
    )


@wp.func
def contact_angular_friction(
    constraints: ContactColumnContainer,
    cid: wp.int32,
    cc: ContactContainer,
    contact_first: wp.int32,
    contact_count: wp.int32,
    w1: wp.vec3f,
    w2: wp.vec3f,
    inv_inertia1: wp.mat33f,
    inv_inertia2: wp.mat33f,
):
    """Solve a column's torsional and rolling friction; return the new angular velocities.

    Newton's law bounds the moment about the contact normal by ``mu_torsional * N`` and
    the rolling moment by ``mu_rolling * N``, with ``N`` the column's normal impulse. The
    axis is the first contact's normal: exact for a planar manifold, and an approximation
    when body-pair grouping bundles shape pairs with different normals into one column.
    """
    mu = constraints.angular_friction[cid]
    if mu[0] == wp.float32(0.0) and mu[1] == wp.float32(0.0):
        return w1, w2
    load = wp.float32(0.0)
    for i in range(contact_count):
        load += wp.max(cc_get_normal_lambda(cc, contact_first + i), wp.float32(0.0))
    n = cc_get_normal(cc, contact_first)
    t1 = wp.normalize(wp.cross(n, wp.vec3f(1.0, 0.0, 0.0)))
    if wp.abs(n[0]) > wp.float32(0.9):
        t1 = wp.normalize(wp.cross(n, wp.vec3f(0.0, 1.0, 0.0)))
    t2 = wp.cross(n, t1)
    mobility = inv_inertia1 + inv_inertia2
    accumulated = constraints.angular_impulse[cid]

    # Torsion about the normal.
    torsion_old = wp.dot(accumulated, n)
    torsion = torsion_old
    k_n = wp.dot(n, mobility * n)
    if k_n > wp.float32(0.0):
        limit = mu[0] * load
        torsion = wp.clamp(torsion_old - wp.dot(w2 - w1, n) / k_n, -limit, limit)
        delta = (torsion - torsion_old) * n
        w1 = w1 - inv_inertia1 * delta
        w2 = w2 + inv_inertia2 * delta

    # Rolling on the tangent plane: one 2x2 block clamped to a disk.
    rolling_old = wp.vec2f(wp.dot(accumulated, t1), wp.dot(accumulated, t2))
    rolling = rolling_old
    a = wp.dot(t1, mobility * t1)
    b = wp.dot(t1, mobility * t2)
    c = wp.dot(t2, mobility * t2)
    det = a * c - b * b
    if det > wp.float32(0.0):
        relative = w2 - w1
        u = wp.vec2f(wp.dot(relative, t1), wp.dot(relative, t2))
        rolling = rolling_old - wp.vec2f(c * u[0] - b * u[1], a * u[1] - b * u[0]) / det
        limit = mu[1] * load
        magnitude = wp.length(rolling)
        if magnitude > limit:
            rolling = rolling * (limit / magnitude)
        delta = (rolling[0] - rolling_old[0]) * t1 + (rolling[1] - rolling_old[1]) * t2
        w1 = w1 - inv_inertia1 * delta
        w2 = w2 + inv_inertia2 * delta
    constraints.angular_impulse[cid] = torsion * n + rolling[0] * t1 + rolling[1] * t2
    return w1, w2


def _make_contact_iterate_at_multi(has_soft_contact_pd: bool):
    @wp.func
    def impl(
        constraints: ContactColumnContainer,
        cid: wp.int32,
        base_offset: wp.int32,
        bodies: BodyContainer,
        particles: ParticleContainer,
        num_bodies: wp.int32,
        body_pair: ConstraintBodies,
        idt: wp.float32,
        cc: ContactContainer,
        contacts: ContactViews,
        use_bias: wp.bool,
        num_sweeps: wp.int32,
        copy_state: CopyStateContainer,
        parallel_id: wp.int32,
        sor_boost: wp.float32,
    ):
        """Run one contact column for ``num_sweeps`` local sweeps.

        Callers must preserve global color order when multiple colors are
        active; local multi-sweeps are only equivalent for single-color worlds.
        """
        b1 = body_pair.b1
        b2 = body_pair.b2

        contact_first = contact_get_contact_first(constraints, cid)
        contact_count = contact_get_contact_count(constraints, cid)
        if contact_count == 0:
            return

        mu_s = contact_get_friction(constraints, cid)
        mu_k = contact_get_friction_dynamic(constraints, cid)

        _bias_rate, mass_coeff, impulse_coeff = cc_soft_coefficients(cc, idt)

        # ``contact_iterate_at_multi`` is only invoked from the multi-world
        # fast-tail kernel, where mass splitting is rejected at construction
        # time. Use direct SoA reads (no slot lookup) so NVRTC doesn't compile
        # the unreachable ``read_*_unified`` slow path into the kernel binary.
        v1, w1 = body_load_vw(bodies, b1)
        v2, w2 = body_load_vw(bodies, b2)
        inv_mass1 = bodies.inverse_mass[b1]
        inv_mass2 = bodies.inverse_mass[b2]
        inv_inertia1 = mat33_from_sym6(body_load_inv_inertia_sym6(bodies, b1))
        inv_inertia2 = mat33_from_sym6(body_load_inv_inertia_sym6(bodies, b2))

        it = wp.int32(0)
        while it < num_sweeps:
            for i in range(contact_count):
                k = contact_first + i

                n = cc_get_normal(cc, k)
                t1_dir = cc_get_tangent1(cc, k)
                t2_dir = wp.cross(n, t1_dir)
                r1 = cc_get_r0(cc, k)
                r2 = cc_get_r1(cc, k)
                eff_n = cc_get_eff_n(cc, k)
                eff_t1 = cc_get_eff_t1(cc, k)
                eff_t2 = cc_get_eff_t2(cc, k)
                bias_val = cc_get_bias(cc, k)
                speculative_bias = bias_val
                bias_t1_val = cc_get_bias_t1(cc, k)
                bias_t2_val = cc_get_bias_t2(cc, k)
                is_speculative = speculative_bias > wp.float32(0.0)
                if is_speculative and not use_bias:
                    continue
                if not use_bias:
                    bias_val = wp.float32(0.0)
                    bias_t1_val = wp.float32(0.0)
                    bias_t2_val = wp.float32(0.0)
                if wp.static(has_soft_contact_pd):
                    # The tangent rows solve slip plus bias; a conveyor's target slip is a
                    # velocity target, so it stays in the relax sweeps too.
                    target = cc_get_surface_target(cc, k)
                    bias_t1_val += target[0]
                    bias_t2_val += target[1]

                pd_eff_soft_n = wp.float32(0.0)
                pd_gamma_n = wp.float32(0.0)
                pd_bias_n = wp.float32(0.0)
                if wp.static(has_soft_contact_pd):
                    pd_eff_soft_n = cc_get_pd_eff_soft(cc, k)
                    if pd_eff_soft_n > wp.float32(0.0):
                        pd_gamma_n = cc_get_pd_gamma(cc, k)
                        pd_bias_n = cc_get_pd_bias(cc, k)
                if use_bias:
                    mass_coeff_n = mass_coeff
                    impulse_coeff_n = impulse_coeff
                    mu_s_eff = mu_s
                    mu_k_eff = mu_k
                    if is_speculative:
                        mu_s_eff = wp.float32(0.0)
                        mu_k_eff = wp.float32(0.0)
                else:
                    mass_coeff_n = wp.float32(1.0)
                    impulse_coeff_n = wp.float32(0.0)
                    mu_s_eff = mu_s
                    mu_k_eff = mu_k
                if wp.static(has_soft_contact_pd):
                    update = contact_frame_velocity_update(
                        cc,
                        k,
                        n,
                        t1_dir,
                        t2_dir,
                        r1,
                        r2,
                        v1,
                        w1,
                        v2,
                        w2,
                        inv_mass1,
                        inv_mass2,
                        inv_inertia1,
                        inv_inertia2,
                        eff_n,
                        eff_t1,
                        eff_t2,
                        bias_val,
                        bias_t1_val,
                        bias_t2_val,
                        mu_s_eff,
                        mu_k_eff,
                        mass_coeff_n,
                        impulse_coeff_n,
                        sor_boost,
                        pd_eff_soft_n,
                        pd_gamma_n,
                        pd_bias_n,
                    )
                else:
                    update = contact_frame_velocity_update_no_soft_pd(
                        cc,
                        k,
                        n,
                        t1_dir,
                        t2_dir,
                        r1,
                        r2,
                        v1,
                        w1,
                        v2,
                        w2,
                        inv_mass1,
                        inv_mass2,
                        inv_inertia1,
                        inv_inertia2,
                        eff_n,
                        eff_t1,
                        eff_t2,
                        bias_val,
                        bias_t1_val,
                        bias_t2_val,
                        mu_s_eff,
                        mu_k_eff,
                        mass_coeff_n,
                        impulse_coeff_n,
                        sor_boost,
                        wp.float32(0.0),
                        wp.float32(0.0),
                        wp.float32(0.0),
                    )
                v1 = update.v_a
                w1 = update.w_a
                v2 = update.v_b
                w2 = update.w_b
            if constraints.angular_impulse.shape[0] > cid:
                w1, w2 = contact_angular_friction(
                    constraints, cid, cc, contact_first, contact_count, w1, w2, inv_inertia1, inv_inertia2
                )
            it += 1

        # Direct SoA writes -- fast-tail-only function (no mass splitting).
        body_store_vw(bodies, b1, v1, w1)
        body_store_vw(bodies, b2, v2, w2)

    return impl


contact_iterate_at_multi = _make_contact_iterate_at_multi(has_soft_contact_pd=True)
contact_iterate_at_multi_no_soft_pd = _make_contact_iterate_at_multi(has_soft_contact_pd=False)


@wp.func
def contact_iterate_multi(
    constraints: ContactColumnContainer,
    cid: wp.int32,
    bodies: BodyContainer,
    particles: ParticleContainer,
    num_bodies: wp.int32,
    idt: wp.float32,
    cc: ContactContainer,
    contacts: ContactViews,
    use_bias: wp.bool,
    num_sweeps: wp.int32,
    copy_state: CopyStateContainer,
    parallel_id: wp.int32,
    sor_boost: wp.float32,
):
    if contact_owned_elsewhere(constraints, cid):
        return
    b1 = contact_get_body1(constraints, cid)
    b2 = contact_get_body2(constraints, cid)
    # Sleep-transition safety (drop frozen-vs-frozen contacts) is now
    # the caller's responsibility, gated at the kernel level by
    # ``wp.static(has_sleeping)``. Rigid scenes without sleeping skip
    # the 4 scattered motion_type/island_root loads entirely.
    # Access-mode flip is the caller's responsibility now -- moved out of the
    # constraint hot path into the dispatcher under ``wp.static(cloth_support)``.
    # The fast-tail kernel that calls this entry is rigid-only by design,
    # so the flip is provably a no-op there.
    body_pair = constraint_bodies_make(b1, b2)
    contact_iterate_at_multi(
        constraints,
        cid,
        wp.int32(0),
        bodies,
        particles,
        num_bodies,
        body_pair,
        idt,
        cc,
        contacts,
        use_bias,
        num_sweeps,
        copy_state,
        parallel_id,
        sor_boost,
    )


@wp.func
def contact_iterate_multi_no_soft_pd(
    constraints: ContactColumnContainer,
    cid: wp.int32,
    bodies: BodyContainer,
    particles: ParticleContainer,
    num_bodies: wp.int32,
    idt: wp.float32,
    cc: ContactContainer,
    contacts: ContactViews,
    use_bias: wp.bool,
    num_sweeps: wp.int32,
    copy_state: CopyStateContainer,
    parallel_id: wp.int32,
    sor_boost: wp.float32,
):
    if contact_owned_elsewhere(constraints, cid):
        return
    b1 = contact_get_body1(constraints, cid)
    b2 = contact_get_body2(constraints, cid)
    body_pair = constraint_bodies_make(b1, b2)
    contact_iterate_at_multi_no_soft_pd(
        constraints,
        cid,
        wp.int32(0),
        bodies,
        particles,
        num_bodies,
        body_pair,
        idt,
        cc,
        contacts,
        use_bias,
        num_sweeps,
        copy_state,
        parallel_id,
        sor_boost,
    )


# ---------------------------------------------------------------------------
# Per-column / per-contact wrench + error reporting
# ---------------------------------------------------------------------------


@wp.func
def _contact_recompute_r2(
    bodies: BodyContainer,
    contacts: ContactViews,
    b2: wp.int32,
    k: wp.int32,
    n: wp.vec3f,
) -> wp.vec3f:
    """``r2 = quat_rotate(orient2, local_p1 - body_com2) - margin1 * n``."""
    local_p1, extra1 = contact_side_witness(contacts, k, wp.int32(1))
    body_com2 = bodies.body_com[b2]
    orientation2 = bodies.orientation[b2]
    margin1 = contacts.rigid_contact_margin1[k] + extra1
    return wp.quat_rotate(orientation2, local_p1 - body_com2) - margin1 * n


@wp.func
def contact_world_wrench_at(
    constraints: ContactColumnContainer,
    cid: wp.int32,
    base_offset: wp.int32,
    bodies: BodyContainer,
    idt: wp.float32,
    cc: ContactContainer,
    contacts: ContactViews,
):
    """Column-summed world-frame wrench applied to body 2.

    Sums per-contact ``lam_n * n + lam_t1 * t1 + lam_t2 * t2``, divides
    by ``dt`` for force; torque is about body 2's COM via ``r2``.
    """
    contact_first = contact_get_contact_first(constraints, cid)
    contact_count = contact_get_contact_count(constraints, cid)
    b2 = contact_get_body2(constraints, cid)
    force = wp.vec3f(0.0, 0.0, 0.0)
    torque = wp.vec3f(0.0, 0.0, 0.0)
    for i in range(contact_count):
        k = contact_first + i
        n = cc_get_normal(cc, k)
        t1_dir = cc_get_tangent1(cc, k)
        t2_dir = wp.cross(n, t1_dir)
        r2 = _contact_recompute_r2(bodies, contacts, b2, k, n)
        lam_n = cc_get_normal_lambda(cc, k)
        lam_t1 = cc_get_tangent1_lambda(cc, k)
        lam_t2 = cc_get_tangent2_lambda(cc, k)
        imp = lam_n * n + lam_t1 * t1_dir + lam_t2 * t2_dir
        f = imp * idt
        force += f
        torque += wp.cross(r2, f)
    return force, torque


@wp.func
def contact_world_wrench(
    constraints: ContactColumnContainer,
    cid: wp.int32,
    bodies: BodyContainer,
    idt: wp.float32,
    cc: ContactContainer,
    contacts: ContactViews,
):
    return contact_world_wrench_at(constraints, cid, 0, bodies, idt, cc, contacts)


@wp.func
def contact_per_k_wrench_at(
    k: wp.int32,
    b2: wp.int32,
    bodies: BodyContainer,
    contacts: ContactViews,
    idt: wp.float32,
    cc: ContactContainer,
):
    """World-frame wrench on body 2 for one contact ``k``."""
    n = cc_get_normal(cc, k)
    t1_dir = cc_get_tangent1(cc, k)
    t2_dir = wp.cross(n, t1_dir)
    r2 = _contact_recompute_r2(bodies, contacts, b2, k, n)
    lam_n = cc_get_normal_lambda(cc, k)
    lam_t1 = cc_get_tangent1_lambda(cc, k)
    lam_t2 = cc_get_tangent2_lambda(cc, k)
    imp = lam_n * n + lam_t1 * t1_dir + lam_t2 * t2_dir
    force = imp * idt
    torque = wp.cross(r2, force)
    return force, torque


@wp.kernel(enable_backward=False)
def contact_per_contact_wrench_kernel(
    contact_cols: ContactColumnContainer,
    bodies: BodyContainer,
    cc: ContactContainer,
    contacts: ContactViews,
    num_active_columns: wp.int32,
    idt: wp.float32,
    # out
    out: wp.array[wp.spatial_vector],
):
    """Scatter per-contact wrenches into ``out[k]``. Launch dim =
    ``max_contact_columns``; each thread walks its column's contact range."""
    tid = wp.tid()
    if tid >= num_active_columns:
        return
    contact_first = contact_get_contact_first(contact_cols, tid)
    contact_count = contact_get_contact_count(contact_cols, tid)
    b2 = contact_get_body2(contact_cols, tid)
    for i in range(contact_count):
        k = contact_first + i
        f, tau = contact_per_k_wrench_at(k, b2, bodies, contacts, idt, cc)
        out[k] = wp.spatial_vector(f, tau)


@wp.kernel(enable_backward=False)
def contact_pair_wrench_kernel(
    contact_cols: ContactColumnContainer,
    bodies: BodyContainer,
    cc: ContactContainer,
    contacts: ContactViews,
    num_active_columns: wp.int32,
    idt: wp.float32,
    # out
    wrenches: wp.array[wp.spatial_vector],
    body1: wp.array[wp.int32],
    body2: wp.array[wp.int32],
    contact_count_out: wp.array[wp.int32],
):
    """Per-column summary: total wrench + ``(body1, body2)`` + contact count."""
    tid = wp.tid()
    if tid >= num_active_columns:
        wrenches[tid] = wp.spatial_vector(wp.vec3f(0.0, 0.0, 0.0), wp.vec3f(0.0, 0.0, 0.0))
        body1[tid] = -1
        body2[tid] = -1
        contact_count_out[tid] = 0
        return
    b1 = contact_get_body1(contact_cols, tid)
    b2 = contact_get_body2(contact_cols, tid)
    contact_first = contact_get_contact_first(contact_cols, tid)
    count = contact_get_contact_count(contact_cols, tid)
    force = wp.vec3f(0.0, 0.0, 0.0)
    torque = wp.vec3f(0.0, 0.0, 0.0)
    for i in range(count):
        k = contact_first + i
        f, tau = contact_per_k_wrench_at(k, b2, bodies, contacts, idt, cc)
        force += f
        torque += tau
    wrenches[tid] = wp.spatial_vector(force, torque)
    body1[tid] = b1
    body2[tid] = b2
    contact_count_out[tid] = count


# ---------------------------------------------------------------------------
# Per-contact constraint error
# ---------------------------------------------------------------------------


@wp.func
def contact_per_k_error_at(
    k: wp.int32,
    bodies: BodyContainer,
    body_pair: ConstraintBodies,
    cc: ContactContainer,
    contacts: ContactViews,
) -> wp.vec3f:
    """Position-level residual ``(gap, drift_t1, drift_t2)`` for contact ``k``.

    Same expression prepare uses for the biases, but without the
    ``friction_slop`` clamp.
    """
    b1 = body_pair.b1
    b2 = body_pair.b2
    position1 = bodies.position[b1]
    position2 = bodies.position[b2]
    orientation1 = bodies.orientation[b1]
    orientation2 = bodies.orientation[b2]
    body_com1 = bodies.body_com[b1]
    body_com2 = bodies.body_com[b2]

    n = cc_get_normal(cc, k)
    t1_dir = cc_get_tangent1(cc, k)
    t2_dir = wp.cross(n, t1_dir)
    local_p0, extra0 = contact_side_witness(contacts, k, wp.int32(0))
    local_p1, extra1 = contact_side_witness(contacts, k, wp.int32(1))

    # local_p is in body-origin frame; subtract body_com so r is from COM.
    p1_world = position1 + wp.quat_rotate(orientation1, local_p0 - body_com1)
    p2_world = position2 + wp.quat_rotate(orientation2, local_p1 - body_com2)
    p_diff = p2_world - p1_world

    margin_sum = contacts.rigid_contact_margin0[k] + contacts.rigid_contact_margin1[k] + extra0 + extra1
    gap = wp.dot(p_diff, n) - margin_sum
    drift_t1 = wp.dot(p_diff, t1_dir)
    drift_t2 = wp.dot(p_diff, t2_dir)
    return wp.vec3f(gap, drift_t1, drift_t2)


@wp.kernel(enable_backward=False)
def contact_per_contact_error_kernel(
    contact_cols: ContactColumnContainer,
    bodies: BodyContainer,
    cc: ContactContainer,
    contacts: ContactViews,
    num_active_columns: wp.int32,
    # out
    out: wp.array[wp.vec3f],
):
    """Scatter per-contact residuals into ``out[k] = (gap, drift_t1, drift_t2)``."""
    tid = wp.tid()
    if tid >= num_active_columns:
        return
    b1 = contact_get_body1(contact_cols, tid)
    b2 = contact_get_body2(contact_cols, tid)
    body_pair = constraint_bodies_make(b1, b2)
    contact_first = contact_get_contact_first(contact_cols, tid)
    contact_count = contact_get_contact_count(contact_cols, tid)
    for i in range(contact_count):
        k = contact_first + i
        out[k] = contact_per_k_error_at(k, bodies, body_pair, cc, contacts)


@wp.func
def contact_world_error_at(
    constraints: ContactColumnContainer,
    cid: wp.int32,
    base_offset: wp.int32,
) -> wp.spatial_vector:
    """Zero placeholder; contact residuals are per-contact (see
    :func:`contact_per_contact_error_kernel`)."""
    return wp.spatial_vector(wp.vec3f(0.0, 0.0, 0.0), wp.vec3f(0.0, 0.0, 0.0))


@wp.func
def contact_world_error(
    constraints: ContactColumnContainer,
    cid: wp.int32,
) -> wp.spatial_vector:
    return contact_world_error_at(constraints, cid, 0)


@wp.kernel(enable_backward=False)
def rebase_owned_contact_levers_kernel(
    columns: ContactColumnContainer,
    contacts: ContactContainer,
    bodies: BodyContainer,
    scheduled_column: wp.array[wp.int32],
    section_end: wp.array[wp.int32],
):
    """Keep contact impulse points fixed as centers of mass advance on either device."""
    scheduled = wp.tid()
    if scheduled >= section_end[section_end.shape[0] - 1]:
        return
    column = scheduled_column[scheduled]
    body0 = contact_get_body1(columns, column)
    body1 = contact_get_body2(columns, column)
    shift0 = bodies.position_prev_substep[body0] - bodies.position[body0]
    shift1 = bodies.position_prev_substep[body1] - bodies.position[body1]
    first = contact_get_contact_first(columns, column)
    count = contact_get_contact_count(columns, column)
    for contact in range(first, first + count):
        # Retain the prepared world-space impulse point while COMs advance.
        # Otherwise opposing impulses act at different world points.
        cc_set_r0(contacts, contact, cc_get_r0(contacts, contact) + shift0)
        cc_set_r1(contacts, contact, cc_get_r1(contacts, contact) + shift1)
