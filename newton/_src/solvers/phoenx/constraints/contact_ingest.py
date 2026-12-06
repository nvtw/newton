# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Convert Newton's sorted ``Contacts`` buffer into PhoenX contact columns.

Newton sorts Contacts by (shape_a, shape_b). Ingest marks only valid pair-run
boundaries, scans them once, and materializes compact contact columns directly.
Optional compound grouping retains its body-pair sort and two-stage compaction.

Graph-capture-safe: num_contact_columns is device-side; all kernels launch at
fixed sizes and gate on device counters.
"""

from __future__ import annotations

import warp as wp

from newton._src.geometry.active_prefix_sort import (
    ACTIVE_DISPATCH_MIN_ITEMS,
    active_prefix_sort_levels,
    dispatch_active_prefix,
    radix_sort_prefix,
)
from newton._src.sim.enums import FRICTION_ROLLING_BIT, FRICTION_TORSIONAL_BIT, ShapeFrictionMode
from newton._src.solvers.phoenx.body import BodyContainer
from newton._src.solvers.phoenx.constraints.constraint_contact import (
    ContactColumnContainer,
    ContactViews,
    _col_write_int,
    _contact_uses_stale_anchor_start_gap,
    contact_pair_friction_mode,
    contact_set_contact_count,
    contact_set_contact_first,
    contact_set_count1,
    contact_set_count2,
    contact_set_friction,
    contact_set_friction_dynamic,
    contact_set_side0_counts_extra,
    contact_set_side0_slots_extra,
    contact_set_side1_counts_extra,
    contact_set_side1_slots_extra,
    contact_set_slot1,
    contact_set_slot2,
    contact_side_witness,
)
from newton._src.solvers.phoenx.constraints.constraint_container import (
    CONSTRAINT_BODY1_OFFSET,
    CONSTRAINT_BODY2_OFFSET,
    CONSTRAINT_TYPE_CONTACT,
    CONSTRAINT_TYPE_OFFSET,
)
from newton._src.solvers.phoenx.constraints.contact_container import (
    ContactContainer,
    cc_get_friction_anchors,
    cc_get_prev_normal,
    cc_get_prev_normal_lambda,
    cc_get_prev_tangent1,
    cc_get_prev_tangent1_lambda,
    cc_get_prev_tangent2_lambda,
    cc_set_geometry,
    cc_set_normal_lambda,
    cc_set_start_gap,
    cc_set_tangent1_lambda,
    cc_set_tangent2_lambda,
)
from newton._src.solvers.phoenx.helpers.scan_and_sort import sort_variable_length_int64
from newton._src.solvers.phoenx.materials import (
    MaterialData,
    resolve_friction_in_kernel,
    resolve_friction_static_in_kernel,
)

__all__ = [
    "IngestScratch",
    "gather_contact_warmstart",
    "ingest_contacts",
    "keep_contact_history_maps",
    "stamp_forward_contact_map",
]


class IngestScratch:
    """Pre-allocated device buffers reused each step. Sized to
    rigid_contact_max (per-contact + per-pair, worst case) and
    max_contact_columns (per-column). Compound-grouping arrays are None
    when enable_body_pair_grouping is False."""

    __slots__ = (
        "_device",
        "body_pair_keys",
        "inv_sort_perm",
        "max_contact_columns",
        "num_contact_columns",
        "num_pairs",
        "pair_boundary",
        "pair_col_offset",
        "pair_columns",
        "pair_count",
        "pair_first",
        "pair_id",
        "pair_shape_a",
        "pair_shape_b",
        "pair_source_idx",
        "prev_inv_sort_perm",
        "rigid_contact_max",
        "sort_perm",
        "sort_prefix_flags",
        "sorted_damping",
        "sorted_friction",
        "sorted_margin0",
        "sorted_margin1",
        "sorted_match_index",
        "sorted_normal",
        "sorted_point0",
        "sorted_point1",
        "sorted_shape0",
        "sorted_shape1",
        "sorted_stiffness",
        "sorted_surface_velocity",
        "surface_velocity_sentinel",
    )

    def __init__(
        self,
        rigid_contact_max: int,
        max_contact_columns: int,
        device: wp.DeviceLike = None,
        enable_body_pair_grouping: bool = False,
    ) -> None:
        self._device = device
        self.rigid_contact_max = int(rigid_contact_max)
        self.max_contact_columns = int(max_contact_columns)
        n_pairs_max = max(1, self.rigid_contact_max)
        n_cols_max = max(1, self.max_contact_columns)

        # pair_boundary[i] = 1 iff contact i starts a new (shape_a, shape_b) run.
        self.pair_boundary = wp.zeros(self.rigid_contact_max, dtype=wp.int32, device=device)

        # Inclusive scan of pair_boundary -> 1-based pair id per contact.
        self.pair_id = wp.zeros(self.rigid_contact_max, dtype=wp.int32, device=device)

        # Per-pair arrays.
        self.pair_first = wp.zeros(n_pairs_max, dtype=wp.int32, device=device)
        self.pair_count = wp.zeros(n_pairs_max, dtype=wp.int32, device=device)
        self.pair_shape_a = wp.zeros(n_pairs_max, dtype=wp.int32, device=device)
        self.pair_shape_b = wp.zeros(n_pairs_max, dtype=wp.int32, device=device)
        # Columns per pair: zero for filtered pairs, otherwise one or one per chunk.
        self.pair_columns = wp.zeros(n_pairs_max, dtype=wp.int32, device=device)
        self.pair_col_offset = wp.zeros(n_pairs_max, dtype=wp.int32, device=device)

        # Per-output-column arrays.
        self.pair_source_idx = wp.zeros(n_cols_max, dtype=wp.int32, device=device)

        # Device-held scalars.
        self.num_pairs = wp.zeros(1, dtype=wp.int32, device=device)
        self.num_contact_columns = wp.zeros(1, dtype=wp.int32, device=device)

        # Compound-body grouping (opt-in): pre-sort contacts by body pair so
        # the boundary scan emits one column per body pair instead of per shape
        # pair (collapses a 2x2 compound's 4 colours to 1). int64 radix sort
        # needs 2*N ping-pong buffers.
        # Allocate the optional velocity stream only when contacts carry it,
        # see :meth:`reserve_surface_velocity`.
        self.surface_velocity_sentinel = wp.empty(0, dtype=wp.vec3f, device=device)
        self.sorted_surface_velocity = self.surface_velocity_sentinel
        if enable_body_pair_grouping:
            n_sort = 2 * max(1, self.rigid_contact_max)
            n_perm = max(1, self.rigid_contact_max)
            self.body_pair_keys = wp.zeros(n_sort, dtype=wp.int64, device=device)
            #: Branch flags of the sort over the active contacts only, see radix_sort_active_prefix.
            self.sort_prefix_flags = wp.zeros(active_prefix_sort_levels(n_sort // 2), dtype=wp.int32, device=device)
            self.sort_perm = wp.zeros(n_sort, dtype=wp.int32, device=device)
            self.inv_sort_perm = wp.full(n_perm, -1, dtype=wp.int32, device=device)
            #: Prev-frame inverse perm; lets warm-start translate Newton-order
            #: match indices to last frame's PhoenX-sorted index.
            self.prev_inv_sort_perm = wp.full(n_perm, -1, dtype=wp.int32, device=device)
            self.sorted_shape0 = wp.zeros(n_perm, dtype=wp.int32, device=device)
            self.sorted_shape1 = wp.zeros(n_perm, dtype=wp.int32, device=device)
            self.sorted_match_index = wp.zeros(n_perm, dtype=wp.int32, device=device)
            self.sorted_normal = wp.zeros(n_perm, dtype=wp.vec3f, device=device)
            self.sorted_point0 = wp.zeros(n_perm, dtype=wp.vec3f, device=device)
            self.sorted_point1 = wp.zeros(n_perm, dtype=wp.vec3f, device=device)
            self.sorted_margin0 = wp.zeros(n_perm, dtype=wp.float32, device=device)
            self.sorted_margin1 = wp.zeros(n_perm, dtype=wp.float32, device=device)
            self.sorted_stiffness = wp.zeros(n_perm, dtype=wp.float32, device=device)
            self.sorted_damping = wp.zeros(n_perm, dtype=wp.float32, device=device)
            self.sorted_friction = wp.zeros(n_perm, dtype=wp.float32, device=device)
        else:
            self.body_pair_keys = None
            self.sort_prefix_flags = None
            self.sort_perm = None
            self.inv_sort_perm = None
            self.prev_inv_sort_perm = None
            self.sorted_shape0 = None
            self.sorted_shape1 = None
            self.sorted_match_index = None
            self.sorted_normal = None
            self.sorted_point0 = None
            self.sorted_point1 = None
            self.sorted_margin0 = None
            self.sorted_margin1 = None
            self.sorted_stiffness = None
            self.sorted_damping = None
            self.sorted_friction = None

    def reserve_surface_velocity(self) -> None:
        """Allocate the sorted surface-velocity stream for contacts that carry one.

        Call before the first step is captured. :func:`ingest_contacts` would
        otherwise allocate it inside the first CUDA graph capture; that memory
        belongs to the first graph and exists only once that graph is launched,
        so a step captured again before then writes unbacked memory.
        """
        if self.body_pair_keys is not None and self.sorted_surface_velocity.shape[0] < self.rigid_contact_max:
            self.sorted_surface_velocity = wp.empty(self.rigid_contact_max, dtype=wp.vec3f, device=self._device)


# Step 1: mark per-contact run boundaries directly from adjacency
# (contacts already arrive sorted by (shape_a, shape_b)).


@wp.func
def _clamp_contact_count(rigid_contact_count: wp.array[wp.int32], buffer_size: wp.int32) -> wp.int32:
    """Return ``min(rigid_contact_count[0], buffer_size)``.

    The narrow phase appends contacts via ``atomic_add`` into a fixed-size
    buffer; on overflow the counter keeps climbing past ``buffer_size`` while
    only the first ``buffer_size`` slots are actually written. Downstream
    kernels must clamp before using the count as a loop bound or index --
    otherwise inflated counts trigger OOB reads on the pair-grouping arrays
    (``pair_id[count - 1]``, ``pair_count[p]`` -> per-contact loops) and
    manifest as a CUDA illegal-memory-access crash. The narrow phase's
    ``wp.printf`` overflow warning still surfaces the underlying capacity
    problem so the user can bump ``rigid_contact_max``.
    """
    n = rigid_contact_count[0]
    if n > buffer_size:
        n = buffer_size
    return n


@wp.kernel(enable_backward=False)
def _contact_pair_boundary_kernel(
    rigid_contact_count: wp.array[wp.int32],
    rigid_contact_shape0: wp.array[wp.int32],
    rigid_contact_shape1: wp.array[wp.int32],
    # out
    pair_boundary: wp.array[wp.int32],
    cid_of_contact: wp.array[wp.int32],
):
    """pair_boundary[i] = 1 iff contact i starts a new (shape_a, shape_b) run.
    Tail past rigid_contact_count[0] is zeroed."""
    tid = wp.tid()
    cid_of_contact[tid] = wp.int32(-1)
    count = _clamp_contact_count(rigid_contact_count, rigid_contact_shape0.shape[0])
    if tid >= count:
        pair_boundary[tid] = wp.int32(0)
        return
    if tid == wp.int32(0):
        pair_boundary[tid] = wp.int32(1)
        return
    prev_sa = rigid_contact_shape0[tid - 1]
    prev_sb = rigid_contact_shape1[tid - 1]
    cur_sa = rigid_contact_shape0[tid]
    cur_sb = rigid_contact_shape1[tid]
    if cur_sa != prev_sa or cur_sb != prev_sb:
        pair_boundary[tid] = wp.int32(1)
    else:
        pair_boundary[tid] = wp.int32(0)


# Compound-body grouping (opt-in). See docs/CONTACT_GROUP_COMPOUND_OPT.md.


@wp.kernel(enable_backward=False)
def _build_body_pair_keys_kernel(
    rigid_contact_count: wp.array[wp.int32],
    rigid_contact_shape0: wp.array[wp.int32],
    rigid_contact_shape1: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    num_bodies: wp.int32,
    # out
    body_pair_keys: wp.array[wp.int64],
    sort_perm: wp.array[wp.int32],
):
    """Stamp ``body_pair_keys[k] = pack(min(b1, b2), max(b1, b2))`` and
    initialise ``sort_perm[k] = k`` (identity).

    After ``radix_sort_pairs(body_pair_keys, sort_perm, count)`` the
    ``sort_perm`` array becomes the permutation: ``sort_perm[sorted_k]``
    is the original Newton-order index that landed at position
    ``sorted_k`` after sorting by body pair.

    Tail entries past ``rigid_contact_count[0]`` get sentinel
    ``INT64_MAX`` keys so they sort to the end and the boundary scan
    can ignore them. ``sort_perm`` for tail entries is also initialised
    so the sort doesn't see undefined values.
    """
    tid = wp.tid()
    n = _clamp_contact_count(rigid_contact_count, rigid_contact_shape0.shape[0])
    if tid >= n:
        body_pair_keys[tid] = wp.int64(9223372036854775807)  # INT64_MAX
        sort_perm[tid] = tid
        return
    sa = rigid_contact_shape0[tid]
    sb = rigid_contact_shape1[tid]
    ba = shape_body[sa]
    bb = shape_body[sb]
    if ba <= bb:
        lo = ba
        hi = bb
    else:
        lo = bb
        hi = ba
    body_pair_keys[tid] = wp.int64(lo) * wp.int64(num_bodies) + wp.int64(hi)
    sort_perm[tid] = tid


@wp.kernel(enable_backward=False)
def _build_inv_sort_perm_kernel(
    rigid_contact_count: wp.array[wp.int32],
    sort_perm: wp.array[wp.int32],
    # out
    inv_sort_perm: wp.array[wp.int32],
):
    """``inv_sort_perm[sort_perm[sorted_k]] = sorted_k`` for the active
    range. Tail entries past the active count are left at their initial
    ``-1`` (the warm-start gather guards against this with
    ``prev_inv_sort_perm[prev_newton_k] >= 0`` checks indirectly via
    ``prev_cid_of_contact``).
    """
    tid = wp.tid()
    n = _clamp_contact_count(rigid_contact_count, sort_perm.shape[0])
    if tid >= n:
        return
    newton_k = sort_perm[tid]
    inv_sort_perm[newton_k] = tid


@wp.kernel(enable_backward=False)
def _gather_sorted_contacts_kernel(
    rigid_contact_count: wp.array[wp.int32],
    sort_perm: wp.array[wp.int32],
    # Newton-order narrow-phase arrays.
    shape_body: wp.array[wp.int32],
    src_shape0: wp.array[wp.int32],
    src_shape1: wp.array[wp.int32],
    src_match_index: wp.array[wp.int32],
    src_normal: wp.array[wp.vec3f],
    src_point0: wp.array[wp.vec3f],
    src_point1: wp.array[wp.vec3f],
    src_margin0: wp.array[wp.float32],
    src_margin1: wp.array[wp.float32],
    src_stiffness: wp.array[wp.float32],
    src_damping: wp.array[wp.float32],
    src_friction: wp.array[wp.float32],
    src_surface_velocity: wp.array[wp.vec3f],
    # ``prev_inv_sort_perm[prev_newton_k] = prev_sorted_k``. Used to
    # translate Newton-order match indices to the prev frame's
    # PhoenX-sorted index space, since ``cc.prev_*`` is keyed by the
    # prev frame's sorted-k.
    prev_inv_sort_perm: wp.array[wp.int32],
    # out (sorted-k indexed)
    sorted_shape0: wp.array[wp.int32],
    sorted_shape1: wp.array[wp.int32],
    sorted_match_index: wp.array[wp.int32],
    sorted_normal: wp.array[wp.vec3f],
    sorted_point0: wp.array[wp.vec3f],
    sorted_point1: wp.array[wp.vec3f],
    sorted_margin0: wp.array[wp.float32],
    sorted_margin1: wp.array[wp.float32],
    sorted_stiffness: wp.array[wp.float32],
    sorted_damping: wp.array[wp.float32],
    sorted_friction: wp.array[wp.float32],
    sorted_surface_velocity: wp.array[wp.vec3f],
):
    """Permute Newton's narrow-phase arrays into PhoenX-sorted order.

    For each ``sorted_k``, copy the slot from ``newton_k = sort_perm[sorted_k]``.
    The match index is additionally translated through
    ``prev_inv_sort_perm`` so the value stored at
    ``sorted_match_index[sorted_k]`` is the prev frame's sorted-k (or
    -1 for unmatched). Optional soft-contact arrays
    (``stiffness``/``damping``/``friction``) may be size-1 sentinel
    arrays when the user-supplied ``Contacts`` didn't allocate them;
    the gather respects that by branching on shape.
    """
    tid = wp.tid()
    n = _clamp_contact_count(rigid_contact_count, sort_perm.shape[0])
    if tid >= n:
        return
    newton_k = sort_perm[tid]
    shape0 = src_shape0[newton_k]
    shape1 = src_shape1[newton_k]
    reverse = shape_body[shape0] > shape_body[shape1]
    sorted_shape0[tid] = shape1 if reverse else shape0
    sorted_shape1[tid] = shape0 if reverse else shape1
    # Translate match index through prev frame's inverse permutation:
    # match[newton_k] = prev_newton_k -> prev_sorted_k.
    raw_match = src_match_index[newton_k]
    if raw_match >= wp.int32(0):
        sorted_match_index[tid] = prev_inv_sort_perm[raw_match]
    else:
        sorted_match_index[tid] = raw_match
    # All rows in a body-pair column must use the same endpoint frames.
    sorted_normal[tid] = -src_normal[newton_k] if reverse else src_normal[newton_k]
    if tid < sorted_surface_velocity.shape[0]:
        velocity = wp.vec3f(0.0)
        if newton_k < src_surface_velocity.shape[0]:
            velocity = src_surface_velocity[newton_k]
        sorted_surface_velocity[tid] = -velocity if reverse else velocity
    sorted_point0[tid] = src_point1[newton_k] if reverse else src_point0[newton_k]
    sorted_point1[tid] = src_point0[newton_k] if reverse else src_point1[newton_k]
    sorted_margin0[tid] = src_margin1[newton_k] if reverse else src_margin0[newton_k]
    sorted_margin1[tid] = src_margin0[newton_k] if reverse else src_margin1[newton_k]
    # Per-contact override arrays may be size-1 sentinel buffers; only
    # gather when the source array actually addresses this index.
    if newton_k < src_stiffness.shape[0]:
        sorted_stiffness[tid] = src_stiffness[newton_k]
    else:
        sorted_stiffness[tid] = wp.float32(0.0)
    if newton_k < src_damping.shape[0]:
        sorted_damping[tid] = src_damping[newton_k]
    else:
        sorted_damping[tid] = wp.float32(0.0)
    if newton_k < src_friction.shape[0]:
        sorted_friction[tid] = src_friction[newton_k]
    else:
        sorted_friction[tid] = wp.float32(0.0)


@wp.func
def _contact_friction_scale(
    contact: wp.int32,
    contact_friction: wp.array[wp.float32],
) -> wp.float32:
    scale = wp.float32(1.0)
    if contact >= wp.int32(0) and contact < contact_friction.shape[0]:
        candidate = contact_friction[contact]
        if candidate > wp.float32(0.0):
            scale = candidate
    return scale


@wp.func
def _shape_pair_friction(
    contact: wp.int32,
    shape0: wp.int32,
    shape1: wp.int32,
    contact_friction: wp.array[wp.float32],
    shape_material: wp.array[wp.int32],
    materials: wp.array[MaterialData],
    default_friction: wp.float32,
) -> wp.vec2f:
    mat0 = wp.int32(-1)
    mat1 = wp.int32(-1)
    if shape0 >= wp.int32(0) and shape0 < shape_material.shape[0]:
        mat0 = shape_material[shape0]
    if shape1 >= wp.int32(0) and shape1 < shape_material.shape[0]:
        mat1 = shape_material[shape1]
    friction = wp.vec2f(
        resolve_friction_static_in_kernel(materials, mat0, mat1, default_friction),
        resolve_friction_in_kernel(materials, mat0, mat1, default_friction),
    )
    return friction * _contact_friction_scale(contact, contact_friction)


@wp.kernel(enable_backward=False)
def _body_pair_boundary_kernel(
    rigid_contact_count: wp.array[wp.int32],
    body_pair_keys: wp.array[wp.int64],
    shape0: wp.array[wp.int32],
    shape1: wp.array[wp.int32],
    contact_friction: wp.array[wp.float32],
    shape_material: wp.array[wp.int32],
    materials: wp.array[MaterialData],
    default_friction: wp.float32,
    contact_cols: ContactColumnContainer,
    # out
    pair_boundary: wp.array[wp.int32],
    cid_of_contact: wp.array[wp.int32],
):
    """Body-pair-grouping variant of :func:`_contact_pair_boundary_kernel`:
    emit a 1 wherever the (already-sorted) body-pair key, friction, or
    friction mode changes, instead of comparing adjacent shape pairs.

    With contacts sorted by body pair, every body pair contributes one
    run regardless of how many shape pairs sit underneath it. The
    downstream scan + scatter / pack therefore emits one output
    contact column per body pair.
    """
    tid = wp.tid()
    cid_of_contact[tid] = wp.int32(-1)
    n = _clamp_contact_count(rigid_contact_count, body_pair_keys.shape[0])
    if tid >= n:
        pair_boundary[tid] = wp.int32(0)
        return
    if tid == wp.int32(0):
        pair_boundary[tid] = wp.int32(1)
        return
    friction = _shape_pair_friction(
        tid,
        shape0[tid],
        shape1[tid],
        contact_friction,
        shape_material,
        materials,
        default_friction,
    )
    previous_friction = _shape_pair_friction(
        tid - wp.int32(1),
        shape0[tid - wp.int32(1)],
        shape1[tid - wp.int32(1)],
        contact_friction,
        shape_material,
        materials,
        default_friction,
    )
    if (
        body_pair_keys[tid] != body_pair_keys[tid - 1]
        or contact_pair_friction_mode(contact_cols, shape0[tid], shape1[tid])
        != contact_pair_friction_mode(contact_cols, shape0[tid - 1], shape1[tid - 1])
        or friction[0] != previous_friction[0]
        or friction[1] != previous_friction[1]
    ):
        pair_boundary[tid] = wp.int32(1)
    else:
        pair_boundary[tid] = wp.int32(0)


@wp.func
def _pair_column_count(count: wp.int32, chunk_size: wp.int32) -> wp.int32:
    """Columns of a responding pair: one, or one per ``chunk_size`` contacts."""
    if chunk_size <= wp.int32(0):
        return wp.int32(1)
    return (count + chunk_size - wp.int32(1)) // chunk_size


@wp.func
def _no_response(shape_no_response: wp.array[wp.int32], shape_a: wp.int32, shape_b: wp.int32) -> wp.bool:
    """Whether either shape only reports overlaps (tracking volumes); empty mask means none."""
    if shape_no_response.shape[0] == 0:
        return False
    return shape_no_response[shape_a] != 0 or shape_no_response[shape_b] != 0


@wp.kernel(enable_backward=False, grid_stride=False)
def _mark_valid_shape_pair_runs_kernel(
    rigid_contact_count: wp.array[wp.int32],
    rigid_contact_shape0: wp.array[wp.int32],
    rigid_contact_shape1: wp.array[wp.int32],
    rigid_contact_friction: wp.array[wp.float32],
    shape_filter_id: wp.array[wp.int32],
    shape_no_response: wp.array[wp.int32],
    pair_boundary: wp.array[wp.int32],
    cid_of_contact: wp.array[wp.int32],
):
    """Mark only shape-pair runs that will emit a contact column."""
    contact = wp.tid()
    cid_of_contact[contact] = wp.int32(-1)
    count = _clamp_contact_count(rigid_contact_count, rigid_contact_shape0.shape[0])
    if contact >= count:
        pair_boundary[contact] = wp.int32(0)
        return
    shape_a = rigid_contact_shape0[contact]
    shape_b = rigid_contact_shape1[contact]
    if contact > wp.int32(0):
        previous = contact - wp.int32(1)
        if (
            shape_a == rigid_contact_shape0[previous]
            and shape_b == rigid_contact_shape1[previous]
            and _contact_friction_scale(contact, rigid_contact_friction)
            == _contact_friction_scale(previous, rigid_contact_friction)
        ):
            pair_boundary[contact] = wp.int32(0)
            return
    if _no_response(shape_no_response, shape_a, shape_b):
        pair_boundary[contact] = wp.int32(0)
        return
    pair_boundary[contact] = wp.int32(shape_filter_id[shape_a] != shape_filter_id[shape_b])


@wp.func
def _latch_column_overflow(world_overflow: wp.array[wp.bool]):
    """Flag every world: the worlds of the pairs left without a column are not tracked."""
    for world in range(world_overflow.shape[0]):
        world_overflow[world] = True


@wp.kernel(enable_backward=False, grid_stride=False)
def _materialize_valid_shape_pair_runs_kernel(
    rigid_contact_count: wp.array[wp.int32],
    rigid_contact_shape0: wp.array[wp.int32],
    rigid_contact_shape1: wp.array[wp.int32],
    pair_boundary: wp.array[wp.int32],
    pair_id: wp.array[wp.int32],
    max_columns: wp.int32,
    cid_base: wp.int32,
    chunk_size: wp.int32,
    pair_first: wp.array[wp.int32],
    pair_count: wp.array[wp.int32],
    pair_shape_a: wp.array[wp.int32],
    pair_shape_b: wp.array[wp.int32],
    pair_columns: wp.array[wp.int32],
    pair_source_idx: wp.array[wp.int32],
    cid_of_contact: wp.array[wp.int32],
    num_pairs: wp.array[wp.int32],
    num_contact_columns: wp.array[wp.int32],
    num_active_constraints: wp.array[wp.int32],
    world_overflow: wp.array[wp.bool],
):
    """Materialize compact run metadata directly from the valid-boundary scan.

    With ``chunk_size`` the runs only count their chunks; the pair index and
    column pack then place and stamp the columns.
    """
    first = wp.tid()
    count = _clamp_contact_count(rigid_contact_count, rigid_contact_shape0.shape[0])
    if first == wp.int32(0):
        columns = wp.int32(0)
        if count > wp.int32(0):
            columns = pair_id[count - wp.int32(1)]
            if columns > max_columns:
                columns = max_columns
                _latch_column_overflow(world_overflow)
        num_pairs[0] = columns
        num_contact_columns[0] = columns
        num_active_constraints[0] = cid_base + columns
    if pair_boundary[first] == wp.int32(0):
        return
    column = pair_id[first] - wp.int32(1)
    if column >= max_columns:
        return
    shape_a = rigid_contact_shape0[first]
    shape_b = rigid_contact_shape1[first]
    end = first + wp.int32(1)
    while end < count and rigid_contact_shape0[end] == shape_a and rigid_contact_shape1[end] == shape_b:
        end += wp.int32(1)
    pair_first[column] = first
    pair_count[column] = end - first
    pair_shape_a[column] = shape_a
    pair_shape_b[column] = shape_b
    if chunk_size > wp.int32(0):
        pair_columns[column] = _pair_column_count(end - first, chunk_size)
        return
    pair_source_idx[column] = column
    cid = cid_base + column
    for contact in range(first, end):
        cid_of_contact[contact] = cid


# ---------------------------------------------------------------------------
# Step 2: scatter per-pair metadata from run-boundary positions.
# ---------------------------------------------------------------------------


@wp.kernel(enable_backward=False, grid_stride=False)
def _scatter_pair_starts_kernel(
    rigid_contact_count: wp.array[wp.int32],
    pair_boundary: wp.array[wp.int32],
    pair_id: wp.array[wp.int32],
    rigid_contact_shape0: wp.array[wp.int32],
    rigid_contact_shape1: wp.array[wp.int32],
    # out
    pair_shape_a: wp.array[wp.int32],
    pair_shape_b: wp.array[wp.int32],
    pair_first: wp.array[wp.int32],
    pair_columns: wp.array[wp.int32],
    num_pairs: wp.array[wp.int32],
):
    """At every boundary position ``i``, scatter ``(shape_a, shape_b, i)``
    into the unique slot ``pair_id[i] - 1``.

    Thread ``tid = 0`` also writes ``num_pairs[0]`` from the final
    inclusive-scan value. Pairs past ``num_pairs[0]`` get
    ``pair_columns = 0`` so the downstream scan is stable.
    """
    tid = wp.tid()
    count = _clamp_contact_count(rigid_contact_count, pair_id.shape[0])

    # Publish num_pairs via thread 0 before any reads/writes that depend
    # on it. The inclusive scan's last active value is the run count.
    if tid == wp.int32(0):
        if count > wp.int32(0):
            num_pairs[0] = pair_id[count - 1]
        else:
            num_pairs[0] = wp.int32(0)

    # Scatter per-pair metadata at run boundaries. Each boundary has a
    # unique ``pair_id`` so two threads never target the same output
    # slot -- fully deterministic, no atomics.
    if tid < count and pair_boundary[tid] == wp.int32(1):
        p = pair_id[tid] - wp.int32(1)
        pair_shape_a[p] = rigid_contact_shape0[tid]
        pair_shape_b[p] = rigid_contact_shape1[tid]
        pair_first[p] = tid

    # Tail-clear ``pair_columns`` past the live prefix. Launch dim is
    # ``rigid_contact_max`` (same as the boundary kernel) so covering
    # the tail is free.
    if tid >= count:
        pair_columns[tid] = wp.int32(0)


@wp.kernel(enable_backward=False, grid_stride=False)
def _pair_counts_and_columns_kernel(
    rigid_contact_count: wp.array[wp.int32],
    rigid_contact_max: wp.int32,
    num_pairs: wp.array[wp.int32],
    pair_first: wp.array[wp.int32],
    pair_shape_a: wp.array[wp.int32],
    pair_shape_b: wp.array[wp.int32],
    shape_filter_id: wp.array[wp.int32],
    shape_no_response: wp.array[wp.int32],
    chunk_size: wp.int32,
    # out
    pair_count: wp.array[wp.int32],
    pair_columns: wp.array[wp.int32],
):
    """Per-pair: derive ``pair_count`` from adjacent ``pair_first`` and
    emit ``pair_columns`` iff the pair is not self-contact /
    body-pair-filtered: one column, or one per ``chunk_size`` contacts.

    ``shape_filter_id[s]`` is the per-shape "filter group" -- shapes
    sharing the same id collide as one body for the self-collision
    filter. For rigid-only scenes this is just ``model.shape_body``;
    for cloth-aware scenes the cloth-tri suffix gets unique negative
    ids so distinct cloth tris (each individually anchored to the
    world) don't collapse into a single "world body" group and lose
    cloth-vs-cloth + cloth-vs-static-rigid contacts.

    ``rigid_contact_max`` is the narrow-phase contact buffer capacity --
    used to clamp the inflated ``rigid_contact_count[0]`` on overflow so
    ``pair_count`` (which drives downstream per-contact loops) never
    exceeds the buffer size.
    """
    tid = wp.tid()
    n = num_pairs[0]
    if tid >= n:
        return

    # pair_count from adjacent pair_first values. Clamp the last pair's
    # upper bound against the narrow-phase buffer capacity so an
    # overflowed count doesn't inflate pair_count past the actual
    # written range.
    cur = pair_first[tid]
    if tid + wp.int32(1) < n:
        nxt = pair_first[tid + wp.int32(1)]
    else:
        nxt = _clamp_contact_count(rigid_contact_count, rigid_contact_max)
    pair_count[tid] = nxt - cur

    # pair_columns: nonzero iff the pair responds and joins distinct filter groups.
    sa = pair_shape_a[tid]
    sb = pair_shape_b[tid]
    if _no_response(shape_no_response, sa, sb) or shape_filter_id[sa] == shape_filter_id[sb]:
        pair_columns[tid] = wp.int32(0)
        return
    pair_columns[tid] = _pair_column_count(nxt - cur, chunk_size)


# ---------------------------------------------------------------------------
# Step 3: total column count & per-output-column pair map.
# ---------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def _pair_source_idx_kernel(
    pair_col_offset: wp.array[wp.int32],
    pair_columns: wp.array[wp.int32],
    num_pairs: wp.array[wp.int32],
    max_columns: wp.int32,
    active_constraint_base: wp.int32,
    # out
    pair_source_idx: wp.array[wp.int32],
    num_contact_columns: wp.array[wp.int32],
    num_active_constraints: wp.array[wp.int32],
    world_overflow: wp.array[wp.bool],
):
    """Publish counts and map each output column to its pair."""
    tid = wp.tid()
    n = num_pairs[0]
    if tid == wp.int32(0):
        total = wp.int32(0)
        if n > wp.int32(0):
            total = pair_col_offset[n - 1] + pair_columns[n - 1]
            if total > max_columns:
                total = max_columns
                _latch_column_overflow(world_overflow)
            if total < wp.int32(0):
                total = wp.int32(0)
        num_contact_columns[0] = total
        num_active_constraints[0] = active_constraint_base + total

    if tid >= n:
        return
    o = pair_col_offset[tid]
    for column in range(o, wp.min(o + pair_columns[tid], max_columns)):
        pair_source_idx[column] = tid


# ---------------------------------------------------------------------------
# Step 4: per-column pack kernel -- writes the contact constraint header
# and the [contact_first, contact_count] range into the ConstraintContainer.
# ---------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def _contact_pack_columns_kernel(
    pair_source_idx: wp.array[wp.int32],
    pair_first: wp.array[wp.int32],
    pair_count: wp.array[wp.int32],
    pair_shape_a: wp.array[wp.int32],
    pair_shape_b: wp.array[wp.int32],
    contact_friction: wp.array[wp.float32],
    shape_body: wp.array[wp.int32],
    shape_material: wp.array[wp.int32],
    materials: wp.array[MaterialData],
    num_contact_columns: wp.array[wp.int32],
    default_friction: wp.float32,
    pair_col_offset: wp.array[wp.int32],
    chunk_size: wp.int32,
    cid_base: wp.int32,
    # out
    contact_cols: ContactColumnContainer,
    cid_of_contact: wp.array[wp.int32],
):
    """Materialise one contact column -- one thread per output column.

    Launched at ``dim == max_contact_columns`` and gates internally on
    ``num_contact_columns[0]`` so the launch size is captureable in a
    graph independently of the per-step column count.

    Each thread owns output column ``tid`` (local_cid). Writes the
    header + range. The contact range is ``[pair_first[p],
    pair_first[p] + pair_count[p])`` -- one column now covers an
    entire shape pair.

    Writes to :class:`ContactColumnContainer` directly -- contact
    column headers live in their own narrow storage so the
    joint-wide :class:`ConstraintContainer` can be sized to just
    ``num_joints``.

    With ``chunk_size`` the column holds the next ``chunk_size``
    contacts of its pair and stamps them with its cid.
    """
    tid = wp.tid()
    if tid >= num_contact_columns[0]:
        return

    p = pair_source_idx[tid]
    count = pair_count[p]
    first = pair_first[p]
    pair_contact_first = first
    if chunk_size > wp.int32(0):
        skipped = (tid - pair_col_offset[p]) * chunk_size
        first += skipped
        count = wp.min(chunk_size, count - skipped)
        for contact in range(first, first + count):
            cid_of_contact[contact] = cid_base + tid

    sa = pair_shape_a[p]
    sb = pair_shape_b[p]
    b1 = shape_body[sa]
    b2 = shape_body[sb]

    # Friction resolution via the per-shape materials table.
    mat_a = wp.int32(-1)
    mat_b = wp.int32(-1)
    if shape_material.shape[0] > sa:
        mat_a = shape_material[sa]
    if shape_material.shape[0] > sb:
        mat_b = shape_material[sb]
    mode = contact_pair_friction_mode(contact_cols, sa, sb)
    friction_scale = _contact_friction_scale(pair_contact_first, contact_friction)
    if mode == int(ShapeFrictionMode.NONE):
        friction_scale = wp.float32(0.0)
    mu_static = resolve_friction_static_in_kernel(materials, mat_a, mat_b, default_friction) * friction_scale
    mu_dynamic = resolve_friction_in_kernel(materials, mat_a, mat_b, default_friction) * friction_scale

    # Shared column header: ``constraint_type / body1 / body2`` at offsets 0 / 1 / 2.
    _col_write_int(contact_cols, CONSTRAINT_TYPE_OFFSET, tid, CONSTRAINT_TYPE_CONTACT)
    _col_write_int(contact_cols, CONSTRAINT_BODY1_OFFSET, tid, b1)
    _col_write_int(contact_cols, CONSTRAINT_BODY2_OFFSET, tid, b2)

    contact_set_friction(contact_cols, tid, mu_static)
    contact_set_friction_dynamic(contact_cols, tid, mu_dynamic)
    if contact_cols.angular_friction.shape[0] > tid:
        # Only a rigid pair rotates against its contact; deformable endpoints get none.
        mean = wp.vec2f(0.0, 0.0)
        if sa < contact_cols.shape_angular_friction.shape[0] and sb < contact_cols.shape_angular_friction.shape[0]:
            mean = 0.5 * (contact_cols.shape_angular_friction[sa] + contact_cols.shape_angular_friction[sb])
        contact_cols.angular_friction[tid] = wp.vec2f(
            wp.where((mode & FRICTION_TORSIONAL_BIT) != 0, mean[0], 0.0),
            wp.where((mode & FRICTION_ROLLING_BIT) != 0, mean[1], 0.0),
        )
    contact_set_contact_first(contact_cols, tid, first)
    contact_set_contact_count(contact_cols, tid, count)
    contact_set_slot1(contact_cols, tid, wp.int32(-1))
    contact_set_slot2(contact_cols, tid, wp.int32(-1))
    contact_set_side0_slots_extra(contact_cols, tid, wp.vec3i(-1, -1, -1))
    contact_set_side1_slots_extra(contact_cols, tid, wp.vec3i(-1, -1, -1))
    contact_set_count1(contact_cols, tid, wp.int32(1))
    contact_set_count2(contact_cols, tid, wp.int32(1))
    contact_set_side0_counts_extra(contact_cols, tid, wp.vec3i(1, 1, 1))
    contact_set_side1_counts_extra(contact_cols, tid, wp.vec3i(1, 1, 1))


# ---------------------------------------------------------------------------
# Warm-start gather kernel.
# ---------------------------------------------------------------------------


@wp.func
def _build_tangent1_from_normal(n: wp.vec3f) -> wp.vec3f:
    """Reconstruct a deterministic orthonormal tangent from a unit normal."""
    sign = wp.float32(1.0)
    if n[2] < wp.float32(0.0):
        sign = wp.float32(-1.0)
    a = wp.float32(-1.0) / (sign + n[2])
    return wp.vec3f(
        wp.float32(1.0) + sign * n[0] * n[0] * a,
        sign * n[0] * n[1] * a,
        -sign * n[0],
    )


@wp.func
def _rotate_tangent_warmstart(
    previous_normal: wp.vec3f,
    previous_tangent1: wp.vec3f,
    previous_lambda1: wp.float32,
    previous_lambda2: wp.float32,
    normal: wp.vec3f,
    tangent1: wp.vec3f,
) -> wp.vec2f:
    """Express a matched contact world tangent impulse in its new frame."""
    previous_tangent2 = wp.cross(previous_normal, previous_tangent1)
    tangent_impulse = previous_lambda1 * previous_tangent1 + previous_lambda2 * previous_tangent2
    return wp.vec2f(wp.dot(tangent_impulse, tangent1), wp.dot(tangent_impulse, wp.cross(normal, tangent1)))


@wp.kernel(enable_backward=False)
def _contact_warmstart_gather_kernel(
    pair_id: wp.array[wp.int32],
    pair_col_offset: wp.array[wp.int32],
    pair_columns: wp.array[wp.int32],
    max_contact_columns: wp.int32,
    rigid_contact_match_index: wp.array[wp.int32],
    prev_cid_of_contact: wp.array[wp.int32],
    reuse_contact_indices: wp.array[wp.int32],
    carry_impulses: wp.int32,
    bodies: BodyContainer,
    contacts: ContactViews,
    cid_base: wp.int32,
    direct_cid_map: wp.int32,
    reduction_overflow: wp.array[wp.int32],
    cid_of_contact: wp.array[wp.int32],
    cc: ContactContainer,
    world_overflow: wp.array[wp.bool],
):
    """Seed canonical contact rows from compact matched impulse history.

    Also latches ``world_overflow`` for every world when the collision pass lost
    contacts: the narrow phase keeps counting past its buffer, and the contact
    reducer raises ``reduction_overflow``. Neither records the world of a lost
    contact.
    """
    k = wp.tid()
    if k == wp.int32(0):
        if contacts.rigid_contact_count[0] > contacts.rigid_contact_shape0.shape[0] or reduction_overflow[
            0
        ] != wp.int32(0):
            for world in range(world_overflow.shape[0]):
                world_overflow[world] = True
    contact_count = _clamp_contact_count(contacts.rigid_contact_count, pair_id.shape[0])
    if k >= contact_count:
        return

    if direct_cid_map != wp.int32(0):
        if cid_of_contact[k] < cid_base:
            return
    else:
        p = pair_id[k] - wp.int32(1)
        if p < wp.int32(0) or pair_columns[p] == wp.int32(0) or pair_col_offset[p] >= max_contact_columns:
            return
        cid_of_contact[k] = cid_base + pair_col_offset[p]

    n = contacts.rigid_contact_normal[k]
    t1 = _build_tangent1_from_normal(n)
    prev_k = rigid_contact_match_index[k]
    reuse = reuse_contact_indices[0] != wp.int32(0)
    if reuse:
        prev_k = k
    prev_valid = prev_k >= wp.int32(0) and prev_cid_of_contact[prev_k] >= wp.int32(0)

    lambda_n = wp.float32(0.0)
    lambda_t1 = wp.float32(0.0)
    lambda_t2 = wp.float32(0.0)
    if prev_valid and carry_impulses != wp.int32(0):
        lambda_n = cc_get_prev_normal_lambda(cc, prev_k)
        prev_n = cc_get_prev_normal(cc, prev_k)
        prev_t1 = cc_get_prev_tangent1(cc, prev_k)
        tangent_lambda = _rotate_tangent_warmstart(
            prev_n,
            prev_t1,
            cc_get_prev_tangent1_lambda(cc, prev_k),
            cc_get_prev_tangent2_lambda(cc, prev_k),
            n,
            t1,
        )
        lambda_t1 = tangent_lambda[0]
        lambda_t2 = tangent_lambda[1]

    # Friction references follow matched contact identity, independently of
    # whether impulse warm-starting is enabled.
    anchors_set = False
    anchor0 = wp.vec3f(0.0)
    anchor1 = wp.vec3f(0.0)
    if prev_valid and wp.dot(cc_get_prev_normal(cc, prev_k), n) >= wp.float32(0.95):
        anchors_set = True
        anchor0 = wp.vec3f(cc.prev_lambdas[6, prev_k], cc.prev_lambdas[7, prev_k], cc.prev_lambdas[8, prev_k])
        anchor1 = wp.vec3f(cc.prev_lambdas[9, prev_k], cc.prev_lambdas[10, prev_k], cc.prev_lambdas[11, prev_k])
    else:
        sa = contacts.rigid_contact_shape0[k]
        sb = contacts.rigid_contact_shape1[k]
        b1 = contacts.shape_body[sa]
        b2 = contacts.shape_body[sb]
        if b1 >= wp.int32(0) and b2 >= wp.int32(0):
            q1 = bodies.orientation[b1]
            q2 = bodies.orientation[b2]
            p1 = bodies.position[b1]
            p2 = bodies.position[b2]
            com1 = bodies.body_com[b1]
            com2 = bodies.body_com[b2]
            local0, extra0 = contact_side_witness(contacts, k, wp.int32(0))
            local1, extra1 = contact_side_witness(contacts, k, wp.int32(1))
            r0 = wp.quat_rotate(q1, local0 - com1) + (contacts.rigid_contact_margin0[k] + extra0) * n
            r1 = wp.quat_rotate(q2, local1 - com2) - (contacts.rigid_contact_margin1[k] + extra1) * n
            half_delta = wp.float32(0.5) * ((p2 - p1) + (r1 - r0))
            anchors_set = True
            anchor0 = com1 + wp.quat_rotate_inv(q1, r0 + half_delta)
            anchor1 = com2 + wp.quat_rotate_inv(q2, r1 - half_delta)
    if not anchors_set:
        anchor0, anchor1 = cc_get_friction_anchors(cc, k)

    uses_start_gap = _contact_uses_stale_anchor_start_gap(contacts, k)
    if uses_start_gap or reuse:
        local_p0, extra0 = contact_side_witness(contacts, k, wp.int32(0))
        local_p1, extra1 = contact_side_witness(contacts, k, wp.int32(1))
        sa = contacts.rigid_contact_shape0[k]
        sb = contacts.rigid_contact_shape1[k]
        b1 = contacts.shape_body[sa]
        b2 = contacts.shape_body[sb]
        r1 = wp.quat_rotate(bodies.orientation[b1], local_p0 - bodies.body_com[b1])
        r2 = wp.quat_rotate(bodies.orientation[b2], local_p1 - bodies.body_com[b2])
        gap = wp.dot((bodies.position[b2] + r2) - (bodies.position[b1] + r1), n) - (
            contacts.rigid_contact_margin0[k] + contacts.rigid_contact_margin1[k] + extra0 + extra1
        )
        if uses_start_gap:
            cc_set_start_gap(cc, k, gap)
        if reuse and gap > wp.float32(0.0):
            lambda_n = wp.float32(0.0)
            lambda_t1 = wp.float32(0.0)
            lambda_t2 = wp.float32(0.0)

    cc_set_normal_lambda(cc, k, lambda_n)
    cc_set_tangent1_lambda(cc, k, lambda_t1)
    cc_set_tangent2_lambda(cc, k, lambda_t2)
    cc_set_geometry(cc, k, n, t1, anchor0, anchor1)


@wp.kernel(enable_backward=False)
def _stamp_cid_of_contact_kernel(
    pair_source_idx: wp.array[wp.int32],
    pair_first: wp.array[wp.int32],
    pair_count: wp.array[wp.int32],
    num_contact_columns: wp.array[wp.int32],
    cid_base: wp.int32,
    # out
    cid_of_contact: wp.array[wp.int32],
):
    """For each contact ``k`` in this frame's sorted buffer, stamp ``cid``.

    The "forward" map the *next* frame consults when it swaps
    ``cid_of_contact`` into the "prev" role and looks up its own
    ``rigid_contact_match_index[k] = prev_k``. Written during ingest
    once the column layout is known. Per-pair design: no ``slot`` to
    stamp -- the next frame's gather indexes prev state directly by
    the contact index ``k``.
    """
    tid = wp.tid()
    if tid >= num_contact_columns[0]:
        return
    p = pair_source_idx[tid]
    count = pair_count[p]
    start_contact = pair_first[p]
    cid = cid_base + tid
    for i in range(count):
        cid_of_contact[start_contact + i] = cid


# ---------------------------------------------------------------------------
# Host driver.
# ---------------------------------------------------------------------------


def ingest_contacts(
    contacts,  # newton._src.sim.contacts.Contacts
    shape_body: wp.array,
    bodies: BodyContainer,
    contact_cols: ContactColumnContainer,
    scratch: IngestScratch,
    max_contact_columns: int,
    default_friction: float = 0.5,
    device: wp.DeviceLike = None,
    *,
    num_bodies: int = 0,
    shape_material: wp.array | None = None,
    materials: wp.array | None = None,
    enable_body_pair_grouping: bool = False,
    shape_filter_id: wp.array | None = None,
    cid_of_contact: wp.array[wp.int32] | None = None,
    num_active_constraints: wp.array[wp.int32] | None = None,
    active_constraint_base: int = 0,
    shape_no_response: wp.array[wp.int32] | None = None,
    chunk_size: int = 0,
    world_overflow: wp.array[wp.bool] | None = None,
) -> None:
    """Materialise contact columns for one step.

    Graph-capture safe: no host readbacks, all launch sizes known at
    host time, step-varying counts kept on-device in :attr:`IngestScratch`.

    Args:
        contacts: Newton :class:`Contacts` buffer (must have been
            built with a non-disabled ``contact_matching`` mode).
        shape_body: ``model.shape_body`` array.
        contact_cols: Contact-only column storage. Writes at
            local_cid ``[0, num_contact_columns)``; dispatcher maps
            to global cid via ``cid < num_joints`` -> joint, else
            contact at ``cid - num_joints``.
        scratch: Reusable per-step scratch.
        max_contact_columns: Cap on contact columns per step (now
            sized by distinct shape pairs).
        default_friction: Fallback friction.
        device: Warp device for the launches.
        num_bodies: Total body count; used to pack
            ``(min_body, max_body)`` into int64 body-pair grouping keys.
        shape_material, materials: Optional per-shape material lookup.
        enable_body_pair_grouping: If ``True``, contacts are sorted by
            body-pair before pair-boundary detection so multiple
            shape-pair runs sharing one body pair collapse into a
            single contact column. Halves to quarters the graph-coloring
            color count on compound-body scenes (Kapla planks, ragdolls,
            decomposed concave hulls). Costs one int64 radix sort + one
            gather per ingest call. Requires the matching scratch
            arrays to be allocated (``IngestScratch(...,
            enable_body_pair_grouping=True)``) and a non-zero
            ``num_bodies``. See :file:`../docs/CONTACT_GROUP_COMPOUND_OPT.md`.
        cid_of_contact: Current-frame forward map cleared during the
            boundary pass. Defaults to scratch storage for standalone callers.
        num_active_constraints: Optional output for
            ``active_constraint_base + num_contact_columns``.
        active_constraint_base: Non-contact constraint count.
        shape_no_response: Optional per-shape mask; contacts touching a set shape
            get no column, so they report overlaps without a contact response.
        chunk_size: If positive, split each pair's contacts into columns of
            at most this many contacts, in point order. ``max_contact_columns``
            must then cover one column per contact. The columns stamp
            ``cid_of_contact`` themselves.
        world_overflow: Per-world capacity flags, set for every world when
            the contact pairs need more than ``max_contact_columns`` columns
            and the excess pairs get none.
    """
    rigid_contact_max = int(contacts.rigid_contact_max)
    if rigid_contact_max > scratch.rigid_contact_max:
        raise ValueError(
            f"Rigid contact buffer capacity {rigid_contact_max} exceeds PhoenX capacity {scratch.rigid_contact_max}. "
            "Pass the collision pipeline to SolverPhoenX when constructing the solver."
        )
    if cid_of_contact is None:
        cid_of_contact = scratch.pair_id
    if num_active_constraints is None:
        num_active_constraints = scratch.num_contact_columns
        active_constraint_base = 0
    if world_overflow is None:
        world_overflow = wp.zeros(0, dtype=wp.bool, device=device)

    if shape_material is None:
        shape_material = wp.array([-1], dtype=wp.int32, device=device)
    if materials is None:
        materials = wp.zeros(0, dtype=MaterialData, device=device)
    contact_friction = (
        contacts.rigid_contact_friction
        if getattr(contacts, "rigid_contact_friction", None) is not None
        else wp.zeros(0, dtype=wp.float32, device=device)
    )

    def over_active(body) -> None:
        """Run ``body(dim)`` over the contacts in use instead of the whole capacity.

        Every kernel of the grouping path reads and writes entries below the contact count,
        or fills a tail behind it that only the kernels of the same call read. A captured
        graph picks the size class per step; small buffers are not worth the branch.
        """
        if dispatched:
            dispatch_active_prefix(contacts.rigid_contact_count, rigid_contact_max, scratch.sort_prefix_flags, body)
        else:
            body(rigid_contact_max)

    flags = scratch.sort_prefix_flags
    dispatched = (
        flags is not None
        and flags.device.is_cuda
        and flags.device.is_capturing
        and rigid_contact_max >= ACTIVE_DISPATCH_MIN_ITEMS
        and rigid_contact_max == scratch.rigid_contact_max
    )

    if enable_body_pair_grouping:
        if scratch.body_pair_keys is None:
            raise RuntimeError(
                "ingest_contacts(enable_body_pair_grouping=True) needs an "
                "IngestScratch built with the same flag; got a scratch "
                "object without compound-grouping arrays."
            )
        surface_velocity = getattr(contacts, "rigid_contact_surface_velocity", None)
        if surface_velocity is not None and surface_velocity.shape[0] > 0:
            if scratch.sorted_surface_velocity.shape[0] < rigid_contact_max:
                scratch.sorted_surface_velocity = wp.empty(rigid_contact_max, dtype=wp.vec3f, device=device)
        else:
            surface_velocity = scratch.surface_velocity_sentinel

        # ---- Compound-body grouping path -----------------------------
        #
        # Sort contacts by body-pair key, gather narrow-phase data into
        # PhoenX scratch (translating match indices into prev-frame
        # sorted-k space along the way), then run the existing pipeline
        # against the sorted scratch.
        def gather(dim: int) -> None:
            """Sort the contacts by body pair and gather them in that order."""
            wp.launch(
                kernel=_build_body_pair_keys_kernel,
                dim=dim,
                inputs=[
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    shape_body,
                    int(max(1, num_bodies)),
                ],
                outputs=[scratch.body_pair_keys, scratch.sort_perm],
                device=device,
            )
            # Sort body-pair keys (in place); ``sort_perm`` becomes the
            # permutation: ``sort_perm[sorted_k] = newton_k``.
            # PhoenX body indices are nonnegative, so keys lie in [0, num_bodies**2).
            end_bit = (int(max(1, num_bodies)) ** 2).bit_length()
            if dispatched:
                # The key kernel wrote the sentinel behind the contacts in use.
                radix_sort_prefix(scratch.body_pair_keys, scratch.sort_perm, dim, end_bit)
            else:
                sort_device = scratch.body_pair_keys.device
                sort_variable_length_int64(
                    scratch.body_pair_keys,
                    scratch.sort_perm,
                    contacts.rigid_contact_count,
                    end_bit=end_bit,
                    # Inside a captured graph the branch on the contact count costs no readback.
                    prefix_flags=scratch.sort_prefix_flags
                    if sort_device.is_cuda and sort_device.is_capturing
                    else None,
                    # The key kernel wrote the sentinel behind the contacts in use when it
                    # covered the whole buffer.
                    tail_masked=rigid_contact_max == scratch.rigid_contact_max,
                )
            # Build the inverse permutation for the warm-start gather to
            # translate prev-frame Newton-order match indices into
            # prev-frame PhoenX-sorted-k.
            wp.launch(
                kernel=_build_inv_sort_perm_kernel,
                dim=dim,
                inputs=[contacts.rigid_contact_count, scratch.sort_perm],
                outputs=[scratch.inv_sort_perm],
                device=device,
            )
            # Gather narrow-phase arrays into PhoenX scratch in sorted-k
            # order, applying the prev-frame inverse perm to the match
            # index so ``sorted_match_index[sorted_k]`` is the prev frame's
            # PhoenX-sorted-k (or -1).
            wp.launch(
                kernel=_gather_sorted_contacts_kernel,
                dim=dim,
                inputs=[
                    contacts.rigid_contact_count,
                    scratch.sort_perm,
                    shape_body,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    contacts.rigid_contact_match_index,
                    contacts.rigid_contact_normal,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    contacts.rigid_contact_margin0,
                    contacts.rigid_contact_margin1,
                    contacts.rigid_contact_stiffness
                    if getattr(contacts, "rigid_contact_stiffness", None) is not None
                    else wp.zeros(0, dtype=wp.float32, device=device),
                    contacts.rigid_contact_damping
                    if getattr(contacts, "rigid_contact_damping", None) is not None
                    else wp.zeros(0, dtype=wp.float32, device=device),
                    contact_friction,
                    surface_velocity,
                    scratch.prev_inv_sort_perm,
                ],
                outputs=[
                    scratch.sorted_shape0,
                    scratch.sorted_shape1,
                    scratch.sorted_match_index,
                    scratch.sorted_normal,
                    scratch.sorted_point0,
                    scratch.sorted_point1,
                    scratch.sorted_margin0,
                    scratch.sorted_margin1,
                    scratch.sorted_stiffness,
                    scratch.sorted_damping,
                    scratch.sorted_friction,
                    scratch.sorted_surface_velocity,
                ],
                device=device,
            )

        over_active(gather)
        # The downstream pipeline uses these sorted arrays in place of
        # Use sorted narrow-phase arrays downstream. Material coefficients and
        # per-contact friction scales delimit compatible grouped columns.
        ingest_shape0 = scratch.sorted_shape0
        ingest_shape1 = scratch.sorted_shape1
        ingest_friction = scratch.sorted_friction
    else:
        ingest_shape0 = contacts.rigid_contact_shape0
        ingest_shape1 = contacts.rigid_contact_shape1
        ingest_friction = contact_friction

    filter_id_arr = shape_filter_id if shape_filter_id is not None else shape_body
    if shape_no_response is None:
        shape_no_response = wp.empty(0, dtype=wp.int32, device=device)

    def index(dim: int) -> None:
        """Give every pair with columns its place in the column list."""
        wp.launch(
            kernel=_pair_source_idx_kernel,
            dim=min(dim, scratch.pair_columns.shape[0]),
            inputs=[
                scratch.pair_col_offset,
                scratch.pair_columns,
                scratch.num_pairs,
                int(max_contact_columns),
                int(active_constraint_base),
            ],
            outputs=[scratch.pair_source_idx, scratch.num_contact_columns, num_active_constraints, world_overflow],
            device=device,
        )

    if not enable_body_pair_grouping:
        wp.launch(
            kernel=_mark_valid_shape_pair_runs_kernel,
            dim=rigid_contact_max,
            inputs=[
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                contact_friction,
                filter_id_arr,
                shape_no_response,
            ],
            outputs=[scratch.pair_boundary, cid_of_contact],
            device=device,
        )
        wp.utils.array_scan(scratch.pair_boundary, scratch.pair_id, inclusive=True)
        wp.launch(
            kernel=_materialize_valid_shape_pair_runs_kernel,
            dim=rigid_contact_max,
            inputs=[
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                scratch.pair_boundary,
                scratch.pair_id,
                int(max_contact_columns),
                int(active_constraint_base),
                int(chunk_size),
            ],
            outputs=[
                scratch.pair_first,
                scratch.pair_count,
                scratch.pair_shape_a,
                scratch.pair_shape_b,
                scratch.pair_columns,
                scratch.pair_source_idx,
                cid_of_contact,
                scratch.num_pairs,
                scratch.num_contact_columns,
                num_active_constraints,
                world_overflow,
            ],
            device=device,
        )
        if chunk_size > 0:
            wp.utils.array_scan(scratch.pair_columns, scratch.pair_col_offset, inclusive=False)
            index(rigid_contact_max)
    else:

        def mark(dim: int) -> None:
            """Mark where a new body pair starts."""
            wp.launch(
                kernel=_body_pair_boundary_kernel,
                dim=dim,
                inputs=[
                    contacts.rigid_contact_count,
                    scratch.body_pair_keys,
                    ingest_shape0,
                    ingest_shape1,
                    ingest_friction,
                    shape_material,
                    materials,
                    wp.float32(default_friction),
                    contact_cols,
                ],
                outputs=[scratch.pair_boundary, cid_of_contact],
                device=device,
            )

        over_active(mark)

        wp.utils.array_scan(scratch.pair_boundary, scratch.pair_id, inclusive=True)

        def group(dim: int) -> None:
            """Count all contacts of each body pair without changing its manifold."""
            wp.launch(
                kernel=_scatter_pair_starts_kernel,
                dim=dim,
                inputs=[
                    contacts.rigid_contact_count,
                    scratch.pair_boundary,
                    scratch.pair_id,
                    ingest_shape0,
                    ingest_shape1,
                ],
                outputs=[
                    scratch.pair_shape_a,
                    scratch.pair_shape_b,
                    scratch.pair_first,
                    scratch.pair_columns,
                    scratch.num_pairs,
                ],
                device=device,
            )
            wp.launch(
                kernel=_pair_counts_and_columns_kernel,
                dim=dim,
                inputs=[
                    contacts.rigid_contact_count,
                    wp.int32(rigid_contact_max),
                    scratch.num_pairs,
                    scratch.pair_first,
                    scratch.pair_shape_a,
                    scratch.pair_shape_b,
                    filter_id_arr,
                    shape_no_response,
                    int(chunk_size),
                ],
                outputs=[scratch.pair_count, scratch.pair_columns],
                device=device,
            )

        over_active(group)
        wp.utils.array_scan(scratch.pair_columns, scratch.pair_col_offset, inclusive=False)
        over_active(index)

    # Step 5: write the contact column headers + ranges.
    wp.launch(
        kernel=_contact_pack_columns_kernel,
        dim=max(1, max_contact_columns),
        inputs=[
            scratch.pair_source_idx,
            scratch.pair_first,
            scratch.pair_count,
            scratch.pair_shape_a,
            scratch.pair_shape_b,
            ingest_friction,
            shape_body,
            shape_material,
            materials,
            scratch.num_contact_columns,
            float(default_friction),
            scratch.pair_col_offset,
            int(chunk_size),
            int(active_constraint_base),
        ],
        outputs=[contact_cols, cid_of_contact],
        device=device,
    )


@wp.kernel(enable_backward=False)
def _keep_contact_history_maps_kernel(
    valid_count: wp.array[wp.int32],
    cid_of_contact: wp.array[wp.int32],
    inv_sort_perm: wp.array[wp.int32],
    prev_cid_of_contact: wp.array[wp.int32],
    prev_inv_sort_perm: wp.array[wp.int32],
    sorted_contacts: wp.bool,
):
    k = wp.tid()
    if k >= _clamp_contact_count(valid_count, cid_of_contact.shape[0]):
        return
    prev_cid_of_contact[k] = cid_of_contact[k]
    if sorted_contacts:
        prev_inv_sort_perm[k] = inv_sort_perm[k]


def keep_contact_history_maps(
    scratch: IngestScratch,
    valid_count: wp.array[wp.int32],
    cid_of_contact: wp.array[wp.int32],
    prev_cid_of_contact: wp.array[wp.int32],
    device: wp.DeviceLike = None,
) -> None:
    """Keep the prior ingest's contact-to-cid map and sort inverse for the next match.

    Match indices only address the prior pass's ``valid_count`` contacts, so the
    copy skips the rest of the capacity.
    """
    sorted_contacts = scratch.inv_sort_perm is not None
    wp.launch(
        _keep_contact_history_maps_kernel,
        dim=int(cid_of_contact.shape[0]),
        inputs=[
            valid_count,
            cid_of_contact,
            scratch.inv_sort_perm if sorted_contacts else cid_of_contact,
            prev_cid_of_contact,
            scratch.prev_inv_sort_perm if sorted_contacts else prev_cid_of_contact,
            sorted_contacts,
        ],
        device=device,
    )


def stamp_forward_contact_map(
    cid_base: int,
    scratch: IngestScratch,
    cid_of_contact: wp.array,
    device: wp.DeviceLike = None,
) -> None:
    """Stamp this frame's contact-index -> cid lookup.

    :func:`ingest_contacts` clears the map in its boundary pass; this
    pass only writes active contact ranges for next frame's warm start.
    """
    wp.launch(
        kernel=_stamp_cid_of_contact_kernel,
        dim=max(1, scratch.max_contact_columns),
        inputs=[
            scratch.pair_source_idx,
            scratch.pair_first,
            scratch.pair_count,
            scratch.num_contact_columns,
            int(cid_base),
        ],
        outputs=[cid_of_contact],
        device=device,
    )


def gather_contact_warmstart(
    scratch: IngestScratch,
    rigid_contact_match_index: wp.array,
    prev_cid_of_contact: wp.array,
    reuse_contact_indices: wp.array,
    bodies: BodyContainer,
    contacts: ContactViews,
    cid_base: int,
    cid_of_contact: wp.array,
    cc: ContactContainer,
    device: wp.DeviceLike = None,
    *,
    carry_impulses: bool = True,
    cid_map_stamped: bool = False,
    reduction_overflow: wp.array[wp.int32] | None = None,
    world_overflow: wp.array[wp.bool] | None = None,
) -> None:
    """Copy prev-frame state into ``cc`` for matched contacts; initialise
    PhoenX-style for unmatched contacts.

    ``world_overflow`` (one flag per world plus the global entry) is set for
    every entry when the collision pass lost contacts to its buffer or to
    contact reduction (``reduction_overflow``, the contacts' reducer flag).

    Launched contact-major so canonical SOA state is accessed coalesced and
    stamps the accepted contact-to-column map without a second pass, unless
    the ingest already stamped it (``cid_map_stamped``: shape-pair runs and
    chunked columns).
    Called after contact history is copied into ``cc.prev_*`` but before
    :func:`contact_prepare_for_iteration_at`. Set ``carry_impulses=False`` to
    reuse matched contact geometry while cold-starting cross-frame impulse
    magnitudes.
    """
    device_obj = wp.get_device(device)
    max_blocks = max(1, int(getattr(device_obj, "sm_count", 1))) * 4
    if reduction_overflow is None:
        reduction_overflow = wp.zeros(1, dtype=wp.int32, device=device)
    if world_overflow is None:
        world_overflow = wp.zeros(1, dtype=wp.bool, device=device)
    wp.launch(
        kernel=_contact_warmstart_gather_kernel,
        dim=max(1, scratch.rigid_contact_max),
        inputs=[
            scratch.pair_id,
            scratch.pair_col_offset,
            scratch.pair_columns,
            wp.int32(scratch.max_contact_columns),
            rigid_contact_match_index,
            prev_cid_of_contact,
            reuse_contact_indices,
            wp.int32(1 if carry_impulses else 0),
            bodies,
            contacts,
            wp.int32(cid_base),
            wp.int32(1 if cid_map_stamped else 0),
            reduction_overflow,
        ],
        outputs=[cid_of_contact, cc, world_overflow],
        device=device,
        max_blocks=max_blocks,
    )
