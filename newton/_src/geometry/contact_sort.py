# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Deterministic contact sorting via radix sort on per-contact keys.

Provides the machinery to reorder contact arrays into a canonical,
deterministic order after the narrow-phase collision pipeline has
written contacts in GPU-scheduling-dependent order.

The sort always operates over the full pre-allocated buffer (for CUDA
graph capture compatibility).  Unused slots beyond ``contact_count``
are filled with ``0x7FFFFFFFFFFFFFFF`` so they sort to the end.
"""

from __future__ import annotations

from dataclasses import dataclass

import warp as wp

from ..core.types import Devicelike
from .active_prefix_sort import (
    ACTIVE_DISPATCH_MIN_ITEMS,
    active_prefix_sort_levels,
    dispatch_active_prefix,
    radix_sort_active_prefix,
    radix_sort_prefix,
)
from .contact_reduction_global import decode_oct
from .sdf_planar_recovery import MeshRecoveryData, empty_mesh_recovery, pair_was_recovered
from .utils import WARP_DETERMINISM_OFF

# Collision kernels follow the ``deterministic`` argument of the collision pipeline, not Warp's deterministic
# option, which rejects some of them.
wp.set_module_options(WARP_DETERMINISM_OFF)

# Sentinel key for unused contact slots.  ``radix_sort_pairs`` treats
# keys as signed int64, so ``0x7FFF…`` (max positive int64) sorts last.
SORT_KEY_SENTINEL = wp.constant(wp.int64(0x7FFFFFFFFFFFFFFF))


@wp.kernel(enable_backward=False)
def _prepare_sort(
    contact_count: wp.array[int],
    sort_keys_src: wp.array[wp.int64],
    sort_keys_dst: wp.array[wp.int64],
    sort_indices: wp.array[wp.int32],
):
    """Copy active keys and init identity indices; fill unused slots with sentinel."""
    tid = wp.tid()
    if tid < contact_count[0]:
        sort_keys_dst[tid] = sort_keys_src[tid]
        sort_indices[tid] = wp.int32(tid)
    else:
        sort_keys_dst[tid] = SORT_KEY_SENTINEL
        sort_indices[tid] = wp.int32(tid)


@wp.kernel(enable_backward=False)
def _prepare_compact_sort(
    contact_count: wp.array[int],
    sort_keys_src: wp.array[wp.int64],
    shape_rank: wp.array[wp.int32],
    shape_pair_base: wp.array[wp.int32],
    shape_world: wp.array[wp.int32],
    world_count: wp.int32,
    rank_count: wp.int32,
    world_major: wp.int32,
    prefix_shape_count: wp.int32,
    suffix_shape_start: wp.int32,
    subkey_bits: wp.int32,
    source_shape_index_bits: wp.int32,
    source_subkey_bits: wp.int32,
    key_bits: wp.int32,
    sort_keys_dst: wp.array[wp.int32],
    sort_indices: wp.array[wp.int32],
):
    tid = wp.tid()
    if tid < contact_count[0]:
        full_key = sort_keys_src[tid]
        shape_mask = (wp.int64(1) << wp.int64(source_shape_index_bits)) - wp.int64(1)
        shape_a = wp.int32((full_key >> wp.int64(source_subkey_bits + source_shape_index_bits)) & shape_mask)
        shape_b = wp.int32((full_key >> wp.int64(source_subkey_bits)) & shape_mask)
        subkey_mask = (wp.int32(1) << subkey_bits) - wp.int32(1)
        source_subkey_mask = (wp.int64(1) << wp.int64(source_subkey_bits)) - wp.int64(1)
        subkey = wp.int32(full_key & source_subkey_mask)
        shape_b_rank = shape_rank[shape_b]
        pair_rank = wp.int32(0)
        if world_major != wp.int32(0):
            world = shape_world[shape_a]
            if world < wp.int32(0):
                world = shape_world[shape_b]
            if world < wp.int32(0):
                world = world_count
            pair_rank = (world * rank_count + shape_rank[shape_a]) * rank_count + shape_b_rank
        else:
            if shape_a < prefix_shape_count or shape_a >= suffix_shape_start:
                shape_b_rank = shape_b
            pair_rank = shape_pair_base[shape_a] + shape_b_rank
        sort_keys_dst[tid] = (pair_rank << subkey_bits) | (subkey & subkey_mask)
        sort_indices[tid] = wp.int32(tid)
    else:
        sort_keys_dst[tid] = wp.int32(1) << key_bits
        sort_indices[tid] = wp.int32(tid)


# -----------------------------------------------------------------------
# Structs + fused backup/gather kernels for the two contact layouts.
#
# Each layout has ONE struct holding both the live arrays and their
# scratch-buffer counterparts, plus two kernels:
#   _backup_*  — copies only active contacts into the scratch buffers
#   _gather_*  — permuted write-back from scratch into the live arrays
# This replaces the previous N x wp.copy + N x kernel-launch pattern
# with 2 kernel launches total (backup + gather) regardless of how
# many arrays are being sorted.
# -----------------------------------------------------------------------


@wp.struct
class _SimpleContactArrays:
    """Live + scratch arrays for the simplified narrow-phase contact layout."""

    sort_keys: wp.array[wp.int64]
    sorted_keys: wp.array[wp.int64]
    compact_sort: int
    pair: wp.array[wp.vec2i]
    position: wp.array[wp.vec3]
    normal: wp.array[wp.vec3]
    penetration: wp.array[float]
    tangent: wp.array[wp.vec3]
    match_index: wp.array[wp.int32]
    pair_buf: wp.array[wp.vec2i]
    position_buf: wp.array[wp.vec3]
    normal_buf: wp.array[wp.vec3]
    penetration_buf: wp.array[float]
    tangent_buf: wp.array[wp.vec3]
    match_index_buf: wp.array[wp.int32]
    has_tangent: int
    has_match_index: int


@wp.kernel(enable_backward=False)
def _backup_simple_kernel(
    data: _SimpleContactArrays,
    count: wp.array[int],
    sort_keys_src: wp.array[wp.int64],
    sort_keys_dst: wp.array[wp.int64],
    sort_indices: wp.array[wp.int32],
):
    """Prepare sort keys and copy active contacts into scratch buffers."""
    i = wp.tid()
    sort_indices[i] = wp.int32(i)
    if i >= count[0]:
        sort_keys_dst[i] = SORT_KEY_SENTINEL
        return
    sort_keys_dst[i] = sort_keys_src[i]
    data.pair_buf[i] = data.pair[i]
    data.position_buf[i] = data.position[i]
    data.normal_buf[i] = data.normal[i]
    data.penetration_buf[i] = data.penetration[i]
    if data.has_tangent != 0:
        data.tangent_buf[i] = data.tangent[i]
    if data.has_match_index != 0:
        data.match_index_buf[i] = data.match_index[i]


@wp.kernel(enable_backward=False)
def _gather_simple_kernel(data: _SimpleContactArrays, perm: wp.array[wp.int32], count: wp.array[int]):
    """Permuted write-back from scratch into live arrays."""
    i = wp.tid()
    if i >= count[0]:
        return
    p = perm[i]
    if data.compact_sort != 0:
        data.sorted_keys[i] = data.sort_keys[p]
    data.pair[i] = data.pair_buf[p]
    data.position[i] = data.position_buf[p]
    data.normal[i] = data.normal_buf[p]
    data.penetration[i] = data.penetration_buf[p]
    if data.has_tangent != 0:
        data.tangent[i] = data.tangent_buf[p]
    if data.has_match_index != 0:
        data.match_index[i] = data.match_index_buf[p]


@wp.struct
class _FullContactArrays:
    """Live + scratch arrays for the full CollisionPipeline contact layout."""

    sort_keys: wp.array[wp.int64]
    sorted_keys: wp.array[wp.int64]
    compact_sort: int
    shape0: wp.array[wp.int32]
    shape1: wp.array[wp.int32]
    point0: wp.array[wp.vec3]
    point1: wp.array[wp.vec3]
    offset0: wp.array[wp.vec3]
    offset1: wp.array[wp.vec3]
    normal: wp.array[wp.vec3]
    margin0: wp.array[float]
    margin1: wp.array[float]
    tids: wp.array[wp.int32]
    stiffness: wp.array[float]
    damping: wp.array[float]
    friction: wp.array[float]
    match_index: wp.array[wp.int32]
    shape0_buf: wp.array[wp.int32]
    shape1_buf: wp.array[wp.int32]
    point0_buf: wp.array[wp.vec3]
    point1_buf: wp.array[wp.vec3]
    offset0_buf: wp.array[wp.vec3]
    offset1_buf: wp.array[wp.vec3]
    normal_buf: wp.array[wp.vec3]
    margin0_buf: wp.array[float]
    margin1_buf: wp.array[float]
    tids_buf: wp.array[wp.int32]
    stiffness_buf: wp.array[float]
    damping_buf: wp.array[float]
    friction_buf: wp.array[float]
    match_index_buf: wp.array[wp.int32]
    sticky_prev_point0: wp.array[wp.vec3]
    sticky_prev_point1: wp.array[wp.vec3]
    sticky_prev_offset0: wp.array[wp.vec2]
    sticky_prev_offset1: wp.array[wp.vec2]
    sticky_prev_normal: wp.array[wp.vec3]
    sticky_prev_recovered: wp.array[wp.bool]
    recovery: MeshRecoveryData
    sticky_match_index: wp.array[wp.int32]
    sticky_witness_threshold_sq: float
    has_shape_props: int
    has_match_index: int
    has_sticky_history: int


@wp.kernel(enable_backward=False)
def _backup_full_kernel(data: _FullContactArrays, count: wp.array[int]):
    """Copy active contacts into scratch without changing the sort permutation."""
    i = wp.tid()
    if i >= count[0]:
        return
    data.shape0_buf[i] = data.shape0[i]
    data.shape1_buf[i] = data.shape1[i]
    data.point0_buf[i] = data.point0[i]
    data.point1_buf[i] = data.point1[i]
    data.offset0_buf[i] = data.offset0[i]
    data.offset1_buf[i] = data.offset1[i]
    data.normal_buf[i] = data.normal[i]
    data.margin0_buf[i] = data.margin0[i]
    data.margin1_buf[i] = data.margin1[i]
    data.tids_buf[i] = data.tids[i]
    if data.has_shape_props != 0:
        data.stiffness_buf[i] = data.stiffness[i]
        data.damping_buf[i] = data.damping[i]
        data.friction_buf[i] = data.friction[i]
    if data.has_match_index != 0:
        data.match_index_buf[i] = data.match_index[i]


@wp.func
def _sticky_witnesses_valid(data: _FullContactArrays, p: int, previous: int) -> bool:
    """Whether both saved witnesses stay near their fresh contact points.

    Saved and fresh witnesses share a body frame, so their body-frame distance
    equals the world-space drift under the current pose. Body-local witnesses
    can leave the fresh contact when a body rotates.
    """
    threshold_sq = data.sticky_witness_threshold_sq
    drift0 = data.sticky_prev_point0[previous] - data.point0_buf[p]
    drift1 = data.sticky_prev_point1[previous] - data.point1_buf[p]
    return wp.length_sq(drift0) <= threshold_sq and wp.length_sq(drift1) <= threshold_sq


@wp.kernel(enable_backward=False)
def _gather_full_kernel(data: _FullContactArrays, perm: wp.array[wp.int32], count: wp.array[int]):
    """Permuted write-back from scratch into live arrays."""
    i = wp.tid()
    if i >= count[0]:
        return
    p = perm[i]
    if data.compact_sort != 0:
        data.sorted_keys[i] = data.sort_keys[p]
    data.shape0[i] = data.shape0_buf[p]
    data.shape1[i] = data.shape1_buf[p]
    replay = False
    previous = int(-1)
    if data.has_sticky_history != 0:
        previous = data.sticky_match_index[i]
        if previous >= 0:
            previously_recovered = data.sticky_prev_recovered.shape[0] > 0 and data.sticky_prev_recovered[previous]
            pair = wp.vec2i(data.shape0_buf[p], data.shape1_buf[p])
            if not previously_recovered and not pair_was_recovered(data.recovery, pair):
                replay = _sticky_witnesses_valid(data, p, previous)
    if replay:
        data.point0[i] = data.sticky_prev_point0[previous]
        data.point1[i] = data.sticky_prev_point1[previous]
        data.offset0[i] = decode_oct(data.sticky_prev_offset0[previous]) * data.margin0_buf[p]
        data.offset1[i] = decode_oct(data.sticky_prev_offset1[previous]) * data.margin1_buf[p]
        data.normal[i] = data.sticky_prev_normal[previous]
    else:
        data.point0[i] = data.point0_buf[p]
        data.point1[i] = data.point1_buf[p]
        data.offset0[i] = data.offset0_buf[p]
        data.offset1[i] = data.offset1_buf[p]
        data.normal[i] = data.normal_buf[p]
    data.margin0[i] = data.margin0_buf[p]
    data.margin1[i] = data.margin1_buf[p]
    data.tids[i] = data.tids_buf[p]
    if data.has_shape_props != 0:
        data.stiffness[i] = data.stiffness_buf[p]
        data.damping[i] = data.damping_buf[p]
        data.friction[i] = data.friction_buf[p]
    if data.has_match_index != 0:
        data.match_index[i] = data.match_index_buf[p]


# -----------------------------------------------------------------------
# Second sort pass for models whose shape indices don't fit in the packed key.
#
# The writers then store only the per-pair sub-key.  The first radix pass
# orders contacts by sub-key; a second stable pass on a ``(shape_a, shape_b)``
# pair key built from the backed-up shape columns gives the same order as one
# sort on the packed ``(shape_a, shape_b, sub_key)`` key would.
# -----------------------------------------------------------------------


@wp.func
def _make_pair_key(shape_a: wp.int32, shape_b: wp.int32, shape_index_bits: int) -> wp.int64:
    return (wp.int64(shape_a) << wp.int64(shape_index_bits)) | wp.int64(shape_b)


@wp.kernel(enable_backward=False)
def _pair_keys_from_pairs_kernel(
    pair_buf: wp.array[wp.vec2i],
    count: wp.array[int],
    first_pass_perm: wp.array[wp.int32],
    shape_index_bits: int,
    pair_keys: wp.array[wp.int64],
):
    """Build pair keys in first-pass order from the simple layout's backed-up pairs."""
    i = wp.tid()
    p = first_pass_perm[i]
    if p >= count[0]:
        pair_keys[i] = SORT_KEY_SENTINEL
        return
    pair = pair_buf[p]
    pair_keys[i] = _make_pair_key(pair[0], pair[1], shape_index_bits)


@wp.kernel(enable_backward=False)
def _pair_keys_from_shapes_kernel(
    shape0_buf: wp.array[wp.int32],
    shape1_buf: wp.array[wp.int32],
    count: wp.array[int],
    first_pass_perm: wp.array[wp.int32],
    shape_index_bits: int,
    pair_keys: wp.array[wp.int64],
):
    """Build pair keys in first-pass order from the full layout's backed-up shapes."""
    i = wp.tid()
    p = first_pass_perm[i]
    if p >= count[0]:
        pair_keys[i] = SORT_KEY_SENTINEL
        return
    pair_keys[i] = _make_pair_key(shape0_buf[p], shape1_buf[p], shape_index_bits)


@dataclass(frozen=True, slots=True)
class _FullContactBuffer:
    """Unsorted full contact record owned by the deterministic sorter."""

    shape0: wp.array[wp.int32]
    shape1: wp.array[wp.int32]
    point0: wp.array[wp.vec3]
    point1: wp.array[wp.vec3]
    offset0: wp.array[wp.vec3]
    offset1: wp.array[wp.vec3]
    normal: wp.array[wp.vec3]
    margin0: wp.array[float]
    margin1: wp.array[float]
    tids: wp.array[wp.int32]
    stiffness: wp.array[float]
    damping: wp.array[float]
    friction: wp.array[float]
    match_index: wp.array[wp.int32]


class ContactSorter:
    """Sort contact arrays into a deterministic canonical order.

    Pre-allocates double-buffer arrays and permutation indices at construction
    time so that the per-frame :meth:`sort_simple` / :meth:`sort_full` calls
    are allocation-free and fully CUDA-graph-capturable (no host synchronization).

    The radix sort always runs over the full *capacity* buffer.  Slots beyond
    the active ``contact_count`` are filled with a sentinel key
    (``0x7FFFFFFFFFFFFFFF``) so they sort to the end and the gather kernels
    skip them via the ``contact_count`` guard.

    ``key_bit_count`` limits sorting to the populated low key bits, reducing
    radix passes without changing the full-capacity graph-capture behavior.

    Set ``pair_shape_index_bits`` when two shape indices and the sub-key don't
    fit in one 63-bit key.  The sort keys then hold only the sub-key, and a
    second stable radix pass orders contacts by a ``(shape_a, shape_b)`` pair
    key with ``pair_shape_index_bits`` per shape, read from the contact shape
    columns.  :attr:`sorted_keys_view` then holds the sorted pair keys.

    Set ``allocate_simple_scratch=False`` for a sorter used only by
    :meth:`sort_full` to avoid allocating the unused simple-layout scratch.
    Scratch allocation is fixed at construction time.
    """

    def __init__(
        self,
        capacity: int,
        source_shape_index_bits: int = 20,
        source_subkey_bits: int = 23,
        *,
        key_bit_count: int = 64,
        compact_shape_rank: wp.array[wp.int32] | None = None,
        compact_shape_pair_base: wp.array[wp.int32] | None = None,
        compact_shape_world: wp.array[wp.int32] | None = None,
        compact_world_count: int = 0,
        compact_rank_count: int = 0,
        compact_prefix_shape_count: int = 0,
        compact_suffix_shape_start: int = 0,
        compact_subkey_bits: int = 0,
        compact_key_bits: int = 0,
        pair_shape_index_bits: int = 0,
        per_contact_shape_properties: bool = False,
        allocate_simple_scratch: bool = True,
        device: Devicelike = None,
    ):
        compact_sort = compact_shape_rank is not None
        if compact_sort and pair_shape_index_bits:
            raise ValueError("compact sort requires packed shape-pair keys")
        if not 1 <= key_bit_count <= 64:
            raise ValueError(f"key_bit_count must be in [1, 64], got {key_bit_count}")
        if compact_sort != (compact_shape_pair_base is not None):
            raise ValueError("compact shape rank and pair base must be provided together")
        if compact_sort and not (1 <= compact_subkey_bits < compact_key_bits <= 30):
            raise ValueError("compact sort requires 1 <= subkey_bits < key_bits <= 30")
        if not 0 <= pair_shape_index_bits <= 31:
            raise ValueError(f"pair_shape_index_bits must be in [0, 31], got {pair_shape_index_bits}")
        with wp.ScopedDevice(device):
            self._capacity = capacity
            self._source_shape_index_bits = int(source_shape_index_bits)
            self._source_subkey_bits = int(source_subkey_bits)
            self._key_bit_count = key_bit_count
            # radix_sort_pairs uses the second half as scratch, so allocate 2x.
            self._sort_indices = wp.zeros(2 * capacity, dtype=wp.int32)
            self._prefix_flags = wp.zeros(active_prefix_sort_levels(capacity), dtype=wp.int32)
            self._sort_keys_copy = wp.zeros(2 * capacity, dtype=wp.int64)
            self._compact_shape_rank = compact_shape_rank
            self._compact_shape_pair_base = compact_shape_pair_base
            self._compact_shape_world = (
                compact_shape_world if compact_shape_world is not None else wp.zeros(0, dtype=wp.int32)
            )
            self._compact_world_count = int(compact_world_count)
            self._compact_rank_count = int(compact_rank_count)
            self._compact_world_major = compact_shape_world is not None
            self._compact_prefix_shape_count = int(compact_prefix_shape_count)
            self._compact_suffix_shape_start = int(compact_suffix_shape_start)
            self._compact_subkey_bits = int(compact_subkey_bits)
            self._compact_key_bits = int(compact_key_bits)
            self._compact_sort_keys = (
                wp.zeros(2 * capacity, dtype=wp.int32) if compact_sort else wp.zeros(0, dtype=wp.int32)
            )

            # Second pass on the shape pair, only for models past the packed key's shape limit.
            self._pair_shape_index_bits = pair_shape_index_bits
            pair_capacity = capacity if pair_shape_index_bits > 0 else 0
            self._pair_keys = wp.zeros(2 * pair_capacity, dtype=wp.int64)

            self._has_shape_props = per_contact_shape_properties

            # Scratch buffers for the simple gather (NarrowPhase.launch path).
            self._has_simple_scratch = allocate_simple_scratch
            simple_capacity = capacity if allocate_simple_scratch else 0
            self._simple_pair_buf = wp.zeros(simple_capacity, dtype=wp.vec2i)
            self._simple_position_buf = wp.zeros(simple_capacity, dtype=wp.vec3)
            self._simple_normal_buf = wp.zeros(simple_capacity, dtype=wp.vec3)
            self._simple_penetration_buf = wp.zeros(simple_capacity, dtype=float)
            self._simple_tangent_buf = wp.zeros(simple_capacity, dtype=wp.vec3)
            self._simple_match_index_buf = wp.zeros(1, dtype=wp.int32)

            # Scratch buffers for the full gather (CollisionPipeline.collide path).
            self._full_shape0_buf = wp.zeros(capacity, dtype=wp.int32)
            self._full_shape1_buf = wp.zeros(capacity, dtype=wp.int32)
            self._full_point0_buf = wp.zeros(capacity, dtype=wp.vec3)
            self._full_point1_buf = wp.zeros(capacity, dtype=wp.vec3)
            self._full_offset0_buf = wp.zeros(capacity, dtype=wp.vec3)
            self._full_offset1_buf = wp.zeros(capacity, dtype=wp.vec3)
            self._sticky_oct_offset_dummy = wp.zeros(1, dtype=wp.vec2)
            self._sticky_recovered_dummy = wp.empty(0, dtype=wp.bool)
            self._full_normal_buf = wp.zeros(capacity, dtype=wp.vec3)
            self._full_margin0_buf = wp.zeros(capacity, dtype=float)
            self._full_margin1_buf = wp.zeros(capacity, dtype=float)
            self._full_tids_buf = wp.zeros(capacity, dtype=wp.int32)
            if per_contact_shape_properties:
                self._full_stiffness_buf = wp.zeros(capacity, dtype=float)
                self._full_damping_buf = wp.zeros(capacity, dtype=float)
                self._full_friction_buf = wp.zeros(capacity, dtype=float)
            else:
                self._full_stiffness_buf = wp.zeros(0, dtype=float)
                self._full_damping_buf = wp.zeros(0, dtype=float)
                self._full_friction_buf = wp.zeros(0, dtype=float)
            self._full_match_index_buf = wp.zeros(capacity, dtype=wp.int32)
            self._full_buffer = _FullContactBuffer(
                shape0=self._full_shape0_buf,
                shape1=self._full_shape1_buf,
                point0=self._full_point0_buf,
                point1=self._full_point1_buf,
                offset0=self._full_offset0_buf,
                offset1=self._full_offset1_buf,
                normal=self._full_normal_buf,
                margin0=self._full_margin0_buf,
                margin1=self._full_margin1_buf,
                tids=self._full_tids_buf,
                stiffness=self._full_stiffness_buf,
                damping=self._full_damping_buf,
                friction=self._full_friction_buf,
                match_index=self._full_match_index_buf,
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def sort_simple(
        self,
        sort_keys: wp.array,
        contact_count: wp.array,
        *,
        contact_pair: wp.array,
        contact_position: wp.array,
        contact_normal: wp.array,
        contact_penetration: wp.array,
        contact_tangent: wp.array | None = None,
        match_index: wp.array | None = None,
        device: Devicelike = None,
    ) -> None:
        """Sort contacts written through the simplified narrow-phase writer.

        Fully graph-capturable — no host synchronization.

        Args:
            sort_keys: Per-contact int64 sort keys (filled by the writer).
            contact_count: Single-element int array with the active contact count.
            contact_pair: vec2i shape pair array.
            contact_position: vec3 contact positions.
            contact_normal: vec3 contact normals.
            contact_penetration: float penetration depths.
            contact_tangent: Optional vec3 tangent array.
            match_index: Optional int32 array of per-contact match indices
                from :class:`ContactMatcher`. When provided, the array is
                permuted alongside the other contact fields during sorting.
            device: Device to launch on.
        """
        if not self._has_simple_scratch:
            raise ValueError("sort_simple requires allocate_simple_scratch=True")
        n = self._capacity

        has_tangent = contact_tangent is not None and contact_tangent.shape[0] > 0
        has_match = match_index is not None and match_index.shape[0] > 0

        data = _SimpleContactArrays()
        data.sort_keys = sort_keys
        data.sorted_keys = self._sort_keys_copy
        data.compact_sort = 1 if self._compact_shape_rank is not None else 0
        data.pair = contact_pair
        data.position = contact_position
        data.normal = contact_normal
        data.penetration = contact_penetration
        data.tangent = contact_tangent if has_tangent else self._simple_tangent_buf
        data.match_index = match_index if has_match else self._simple_match_index_buf
        data.pair_buf = self._simple_pair_buf
        data.position_buf = self._simple_position_buf
        data.normal_buf = self._simple_normal_buf
        data.penetration_buf = self._simple_penetration_buf
        data.tangent_buf = self._simple_tangent_buf
        data.match_index_buf = self._simple_match_index_buf
        data.has_tangent = 1 if has_tangent else 0
        data.has_match_index = 1 if has_match else 0

        wp.launch(
            _backup_simple_kernel,
            dim=n,
            inputs=[data, contact_count, sort_keys, self._sort_keys_copy, self._sort_indices],
            device=device,
        )
        wp.utils.radix_sort_pairs(self._sort_keys_copy, self._sort_indices, n, end_bit=self._key_bit_count)
        self._sort_pair_pass(_pair_keys_from_pairs_kernel, [data.pair_buf], contact_count, device)
        wp.launch(_gather_simple_kernel, dim=n, inputs=[data, self._sort_indices, contact_count], device=device)

    def sort_full(
        self,
        sort_keys: wp.array,
        contact_count: wp.array,
        *,
        shape0: wp.array,
        shape1: wp.array,
        point0: wp.array,
        point1: wp.array,
        offset0: wp.array,
        offset1: wp.array,
        normal: wp.array,
        margin0: wp.array,
        margin1: wp.array,
        tids: wp.array,
        stiffness: wp.array | None = None,
        damping: wp.array | None = None,
        friction: wp.array | None = None,
        match_index: wp.array | None = None,
        source_is_buffer: bool = False,
        sort_prepared: bool = False,
        sticky_prev_point0: wp.array | None = None,
        sticky_prev_point1: wp.array | None = None,
        sticky_prev_offset0: wp.array | None = None,
        sticky_prev_offset1: wp.array | None = None,
        sticky_prev_normal: wp.array | None = None,
        sticky_prev_recovered: wp.array | None = None,
        recovery: MeshRecoveryData | None = None,
        sticky_match_index: wp.array | None = None,
        sticky_witness_threshold_sq: float = 0.0,
        device: Devicelike = None,
    ) -> None:
        """Sort contacts written through the full collide.py writer.

        Fully graph-capturable — no host synchronization.

        Args:
            sort_keys: Per-contact int64 sort keys (filled by the writer).
            contact_count: Single-element int array with the active contact count.
            shape0: int array of first shape indices.
            shape1: int array of second shape indices.
            point0: vec3 body-frame contact points on shape 0.
            point1: vec3 body-frame contact points on shape 1.
            offset0: vec3 body-frame friction anchor offsets for shape 0.
            offset1: vec3 body-frame friction anchor offsets for shape 1.
            normal: vec3 contact normals.
            margin0: float surface thickness for shape 0.
            margin1: float surface thickness for shape 1.
            tids: int tid array.
            stiffness: Optional float per-contact stiffness.
            damping: Optional float per-contact damping.
            friction: Optional float per-contact friction.
            match_index: Optional int32 array of per-contact match indices
                from :class:`ContactMatcher`. When provided, the array is
                permuted alongside the other contact fields during sorting.
            source_is_buffer: Whether the unsorted record was written directly
                to :attr:`full_buffer`. Skips the backup pass when true.
            sort_prepared: Whether :meth:`prepare_full_sort` has already run.
            sticky_prev_point0: Optional previous canonical points on shape 0.
            sticky_prev_point1: Optional previous canonical points on shape 1.
            sticky_prev_offset0: Optional oct-encoded previous offset direction on shape 0.
            sticky_prev_offset1: Optional oct-encoded previous offset direction on shape 1.
            sticky_prev_normal: Optional previous canonical contact normals.
            sticky_prev_recovered: Optional previous shape-pair recovery flags.
            recovery: Certificates for freshly recovered contact pairs.
            sticky_match_index: Optional canonical indices into sticky history.
            sticky_witness_threshold_sq: Maximum squared world-space drift [m^2] between
                a saved witness and its fresh contact point; larger drift keeps fresh geometry.
            device: Device to launch on.
        """
        n = self._capacity
        if not sort_prepared:
            self.prepare_full_sort(
                sort_keys,
                contact_count,
                shape0=self._full_shape0_buf if source_is_buffer else shape0,
                shape1=self._full_shape1_buf if source_is_buffer else shape1,
                device=device,
            )

        has_props = self._has_shape_props
        has_match = match_index is not None and match_index.shape[0] > 0
        sticky_arrays = (
            sticky_prev_point0,
            sticky_prev_point1,
            sticky_prev_offset0,
            sticky_prev_offset1,
            sticky_prev_normal,
            sticky_match_index,
        )
        has_sticky_history = sticky_prev_point0 is not None
        if has_sticky_history != all(array is not None for array in sticky_arrays):
            raise ValueError("all sticky history arrays must be provided together")

        data = _FullContactArrays()
        data.sort_keys = sort_keys
        data.sorted_keys = self._sort_keys_copy
        data.compact_sort = 1 if self._compact_shape_rank is not None else 0
        data.shape0 = shape0
        data.shape1 = shape1
        data.point0 = point0
        data.point1 = point1
        data.offset0 = offset0
        data.offset1 = offset1
        data.normal = normal
        data.margin0 = margin0
        data.margin1 = margin1
        data.tids = tids
        data.stiffness = (
            stiffness if has_props and stiffness is not None and stiffness.shape[0] > 0 else self._full_stiffness_buf
        )
        data.damping = damping if has_props and damping is not None and damping.shape[0] > 0 else self._full_damping_buf
        data.friction = (
            friction if has_props and friction is not None and friction.shape[0] > 0 else self._full_friction_buf
        )
        data.match_index = match_index if has_match else self._full_match_index_buf
        data.shape0_buf = self._full_shape0_buf
        data.shape1_buf = self._full_shape1_buf
        data.point0_buf = self._full_point0_buf
        data.point1_buf = self._full_point1_buf
        data.offset0_buf = self._full_offset0_buf
        data.offset1_buf = self._full_offset1_buf
        data.normal_buf = self._full_normal_buf
        data.margin0_buf = self._full_margin0_buf
        data.margin1_buf = self._full_margin1_buf
        data.tids_buf = self._full_tids_buf
        data.stiffness_buf = self._full_stiffness_buf
        data.damping_buf = self._full_damping_buf
        data.friction_buf = self._full_friction_buf
        data.match_index_buf = self._full_match_index_buf
        data.sticky_prev_point0 = sticky_prev_point0 if sticky_prev_point0 is not None else self._full_point0_buf
        data.sticky_prev_point1 = sticky_prev_point1 if sticky_prev_point1 is not None else self._full_point1_buf
        data.sticky_prev_offset0 = (
            sticky_prev_offset0 if sticky_prev_offset0 is not None else self._sticky_oct_offset_dummy
        )
        data.sticky_prev_offset1 = (
            sticky_prev_offset1 if sticky_prev_offset1 is not None else self._sticky_oct_offset_dummy
        )
        data.sticky_prev_normal = sticky_prev_normal if sticky_prev_normal is not None else self._full_normal_buf
        data.sticky_prev_recovered = (
            sticky_prev_recovered if sticky_prev_recovered is not None else self._sticky_recovered_dummy
        )
        data.recovery = recovery if recovery is not None else empty_mesh_recovery(sort_keys.device.alias)
        data.sticky_match_index = sticky_match_index if sticky_match_index is not None else self._full_match_index_buf
        data.sticky_witness_threshold_sq = float(sticky_witness_threshold_sq)
        data.has_shape_props = 1 if has_props else 0
        data.has_match_index = 1 if has_match else 0
        data.has_sticky_history = 1 if has_sticky_history else 0

        def gather(dim: int) -> None:
            if not source_is_buffer:
                wp.launch(_backup_full_kernel, dim=dim, inputs=[data, contact_count], device=device, record_tape=False)
            wp.launch(
                _gather_full_kernel,
                dim=dim,
                inputs=[data, self._sort_indices, contact_count],
                device=device,
                record_tape=False,
            )

        if self._launch_over_active(n, self._sort_indices.device):
            dispatch_active_prefix(contact_count, n, self._prefix_flags, gather)
        else:
            gather(n)

    def prepare_full_sort(
        self,
        sort_keys: wp.array,
        contact_count: wp.array,
        *,
        shape0: wp.array | None = None,
        shape1: wp.array | None = None,
        device: Devicelike = None,
    ) -> None:
        """Prepare the canonical permutation without gathering the full record."""
        self._sort_and_permute(sort_keys, contact_count, device=device)
        if self._pair_shape_index_bits:
            if shape0 is None or shape1 is None:
                raise ValueError("the pair sort requires both source shape columns")
            self._sort_pair_pass(_pair_keys_from_shapes_kernel, [shape0, shape1], contact_count, device)

    def _sort_pair_pass(self, kernel, shape_inputs, contact_count, device) -> None:
        bits = self._pair_shape_index_bits
        if not bits:
            return
        n = self._capacity
        wp.launch(
            kernel,
            dim=n,
            inputs=[*shape_inputs, contact_count, self._sort_indices, bits],
            outputs=[self._pair_keys],
            device=device,
            record_tape=False,
        )
        wp.utils.radix_sort_pairs(self._pair_keys, self._sort_indices, n, end_bit=2 * bits + 1)

    @property
    def sort_indices_view(self) -> wp.array:
        """Canonical-index to source-index permutation for the latest sort."""
        return self._sort_indices[: self._capacity]

    @property
    def full_buffer(self) -> _FullContactBuffer:
        """Unsorted contact record usable as a narrow-phase destination."""
        return self._full_buffer

    @property
    def pair_shape_index_bits(self) -> int:
        """Bits per shape index in the second-pass pair key, or 0 for a single packed-key pass."""
        return self._pair_shape_index_bits

    @property
    def sorted_keys_view(self) -> wp.array[wp.int64]:
        """View of sorted keys (first half of internal buffer).

        Valid only after :meth:`sort_simple` or :meth:`sort_full` returns.
        The array has ``capacity`` elements; active entries are
        ``sorted_keys_view[:contact_count]``.  With a second pair pass these
        are the sorted ``(shape_a, shape_b)`` pair keys.
        """
        if self._pair_shape_index_bits > 0:
            return self._pair_keys[: self._capacity]
        return self._sort_keys_copy[: self._capacity]

    @property
    def scratch_pos_world(self) -> wp.array:
        """Transient position scratch available to sequential pipeline stages.

        Sized ``capacity`` :class:`wp.vec3`.  :meth:`sort_full` overwrites this
        storage on every call, so it cannot hold state across frames;
        :class:`~newton._src.geometry.contact_match.ContactMatcher` keeps its
        previous-frame history in buffers it owns.

        .. note::
            Contents are only meaningful to the stage that wrote them, until
            the next :meth:`sort_full` call.  Coordinate any reuse with the
            pipeline's per-frame call order.
        """
        return self._full_point0_buf

    @property
    def scratch_normal(self) -> wp.array:
        """Transient normal scratch available to sequential pipeline stages.

        Sized ``capacity`` :class:`wp.vec3`.  Companion to
        :attr:`scratch_pos_world`; see that property for usage constraints.
        """
        return self._full_normal_buf

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _launch_over_active(self, capacity: int, device) -> bool:
        """Return whether kernels over the contacts launch over a size class of those in use.

        A captured graph can pick the class per step. Each choice costs a few conditional
        nodes, about as much as a kernel over two million idle threads.
        """
        return (
            capacity >= ACTIVE_DISPATCH_MIN_ITEMS
            and self._prefix_flags.shape[0] > 1
            and device.is_cuda
            and device.is_capturing
        )

    def _radix_sort(self, keys: wp.array, contact_count: wp.array, end_bit: int) -> None:
        """Sort ``keys`` with the permutation, over the active prefix where a graph is being captured."""
        n = self._capacity
        # Buffers are sized for the worst case; a captured graph can branch to the smallest
        # prefix that holds the contacts, which the keys' sentinel tail allows. Outside a
        # capture the branch would read its predicate back from the device.
        if (
            not self._pair_shape_index_bits
            and self._prefix_flags.shape[0] > 1
            and keys.device.is_cuda
            and keys.device.is_capturing
        ):
            radix_sort_active_prefix(keys, self._sort_indices, contact_count, self._prefix_flags, end_bit=end_bit)
        else:
            wp.utils.radix_sort_pairs(keys, self._sort_indices, n, end_bit=end_bit)

    def _sort_and_permute(self, sort_keys: wp.array, contact_count: wp.array, *, device: Devicelike = None) -> None:
        """Prepare keys (sentinel-fill unused slots), then radix-sort over the full buffer."""
        n = self._capacity
        if self._compact_shape_rank is not None:
            wp.launch(
                _prepare_compact_sort,
                dim=n,
                inputs=[
                    contact_count,
                    sort_keys,
                    self._compact_shape_rank,
                    self._compact_shape_pair_base,
                    self._compact_shape_world,
                    self._compact_world_count,
                    self._compact_rank_count,
                    1 if self._compact_world_major else 0,
                    self._compact_prefix_shape_count,
                    self._compact_suffix_shape_start,
                    self._compact_subkey_bits,
                    self._source_shape_index_bits,
                    self._source_subkey_bits,
                    self._compact_key_bits,
                    self._compact_sort_keys,
                    self._sort_indices,
                ],
                device=device,
            )
            self._radix_sort(self._compact_sort_keys, contact_count, self._compact_key_bits + 1)
        elif not self._pair_shape_index_bits and self._launch_over_active(n, sort_keys.device):

            def prepare_and_sort(dim: int) -> None:
                # The keys get their sentinel behind the contacts within the size class, which
                # is all a sort of that class reads.
                wp.launch(
                    _prepare_sort,
                    dim=dim,
                    inputs=[contact_count, sort_keys, self._sort_keys_copy, self._sort_indices],
                    device=device,
                )
                radix_sort_prefix(self._sort_keys_copy, self._sort_indices, dim, self._key_bit_count)

            dispatch_active_prefix(contact_count, n, self._prefix_flags, prepare_and_sort)
        else:
            wp.launch(
                _prepare_sort,
                dim=n,
                inputs=[contact_count, sort_keys, self._sort_keys_copy, self._sort_indices],
                device=device,
            )
            self._radix_sort(self._sort_keys_copy, contact_count, self._key_bit_count)
