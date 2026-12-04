# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Deterministic frame-to-frame contact matching on sorted shape-pair keys.

Current contacts claim the closest compatible prior contact within their shape
pair. Packed atomic minimum claims make the mapping injective and deterministic.
Sticky mode builds canonical contact geometry before the final deterministic
gather, avoiding separate replay history and copy passes.
"""

from __future__ import annotations

import weakref

import warp as wp

from ..core.reset import reset_world_selected
from ..core.types import Devicelike
from .active_prefix_sort import ACTIVE_DISPATCH_MIN_ITEMS, active_prefix_sort_levels, dispatch_active_prefix
from .contact_reduction_global import encode_oct
from .contact_sort import SORT_KEY_SENTINEL
from .sdf_planar_recovery import MeshRecoveryData, empty_mesh_recovery, pair_was_recovered
from .utils import WARP_DETERMINISM_OFF

# Collision kernels follow the ``deterministic`` argument of the collision pipeline, not Warp's deterministic
# option, which rejects some of them.
wp.set_module_options(WARP_DETERMINISM_OFF)

MATCH_NOT_FOUND = wp.constant(wp.int32(-1))
"""Sentinel: no matching key found in last frame's contacts."""

MATCH_BROKEN = wp.constant(wp.int32(-2))
"""Sentinel: key found but position or normal threshold exceeded."""

_GENERATION_SENTINEL = wp.constant(wp.int32(-1))
"""Impossible contact generation, equal to ``newton._src.sim.contacts.GENERATION_SENTINEL``."""


# ------------------------------------------------------------------
# Warp helpers
# ------------------------------------------------------------------


# Sentinel value for unclaimed slots in ``_prev_claim``.  Larger than
# any packed (flipped_dist << 32 | key_low32) any kernel will ever
# produce, so the first ``atomic_min`` always wins.
_CLAIM_SENTINEL = wp.constant(wp.int64(0x7FFFFFFFFFFFFFFF))


@wp.kernel(enable_backward=False)
def _accumulate_reset_world_mask_kernel(
    world_mask: wp.array[wp.bool],
    accumulated_world_mask: wp.array[wp.bool],
):
    world = wp.tid()
    if world_mask[world]:
        accumulated_world_mask[world] = True


@wp.func
def _lower_bound_int64(
    lower: int,
    upper: int,
    target: wp.int64,
    keys: wp.array[wp.int64],
) -> int:
    """First index in ``keys[lower:upper]`` whose value is >= *target*.

    Returns ``upper`` if no such index exists.
    """
    left = lower
    right = upper
    while left < right:
        mid = left + (right - left) // 2
        if keys[mid] < target:
            left = mid + 1
        else:
            right = mid
    return left


@wp.func_native("""
uint32_t i = reinterpret_cast<uint32_t&>(f);
uint32_t mask = (uint32_t)(-(int)(i >> 31)) | 0x80000000u;
return i ^ mask;
""")
def _float_flip(f: float) -> wp.uint32:
    """Reinterpret a 32-bit float as a sortable ``uint32`` (Stereopsis trick).

    For non-negative floats this is a strictly monotone encoding, so
    comparing the resulting ``uint32`` orders the original floats
    correctly.  We only ever feed non-negative ``dist_sq`` values into
    it, so the negative branch is unused here but kept generic.
    """
    ...


@wp.func
def _pack_claim(dist_sq: float, sorted_row: wp.int64) -> wp.int64:
    """Pack distance and a unique sorted row index for ``atomic_min``.

    High 32 bits: ``float_flip(dist_sq)`` — ascending by distance.
    Low 32 bits store the canonical row for split pair keys, or the
    packed sub-key for single-pass keys. Packed collisions are resolved
    by comparing fresh contact geometry before transferring history.
    """
    flipped = wp.int64(_float_flip(dist_sq))
    return (flipped << wp.int64(32)) | (sorted_row & wp.int64(0xFFFFFFFF))


# ------------------------------------------------------------------
# Match kernel
# ------------------------------------------------------------------


@wp.struct
class _MatchData:
    """Bundled arrays for the contact match kernel."""

    # Previous frame (sorted); all previous-frame arrays are matcher-owned.
    # ``prev_pos_world`` holds the world-space *midpoint* between shape 0's and
    # shape 1's contact points, saved by the previous frame's save kernel.
    prev_keys: wp.array[wp.int64]
    prev_pos_world: wp.array[wp.vec3]
    prev_point0: wp.array[wp.vec3]
    prev_point1: wp.array[wp.vec3]
    # Sticky mode: each witness's world-oriented offset from its body's origin, and the
    # world-space separation of the two witnesses.
    prev_offset_world0: wp.array[wp.vec3]
    prev_offset_world1: wp.array[wp.vec3]
    prev_separation: wp.array[wp.vec3]
    prev_normal: wp.array[wp.vec3]
    prev_count: wp.array[wp.int32]
    # ``[buffer id, contact generation]`` of the previous frame.
    prev_frame: wp.array[wp.int32]
    reset_world_mask: wp.array[wp.bool]
    shape_world: wp.array[wp.int32]
    world_count: int

    # Current frame (canonical in CollisionPipeline; arbitrary for direct callers).
    new_keys: wp.array[wp.int64]
    new_point0: wp.array[wp.vec3]
    new_point1: wp.array[wp.vec3]
    new_shape0: wp.array[wp.int32]
    new_shape1: wp.array[wp.int32]
    new_normal: wp.array[wp.vec3]
    new_margin0: wp.array[wp.float32]
    new_margin1: wp.array[wp.float32]
    new_count: wp.array[wp.int32]
    canonical_to_source: wp.array[wp.int32]
    use_permutation: int
    sticky: int

    # Body transforms for world-space conversion
    body_q: wp.array[wp.transform]
    shape_body: wp.array[wp.int32]

    # Per-prev claim word, packed (float_flip(dist_sq) << 32 | key_low32),
    # where key_low32 is the low 32 bits of the racing new contact's sort
    # key (deterministic per contact, invariant under non-deterministic
    # narrow-phase slot assignment -- see ``_pack_claim``).
    # Initialised to _CLAIM_SENTINEL each frame; race with atomic_min.
    prev_claim: wp.array[wp.int64]

    # Per-new candidate prev index (final value resolved in pass 2).
    match_index: wp.array[wp.int32]
    # Id of the buffer being written, and the generation of that buffer that
    # ``match_index`` refers to (single element).
    buffer_id: int
    match_generation: wp.array[wp.int32]

    # Thresholds and packed-key layout
    pos_threshold_sq: float
    normal_dot_threshold: float
    pair_sub_key_mask: wp.int64
    pair_key_stride: wp.int64


@wp.func
def _witness_offset_world(data: _MatchData, shape: int, point: wp.vec3) -> wp.vec3:
    """World-oriented offset of body-frame witness ``point`` from its body's origin."""
    body = data.shape_body[shape]
    if body == -1:
        return point
    return wp.quat_rotate(wp.transform_get_rotation(data.body_q[body]), point)


@wp.func
def _match_distance_sq(
    data: _MatchData,
    old: int,
    p0w: wp.vec3,
    p1w: wp.vec3,
    p0: wp.vec3,
    p1: wp.vec3,
    offset0: wp.vec3,
    offset1: wp.vec3,
):
    """Squared drift [m^2] of a current contact from previous contact ``old``.

    Sticky matching accepts either of two motions of a contact that stays the
    same. The contact stays put on both bodies: the previous body-local
    witnesses move with their bodies, and the larger drift of the two counts.
    Compression moves the witnesses apart along the normal but keeps each on
    its own surface, so it does not age a match; a witness that jumps to
    another feature of its body, such as the opposite face of a thin plate,
    does. Rigid transforms preserve distance, so each witness is compared in
    its body's frame, ``p0`` and ``p1``, free of world-space rounding far from
    the origin. Or the whole contact travels with one body's translation, like
    the contact of a rolling wheel, which stays below the axle while it moves
    around the wheel: that body's world-oriented witness offset, ``offset0`` or
    ``offset1``, and the world separation of the two witnesses both stay, and
    the smaller drift of the two bodies counts. Other modes compare world-space
    midpoints.
    """
    if data.sticky == 0:
        diff = wp.float32(0.5) * (p0w + p1w) - data.prev_pos_world[old]
        return wp.dot(diff, diff)
    on_bodies = wp.max(wp.length_sq(p0 - data.prev_point0[old]), wp.length_sq(p1 - data.prev_point1[old]))
    separation = wp.length_sq(p1w - p0w - data.prev_separation[old])
    travelling = wp.max(
        separation,
        wp.min(
            wp.length_sq(offset0 - data.prev_offset_world0[old]), wp.length_sq(offset1 - data.prev_offset_world1[old])
        ),
    )
    return wp.min(on_bodies, travelling)


@wp.kernel(enable_backward=False)
def _match_contacts_kernel(data: _MatchData):
    """Pass 1: pick each new contact's closest prev candidate and stake
    a packed claim on it via ``wp.atomic_min``.
    """
    tid = wp.tid()
    if tid == 0:
        # Previous-frame indices name rows of this buffer only if it wrote that frame.
        if data.prev_frame[0] == data.buffer_id:
            data.match_generation[0] = data.prev_frame[1]
        else:
            data.match_generation[0] = _GENERATION_SENTINEL
    n_new = data.new_count[0]
    if tid >= n_new:
        data.match_index[tid] = MATCH_NOT_FOUND
        return

    # Clamp against the prev_keys capacity. ``_save_sorted_state_kernel``
    # already clamps before writing, but the read-side clamp is cheap
    # defense in depth in case a future caller pre-populates
    # ``prev_count`` outside that save path.
    n_old = data.prev_count[0]
    cap_old = data.prev_keys.shape[0]
    if n_old > cap_old:
        n_old = cap_old
    if n_old == 0:
        data.match_index[tid] = MATCH_NOT_FOUND
        return

    source = tid
    if data.use_permutation != 0:
        source = data.canonical_to_source[tid]
    shape0 = data.new_shape0[source]
    shape1 = data.new_shape1[source]
    if reset_world_selected(data.shape_world[shape0], data.reset_world_mask, data.world_count) or reset_world_selected(
        data.shape_world[shape1], data.reset_world_mask, data.world_count
    ):
        data.match_index[tid] = MATCH_NOT_FOUND
        return

    target_key = data.new_keys[source]
    if data.pair_key_stride == wp.int64(1):
        target_key = data.new_keys[tid]

    # World-space witnesses of the new contact; see _match_distance_sq.
    p0 = data.new_point0[source]
    bid0 = data.shape_body[data.new_shape0[source]]
    if bid0 == -1:
        p0w = p0
    else:
        p0w = wp.transform_point(data.body_q[bid0], p0)

    p1 = data.new_point1[source]
    bid1 = data.shape_body[data.new_shape1[source]]
    if bid1 == -1:
        p1w = p1
    else:
        p1w = wp.transform_point(data.body_q[bid1], p1)

    new_n = data.new_normal[source]
    fresh_gap = wp.dot(p1w - p0w, new_n) - (data.new_margin0[source] + data.new_margin1[source])
    # Separation within the match tolerance keeps the contact, like planar drift:
    # a resting contact that jitters open by microns must keep its friction anchor.
    if data.sticky != 0 and fresh_gap > wp.float32(0.0) and fresh_gap * fresh_gap > data.pos_threshold_sq:
        data.match_index[tid] = MATCH_BROKEN
        return

    # Binary search the [range_lo, range_hi) interval of prev contacts
    # sharing the same (shape_a, shape_b) pair.  We ignore sort_sub_key
    # because for multi-contact manifolds (e.g. box-box face-face) the
    # sub-key assignment is not stable across frames; matching by the
    # exact key would spuriously break stable contacts.  Pair counts are
    # small (<= a few manifold points), so a linear scan inside the
    # range is cheap.
    pair_prefix = target_key & ~data.pair_sub_key_mask
    pair_end = pair_prefix + data.pair_key_stride
    range_lo = _lower_bound_int64(0, n_old, pair_prefix, data.prev_keys)
    range_hi = _lower_bound_int64(range_lo, n_old, pair_end, data.prev_keys)

    if range_lo >= range_hi:
        data.match_index[tid] = MATCH_NOT_FOUND
        return

    # Closest-point match within the pair range, gated by normal dot.
    best_idx = int(-1)
    best_dist_sq = float(data.pos_threshold_sq)
    offset0 = p0w
    offset1 = p1w
    if data.sticky != 0:
        offset0 = _witness_offset_world(data, data.new_shape0[source], p0)
        offset1 = _witness_offset_world(data, data.new_shape1[source], p1)
    for old_idx in range(range_lo, range_hi):
        dist_sq = _match_distance_sq(data, old_idx, p0w, p1w, p0, p1, offset0, offset1)
        if dist_sq <= best_dist_sq:
            old_n = data.prev_normal[old_idx]
            ndot = wp.dot(new_n, old_n)
            if ndot >= data.normal_dot_threshold:
                best_dist_sq = dist_sq
                best_idx = old_idx

    if best_idx >= 0:
        data.match_index[tid] = wp.int32(best_idx)
        # Race for ownership of prev[best_idx] with a single atomic_min.
        # Matching runs after sorting: row IDs follow sub-key order within
        # each pair and remain unique even when fingerprints collide.
        claim_key = target_key
        if data.pair_key_stride == wp.int64(1):
            claim_key = wp.int64(tid)
        wp.atomic_min(data.prev_claim, best_idx, _pack_claim(best_dist_sq, claim_key))
    else:
        # Pair range exists but no contact within thresholds.
        data.match_index[tid] = MATCH_BROKEN


@wp.kernel(enable_backward=False)
def _clear_prev_claim_kernel(
    prev_claim: wp.array[wp.int64],
    prev_count: wp.array[wp.int32],
):
    """Reset only the active prefix of the claim buffer to ``_CLAIM_SENTINEL``.

    Launched with ``capacity`` threads so the per-frame launch fits a
    static CUDA graph, but each thread guards on ``prev_count[0]`` so we
    only touch the (typically much smaller) range of slots that ``match``
    will actually race on.  Slots beyond ``prev_count`` are never read
    by either kernel, so leaving them stale is safe.
    """
    i = wp.tid()
    # Clamp to the prev_claim capacity in case ``prev_count`` was
    # populated from an overflowed frame -- the launch dim already
    # bounds ``i`` to capacity, but the explicit clamp makes the
    # bound-safety property local to the kernel.
    n_old = prev_count[0]
    cap = prev_claim.shape[0]
    if n_old > cap:
        n_old = cap
    if i < n_old:
        prev_claim[i] = _CLAIM_SENTINEL


@wp.kernel(enable_backward=False)
def _resolve_claims_kernel(
    match_index: wp.array[wp.int32],
    sort_keys: wp.array[wp.int64],
    pair_key_stride: wp.int64,
    prev_claim: wp.array[wp.int64],
    prev_was_matched: wp.array[wp.int32],
    new_count: wp.array[wp.int32],
    canonical_to_source: wp.array[wp.int32],
    use_permutation: int,
    has_report: int,
):
    """Pass 2: keep winners, demote losers to :data:`MATCH_BROKEN`.

    The low 32 bits of ``prev_claim[cand]`` identify the winning
    contact by its sorted row index; everyone else
    who staked a claim on the same ``cand`` becomes :data:`MATCH_BROKEN`
    (no second-closest fallback).
    """
    tid = wp.tid()
    # Clamp against ``match_index`` capacity so an overflowed
    # ``new_count`` doesn't let threads in [capacity, new_count) read
    # past the end of the match_index / sort_keys buffers.
    n_new = new_count[0]
    cap = match_index.shape[0]
    if n_new > cap:
        n_new = cap
    if tid >= n_new:
        return

    cand = match_index[tid]
    if cand < wp.int32(0):
        return  # already MATCH_NOT_FOUND or MATCH_BROKEN

    winner_key_low = prev_claim[cand] & wp.int64(0xFFFFFFFF)
    my_key_low = wp.int64(tid)
    if pair_key_stride != wp.int64(1):
        source = tid
        if use_permutation != 0:
            source = canonical_to_source[tid]
        my_key_low = sort_keys[source] & wp.int64(0xFFFFFFFF)
    if winner_key_low == my_key_low:
        if has_report != 0:
            prev_was_matched[cand] = wp.int32(1)
    else:
        match_index[tid] = MATCH_BROKEN


@wp.kernel(enable_backward=False)
def _build_match_claim_lists_kernel(data: _MatchData, next_claim: wp.array[int], claim_head: wp.array[int]):
    """Group current owners by predecessor without depending on insertion order."""
    k = wp.tid()
    if k < wp.min(data.new_count[0], next_claim.shape[0]):
        old = data.match_index[k]
        if old >= 0:
            next_claim[k] = wp.atomic_exch(claim_head, old, k)


@wp.func
def _contact_claim_source(data: _MatchData, k: int):
    result = k
    if data.use_permutation != 0:
        result = data.canonical_to_source[k]
    return result


@wp.func
def _contact_claim_priority(data: _MatchData, k: int, old: int):
    source = _contact_claim_source(data, k)
    p0 = data.new_point0[source]
    p1 = data.new_point1[source]
    p0w = p0
    p1w = p1
    offset0 = p0
    offset1 = p1
    b0 = data.shape_body[data.new_shape0[source]]
    b1 = data.shape_body[data.new_shape1[source]]
    if b0 >= 0:
        p0w = wp.transform_point(data.body_q[b0], p0)
    if b1 >= 0:
        p1w = wp.transform_point(data.body_q[b1], p1)
    if data.sticky != 0:
        offset0 = _witness_offset_world(data, data.new_shape0[source], p0)
        offset1 = _witness_offset_world(data, data.new_shape1[source], p1)
    return _pack_claim(_match_distance_sq(data, old, p0w, p1w, p0, p1, offset0, offset1), data.new_keys[source])


@wp.func
def _contact_geometry_precedes(data: _MatchData, a: int, b: int):
    """Compare complete source geometry without using unsorted allocation order."""
    sa = _contact_claim_source(data, a)
    sb = _contact_claim_source(data, b)
    ordering = int(0)
    for group in range(3):
        va = data.new_point0[sa]
        vb = data.new_point0[sb]
        if group == 1:
            va = data.new_point1[sa]
            vb = data.new_point1[sb]
        elif group == 2:
            va = data.new_normal[sa]
            vb = data.new_normal[sb]
        for axis in range(3):
            if ordering == 0:
                if va[axis] < vb[axis]:
                    ordering = -1
                elif va[axis] > vb[axis]:
                    ordering = 1
    if ordering == 0:
        if data.new_margin0[sa] < data.new_margin0[sb]:
            ordering = -1
        elif data.new_margin0[sa] > data.new_margin0[sb]:
            ordering = 1
    if ordering == 0:
        if data.new_margin1[sa] < data.new_margin1[sb]:
            ordering = -1
        elif data.new_margin1[sa] > data.new_margin1[sb]:
            ordering = 1
    return ordering < 0 or (ordering == 0 and a < b)


@wp.kernel(enable_backward=False)
def _resolve_duplicate_claims_kernel(data: _MatchData, next_claim: wp.array[int], claim_head: wp.array[int]):
    """Keep the deterministic best owner, visiting only claims on that predecessor."""
    k = wp.tid()
    if k < wp.min(data.new_count[0], next_claim.shape[0]):
        old = data.match_index[k]
        if old >= 0:
            other = claim_head[old]
            if other == k and next_claim[k] < 0:
                return
            priority = _contact_claim_priority(data, k, old)
            winner = wp.bool(True)
            while other >= 0:
                if other != k:
                    other_priority = _contact_claim_priority(data, other, old)
                    if other_priority < priority or (
                        other_priority == priority and _contact_geometry_precedes(data, other, k)
                    ):
                        winner = False
                other = next_claim[other]
            if not winner:
                data.match_index[k] = MATCH_BROKEN


# ------------------------------------------------------------------
# Save sorted state kernel
# ------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def _larger_count_kernel(first: wp.array[wp.int32], second: wp.array[wp.int32], larger: wp.array[wp.int32]):
    larger[0] = wp.max(first[0], second[0])


@wp.struct
class _SaveStateData:
    """Arrays used to retain matching keys, midpoints, and normals."""

    src_keys: wp.array[wp.int64]
    src_point0: wp.array[wp.vec3]
    src_point1: wp.array[wp.vec3]
    src_offset0: wp.array[wp.vec3]
    src_offset1: wp.array[wp.vec3]
    src_shape0: wp.array[wp.int32]
    src_shape1: wp.array[wp.int32]
    src_normal: wp.array[wp.vec3]
    src_count: wp.array[wp.int32]
    src_generation: wp.array[wp.int32]
    recovery: MeshRecoveryData
    buffer_id: int

    body_q: wp.array[wp.transform]
    shape_body: wp.array[wp.int32]

    dst_keys: wp.array[wp.int64]
    dst_pos_world: wp.array[wp.vec3]  # world-space midpoint of point0 and point1
    dst_normal: wp.array[wp.vec3]
    dst_point0: wp.array[wp.vec3]
    dst_point1: wp.array[wp.vec3]
    dst_offset_world0: wp.array[wp.vec3]
    dst_offset_world1: wp.array[wp.vec3]
    dst_separation: wp.array[wp.vec3]
    dst_offset0: wp.array[wp.vec2]
    dst_offset1: wp.array[wp.vec2]
    save_sticky: int
    dst_recovered: wp.array[wp.bool]
    dst_count: wp.array[wp.int32]
    dst_frame: wp.array[wp.int32]
    dst_claim: wp.array[wp.int64]
    dst_prev_was_matched: wp.array[wp.int32]
    has_report: int


@wp.kernel(enable_backward=False)
def _save_sorted_state_kernel(data: _SaveStateData, reset_world_mask: wp.array[wp.bool]):
    """Copy sorted contacts into the previous-frame buffers for next-frame matching.

    The persisted ``dst_pos_world`` is the world-space *midpoint* of the two
    contact points, so the next frame's match kernel compares a shape-symmetric
    quantity.

    ``dst_count`` is clamped against the destination buffer capacity. On
    narrow-phase overflow ``src_count[0]`` exceeds ``dst_keys.shape[0]``
    and the per-thread write below only fills ``[0, capacity)``; saving
    the raw inflated count would leave the ``[capacity, src_count)`` tail
    appearing valid to next frame's matcher (it'd binary-search into
    stale/garbage prev_keys and return bogus matches, which feed bogus
    warm-start impulses into the solver and make resting bodies kick
    spontaneously).
    """
    i = wp.tid()
    # Matching and reporting have already consumed the mask; saving does not read it.
    if i < reset_world_mask.shape[0]:
        reset_world_mask[i] = False
    if i == 0:
        saved = data.src_count[0]
        cap = data.dst_keys.shape[0]
        if saved > cap:
            saved = cap
        data.dst_count[0] = saved
        data.dst_frame[0] = data.buffer_id
        data.dst_frame[1] = data.src_generation[0]
    if i < wp.min(data.src_count[0], data.dst_keys.shape[0]):
        data.dst_keys[i] = data.src_keys[i]
        data.dst_claim[i] = _CLAIM_SENTINEL
        if data.has_report != 0:
            data.dst_prev_was_matched[i] = wp.int32(0)

        p0 = data.src_point0[i]
        bid0 = data.shape_body[data.src_shape0[i]]
        offset0 = p0
        p0w = p0
        if bid0 != -1:
            pose0 = data.body_q[bid0]
            offset0 = wp.quat_rotate(wp.transform_get_rotation(pose0), p0)
            p0w = wp.transform_get_translation(pose0) + offset0

        p1 = data.src_point1[i]
        bid1 = data.shape_body[data.src_shape1[i]]
        offset1 = p1
        p1w = p1
        if bid1 != -1:
            pose1 = data.body_q[bid1]
            offset1 = wp.quat_rotate(wp.transform_get_rotation(pose1), p1)
            p1w = wp.transform_get_translation(pose1) + offset1

        data.dst_pos_world[i] = 0.5 * (p0w + p1w)
        data.dst_normal[i] = data.src_normal[i]
        if data.save_sticky != 0:
            data.dst_point0[i] = p0
            data.dst_point1[i] = p1
            # Keep the lever arms before adding the (possibly large) world origin.
            data.dst_offset_world0[i] = offset0
            data.dst_offset_world1[i] = offset1
            data.dst_separation[i] = p1w - p0w
            data.dst_offset0[i] = encode_oct(data.src_offset0[i])
            data.dst_offset1[i] = encode_oct(data.src_offset1[i])
            data.dst_recovered[i] = pair_was_recovered(data.recovery, wp.vec2i(data.src_shape0[i], data.src_shape1[i]))


# ------------------------------------------------------------------
# Contact report kernels
# ------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def _collect_contact_report_kernel(
    match_index: wp.array[wp.int32],
    contact_count: wp.array[wp.int32],
    new_indices: wp.array[wp.int32],
    new_count: wp.array[wp.int32],
):
    """Collect indices of new or broken contacts (match_index < 0) after sorting."""
    i = wp.tid()
    # Clamp against the match_index capacity so an overflowed count
    # doesn't let threads read past the end of match_index.
    n_active = contact_count[0]
    cap = match_index.shape[0]
    if n_active > cap:
        n_active = cap
    if i >= n_active:
        return
    if match_index[i] < wp.int32(0):
        slot = wp.atomic_add(new_count, 0, wp.int32(1))
        new_indices[slot] = wp.int32(i)


@wp.kernel(enable_backward=False)
def _collect_broken_contacts_kernel(
    prev_was_matched: wp.array[wp.int32],
    prev_keys: wp.array[wp.int64],
    prev_count: wp.array[wp.int32],
    shape_index_bits: int,
    sub_key_bits: int,
    shape_world: wp.array[wp.int32],
    reset_world_mask: wp.array[wp.bool],
    world_count: int,
    broken_indices: wp.array[wp.int32],
    broken_count: wp.array[wp.int32],
):
    """Collect new and broken contact indices after matching and sorting."""
    i = wp.tid()
    n_old = prev_count[0]
    capacity = prev_was_matched.shape[0]
    if n_old > capacity:
        n_old = capacity
    if i >= n_old:
        return

    key = prev_keys[i]
    shape_mask = (wp.int64(1) << wp.int64(shape_index_bits)) - wp.int64(1)
    shape0 = wp.int32((key >> wp.int64(sub_key_bits + shape_index_bits)) & shape_mask)
    shape1 = wp.int32((key >> wp.int64(sub_key_bits)) & shape_mask)
    reset_selected = reset_world_selected(shape_world[shape0], reset_world_mask, world_count) or reset_world_selected(
        shape_world[shape1], reset_world_mask, world_count
    )
    if not reset_selected and prev_was_matched[i] == wp.int32(0):
        broken_slot = wp.atomic_add(broken_count, 0, wp.int32(1))
        broken_indices[broken_slot] = wp.int32(i)


# ------------------------------------------------------------------
# ContactMatcher class
# ------------------------------------------------------------------


class ContactMatcher:
    """Match canonical contacts against retained keys, midpoints, and normals.

    Args:
        capacity: Maximum contact count.
        shape_world: Per-shape world ids, with ``-1`` for global shapes.
        world_count: Number of local worlds.
        shape_index_bits: Number of sort-key bits reserved for each shape index.
        sub_key_bits: Number of low sort-key bits reserved for each contact sub-key.
        pos_threshold: Maximum midpoint drift [m] for a match. Sticky matching
            measures the larger drift of the two body-local witnesses, transported
            with their bodies; other modes use 3-D world-space midpoint distance.
        normal_dot_threshold: Minimum normal dot product for a match.
        contact_report: Whether to retain matched flags for reports.
        sticky: Whether to retain canonical sticky geometry history.
        device: Device on which to allocate state.
    """

    def __init__(
        self,
        capacity: int,
        *,
        shape_world: wp.array[wp.int32],
        world_count: int,
        shape_index_bits: int = 20,
        sub_key_bits: int = 23,
        pos_threshold: float = 0.0005,
        normal_dot_threshold: float = 0.995,
        contact_report: bool = False,
        sticky: bool = False,
        device: Devicelike = None,
    ):
        with wp.ScopedDevice(device):
            self._capacity = capacity
            self._pos_threshold_sq = pos_threshold * pos_threshold
            self._normal_dot_threshold = normal_dot_threshold
            self._prev_pos_world = wp.zeros(capacity, dtype=wp.vec3)
            self._prev_normal = wp.zeros(capacity, dtype=wp.vec3)
            self._shape_world = shape_world
            self._world_count = int(world_count)
            self._shape_index_bits = int(shape_index_bits)
            self._sub_key_bits = int(sub_key_bits)
            self._pair_sub_key_mask = wp.int64((1 << sub_key_bits) - 1)
            self._pair_key_stride = wp.int64(1 << sub_key_bits)
            self._reset_world_mask = wp.zeros(self._world_count + 1, dtype=wp.bool)

            # Sorted keys must survive across frames
            # (_sort_keys_copy is overwritten by _prepare_sort each frame).
            # Init with the sort-key sentinel so a debugger dump of the buffer
            # before the first save_sorted_state does not look like valid keys
            # for shape_a=0, shape_b=0, sub_key=0.
            self._prev_sorted_keys = wp.full(capacity, SORT_KEY_SENTINEL, dtype=wp.int64)
            self._prev_count = wp.zeros(1, dtype=wp.int32)
            # ``[buffer id, contact generation]`` of the saved frame; buffer id 0 is no buffer.
            self._prev_frame = wp.zeros(2, dtype=wp.int32)
            self._buffer_ids: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
            self._last_buffer_id = 0

            # Per-prev claim word for the atomic_min race that keeps the
            # new→prev mapping injective (see module docstring).  Reset
            # to _CLAIM_SENTINEL each frame; the low 32 bits of the
            # surviving value identify the winning new contact by the low
            # 32 bits of its sort key (deterministic, invariant under
            # non-deterministic narrow-phase slot assignment -- see
            # ``_pack_claim``).
            self._prev_claim = wp.empty(capacity, dtype=wp.int64)
            self._match_next_claim = wp.empty(capacity, dtype=wp.int32)
            self._match_claim_head = wp.zeros(capacity, dtype=wp.int32)
            # Size-class dispatch of the kernels over the contacts, see ``_launch_over_active``.
            self._prefix_flags = wp.zeros(active_prefix_sort_levels(capacity), dtype=wp.int32)
            self._dispatch_count = wp.zeros(1, dtype=wp.int32)
            self._oct_offset_dummy = wp.zeros(1, dtype=wp.vec2)

            # Contact report (optional).
            self._has_report = contact_report
            if contact_report:
                self._prev_was_matched = wp.zeros(capacity, dtype=wp.int32)
            else:
                # Dummy single-element array so the Warp struct is always valid.
                self._prev_was_matched = wp.zeros(1, dtype=wp.int32)

            # Sticky mode preserves body-frame points and oct-encoded offset directions
            # consumed after sorting. Shape indices, margins, and per-shape
            # properties are key-derived or constant for a matched contact.
            self._sticky = sticky
            if sticky:
                self._prev_point0 = wp.zeros(capacity, dtype=wp.vec3)
                self._prev_point1 = wp.zeros(capacity, dtype=wp.vec3)
                self._prev_offset_world0 = wp.zeros(capacity, dtype=wp.vec3)
                self._prev_offset_world1 = wp.zeros(capacity, dtype=wp.vec3)
                self._prev_separation = wp.zeros(capacity, dtype=wp.vec3)
                self._prev_offset0 = wp.zeros(capacity, dtype=wp.vec2)
                self._prev_offset1 = wp.zeros(capacity, dtype=wp.vec2)
                self._prev_recovered = wp.zeros(capacity, dtype=wp.bool)
            else:
                self._prev_point0 = None
                self._prev_point1 = None
                self._prev_offset_world0 = None
                self._prev_offset_world1 = None
                self._prev_separation = None
                self._prev_offset0 = None
                self._prev_offset1 = None
                self._prev_recovered = wp.zeros(0, dtype=wp.bool)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def has_report(self) -> bool:
        """Whether the contact report buffers are allocated."""
        return self._has_report

    @property
    def is_sticky(self) -> bool:
        """Whether sticky-mode history buffers are allocated."""
        return self._sticky

    @property
    def pos_threshold_sq(self) -> float:
        """Squared match distance threshold [m^2], also the sticky witness drift bound."""
        return self._pos_threshold_sq

    @property
    def prev_contact_count(self) -> wp.array[wp.int32]:
        """Device-side previous frame contact count (single-element int32)."""
        return self._prev_count

    def reset(self, world_mask: wp.array[wp.bool] | None = None) -> None:
        """Clear all or reset-selected cross-frame contact history.

        Use this after any discontinuity that invalidates the previous
        frame's contacts (RL episode reset, teleported bodies, scene
        reload). Masked selections accumulate until the next match consumes
        them.

        Args:
            world_mask: Optional one-dimensional Warp boolean mask on the
                matcher device with shape ``(world_count + 1,)``. The final
                entry selects global entities. If ``None``, clear all
                previous-frame history immediately.
        """
        if world_mask is None:
            self._prev_count.zero_()
            self._prev_frame.zero_()
            self._reset_world_mask.zero_()
            return

        wp.launch(
            _accumulate_reset_world_mask_kernel,
            dim=world_mask.shape[0],
            inputs=[world_mask, self._reset_world_mask],
            device=self._reset_world_mask.device,
        )

    def buffer_id(self, contacts: object) -> int:
        """Return the positive id this matcher uses for a contact buffer.

        Ids are never reused, so a replaced buffer cannot alias the saved frame.
        """
        buffer_id = self._buffer_ids.get(contacts)
        if buffer_id is None:
            self._last_buffer_id += 1
            buffer_id = self._last_buffer_id
            self._buffer_ids[contacts] = buffer_id
        return buffer_id

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def match(
        self,
        sort_keys: wp.array[wp.int64],
        contact_count: wp.array[wp.int32],
        point0: wp.array[wp.vec3],
        point1: wp.array[wp.vec3],
        shape0: wp.array[wp.int32],
        shape1: wp.array[wp.int32],
        normal: wp.array[wp.vec3],
        margin0: wp.array[wp.float32],
        margin1: wp.array[wp.float32],
        body_q: wp.array[wp.transform],
        shape_body: wp.array[wp.int32],
        match_index_out: wp.array[wp.int32],
        *,
        buffer_id: int,
        match_generation_out: wp.array[wp.int32],
        canonical_to_source: wp.array[wp.int32] | None = None,
        device: Devicelike = None,
    ) -> None:
        """Match current contacts against the previous sorted contacts.

        :class:`CollisionPipeline` calls this after deterministic sorting so
        current and previous pair searches are warp-coherent.

        Distance is measured between world-space contact midpoints
        (``0.5 * (world(point0) + world(point1))``) so the metric is symmetric
        in shape 0 / shape 1. Sticky matching instead transforms the previous
        body-local witnesses with the current poses and measures each witness's
        drift on its own body, so shared body motion and normal compression keep
        history while a jump to another feature expires it. Normal validity is
        handled separately by the fresh margin-aware gap.

        Args:
            sort_keys: Current-frame int64 sort keys.
            contact_count: Single-element int array with active contact count.
            point0: Sorted body-frame contact points on shape 0 (current frame).
            point1: Sorted body-frame contact points on shape 1 (current frame).
            shape0: Sorted shape indices for shape 0 (current frame).
            shape1: Sorted shape indices for shape 1 (current frame).
            normal: Sorted contact normals (current frame).
            body_q: Body transforms for the current frame.
            shape_body: Shape-to-body index map.
            match_index_out: Output int32 array to receive match results.
                Written directly (no intermediate copy).
            buffer_id: :meth:`buffer_id` of the buffer being written.
            match_generation_out: Single-element int32 array receiving the
                contact generation of this buffer that ``match_index_out``
                refers to, or ``-1`` when the previous frame was saved from
                another buffer or never saved.
            device: Device to launch on.
        """
        data = _MatchData()
        data.prev_keys = self._prev_sorted_keys
        data.prev_pos_world = self._prev_pos_world
        data.prev_point0 = self._prev_point0 if self._sticky else self._prev_pos_world
        data.prev_point1 = self._prev_point1 if self._sticky else self._prev_pos_world
        data.prev_offset_world0 = self._prev_offset_world0 if self._sticky else self._prev_pos_world
        data.prev_offset_world1 = self._prev_offset_world1 if self._sticky else self._prev_pos_world
        data.prev_separation = self._prev_separation if self._sticky else self._prev_pos_world
        data.prev_normal = self._prev_normal
        data.prev_count = self._prev_count
        data.prev_frame = self._prev_frame
        data.reset_world_mask = self._reset_world_mask
        data.shape_world = self._shape_world
        data.world_count = self._world_count
        data.new_keys = sort_keys
        data.new_point0 = point0
        data.new_point1 = point1
        data.new_shape0 = shape0
        data.new_shape1 = shape1
        data.new_normal = normal
        data.new_margin0 = margin0
        data.new_margin1 = margin1
        data.new_count = contact_count
        data.canonical_to_source = canonical_to_source if canonical_to_source is not None else match_index_out
        data.use_permutation = 1 if canonical_to_source is not None else 0
        data.sticky = 1 if self._sticky else 0
        data.body_q = body_q
        data.shape_body = shape_body
        data.match_index = match_index_out
        data.buffer_id = int(buffer_id)
        data.match_generation = match_generation_out
        data.prev_claim = self._prev_claim
        data.pos_threshold_sq = self._pos_threshold_sq
        data.normal_dot_threshold = self._normal_dot_threshold
        data.pair_sub_key_mask = self._pair_sub_key_mask
        data.pair_key_stride = self._pair_key_stride

        def match(dim: int) -> None:
            wp.launch(_match_contacts_kernel, dim=dim, inputs=[data], device=device)
            wp.launch(
                _resolve_claims_kernel,
                dim=dim,
                inputs=[
                    match_index_out,
                    sort_keys,
                    self._pair_key_stride,
                    self._prev_claim,
                    self._prev_was_matched,
                    contact_count,
                    canonical_to_source if canonical_to_source is not None else match_index_out,
                    1 if canonical_to_source is not None else 0,
                    1 if self._has_report else 0,
                ],
                device=device,
            )

            if self._pair_key_stride != 1:
                # Fingerprints can collide after contact reduction. Repair duplicate
                # ownership before any sticky geometry or solver history is transferred.
                head = self._match_claim_head if dim == self._capacity else self._match_claim_head[:dim]
                head.fill_(wp.int32(-1))
                wp.launch(
                    _build_match_claim_lists_kernel,
                    dim=dim,
                    inputs=[data, self._match_next_claim, self._match_claim_head],
                    device=device,
                )
                wp.launch(
                    _resolve_duplicate_claims_kernel,
                    dim=dim,
                    inputs=[data, self._match_next_claim, self._match_claim_head],
                    device=device,
                )

        if self._launch_over_active():
            # The size class covers the previous contacts too: their match indices return to
            # MATCH_NOT_FOUND, so the tail of ``match_index_out`` reads as after a full launch.
            wp.launch(
                _larger_count_kernel,
                dim=1,
                inputs=[contact_count, self._prev_count],
                outputs=[self._dispatch_count],
                device=device,
            )
            dispatch_active_prefix(self._dispatch_count, self._capacity, self._prefix_flags, match)
        else:
            match(self._capacity)

    def _launch_over_active(self) -> bool:
        """Return whether kernels over the contacts launch over a size class of those in use.

        A captured graph can pick the class per step. Each choice costs a few conditional
        nodes, about as much as a kernel over two million idle threads.
        """
        device = self._prefix_flags.device
        return (
            self._capacity >= ACTIVE_DISPATCH_MIN_ITEMS
            and self._prefix_flags.shape[0] > 1
            and device.is_cuda
            and device.is_capturing
        )

    @property
    def sticky_history_arrays(self) -> tuple[wp.array, wp.array, wp.array, wp.array, wp.array, wp.array]:
        """Previous sticky points, oct-encoded offset directions, and normals."""
        if not self._sticky:
            raise ValueError("sticky history requires sticky matching")
        return (
            self._prev_point0,
            self._prev_point1,
            self._prev_offset0,
            self._prev_offset1,
            self._prev_normal,
            self._prev_recovered,
        )

    def save_sorted_state(
        self,
        sorted_keys: wp.array[wp.int64],
        contact_count: wp.array[wp.int32],
        sorted_point0: wp.array[wp.vec3],
        sorted_point1: wp.array[wp.vec3],
        sorted_shape0: wp.array[wp.int32],
        sorted_shape1: wp.array[wp.int32],
        sorted_normal: wp.array[wp.vec3],
        body_q: wp.array[wp.transform],
        shape_body: wp.array[wp.int32],
        *,
        buffer_id: int,
        contact_generation: wp.array[wp.int32],
        sorted_offset0: wp.array[wp.vec3] | None = None,
        sorted_offset1: wp.array[wp.vec3] | None = None,
        recovery: MeshRecoveryData | None = None,
        device: Devicelike = None,
    ) -> None:
        """Save canonical matching state and optional sticky geometry."""
        data = _SaveStateData()
        if self._sticky and (sorted_offset0 is None or sorted_offset1 is None):
            raise ValueError("sticky matching requires both sorted contact offset arrays")
        data.src_keys = sorted_keys
        data.src_point0 = sorted_point0
        data.src_point1 = sorted_point1
        data.src_offset0 = sorted_offset0 if sorted_offset0 is not None else sorted_point0
        data.src_offset1 = sorted_offset1 if sorted_offset1 is not None else sorted_point1
        data.src_shape0 = sorted_shape0
        data.src_shape1 = sorted_shape1
        data.src_normal = sorted_normal
        data.src_count = contact_count
        data.src_generation = contact_generation
        data.recovery = recovery or empty_mesh_recovery(sorted_keys.device.alias)
        data.buffer_id = int(buffer_id)
        data.body_q = body_q
        data.shape_body = shape_body
        data.dst_keys = self._prev_sorted_keys
        data.dst_pos_world = self._prev_pos_world
        data.dst_normal = self._prev_normal
        data.dst_point0 = self._prev_point0 if self._sticky else sorted_point0
        data.dst_point1 = self._prev_point1 if self._sticky else sorted_point1
        data.dst_offset_world0 = self._prev_offset_world0 if self._sticky else sorted_point0
        data.dst_offset_world1 = self._prev_offset_world1 if self._sticky else sorted_point1
        data.dst_separation = self._prev_separation if self._sticky else sorted_point0
        data.dst_offset0 = self._prev_offset0 if self._sticky else self._oct_offset_dummy
        data.dst_offset1 = self._prev_offset1 if self._sticky else self._oct_offset_dummy
        data.save_sticky = 1 if self._sticky else 0
        data.dst_count = self._prev_count
        data.dst_frame = self._prev_frame
        data.dst_claim = self._prev_claim
        data.dst_recovered = self._prev_recovered
        data.dst_prev_was_matched = self._prev_was_matched
        data.has_report = 1 if self._has_report else 0

        def save(dim: int) -> None:
            wp.launch(
                _save_sorted_state_kernel,
                dim=max(dim, self._reset_world_mask.shape[0], 1),
                inputs=[data, self._reset_world_mask],
                device=device,
            )

        if self._launch_over_active():
            dispatch_active_prefix(contact_count, self._capacity, self._prefix_flags, save)
        else:
            save(self._capacity)

    def build_report(
        self,
        match_index: wp.array[wp.int32],
        contact_count: wp.array[wp.int32],
        new_indices: wp.array[wp.int32],
        new_count: wp.array[wp.int32],
        broken_indices: wp.array[wp.int32],
        broken_count: wp.array[wp.int32],
        *,
        device: Devicelike = None,
    ) -> None:
        """Build new/broken contact index lists (optional, post-sort).

        Must be called **after** :meth:`ContactSorter.sort_full` and **before**
        :meth:`save_sorted_state` (``save_sorted_state`` overwrites
        ``_prev_count``, which this method reads to bound the broken-contact
        enumeration).

        After this call, ``new_indices`` / ``new_count`` hold indices of
        contacts in the current sorted buffer that have no prior match
        (``match_index < 0``), and ``broken_indices`` / ``broken_count`` hold
        indices of old contacts that were not matched by any new contact.

        Args:
            match_index: Sorted match_index array (from :class:`Contacts`).
            contact_count: Single-element int array with active contact count.
            new_indices: Output array to receive new-contact indices.
            new_count: Single-element output counter for new contacts.
            broken_indices: Output array to receive broken-contact indices
                (indexing the previous frame's sorted buffer).
            broken_count: Single-element output counter for broken contacts.
            device: Device to launch on.
        """
        if not self._has_report:
            return

        new_count.zero_()
        broken_count.zero_()

        wp.launch(
            _collect_contact_report_kernel,
            dim=self._capacity,
            inputs=[
                match_index,
                contact_count,
                new_indices,
                new_count,
            ],
            device=device,
        )
        wp.launch(
            _collect_broken_contacts_kernel,
            dim=self._capacity,
            inputs=[
                self._prev_was_matched,
                self._prev_sorted_keys,
                self._prev_count,
                self._shape_index_bits,
                self._sub_key_bits,
                self._shape_world,
                self._reset_world_mask,
                self._world_count,
                broken_indices,
                broken_count,
            ],
            device=device,
        )
