# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sweep and Prune (SAP) broad phase collision detection.

Provides O(N log N) broad phase by projecting AABBs onto an axis and using
sorted interval overlap tests. More efficient than NxN for larger scenes.

See Also:
    :class:`BroadPhaseAllPairs` in ``broad_phase_nxn.py`` for simpler O(N²) approach.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import warp as wp

from ..core.types import Devicelike
from .broad_phase_common import (
    EmptyFilterData,
    binary_search,
    check_aabb_overlap_moving,
    is_pair_excluded,
    is_shape_pair_immovable_filtered,
    is_shape_pair_same_body_filtered,
    keep_all_filter,
    precompute_world_map,
    test_world_and_group_pair,
    write_pair,
)
from .utils import WARP_DETERMINISM_OFF

# Collision kernels follow the ``deterministic`` argument of the collision pipeline, not Warp's deterministic
# option, which rejects some of them.
wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})


SAPSortMode = Literal["segmented", "tile", "auto"]

_COLLIDE_SHAPES = wp.constant(wp.int32(1 << 1))  # ShapeFlags.COLLIDE_SHAPES


@wp.kernel
def _world_map_clear_kernel(dirty: wp.array[wp.int32], counts: wp.array[wp.int32]):
    if dirty[0] != 0:
        counts[wp.tid()] = 0


@wp.kernel
def _world_map_count_kernel(
    dirty: wp.array[wp.int32],
    shape_world: wp.array[wp.int32],
    shape_flags: wp.array[wp.int32],
    regular_worlds: int,
    rank: wp.array[wp.int32],
    counts: wp.array[wp.int32],
):
    shape = wp.tid()
    if dirty[0] == 0:
        return
    world = shape_world[shape]
    if (shape_flags[shape] & _COLLIDE_SHAPES) == 0 or world >= regular_worlds:
        rank[shape] = -1
        return
    if world < 0:
        world = regular_worlds  # global shapes share the last bucket
    rank[shape] = wp.atomic_add(counts, world, 1)


@wp.kernel
def _world_map_slices_kernel(
    dirty: wp.array[wp.int32],
    counts: wp.array[wp.int32],
    regular_worlds: int,
    bound: int,
    slice_ends: wp.array[wp.int32],
    overflow: wp.array[wp.int32],
):
    if dirty[0] == 0:
        return
    shared = counts[regular_worlds]
    end = int(0)
    for world in range(regular_worlds + 1):
        count = shared
        if world < regular_worlds:
            count += counts[world]
        if count > bound:
            overflow[0] = 1
            count = bound
        end += count
        slice_ends[world] = end


@wp.kernel
def _world_map_scatter_kernel(
    dirty: wp.array[wp.int32],
    shape_world: wp.array[wp.int32],
    rank: wp.array[wp.int32],
    counts: wp.array[wp.int32],
    regular_worlds: int,
    slice_ends: wp.array[wp.int32],
    index_map: wp.array[wp.int32],
):
    shape = wp.tid()
    r = rank[shape]
    if dirty[0] == 0 or r < 0:
        return
    world = shape_world[shape]
    first = world
    last = world
    if world < 0:
        # Each regular world's slice lists its own shapes, then the global ones; the last
        # segment lists only the global ones.
        first = 0
        last = regular_worlds
    for w in range(first, last + 1):
        start = int(0)
        if w > 0:
            start = slice_ends[w - 1]
        local = r
        if world < 0 and w < regular_worlds:
            local += counts[w]
        if start + local < slice_ends[w]:
            index_map[start + local] = shape


@wp.kernel
def _world_map_done_kernel(dirty: wp.array[wp.int32]):
    dirty[0] = 0


_SAP_SWEEP_CHUNK_SIZE = 32
_SAP_SWEEP_CHUNK_SIZE_WP = wp.constant(wp.int32(_SAP_SWEEP_CHUNK_SIZE))
_SAP_CHUNKED_MIN_SHAPES = 4096
_SAP_CHUNKED_MIN_OVERLAPS_PER_SHAPE_WP = wp.constant(wp.int32(64))


def _normalize_sort_mode(mode: str) -> SAPSortMode:
    normalized = mode.strip().lower()
    if normalized not in ("segmented", "tile", "auto"):
        raise ValueError(f"Unsupported SAP sort mode: {mode!r}. Expected 'segmented', 'tile', or 'auto'.")
    return normalized


def _default_direction_candidates() -> np.ndarray:
    """Return deterministic hemisphere directions for SAP axis search.

    A direction and its negation generate the same SAP interval counts,
    so the pattern only covers one hemisphere. The first direction is
    the legacy fixed axis used when search is skipped for small scenes.
    """
    dirs = np.array(
        [
            (0.5935, 0.7790, 0.1235),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 1.0, 0.0),
            (1.0, -1.0, 0.0),
            (1.0, 0.0, 1.0),
            (1.0, 0.0, -1.0),
            (0.0, 1.0, 1.0),
            (0.0, 1.0, -1.0),
            (1.0, 1.0, 1.0),
            (1.0, 1.0, -1.0),
            (1.0, -1.0, 1.0),
            (1.0, -1.0, -1.0),
            # Fill horizontal gaps because tall, anisotropic scenes are sensitive to azimuth.
            (0.9659258, 0.2588190, 0.0),
            (0.8660254, 0.5, 0.0),
            (0.5, 0.8660254, 0.0),
            (0.2588190, 0.9659258, 0.0),
            (-0.2588190, 0.9659258, 0.0),
            (-0.5, 0.8660254, 0.0),
            (-0.8660254, 0.5, 0.0),
            (-0.9659258, 0.2588190, 0.0),
        ],
        dtype=np.float32,
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs


@wp.func
def _sap_project_aabb(
    elementid: int,
    direction: wp.vec3,  # Must be normalized
    shape_bounding_box_lower: wp.array[wp.vec3],
    shape_bounding_box_upper: wp.array[wp.vec3],
    shape_gap: wp.array[float],  # Optional per-shape effective gaps (can be empty if AABBs pre-expanded)
    shape_displacement: wp.array[wp.vec3],
    sort_axis_displacement_limit: float,
) -> wp.vec2:
    lower = shape_bounding_box_lower[elementid]
    upper = shape_bounding_box_upper[elementid]

    # Check if margins are provided (empty array means AABBs are pre-expanded)
    gap = 0.0
    if shape_gap.shape[0] > 0:
        gap = shape_gap[elementid]

    # Project the two supporting corners directly. Reconstructing an endpoint
    # from center and radius loses a plane's small contact margin when its
    # opposite bound is far away.
    positive = wp.max(direction, wp.vec3(0.0))
    negative = wp.min(direction, wp.vec3(0.0))
    lower = lower - wp.vec3(gap)
    upper = upper + wp.vec3(gap)
    projection_lower = wp.dot(positive, lower) + wp.dot(negative, upper)
    projection_upper = wp.dot(positive, upper) + wp.dot(negative, lower)
    if shape_displacement.shape[0] > 0:
        projected_displacement = wp.dot(direction, shape_displacement[elementid])
        if sort_axis_displacement_limit >= 0.0:
            projected_displacement = wp.clamp(
                projected_displacement, -sort_axis_displacement_limit, sort_axis_displacement_limit
            )
        projection_lower += wp.min(projected_displacement, 0.0)
        projection_upper += wp.max(projected_displacement, 0.0)
    return wp.vec2(projection_lower, projection_upper)


@wp.func
def binary_search_segment(
    arr: wp.array[float],
    base_idx: int,
    value: float,
    start: int,
    end: int,
) -> int:
    """Binary search in a segment of a 1D array.

    Args:
        arr: The array to search in
        base_idx: Base index offset for this segment
        value: Value to search for
        start: Start index (relative to base_idx)
        end: End index (relative to base_idx)

    Returns:
        Index (relative to base_idx) where value should be inserted
    """
    low = int(start)
    high = int(end)

    while low < high:
        mid = (low + high) // 2
        if arr[base_idx + mid] < value:
            low = mid + 1
        else:
            high = mid

    return low


def _create_tile_sort_kernel(tile_size: int):
    """Create a tile-based sort kernel for a specific tile size.

    This uses Warp's tile operations for efficient shared-memory sorting.
    Note: tile_size should match max_geoms_per_world and can be any value.

    Args:
        tile_size: Size of each tile (should match max_geoms_per_world)

    Returns:
        A Warp kernel that performs segmented tile-based sorting
    """

    @wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)
    def tile_sort_kernel(
        sap_projection_lower: wp.array[float],
        sap_sort_index: wp.array[int],
        max_geoms_per_world: int,
    ):
        """Tile-based segmented sort kernel.

        Each thread block processes one world's data using shared memory.
        Loads tile_size elements (equal to max_geoms_per_world).
        Padding values (1e30) will sort to the end automatically.
        """
        world_id = wp.tid()

        # Calculate base index for this world
        base_idx = world_id * max_geoms_per_world

        # Load data into tiles (shared memory)
        # tile_size is a closure variable, treated as compile-time constant by Warp
        keys = wp.tile_load(sap_projection_lower, shape=(tile_size,), offset=(base_idx,), storage="shared")
        values = wp.tile_load(sap_sort_index, shape=(tile_size,), offset=(base_idx,), storage="shared")

        # Perform in-place sorting on shared memory
        wp.tile_sort(keys, values)

        # Store sorted data back to global memory
        wp.tile_store(sap_projection_lower, keys, offset=(base_idx,))
        wp.tile_store(sap_sort_index, values, offset=(base_idx,))

    return tile_sort_kernel


@wp.kernel(enable_backward=False)
def _sap_project_kernel(
    direction_candidates: wp.array[wp.vec3],
    direction_index: int,
    active_direction_index: wp.array[int],
    shape_bounding_box_lower: wp.array[wp.vec3],
    shape_bounding_box_upper: wp.array[wp.vec3],
    shape_gap: wp.array[float],  # Optional per-shape effective gaps (can be empty if AABBs pre-expanded)
    shape_displacement: wp.array[wp.vec3],
    sort_axis_displacement_limit: float,
    world_index_map: wp.array[int],
    world_slice_ends: wp.array[int],
    max_shapes_per_world: int,
    # Outputs (1D arrays with manual indexing)
    sap_projection_lower_out: wp.array[float],
    sap_projection_upper_out: wp.array[float],
    sap_sort_index_out: wp.array[int],
):
    world_id, local_shape_id = wp.tid()

    # Calculate 1D index: world_id * max_shapes_per_world + local_shape_id
    idx = world_id * max_shapes_per_world + local_shape_id

    # Get slice boundaries for this world
    world_slice_start = 0
    if world_id > 0:
        world_slice_start = world_slice_ends[world_id - 1]
    world_slice_end = world_slice_ends[world_id]
    num_shapes_in_world = world_slice_end - world_slice_start

    # Check if this thread is within valid range
    if local_shape_id >= num_shapes_in_world:
        # Pad with invalid values
        sap_projection_lower_out[idx] = 1e30
        sap_projection_upper_out[idx] = 1e30
        sap_sort_index_out[idx] = -1
        return

    # Map to actual geometry index
    shape_id = world_index_map[world_slice_start + local_shape_id]

    # Project AABB onto the candidate direction. ``direction_index < 0``
    # selects the device-side active direction chosen by incremental search.
    candidate = direction_index
    if candidate < 0:
        candidate = active_direction_index[0]
    direction = direction_candidates[candidate]
    range = _sap_project_aabb(
        shape_id,
        direction,
        shape_bounding_box_lower,
        shape_bounding_box_upper,
        shape_gap,
        shape_displacement,
        sort_axis_displacement_limit,
    )

    sap_projection_lower_out[idx] = range[0]
    sap_projection_upper_out[idx] = range[1]
    sap_sort_index_out[idx] = local_shape_id


@wp.kernel(enable_backward=False)
def _sap_update_direction_search_kernel(
    sap_cumulative_sum: wp.array[wp.int64],
    candidate_pair_count: wp.array[int],
    total_elements: int,
    direction_candidate_count: int,
    direction_window_size: int,
    direction_hold_frames: int,
    direction_active_index: wp.array[int],
    direction_candidate_cursor: wp.array[int],
    direction_window_phase: wp.array[int],
    direction_probe_count: wp.array[int],
    direction_hold_count: wp.array[int],
    direction_best_pause: wp.array[int],
    direction_best_score: wp.array[float],
    direction_best_index: wp.array[int],
):
    total_candidates = sap_cumulative_sum[total_elements - 1]
    overlap_count = wp.max(candidate_pair_count[0], 1)
    score = wp.float32(total_candidates) / wp.float32(overlap_count)

    if score < direction_best_score[0]:
        direction_best_score[0] = score
        direction_best_index[0] = direction_active_index[0]

    hold_count = direction_hold_count[0]
    if hold_count > 0:
        hold_count = hold_count - 1
        direction_hold_count[0] = hold_count
        direction_active_index[0] = direction_best_index[0]

        if hold_count == 0:
            best_index = direction_best_index[0]
            direction_best_score[0] = 3.4028234663852886e38
            direction_probe_count[0] = 0
            direction_window_phase[0] = 0
            direction_best_pause[0] = 0
            direction_candidate_cursor[0] = (best_index + 1) % direction_candidate_count
        return

    if direction_best_pause[0] != 0:
        cursor = direction_candidate_cursor[0]
        direction_active_index[0] = cursor
        direction_candidate_cursor[0] = (cursor + 1) % direction_candidate_count
        direction_best_pause[0] = 0
        return

    probe_count = direction_probe_count[0] + 1
    direction_probe_count[0] = probe_count

    if probe_count >= direction_candidate_count:
        best_index = direction_best_index[0]
        direction_active_index[0] = best_index
        direction_hold_count[0] = direction_hold_frames
        direction_window_phase[0] = 0
        direction_best_pause[0] = 0
        direction_candidate_cursor[0] = (best_index + 1) % direction_candidate_count
        return

    phase = direction_window_phase[0] + 1
    if phase >= direction_window_size:
        direction_active_index[0] = direction_best_index[0]
        direction_window_phase[0] = 0
        direction_best_pause[0] = 1
    else:
        cursor = direction_candidate_cursor[0]
        direction_active_index[0] = cursor
        direction_candidate_cursor[0] = (cursor + 1) % direction_candidate_count
        direction_window_phase[0] = phase


@wp.kernel(enable_backward=False)
def _sap_range_kernel(
    world_slice_ends: wp.array[int],
    max_shapes_per_world: int,
    sap_projection_lower_in: wp.array[float],
    sap_projection_upper_in: wp.array[float],
    sap_sort_index_in: wp.array[int],
    sap_range_out: wp.array[wp.int64],
):
    world_id, local_shape_id = wp.tid()

    # Calculate 1D index
    idx = world_id * max_shapes_per_world + local_shape_id

    # Get number of geometries in this world
    world_slice_start = 0
    if world_id > 0:
        world_slice_start = world_slice_ends[world_id - 1]
    world_slice_end = world_slice_ends[world_id]
    num_shapes_in_world = world_slice_end - world_slice_start

    if local_shape_id >= num_shapes_in_world:
        sap_range_out[idx] = wp.int64(0)
        return

    # Current bounding shape (after sort, this is the original local geometry index)
    # Note: sap_sort_index_in[idx] contains the original local geometry index of the
    # geometry that's now at position local_shape_id in the sorted array
    sort_idx = sap_sort_index_in[idx]

    # Invalid shape (padding)
    if sort_idx < 0:
        sap_range_out[idx] = wp.int64(0)
        return

    # Get upper bound for this shape
    # sort_idx is the original local geometry index, so we use it to index into
    # sap_projection_upper_in (which is NOT sorted, only sap_projection_lower_in is sorted)
    upper_idx = world_id * max_shapes_per_world + sort_idx
    upper = sap_projection_upper_in[upper_idx]

    # Binary search for the limit in this world's segment
    # We need to search in the range [local_shape_id + 1, num_shapes_in_world)
    world_base_idx = world_id * max_shapes_per_world
    limit = binary_search_segment(
        sap_projection_lower_in, world_base_idx, upper, local_shape_id + 1, num_shapes_in_world
    )
    limit = wp.min(num_shapes_in_world, limit)

    # Range of shapes for the sweep and prune process
    sap_range_out[idx] = wp.int64(limit - local_shape_id - 1)


@wp.kernel(enable_backward=False)
def _sap_chunk_count_kernel(sap_range: wp.array[wp.int64], chunk_count: wp.array[wp.int64]):
    tid = wp.tid()
    chunk_count[tid] = (sap_range[tid] + wp.int64(_SAP_SWEEP_CHUNK_SIZE_WP) - wp.int64(1)) // wp.int64(
        _SAP_SWEEP_CHUNK_SIZE_WP
    )


@wp.func
def _advance_sap_chunk_base(chunk_base: int, chunk_stride: int, total_work_packages: int) -> int:
    """Advance a dense SAP chunk without overflowing signed int32 arithmetic."""
    if total_work_packages - chunk_base <= chunk_stride:
        return total_work_packages
    return chunk_base + chunk_stride


@wp.kernel(enable_backward=False)
def _sap_select_sweep_kernel(
    sap_cumulative_sum: wp.array[wp.int64],
    total_elements: int,
    sweep_mode: wp.array[int],
):
    total_work = sap_cumulative_sum[total_elements - 1]
    sweep_mode[0] = wp.int32(0)
    if total_work >= wp.int64(total_elements) * wp.int64(_SAP_CHUNKED_MIN_OVERLAPS_PER_SHAPE_WP):
        sweep_mode[0] = wp.int32(1)


@wp.func
def _accept_sap_pair(
    pair: wp.vec2i,
    shape_bounding_box_lower: wp.array[wp.vec3],
    shape_bounding_box_upper: wp.array[wp.vec3],
    shape_gap: wp.array[float],
    shape_displacement: wp.array[wp.vec3],
    filter_pairs: Any,
    num_filter_pairs: int,
    shape_body: wp.array[int],
    body_flags: wp.array[int],
    include_static_kinematic_pairs: bool,
) -> bool:
    """Apply body, exclusion and swept bounds checks after world and group filtering."""
    shape1 = pair[0]
    shape2 = pair[1]
    if is_shape_pair_same_body_filtered(shape1, shape2, shape_body):
        return False
    if is_shape_pair_immovable_filtered(shape1, shape2, shape_body, body_flags, include_static_kinematic_pairs):
        return False
    if num_filter_pairs > wp.int32(0) and is_pair_excluded(pair, filter_pairs, num_filter_pairs):
        return False

    gap1 = wp.float32(0.0)
    gap2 = wp.float32(0.0)
    if shape_gap.shape[0] > 0:
        gap1 = shape_gap[shape1]
        gap2 = shape_gap[shape2]
    if not check_aabb_overlap_moving(
        shape1,
        shape2,
        shape_bounding_box_lower,
        shape_bounding_box_upper,
        gap1,
        gap2,
        shape_displacement,
    ):
        return False
    return True


def _make_sap_accept_pair_func(filter_func: Any):
    @wp.func
    def accept_pair(
        shape1_tmp: wp.int32,
        shape2_tmp: wp.int32,
        world_id: wp.int32,
        num_regular_worlds: wp.int32,
        shape_bounding_box_lower: wp.array[wp.vec3],
        shape_bounding_box_upper: wp.array[wp.vec3],
        shape_gap: wp.array[float],
        shape_displacement: wp.array[wp.vec3],
        collision_group: wp.array[int],
        shape_world: wp.array[int],
        filter_pairs: Any,
        num_filter_pairs: wp.int32,
        shape_body: wp.array[int],
        body_flags: wp.array[int],
        include_static_kinematic_pairs: wp.bool,
        filter_data: Any,
    ) -> wp.bool:
        if shape1_tmp == shape2_tmp:
            return False
        shape1 = wp.min(shape1_tmp, shape2_tmp)
        shape2 = wp.max(shape1_tmp, shape2_tmp)
        col_group1 = collision_group[shape1]
        col_group2 = collision_group[shape2]
        world1 = shape_world[shape1]
        world2 = shape_world[shape2]
        is_dedicated_minus_one_segment = world_id >= num_regular_worlds
        if world1 == wp.int32(-1) and world2 == wp.int32(-1) and not is_dedicated_minus_one_segment:
            return False
        if not test_world_and_group_pair(world1, world2, col_group1, col_group2):
            return False

        pair = wp.vec2i(shape1, shape2)
        if not _accept_sap_pair(
            pair,
            shape_bounding_box_lower,
            shape_bounding_box_upper,
            shape_gap,
            shape_displacement,
            filter_pairs,
            num_filter_pairs,
            shape_body,
            body_flags,
            include_static_kinematic_pairs,
        ):
            return False
        return filter_func(pair, filter_data) != wp.int32(0)

    return accept_pair


def _make_sap_process_pair_func(filter_func: Any):
    accept_pair = _make_sap_accept_pair_func(filter_func)

    @wp.func
    def process_pair(
        shape1_tmp: wp.int32,
        shape2_tmp: wp.int32,
        world_id: wp.int32,
        num_regular_worlds: wp.int32,
        shape_bounding_box_lower: wp.array[wp.vec3],
        shape_bounding_box_upper: wp.array[wp.vec3],
        shape_gap: wp.array[float],
        shape_displacement: wp.array[wp.vec3],
        collision_group: wp.array[int],
        shape_world: wp.array[int],
        filter_pairs: Any,
        num_filter_pairs: wp.int32,
        shape_body: wp.array[int],
        body_flags: wp.array[int],
        include_static_kinematic_pairs: wp.bool,
        filter_data: Any,
        candidate_pair: wp.array[wp.vec2i],
        candidate_pair_count: wp.array[int],
        max_candidate_pair: wp.int32,
    ):
        if accept_pair(
            shape1_tmp,
            shape2_tmp,
            world_id,
            num_regular_worlds,
            shape_bounding_box_lower,
            shape_bounding_box_upper,
            shape_gap,
            shape_displacement,
            collision_group,
            shape_world,
            filter_pairs,
            num_filter_pairs,
            shape_body,
            body_flags,
            include_static_kinematic_pairs,
            filter_data,
        ):
            candidate_pair_shape0 = wp.min(shape1_tmp, shape2_tmp)
            candidate_pair_shape1 = wp.max(shape1_tmp, shape2_tmp)
            write_pair(
                wp.vec2i(candidate_pair_shape0, candidate_pair_shape1),
                candidate_pair,
                candidate_pair_count,
                max_candidate_pair,
            )

    return process_pair


def create_sap_broadphase_kernel(filter_func: Any, filter_data_type: Any, adaptive_sweep: bool = False):
    """Build the SAP broad-phase kernel bound to ``filter_func``.

    See :func:`broad_phase_nxn.create_nxn_broadphase_kernel` for the
    semantics of the filter callback.
    """

    _module = f"sap_broadphase_{filter_func.__name__}_{filter_data_type.__name__}"
    if adaptive_sweep:
        _module += "_adaptive"

    process_pair = _make_sap_process_pair_func(filter_func)

    @wp.kernel(enable_backward=False, module=_module, grid_stride=False)
    def kernel(
        shape_bounding_box_lower: wp.array[wp.vec3],
        shape_bounding_box_upper: wp.array[wp.vec3],
        shape_gap: wp.array[float],
        shape_displacement: wp.array[wp.vec3],
        collision_group: wp.array[int],
        shape_world: wp.array[int],
        world_index_map: wp.array[int],
        world_slice_ends: wp.array[int],
        sap_sort_index_in: wp.array[int],
        sap_cumulative_sum_in: wp.array[wp.int64],
        world_count: int,
        max_shapes_per_world: int,
        nsweep_in: int,
        num_regular_worlds: int,
        filter_pairs: wp.array[wp.vec2i],
        num_filter_pairs: int,
        shape_body: wp.array[int],
        body_flags: wp.array[int],
        include_static_kinematic_pairs: bool,
        filter_data: Any,
        candidate_pair: wp.array[wp.vec2i],
        candidate_pair_count: wp.array[int],
        max_candidate_pair: int,
        sweep_mode: wp.array[int],
    ):
        tid = wp.tid()
        if wp.static(adaptive_sweep):
            if sweep_mode[0] != wp.int32(0):
                return

        total_work_packages = sap_cumulative_sum_in[world_count * max_shapes_per_world - 1]

        workid = wp.int64(tid)
        while workid < total_work_packages:
            flat_id = binary_search(sap_cumulative_sum_in, workid, 0, world_count * max_shapes_per_world)

            work_end = wp.int64(flat_id) + workid + wp.int64(1)
            if flat_id > 0:
                work_end -= sap_cumulative_sum_in[flat_id - 1]
            j = wp.int32(work_end)

            world_id = flat_id // max_shapes_per_world
            i = flat_id % max_shapes_per_world
            j = j % max_shapes_per_world

            world_slice_start = 0
            if world_id > 0:
                world_slice_start = world_slice_ends[world_id - 1]
            world_slice_end = world_slice_ends[world_id]
            num_shapes_in_world = world_slice_end - world_slice_start

            if i >= num_shapes_in_world or j >= num_shapes_in_world:
                workid += wp.int64(nsweep_in)
                continue

            if i >= j:
                workid += wp.int64(nsweep_in)
                continue

            idx_i = world_id * max_shapes_per_world + i
            idx_j = world_id * max_shapes_per_world + j
            local_shape1 = sap_sort_index_in[idx_i]
            local_shape2 = sap_sort_index_in[idx_j]

            if local_shape1 < 0 or local_shape2 < 0:
                workid += wp.int64(nsweep_in)
                continue

            shape1_tmp = world_index_map[world_slice_start + local_shape1]
            shape2_tmp = world_index_map[world_slice_start + local_shape2]

            process_pair(
                shape1_tmp,
                shape2_tmp,
                world_id,
                num_regular_worlds,
                shape_bounding_box_lower,
                shape_bounding_box_upper,
                shape_gap,
                shape_displacement,
                collision_group,
                shape_world,
                filter_pairs,
                num_filter_pairs,
                shape_body,
                body_flags,
                include_static_kinematic_pairs,
                filter_data,
                candidate_pair,
                candidate_pair_count,
                max_candidate_pair,
            )
            workid += wp.int64(nsweep_in)
        return

    return kernel


@wp.func
def _popcount32(bits: wp.uint32) -> int:
    """Return the number of set bits."""
    count = int(0)
    value = bits
    while value != wp.uint32(0):
        value = value & (value - wp.uint32(1))
        count += 1
    return count


def create_sap_chunked_broadphase_kernel(filter_func: Any, filter_data_type: Any):
    _module = f"sap_chunked_broadphase_{filter_func.__name__}_{filter_data_type.__name__}"

    accept_pair = _make_sap_accept_pair_func(filter_func)

    @wp.kernel(enable_backward=False, module=_module, grid_stride=False)
    def kernel(
        shape_bounding_box_lower: wp.array[wp.vec3],
        shape_bounding_box_upper: wp.array[wp.vec3],
        shape_gap: wp.array[float],
        shape_displacement: wp.array[wp.vec3],
        collision_group: wp.array[int],
        shape_world: wp.array[int],
        world_index_map: wp.array[int],
        world_slice_ends: wp.array[int],
        sap_sort_index_in: wp.array[int],
        sap_range_in: wp.array[wp.int64],
        sap_chunk_cumulative_sum_in: wp.array[wp.int64],
        world_count: int,
        max_shapes_per_world: int,
        nsweep_in: int,
        num_regular_worlds: int,
        filter_pairs: wp.array[wp.vec2i],
        num_filter_pairs: int,
        shape_body: wp.array[int],
        body_flags: wp.array[int],
        include_static_kinematic_pairs: bool,
        filter_data: Any,
        candidate_pair: wp.array[wp.vec2i],
        candidate_pair_count: wp.array[int],
        max_candidate_pair: int,
        sweep_mode: wp.array[int],
    ):
        tid = wp.tid()
        if sweep_mode[0] == wp.int32(0):
            return
        total_elements = world_count * max_shapes_per_world
        total_chunks = sap_chunk_cumulative_sum_in[total_elements - 1]
        chunk_id = wp.int64(tid)
        while chunk_id < total_chunks:
            flat_id = binary_search(sap_chunk_cumulative_sum_in, chunk_id, 0, total_elements)
            chunk_start = wp.int64(0)
            if flat_id > wp.int32(0):
                chunk_start = sap_chunk_cumulative_sum_in[flat_id - wp.int32(1)]
            chunk_offset = chunk_id - chunk_start

            world_id = flat_id // max_shapes_per_world
            i = flat_id - world_id * max_shapes_per_world
            world_slice_start = wp.int32(0)
            if world_id > 0:
                world_slice_start = world_slice_ends[world_id - 1]
            local_shape1 = sap_sort_index_in[flat_id]
            shape1_tmp = world_index_map[world_slice_start + local_shape1]
            candidate_count_i = wp.int32(sap_range_in[flat_id])
            first_offset = wp.int32(chunk_offset) * _SAP_SWEEP_CHUNK_SIZE_WP
            # Test the whole chunk first, then reserve its pairs with one atomic:
            # the chunk's pairs share shape i and stay adjacent in the output.
            accepted = wp.uint32(0)
            for lane in range(_SAP_SWEEP_CHUNK_SIZE):
                offset = first_offset + lane
                if offset >= candidate_count_i:
                    break
                j = i + wp.int32(1) + offset
                idx_j = world_id * max_shapes_per_world + j
                local_shape2 = sap_sort_index_in[idx_j]
                if local_shape2 >= wp.int32(0):
                    shape2_tmp = world_index_map[world_slice_start + local_shape2]
                    if accept_pair(
                        shape1_tmp,
                        shape2_tmp,
                        world_id,
                        num_regular_worlds,
                        shape_bounding_box_lower,
                        shape_bounding_box_upper,
                        shape_gap,
                        shape_displacement,
                        collision_group,
                        shape_world,
                        filter_pairs,
                        num_filter_pairs,
                        shape_body,
                        body_flags,
                        include_static_kinematic_pairs,
                        filter_data,
                    ):
                        accepted = accepted | (wp.uint32(1) << wp.uint32(lane))
            if accepted != wp.uint32(0):
                slot = wp.atomic_add(candidate_pair_count, 0, wp.int32(_popcount32(accepted)))
                for lane in range(_SAP_SWEEP_CHUNK_SIZE):
                    if (accepted >> wp.uint32(lane)) & wp.uint32(1) != wp.uint32(0):
                        j = i + wp.int32(1) + first_offset + wp.int32(lane)
                        local_shape2 = sap_sort_index_in[world_id * max_shapes_per_world + j]
                        shape2_tmp = world_index_map[world_slice_start + local_shape2]
                        if slot < max_candidate_pair:
                            candidate_pair[slot] = wp.vec2i(
                                wp.min(shape1_tmp, shape2_tmp), wp.max(shape1_tmp, shape2_tmp)
                            )
                        slot += 1
            chunk_id += wp.int64(nsweep_in)

    return kernel


_sap_broadphase_kernel = create_sap_broadphase_kernel(keep_all_filter, EmptyFilterData)
_sap_adaptive_broadphase_kernel = create_sap_broadphase_kernel(keep_all_filter, EmptyFilterData, adaptive_sweep=True)
_sap_chunked_broadphase_kernel = create_sap_chunked_broadphase_kernel(keep_all_filter, EmptyFilterData)


class BroadPhaseSAP:
    """Sweep and Prune (SAP) broad phase collision detection.

    This class implements the sweep and prune algorithm for broad phase collision detection.
    It efficiently finds potentially colliding pairs of objects by sorting their bounding box
    projections along a fixed axis and checking for overlaps.
    """

    def __init__(
        self,
        shape_world: wp.array[wp.int32] | np.ndarray,
        shape_flags: wp.array[wp.int32] | np.ndarray | None = None,
        sweep_thread_count_multiplier: int = 5,
        sort_type: SAPSortMode = "segmented",
        tile_block_dim: int | None = None,
        direction_search: bool = True,
        direction_search_min_shapes: int = 0,
        direction_search_window_size: int = 4,
        direction_search_hold_frames: int = 512,
        device: Devicelike | None = None,
        filter_func: Any | None = None,
        filter_data_type: Any | None = None,
        dynamic_world_bound: tuple[int, int] | None = None,
    ) -> None:
        """Initialize arrays for sweep and prune broad phase collision detection.

        Args:
            shape_world: Array of world indices for each shape (numpy or warp array).
                Represents which world each shape belongs to for world-aware collision detection.
            shape_flags: Optional array of shape flags (numpy or warp array). If provided,
                only shapes with the COLLIDE_SHAPES flag will be included in collision checks.
                This efficiently filters out visual-only shapes.
            sweep_thread_count_multiplier: Multiplier for number of threads used in sweep phase
            sort_type: SAP sort mode. Use ``"segmented"`` (default) for general
                segmented sorting; a single segment uses equivalent ordinary radix sorting.
                Use ``"tile"`` for tile-based
                sorting via ``wp.tile_sort``, or ``"auto"`` to use one of
                five bounded tile sizes for worlds with up to 512 shapes.
            tile_block_dim: Block dimension for tile-based sorting (optional, auto-calculated if None).
                If None, will be set to next power of 2 >= ``max_shapes_per_world``, capped at 512.
                Minimum value is 32 (required by wp.tile_sort). If provided, will be clamped to [32, 1024].
            direction_search: Spread a fixed spherical direction-pattern search across launches.
                Each launch uses one SAP direction and scores the already-computed interval work;
                after one pattern pass the best direction is reused before probing again. Runs inside CUDA graph capture.
            direction_search_min_shapes: Optional minimum ``max_shapes_per_world`` for direction search.
            direction_search_window_size: Number of probe launches in each incremental search window.
            direction_search_hold_frames: Number of launches to keep the best direction after a full
                pattern pass before probing the spherical pattern again.
            device: Device to store the precomputed arrays on. If None, uses CPU for numpy
                arrays or the device of the input warp array.
            filter_func: Optional ``@wp.func`` invoked as
                ``filter_func(pair, data) -> wp.int32`` after the AABB overlap test.
                Returning ``0`` drops the pair.
            filter_data_type: ``wp.struct`` type for the ``filter_data`` argument
                forwarded to :meth:`launch`. Required when ``filter_func`` is set.
            dynamic_world_bound: ``(world_count, max_shapes_per_world)`` for shapes whose flags and
                worlds change at runtime. The world map is then rebuilt on the device by
                :meth:`update_world_map` instead of being precomputed, and buffers are sized by the bound.
        """
        if (filter_func is None) != (filter_data_type is None):
            raise ValueError("filter_func and filter_data_type must be provided together")
        self._empty_filter_data = EmptyFilterData()

        self.sweep_thread_count_multiplier = sweep_thread_count_multiplier
        self.sort_type = _normalize_sort_mode(sort_type)
        self.tile_block_dim_override = tile_block_dim  # Store user override if provided
        self.direction_search = bool(direction_search)
        self.direction_search_min_shapes = max(0, int(direction_search_min_shapes))
        self.direction_search_window_size = max(2, int(direction_search_window_size))
        self.direction_search_hold_frames = max(1, int(direction_search_hold_frames))

        # Convert to numpy if it's a warp array
        if isinstance(shape_world, wp.array):
            shape_world_np = shape_world.numpy()
            if device is None:
                device = shape_world.device
        else:
            shape_world_np = shape_world
            if device is None:
                device = "cpu"

        # Convert shape_flags to numpy if provided
        shape_flags_np = None
        if shape_flags is not None:
            if isinstance(shape_flags, wp.array):
                shape_flags_np = shape_flags.numpy()
            else:
                shape_flags_np = shape_flags

        # Precompute the world map (filters out non-colliding shapes if flags provided)
        index_map_np, slice_ends_np = precompute_world_map(shape_world_np, shape_flags_np)

        # Calculate number of regular worlds (excluding dedicated -1 segment at end)
        # Must be derived from filtered slices since precompute_world_map applies flags
        # slice_ends_np has length (num_filtered_worlds + 1), where +1 is the dedicated -1 segment
        num_regular_worlds = max(0, len(slice_ends_np) - 1)

        # Store as warp arrays
        self.world_index_map = wp.array(index_map_np, dtype=wp.int32, device=device)
        self.world_slice_ends = wp.array(slice_ends_np, dtype=wp.int32, device=device)

        # Calculate world information
        self.world_count = len(slice_ends_np)
        self.num_regular_worlds = int(num_regular_worlds)
        self._single_segment_identity_map = self.num_regular_worlds == 0 and np.array_equal(
            index_map_np, np.arange(len(index_map_np), dtype=np.int32)
        )
        self.max_shapes_per_world = 0
        start_idx = 0
        for end_idx in slice_ends_np:
            num_shapes = int(end_idx - start_idx)
            self.max_shapes_per_world = max(self.max_shapes_per_world, num_shapes)
            start_idx = end_idx

        self._dynamic_world_map = dynamic_world_bound is not None
        if self._dynamic_world_map:
            regular_worlds, bound = dynamic_world_bound
            self.num_regular_worlds = int(regular_worlds)
            self.world_count = self.num_regular_worlds + 1
            self.max_shapes_per_world = int(bound)
            # Auto tile sorting may round max_shapes_per_world up; the world
            # map is sized by the requested bound, so it caps rebuilt slices.
            self._dynamic_world_shape_bound = int(bound)
            self._single_segment_identity_map = False
            self.world_index_map = wp.zeros(self.world_count * self.max_shapes_per_world, dtype=wp.int32, device=device)
            self.world_slice_ends = wp.zeros(self.world_count, dtype=wp.int32, device=device)
            self._world_shape_rank = wp.zeros(len(shape_world_np), dtype=wp.int32, device=device)
            self._world_shape_counts = wp.zeros(self.world_count, dtype=wp.int32, device=device)
            self._world_overflow = wp.zeros(1, dtype=wp.int32, device=device)

        # The collision pipeline uses auto mode. Restrict it to five fixed
        # tile sizes so arbitrary model sizes cannot create arbitrary kernel
        # variants. Small worlds avoid segmented-sort overhead with 32/64 tiles;
        # empty and large worlds retain the general segmented sort.
        if self.sort_type == "auto":
            if 1 <= self.max_shapes_per_world <= 512:
                self.sort_type = "tile"
                if self.max_shapes_per_world <= 32:
                    self.max_shapes_per_world = 32
                elif self.max_shapes_per_world < 64:
                    self.max_shapes_per_world = 64
                elif self.max_shapes_per_world <= 128:
                    self.max_shapes_per_world = 128
                elif self.max_shapes_per_world <= 256:
                    self.max_shapes_per_world = 256
                else:
                    self.max_shapes_per_world = 512
            else:
                self.sort_type = "segmented"

        self._adaptive_sweep = self.max_shapes_per_world >= _SAP_CHUNKED_MIN_SHAPES
        self._set_filter_kernels(filter_func, filter_data_type)

        # Create tile sort kernel if using tile-based sorting
        self.tile_sort_kernel = None
        if self.sort_type == "tile":
            # Calculate block_dim: next power of 2 >= max_shapes_per_world, capped at 512
            if self.tile_block_dim_override is not None:
                self.tile_block_dim = max(32, min(self.tile_block_dim_override, 1024))
            else:
                block_dim = 1
                while block_dim < self.max_shapes_per_world:
                    block_dim *= 2
                self.tile_block_dim = max(32, min(block_dim, 512))

            # tile_size should match max_shapes_per_world (actual data size)
            # tile_block_dim is for thread block configuration and can be larger
            self.tile_size = int(self.max_shapes_per_world)

            self.tile_sort_kernel = _create_tile_sort_kernel(self.tile_size)

        # Allocate 1D arrays for per-world SAP data
        # Note: projection_lower and sort_index need 2x space for radix-sort scratch memory
        total_elements = int(self.world_count * self.max_shapes_per_world)
        self.sap_projection_lower = wp.zeros(2 * total_elements, dtype=wp.float32, device=device)
        self.sap_projection_upper = wp.zeros(total_elements, dtype=wp.float32, device=device)
        self.sap_sort_index = wp.zeros(2 * total_elements, dtype=wp.int32, device=device)
        # Projection overlaps can exceed int32 even with only 65,537 shapes.
        # Widen the scans and their work indices; shape indices stay int32.
        self.sap_range = wp.zeros(total_elements, dtype=wp.int64, device=device)
        self.sap_chunk_count = wp.zeros(total_elements, dtype=wp.int64, device=device)
        self.sap_chunk_cumulative_sum = wp.zeros(total_elements, dtype=wp.int64, device=device)
        self.sap_cumulative_sum = wp.zeros(total_elements, dtype=wp.int64, device=device)
        self.sap_sweep_mode = wp.zeros(1, dtype=wp.int32, device=device)
        # Both scans run serially and can share storage. Older Warp versions
        # allocate internally and cannot capture SAP inside conditional bodies.
        self._scan_kwargs = {}
        if hasattr(wp.utils, "array_scan_temp_storage_size"):
            scan_bytes = wp.utils.array_scan_temp_storage_size(total_elements, wp.int64, device)
            self._scan_kwargs["temp_storage"] = wp.empty(scan_bytes, dtype=wp.uint8, device=device)

        # Segment indices for the multi-world segmented sort
        # [0, max_shapes_per_world, 2*max_shapes_per_world, ..., world_count*max_shapes_per_world]
        segment_indices_np = np.array(
            [i * self.max_shapes_per_world for i in range(self.world_count + 1)], dtype=np.int32
        )
        self.segment_indices = wp.array(segment_indices_np, dtype=wp.int32, device=device)

        direction_candidates_np = _default_direction_candidates()
        self.direction_candidates = wp.array(direction_candidates_np, dtype=wp.vec3, device=device)
        self.direction_candidate_count = int(direction_candidates_np.shape[0])
        self.direction_active_index = wp.zeros(1, dtype=wp.int32, device=device)
        self.direction_candidate_cursor = wp.full(1, 1, dtype=wp.int32, device=device)
        self.direction_window_phase = wp.zeros(1, dtype=wp.int32, device=device)
        self.direction_probe_count = wp.zeros(1, dtype=wp.int32, device=device)
        self.direction_hold_count = wp.zeros(1, dtype=wp.int32, device=device)
        self.direction_best_pause = wp.zeros(1, dtype=wp.int32, device=device)
        self.direction_best_score = wp.full(1, np.finfo(np.float32).max, dtype=wp.float32, device=device)
        self.direction_best_index = wp.zeros(1, dtype=wp.int32, device=device)

    def _set_filter_kernels(self, filter_func: Any | None, filter_data_type: Any | None) -> None:
        self._has_custom_filter = filter_func is not None
        if filter_func is None:
            self._kernel = _sap_adaptive_broadphase_kernel if self._adaptive_sweep else _sap_broadphase_kernel
            self._chunked_kernel = _sap_chunked_broadphase_kernel
        else:
            self._kernel = create_sap_broadphase_kernel(
                filter_func,
                filter_data_type,
                adaptive_sweep=self._adaptive_sweep,
            )
            self._chunked_kernel = create_sap_chunked_broadphase_kernel(filter_func, filter_data_type)

    def _sort_projected_intervals(self, device: Devicelike | None) -> None:
        if self.sort_type == "tile" and self.tile_sort_kernel is not None:
            wp.launch_tiled(
                kernel=self.tile_sort_kernel,
                dim=self.world_count,
                inputs=[
                    self.sap_projection_lower,
                    self.sap_sort_index,
                    self.max_shapes_per_world,
                ],
                block_dim=self.tile_block_dim,
                device=device,
                record_tape=False,
            )
        elif self.world_count == 1:
            wp.utils.radix_sort_pairs(
                keys=self.sap_projection_lower,
                values=self.sap_sort_index,
                count=self.max_shapes_per_world,
            )
        else:
            wp.utils.segmented_sort_pairs(
                keys=self.sap_projection_lower,
                values=self.sap_sort_index,
                count=self.world_count * self.max_shapes_per_world,
                segment_start_indices=self.segment_indices,
            )

    def _project_sort_scan(
        self,
        *,
        direction_index: int,
        shape_lower: wp.array[wp.vec3],
        shape_upper: wp.array[wp.vec3],
        shape_gap: wp.array[float],
        shape_displacement: wp.array[wp.vec3],
        sort_axis_displacement_limit: float,
        device: Devicelike | None,
    ) -> None:
        wp.launch(
            kernel=_sap_project_kernel,
            dim=(self.world_count, self.max_shapes_per_world),
            inputs=[
                self.direction_candidates,
                int(direction_index),
                self.direction_active_index,
                shape_lower,
                shape_upper,
                shape_gap,
                shape_displacement,
                sort_axis_displacement_limit,
                self.world_index_map,
                self.world_slice_ends,
                self.max_shapes_per_world,
                self.sap_projection_lower,
                self.sap_projection_upper,
                self.sap_sort_index,
            ],
            device=device,
            record_tape=False,
        )
        self._sort_projected_intervals(device)
        wp.launch(
            kernel=_sap_range_kernel,
            dim=(self.world_count, self.max_shapes_per_world),
            inputs=[
                self.world_slice_ends,
                self.max_shapes_per_world,
                self.sap_projection_lower,
                self.sap_projection_upper,
                self.sap_sort_index,
                self.sap_range,
            ],
            device=device,
            record_tape=False,
        )
        wp.utils.array_scan(self.sap_range, self.sap_cumulative_sum, True, **self._scan_kwargs)
        if self._adaptive_sweep:
            wp.launch(
                kernel=_sap_chunk_count_kernel,
                dim=self.sap_range.shape[0],
                inputs=[self.sap_range, self.sap_chunk_count],
                device=device,
                record_tape=False,
            )
            wp.utils.array_scan(self.sap_chunk_count, self.sap_chunk_cumulative_sum, True, **self._scan_kwargs)
            wp.launch(
                kernel=_sap_select_sweep_kernel,
                dim=1,
                inputs=[self.sap_cumulative_sum, int(self.sap_range.shape[0]), self.sap_sweep_mode],
                device=device,
                record_tape=False,
            )

    def update_world_map(
        self,
        shape_world: wp.array[wp.int32],
        shape_flags: wp.array[wp.int32],
        dirty: wp.array[wp.int32],
    ) -> None:
        """Rebuild the per-world shape map on the device when ``dirty[0]`` is set, then clear it.

        Only valid with ``dynamic_world_bound``. Every kernel exits immediately while the map is
        clean, so the call is cheap to keep in a captured graph. A world with more colliding shapes
        than the bound drops the excess and sets an overflow flag.
        """
        n = shape_world.shape[0]
        device = shape_world.device
        wp.launch(
            _world_map_clear_kernel, dim=self.world_count, inputs=[dirty, self._world_shape_counts], device=device
        )
        wp.launch(
            _world_map_count_kernel,
            dim=n,
            inputs=[dirty, shape_world, shape_flags, self.num_regular_worlds, self._world_shape_rank],
            outputs=[self._world_shape_counts],
            device=device,
        )
        wp.launch(
            _world_map_slices_kernel,
            dim=1,
            inputs=[dirty, self._world_shape_counts, self.num_regular_worlds, self._dynamic_world_shape_bound],
            outputs=[self.world_slice_ends, self._world_overflow],
            device=device,
        )
        wp.launch(
            _world_map_scatter_kernel,
            dim=n,
            inputs=[
                dirty,
                shape_world,
                self._world_shape_rank,
                self._world_shape_counts,
                self.num_regular_worlds,
                self.world_slice_ends,
            ],
            outputs=[self.world_index_map],
            device=device,
        )
        wp.launch(_world_map_done_kernel, dim=1, inputs=[dirty], device=device)

    def launch(
        self,
        shape_lower: wp.array[wp.vec3],  # Lower bounds of shape bounding boxes
        shape_upper: wp.array[wp.vec3],  # Upper bounds of shape bounding boxes
        shape_gap: wp.array[float] | None,  # Optional per-shape effective gaps
        shape_collision_group: wp.array[int],  # Collision group ID per box
        shape_world: wp.array[int],  # World index per box
        shape_count: int,  # Number of active bounding boxes
        # Outputs
        candidate_pair: wp.array[wp.vec2i],  # Array to store overlapping shape pairs
        candidate_pair_count: wp.array[int],
        device: Devicelike | None = None,  # Device to launch on
        filter_pairs: wp.array[wp.vec2i] | None = None,  # Sorted excluded pairs
        num_filter_pairs: int | None = None,
        skip_count_zero: bool = False,  # Skip candidate_pair_count.zero_() if already zeroed by the caller
        filter_data: Any | None = None,
        *,
        shape_body: wp.array[int] | None = None,
        body_flags: wp.array[int] | None = None,
        include_static_kinematic_pairs: bool = True,
        shape_displacement: wp.array[wp.vec3] | None = None,
        sort_axis_displacement_limit: float | None = None,
    ) -> None:
        """Launch the sweep and prune broad phase collision detection with per-world segmented sort.

        This method performs collision detection between geometries using a sweep and prune algorithm along a fixed axis.
        It processes each world independently using segmented sort, which is more efficient than global sorting
        when geometries are organized into separate worlds.

        Args:
            shape_lower: Array of lower bounds for each shape's AABB
            shape_upper: Array of upper bounds for each shape's AABB
            shape_gap: Optional array of per-shape effective gaps. If None or empty array,
                assumes AABBs are pre-expanded (gaps = 0). If provided, gaps are added during overlap checks.
            shape_collision_group: Array of collision group IDs for each shape. Positive values indicate
                groups that only collide with themselves (and with negative groups). Negative values indicate
                groups that collide with everything except their negative counterpart. Zero indicates no collisions.
            shape_world: Array of world indices for each shape. Index -1 indicates global entities
                that collide with all worlds. Indices 0, 1, 2, ... indicate world-specific entities.
            shape_count: Number of active bounding boxes to check (not used in world-based approach)
            candidate_pair: Output array to store overlapping shape pairs
            candidate_pair_count: Output array to store number of overlapping pairs found
            device: Device to launch on. If None, uses the device of the input arrays.
            filter_pairs: Optional sorted shape pairs to exclude.
            num_filter_pairs: Number of valid entries in ``filter_pairs``. If None, uses ``filter_pairs.shape[0]``.
            skip_count_zero: If True, skip the internal ``candidate_pair_count.zero_()``.
                The caller guarantees ``candidate_pair_count[0] == 0`` on entry (e.g. when
                the counter was zeroed by a preceding fused kernel).  Defaults to False so
                the launch remains self-contained.
            shape_body: Optional array mapping each shape to its body index. Negative body indices are static shapes.
                Omitting this array disables same-body and immovable-pair filtering for expert callers.
            body_flags: Optional body flag array used to identify kinematic bodies. An empty array is valid for
                an all-static model when ``shape_body`` is provided.
            include_static_kinematic_pairs: Whether to include static-kinematic and kinematic-kinematic pairs.
                Set to false to filter those pairs. Static-static pairs are always filtered.

        The method will populate candidate_pair with the indices of shape pairs whose AABBs overlap
        (with optional margin expansion), whose collision groups allow interaction, and whose worlds are
        compatible (same world or at least one is global). Pairs in filter_pairs (if provided) are excluded.
        The number of pairs found will be written to candidate_pair_count[0].
        """
        max_candidate_pair = candidate_pair.shape[0]
        if not skip_count_zero:
            candidate_pair_count.zero_()

        if device is None:
            device = shape_lower.device

        if shape_count < 0 or shape_count > shape_lower.shape[0]:
            raise ValueError(f"shape_count must be in [0, {shape_lower.shape[0]}], got {shape_count}")

        if shape_count < 2:
            return

        # Warp passes None arrays as zero-sized descriptors to the kernels.
        if shape_displacement is not None and shape_displacement.shape[0] != shape_lower.shape[0]:
            raise ValueError(
                "shape_displacement length must match the shape bounds "
                f"({shape_lower.shape[0]}), got {shape_displacement.shape[0]}"
            )
        if shape_displacement is None:
            shape_displacement = wp.empty(0, dtype=wp.vec3, device=device)
        displacement_limit = -1.0 if sort_axis_displacement_limit is None else float(sort_axis_displacement_limit)

        # Exclusion filter: null array and 0 when not provided or empty
        if filter_pairs is None or filter_pairs.shape[0] == 0:
            filter_pairs_arr = None
            n_filter = 0
        else:
            filter_pairs_arr = filter_pairs
            n_filter = num_filter_pairs if num_filter_pairs is not None else filter_pairs.shape[0]

        total_elements = self.world_count * self.max_shapes_per_world

        search_direction = (
            self.direction_search
            and self.direction_candidate_count > 1
            and self.max_shapes_per_world >= self.direction_search_min_shapes
        )
        self._project_sort_scan(
            direction_index=-1 if search_direction else 0,
            shape_lower=shape_lower,
            shape_upper=shape_upper,
            shape_gap=shape_gap,
            shape_displacement=shape_displacement,
            sort_axis_displacement_limit=displacement_limit,
            device=device,
        )

        # Estimate number of sweep threads
        nsweep_in = int(self.sweep_thread_count_multiplier * total_elements)

        if self._has_custom_filter:
            if filter_data is None:
                raise ValueError("BroadPhaseSAP was constructed with filter_func=...; launch() requires filter_data.")
            kernel_filter_data = filter_data
        else:
            kernel_filter_data = self._empty_filter_data

        wp.launch(
            kernel=self._kernel,
            dim=nsweep_in,
            inputs=[
                shape_lower,
                shape_upper,
                shape_gap,
                shape_displacement,
                shape_collision_group,
                shape_world,
                self.world_index_map,
                self.world_slice_ends,
                self.sap_sort_index,
                self.sap_cumulative_sum,
                int(self.world_count),
                int(self.max_shapes_per_world),
                nsweep_in,
                int(self.num_regular_worlds),
                filter_pairs_arr,
                n_filter,
                shape_body,
                body_flags,
                include_static_kinematic_pairs,
                kernel_filter_data,
            ],
            outputs=[candidate_pair, candidate_pair_count, max_candidate_pair, self.sap_sweep_mode],
            device=device,
            record_tape=False,
        )
        if self._adaptive_sweep:
            wp.launch(
                kernel=self._chunked_kernel,
                dim=nsweep_in,
                inputs=[
                    shape_lower,
                    shape_upper,
                    shape_gap,
                    shape_displacement,
                    shape_collision_group,
                    shape_world,
                    self.world_index_map,
                    self.world_slice_ends,
                    self.sap_sort_index,
                    self.sap_range,
                    self.sap_chunk_cumulative_sum,
                    int(self.world_count),
                    int(self.max_shapes_per_world),
                    nsweep_in,
                    int(self.num_regular_worlds),
                    filter_pairs_arr,
                    n_filter,
                    shape_body,
                    body_flags,
                    include_static_kinematic_pairs,
                    kernel_filter_data,
                ],
                outputs=[candidate_pair, candidate_pair_count, max_candidate_pair, self.sap_sweep_mode],
                block_dim=256,
                device=device,
                record_tape=False,
            )

        if search_direction:
            wp.launch(
                kernel=_sap_update_direction_search_kernel,
                dim=1,
                inputs=[
                    self.sap_cumulative_sum,
                    candidate_pair_count,
                    int(total_elements),
                    int(self.direction_candidate_count),
                    int(self.direction_search_window_size),
                    int(self.direction_search_hold_frames),
                    self.direction_active_index,
                    self.direction_candidate_cursor,
                    self.direction_window_phase,
                    self.direction_probe_count,
                    self.direction_hold_count,
                    self.direction_best_pause,
                    self.direction_best_score,
                    self.direction_best_index,
                ],
                device=device,
                record_tape=False,
            )
