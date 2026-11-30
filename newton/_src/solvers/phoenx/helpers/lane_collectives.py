# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Thread-block barriers and lane collectives as ``wp.func_native`` helpers.

A *lane* is one of the 32 threads of a CUDA warp (the hardware unit, not the
Warp library); "all lanes" below means the caller's 32 lanes. A *subgroup* is
an aligned power-of-two run of lanes. Every helper compiles to a no-op, or returns its
input, on the CPU, where each block holds a single thread.
"""

from __future__ import annotations

import warp as wp

__all__ = [
    "lane_ballot",
    "masked_shuffle_spatial",
    "shuffle_lane_float",
    "shuffle_lane_int",
    "subgroup_shuffle_float",
    "subgroup_shuffle_vec3",
    "sync_block",
    "sync_lane_mask",
    "sync_lanes",
]


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__syncthreads();
#endif
""")
def sync_block():
    """Barrier for all threads of the calling block (``__syncthreads``)."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__syncwarp();
#endif
""")
def sync_lanes():
    """Synchronize all lanes (``__syncwarp``)."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__syncwarp(mask);
#endif
""")
def sync_lane_mask(mask: wp.uint32):
    """Synchronize the lanes whose bits are set in ``mask``; the caller's bit must be set."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    return (int)__ballot_sync(0xffffffffu, value);
#else
    return value ? 1 : 0;
#endif
""")
def lane_ballot(value: wp.bool) -> wp.int32:
    """Return the bit mask of all lanes whose ``value`` is true."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    return __shfl_sync(0xffffffffu, value, source);
#else
    return value;
#endif
""")
def shuffle_lane_float(value: wp.float32, source: wp.int32) -> wp.float32:
    """Return ``value`` of lane ``source``; all lanes must call this together."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    return __shfl_sync(0xffffffffu, value, source);
#else
    return value;
#endif
""")
def shuffle_lane_int(value: wp.int32, source: wp.int32) -> wp.int32:
    """Return ``value`` of lane ``source``; all lanes must call this together."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    unsigned int mask = (0xffffffffu >> (32 - width)) << (threadIdx.x & (32 - width));
    return __shfl_sync(mask, value, source, width);
#else
    return value;
#endif
""")
def subgroup_shuffle_float(value: wp.float32, source: wp.int32, width: wp.int32) -> wp.float32:
    """Return ``value`` of lane ``source`` of the caller's aligned ``width``-lane subgroup.

    ``width`` must be a power of two no larger than 32; every lane of the
    subgroup must call this together.
    """
    ...


@wp.func
def subgroup_shuffle_vec3(value: wp.vec3f, source: wp.int32, width: wp.int32) -> wp.vec3f:
    """Component-wise :func:`subgroup_shuffle_float` of a ``vec3f``."""
    return wp.vec3f(
        subgroup_shuffle_float(value[0], source, width),
        subgroup_shuffle_float(value[1], source, width),
        subgroup_shuffle_float(value[2], source, width),
    )


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    wp::spatial_vector result;
    for (int component = 0; component < 6; ++component) {
        result[component] = __shfl_sync(mask, value[component], source_lane, width);
    }
    return result;
#else
    return value;
#endif
""")
def masked_shuffle_spatial(
    value: wp.spatial_vector,
    source_lane: wp.int32,
    width: wp.int32,
    mask: wp.uint32,
) -> wp.spatial_vector:
    """Return ``value`` of lane ``source_lane`` of the caller's ``width``-lane group in ``mask``."""
    ...
