# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Raw-pointer ``wp.func_native`` accessors for hot Warp array reads/writes.

Warp's bounds-checked indexing compiles to a strided load with a
debug-build range assert and a cached load / store wrapper. For the
inner loops in the constraint-container accessors and CSR dispatchers
we only ever touch contiguous buffers with proven in-range indices,
where the range check adds nothing. These helpers drop the bounds
check by casting ``arr.data`` directly and indexing flat memory.

The 2D row pitch is read straight from ``arr.shape.dims[1]``
(elements per row), which matches Warp's contiguous row-major layout.
Callers must therefore only pass contiguous, non-padded arrays.

The cast also marks the underlying pointer ``__restrict__``, which
helps nvcc avoid conservative aliasing around these scalar accesses.
These helpers do not force a separate ``__ldg`` path; keep new uses to
buffers whose indexing and aliasing have been checked in the calling
kernel. In particular, mutable PGS state should not be routed through
a read-only helper unless the kernel never writes that same storage.

GPU-only -- ``func_native`` snippets have no CPU fallback.
"""

from __future__ import annotations

from ctypes import sizeof

import warp as wp

__all__ = [
    "read1d_i32",
    "read2d_f32",
    "read2d_vec4f",
    "write2d_f32",
    "write2d_vec4f",
]


_READ1D_I32_SNIPPET = """
    const int* __restrict__ p = (const int*)arr.data;
    return p[i];
"""

_READ2D_F32_SNIPPET = """
    const float* __restrict__ p = (const float*)arr.data;
    return p[i * arr.shape.dims[1] + j];
"""

_READ2D_VEC4F_SNIPPET = """
#if defined(__CUDA_ARCH__)
    const float4* __restrict__ p = (const float4*)((const float*)arr.data + i * arr.shape.dims[1] + j);
    const float4 v = *p;
    return wp::vec4(v.x, v.y, v.z, v.w);
#else
    const float* p = (const float*)arr.data + i * arr.shape.dims[1] + j;
    return wp::vec4(p[0], p[1], p[2], p[3]);
#endif
"""

_WRITE2D_F32_SNIPPET = """
    float* __restrict__ p = (float*)arr.data;
    p[i * arr.shape.dims[1] + j] = v;
"""


@wp.func_native(_READ1D_I32_SNIPPET)
def read1d_i32(arr: wp.array[wp.int32], i: wp.int32) -> wp.int32:
    """Bounds-check-free read of ``arr[i]`` for a contiguous 1D
    ``int32`` array. Caller is responsible for keeping ``i`` in-range."""
    ...


@wp.func_native(_READ2D_F32_SNIPPET)
def read2d_f32(arr: wp.array2d[wp.float32], i: wp.int32, j: wp.int32) -> wp.float32:
    """Bounds-check-free read of ``arr[i, j]`` for a contiguous 2D
    ``float32`` array. Caller is responsible for keeping ``(i, j)``
    in-range."""
    ...


@wp.func_native(_READ2D_VEC4F_SNIPPET)
def read2d_vec4f(arr: wp.array2d[wp.float32], i: wp.int32, j: wp.int32) -> wp.vec4f:
    """Bounds-check-free single 16-byte read of ``arr[i, j:j + 4]`` for a
    contiguous 2D ``float32`` array. The caller keeps the four elements
    in range and the element offset ``i * arr.shape[1] + j`` a multiple
    of four."""
    ...


@wp.func_native(_WRITE2D_F32_SNIPPET)
def write2d_f32(arr: wp.array2d[wp.float32], i: wp.int32, j: wp.int32, v: wp.float32):
    """Bounds-check-free write of ``v`` to ``arr[i, j]`` for a
    contiguous 2D ``float32`` array. Caller is responsible for keeping
    ``(i, j)`` in-range."""
    ...


_WRITE2D_VEC4F_SNIPPET = """
#if defined(__CUDA_ARCH__)
    float4* __restrict__ p = (float4*)((float*)arr.data + i * arr.shape.dims[1] + j);
    *p = make_float4(v[0], v[1], v[2], v[3]);
#else
    float* p = (float*)arr.data + i * arr.shape.dims[1] + j;
    p[0] = v[0];
    p[1] = v[1];
    p[2] = v[2];
    p[3] = v[3];
#endif
"""


@wp.func_native(_WRITE2D_VEC4F_SNIPPET)
def write2d_vec4f(arr: wp.array2d[wp.float32], i: wp.int32, j: wp.int32, v: wp.vec4f):
    """Bounds-check-free single 16-byte write of ``v`` to ``arr[i, j:j + 4]``
    for a contiguous 2D ``float32`` array, with the alignment contract of
    :func:`read2d_vec4f`."""
    ...


@wp.func_native("""return (uint64_t)arr.data;""")
def float_array_ptr(arr: wp.array[wp.float32]) -> wp.uint64:
    """Address of the first element of ``arr``, for building in-kernel ``wp.array(ptr=...)`` views."""
    ...


@wp.func
def float_array_offset_ptr(arr: wp.array[wp.float32], start: int) -> wp.uint64:
    """Address of element ``start`` of the contiguous ``float32`` array ``arr``."""
    return float_array_ptr(arr) + wp.uint64(start * wp.static(sizeof(wp.float32._type_)))
