# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Software grid barrier for persistent kernels whose blocks are all co-resident.

The barrier only terminates when every participating block is resident on the
device at once; the launch must size its grid accordingly.
"""

from __future__ import annotations

import warp as wp

__all__ = [
    "grid_last_block",
    "grid_sync",
    "grid_sync_snippet",
]


def grid_sync_snippet(block_sync: str) -> str:
    """Return the CUDA body of a software grid barrier for co-resident blocks.

    ``state[0]`` counts arrivals and ``state[1]`` is the generation. After
    ``block_sync`` joins a block's participating threads, its thread 0 arrives
    and spins until the last block arrives; a second ``block_sync`` holds the
    block's other threads until then. The fences around the arrival give the barrier
    release/acquire semantics at GPU scope (the pattern of
    ``cooperative_groups::grid_group::sync``), so plain loads after the barrier
    observe every store issued before it by any block.

    Args:
        block_sync: CUDA statement that synchronizes the participating threads
            of one block, such as ``__syncthreads();`` or a named
            ``barrier.sync``.
    """
    return f"""
#if defined(__CUDA_ARCH__)
{block_sync}
if (threadIdx.x == 0) {{
    int* count = (int*)state.data;
    volatile int* generation = count + 1;
    const int seen = *generation;
    __threadfence();
    if (atomicAdd(count, 1) == num_blocks - 1) {{
        atomicExch(count, 0);
        __threadfence();
        atomicAdd((int*)generation, 1);
    }} else {{
        unsigned int backoff = 8;
        while (*generation == seen) {{
#if __CUDA_ARCH__ >= 700
            __nanosleep(backoff);
#endif
            backoff = backoff < 128 ? 2 * backoff : 128;
        }}
    }}
    __threadfence();
}}
{block_sync}
#endif
"""


@wp.func_native(grid_sync_snippet("__syncthreads();"))
def grid_sync(state: wp.array[wp.int32], num_blocks: wp.int32):
    """Wait until all ``num_blocks`` co-resident blocks of the grid arrive.

    ``state`` holds at least two zero-initialized words; see
    :func:`grid_sync_snippet`.
    """
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__syncthreads();
int last = 0;
if (threadIdx.x == 0) {
    int* exits = (int*)state.data + 2;
    __threadfence();
    if (atomicAdd(exits, 1) == num_blocks - 1) {
        atomicExch(exits, 0);
        __threadfence();
        last = 1;
    }
}
return last;
#else
return 1;
#endif
""")
def grid_last_block(state: wp.array[wp.int32], num_blocks: wp.int32) -> wp.int32:
    """Return 1 on thread 0 of the last of ``num_blocks`` blocks to call this, else 0.

    Counts exits in ``state[2]`` and resets it for the next launch; every block
    has passed its preceding reads once the last block sees 1.
    """
    ...
