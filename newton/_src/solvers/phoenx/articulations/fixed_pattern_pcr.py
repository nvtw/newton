# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Parallel cyclic reduction for block-tridiagonal PhoenX systems."""

from __future__ import annotations

from ctypes import sizeof

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

BS = 16
E = BS * BS
_REFINEMENT_RELATIVE_TOLERANCE = 1.0e-4

_GET_ARRAY_PTR = "return (uint64_t)arr.data;"


@wp.func_native(_GET_ARRAY_PTR)
def _get_array_ptr(arr: wp.array[wp.float32]) -> wp.uint64: ...
@wp.func
def _offset_ptr(a: wp.array[wp.float32], o: int) -> wp.uint64:
    return _get_array_ptr(a) + wp.uint64(o * wp.static(sizeof(wp.float32._type_)))


@wp.kernel(enable_backward=False)
def _factor_blocks_kernel(level: wp.int32, n: wp.int32, blocks: wp.array[wp.float32], factors: wp.array[wp.float32]):
    i, _lane = wp.tid()
    base = (level * n + i) * wp.int32(E)
    src = wp.array(ptr=_offset_ptr(blocks, base), shape=(BS, BS), dtype=wp.float32)
    dst = wp.array(ptr=_offset_ptr(factors, base), shape=(BS, BS), dtype=wp.float32)
    t = wp.tile_load(src, shape=(BS, BS), storage="shared")
    wp.tile_cholesky_inplace(t)
    wp.tile_store(dst, t)


@wp.kernel(enable_backward=False)
def _reduce_blocks_kernel(
    level: wp.int32,
    stride: wp.int32,
    n: wp.int32,
    segment_begin: wp.array[wp.int32],
    segment_end: wp.array[wp.int32],
    blocks: wp.array[wp.float32],
    lower: wp.array[wp.float32],
    upper: wp.array[wp.float32],
    factors: wp.array[wp.float32],
    alpha_out: wp.array[wp.float32],
    gamma_out: wp.array[wp.float32],
):
    i, _lane = wp.tid()
    begin = segment_begin[i]
    end = segment_end[i]
    base = (level * n + i) * wp.int32(E)
    out = ((level + 1) * n + i) * wp.int32(E)
    bm = wp.array(ptr=_offset_ptr(blocks, base), shape=(BS, BS), dtype=wp.float32)
    bn = wp.array(ptr=_offset_ptr(blocks, out), shape=(BS, BS), dtype=wp.float32)
    ln = wp.array(ptr=_offset_ptr(lower, out), shape=(BS, BS), dtype=wp.float32)
    rn = wp.array(ptr=_offset_ptr(upper, out), shape=(BS, BS), dtype=wp.float32)
    ao = wp.array(
        ptr=_offset_ptr(alpha_out, level * n * wp.int32(E) + i * wp.int32(E)), shape=(BS, BS), dtype=wp.float32
    )
    go = wp.array(
        ptr=_offset_ptr(gamma_out, level * n * wp.int32(E) + i * wp.int32(E)), shape=(BS, BS), dtype=wp.float32
    )
    bnew = wp.tile_load(bm, shape=(BS, BS), storage="shared")
    lnew = wp.tile_zeros(shape=(BS, BS), dtype=wp.float32, storage="shared")
    rnew = wp.tile_zeros(shape=(BS, BS), dtype=wp.float32, storage="shared")
    az = wp.tile_zeros(shape=(BS, BS), dtype=wp.float32, storage="shared")
    gz = wp.tile_zeros(shape=(BS, BS), dtype=wp.float32, storage="shared")
    if i - stride >= begin:
        lm = wp.array(ptr=_offset_ptr(lower, base), shape=(BS, BS), dtype=wp.float32)
        fb = wp.array(
            ptr=_offset_ptr(factors, (level * n + i - stride) * wp.int32(E)), shape=(BS, BS), dtype=wp.float32
        )
        rm = wp.array(ptr=_offset_ptr(upper, (level * n + i - stride) * wp.int32(E)), shape=(BS, BS), dtype=wp.float32)
        ll = wp.array(ptr=_offset_ptr(lower, (level * n + i - stride) * wp.int32(E)), shape=(BS, BS), dtype=wp.float32)
        lt = wp.tile_load(lm, shape=(BS, BS))
        ft = wp.tile_load(fb, shape=(BS, BS))
        at = wp.tile_transpose(lt)
        wp.tile_lower_solve_inplace(ft, at)
        wp.tile_upper_solve_inplace(wp.tile_transpose(ft), at)
        az = wp.tile_transpose(at)
        wp.tile_matmul(az, wp.tile_load(rm, shape=(BS, BS)), bnew, alpha=-1.0)
        wp.tile_matmul(az, wp.tile_load(ll, shape=(BS, BS)), lnew, alpha=-1.0)
    if i + stride < end:
        rm = wp.array(ptr=_offset_ptr(upper, base), shape=(BS, BS), dtype=wp.float32)
        fb = wp.array(
            ptr=_offset_ptr(factors, (level * n + i + stride) * wp.int32(E)), shape=(BS, BS), dtype=wp.float32
        )
        lm = wp.array(ptr=_offset_ptr(lower, (level * n + i + stride) * wp.int32(E)), shape=(BS, BS), dtype=wp.float32)
        rr = wp.array(ptr=_offset_ptr(upper, (level * n + i + stride) * wp.int32(E)), shape=(BS, BS), dtype=wp.float32)
        rt = wp.tile_load(rm, shape=(BS, BS))
        ft = wp.tile_load(fb, shape=(BS, BS))
        gt = wp.tile_transpose(rt)
        wp.tile_lower_solve_inplace(ft, gt)
        wp.tile_upper_solve_inplace(wp.tile_transpose(ft), gt)
        gz = wp.tile_transpose(gt)
        wp.tile_matmul(gz, wp.tile_load(lm, shape=(BS, BS)), bnew, alpha=-1.0)
        wp.tile_matmul(gz, wp.tile_load(rr, shape=(BS, BS)), rnew, alpha=-1.0)
    wp.tile_store(bn, bnew)
    wp.tile_store(ln, lnew)
    wp.tile_store(rn, rnew)
    wp.tile_store(ao, az)
    wp.tile_store(go, gz)


# Iterative refinement needs the cancellation accuracy of an FP64 residual,
# while native FP64 products dominate this small kernel on GPUs with limited FP64 throughput.
# Keep the rounded sum in ``hi`` and accumulate both its rounding error and
# the FMA-recovered product error in ``lo``. Explicit CUDA rounding prevents
# compiler contraction from erasing either error term.
@wp.func_native("""
#if defined(__CUDA_ARCH__)
    return __fadd_rn(value, -__fmul_rn(left, right));
#else
    return value - left * right;
#endif
""")
def _compensated_product_hi(value: wp.float32, left: wp.float32, right: wp.float32) -> wp.float32: ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    float product = __fmul_rn(left, right);
    float term = -product;
    float recovered = __fsub_rn(updated, value);
    float sum_error = __fadd_rn(
        __fsub_rn(value, __fsub_rn(updated, recovered)),
        __fsub_rn(term, recovered));
    float product_error = __fmaf_rn(left, right, -product);
    return __fsub_rn(__fadd_rn(error, sum_error), product_error);
#else
    float product = left * right;
    float term = -product;
    float recovered = updated - value;
    float sum_error = (value - (updated - recovered)) + (term - recovered);
    float product_error = fma(left, right, -product);
    return (error + sum_error) - product_error;
#endif
""")
def _compensated_product_lo(
    value: wp.float32,
    error: wp.float32,
    left: wp.float32,
    right: wp.float32,
    updated: wp.float32,
) -> wp.float32: ...


@wp.func
def _subtract_compensated_product(value: wp.vec2f, left: wp.float32, right: wp.float32) -> wp.vec2f:
    updated = _compensated_product_hi(value[0], left, right)
    error = _compensated_product_lo(value[0], value[1], left, right, updated)
    return wp.vec2f(updated, error)


@wp.func
def _row_residual(
    index: wp.int32,
    segment_begin: wp.array[wp.int32],
    segment_end: wp.array[wp.int32],
    blocks: wp.array[wp.float32],
    lower: wp.array[wp.float32],
    upper: wp.array[wp.float32],
    source: wp.array[wp.float32],
    x: wp.array[wp.float32],
) -> wp.float32:
    block = index // wp.int32(BS)
    row = index % wp.int32(BS)
    begin = segment_begin[block]
    end = segment_end[block]
    value = wp.vec2f(source[index], wp.float32(0.0))
    base = block * wp.int32(E) + row * wp.int32(BS)
    for column in range(BS):
        value = _subtract_compensated_product(value, blocks[base + column], x[block * wp.int32(BS) + column])
    if block > begin:
        for column in range(BS):
            value = _subtract_compensated_product(
                value, lower[base + column], x[(block - wp.int32(1)) * wp.int32(BS) + column]
            )
    if block + wp.int32(1) < end:
        for column in range(BS):
            value = _subtract_compensated_product(
                value, upper[base + column], x[(block + wp.int32(1)) * wp.int32(BS) + column]
            )
    return value[0] + value[1]


# The persistent solve below reproduces the former per-level MathDx tile
# launches bit for bit with scalar code: ``tile_matmul`` accumulated each output
# row as an FMA chain in column order starting from zero before subtracting it,
# the lower triangular solve subtracts with FMAs in column order and multiplies
# by the rounded reciprocal of the diagonal, and the transposed upper solve does
# the same in descending column order.
@wp.func_native("return __fmaf_rn(left, right, value);")
def _fma(left: wp.float32, right: wp.float32, value: wp.float32) -> wp.float32: ...


@wp.func_native("return __fsub_rn(value, amount);")
def _sub(value: wp.float32, amount: wp.float32) -> wp.float32: ...


@wp.func_native("return __frcp_rn(value);")
def _reciprocal(value: wp.float32) -> wp.float32: ...


@wp.func_native("return __fmul_rn(left, right);")
def _mul(left: wp.float32, right: wp.float32) -> wp.float32: ...


@wp.func_native("return __shfl_sync(0xffffffffu, value, source, 16);")
def _shuffle_half_warp(value: wp.float32, source: wp.int32) -> wp.float32: ...


@wp.func
def _subtract_block_product(
    value: wp.float32,
    matrix: wp.array[wp.float32],
    matrix_row: wp.int32,
    vector: wp.array[wp.float32],
    vector_offset: wp.int32,
) -> wp.float32:
    accumulated = wp.float32(0.0)
    for column in range(BS):
        accumulated = _fma(matrix[matrix_row + column], vector[vector_offset + column], accumulated)
    return _sub(value, accumulated)


@wp.func
def _reduced_row(
    level: wp.int32,
    n: wp.int32,
    begin: wp.int32,
    end: wp.int32,
    task: wp.int32,
    row: wp.int32,
    alpha: wp.array[wp.float32],
    gamma: wp.array[wp.float32],
    rhs: wp.array[wp.float32],
) -> wp.float32:
    """Reduce row ``row`` of task ``task`` by its two neighbors at ``level``."""
    stride = wp.int32(1) << level
    block = level * n + task
    value = rhs[block * wp.int32(BS) + row]
    if task - stride >= begin:
        value = _subtract_block_product(
            value, alpha, block * wp.int32(E) + row * wp.int32(BS), rhs, (block - stride) * wp.int32(BS)
        )
    if task + stride < end:
        value = _subtract_block_product(
            value, gamma, block * wp.int32(E) + row * wp.int32(BS), rhs, (block + stride) * wp.int32(BS)
        )
    return value


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__syncthreads();
if (threadIdx.x == 0) {
    __threadfence();
    atomicAdd(counter.data, 1);
    while (*((volatile int*)counter.data) < target) {}
    __threadfence();
}
__syncthreads();
#endif
""")
def _grid_barrier(counter: wp.array[wp.int32], target: wp.int32): ...


@wp.func
def _grid_solve(
    block: wp.int32,
    blocks: wp.int32,
    lane: wp.int32,
    generation: wp.int32,
    counter: wp.array[wp.int32],
    reductions: wp.int32,
    n: wp.int32,
    segment_begin: wp.array[wp.int32],
    segment_end: wp.array[wp.int32],
    alpha: wp.array[wp.float32],
    gamma: wp.array[wp.float32],
    factors: wp.array[wp.float32],
    rhs: wp.array[wp.float32],
    x: wp.array[wp.float32],
) -> wp.int32:
    """Reduce the right-hand side through every level and solve the last one.

    Each half warp owns one task. Grid barriers separate the levels; returns the
    barrier generation.
    """
    row = lane % wp.int32(BS)
    half = lane // wp.int32(BS)
    for level in range(reductions - wp.int32(1)):
        for pair in range(block * wp.int32(2), n, blocks * wp.int32(2)):
            task = pair + half
            if task < n:
                rhs[((level + wp.int32(1)) * n + task) * wp.int32(BS) + row] = _reduced_row(
                    level, n, segment_begin[task], segment_end[task], task, row, alpha, gamma, rhs
                )
        generation += wp.int32(1)
        _grid_barrier(counter, generation * blocks)
    last = reductions - wp.int32(1)
    for pair in range(block * wp.int32(2), n, blocks * wp.int32(2)):
        task = pair + half
        active = task < n
        if not active:
            task = pair
        value = _reduced_row(last, n, segment_begin[task], segment_end[task], task, row, alpha, gamma, rhs)
        factor = (reductions * n + task) * wp.int32(E)
        inverse_diagonal = _reciprocal(factors[factor + row * wp.int32(BS) + row])
        solution = wp.float32(0.0)
        for column in range(BS):
            candidate = _mul(value, inverse_diagonal)
            pivot = _shuffle_half_warp(candidate, column)
            if row == column:
                solution = candidate
            if row > column:
                value = _fma(-factors[factor + row * wp.int32(BS) + column], pivot, value)
        value = solution
        for reverse in range(BS):
            column = wp.int32(BS - 1) - reverse
            candidate = _mul(value, inverse_diagonal)
            pivot = _shuffle_half_warp(candidate, column)
            if row == column:
                solution = candidate
            if row < column:
                value = _fma(-factors[factor + column * wp.int32(BS) + row], pivot, value)
        if active:
            x[task * wp.int32(BS) + row] = solution
    return generation


@wp.kernel(enable_backward=False)
def _grid_solve_kernel(
    initialize: wp.bool,
    corrections: wp.int32,
    measure: wp.bool,
    reductions: wp.int32,
    n: wp.int32,
    group_count: wp.int32,
    blocks: wp.int32,
    counter: wp.array[wp.int32],
    task_mechanism: wp.array[wp.int32],
    task_tile: wp.array[wp.int32],
    task_group: wp.array[wp.int32],
    dimensions: wp.array[wp.int32],
    vector_offsets: wp.array[wp.int32],
    permutation: wp.array[wp.int32],
    input_rhs: wp.array[wp.float32],
    segment_begin: wp.array[wp.int32],
    segment_end: wp.array[wp.int32],
    blocks_matrix: wp.array[wp.float32],
    lower: wp.array[wp.float32],
    upper: wp.array[wp.float32],
    alpha: wp.array[wp.float32],
    gamma: wp.array[wp.float32],
    factors: wp.array[wp.float32],
    source: wp.array[wp.float32],
    rhs: wp.array[wp.float32],
    delta: wp.array[wp.float32],
    accumulated: wp.array[wp.float32],
    norms: wp.array[wp.float32],
    refine: wp.array[wp.int32],
):
    """Solve and correct all tasks in one persistent launch.

    With ``initialize`` the grid gathers ``input_rhs`` and solves once. It then
    applies ``corrections`` residual corrections; with ``measure`` the last one
    also records the refinement norms and flags ``refine``. Each block is one
    warp and every block must be resident, since grid barriers separate the
    phases.
    """
    block, lane = wp.tid()
    row = lane % wp.int32(BS)
    half = lane // wp.int32(BS)
    generation = wp.int32(0)
    if initialize:
        for pair in range(block * wp.int32(2), n, blocks * wp.int32(2)):
            task = pair + half
            if task < n:
                mechanism = task_mechanism[task]
                local_row = task_tile[task] * wp.int32(BS) + row
                value = wp.float32(0.0)
                if local_row < dimensions[mechanism]:
                    vector_offset = vector_offsets[mechanism]
                    value = input_rhs[vector_offset + permutation[vector_offset + local_row]]
                source[task * wp.int32(BS) + row] = value
                rhs[task * wp.int32(BS) + row] = value
        generation += wp.int32(1)
        _grid_barrier(counter, generation * blocks)
        generation = _grid_solve(
            block,
            blocks,
            lane,
            generation,
            counter,
            reductions,
            n,
            segment_begin,
            segment_end,
            alpha,
            gamma,
            factors,
            rhs,
            delta,
        )
        for pair in range(block * wp.int32(2), n, blocks * wp.int32(2)):
            task = pair + half
            if task < n:
                accumulated[task * wp.int32(BS) + row] = delta[task * wp.int32(BS) + row]
        generation += wp.int32(1)
        _grid_barrier(counter, generation * blocks)
    for correction in range(corrections):
        for pair in range(block * wp.int32(2), n, blocks * wp.int32(2)):
            task = pair + half
            if task < n:
                index = task * wp.int32(BS) + row
                rhs[index] = _row_residual(
                    index, segment_begin, segment_end, blocks_matrix, lower, upper, source, accumulated
                )
        generation += wp.int32(1)
        _grid_barrier(counter, generation * blocks)
        generation = _grid_solve(
            block,
            blocks,
            lane,
            generation,
            counter,
            reductions,
            n,
            segment_begin,
            segment_end,
            alpha,
            gamma,
            factors,
            rhs,
            delta,
        )
        record = measure and correction == corrections - wp.int32(1)
        for pair in range(block * wp.int32(2), n, blocks * wp.int32(2)):
            task = pair + half
            if task < n:
                index = task * wp.int32(BS) + row
                updated = accumulated[index] + delta[index]
                accumulated[index] = updated
                if record:
                    group = task_group[task]
                    wp.atomic_add(norms, group * wp.int32(2), delta[index] * delta[index])
                    wp.atomic_add(norms, group * wp.int32(2) + wp.int32(1), updated * updated)
        if correction < corrections - wp.int32(1) or measure:
            generation += wp.int32(1)
            _grid_barrier(counter, generation * blocks)
    if measure and block == 0:
        for group in range(lane, group_count, wp.block_dim()):
            correction_squared = norms[group * wp.int32(2)]
            solution_squared = norms[group * wp.int32(2) + wp.int32(1)]
            if correction_squared > wp.float32(
                _REFINEMENT_RELATIVE_TOLERANCE * _REFINEMENT_RELATIVE_TOLERANCE
            ) * wp.max(solution_squared, wp.float32(1.0e-20)):
                wp.atomic_max(refine, 0, wp.int32(1))


@wp.kernel(enable_backward=False)
def _pack_level_zero_kernel(
    task_mechanism: wp.array[wp.int32],
    task_tile: wp.array[wp.int32],
    dimensions: wp.array[wp.int32],
    diagonal_panel: wp.array[wp.int32],
    lower_panel: wp.array[wp.int32],
    matrix: wp.array[wp.float32],
    blocks: wp.array[wp.float32],
    lower: wp.array[wp.float32],
    upper: wp.array[wp.float32],
):
    task, lane = wp.tid()
    mechanism = task_mechanism[task]
    tile = task_tile[task]
    dimension = dimensions[mechanism]
    tile_begin = tile * wp.int32(BS)
    diagonal = wp.array(ptr=_offset_ptr(matrix, diagonal_panel[task] * wp.int32(E)), shape=(BS, BS), dtype=wp.float32)
    block = wp.array(ptr=_offset_ptr(blocks, task * wp.int32(E)), shape=(BS, BS), dtype=wp.float32)
    diagonal_value = wp.tile_zeros(shape=(BS, BS), dtype=wp.float32, storage="shared")
    for iteration in range((E + wp.block_dim() - 1) // wp.block_dim()):
        index = lane + iteration * wp.block_dim()
        if index < wp.int32(E):
            row = index // wp.int32(BS)
            column = index % wp.int32(BS)
            active = tile_begin + row < dimension and tile_begin + column < dimension
            element = wp.float32(0.0)
            if active:
                if row >= column:
                    element = diagonal[row, column]
                else:
                    element = diagonal[column, row]
            elif row == column:
                element = wp.float32(1.0)
            diagonal_value[row, column] = element
    wp.tile_store(block, diagonal_value)
    lower_block = wp.array(ptr=_offset_ptr(lower, task * wp.int32(E)), shape=(BS, BS), dtype=wp.float32)
    value = wp.tile_zeros(shape=(BS, BS), dtype=wp.float32, storage="shared")
    panel = lower_panel[task]
    if panel >= wp.int32(0):
        source = wp.array(ptr=_offset_ptr(matrix, panel * wp.int32(E)), shape=(BS, BS), dtype=wp.float32)
        value = wp.tile_load(source, shape=(BS, BS))
        upper_block = wp.array(
            ptr=_offset_ptr(upper, (task - wp.int32(1)) * wp.int32(E)), shape=(BS, BS), dtype=wp.float32
        )
        wp.tile_store(upper_block, wp.tile_transpose(value))
    wp.tile_store(lower_block, value)


@wp.kernel(enable_backward=False)
def _unpermute_solution_kernel(
    task_mechanism: wp.array[wp.int32],
    task_tile: wp.array[wp.int32],
    dimensions: wp.array[wp.int32],
    vector_offsets: wp.array[wp.int32],
    permutation: wp.array[wp.int32],
    accumulated: wp.array[wp.float32],
    solution: wp.array[wp.float32],
):
    task, row = wp.tid()
    mechanism = task_mechanism[task]
    local_row = task_tile[task] * wp.int32(BS) + row
    if local_row < dimensions[mechanism]:
        vector_offset = vector_offsets[mechanism]
        original = permutation[vector_offset + local_row]
        solution[vector_offset + original] = accumulated[task * wp.int32(BS) + row]


class BlockTridiagonalPCR:
    """Batched, iteratively refined solve for block-tridiagonal panel graphs."""

    def __init__(
        self,
        panel_tables: list[np.ndarray],
        mechanisms: np.ndarray,
        dimensions: tuple[int, ...],
        vector_offsets: np.ndarray,
        permutation: np.ndarray,
        device: wp.DeviceLike,
    ):
        self.device = wp.get_device(device)
        self.mechanisms = np.asarray(mechanisms, dtype=np.int32)
        task_mechanism = []
        task_tile = []
        task_group = []
        diagonal_panel = []
        lower_panel = []
        segment_begin = []
        segment_end = []
        begin = 0
        max_tiles = 0
        for group, mechanism in enumerate(self.mechanisms):
            table = panel_tables[int(mechanism)]
            count = table.shape[0]
            end = begin + count
            max_tiles = max(max_tiles, count)
            for tile in range(count):
                task_mechanism.append(int(mechanism))
                task_tile.append(tile)
                task_group.append(group)
                diagonal_panel.append(int(table[tile, tile]))
                lower_panel.append(int(table[tile, tile - 1]) if tile else -1)
                segment_begin.append(begin)
                segment_end.append(end)
            begin = end
        self.task_count = begin
        self.reductions = max(0, (max_tiles - 1).bit_length())
        self.task_mechanism = wp.array(task_mechanism, dtype=wp.int32, device=self.device)
        self.task_tile = wp.array(task_tile, dtype=wp.int32, device=self.device)
        self.task_group = wp.array(task_group, dtype=wp.int32, device=self.device)
        self.diagonal_panel = wp.array(diagonal_panel, dtype=wp.int32, device=self.device)
        self.lower_panel = wp.array(lower_panel, dtype=wp.int32, device=self.device)
        self.segment_begin = wp.array(segment_begin, dtype=wp.int32, device=self.device)
        self.segment_end = wp.array(segment_end, dtype=wp.int32, device=self.device)
        self.dimensions = wp.array(dimensions, dtype=wp.int32, device=self.device)
        self.vector_offsets = wp.array(vector_offsets, dtype=wp.int32, device=self.device)
        self.permutation = wp.array(permutation, dtype=wp.int32, device=self.device)
        levels = self.reductions + 1
        self.blocks = wp.zeros(levels * self.task_count * E, dtype=wp.float32, device=self.device)
        self.lower = wp.zeros_like(self.blocks)
        self.upper = wp.zeros_like(self.blocks)
        self.factors = wp.zeros_like(self.blocks)
        self.alpha = wp.zeros(self.reductions * self.task_count * E, dtype=wp.float32, device=self.device)
        self.gamma = wp.zeros_like(self.alpha)
        self.rhs = wp.zeros(levels * self.task_count * BS, dtype=wp.float32, device=self.device)
        self.source = wp.zeros(self.task_count * BS, dtype=wp.float32, device=self.device)
        self.delta = wp.zeros_like(self.source)
        self.accumulated = wp.zeros_like(self.source)
        self.needs_refinement = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.refinement_norms = wp.zeros(2 * len(self.mechanisms), dtype=wp.float32, device=self.device)
        # Persistent grid: every block must be resident, so use at most one per SM.
        sm_count = self.device.sm_count if self.device.is_cuda else 1
        self._grid_blocks = max(1, min((self.task_count + 1) // 2, sm_count))
        self._barrier = wp.zeros(1, dtype=wp.int32, device=self.device)

    def compute(self, matrix: wp.array[wp.float32]) -> None:
        """Pack and reduce the current block-tridiagonal matrices."""
        wp.launch_tiled(
            _pack_level_zero_kernel,
            dim=self.task_count,
            block_dim=128,
            inputs=[
                self.task_mechanism,
                self.task_tile,
                self.dimensions,
                self.diagonal_panel,
                self.lower_panel,
                matrix,
                self.blocks,
                self.lower,
                self.upper,
            ],
            device=self.device,
        )
        for level in range(self.reductions):
            wp.launch_tiled(
                _factor_blocks_kernel,
                dim=self.task_count,
                block_dim=128,
                inputs=[level, self.task_count, self.blocks, self.factors],
                device=self.device,
            )
            wp.launch_tiled(
                _reduce_blocks_kernel,
                dim=self.task_count,
                block_dim=128,
                inputs=[
                    level,
                    1 << level,
                    self.task_count,
                    self.segment_begin,
                    self.segment_end,
                    self.blocks,
                    self.lower,
                    self.upper,
                    self.factors,
                    self.alpha,
                    self.gamma,
                ],
                device=self.device,
            )
        wp.launch_tiled(
            _factor_blocks_kernel,
            dim=self.task_count,
            block_dim=128,
            inputs=[self.reductions, self.task_count, self.blocks, self.factors],
            device=self.device,
        )

    def _launch_grid_solve(
        self, initialize: bool, corrections: int, measure: bool, rhs: wp.array[wp.float32] | None = None
    ) -> None:
        self._barrier.zero_()
        wp.launch_tiled(
            _grid_solve_kernel,
            dim=self._grid_blocks,
            block_dim=32,
            inputs=[
                initialize,
                corrections,
                measure,
                self.reductions,
                self.task_count,
                len(self.mechanisms),
                self._grid_blocks,
                self._barrier,
                self.task_mechanism,
                self.task_tile,
                self.task_group,
                self.dimensions,
                self.vector_offsets,
                self.permutation,
                rhs if rhs is not None else self.source,
                self.segment_begin,
                self.segment_end,
                self.blocks,
                self.lower,
                self.upper,
                self.alpha,
                self.gamma,
                self.factors,
                self.source,
                self.rhs,
                self.delta,
                self.accumulated,
                self.refinement_norms,
                self.needs_refinement,
            ],
            device=self.device,
        )

    def _refine_twice(self) -> None:
        """Apply two additional mixed-precision residual corrections."""
        self._launch_grid_solve(False, 2, False)

    def solve(
        self,
        rhs: wp.array[wp.float32],
        solution: wp.array[wp.float32],
        *,
        refine: bool = True,
    ) -> None:
        """Solve the block systems, optionally omitting residual refinement.

        The unrefined path still performs the complete parallel cyclic
        reduction. It is intended for conservative intermediate projections
        that are followed by a fully refined solve.
        """
        self.reduce(rhs, refine=refine)
        self.finish(solution, refine=refine)

    def reduce(self, rhs: wp.array[wp.float32], *, refine: bool = True) -> None:
        """Run the unconditional reduction and corrections of :meth:`solve`.

        Contains no conditional graph nodes, so it may run on a forked stream.
        """
        if refine:
            self.needs_refinement.zero_()
            self.refinement_norms.zero_()
        self._launch_grid_solve(True, 2 if refine else 0, refine, rhs)

    def finish(self, solution: wp.array[wp.float32], *, refine: bool = True) -> None:
        """Apply conditional refinement and write the solution of :meth:`reduce`."""
        if refine:
            if self.device.is_capturing and wp.is_conditional_graph_supported():
                wp.capture_if(self.needs_refinement, on_true=self._refine_twice)
            else:
                self._refine_twice()
        wp.launch(
            _unpermute_solution_kernel,
            dim=(self.task_count, BS),
            inputs=[
                self.task_mechanism,
                self.task_tile,
                self.dimensions,
                self.vector_offsets,
                self.permutation,
                self.accumulated,
                solution,
            ],
            device=self.device,
        )


__all__ = ["BlockTridiagonalPCR"]
