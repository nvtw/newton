# PhoenX Warp Native Extensions

PhoenX uses `wp.func_native` only where Warp does not expose the CUDA primitive
or where a very small bounds-check-free helper has been measured on hot paths.
Keep new native snippets tiny, GPU-scoped, and documented here.

## Synchronization Intrinsics

- `helpers.lane_collectives.sync_block`, `sync_lanes` and `sync_lane_mask`:
  wrap `__syncthreads()`, `__syncwarp()` and `__syncwarp(mask)` for kernels
  whose block- or lane-local phases cannot be expressed with a Warp builtin,
  such as the fast-tail, one-launch and articulation kernels. Their block
  sizes are kept at an integer number of 32-lane groups so the
  synchronization scope is explicit.
- `helpers.grid_barrier.grid_sync` and `grid_last_block`: a software grid
  barrier and last-block election for the one-launch single-world sweep, whose
  blocks must all be co-resident. `grid_sync_snippet` builds the barrier from
  a block-level sync statement, for variants that join only some of a block's
  threads with a named hardware barrier.

## Lane Vote and Shuffle Intrinsics

- `helpers.lane_collectives.lane_ballot`, `shuffle_lane_float`,
  `shuffle_lane_int`, `subgroup_shuffle_float`, `subgroup_shuffle_vec3` and
  `masked_shuffle_spatial`: shuffles and votes over all 32 lanes, an aligned
  subgroup, or a masked lane group. The one-warp reduced and dense contact
  solvers use full-lane shuffles instead of `tile_from_thread` shared-memory
  broadcasts and their block barriers; the cooperative contact and bilateral
  joint solves exchange rows within subgroups.

## Bit Operations

- `graph_coloring_common._lowest_set_bit`: wraps CUDA `__ffsll()` for greedy
  coloring's 64-bit free-color mask. The intrinsic did not materially change
  performance, but keeps the first-set-bit operation direct and readable.

## Raw Array Accessors

- `helpers.array_access.read1d_i32`, `read2d_f32`, and `write2d_f32`: raw
  pointer accessors for contiguous hot arrays when the caller has already
  proven indices in range. They avoid Warp's bounds-check wrapper and add
  `__restrict__` to help nvcc alias analysis. Do not use them for mutable PGS
  state unless the same kernel never writes the same storage through another
  path.
- `helpers.array_access.float_array_ptr` and `float_array_offset_ptr`: the
  address of a contiguous `float32` array (element), for in-kernel
  `wp.array(ptr=...)` views of panel tiles in the fixed-pattern Cholesky.

## Timing

- `timer.read_global_timer_ns`: reads CUDA `%globaltimer` for optional
  per-constraint profiling. This is GPU-only instrumentation and should stay
  off the default hot path.

## Block Reductions

- `rl_training.kernels._grad_sumsq_blocks_native`: performs a deterministic
  shared-memory block reduction for optimizer gradient clipping and Muon
  normalization. Warp's tile reduction was measured slower for these flat,
  device-wide arrays; CPU and non-contiguous arrays keep the Warp fallback.
