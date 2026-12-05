# PhoenX Performance Notes

This file records current performance conclusions. Keep only reproducible wins,
constraints that affect future work, and rejected ideas likely to be retried.
Detailed experiment histories belong in benchmark output, not here.

## Measurement rules

- Compare identical scenes, contact policy, substeps, iterations, capture mode,
  and settled workload. Report contact counts when PGS ordering can change the
  manifold.
- Separate kernel, captured-frame, physics-step, learner-update, and
  wall-to-quality results.
- Reverse A/B order, warm up, and repeat. Small single-session differences are
  often thermal noise.
- Treat modeled bandwidth as a lower bound unless hardware counters were used.
- Preserve deterministic graph replay and run analytical/trajectory tests after
  arithmetic or scheduling changes.

## Current architecture conclusions

- Production G1 is latency- and dependency-bound. Sparse articulation and
  contact traversals dominate; tensor throughput and peak DRAM bandwidth do not.
- Recent production counters show only 4--10 useful bytes per 32-byte sector,
  but dependent L1TEX waits account for 53--75% of issue gaps and eligible warps
  remain 0.17--0.57 per scheduler. Wider storage alone is not a solution.
- Tree depth and sparse parent/child reuse limit reduced-coordinate kernels.
  More occupancy, fewer launches, or fewer bytes can regress by increasing live
  state, code size, or dependency latency.
- Optimizations must be evaluated end to end. Graph leapfrogging can hide learner
  gains behind rollout, and faster isolated kernels may not improve training.

## Key decisions

| Area | Change | Evidence / constraint |
| --- | --- | --- |
| Launches | Select lean Warp launch bounds only for kernels proven safe | Avoid blanket launch changes. |
| Contacts | FP16x2 immutable packed contact rows | Removed in `b374c0c4e`; the roughly 1% training gain did not justify the extra path. Production rows are FP32. |
| Contacts | Register-resident generalized contact delta | Removes unnecessary global staging. |
| Reduced contacts | SM-scaled patch-solve launch bound | Select only above 24 one-warp blocks per SM. Prepare solve uses 92 -> 80 registers with no spills. Stabilized G1 A/B improves 8K worlds 3.1% and 32K worlds 1.15%; 1K retains the original binary. |
| Reduced contacts | Deterministic packed same-articulation point rows | Replaces the world-serial self-contact fallback with a fixed-order two-wrench ABA response. A 4,096-world Humanoid fixed-FlashSAC run improved from about 65.4k to 271.3k transitions/s and reached the sustained walking gate in 83.0 s of training; the previous fixed-policy run needed 375.8 s. |
| G1 RL | Mask observation work after reset | Safe because reset worlds discard the omitted values. |
| Collision | Statically omit provably empty GJK/MPR stages | Topology-selected; no runtime branch. |
| Collision | Compact primitive-contact sort keys | Lossless key/tiebreak contract. |
| Inertia | Symmetric-packed body and reduced inertia | Preserve exact unpacking and alignment. |
| Reduced ABA | Remove unused inertia stores; parallel momentum capture | Retained by full physics tests. |
| Reduced contacts | Topology-selected packed gather and recomputed path ``Jacobi``an | Better than resident/path-sparse row storage. |
| Reduced contacts | Warp-shuffle scalar broadcasts in one-warp contact solves | Removes shared-tile barriers without changing arithmetic. Point-contact G1 improved about 2.82% end to end. |
| Reduced contacts | Scalar 1-DOF patch-row traversal | Avoids six-wide temporary work for common revolute/prismatic joints. Five-sample G1 mean +0.88%, median +1.05%; mixed-width rows remain bitwise equal. |
| Coloring | Deterministic per-world greedy/direct endpoint ownership | Large gain for many small worlds; retain fallback above 64 colors. |
| Scheduling | Adaptive threads per world and block-world scheduler | Select by workload; no universal scheduler wins. |
| Solver | Fast-tail specializations, zero velocity-iteration support, per-substep inertia refresh | Required correctness/performance behavior. |
| Contact preparation | Defer tangent effective masses after sticky rejection | Avoid work for rejected rows. |
| Soft bodies | Drop the unused fourth tet vertex from contact coloring | Keep eight-endpoint capacity for other interactions. |
| Coloring | `wp.capture_while` greedy MIS loop | Default for the applicable single-world path. |
| Reduced factor | DOF-type split | About +2.82% physics in the measured production case. |
| SDF | Reuse accepted edge endpoints | Retained after parity tests. |
| Direct equalities | COM-centered, diagonally equilibrated RCM/LLT with compact symbolic panels, precomputed numerical traversal and factor-task addresses, cooperative narrow factors, an atomic ticket queue, and topology-selected panel/worker sizes | At 5 substeps x 2 iterations, driven direct solves reach about 3,273 FPS for 8 links, 1,840 FPS for 20, and 619 FPS for 100 at 10,000:1 mass ratio. The first two exceed recorded legacy PGS throughput; 100 links retains about 40% while reducing anchor error about 1,924x. Symbolic traversal plus the narrow factor raises 100-link throughput about 86% (332 -> 619 FPS) and a heterogeneous 42-mechanism solve about 26% (952 -> 1,204 FPS). On an RTX PRO 6000 Blackwell, ticket claiming and immutable task addresses raise the 2,000-world DR Legs example from 10.2 to about 114.3 FPS using 16-row panels and 64-thread workers. Deterministic product tasks and fixed-order reductions raise the five-substep Hoberman mechanism from 42.9 to 67.8 FPS; it stores 539 of 1,953 possible lower panels plus 9.20 MiB for 2,354 structurally present products. Topology selection omits that scratch for mechanism fleets, retaining 114.1 FPS at 2,000 DR Legs worlds. The 100-link tree stays on 16-row panels and measures about 678 FPS. A 2.5-epsilon floor on acyclic full-rank structural rows reduces 100-link cantilever sag from 35.8 to 5.05 cm without changing the kernel graph; dynamic and cyclic rows retain the conservative floor, while redundant mechanisms keep their separate square-root-epsilon floor. A unified masked triangular kernel now handles one-panel, aligned, and partial mechanisms in one launch; only a partial upper-triangular tail is solved serially within its owning block. Against the prior specialized solves, 256 two-link mechanisms improve from 2,197 to 2,613 FPS, a heterogeneous 164-mechanism batch from 1,344 to 1,637 FPS, a 100-link chain from 835 to 850 FPS, and 2,000-world DR Legs from 115.3 to 121.2 FPS. Five-substep Hoberman remains 67.8 FPS because its denser symbolic graph already selects the product-factor and push-solve queues. |
| Joint inequalities | Keep only compact descriptor and diagnostic state in the production joint column | Removing obsolete bilateral Schur caches and projector runtime geometry reduces the column from 116 to 35 dwords, deletes a marker launch and redundant compile-time specializations, and skips duplicate drive and reaction writes. Analytical joint/D6, drive, direct-contact, and projected-tree momentum tests pass. |
| D6 inequality consolidation | Route native BALL and classified D6 inequalities through common six-axis rows, then remove the legacy angular and scalar axial implementations | Deletes duplicate preparation, warm-start, iteration, per-column cache state, and seven obsolete adapter uploads. The common representation removes the legacy D6 mode classifier; together with projector cleanup the production joint column is 35 dwords. Common rows retain paired impulses and support limits, speed caps, friction, and per-axis MuJoCo slip regularization, including live property refresh. Valid noncanonical cylindrical- and planar-shaped axis layouts fall back to generic complement rows instead of being rejected. Three-axis angular rows use reciprocal coordinate gradients at full rank and the Moore-Penrose minimum-norm map at gimbal lock, shared with inverse kinematics. |
| D6 inequality ownership | Build common D6 rows independently of the direct equality system | Projected full-coordinate modes now retain D6 limits and live property updates without falling back to mode-specific scalar rows; wrench diagnostics include the exact common-row reactions. |
| RL rollout | FP32 cuBLAS for large dense contractions | 8192x91x128: 0.0287 -> 0.0082 ms; 8192x256x384: 0.3467 -> 0.0402 ms; about +1.82% matched training throughput. |
| RL optimizer | cuBLAS Muon Gram contractions | Bounded update trace 43.9 -> 27.6 ms; same-session update graphs 98.18 -> 95.30 ms. |
| RL recurrence | Four-step sparse FP32 checkpoints with register recomputation | MinGRU forward 53.2 -> 43.9 us; backward neutral at 110.9 -> 111.2 us; randomized reset-boundary outputs and gradients are bitwise exact. |
| RL activations | BF16 MinGRU projection slabs with FP32 recurrence/accumulation | Production storage 151.0 -> 75.5 MB; isolated forward/backward 0.776 -> 0.730 ms; full A/B/B/A 1.887M -> 1.902M samples/s. Seed 42 passed the 131.072M-sample frozen gate. |
| Diagnostics | Fixed-order rollout reductions | Deterministic and much faster than contended atomics at production scale. |

## Frictionless temporal contacts

On the 120 Hz Colibri scene, omit friction-patch construction and solving only
when both friction coefficients are zero. Keep normal rows and their paired
common-point impulses unchanged; preserve material keys so friction returning
rebuilds history. Nsight identifies the ordered temporal sweep as the dominant
cost. A full-minute comparison on RTX PRO 6000 Blackwell reduces physics from
22.581 to 18.846 ms/frame (16.54%), with every body pose and velocity bitwise
equal across all 3,600 frames. The known support-stationarity failure is unchanged.
See `local_studies/colibri/PHOENX_PERFORMANCE_2026_09_17.md` for reproduction,
quality checks, and rejected scalar/unrolled loading experiments.

Compact live-group history, ordered parallel normal partitioning, solve-only
anchor lists, and direct normal-impulse views further reduce a fresh paired
full-minute run from 19.441 to 16.176 ms/frame. All 3,600 poses and velocities
match the preceding baseline bitwise; penetration and joint peaks are unchanged.
The same report documents the kernel breakdown and quality measurements.


For the Colibri topology, grouping three graph colors per mass-splitting slab
instead of four exposes seven sweep blocks instead of five. A powered
3,600-frame validation improves 13.9723 to 12.4727 ms/frame while retaining
the fixed 24-substep workload, crank tracking, support, and the penetration and
joint-error gates. A two-color setting is faster but is rejected because it
fails crank tracking. The PhoenX default remains unchanged.

## Kapla tower with Hoberman spheres

Measured 2026-10-03 on an RTX PRO 6000 Blackwell (`example_kapla_hoberman`,
240 captured frames after 60, 4 substeps x 10 iterations, 9 colors plus
overflow, 13,741 bodies, 4,200 block joints, ~259k contact points). Every
retained step reproduces the original trajectory bit for bit:

| Change | FPS |
| --- | --- |
| Baseline | 34.7 |
| Eight-lane cooperative joint blocks in single-world iterate/relax | 49.5 |
| Joint and contact families of a color on disjoint lanes | 63.5 |
| Four-lane ordered contacts in regular colors | 65.2 |
| Direct-equality rows written once (kernel 35.4 -> 20.4 us) | 66.0 |
| Body-pair/interaction-graph sorts limited to used key bits | 66.7 |
| No copy-state lookup for direct colors (`parallel_id < 0`) | 67.3 |
| `__fdividef` in the float32 friction-disk projection (deterministic, not bitwise; worst-case joint/drop/slide errors over 300 frames unchanged) | 70.6 |

Each launch is a single wave, so its time is the slowest per-column chain.
A fixed-state probe of contact-only colors (~12.7 us) attributes ~3 us to
headers and body traffic, ~2 us to point loads and ~7.5 us to point
arithmetic, of which the sliding-friction root solve
(`contact_project_friction_metric`) is ~4.8 us. Capping that solve at two
iterations bounds its end-to-end value at +5.5%.

Rejected: preloading each lane's first point before the ordered chain
(slower, 64.0 vs 65.2 FPS); precomputed joint inverses once families run
concurrently (neutral); a More-Sorensen reciprocal Newton step (+1.3%, but
higher worst-body residual speed in both Kapla scenes); forcing the float32
friction branch (neutral). The joint FP64 chain is hidden behind contacts.

Nsight Compute on two settled iterate launches: 152 registers, no spills,
7-10% achieved occupancy, 89% of cycles without an eligible warp. Stalls are
long scoreboard 30-45%, fixed-latency wait 20-24%, short scoreboard 10-14%,
instruction-cache misses 9-11%. IEEE float32 division was about 14% of
samples, mostly in the friction projection. Module-wide `fast_math` reached
75 FPS but produced NaNs. Fast division at the remaining projection sites
(+0.6%) and hoisting launch-metadata loads (+0.4%, bitwise) were within
noise and not retained.

## Mixed playground: exact mechanisms inside block PGS

`example_mixed_playground` adds 50 standing G1 robots and five bicycle
drivetrains to the Kapla+Hoberman world (one world, all robots colliding).
Local joint blocks cannot hold a G1 (0.05 kg waist link between 3.8 kg and
9.6 kg bodies: it topples, then diverges) or a 120-link chain loop (mm gaps, no
drive). `direct_joint_mask` solves those joints as exact mechanisms between
the `maximal_pgs` color sweeps; the Hoberman joints stay blocks. The bicycle
needs 8 substeps; the scene runs 8 x 5 (same sweeps per frame as 4 x 10).

| Change (RTX PRO 6000 Blackwell) | FPS |
| --- | --- |
| Exact G1/bike mechanisms, solve after every iteration | 13 |
| Block grid instead of task queues for many mechanisms | 15.8 |
| Two exact projections per substep (`direct_joint_projection_passes=2`) | 17.7 |
| Contact chunks of 8 points for drivetrain manifolds | 24.0 |
| No redundant panel factor for PCR-solved mechanisms | 27.0 |
| Unrefined projections before/after contact preparation | 28.2 |
| One exact projection per substep (scene setting) | 29.5 |

Every step keeps all quality checks; the last is trajectory-identical, and
Kapla+Hoberman remains bitwise unchanged at 71 FPS. Rejected: nested-dissection
ordering for cyclic mechanisms (12.8 FPS: the per-mechanism block grid cannot
use the independent subtrees and pays 28% more panels; RCM stays), cutting one
chain joint to make PCR paths (6 cm closure gaps). A refined PCR solve is
about 25-40 launches (three or five 6-level reductions plus residual, update
and norm kernels). Fusing a whole refined solve into one block per mechanism
was slower (27 -> 21.9 FPS, standalone bike 81 -> 53): the 64 barrier steps of
the 16x16 tile substitutions expose L2 latency with only one block per
mechanism. Checking convergence after one correction instead of two was also
slower (27 -> 25.3): most solves need the second pass, and one unconverged
mechanism triggers the conditional passes for all. Solving the chain rings with the
panel Cholesky instead of PCR was slower and less accurate (28.2 -> 23.7 FPS,
standalone bike 81 -> 59, rear sprocket 8.3 vs 13.3 rad/s): the serial
38-tile substitution exceeds PCR's launch cost. An FP64 PCR needs no
refinement (chain tests pass with one pass) and halves the solve cost
(4.4 -> 2.6 ms/frame), but its factorization rises from 1.9 to 6.4 ms/frame
on this 1/64-rate FP64 GPU (26.1 FPS); revisit on full-rate FP64 GPUs. The
cooperative LLT solve (about 40 us per G1-forest solve) is bound by its serial
tile chain, not by the permuted gather (hoisting it: neutral) nor the 16x16
triangular solves (a chained microbenchmark is only 20% slower than matvecs);
32- and 128-thread solve blocks were neutral to slower than 64. Reusing the
substep factor for relax (possible without G1 effort limits) gains only 1.2%.
The overflow partition costs about 1.8x a regular color in iterate and 2.4x in
prepare for 4.5x the columns.

The captured graph (`wp.capture_debug_dot_print`) was a strict chain of 3,205
top-level nodes. Forking the PCR chain reduction onto a side stream beside the
panel-LLT G1 factor and solve raised the playground from 29.5 to 32.4 FPS with
a bitwise-identical trajectory. Warp resolves `capture_if` graphs by stream,
so conditional refinement stays on the main stream after the join.

Module-wide `fast_math` NaNs came from the Coulomb-disk Newton search: at
friction radii below about 1e-19 its squared lengths flush to zero and the
derivative becomes 0/0 (IEEE fails the same way below about 1e-23). Dropping
sliding friction below a 1e-18 radius is bitwise on the default path. With it,
`fast_math` on the single-world iterate kernel gives Kapla+Hoberman 71.0 ->
73.5 FPS and the playground 32.4 -> 33.5 FPS with all quality checks passing.
Also enabling it for prepare and relax cut the minimum bicycle rear-wheel speed
from 16.5 to 3.5 rad/s; on the LLT/PCR modules it was neutral and widened the
chain pin gap (0.06 -> 0.23 mm). Both were rejected.

## Bottling plant island sweeps (2026-11-26)

Full factory (`--filling-room-physics`, frames 600-1200, about 385k contacts,
RTX PRO 6000 Blackwell). The merged island (pasteuriser bed, about 69k
columns in 10 colors of 7-12k mostly five-row bottle columns) and about
200-1,200 small islands (deepest: articulated cases with 15-19 colors) were
swept by two launches per sweep: 102 + 86 us per biased sweep.

Probes of the bed (per-column `clock64`) show each color step is the latency
of its slowest column, not throughput: a worst column of about 10 solved rows
takes 20-25k cycles, of which about 1.5k per row (mostly the coupled
normal/friction projection) and 325 per sliding-friction Newton iteration;
loading row data ahead of the chain changed nothing (latency is arithmetic,
not memory). The small-island pass is the latency of its deepest island.

Both chains now run in one launch: four warps of each 256-thread block sweep
the merged island (grid barrier over those warps only), the other four walk
small islands, claiming them longest first from an atomic cursor (a static
deal over 188 blocks gave a 25- instead of 15-step critical chain). The
hardware barrier ids must be literals; a register id reserves all sixteen
barriers per block and caps residency at one block per SM, which hangs the
grid barrier of kernels that fit several blocks per SM.

| Per frame | Two launches | One launch |
| --- | ---: | ---: |
| Biased sweeps (24) | 4.52 ms | 3.27 ms |
| Relax sweeps (6) | 1.19 ms | 0.74 ms |
| Cached prepare (6) | 0.78 ms | 0.51 ms |
| GPU span | 24.07 ms | 21.99 ms |
| Physics FPS | 40.4-40.7 | 44.6-44.7 |

Bitwise identical (colors are independent sets; per-island color order is
unchanged). The default plant is neutral (68.1 vs 67.7 FPS, frames
600-1800); the Kapla tower benchmark (`bench_phoenx_kapla --mass-splitting
off`, 240 frames) rises from 35.4-35.5 to 46.7-46.8 FPS with identical drift,
speed and contact diagnostics. Merged/island warp splits of 6/2 and 2/6 were equal or slower.
The deepest small island now ends last (136 us vs 116 us for the merged
island in a probed sweep): sharing SMs with the merged warps slows its chain.

Rejected: loading the next row's data ahead of each row (bed: 82 vs 78 us
per merged sweep, and not bitwise); reserving eight whole blocks for the
deepest small islands (45.1 vs 44.6-44.7 FPS, within noise).

## Per-island solver iterations (2026-11-26)

Bodies may request more biased sweeps (`phoenx:solver_iterations`). The
island schedule takes each island's count as the maximum of its dynamic
bodies' requests and `solver_iterations`; the substep runs the largest count
and every later sweep skips islands that are done. Islands are independent
sets, so a stack island follows the all-high trajectory and the rest the
all-low one bit for bit (when the contact spring matches, see below).

Kapla tower (65k columns, merged island) plus four light 17-body spiders
(`maximal_direct`), 7 substeps, RTX PRO 6000 shared with other jobs:

| Schedule | FPS (two runs) | Tower | Spiders |
| --- | --- | --- | --- |
| All 10 | 5.9, 12.3 | reference | -- |
| Tower 10, rest 2 | 24.6, 24.9 | bitwise = all 10 | bitwise = all 2 |
| All 2 | 17.1, 35.6 | 7.3 mm off | reference |

Most of the all-10 cost here is the mechanism-owned contacts, which run
`solver_iterations` sweeps. The contact spring follows `solver_iterations`
(the minimum), because the low-count islands must stay stable: at 4 substeps
the 2-sweep spring is 0.59 pi instead of pi and the tower settles more (max
brick drift 632 vs 24 mm, none fallen); at 7 substeps the step-rate cap
(0.57 pi) makes both springs equal.

## Bottling plant collision passes (2026-11-26)

Same factory and window; two collision passes per frame. Collision-only
timings replay one captured `collide()` on a saved frame-600 state (186k
shapes, 86k active tree leaves, 303k candidate pairs, 386k contacts). Both
changes return a bitwise-identical contact set, sticky match indices included.

| Per pass | Before | After |
| --- | ---: | ---: |
| Tree query (one lane per active leaf and ancestor level) | 660 us | 490 us |
| Mesh midphase (one thread per mesh pair) | 342 us | 161 us |
| `collide()` | 2.48 ms | 2.07 ms |
| Physics FPS (frames 600-1200) | 44.8 | 46.4 |

The midphase pairs are bottles against the pasteuriser deck and guard
meshes: 75k queries finding 0-4 triangles each (53k none), so one tiled
query per warp walked a dozen traversals in sequence.

Measured and not kept: a GJK separation cutoff in the split GJK kernel
(bitwise, neutral: 98% of the 215k separated bottle pairs keep a contact);
aligned (cell-boundary) tree splits (9% fewer node visits, 23.0M -> 20.8M,
for 18 extra launches); sorting leaves larger than 0.5-2 m to their own
subtrees (visits -2.5%); 8-16 narrow-phase blocks per SM instead of 4
(collide -2%, within frame noise). The remaining pass is bound by the
1.9k cylinder-cone overlap refinements (about 600 us tail, worst pairs
in the raycast fallback) and 72k bottle-base-hull vs deck-triangle
contacts at about 320k cycles each (12% in the reducer writes).

## Bottling plant idle lanes (2026-11-26)

Same factory and window (about 385k contacts, 32k dynamic bodies).

The parallel contact prepare gave each column `min(128, chunk)` lanes (64
in the plant). Most columns hold one to five rows, so a warp prepared a few
rows and the second warp of each column only walked the column loop. Eight
lanes per column, as the other per-column passes use, cut the prepare from
189 to 56 us per substep: 47.72 -> 49.42 FPS. Rows are prepared
independently, so any lane count is bitwise identical.

The direct-contact response launched one thread per contact slot, endpoint
and axis (8.6M threads for the 1.44M-slot buffer) only to store six twists
that the mobility kernel read once. Forming them in the mobility kernel
removes 15 launches of 24 us per frame (the mobility kernel grows from 5.3
to 8.9 us) and a 207 MB array: 49.36-49.42 -> 50.32 FPS, bitwise identical.

## Bottling plant step setup (2026-11-27)

Same factory and window (about 286k contacts). Each collision pass spends
about 2.1 ms between the contact sort and the first iterate sweep, a serial
chain of about 250 small kernels plus a side stream that builds the owned
contact schedule. Kernel times in that window are inflated by the side
stream's radix sorts, which share the SMs: the body AABB fan-in measures
33 us there but 2.3 us alone. Microbenchmark a kernel before optimizing it.

Temporal local-drive selection (two union-find passes over joints and all
contact columns) ran every substep, although its inputs change only between
steps. Selecting once per step saves about 44 us per later substep:
58.17-58.34 -> 58.73-59.23 FPS, bitwise identical.

Measured and not kept (bitwise, but frame gains within the 0.5-1% run
noise of this nondeterministic scene):

| Change | Kernel effect | FPS |
| --- | --- | --- |
| Warp-aggregated island census atomics (`_key_columns`, merged island) | 46.8 -> 6.3 us per pass | +0.3% with the next change |
| Candidate pass writes the column resets instead of three capacity fills | -28 us per pass | neutral |
| Skip jointless islands in `joint_project` (merged island has none) | 49 -> 40 us per substep | +0.4% |
| Bounded closest-point query for mesh surface velocities | 47.8 -> 42.0 us per pass | not run |
| Active-prefix sorts in the owned contact schedule | fails: `capture_if` on the schedule's side stream | -- |

Round 7 removed serial launches without changing the trajectory (state
hashes equal on the mechanism and sleeping check scenes):

- The sleeping pass reads island ids only as buckets of atomic
  reductions, so its union-find stops at the component representatives
  instead of canonicalizing them (compaction, a sort by lowest body, id
  rewrite, a sort of bodies by island). Seven fills fold into one reset
  kernel, the island root and forced activity share one launch, and the
  propagate kernel tests the island score directly.
- The CSR locality sort keys elements in id order, so the stable radix
  sort reproduces the element-id tiebreak without its bits: 7 -> 4 passes.
- Smaller folds: island-schedule fills into the root reset, island order
  sort bounded by the color table (3 -> 2 passes), chunk counts in the
  column snapshot, temporal jointed forces in the substep-entry kernel.

The setup window (contact gather to first sweep) shrinks from 1,716 to
1,548 us per collision pass and its main-stream launches from 174 to 127:
58.19/58.74/58.82 -> 59.37/59.56/59.60/59.72 FPS (+1.7%).

After the trims the main stream idles about 90 us per pass at the join of
the owned contact schedule, whose side stream sorts the whole column
capacity (a 38-bit (component, body pair) key in 5 radix passes, then 2
endpoint passes). Keying by component alone (2 passes; column order
already groups each body pair, but the order within a component changes)
measured 59.61/59.53 against 59.59/59.35 FPS, within noise; not kept. The
in-factory trace overstates that path: its sorts share the SMs with the
sleeping pass.

## Bottling plant color-step latency (2026-11-28)

`bench_bottle_bed.py` builds the plant's filling transport alone: a packed
pasteuriser bed of plant bottles on belts (4.9k bodies, 126k contacts at
`--bed 6`), solved by the island sweep as one merged island of 17.8k
columns in 10 colors of 6-9 rows. Nsight Compute on its
`phoenx_iterate_islands` (`profile_bottle_bed_iterate_ncu.sh`, run as
`sudo PYTHON=<venv python> bash ...`; eager frames, since graph-node replay
is unreliable):

- 3.4 of 32 lanes active, 8.8% of warps active, SM and memory throughput
  about 5%, fp64 pipe 0%.
- Stalls: 38% barrier (warps waiting for the slowest lane of a color), 35%
  long scoreboard, 10% wait. Stall samples outside barriers: column prologue
  (owner, sleep guard, body and row headers) 26%, four-row separation tests
  18%, row loads 17%, friction-disk solve 11%.
- Occupancy is not the limit: 150 registers allow one 256-thread block per
  SM, but removing the fp64 friction fallback (117 registers, two blocks per
  SM) left the sweep time bit-for-bit equal.

A color step lasts as long as its slowest lane's chain of dependent loads
and arithmetic, plus the grid barrier. Same grid, no work: one
`_merged_grid_sync` costs 1.3 us; one dependent global-load level costs
about 0.3 us, because the barrier's fence invalidates L1. A bed-6 color step
is about 8 us. Work hardly matters (nsys, one sweep):

| `--bed` | Bodies | Merged columns | Colors | Columns per color | Sweep | Per column |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 m | 4.9k | 17.8k | 10 | 1.8k | 83.5 us | 4.7 ns |
| 12 m | 8.8k | 33.2k | 9 | 3.7k | 88.1 us | 2.7 ns |
| 24 m | 16.6k | 64.0k | 9 | 7.1k | 95.8 us | 1.5 ns |
| 48 m | 32.3k | 125.6k | 10 | 12.6k | 112.6 us | 0.9 ns |

In the plant the iterate time is set instead by eight identical articulated
islands of about 30 columns in 19 colors: a hub body carries about 15
contact columns of 4-27 rows, about 169 rows in series per sweep. There row
arithmetic dominates: a 24-row column alone on one lane (L1-hot, fast math)
takes 1024 cycles per sticking row and 1551 per sliding row, of which the
friction-disk solve took about 460 and 990.

Kept:

| Commit | Change | Effect |
| --- | --- | --- |
| `161866377` | Column owners and the sleep guard's body fields load together; the moving-surface sweep tests owner and guard behind one branch; the first three separation groups' bounds load with the column | Bed iterate -8.4%, plant 60.12 -> 60.44 FPS, bitwise |
| `8072a8d01` | Relaxation tests the first eight rows' separating biases from loads issued together (bit mask) | Bed relax -6%, plant within noise, bitwise |
| `6490fa87d` | Sticking rows try `lambda_old - K^-1 v` with one reciprocal before the disk solve; the float32 solve uses the same cancellation-free form | Sticking row 1024 -> 842 cycles, sliding 1551 -> 1614; error against a float64 minimizer 2.3e-6 -> 5.0e-7 (random blocks), 9.3e-6 -> 6.1e-6 (cone boundary); deterministic, not bitwise |

Measured and not kept:

| Change | Result |
| --- | --- |
| Row loads issued before the separation and relaxation skip tests | Bed iterate +14% (228 -> 259 ms per 120 frames), relax +13% |
| Owner, guard and empty-column skips folded into the sweep without an early return | Bed iterate +13% (229 -> 258 ms), relax -3% |
| Empty-column test added to the single skip branch | Bed iterate +5% (228 -> 241 ms) |
| Sticking shortcut normalized by the block scale (`_fast_div`) | Sticking row -2%, sliding +12% (non-fast-math probe) |
| fp64 friction fallback removed | Equal time; the fp64 path never ran in the bed |

Estimated and not built: dense color packing (a color step is the slowest
lane's chain; packing diverged columns serializes them); a partitioned
(domain-decomposed) Gauss-Seidel with block-local syncs, bounded by the
barrier share of about 16% at bed 6 and with a tiny interior fraction at 26
bodies per block (see the Kapla census below), and order-changing.

Next lever: the hub columns' per-row arithmetic chain (sliding Newton steps
of the friction-disk solve, the impulse application), which bounds the
plant's deepest islands.

## Bottling plant direct-solve chain (2026-11-28)

Same factory and window. Each solver iteration is the island sweep
(about 108 us) followed by about 100 us of other kernels on the main
stream: the direct-equality solves, direct-contact columns, drive
activation, the temporal gap pass (13-15 us) and the sweep entry
(12 us). The direct-equality solve forks the one-panel mechanisms (87,
subgroup solve, 5 us) from the 64 multi-panel ones (54-96 rows, four to
six 16-row panels), whose tiled cooperative solve took 18.8 us: a block
barrier and a dependent global round trip per panel and pass. The main
stream waited for it 46 times per frame.

`44fcb42f3` solves mechanisms of two or more panels and up to 128 rows on
one warp: the lower panels stage in shared memory (rows padded to 17
words), the vector stays in registers, and each column step is a
multiply, a shuffle of the pivot and a multiply-add, with the coefficients
loaded before the shuffle. The plant solve takes 7.2-7.4 us; plant
60.72-60.88 -> 62.46-62.76 FPS, scale 2 44.63 -> 45.76 FPS. Normwise
backward errors are about 1e-9 for both solves; forward errors of
ill-conditioned test factors are the same rounding level
(`test_warp_multi_panel_solves`).

Measured and not kept:

| Change | Result |
| --- | --- |
| Same solve in Warp (dense-tree shared helpers, no native snippet) | 173 instead of 229 lines; 8.9 us alone, 12.4 us beside the subgroup solve; plant 61.80 FPS |
| Per-panel partial sums (tile-solve error structure) | No accuracy gain, 7.4 -> 8.6 us |
| Native staging per element (two shuffles per load) | 10 us of staging alone; one round of warp-uniform panels per group fixes it |
| Warp version with a dynamic panel loop (smaller code) | 11.2 us |
| Temporal gap pass on a 4x larger grid (one column per thread pass) | 13.3 -> 15.2 us per launch |

A probe of one biased sweep (`globaltimer` per island) shows three chains
of nearly equal length: the eight 15-color articulated packer islands
(45-48 columns) end at 104-113 us, the merged pasteuriser bed at 105 us,
and the next two islands (555-639 columns, 9-10 colors) at 82-93 us.
Shortening only the hub columns therefore buys at most about 8 us per
sweep; a per-row cut of the contact solve shortens all three chains.

## Bottling plant per-sweep chain (2026-11-28)

Same factory and window. One steady temporal sweep (nsys, frame 30 of the
captured window): the island sweep (108-116 us), then a serial chain on
the main stream. Gaps are about 0.2 us unless listed.

| Kernel (per sweep) | Before | After |
| --- | ---: | ---: |
| Joint-system flag fill | 0.5 | -- |
| Equality right-hand side | 2.8 | 2.6 |
| Subgroup solve beside the warp solve (8.5 us), then the join | 5.2 + 3.7 | 5.2 + 3.7 |
| Impulse accumulate | 1.0 | in apply |
| Equality apply | 2.9 | 3.2 |
| Contact bias removal, memset node (3.3 us gap) | 1.1 + 3.3 | in solve |
| Owned-contact solve | 11.3 | 16.0 |
| Row reactions, bias restore | 4.6 + 0.8 | in solve |
| Bounded-drive scans (block, exact) | 3.0 + 2.8 | 2.9 + 2.8 |
| Graph conditional (handle kernel, node gap) | 0.7 + 4.9 | 0.7 + 5-6 |
| Temporal gap pass | 14.9 | 12.2 (frame mean) |
| Local-drive microstep snapshot | 4.6 | 4.7 |
| Fused sweep entry | 12.2 | 11.7 |
| Owned warm start: memset node (1.8 us gap), wrench, targets, push, row reactions | 1.8 + 1.7 + 1.8 + 3.2 + 3.7 | 2.2 + 1.8 + 3.5 |
| Chain from sweep end to next sweep | 96 | 84 |

Kept:

| Commit | Change | Effect |
| --- | --- | --- |
| `0e4311193` | With one basis slot per mechanism body, each owned-contact solve block clears its slots, removes and restores the joint bias velocity on its bodies, and adds its rows' joint reactions; the warm-start wrench pass clears the slots and the push pass adds the row reactions; the equality apply pass accumulates the impulses | Plant 62.68/62.61 -> 63.95 FPS, scale 2 45.70 -> 46.40; bitwise (state hashes at frames 100-300); a fused-versus-separate test |
| `004e574a4` | Four lanes per column instead of eight in the temporal gap pass and the relax lever rebase; biased equality solves read a constant activity flag instead of filling one | Gap 13.7 -> 12.2 us, rebase 14.0 -> 11.0 us per launch; plant 64.09, scale 2 46.76 FPS; bitwise |

A false graph conditional costs about 6.5 us: a captured chain of two
1024-thread kernels measures 1.66 us per pair and 8.2 us with a
`wp.capture_if` (always false) between them (`set_conditional_if_handle`
kernel plus about 5 us of node latency). The plant takes 46 per frame, 36 of
them the bounded-drive test after each sweep's owned contacts; only a
schedule change (testing caps less often) removes them.

Measured and not kept:

| Change | Result |
| --- | --- |
| Both bound scans in one launch (a struct per system, rows split by thread) | 5.4 us against 3.0 + 2.8: the two 35-array structs make the launch slow |
| Bound scan over a compact list of bounded rows (2.5k of 36.6k) | 3.2 us per scan, unchanged: the scan is its own load chain |
| Eight lanes per body for the local-drive warm start (bodies carry up to 72 rows) | Standalone pass 8.0 -> 3.7 us, fused entry 11.9 -> 11.6 us; about 0.2%, not bitwise |
| Per-column warm-start sums (gap pass reduces each column, entry gathers one value per column) | Entry 11.6 -> 8.7 us, but the gap pass rose from 12.2 to 20.2 us (eight-lane: 13.7 -> 33.5) |
| Owned-contact row reactions from slot wrenches staged in shared memory | Solve 14.6 -> 13.1 us, 0.3% for 30 duplicated lines |
| Gap pass with two lanes per column; four lanes on a doubled grid | 16.5 us; 12.2 us (no change) |
| Contact prepare with four lanes per column | 38.5 -> 39.6 us |

Without the contact gather the sweep entry takes 6.0 instead of 11.6 us
(timing only); the gather is a dependent chain (entry, column header, rows).
The remaining chain is single-kernel latency: the warp solve (8.5 us), the
owned-contact solve (16 us for about 10 manifolds, mostly its prologue,
epilogue and launch), the conditional, and the gap pass, which moves
about 100 bytes per row.



## Bottling plant collision pair reuse (2026-11-28)

Same factory and window, two collision passes per frame. Collision kernels
per frame (nsys, 60 captured frames):

| Kernel | Default before | Default after | Scale 2 before | Scale 2 after |
| --- | ---: | ---: | ---: | ---: |
| Implicit-tree query | 1016 us | 91 us | 1382 us | 135 us |
| Tree keys, sort, leaves, refit | about 190 us | about 50 us | about 190 us | about 50 us |
| Reuse check and pair pass | -- | 352 us | -- | 445 us |
| Mesh triangle contacts to reducer | 840 us | 856 us | 1432 us | 1439 us |
| Split GJK distance (two kernels) | 639 us | 667 us | 1029 us | 1007 us |
| Manifold | 482 us | 493 us | 667 us | 671 us |
| Mesh triangle midphase | 328 us | 343 us | 448 us | 404 us |
| MPR | 239 us | 255 us | 401 us | 411 us |

A collision pass was 1.59 ms (2.32 ms at scale 2): tree build and query,
then two overlapping chains, the convex pairs (MPR, GJK, manifold) and the
mesh pairs (midphase, triangle contacts, reducer, export), of which the mesh
chain ends about 120 us later, then the 8-pass contact sort and the match.
Now a pass that rebuilds takes 1.44 ms and one that reuses 1.22 ms.

Kept (`BroadPhaseImplicitTree(pair_reuse_slack=)`, plant 1 mm): a tree
build bounds each shape's sweep over this pass and three more, plus the
slack, and keeps the pairs of overlapping bounds. Each pass checks every
leaf against its kept bound. Leaves that left it, started colliding or woke
are listed (up to 512) and test their current bound against the kept
bounds of the others; the kept pairs of unlisted leaves get the query's
exact pair test. More listed leaves or kept-pair overflow rebuild the tree
(overflow then runs the full query). The candidate set equals a full query
on every pass, so contacts and states stay bitwise identical (per-pass
contact hashes, frames 400-700 default and 400-600 at scale 2).

| Commit | Change | Default FPS | Scale 2 FPS |
| --- | --- | ---: | ---: |
| base | -- | 64.1-64.2 | 46.8 |
| `1c64b6cab` | Keep pairs, rebuild on any escape | 65.8-65.9 | 47.9 |
| `211c7b0f0` | Escaped leaves query their own pairs | 67.1 | 48.9 |
| `9cce28f17` | Full query on kept-pair overflow (safety) | 67.1 | 49.2 |

Builds per 1,400 passes: 1,207 with one escape forcing a rebuild, 358
with listed leaves. The escapes came from eight KR10 packer arms (links
at about 0.45 m/s and 1 rad/s) on almost every pass. The reuse pass
costs 100 us right after a build (kept pairs only) and grows to 200-400
us as listed leaves accumulate.

Measured and not kept:

| Change | Result |
| --- | --- |
| Look-ahead of one pass instead of three (with listed leaves) | 66.9 FPS, 701 builds |
| Look-ahead of five passes | 67.05 FPS, 246 builds |
| 128 or 2048 listed leaves instead of 512 | 66.96, 67.19 FPS |
| Bounds tested first in the shared exact pair test | 67.17 FPS (noise) |
| Rebuild on any escape with 2- or 4-pass look-ahead | 65.8-65.9 FPS (as 1 pass) |

The mesh-triangle contact kernel (74k hull-vs-deck triangle pairs, 71.9k
of them bottle base hulls on the pasteuriser deck, 2-4 triangles each) is
now the longest collision kernel and on the critical path. Writing one
contact instead of the manifold cuts it only from 405 to 305 us (replay
of a saved frame), so the MPR and seam handling, not the manifold, set its
latency. The contact sort uses 59-bit keys (18-bit shape indices, 23-bit
sub-key), hence 8 radix passes; a 20-bit sub-key would save one pass, about
12 us per collision pass.

Contacts on non-tree `maximal_direct` mechanisms are solved through the exact
constrained mobility (`DirectContactResponse`). The Caterpillar (three
floating mechanisms of 39/46/46 bodies, 220/230/230 rows, 107 manifolds,
about 2,250 points) forms one contact-connected component, so the previous
point-ordered sweep ran on lane 0 of one block: 114.7 ms of 146 ms GPU time
per frame (5 x 2 substeps, 2 iterations, 1 relax), plus 11.5 ms of serial
warm start.

The sweep now visits manifolds in schedule order on one warp per component:

- Per-step manifold records (bodies, twist slots, basis slots, ranges).
- Exact 6x6 constrained body-to-body responses per basis slot, computed with
  the endpoint basis solves; a manifold wrench is pushed to every mechanism
  body, whose twists live in shared memory (body velocities in place above
  40 KB).
- The points of one manifold relax in parallel with Tonge splitting of the
  pair's exact mobility (normal, soft terms and friction metric scaled by the
  point count). The split update vanishes exactly when the unsplit
  Gauss-Seidel update does, so the fixed point is unchanged.
- Friction is solved in the tangent-block eigenframe precomputed in float64;
  the serial sweep never takes the float64 path (that fallback cost about 30%
  of the sweep).
- The warm start is linear: per-manifold wrenches, a per-step sorted endpoint
  list summed per basis slot in schedule order, one push per body.
- The biased sweep reuses the response computed by the substep's warm start.

RTX PRO 6000 Blackwell, solo GPU, 300 captured frames per trial, two A/B rounds:

| Configuration | Before | After |
| --- | --- | --- |
| Caterpillar, no color groups or contact chunks (exact path) | 140.3 ms | 28.8 ms |
| Caterpillar example default (color groups) | 13.76 ms | 13.76 ms |
| Bike transmission (unaffected) | 12.52 ms | 12.52 ms |

Settled chassis drift and mean link speed (5-12 s) on the exact path: 0.11
cm/s and 0.0096 m/s with the manifold sweep versus 0.23 cm/s and 0.0137 m/s
with the point-ordered sweep at 2 iterations; 0.07 versus 0.13 cm/s at 4
iterations. The grouped default drifts 3.2 cm/s (0.091 m/s). Joint errors
stay at 1.5e-5 m and 0.0017 degrees.

Rejected for the color-grouped default: enabling the exact response there
costs 28.2 ms/frame versus 13.76 ms. GPU time per frame: sweeps 10.5 ms (about
3 us per manifold, latency-bound single warp), response `compute()` 3 ms,
the extra joint-bias LLT solve 1.6 ms, while removing the colored contact
sweeps saves only 2.95 ms. Any Gauss-Seidel order across manifolds of one
mechanism is a serial chain; a point-by-point shuffle chain measured
205 ns/point (≥ 9 ms/frame for 2,250 points). Jacobi across manifolds with
uniform splitting 1 or 2 diverged; splitting by manifolds per mechanism
sank through parts.

## Bottling plant joint load chains (2026-11-28)

Same factory, frames 600-1200 (about 285k contacts). A per-island
`globaltimer` probe of each island kernel put the eight packer-cell
islands (45-48 columns, 15 colors) last in all four:

| Kernel | Packer islands | Next chain |
| --- | ---: | ---: |
| Iterate | 105-112 us | merged bed 103 us |
| Relax | 98-107 us | merged bed 87 us |
| Joint projection | 52-60 us | 9-color islands 42 us |
| Cached prepare | 72-86 us | merged bed 59 us |

Their chain is joints, not contact rows: 13 of 15 colors hold one D6
joint of the gripper (eight children of one body) or of the carton
flaps (four), at 4-7 us per color; the contact columns there have 1-14
rows and take 1-5 us. `clock64` probes of one hub joint (cycles): frozen
and enable tests 0.7-2k, bilateral block 7-13k (body load 0.6k,
residual 2.1k, forward solve 1.0k, gather 1.2k, leader backward and
scatter 2.6-5.5k), one inequality row with its header 3.5-5.4k. The
first color of each island costs about 2.5x per joint (cold data at
launch).

`d1501b932` (bitwise; plant state hashes at frames 100-300):

- Bilateral blocks load count, valid flag, structural index, bodies and
  the lane's row index together instead of behind the early returns.
- The tile shuffles stay outside the row-count branches. A shuffle under
  a lane-uniform branch still cost about 170 cycles of reconvergence;
  forward solve 1.0k -> 0.57k, gather 1.2k -> 0.55k cycles.
- Every lane substitutes backward on the gathered solution and the
  leader sums the row wrenches shuffled from the lanes that loaded them,
  in the scalar order. The leader used to reload each row (row index,
  local index, wrenches) behind the previous row's `accumulated` store,
  which orders them: 2.6-5.5k -> 1.9k cycles.
- D6 inequality rows load every field before their impulse stores (one
  row 2.8-3.2k -> 1.9k cycles); the headers load the row count with the
  bodies; the frozen test, enable flag, projection owner test and cached
  contact warm start no longer chain through short-circuit tests.

| Per launch | Before | After |
| --- | ---: | ---: |
| Iterate | 114.4 us | 102.8 us |
| Relax | 101.7 us | 89.1 us |
| Joint projection | 56.0 us | 41.3 us |
| Cached prepare | 85.1 us | 77.6 us |
| Physics FPS (A/B/A/B) | 67.03, 66.90 | 68.46, 68.28 |
| Scale 2 FPS | 49.12, 49.10 | 49.96, 49.96 |

Register counts (166-168, projection 96 -> 125) leave the residency at
one block per SM (two for the projection) unchanged.

Measured and not kept: `prefetch.global.L1` of the inequality rows from
the tile lanes at joint start (inequality unchanged, 4-5.5k cycles);
loading the joint's row index ahead alone (residual unchanged at 2.1k).

Iterate and relax are now bound by the merged bed; cached prepare stays
packer-bound (joint geometry 1-4k cycles per D6 prepare, 18 us above the
bed per launch).

## Bottling plant merged-bed colour steps and sorts (2026-11-28)

Same factory, frame 620 (merged bed: 69.5k columns, 11 colours; colour 0
holds 16.6k mostly five-row bottle-deck columns). A per-colour probe
(`globaltimer` per block at each grid barrier, `clock64` per column)
shows the colour-to-colour times 24-26, 13-15, 13.6, 10.5-12, 8.7, 8.2,
7.4, 6.0, 5.0, 3.4 us. Each step is set by a few slow blocks, about twice
the median block (colour 0: 61-66k against 31-33k cycles). The slow blocks
change from run to run and are always the ones whose island warps sweep
one of the 418-639-column small islands (8-10 colours, about 46-64
columns per colour) on the same SM. Rotating the bed's block mapping per
colour does not move the slow spot; it follows the SM. Within a block
the bed columns are throughput-bound, not latency-bound: 8 instead of 4
merged warps cut a colour-0 block only from 47k to 36k cycles (L1 holds
fewer rows' sectors per warp).

Measured and not kept (frames 600-1200, solo GPU, alternating runs;
base 68.40/68.23/68.46/68.33 FPS):

| Change | Kernel effect (nsys, frames 600-630) | FPS |
| --- | --- | --- |
| Islands whose colours lie inside the wide islands' span join the merged island (no extra colour steps; only the 8 packer islands stay on island warps) | Iterate 103.8 -> 95.1 us (bed 105 -> 95 us, packers then end at 96 us), relax +3.3, cached prepare +6.5, joint projection +7.4 us per launch; span 14.57 -> 14.41 ms | 67.73, 67.69 (worse over the full window) |
| 384-thread island blocks: 8 merged + 4 island warps (`launch_bounds` keeps 168 registers) | Bed colour 0 16.9 instead of 20.7 us with the merge above | 68.43, 68.32 (neutral) |
| Both | Bed sweep 90.6 us, packers 92 us | 67.94, 67.86 |

The merge's loss over frames 630-1200 is not explained by the 30-frame
trace; the island-versus-merged balance was tuned in `a79901909`.

Sorts on the critical (setup) stream per collision pass: contact sort
120 us (8 passes of a 59-bit key, behind a 3-level active-prefix ladder),
locality sort 74 us and warm-start pair sort 100 us (each about 25-30 us
of conditional ladder before the first pass), contact-body entry sort
53 us and island key sort 33 us (2 passes each over the column capacity),
island order sort 20 us. The owned-contact schedule sorts (5 + 2 passes
over the capacity, 167 us) run on their side stream beside the sleeping
and partitioning chain and end before it. Not built:

- A narrower contact sub-key: the plant's largest mesh has 298,784
  triangles, so mesh-triangle sub-keys (`((tri << 1) | 1) << 3 | point`)
  need all 23 bits; a capacity-derived width saves no pass here.
- Warm-start pair key `end_bit = 2 * body_bits` (the plant's node count
  needs 16 bits, so 33 bits take 5 passes): saves one pass, about 10 us
  per collision pass, but an uncoloured active slot's `INT64_MAX` key then
  ties with a bodiless slot's all-ones key and can split equal keys in
  the boundary scan.
- One active-prefix dispatch around both the locality and the warm-start
  sort (same count, same flags): saves one ladder, about 10 us per pass
  after the per-sort rank conditionals.

## Bottling plant contact-row layout (2026-12-03)

An eight-contact-tile layout of 16-byte groups (`59235e0f3`, +2.1% at
`--pasteuriser-scale 2`, bitwise) was reverted in favor of the contact row
groups below, which order the fields for six 16-byte loads per row solve
and were validated on six scenes.

## Bottling plant critical path (2026-12-04)

Same factory, frames 600-630 at `8add00cd3` (59 collision passes, two per
frame, 7.18 ms each). In a node-mode trace the stream ids are the graph
executor's, not the capture streams: the "main stream idles 4.2 ms per frame
while side streams run" figure mostly counts the solver's own setup chain,
which the executor ran on another stream. The solver really waits on
collision only for the narrow phase's mesh chain, about 0.46 ms per pass.

| Per pass | Mean |
| --- | ---: |
| Broad phase (shape bounds to primitive kernel) | 294 us |
| of which `reuse_pairs` (96 us after a build, 150-267 us with listed leaves) | 170 us |
| Narrow phase | 831 us |
| Contact sort, match, gather, surface velocities | 278 us |
| Solver setup (sorted contacts to first sweep, about 360 nodes) | 1765 us |
| Substeps | 4013 us |

The narrow phase ends with the mesh chain: it starts 72 us after the
primitive kernel (the 128-register MPR kernel fills every register file
first), then the midphase (13 + 160 us), `mesh_triangle_contacts_to_reducer`
(435 us at 255 registers: 8 warps per SM, two waves for 74k pairs) and a
109 us tail; the convex chain ends 126 us earlier. In the setup chain the
radix sorts take about 330 us per pass (23 onesweep passes), graph
conditionals about 90 us, the direct-contact schedule holds partitioning
about 80 us past the sleeping branch with two sorts over the column
capacity, and `_key_columns` took 45 us.

Kept (plant state hashes at frames 100/200/300 unchanged; frames 600-1200,
solo GPU, alternating runs):

| Change | Kernel effect | Default FPS | Scale 2 FPS |
| --- | --- | ---: | ---: |
| base | -- | 68.20, 68.24 | 50.99, 51.00 |
| Island census: one atomic per island and warp (`__match_any_sync`, `__reduce_*_sync`) | `_key_columns` 45 -> 6.7 us | 68.61, 68.59, 68.74, 68.78 | 51.45 |
| and `write_pair` claims one slot range per warp | `reuse_pairs` 170 -> 139 us per pass | 68.99, 68.82, 69.01, 69.01 | 51.60, 51.33, 51.60 |

G1 flat at 8192 worlds: 227.0k, 227.1k -> 227.0k, 228.1k env steps/s.
The `reuse_pairs` cost was contention on the single pair counter, not walk
length: listed-leaf walks visit at most 100-225 nodes.

Measured and not kept:

| Change | Result |
| --- | --- |
| Issue the mesh midphase before the forked convex kernels | Mesh chain starts at once, but the midphase stretches 196 -> 270 us beside MPR; narrow phase 831 -> 833 us |
| Clear the direct-contact column state in the candidate pass instead of three capacity fills | Strided writes into the 8-wide interaction rows: candidate pass 5 -> 55 us, fills saved 28 us |

Not built: active-prefix sorts for the direct-contact schedule (Warp's
`capture_if` allocates pinned memory and fails on a forked capture stream;
a main-stream conditional would add graph nodes); computing the weld
union or joint commit lists once per frame (the two weld unions differ,
`local` versus not, and controllers edit joints between passes).

### Mesh triangle pairs (2026-12-04)

At frame 600, a pass holds 74.0k mesh-triangle pairs: 97% bottle hulls
(84 vertices, gap 2 mm) against decks (1 mm), 77% on the pasteuriser
deck. Only 44.7k (60.5%) write a contact within the gap, 1.1k write one
beyond it, and 28.2k write none: mostly coplanar deck neighbors whose
bounds overlap the bottle's query box beside the triangle it stands on,
dropped by the seam test after a full MPR and GJK. A face-normal axis
alone removes 0.3k of those; the triangle-versus-padded-query-box
separating-axis test (face normal plus nine edge cross axes, no support
queries) removes 19.5k, the four triangle axes against the hull itself
20.8k. No productive pair fails either test.

Kept: the box test in both mesh midphases. Pairs 74.0k -> 54.9k, the
same 44.7k productive pairs (0.3k pairs that wrote a contact beyond the
gap go too), plant hashes at frames 100/200/300 unchanged. Midphase 196 -> 201 us, `mesh_triangle_contacts_to_reducer`
435 -> 382 us, narrow phase 831 -> 784 us per pass. Frames 600-1200,
alternating: default 69.22, 69.03 -> 69.60, 69.47 FPS; scale 2 51.37,
51.35 -> 51.77, 51.77 FPS.

Not built: the hull-support test for its further 1.3k pairs (2% of the
kernel's work, about 9 us per pass, for support-map data in the
midphase). The kernel stays at 255 registers and 1.14 waves; the 55k
pairs left are 82% productive, so further gains must come from the
per-pair MPR, refinement and manifold cost.

## Many-world tree contacts on a laptop GPU (2026-11-28)

RTX 3080 Laptop (sm_86, 48 SMs, 16 GB, Windows, Warp 1.20 dev), the
benchmark scenarios `g1_flat` / `h1_flat` (`maximal_direct`,
`multi_world`, 4 substeps x 8 iterations, 1 relax), captured frames in
the steady contact phase (after the feet land, frame 15+). G1 throughput
peaks at 4096 worlds (8192 measures the same), so 4096 is the reference
and 1024 the quick A/B size.

Once the feet touch down, G1 frame time rose from about 67 to about
470 ms at 512 worlds: `iterate_maximal_contact_runs_kernel` took 82% of
the GPU time (13.4 ms per launch for about 24 points per world). It
visited each point in order on lane 0 and propagated the point's impulse
through the whole tree, about 25 barrier-separated levels per point.
Nsight Compute: barrier 43% and fixed-latency 20% of stalls, 0.28 issued
instructions per scheduler cycle, memory throughput a few percent.

| Commit | Change | Effect |
| --- | --- | --- |
| `762777fe1` | Normal and tangent row walks on lanes 0-2 | G1 512: 471-507 -> 242 ms |
| `d095e20f2` | Skip the repeated first-substep direct factor | G1 512: 242 -> 234 ms |
| `fb5e9fdf0` | Warp-wide trees (<= 32 bodies), cached `articulated @ motion`, upward pass from the impulse depth | G1 1024 +4.6%, H1 1024 +3.9% |
| `59ba731eb` | Row walks in float32 (matches float64 to 1.2e-7 m/s on live G1 states) | G1 1024: 380 -> 257 ms |
| `ad9ace0ed` | Per-point scratch in shared memory | G1 1024 +3.8% |
| `c1c7a08b2` | Contact-space sweep with a cached Delassus block (W = J M^-1 J^T, entries `w_i^T K_ab w_j` from per-body-pair 6x6 cross mobilities) | G1 4096: 940 -> 721 ms; H1 1024: 212 -> 94 ms |
| `87f576c2e` | Warm start: all points' wrenches in one tree pass | G1 1024 +4.3% |
| `9f6ddfbbb` | Prepare / contact-space / per-point kernels split (254 -> fewer registers, cached point table) | G1 1024 +11% |
| `5c36a979b` | Direct-equality apply and bias gathers on 8 lanes per body, 16 bodies per block (was one 32-lane tile per body, 33% occupancy) | descriptor apply 11.0 -> 1.5 ms, G1 1024 +6.4% |
| `bf501ae50` | All biased contact-space sweeps of a substep in one launch (rows stay in shared memory, one tree pass at the end) | G1 1024 +9% |
| `0abb74e7a` | Post-sweep tree refactor and mobility only for trees whose generalized mass changed | G1 1024 +3.9% |
| `fb783f27d` | Effective masses from the Delassus diagonal blocks (refresh pass removed for direct tree contacts) | G1 1024 +3.6% |
| `53dbc1b42` | Contact-space sweep on one warp per tree (two per block), wrenches applied in a separate tree pass | G1 1024 +9.8%, H1 +5%, Anymal +7% |
| `749657fd5` | Relax sweep keeps the biased Delassus block (approximation, like its effective masses) | G1 1024 +2.5% |
| `38ba0a68d` | 16-wide panel LLT factor and solve on one warp per mechanism (MathDx compiled for 32 threads) | factor 26.1 -> 12.2 ms, solve 15.2 -> 13.6 ms, G1 1024 +17% |

G1 4096: 11.5k -> 43.5k env-steps/s (376.8 ms per frame; 2048: 42.1k,
8192: 43.8k), 10.1x the 4.3k of G1 at 512 worlds before this round. Same harness, 1024 worlds, pre-session code against `38ba0a68d`:
G1 837.4 -> 104.6 ms, H1 477.4 -> 60.8 ms, Anymal (`anymal_rl`)
276-457 -> 34.5 ms. The bottle bed (`bench_bottle_bed --bed 3`, single
world, island sweep) is unchanged at 46-48 ms. Quality over 90 frames at 256 worlds (root height, drift, speeds,
falls, NaNs) matches the per-point sweep to four decimals.

Measured and not kept:

| Change | Result |
| --- | --- |
| `launch_bounds` 10 or 12 blocks per SM on the iterate kernel | 125 -> 145 / 130 ms (spills) |
| Point loop on one warp (shuffle-reduced `W` contributions, no block barriers) | 73 -> 78 ms |
| Point wrenches summed after the loop instead of on lane 0 | unchanged (73 -> 74 ms) |
| Transposed panels loaded row-major for the cooperative factor's matmuls | 26.05 -> 26.96 ms |
| `enable_mathdx_gemm=False` (and `_solver`) on `fixed_pattern_llt` | factor 27 -> 28.6 (50.8) ms |
| Bottle bed: 6 merged island warps per block instead of 4 | bed 3 46-48 -> 53-57 ms |
| Delassus entries filled row-wise per lane (mapped wrench per slot, coalesced column stores) | rebuild 11.8 -> 12.5 ms |
| Contact-space final tree pass in its own kernel (sweep 31.3 -> 25.9 ms) | frame unchanged (142.4 vs 142.9 ms) |
| Direct-equality matrix assembly from per-row endpoint responses (precomputed `M^-1 J^T`) | assembly + precompute 5.7 ms, unchanged |
| Delassus prepare on one warp per tree (two trees per block) | 12.31 -> 12.36 ms |
| `launch_bounds` 12 / 16 blocks per SM on the one-warp contact-space sweep | 12.5 -> 18.7 / 24.2 ms |
| Direct relax factor overlapped on its side stream (multi-world join before the relax solve) | G1 1024 125.2 -> 127.4 ms |
| `launch_bounds` on the block-world relax kernel (24 / 32 blocks per SM), prepare-rows block size 64 / 128 | unchanged |
| Bottle bed: island kernels at two blocks per SM (`launch_bounds`) / 2 merged warps per block | 51.5-55 ms / 46.5-48 ms against 46-48 ms |
| One-warp-per-mechanism panel factor (native, padded shared tiles, 2x4 register-blocked GEMM, split triangular solve) instead of MathDx | 3.26 -> 4.15-4.36 ms per launch (G1 1024); 111k warp instructions per mechanism, the serial Cholesky / solve / load chains dominate on one warp |

Remaining at G1 4096 (eager kernel sums, 623 ms): contact-space sweep
156 ms, direct-equality cooperative factor 103 ms (MathDx potrf/gemm/trsm
on 16x16 panels, 4.4-way shared bank conflicts inside cuBLASDx/cuSolverDx;
G1 mechanisms are 17 panels, 272 rows, 42 stored panels), cooperative
solve 51 ms, Delassus rebuild 45 ms (8 per frame), descriptor apply 42 ms,
tree factor 41 ms and mobility 29 ms (three per substep; the post-sweep
one repeats the warm start's unless a drive bound changed the generalized
mass, and G1/H1 have bounded drives).

## Bottle bed on a laptop GPU (2026-11-29)

`bench_bottle_bed` on the RTX 3080 Laptop (48 SMs, 4 MB L2) runs 46-48 ms
per frame at `--bed 3` and barely scales with the bed: 39 / 43 / 47 ms at
`--bed 1 / 2 / 3` (41k / 58k / 75k contacts), so most of the frame is a
fixed chain of latency-bound steps. The robot-scene changes above do not
reach it (no articulated trees or direct-equality joints).

Island sweep probe (`globaltimer` per merged colour, block 0): the merged
island has 9 colours (7 wide of ~1,250 columns, then 210 and 15), about
575 us per iterate launch; the 44 small islands are up to 8 colours deep.
Without the column solves the merged chain takes ~90 us for 10 colours
(~9 us per grid barrier, against 1.3 us on the RTX PRO 6000), so each
colour step spends ~65-70 us in its slowest column. Columns hold at most
10 rows (median 6). A 0.5 m bed still takes 46-73 us per colour step and
46 us for a 46-column colour, so the cost is one column's dependency
chain (~65k cycles), not bandwidth or L2 capacity.

Measured and not kept: friction solve forced to float32 (unchanged; the
float64 fallback does not run), grid barrier without `__nanosleep`
backoff (unchanged), two island blocks per SM (51.5-55 ms), 2 / 6 merged
warps per block (46.5-48 / 53-57 ms). Contact column timers
(`enable_column_timers`) are not recorded on the island path, and Nsight
Compute cannot replay the island kernels (grid barrier; application
replay stalls), so the next step is cycle probes inside the contact
dispatch.

A `globaltimer` probe around the moving-surface iterate call (one thread
per column) measured 48.8 us median, 131 us p99 per column and sweep at
`--bed 3` (6 rows median), roughly 10k cycles per row against about 1.5k
on the RTX PRO 6000. An L2 prefetch of each column's rows at column start
(`derived` / `lambdas` tiles, `impulses` field rows, surface target, gap,
compliance scale, separation bounds) made it slower (59.6 us median), so
plain DRAM latency of the row loads is not the explanation; the row
chain itself remains to be split with finer probes.

Splitting that probe: the column prologue (header, body velocities,
masses, inertia, relaxation and separation setup) alone takes 13.4 us
median, so a few dependent load rounds cost microseconds each; the
clocks are normal under load (P0, 1545 MHz SM, 7001 MHz memory, 48 W).
Solver options on the bed (captured frames, `--bed 3`, base 46-48 ms):
`island_parallel_iterations=False` 44.4-45.0 ms, `contact_chunk_size`
8 / 16 56.1-56.8 / 45.9-48.6 ms, `enable_body_pair_grouping=False`
113.8-114.7 ms, `parallel_contact_prepare=False` 51.4-53.9 ms.

With `island_parallel_iterations=False` the sweep runs
`phoenx_singleworld_one_launch_iterate`, which Nsight Compute can replay
(the island kernels cannot). One launch at `--bed 3`: 389 us, 16.7%
occupancy, stalls barrier 65% / wait 10% / long scoreboard 9%; per-line
samples put about half of all stalls in the colour loop's wait for the
slowest column, and the contact arithmetic at about a quarter. It
executes 31.2M thread instructions per launch for about 74k rows, about
420 per row, of which 30% are `array.h` indexing and 12% the contact
solve proper. A colour step is therefore one column's single-thread
chain of a few hundred dependent instructions per row; halving it means
restructuring the contact field accesses of the row solve, not tuning
the launch. The collision passes (~30% of the frame) are bound by a tail of
GJK / MPR overlap refinements (GJK kernel at 0.4% SM throughput).

## Reduced RL robots against MuJoCo Warp and Steel on a laptop GPU (2026-11-29)

RTX 3080 Laptop (48 SMs, sm_86, 4 MB L2), CUDA graphs, 4 substeps x 8
iterations, env-steps/s. The scenes give every solver the same model and the
same Newton contacts: rigid contact material (`121b35e20`), zero contact gap
and `use_mujoco_contacts=False` (`533741a9f`), rotor armature on the MJCF G1
(`835ffd7b4`), and PhoenX told that each substep continues the last
(`130ab3b3e`), as the PhoenX RL environments already do. Every solver then
rests the G1s at 0.791 m and collapses H1 alike.

| scene | worlds | PhoenX reduced | MuJoCo Warp | Steel colored |
|-------|--------|----------------|-------------|---------------|
| G1 29-DOF MJCF | 1024 | 274k | 259k | 96k |
| G1 29-DOF MJCF | 4096 | 342k | 344k | 134k |
| H1 | 1024 | 437k | 380k | 132k |
| H1 | 4096 | 572k | 569k | 187k |
| G1 with hands (44 joints) | 1024 | 106k | 177k | 72k |
| G1 with hands (44 joints) | 4096 | 132k | 212k | 97k |

`maximal_direct` runs these robots 3-4x slower than `reduced`.

Fused dense substep (trees of at most 32 joints, 64 since the two-warp
blocks below), each commit measured on the matched scenes and physics-checked:

| commit | change | effect |
|--------|--------|--------|
| `8e140dfc0` | point friction state in the owning lane's registers | Anymal 9.3 -> 8.7 ms, G1 bitwise |
| `2d3e0f7cb` | rolled row-formation loop (unrolled slots inlined the row paths per slot) | G1, H1 -4.5%, bitwise |
| `5c1d07b32` | cache a chunk's formed rows between its visits of a kernel | G1 -6%, H1 -5%, bitwise |
| `9c69894a2` | skip separated unloaded points between the first and last sweep | G1 -8%, H1 -12%, Anymal -10% |
| `eb6704468` | 24-point chunks | G1 (24 points) -17%, others neutral |

Trees of 33-64 joints run the fused substep on a 64-thread block: thread
`t` owns joint `t` in the per-joint phases (frames, drives, bias forces,
velocity-product recurrences, integration, publication), and warp 0 alone
stages the tables, factors, solves, and sweeps the contacts while warp 1
waits at the block barrier. The warps exchange root-path sums by depth
levels in shared memory and their partial sums through eight shared words.
Trees of at most 32 joints compile the unchanged one-warp kernel. G1 with
hands (44 joints, 49 DOFs, dense bucket 56) left the articulated-body path:
1024 worlds 36.6 -> 21.0 ms/frame (MuJoCo Warp 23.3), 2048 worlds 63.4 ->
39.2 ms; G1 29-DOF and H1 replay bitwise with unchanged timings, Anymal
within 1%. Two joint slots per lane of one warp were not tried: they double
the per-joint registers of a kernel already bound by them.

Trees of at most 16 joints and 32 DOFs with point friction run two to a
warp, one per half warp (the bucket's joint capacity rounds to 16). Every
warp collective of the substep and the dense factor works on the tree's
aligned 16-lane group (`helpers/lane_collectives.py` `subgroup_*`), a lane
holds DOFs `l` and `l + 16`, each tree takes its own shared workspace, and
chunks hold 12 points (`PACKED_CHUNK_POINTS`). The halves need not stay
converged: their collectives name only their own lanes. Nsight at 4096
Anymal worlds (biased kernel): 4096 one-warp blocks at 12 per SM (168
registers, the limit), 11.7 warps/SM, issue 0.40 per scheduler, 15 active
threads per warp, stalls wait 23% / long scoreboard 22% / short scoreboard
13%, 119M warp instructions; packed, 2048 blocks at 11 per SM (7.6 KB of
shared memory per block, the limit), 2 x 10.6 trees/SM, 69M warp
instructions, 18 active threads per warp; biased 4.45 -> 2.80 ms, relax
2.44 -> 1.63 ms. Interleaved ms/frame, base `f42569d92`:

| scene | base | two trees per warp | MuJoCo Warp |
|-------|------|--------------------|-------------|
| Anymal 1024 worlds | 7.58 | 5.34 | 6.9 |
| Anymal 2048 worlds | 14.31 | 9.60 | 9.5 |
| Anymal 4096 worlds | 27.03 | 18.21 | 15.6 |
| G1 29-DOF 1024 | 14.69 | 14.65, bitwise | |
| H1 1024 | 9.10 | 9.16, bitwise | |
| G1 with hands 1024 | 21.05 | 21.08, bitwise | |

Findings:

- Nsight on the biased kernel: 8.8 warps/SM (168 registers, about 10 KB of
  shared memory per one-warp block), issue slots 34% busy, 6.8 cycles
  between a warp's instructions: latency bound. 32-thread blocks cap sm_86
  at 16 warps/SM whatever the registers.
- In-kernel `clock64` probes (articulation 0, eager): with 24 points per G1
  the contact phase was 75-80% of both kernels, a 20-point chunk costing
  about 25k cycles to form and 22k per sweep (1100 per point: three warp
  reductions, the projection, a broadcast). With 8 touching points the biased
  kernel splits about frames 14%, factor 12%, forces 5%, contacts 45%,
  dynamics 10%, integration 14%; iterations 8 -> 2 save only 8%.
- `wp.ScopedTimer` kernel sums miss CUB sorts and scans: the ABA G1 with
  hands summed 20 ms eagerly against 50 ms eager wall time and 42 ms in the
  graph. Compare modes by wall time or nsys.
- Speculative contacts dominated before the gap fix: 67% of a standing G1's
  points and 86% of a lying H1's were 5-15 mm apart.

Refuted or deferred:

| idea | result |
|------|--------|
| several one-warp trees per block (2-4) with 12-24 warps/SM bounds | 9.25 -> 9.5-10.3 ms (Anymal) |
| two trees per warp with 16-point chunks (10 blocks/SM) | Anymal 4096: 27.6 -> 21.6 ms against 18.3 with 12-point chunks |
| 12 instead of 11 packed blocks/SM (factor entries rounded to 4 words, one ancestor mask word up to 32 DOFs) | Anymal 4096: 18.3 -> 19.0 ms; 10 blocks/SM (padded scratch) 18.3, unchanged. More trees per SM no longer pay once two share a warp |
| contact-space (Delassus) sweep in the chunk: A = Z Z^T, lane-owned row velocities | sweep -35% per point, but forming A costs a sweep and its 7.5 KB cut occupancy: G1 30.5 -> 42.8, Anymal 8.8 -> 12.0 ms |
| 32-point chunks | worse on every scene |
| skipping whole chunk visits whose points all rest | never triggers: a G1's touching points spread over both chunks |
| removing Warp's negative-index wrap from `array.h` (diagnostic) | Anymal unchanged, G1 maximal -4% |
| compiling out the midpoint integrator | unchanged; no tree took it |
| ABA contact tile with the register point solve (`c75d52a85`) | G1 with hands 38.6 -> 38.05 ms: the tile is bound by per-point row loads and DOF-wide tile reductions |

### Per-tree latency of the fused substep (2026-12-02)

Temporary `clock64` probes in both fused kernels (lane 0 of every tree adds
each phase's cycles to a global counter; graph replay of the benchmark
scenes, so the cycles include the SM's contention). Cycles per tree and
launch, base `dcc70d56e`, Anymal 4096 worlds (12 points per tree):

| phase | biased | relax |
|-------|--------|-------|
| stage tables, load joint | 5.0k | 4.5k |
| frames (biased reuses them 3 of 4 substeps) | 3.2k | 0.6k |
| implicit joint operator, joint init | 10.3k | 6.8k |
| factor or restore | 8.0k (refactor 25%) | 22.9k |
| free rates (bias forces, solve) | 11.4k | 0.7k |
| contact gather | 16.2k | 63.8k |
| contact chunk: row formation | 31k | 30k |
| contact chunk: sweeps | 62k | 13k |
| contact chunk: warm start, coupling, final solve | 12k | 5k |
| velocity product, kick, drift sums | 21k | |
| integrate, frames, motion and inertia publish | 24k | |
| publish rates | 7.9k | 5.2k |
| total | 220k | 155k |

- The gather walked an articulation's contact columns one after another,
  one serial pass of dependent global loads per column: four passes for a
  quadruped. `a0026e864` scans the column counts with shuffles and forms
  a page's points in one pass: relax gather 64k -> 20k cycles, Anymal
  18.60 -> 16.03, G1 29-DOF 14.88 -> 12.58, H1 9.32 -> 8.71, G1 with hands
  21.58 -> 17.49 ms/frame, bitwise.
- Packed trees have 16 lanes for up to 36 rows: three serial rounds of row
  formation. `e1c494acd` forms a point's three rows on its lane as one
  group (shared path and factor loads, overlapping solves) when the rows
  outnumber the lanes: rows 31k -> 17k cycles, Anymal 15.97 -> 14.89 ms,
  bitwise elsewhere. On a full warp the groups put three times the work on
  a third of the lanes (H1 4 points, G1 with hands 8): +2% and +4%, so
  those kernels keep one row per lane.
- After both, Anymal biased 207k and relax 108k cycles. Sweep steps (per
  point and sweep, point 0's lane): entries and three 16-lane reductions
  535, projection 322, broadcast and update 150 cycles. H1's projection
  takes 2.6k cycles per step (G1 with hands 450): its feet slide, and the
  cone projection iterates. Relax factor per refactor: loads 2.9k,
  composite inertias 2.8k, CRBA 3.9k, height levels 12.0k (G1 with hands
  31k of 51k, H1 15k of 26k): the level loop is the factor's chain.

Interleaved ms/frame, base `dcc70d56e` against both commits (hashes
unchanged):

| scene | base | now | MuJoCo Warp |
|-------|------|-----|-------------|
| Anymal 4096 worlds | 18.23 | 14.77 | 15.6 |
| G1 29-DOF 1024 | 14.66 | 12.32 | |
| G1 29-DOF 2048 | 26.51 | 22.03 | 25.4 |
| H1 1024 | 9.15 | 8.66 | |
| G1 with hands 1024 | 21.05 | 17.44 | |

Refuted (interleaved A/B, all bitwise):

| idea | result |
|------|--------|
| point groups on full-warp trees too (always, or only when rows > lanes) | H1 +2%, G1 with hands +4-5%, G1 29-DOF +1% |
| loading the next point's rows and start velocities during the current point's projection | every scene 1-5% slower: the registers cost more than the hidden shared-memory latency |
| eight descendant rows per factor step (loads of two four-row steps at once, same sums) | unchanged: nvcc already overlaps them |
| loading a joint's armatures and previous diagonal before any store in the implicit joint operator, joint data from registers | Anymal +1.6%, others unchanged |
| biased step reading the rows the relax step formed (row cache, single page, no refactor, no free body) | unchanged to +1.5%: the cached path still walks the paths for the start velocities, and the relax step pays the stores |
| gather issuing the velocity and wrench loads before the bias preparation's stores | unchanged |

### Reduced loop joints and DR Legs (2026-11-29)

`815565ef3` sweeps the loop joints of one reduced tree in row space: the
assembly stores each loop's response to every other loop of its tree, one
thread per tree runs the sweeps on row velocities, and the impulses reach
the bodies once per loop. DR Legs (6 loops, 31 bodies), reduced: single
world 107 -> 50 ms, 1024 worlds 540 -> 205 ms; the reduced loop tests
pass.

DR Legs itself diverges in reduced mode with its walking animation at
4 substeps x 8 iterations, before and after that change (static, it
rests). Probes: 32 iterations or 16 substeps keep it bounded; the loop
rows are already rigid (`DEFAULT_HERTZ_LINEAR` 1e9);
`temporal_iterations=True` leaves the reduced solve unchanged to the
last digit; the loop Schur blocks already include the drives' implicit
diagonal; a second loop solve after the contacts, and alternating loop
and contact sweeps one by one, delay the divergence (bounded to frame
30) but do not remove it. The driven closed chain needs more coupled
iterations than the block solve gives it; `maximal_direct` solves drives
and loops in one exact system and stays stable.

### Direct tree loop solve (2026-12-02)

The loop rows are bilateral, so the soft block sweeps converge to the
solution of `(A + g D) delta = -(v + b + g D lambda)` (`A` the tree's
loop Delassus matrix, `D` its diagonal blocks, `g = c / m = 0.062` from the
soft coefficients at the Nyquist clamp). One block of 32 lanes per tree
now gathers the active rows, factors that system with a pivot-guarded
Cholesky in global scratch and applies the summed impulse in one tree
traversal; one thread per Delassus column assembles `A` in interleaved
scratch copies. A regression test matches the solve against 4000 numpy
sweeps; the 8-sweep kernel missed them by up to 75%.

DR Legs reduced, 1024 worlds, RTX 3080 Laptop, 4 substeps x 8 iterations:

| Step | ms/frame (best of 3) | Kernel |
| --- | --- | --- |
| row-space sweeps, 6 tiled colour assemblies | 198 | sweeps 15 ms x 8, assembly 1 ms x 48 |
| one tiled assembly launch for all loops | - | 5.6 ms x 8 (no gain: tile barriers, not occupancy) |
| per-column assembly, copy-major scratch | 88 | assembly 3.8 ms, direct 4.2 ms per call |
| interleaved scratch copies, compacted rows | 47 | assembly 0.87 ms, direct 1.8 ms per call |
| second direct solve after the contacts | 61 | direct 1.55 ms x 16 |
| impulses applied as dense sums of the assembled column responses | 50 | direct 0.86 ms x 16 |

`drlegs_check.py phoenx reduced` (8 worlds, walking, 5 s): the sweeps went
non-finite (pelvis at 1.18 m at 2 s, NaN at 5 s); the direct solve stays
finite with 1.4-2.3 mm loop gaps. The contacts follow the loops in one
block pass per solve, so a second direct solve after them (same pose,
same factor inputs, no reassembly) closes the loops to 0.1-0.3 mm. DR
Legs still falls at about 3 s in reduced mode, like MuJoCo Warp and
Steel, with and without the second solve; `maximal_direct` keeps walking.

The serial tree traversal that applied the summed impulses cost about
0.7 ms of the 1.55 ms direct solve: one lane walked 31 joints three
times. The column assembly already holds every joint's and link's
response to every unit row impulse, so 32 lanes now add the impulses as
dense sums over the columns instead.

Refuted or hazardous on this toolchain (Warp 1.20.0.dev20261117, CUDA 13.4):

- `wp.tile_cholesky_inplace` / `tile_cholesky_solve_inplace` (mathdx or the
  scalar fallback) and hand-written factors on `storage="shared"` tiles hung
  the GPU whenever a lane-dependent loop sat between block barriers, even
  with uniform trip counts. Plain `wp.launch` kernels with
  `sync_block` and global scratch, as in `maximal_projector.py`, run.
- An unguarded Cholesky went NaN within 1 s of DR Legs: rows the loop
  blocks keep can still depend on other loops' rows (smallest eigenvalue
  of `A + g D` 1e-10 of its largest), so pivots below 1e-5 of their row's
  diagonal now keep a zero impulse, as the loop blocks' own factors do.

### Rigid loop rows and loop-projected contacts (2026-12-03)

Root cause of reduced DR Legs falling: the direct tree loop solve kept the
softness of the block sweeps it replaced, `(A + g D) delta = -(v + b + g D
lambda)` with `g = 0.062` (the Nyquist-clamped `DEFAULT_HERTZ_LINEAR`). That
is a spring, not a joint: under the stance load it stretched the loops by
0.3-0.7 mm (`maximal_direct`: 0.00 mm). In DR Legs' ankles, whose links
weigh 6-25 g, that let the passive `j4`/`j5` ankle joints of the stance leg
drift 0.04-0.36 rad from `maximal_direct` (first at 0.75 s, the left
stance), the stance foot tilted 0.2-0.7 deg and slid, and the robot sat on
its pelvis (0.05 m) by 2-3 s. Evidence: 16 substeps (a 16x stiffer spring)
matched `maximal_direct` to the millimetre; rigid rows at 4 substeps match
it as well (pelvis 0.240/0.225/0.244/0.222 m at 1-4 s against
0.240/0.225/0.244/0.221 m).

Fix: the direct solve is exact, so the rows need no softness and solve
`A delta = -(v + b)`; dependent rows still keep a zero impulse. The contacts
then must answer through the closed chain: each contact row's tree response
`R = M^-1 J^T` becomes `R - Y A^-1 Y^T J^T` (`Y` the loop columns' joint
responses the assembly already holds, `A` the factor the loop solve left),
with the point rows' effective masses from it. Rigid rows without the
projection blew DR Legs up within 2 s: each contact sweep pushed the open
tree and the next loop solve took the push back. With the projection the
second loop solve after the contacts is unnecessary and is gone.

`drlegs_check.py phoenx reduced` (8 worlds, walking): pelvis 0.221-0.245 m
over 10 s, loop gap at most 0.03 mm.

Cost, DR Legs reduced, 1024 worlds, RTX 3080 Laptop (same-session A/B):
49-59 ms/frame before, 55-57 ms/frame after. Each contact prepare forms the
tree's projector `K = Y A^-1 Y^T` once (one thread per DOF solves a column of
`A^-1 Y^T`, 0.24 ms; one per entry of `K`, 0.59 ms) and then updates every
row DOF by DOF as `R - K J^T` (0.63 ms) and its effective mass (0.18 ms);
dropping the second loop solve saves its 0.84 ms. With one thread per row
the `K J^T` product took 3.4 ms per call (63-70 ms/frame with triangular
solves per row instead of `K`); one thread per row DOF lets a warp share
each Jacobian load. G1 29-DOF, G1 with hands and
H1 reduced keep their state hashes (no loops, no projector).

Refuted on the way (each measured over 4-10 s, 1 or 8 worlds):

- Loop-projected contacts alone, with soft loops: falls 0.5 s later.
- K extra contact-and-loop alternations per solve: same fall.
- Velocity-product step before the solve (`split_dynamics=False`): falls
  at 3.5 s instead of 2.5 s; the midpoint step never triggers in DR Legs
  (bit-identical with it disabled).
- 32 iterations: falls at 3 s.
- The contact push-out scaled by the articulated over the free link's
  mobility (0.04-0.14 for the feet) is soft, but with rigid loops and
  projected rows keeping or dropping it gives the same walk; it stays.
- Soft loops with a diagonal-only softness, or a pivot tolerance of
  1e-4/1e-3: still fall. With soft loops and projected rows a row
  near-dependent within its own loop block (pivot^2 / diagonal 1e-4) made
  the factor indefinite and launched the robot at 4.1 s; rigid rows did
  not reach that state in 10 s.

## Full-coordinate robots on a laptop GPU (2026-11-29)

RTX 3080 Laptop, `maximal_direct`, 1024 worlds, 4 substeps x 8 iterations,
captured frames, standing robots. A per-mechanism probe of the direct
right-hand sides showed that after the warm-start solve every unbiased
sweep solve and every relaxation solve of G1, H1 and Anymal fleets falls
below the relax tolerance (all 1024 mechanisms inactive); only the
warm-start, last biased and bias-velocity solves do work.

| Commit | Change | Effect |
| --- | --- | --- |
| `8735252f4` | Tree contact factor runs only the inward articulated-inertia pass (no bias or velocity passes) | G1 -1.5% |
| `df09e2fcf` | Relaxation assembles and factors the direct matrix only in a graph conditional on the first solve with work | G1 90.2 -> 80.0, H1 47.1 -> 42.6, Anymal 37.6 -> 33.9 ms |
| `587aa1de5` | Relaxation updates only the root mobility (and, fixing a regression from `749657fd5`, updates it at all) | G1 -2.7%, H1, Anymal -1.5%; fixes two tree momentum tests |
| `ac1208817` | Streamed one-warp panel solve, four warps per block, for 16-wide multi-panel mechanisms | G1 74.6 -> 67.4, 29-DOF G1 51.3 -> 46.6 ms |
| `c52730790` | Same solve replaces the dense one-warp solve for mechanisms of at most 128 rows | H1 40.7 -> 33.3, Anymal 32.2 -> 30.9 ms |

Session totals (same harness, base `4b6bccf35`): G1 with hands 92.9 ->
70.5 ms, 29-DOF G1 63.5 -> 48.8, H1 48.5 -> 34.8, Anymal 37.4 -> 31.8,
DR Legs 143.8 -> 136.2 ms. The cooperative MathDx solve was latency
bound (Nsight: 33% theoretical occupancy from the 16 one-warp blocks per
SM, 1.33 waves at 1024 G1s, DRAM 20%).

Measured and not kept: Warp `fast_math` on the maximal, direct-equality
and LLT modules (G1 within noise, 75.3-75.4 ms per module and all
together); scanning only the bounded drive rows from a compact list
(G1 68.5 -> 68.9, H1 33.8 -> 34.5 ms). Remaining G1 order: block-world
PGS sweeps 10% (195 registers, 16.7% occupancy, mostly idle joint-limit
rows), cooperative factor 9%, streamed solve 8%, direct row preparation
7%, tree factor 7%, contact-space sweep 7%. `mwbench` state hashes differ
between identical G1 runs, so bitwise A/B is unavailable for these
scenes (the 29-DOF MJCF G1 is deterministic and serves as the bitwise
check).

Follow-up round (same setup, base `815565ef3`):

| Commit | Change | Effect |
| --- | --- | --- |
| `17d299796` | Sweep kernels record per world whether any row impulse changed; a later biased sweep skips a world whose previous sweep changed nothing when no projection changed velocities since (`sweep_dirty`) | H1 36.0 -> 33.7, 29-DOF G1 50.2 -> 46.8 ms, bitwise |
| `cc019a90e` | After a sweep idle in every world, the unbiased projection's right-hand side and bound scan return at once | H1 31.4 -> 30.0, 29-DOF G1 44.1 -> 41.3 ms, bitwise |
| `17049ae76` | The streamed solve takes a second right-hand side; a biased solve also solves the bias velocity, reused by `compute_bias_velocity` until a factor or row refresh | G1 -1.5%, H1 -1%, bitwise per right-hand side |

Round totals: G1 with hands 67.0 -> 65.0 ms, 29-DOF G1 46.2 -> 40.2, H1
33.2 -> 29.4, Anymal 30.9 -> 28.2, DR Legs 129.7 -> 123.5 ms. Standing
H1, Anymal, 29-DOF G1 and DR Legs fleets change no limit-row impulse in
any sweep; G1 with hands keeps a few active hand limits in most worlds,
so its sweeps do not go idle.

Measured and not kept: refreshing only the velocity-dependent anchor-arc
bias at the start of substeps 2..n (rows prepared by the previous
relaxation at the same poses): bitwise equal but unchanged (29-DOF G1
40.2 -> 40.3, H1 29.5 -> 29.5 ms). Per-mechanism skips inside the solve
were not attempted: on every benchmark scene the projections are active
in all worlds or in none.

Third round (base `c17a9c132`): `8c015a0f2` factors multi-panel 16-wide
mechanisms on one warp each, four per block (registers for the updated
panel rows, transposed shared right operands with vector loads, a
register Cholesky with shuffled pivot columns, column-oriented panel
solves; reconstruction error 1.3e-7 against MathDx's 3.0e-7 on G1). It
improves G1 65.3 -> 64.2-64.5, 29-DOF G1 40.3 -> 39.6, H1 29.5 ->
28.8-29.0, Anymal 28.1 -> 27.6, DR Legs 123.6 -> 121.1 ms. G1 mechanisms
have 17 tiles, 25 diagonal products, 25 panels and 12 panel products, so
the serial pivot and triangular chains dominate. The first version (shared
Cholesky with three warp barriers per column, row-oriented panel solves
with divisions) lost 3-6% on every scene; Nsight: 2.44 ms against 1.52
ms, 88 registers, 42% theoretical occupancy.

Measured and not kept: a per-joint fixed-point skip in the D6 inequality
iterate (skip when the last iterate changed no impulse and the body
twists are bitwise unchanged; exact) - G1 with hands 64.3 -> 63.8, but
29-DOF G1 39.5 -> 40.1 and H1 29.0 -> 29.3 ms from the extra snapshot
loads and stores. The hand limits of G1 stay active, and the sweep chain
is bound by the body loads that the skip still needs.

Fourth round (base `b1e32d575`, all bitwise equal on the 29-DOF G1):

| Commit | Change | Effect |
| --- | --- | --- |
| `b14233ba2` | Contact-space sweep caches each point's sweep-invariant inputs and impulses in unused shared words; lane 0 projects from the cache | Anymal (12 points per tree) 27.7 -> 25.2, 29-DOF G1 39.6 -> 38.1 ms |
| `17c00b733` | Sweep kernels compiled without the contact solve when the trees own every possible contact | G1 with hands -1.5% (three A/Bs) |
| `cab9183bc` | Per-point tree contact sweeps loop inside one launch instead of one launch per iteration | Anymal -1%, H1 -0.7% |
| `04a22db88` | Streamed factor solves two panels per warp, one per half warp | G1 with hands -1.4% |

Round totals: G1 with hands 64.4 -> 61.5, 29-DOF G1 39.5 -> 37.7, H1 28.8
-> 27.9, Anymal 27.6 -> 24.8, DR Legs 121.5 -> 120.9 ms. Nsight on the
Anymal contact-space sweep before the cache: 4.6 active threads per warp
(the lane-0 point chain), 136 registers, 25% occupancy.

Measured and not kept: walking the Delassus upper triangle in contiguous
lane chunks to reuse loaded 6x6 cross mobilities (Anymal 25.2 -> 25.4,
others flat); prefetching each point's Delassus columns into registers
ahead of the projection (Anymal 24.9 -> 25.5, others flat).

Fifth round (base `11bbaa81b`):

| Commit | Change | Effect |
| --- | --- | --- |
| `f42639325` | Tree factor applies the shift-transform congruence to the projected inertia with the 108 fused multiply-adds that differ from identity, in the order of the general products | 29-DOF G1 -1.6%, G1 with hands -0.8%, H1 -1.3%, bitwise |
| `f97d47c05` | Conditional maps and mobilities from `G = T - s w^T`, `w = d T^T A s`: block shifts and rank-one updates instead of four 6x6 products | G1 with hands -2.4%, 29-DOF G1 -2.2%, H1 -1.5% |
| `f3c6c329e` | Tree impulse passes shift twists with cross products and use `s^T A v = (A s)^T v` with the stored articulated motion | G1 with hands -2%, 29-DOF G1 -1.6%, H1 -1% |

Round totals: G1 with hands 61.8 -> 58.6, 29-DOF G1 37.7 -> 35.8, H1
27.9 -> 27.0, Anymal 24.9 -> 24.2, DR Legs 120.9 -> 120.9 ms. Measured
against `db5827a9c` (same harness, interleaved, steady repeats): G1 with
hands 88.2 -> 58.8 (1.50x), 29-DOF G1 60.2 -> 35.9 (1.67x), H1 46.6 ->
27.1 (1.72x), Anymal 36.0 -> 24.3 (1.48x), DR Legs 530.9 -> 121.0 ms
(4.39x).

Findings: the float64 friction fallback never runs on these robots (every
contact-space point passes the float32 conditioning test, median
`b^2 / (a c)` 0.002-0.004), so FP64 throughput is not a factor; a
float32-only projection measured Anymal -1.7% and 29-DOF G1 +0.3% with a
changed state, not kept. The Delassus preparation is bound by its per-entry
6x6 cross-mobility products (Nsight source counters); caching each row's
response at every contact body (`K_ab w_j`, 18 KB per tree of global
scratch) cut them to dot products but measured only 29-DOF G1 -0.9% and
Anymal -0.6%, not kept for the memory.

Sixth round (base `6babd5dc8`), all measured and not kept, each bitwise
or rounding-equal:

| Change | Result |
| --- | --- |
| Cache each point's stick-path inverse determinant for the lane-0 friction solve | 29-DOF G1 35.9 -> 35.9, Anymal 24.2 -> 24.2, G1 58.6 -> 58.5, H1 27.1 -> 27.0 ms (bitwise) |
| Pair cross mobility walks with `transpose(G) X = transpose(T) X - w (s^T X)` instead of 6x6 products | Anymal 24.2 -> 24.1, 29-DOF G1 35.9 -> 35.7, G1 58.5 -> 58.3 ms |
| Contact-space row walks read per-lane joint speeds precomputed in shared memory | all scenes within 0.3% (bitwise) |

A diagnostic with one sweep per contact-space launch instead of eight left
the kernel at 3.85 against 3.89 ms (eager, Anymal), and at 1024 worlds its
22% occupancy already keeps about 20 trees per SM resident (1024 trees on
48 SMs): the kernel is not bound by the lane-0 sweep chain, and packing two
trees per warp would not add trees in flight. Where its time goes still
needs in-kernel clock probes of the setup (row walks, point cache) and the
per-slot wrench sum.

Against `db5827a9c` at `6babd5dc8` (interleaved, steady repeats): G1 with
hands 87.9 -> 58.6 (1.50x), 29-DOF G1 60.1 -> 35.9 (1.67x), H1 46.6 ->
27.0 (1.73x), Anymal 36.0 -> 24.2 (1.49x), DR Legs 530.9 -> 120.5 ms
(4.41x).

Seventh round (base `9b215f565`). `clock64` probes in the contact-space
sweep on Anymal (1024 worlds, 12 points per tree, cycles per tree and
launch): point table 505, row walks and point cache 9.6k, sweeps 121.5k
(84%), publish 0.3k, per-slot wrench sums 12.6k (9%). A sweep point step
costs about 1,350 cycles: the lane-0 projection about 850 (the friction
solve about 290 of them) and the row update with its two warp barriers
the rest. `%globaltimer` probes are too coarse at this scale (about 1 us
quantization) and doubled the measured times.

`28030069c` stages each point's wrench on its tree body in the publish
pass (one lane per point) and sums the staged wrenches per slot in the
same order: Anymal 24.2 -> 24.0 ms (two A/Bs), 29-DOF G1 35.9 -> 35.7 ms,
bitwise. Per-world gating of the right-hand side and bound-scan rows
(exact when the world's sweep was idle and no projection changed
velocities) was not attempted: it can only help scenes with a mix of
idle and busy worlds (G1 with hands), not Anymal, whose sweeps are idle
everywhere and already skip both launches.

Against `db5827a9c` at `28030069c` (interleaved, steady repeats): G1 with
hands 89.0 -> 58.5 (1.52x), 29-DOF G1 60.1 -> 35.7 (1.68x), H1 46.6 ->
26.9 (1.73x), Anymal 36.0 -> 23.9-24.0 (1.50-1.51x, two runs), DR Legs
530.7 -> 121.1 ms (4.38x).

## Laptop GPU clock under hardware power brake (2026-11-30)

The RTX 3080 Laptop measurements of this branch ran at about 383 MHz SM clock,
a quarter of the 1545 MHz boost. A spin kernel measures 8.97e7 `clock64` cycles
in 234 ms of host time (and of `globaltimer`), and the "HW Power Braking" clock
event counter of `nvidia-smi -q -d PERFORMANCE` advances for the whole run, while
`nvidia-smi` still reports 1545 MHz and Nsight Compute 386 MHz with
`--clock-control none`. The brake comes from the laptop's power delivery.

Consequences: speedups measured under the same brake remain comparable, but the
laptop per-row and per-colour costs above (for example "about 10k cycles per
row" against 1.5k on the RTX PRO 6000) are in 383 MHz time, so laptop
conclusions about latency against arithmetic need a re-check with full
clocks. A probe in the box-grid island kernel (30 colours, no small islands)
measured 4.9 us of column solves and 0.74 us of barrier per colour step, 790 us
per iterate launch, about 3.1 us and 1.2k cycles per row on average at 383 MHz.

Separated rows: after settling, the box grid has 85% speculative rows and 90%
fully separated columns (37,820 columns, 30 colours), the bottle bed 70% and
57%, the tower grid 4% and 0%. Skipping an unloaded speculative row that still
opens before its projection (exact; bitwise-identical hashes) made every scene
slower: box grid 35.7-37.0 against 32.4-33.6 ms, tower grid 100.5-101.0 against
98.1-98.9 ms, bed 50.1-53.4 against 48.0-50.8 ms. The extra impulse loads and
the divergent branch cost more than the skipped projection; reverted. Removing
such columns from the colouring (fewer colour steps) remains untested.

With `rigid_gap=0.01` the box grid has 3,600 columns in 900 islands of 3 colours
and runs 24-27 ms against 32-35 ms at the default 0.1 gap; the island iterate
kernel still takes about 600 us per launch. Letting one lane walk a whole
narrow island (at most two columns per colour, claimed in batches of a block's
island lanes) instead of a block synchronizing after each colour was bitwise
identical but slower: 38-42 against 24-27 ms on that grid, bed 49-57 against
46-54 ms, default box grid 33-36 against 32-34 ms; reverted.

## Collision round on a laptop GPU (2026-11-30)

Four bitwise-identical changes cut one bottle-bed `collide()` from 5.76-5.80
to 5.19-5.23 ms (frame 46.2-46.6 to 45.2-45.4 ms; Kapla 92.8 to 91.5 ms):
refined convex manifolds write their contacts on the refine stream instead of
waiting for the slowest refinement; the split portal (MPR) kernel is capped
at 128 registers (4 instead of 2 blocks per SM); each chunked SAP chunk
reserves its pairs with one atomic so they stay adjacent for the narrow
phase; the chunked sweep starts at 64 instead of 256 overlaps per shape.

After that, one bed `collide()` is about 0.89 ms broad phase, 3.3 ms narrow
phase and 0.95 ms sort, match and export, with the three narrow-phase chains
within 200 us of each other. The slowest refinement pair costs up to 560k
cycles, 95% in 2-3 GJK calls of the raycast at 1e-7 tolerance. Measured and
not kept: register caps on the GJK, manifold and mesh-triangle kernels, fewer
refinements per warp, inlined support maps (slower, contacts changed), a
high-priority refine stream, GJK stopping at the contact threshold (neutral
although 23% of pairs make no contact), chunked SAP with per-pair atomics,
and one warp per SAP chunk.

## Full-coordinate robots, round 8 (2026-11-30)

About 70% of the 1,024 G1-with-hands worlds never went idle: D6 rows held at
a bound by impulses near 6e-7 changed by about 6e-14 per sweep as the color
order alternated. Counting only changes above 1e-5 of the impulse as a
change idles every world after sweep 0 and cuts G1 with hands from 58.0 to
51.2 ms per frame (29-DOF G1 bitwise unchanged, Anymal unchanged).

Measured and not kept: testing the drive bounds in the right-hand-side kernel
(scan 77 to 24 us, right-hand side 80 to 126 us, G1 unchanged at 58.0 ms);
reusing the relaxation tree factor at the next warm start (exact, but the
benchmarks run one substep per step and re-import body state, so it never
applies); preparing D6 joint rows in one parallel launch (G1 with hands 52.8
to 52.3 ms, about 200 lines for 1%). `prepare_direct_equality_rows` (about
575 us per launch on G1 with hands) is L1TEX bound by strided spatial-vector
stores; a coalesced row layout would need every consumer changed.

## Full-coordinate robots, round 9 (2026-12-01)

RTX 3080 Laptop (power-braked), `maximal_direct`, 1024 worlds, captured
frames, steady repeats; all changes bitwise on the 29-DOF G1 (G1 with hands,
H1 and DR Legs hashes differ run to run).

| Commit | Change | Effect |
| --- | --- | --- |
| `8c40b3f9d` | Direct rows stored local-major (`[structural, local]` indexing through transposed views) | Row preparation 978 -> 129 us per launch (eager G1 with hands); G1 with hands 56.1 -> 53.7, 29-DOF G1 38.4 -> 36.6 ms |
| `8c1b7dfda` | One graph conditional on `_sweep_changed` replaces the idle sweep's gated right-hand side, solve, apply and bound-scan launches | 29-DOF G1 34.05 -> 33.6, G1 with hands 49.8 -> 49.1, H1 25.7 -> 25.4 ms |
| `ff18db837` | Diagonal pass stores each row's endpoint responses; assembly reuses them | 29-DOF G1 33.8 -> 33.3, G1 with hands 49.3 -> 48.6, DR Legs 107.2 -> 105.7 ms |
| `06f956e9e` | Assembly reads packed per-entry and per-row records (static endpoint incidence) instead of chasing joints | Assembly 623 -> 529 us; G1 with hands 48.8 -> 48.3, DR Legs 105.4 -> 104.4 ms |

The local-major layout costs the per-body gather its same-joint adjacency
(44 -> 109 us eager). Measured and not kept: sorting each body's incidences
local-major (G1 with hands 49.7 -> 49.8 ms, changes the summation order);
an incidence-ordered wrench copy written by the diagonal pass for the CUDA
gathers (bitwise, but 29-DOF G1 33.1 -> 33.8, G1 with hands 48.5 -> 49.3 ms:
the scattered copy stores cost more than the gather saves). Nsight on the
assembly before the packed records: L1TEX-bound (80.8% pipe, 36% excess
sectors), 2.77M entries for 1024 G1 with hands.

## Kapla and bottle-bed follow-ups (2026-11-30)

Merged warps per island block (bitwise identical): 6 instead of 4 slows the
tower grid to 110-131 ms (base 98) and the bed to 54-59 ms (base 47-50); 2
speeds the tower grid to 92.2 ms but slows the box grid from 12.8 to 13.5 ms.
No count wins everywhere, so the split stays at 4. Replacing the contact tile
index division and modulo by a shift and mask is unchanged (the compiler
already does it). Kapla has no separated rows (0 of 249k), so dormant columns
cannot reach it.

Kapla runs its iterate as about 800 per-color launches per frame because
overflow mass splitting with packed contact headers and rows and the
endpoint-owner partitioner excludes the persistent island sweep. Switching
all four off (greedy partitioner, which also drops the example to 6
iterations) runs 153.6-154.3 ms per frame against 94.6-94.8 ms for the
packed configuration: the packed mass-split path stays Kapla's fast path.

Dormant contact columns do not reach the bottle bed: 57% of its columns are
separated, but the bottles ride a moving conveyor, so the world speed bound
keeps them awake. A per-island bound gains nothing (the bottles form one
connected island moving at conveyor speed), and a relative-velocity bound
stays as loose because bottles slide along static guide rails at conveyor
speed.

## Contact-scene column sweeps on a laptop GPU (2026-12-03)

RTX 3080 Laptop (power-braked, about 360-383 MHz SM clock), captured frames.
Eager per-kernel sums: the tower grid spends 69% of its GPU time in
`phoenx_iterate_islands` (2.0 ms per launch, 32 per frame), 8% in relax and
7% in cached prepare; Kapla 61% in `phoenx_singleworld_iterate` (800 color
launches of about 81 us per frame).

The tower grid is one merged island of 91k columns in 7 colors (21k, 20k,
20k, 18k, 10k, 1.3k, 10 columns), so each of the 6,144 merged threads (48
blocks of four merged warps, 190 registers) sweeps about 3.4 columns per
color step; the box grid has 36k columns in 3 colors. Temporary `clock64`
probes in the rigid column sweep (cycles; tower grid, iterate / relax):

| phase | iterate | relax |
|-------|---------|-------|
| column header | 564 per column | 531 |
| body velocities, masses, inertia | 3.2k per column | 2.9k |
| row loads and projection | 5.5k per row | 5.2k |
| row impulse application | 0.84k per row | 0.65k |
| between rows | 1.1k per row | 1.3k |
| merged thread per color step | 84k solving + 17k barrier | 61k + 21k |

Nsight Compute on one tower-grid iterate launch (single-pass metrics work;
multi-pass replay of `phoenx_singleworld_iterate` under Kapla hung): L1TEX
throughput 82% of peak, L1 hit rate 34%, L2 hit rate 28%, 254 MB read from
DRAM per launch (about 700 B per row), 4 of 32 bytes used per sector, one
active warp per scheduler, long-scoreboard stalls 51% of issue gaps. A row
loads about 28 fields, each its own 64-byte stretch of a contact tile, after
the previous row stored its impulses; the 128 merged threads of an SM touch
far more lines than L1 holds, so later rows of a column miss again although
they share sectors with the first. Kapla's cooperative sweep (four lanes per
column, 3.45 rows per column) measures 3.0k cycles per row project and 1.6k
per column for the body loads.

Measured and not kept:

| idea | result |
|------|--------|
| Four lanes per column load the next four rows at once, one row each, then solve them in order with velocity shuffles (lean unpacked sweeps, iterate and relax) | tower grid 102.7 -> 96.6 ms, box grid 12.3 -> 14.5 ms (4x fewer columns in flight), and not bitwise: identical code with one lane per group already differs at 3e-8 m/s after three frames |
| Cached warm start: a column's rows load four at a time (unrolled, sums in row order) | bitwise; tower grid 98.4 -> 97.4, box grid 12.51 -> 12.43, bed 46.5 -> 47.1 ms (noise) |

The remaining lever for the thread-per-column sweeps was the L1 footprint of
a row (one sector per field per row); see the next section.

## Contact row groups (2026-12-04)

Contact tiles now store fields in groups of four dwords,
`[tile, group, k % 16, field % 4]`, with the derived fields ordered so that
a rigid row solve reads six 16-byte groups: frame (normal, tangent1 x;
tangent1 y z, anchors), `(eff_n, eff_t1, eff_t2, bias)`, `(bias_t1,
bias_t2, mobility_nt1, mobility_nt2)`, `(mobility_t1t2, r0)` and `(r1,
pd_eff_soft)`. Prepare, rebase, ingest and the row copies store whole
groups; storing single fields 16 bytes apart made them 1.3-2x slower
under Kapla until they did. A warp whose lanes take consecutive rows still
reads whole lines. Layout only: every state hash is unchanged.

Captured ms/frame on the laptop GPU, best of three, interleaved:

| scene | before | after |
|-------|--------|-------|
| tower grid | 94.39 | 66.72 |
| box grid | 12.31 | 10.89 |
| bottle bed | 46.05 | 43.06 |
| Kapla | 91.70 | 91.15 |
| bike | 96.17 | 95.90 |
| mixed playground | 220.13 | 216.12 |

Geometric mean 1.10x. Nsight Compute on one tower-grid iterate launch:
global load sectors 11.46M -> 6.41M, requests 479k -> 266k, DRAM read
266 -> 93 MB, L1 hit 34 -> 51%, L2 hit 33 -> 52%, still 190 registers.
Kapla under locked clocks: frame 101.4 -> 100.9 ms, its cooperative iterate
unchanged (61.44 -> 61.56 ms).

Measured and not kept:

| idea | result |
|------|--------|
| Load the next row's six groups while the current row solves | bitwise; tower 67.3 -> 66.3 ms, box unchanged (1.5%) |
| Tiles of 1, 2, 4 or 8 contacts instead of 16 | bitwise; tower 67.1 -> 63.5 / 64.3 / 65.3 / 67.2 ms and box 10.85 -> 10.9 / 10.64 / 10.7 / 10.85 ms, but Kapla 91.3 -> 93.0 (1) and 92.7 (2) ms, mostly in the lane-per-row rebase kernel (+0.8 ms per frame at width 2); the bed is unchanged. A width per container (wide for packed rows, narrow for island sweeps) would need runtime tile shifts in every accessor for about 1% geometric mean |

## Suzanne flood in Sponza (2026-12-04)

Scene: `example_phoenx_suzanne_flood`, Sponza courtyard (262k triangles,
texture SDF), Suzannes thrown at 400/s, RTX PRO 6000 Blackwell, null
viewer, physics ms/frame at frames 1200-1500 of 4,000 monkeys.

Baseline: 18.1-18.4 ms/frame, 260k contact rows on 14.9k touching pairs
(17.5 rows per pair, p90 28, max ~125), 90-92% of bodies awake, median
speed 1.0 cm/s. GPU 15.9 ms/frame: the mesh-SDF global-reduce kernel 8.0
ms, PhoenX iterate 3.5, prepare 1.8, relax 1.0, rebase 0.3. Broad phase
hands the narrow phase 58.7k monkey pairs (3.7 touching pairs per monkey
on average) and 170M edges per frame, about 2,900 per pair; only 13.8M of
them pass the SDF box gate, and 31k of the 42k non-touching pairs have no
edge near the other monkey's SDF box at all.

Kept: edge-cluster cull. Each packed edge set gets clusters of 32 edges
along a Morton curve with a bounding sphere around their edge spheres.
Sets below `MESH_EDGE_TREE_MIN_EDGES` (which previously walked every
edge) now test each cluster against the same texture-SDF box gate first,
and the block walks only the surviving clusters. The gate on the cluster
sphere is a conservative superset of the per-edge gate, so the accepted
edges, and therefore the contacts, are identical. A test compares them
with the full walk for both mesh-mesh kernels. Flood: 18.1-18.4 -> 14.5-14.9
ms/frame, same rows and settling. Cross-scene A/B, ms/frame, base/new,
two alternating runs each, contacts identical where the scene is
deterministic:

| scene | before | after |
|-------|--------|-------|
| mesh toybox | 2.600 / 2.603 | 2.610 / 2.615 |
| monkey bucket | 7.229 / 7.245 | 7.243 / 7.247 |
| ring toss | 2.979 / 2.980 | 2.986 / 2.988 |
| PhoenX nut and bolt | 35.96 / 36.52 | 36.72 / 36.91 |

Nut and bolt pays ~1.5%: its thread pairs touch everywhere, so no
cluster is culled and every edge pays the cluster pass and one extra
dependent load. Cluster size 32 is one warp; offline estimates for 16,
32 and 64 gave 38, 40 and 45M edge tests against the 163M of the walk.

Measured and not kept:

| idea | result |
|------|--------|
| Edge tree (`MESH_EDGE_TREE_MIN_EDGES`) down to 512 | the serial per-pair BVH walk: narrow phase 8.4 -> 79.7 ms |
| Voxel-depth slots off | 262k -> 223k rows, 18.1 -> 13.4 ms, but settling worse (median speed 1.0 -> 2.2 cm/s, 96% awake), and the slots keep deep contacts for a bolt tipping onto the ground |
| Pack edges in cluster (Morton) order, dropping the index indirection | nut and bolt still +2.4%; reordering edges changes corner ownership and reducer ties: toybox 1771 -> 1898 contacts and +7% time, bucket 7498 -> 7890 |

### Per-body sleeping in the flood (2026-12-04)

Island sleeping cannot sleep part of the flood: the pile is one contact
island, and a few monkeys still sliding or rocking above 5 cm/s keep it
awake (99.2% of 24k bodies awake). Kept: `sleeping_granularity="body"`,
now the flood's default. Contacts no longer join islands (joints still
do), so each body counts its own quiet frames. While a body sleeps it is
immovable during the substeps (inverse mass and inertia set aside and
restored after them): its contacts with other sleepers and the ground are
not detected, so a finite mass would let an awake load push it through
its supports, and island sleeping's kept-mass "ghost" velocity (8.3 cm/s
at a 1:1 mass ratio) woke it at once. An immovable body at rest is exact
for a neighbor whose contact point rests on it. So after the substeps a
sleeper wakes when an awake neighbor's contact point on it moves faster
than the threshold, in any direction. Waking then, before the next
collision pass, means the next step finds all of its contacts, so
nothing sinks or pops. Contacts with an awake body keep their warm start.
Island mode is bitwise identical to before (flood dump at 900 frames);
per-body mode is bitwise reproducible.

Physics ms/frame and awake share, island -> body: 4k monkeys at frame
1500, 14.47 -> 13.95 ms, 87.0 -> 72.6%; 24k at frame 4200, 73.64 ->
58.14 ms, 99.2 -> 71.8%. Collision dominates, so sleepers save mostly
the pairs with both sides asleep, which the broad-phase filter drops.

Measured and not kept:

| idea | result |
|------|--------|
| Sleep a body only when all its contact neighbors are quiet (1-ring) | 4k: 77.6% awake, 14.11 ms; jittering monkeys keep their neighbors awake |
| 1-ring plus the motion metric at 5 mm | 4k: 80.7%, 14.19 ms |
| Wake on the neighbor's body speed plus a spin bound | a spinning body woke every neighbor within the contact gap |
| Sleepers keep their mass in the solve | ghost velocity woke them each step |
| Wake only when the contact point moves toward the sleeper | 4k: 67.3%, 13.74 ms; 24k: 53.3%, 50.41 ms; but a support sliding or falling away leaves its sleeping load floating (regression test: load moves 0.0 mm) |

Collision-only time (`collide()` alone, graph replay, median of 20)
after the cluster cull: 6.9 ms at 4,000 monkeys, 61.7 ms at 24,000
(1.90M rows, 700k mesh-mesh pairs, 99% awake). Breakdown at 24k by
disabling stages at run time: pair setup + cluster and edge cull 34.0
ms, edge search 5.0, contact geometry 5.4, reduction and export 9.0,
flat pass ~8. At 4k the cull tests 67M edges per frame in 2.1M
surviving clusters (of 5.3M tested) and accepts 5.4M (8%).

Kept: flat-sample edge list. The ordinary mesh-mesh pass flagged a block
when any of its samples had a flat SDF gradient, and the flat pass
replayed all edges of that block. A block grid-strides over ~230 pairs
at 24k, so one flagged block was a long serial tail. The ordinary pass
now lists up to `MESH_FLAT_EDGE_CAPACITY` = 256 (combo, mode, edge)
entries per block and the flat pass revisits only those; a block that
overflows replays as before. Contacts are bitwise those of the replay
(test). Collide 24k: 61.7 -> 53.4 ms; 4k: 6.97 -> 6.90 (no flat blocks
there). Nut and bolt has no flat blocks either; its A/B against the
cluster commit is 37.2 / 37.4 vs 37.6 ms (second pair; the first new run
read 40.7 under a concurrent test job). Toybox, bucket, ring toss
unchanged in time and contacts.

Kept: parallel edge-tree walk. Disabling stage by stage at 24k showed
that the pairs of monkeys with Sponza's tree-backed edge set (24k of 700k
pairs) cost ~11.5 ms. Every lane stepped through all hits of the
pair's tree query in the same order and kept every 128th, which makes the
traversal a serial chain of dependent node loads per block. Now the block
expands the query's overlapping nodes breadth-first (deterministic order
by a block scan, so all blocks of a pair agree on the frontier) until the
frontier would outgrow the block, the pair's blocks take turns over its
entries, and each lane walks the subtree of one entry
(`implicit_bvh_query_aabb_next_in_subtree`). Hits and contacts are
unchanged: tree vs walk tests for both mesh-mesh kernels, a BVH test
that the subtree walks of a level partition the hits, and the 1,500-monkey
flood is bitwise identical to the previous commit over 600 frames
(body_q and contact hashes every 100 frames). A first version that
pushed the frontier with atomics gave each block of a pair a different
frontier, so edges were walked twice or never; the hash check caught it.

| scene | before | after |
|-------|--------|-------|
| flood 4k collide | 6.90 ms | 5.51 ms |
| flood 4k physics | 14.5 ms/frame | 12.9 |
| flood 24k collide | 53.4 ms | 48.9 |
| PhoenX nut and bolt | 37.62 / 37.50 | 23.39 / 23.36 |
| mesh toybox | 2.664 / 2.660 | 2.663 / 2.669 |
| monkey bucket | 7.371 / 7.379 | 7.404 / 7.405 |
| ring toss | 3.039 / 3.033 | 3.057 / 3.049 |

Contacts unchanged in toybox, bucket, ring toss; nut and bolt varies
run to run in both columns.

Measured and not kept (cull):

| idea | result |
|------|--------|
| Min pyramid of the stored samples per coarse cell, rejecting a cluster when the bound over its box exceeds the contact threshold (rigorous for every sampler) | no cluster is rejected: Suzanne's SDF has 7x7x7 coarse cells and Sponza's ~0.6 m cells, so every cell a cluster near a monkey touches holds surface samples. 24k collide 54.6 vs 54.7 ms |
| Upper estimate for any finer bound: reject a cluster when the SDF at its center exceeds radius + threshold (not rigorous) | 4k collide 7.16 -> 7.02 ms (-2%) and 5 contacts differ; the clusters that pass the box gate really lie near the other surface, so a finer pyramid cannot pay for itself |

Reducer overflow at 24k. The example sized the mesh-reduction candidate
buffer at 128 per monkey (3.07M); 24k needs 3.20M, so ~540k candidates a
frame were dropped (reported by the overflow warning): 1.92M instead of
2.02M rows, and the run was nondeterministic. Kept: the automatic
`max_triangle_pairs` estimate now counts rows reserved for runtime shapes
as shapes on bodies; it treated them as static (no body yet) and fell to
its 1M floor. The flood now uses the estimate (9.2M, clipped with a
warning to the deterministic packing limit 2^22 - 1 = 4.19M) instead of
its own constant: 276 MiB of triangle-pair and reducer buffers against
~220 MiB before. At 4k nothing overflowed and the run is bitwise
unchanged over 900 frames; its budget grows from 512k to 1.54M, and the
4x larger reduction hashtable that comes with it cuts 4k collide from
5.28 to 4.74 ms. 24k: 0 overflows (3.20M candidates), 2.02M rows,
collide 46.5 ms, and two 4,200-frame runs hash identically. The 24k
hashtable (2^20 entries for 840k keys) still warns that it is over 80%
full.

Rejected: block-local pre-reduction of reducer candidates. Every reducer
slot (12 normal bins x 6 spatial directions + depth, 100 voxel depth
slots) is an atomic max over (priority, score, fingerprint, id), and the
fingerprint is unique per pair key, so a slot's winner is the maximum
over its candidates and also over the candidates of its own block.
Dropping contacts that hold no block maximum (shared-memory atomic max
over the block's 184 slots) is therefore exact: rows bitwise identical
at 4k over 900 frames, and a test failed when voxel holders were
ignored. It does not pay, because the global reducer already pre-prunes
by reading the slots: 4k sends 446k candidates for 255k rows, so at most
the excess can go, and survivors still pay the hashtable probe.

| variant (collide ms, candidates) | 4k | 24k, enough candidate room |
|------|------|------|
| base | 5.28, 446k | 46.5, 3.20M |
| per drain round, two barriers per round | 5.88, 350k | - |
| running maximum per (pair, block) combo, no barrier per round | 5.61, 365k | 49.0, 2.87M |

Also rejected: a combo -> pair table replacing the global kernel's binary
search over block offsets: bitwise identical, 4k collide 5.35 -> 5.30 ms,
24k within noise.

Fewer rows per pair. Reducer state at 4k: 14.5k touching pairs, 255k
rows (17.6 per pair), 64.3k normal-bin entries and 46.2k voxel entries;
4.43 normal bins per pair (p50 5, p90 7, max 12) and 3.32 distinct
winners per bin (1..7 winners: 12.2k, 10.5k, 11.4k, 13.4k, 10.4k, 4.6k,
1.9k bins). Exporting no spatial slot of any normal bin (deepest and
voxel slots only) bounds what a manifold rule can save: 255k -> 90k rows
and 12.2 -> 9.8 ms/frame. A curved Suzanne patch spreads its normals over
~5 bins of ~3 points each, so the rows come from bins per pair, not from
crowded bins. Measured and not kept (4k flood, ms/frame of the run, same
script; base 12.2-13.0 ms across sessions):

| idea | result |
|------|--------|
| 4-point manifold per normal bin (deepest, farthest, largest triangle, largest added area; voxel slots kept) | rows -8% (235k), physics 12.17 -> 12.55 ms, collide +0.3 ms, awake 0.870 -> 0.891 |
| Per-pair patches: the deepest winner seeds a patch of winners within an angle of its normal, 4 points per patch, normal of the seed | 10 deg: rows -0.3%, 13.03 -> 14.49 ms; 20 deg: -12%, 13.40 ms, awake 0.838; 30 deg: -13%, 13.23 ms, awake 0.923 and median speeds +17%. The thread-per-pair selection costs 0.8-1.6 ms of collide |
| Reduction hashtable factor 0.25 -> 0.5 | 24k collide 46.46 -> 45.47 ms (-2%), 4k within noise, +71 MiB |
| Pair pre-test with the kernel's own cluster and tree-root box gates, per pair before the mesh kernel | keeps 48.7k of 57.8k pairs at 4k and 533k of 687k at 24k (touching: 14.5k and ~110k); box gates on 32-edge cluster spheres are far looser than the SDF, so at most ~2 ms of the 24k per-combo setup could go. Not built |
| Direct-mapped reducer slots per pair instead of the hashtable | not built: 184 slots (1,472 B) per pair, 785 MB for the 533k pre-tested pairs at 24k against 71 MiB of hashtable, and probing is not the cost (a 2x table saves 2%) |

## Kapla, bike and playground after the row groups (2026-12-04)

Laptop GPU, one eager frame after warm-up. Kapla (Nsight Compute, locked
clocks, 101.6 ms): `phoenx_singleworld_iterate` 60% (800 launches; per sweep
nine regular colours of 58-65 us and the overflow partition at 224 us),
relax 7%, broad phase 5%. Bike (123 ms of kernels): the four colour-group
sweep kernels 48 ms, PCR `_grid_solve` 18 ms, `_reduce_blocks` 8 ms. Mixed
playground (282 ms): single-world iterate 79 ms (800 launches at 98 us),
single-world prepare 26 ms (160 per-colour launches: joints keep the
gathered colour-free contact prepare off), PCR 21 ms, relax 18 ms. Nsight
Compute hangs on the bike's graph-replayed frame; time it eagerly with
`wp.ScopedTimer` and the graph disabled.

A Kapla regular colour is one pass of 384 x 32 threads; every SM is active
about 20k cycles (min 18k, max 24k), so its time is one lane's chain on every
SM, not a tail. The overflow partition needs about 37k lanes for 12,288
threads, three passes of that chain (3.6x a regular colour); at 180 registers
an SM holds at most 11 warps, so a larger grid cannot reach two passes.

The overflow partition is instruction-bound, not pass-bound: 2.9M warp
instructions in 222 us (0.76 per SM cycle, 15 MB DRAM read), about 3.2k
instructions per element against 2.6k in a regular colour, and 11 instead of
8 blocks per SM (two passes instead of three) left it at 230 us. Each
element initialized both body copies with a binary search of the partition
list, the copy pose and an integrated orientation. Contact sweeps without
joints read only copy velocities, at the slots stamped on the column, so
they now copy velocities to those slots alone (prepare and kernels with
joints keep the full copy): overflow 224.1 -> 184.9 us, sweep 777.3 ->
739.6 us, Kapla 91.09 -> 87.70 ms per frame with an identical state hash.
Tower grid, box grid and the bed take other paths (hashes and times
unchanged).

Measured and not kept:

| idea | result |
|------|--------|
| Eleven instead of eight single-world blocks per SM (overflow in two passes) | overflow 224 -> 230 us, sweep 775 -> 819 us |
| Velocity-only overflow copies per element (runtime test on joints) so kernels with joints use them for contact elements | bitwise; mixed playground 203.9 -> 201.8 ms, Kapla 87.70 -> 88.18 ms against the joint-free compile-time path |
| Each cooperative lane loads its first row's six groups before the ordered row chain | bitwise; Kapla sweep 775.2 -> 775.0 us under locked clocks, registers 180 -> 208. The row loads are off the critical chain now; the chain is the row arithmetic |

### Gathered joint preparation (2026-12-05)

The mixed playground kept the per-colour prepare (160 launches of 161 us,
25.7 ms of a 281 ms eager frame) because its joints warm-start in colour
order. The colour order only serialises velocity writes, and D6 row
geometry reads positions alone, so joints now join the gathered prepare:
one launch over the coloured element list prepares every PGS joint's D6
rows (copy-scaled masses for overflow joints, as in the overflow sweep)
and stores the warm-start impulses on both bodies; the per-body gather of
`ContactBodyEntries` adds them beside the contact rows, in colour order
within each body's list. Warm starts are summed per body instead of applied
row by row, so the trajectory changes by rounding; joint-free scenes keep
their state hash (Kapla 3593584156397f7e both ways, 87.9 / 87.7 ms).
Playground eager kernels 281 -> 265 ms; captured, interleaved, best of
three: base 206.3 / 206.1, new 196.2 / 196.1 ms (-4.9%). `test_final`
passes on both (no G1 fallen, chain gap 3.2 um against 4.4 um).

A first version kept a joint-only colour sweep beside the gathered contact
rows: 25.7 -> 18.5 ms of prepare, because each regular colour still cost
42-51 us for the serial D6 chain of its few joints (the overflow 109 us,
with velocity-only copies for its contact elements).

Measured and not kept:

| idea | result |
|------|--------|
| Skip rows without accumulated impulses whose normal solve stays at zero (one-lane coupled rows), before the tangent and apply work | bitwise on the bike (hash 0f6c4a54da1e50b4), but slower: 101.9 / 101.7 against 97.4 / 97.3 ms. The sweep kernel is at 249 registers; the extra loads and branch cost more than the skipped arithmetic |
| One block of all PCR tasks (38 for the bike, 19 warps) with block barriers instead of the persistent grid's barriers (64-register cap so 608 threads fit) | bitwise, bike 97.1 -> 121.5 ms. Without the cap the 608-thread block does not launch (error 701). The level loads of one SM cost more than the grid barriers save |

Bike sweep, Nsight Compute on one eager iterate launch (386 MHz): 617 us,
249 registers, 4.3 cycles per issued instruction, no spills. Instruction
counts put about 60% of the rows on the unloaded branch of the coupled
projection (zero normal impulse), so most rows are speculative.

### Edge search by coverage (2026-12-04)

The edge tree made `nut_bolt_sdf --solver xpbd --benchmark` drop from
~1250 FPS (dae23d03a~1) to ~50, ~121 after the parallel walk. Nut
(15,919 edges) and bolt (48,526) both get trees, the partner's SDF box
covers the whole other part, so the query culls nothing, and the load
balancer charged each tree-backed side one block.

Kept: a pair against a set with a tree now measures how much of the
set's box its query box overlaps (`mesh_edge_set_coverage`, product of
per-axis overlap fractions in unscaled mesh coordinates). Below one edge
per cluster (1/32) it queries the tree; a query box covering the whole
set walks every edge (nut and bolt); anything between walks the
clusters. Sets without a tree keep the cluster walk, and sets of at most
one block of edges (128) walk every edge. The load balancer charges one
block only when a pose-free bound (`mesh_edge_set_coverage_bound`: a
cube as wide as the SDF box diagonal) says the tree pays, so a covering
pair is spread over blocks again. Contacts are bitwise unchanged
(tree, cluster and flat-list vs walk tests; a test of the three
choices). Pre = dae23d03a~1, tip = f49092792, alternating runs:

| scene | pre | tip | new |
|-------|-----|-----|-----|
| nut and bolt xpbd, FPS (600 frames) | 1254.1 / 1256.0 | 121.1 / 121.5 | 1250.1 / 1254.3 |
| nut and bolt PhoenX, FPS (600 frames) | 361.9 / 361.9 | 96.1 / 96.0 | 365.6 / 365.6 |
| flood 4k collide (frame 1500), ms | no flood example | 4.389 / 4.347 | 4.349 |
| flood 24k collide (frame 4800), ms | no flood example | 32.61 / 32.78 | 32.38 |
| mesh toybox, ms/frame | 2.596 / 2.601 | 2.627 / 2.635 | 2.624 / 2.636 |
| monkey bucket | 7.261 / 7.255 | 7.308 / 7.299 | 7.294 / 7.289 |
| ring toss | 2.992 / 2.991 | 2.999 / 3.000 | 2.997 / 2.995 |

Toybox, bucket and ring toss have no tree-backed set, so they run as on
the tip. Against a full edge walk on the same code (edge table emptied),
the cluster walk costs the toybox 0.3% (2.636 vs 2.628 ms, three runs
each) and saves the bucket 0.2%; the rest of their gap to pre lies
outside this series (the full walk on the new code is still ~1% above
pre in the toybox).

Measured and not kept:

| variant | result |
|---------|--------|
| Pose-free coverage for the tree decision only, cluster walk otherwise | nut and bolt xpbd 1264 FPS (100-frame benchmark), flood 4k neutral; superseded to also drop the clusters for covering pairs |
| Coverage for every set above 128 edges, plain walk when it is 1 | flood 4k +0.7%, 24k 32.61 -> 33.33 ms: the per-(pair, mode) query-box math costs more than it saves, and the box's axis-aligned bound in mesh space covers a neighboring monkey whole while the oriented SDF-box gate still culls its corners |
| Plain walk only when the set's box lies inside the oriented SDF box, for every set | flood 4k 4.51 ms, 24k 33.78 ms: still more setup per pair |
| Copy of the whole `MeshEdgeTree` entry per pair (arrays included) instead of field reads | flood 4k +1.8% (4.44 vs 4.36 ms) |
| Never walk clusters | nut and bolt xpbd 1247 FPS, no better than clusters: their cost there is not the cluster pass |
| Clusters only below half coverage | toybox unchanged (2.638 vs 2.636 ms) |

## BikeTransmission and mixed playground on a laptop GPU (2026-11-30)

Captured frames on the RTX 3080 Laptop: BikeTransmission 107 ms at
`db5827a9c` and 106 ms at `8160b35f3`; the mixed playground 224 ms at
both. The robot-scene work of the previous rounds does not reach them.

Bike profile (one eager frame, 162 ms of kernels, 3,899 launches): the four
mass-splitting colour-group sweep kernels take about 69 ms (630-760 us per
launch, 96 launches), PCR solves of the chain about 45 ms (1,536
`_reduce_rhs_kernel` launches). The colour groups are 31 colours in slabs of
two; colours 2-30 are SDF contact columns of 20-64 rows, so each slab is one
thread walking up to about 120 rows at about 8k cycles per row. Nsight
Compute: one warp per SM issues every 3.6 cycles, 86% of instructions are a
658-instruction row body (400 FFMA/FMUL/FADD, 27 loads), so the chain is
dependent arithmetic, not memory.

Measured and not kept: eight slot lanes preloading a batch of rows
(geometry, effective masses, biases, mobilities) so the owner solves from
registers, with velocities passed by shuffles: sweeps unchanged
(700-800 us), frame 112 ms. `parallel_contact_prepare=True` in the example
gives 99 ms and passes all nine bike tests (maximum hinge error beyond chain
play 0.42 degrees against 1.75 degrees serially on locally extracted meshes);
the example keeps the serial prepare chosen for drivetrain stability.

Balancing the colour groups (longest-first: each colour, costed by its
longest column times block passes, goes into the least loaded group) cut the
worst slab chain from 120 to 79 rows and the frame from 109 to 87-101 ms,
but the loaded chain then stopped transmitting power (0.2 W, and 2.2 W with
the joint colours kept in place, against the required 3 W) and left the
cassette at high cadence. Which colours share a mass copy is part of the
drivetrain's stability, so the grouping was reverted.

Graph-mode check: going from 4 to 2 solver iterations saves only 14 ms of the
109 ms bike frame, so its iterate sweeps are about 28 ms in captured frames;
the eager per-kernel sums overstate small-kernel scenes. Nsight Compute runs
the sweep at 386 MHz (even with `--clock-control none`) in the same ~600-690 us
as eager runs at 1545 MHz. Loading the next row's accumulated impulses before
the current row stores its own (they share a sector, and stores evict L1) left
the box grid (32.1-33.1 against 31.9-32.9 ms) and tower grid (107.3-108.2
against 108.1-109.4 ms) unchanged and was reverted.

## Batched humanoid comparison

Measured 2026-08-04 on an RTX PRO 6000 Blackwell with 20,000 worlds,
CUDA-graph replay, a 60 Hz outer step, four 1/240 s solver substeps, two
position iterations, one velocity iteration, sticky contact matching, a 5 mm
contact gap, no self-collision, and setup/capture excluded from frame timing:

| Solver | Frame time | FPS | World-steps/s |
| --- | ---: | ---: | ---: |
| PhoenX full, initial | 51.183 ms | 19.54 | 0.391M |
| PhoenX full, current | 31.693 ms | 31.55 | 0.631M |
| PhoenX reduced, initial | 9.365 ms | 106.78 | 2.136M |
| PhoenX reduced, current | 8.039 ms | 124.40 | 2.488M |
| MJWarp Newton/implicitfast | 6.948 ms | 143.92 | 2.878M |

MJWarp uses MuJoCo generalized coordinates and forms a small per-world Newton
system; it is not a maximal-body-coordinate comparison. Its transferable GPU
ideas are sparse active-work grouping, topology/static tile selection,
SM-aware grid-stride launches, and factor reuse only when the quadratic state
is unchanged. PhoenX retains its Hertz/damping-ratio contact law, reduced ABA,
full-coordinate fixed-pattern direct equality solve, and projected inequality
sweeps. Structural joint equalities do not run through production PGS. Its
remaining joint rows are limits, friction, and velocity limits; the internal
``joint_pgs_enabled`` name is an ownership mask for those residual rows.

The removed actuated-double-ball-socket kernels are absent from production
source and guarded by ``test_production_pgs_exposes_only_joint_inequalities``.
An observed kernel with that name came from the Warp 1.15 disk cache, not the
current 1.16 module graph. The deprecated ``solver_flavor`` and
``jacobi_max_colors`` constructor arguments remain no-op compatibility stubs
until their public deprecation permits removal. Other production Jacobi
references describe the intentional mass-splitting overflow schedule, not the
removed experimental joint solver.
The unused reduced-coordinate factor/advance fusion entry point was also
removed: it had no caller, assumed a 32-lane topology despite the production
8/16/32-lane selector, and was an abandoned experiment rather than a supported
solver path.

The largest retained full-coordinate gain builds contact equality RHS data
from the existing eight-contact mechanism-safe task packing. At 20,000 worlds
the raw contact capacity is 1.9M slots versus 255K grouped tasks. Packing reduced
the RHS kernel from about 1.054 to 0.327 ms per refresh and frame time from
34.57 to 31.69 ms. A general grouped-width sweep retained eight contacts per
task: four regressed 32.01 to 32.43 ms and sixteen regressed to 35.77 ms.
The grouped forward and backward triangular passes now share one global
workspace: descending back substitution overwrites a forward tile only after
its last read. Runtime stayed neutral, the 80-frame state check passed, and
the 20,000-world ``solution_permuted`` allocation fell by 2.611 GB.

Direct contact batches now store exactly the three physical RHS columns instead
of carrying a masked fourth column through the grouped triangular solve and its
consumers. On a warmed, graph-captured 2,000-world DR Legs continuation, five
50-frame CUDA-event brackets improved from 11.150 to 9.730 ms/frame (89.68 to
102.78 FPS, 12.7% lower). Matched ten-frame traces reduced the grouped solve
from 0.7434 to 0.5418 ms/substep, the Schur diagonal from 0.3057 to 0.2056
ms/substep, and each contact iteration from 0.1211 to 0.1055 ms. The
20,000-world full-coordinate humanoid median remained neutral at 31.589 versus
31.693 ms; reset-identical reduced-coordinate measurements were 8.106 ms versus
the prior 8.067 ms control and do not execute this path. Heterogeneous grouped
solves, direct/free-body coupling, closed-loop settling, multi-world coupling,
and the DR Legs CUDA-graph shock regression pass. Four- and sixteen-item groups
regressed DR Legs to 11.377 and 11.693 ms, respectively, while 64 workers for
the retained eight-item group measured 11.600 ms; keep eight items and 128
workers.

A second resident-grid probe targeted the grouped direct-contact solve on
2,048-world DR Legs. Only 2,048 of 9,472 task slots were active after settling.
A grid of 2,048 persistent task blocks improved an eight-sample, interleaved
same-solver median from 12.623 to 12.459 ms/frame (1.3%); 1,504 blocks regressed
to 12.900 ms and smaller grids lost more occupancy. Reverting to one contact
item per tile, paired with the 2,048-block grid, regressed to 16.581 ms/frame.
The bounded grid and narrow tile are therefore not retained. The production
16x24 triangular solve already uses cuSolverDx LTO. Nsight Compute hardware
counters were unavailable because the driver denied performance-counter access.

Velocity-invariant point-contact preparation now shares one direct equality
projection with its warm-start projection instead of projecting once on each
side of preparation. An alternating same-solver CUDA-graph bracket on 2,048 DR
Legs worlds reduced the median five-substep, two-iteration frame from 12.153 to
11.504 ms (5.3%). Patch friction and authored axial velocity limits keep the
original ordering because their preparation reads the projected velocity;
reduced coordinates do not enter this full-coordinate path. Direct-contact,
10,000:1 mass-ratio, joint-type, D6, cable, live-property-update, and scheduling
regressions pass. The scheduling regression fails with the previous dispatcher
ordering.

The grouped three-column direct contact solve now accumulates the six symmetric
contact Gram terms while its solution tiles are resident. Sixteen-row panels
use fixed 16-lane reductions; wider panels retain a general post-solve fallback.
This removes the equality-vector scan from the following Schur kernel. On the
same 2,048-world DR Legs workload (five substeps, two iterations), two
seven-bracket candidate runs measured 10.740 and 10.797 ms/frame median versus
11.436 ms/frame for the committed control, a 5.6--6.1% reduction. Combined with
the preceding projection change, frame time is about 11% lower than its 12.153
ms starting point. The five-substep walking path, captured shock recovery,
direct/free-body and mixed coupling, closed-loop drift, and extreme-mass-ratio
regressions pass. Dense Gram checks cover both 16- and 32-row panels. A
2,000-world full-coordinate humanoid was neutral (4.584 versus 4.603 ms/frame
median), so the retained claim is DR Legs rather than a broad humanoid gain.


After resident Gram accumulation changed the grouped solve balance, a new
2/4/8-item sweep selected four contact responses per triangular tile. On the
same 2,048-world DR Legs benchmark, four items measured 10.328 ms/frame median
versus 10.742 ms for eight (3.9% lower); two items regressed to 11.321 ms. The
worker count now follows the panel rows times the item count, keeping 16-row
panels at 64 workers and 32-row panels at 128. The independent 2,000-world
full-coordinate humanoid measured 4.506 ms/frame versus the prior committed
4.584--4.603 ms range. A matched 20,000-world bracket also avoided a scale
cliff at 39.259 versus 39.515 ms for eight items. Dense 16/32-panel residual
and Gram checks, direct-contact coupling, DR Legs shock and walking, and the
1,000:1 pendulum period regression pass.


Direct contact bias sweeps now execute their unchanged sequential iterations
inside one mechanism-owning block launch. This preserves the mechanism-local
Gauss--Seidel order and iteration count while avoiding a launch boundary and
reloading block state between the usual two bias sweeps. On 2,048-world DR
Legs, the seven-bracket median fell from 10.328 to 10.249 ms/frame (0.8%); the
independent 2,000-world full-coordinate humanoid fell from 4.506 to 4.461 ms
(1.0%). An 80-frame, 64-world matched rollout differed by at most 0.152 mm in
position, 0.00054 in quaternion components, 0.00373 m/s linear velocity, and
0.0699 rad/s angular velocity. Direct-contact coupling, captured shock, and
walking quality gates retain their physical thresholds.

A compact-suffix-aware resident grid was revisited after four-item grouping.
Capping at 4,096 blocks improved DR Legs to 10.227 ms, but regressed the
independent humanoid to 4.535 ms, while a 3,008-block grid regressed DR Legs to
10.746 ms; it was removed. Keeping four row accumulators per lane in registers
regressed DR Legs to 10.496 ms from occupancy pressure. Precomputing a compact
body/wrench-side descriptor for every direct matrix entry passed redundant and
extreme-mass tests but regressed to 10.398 ms because its extra metadata stream
cost more than cached endpoint tests. These experiments were removed.

A follow-up tested three broader locality ideas against the post-fusion graph.
Caching the four grouped contact IDs in a per-thread ``vec4i`` increased the
grouped-solve median from 332.84 to 341.56 us (+2.6%); the additional live
registers cost more than cached task-ID reloads. A topology-template
equilibration pass compressed DR Legs row/column metadata by about 2,048x,
but its two-dimensional scheduling increased the kernel from 52.08 to 56.00 us
(+7.5%). Finally, a 1 KiB resident equality accumulator removed repeated global
loads and stores inside contact sweeps. Warp tile indexing made first compilation
exceed 180 s; a native shared-memory accessor compiled in about 0.62 s but
increased the bias-sweep population from about 156.9 to 168.3 us (+7.3%) and
frame time from about 10.25 to 10.37 ms. All three candidates were removed.
The cached global accumulator already has the better occupancy/locality balance
on this GPU.

The reduced-coordinate humanoid also rejected a general four-lane topology
tier. It passed serial ABA and packed contact-row equivalence, but its 2,000-world
median regressed from 2.074 to 2.162 ms (+4.2%): fused advance/publication rose
from 59.17 to 77.62 us, external advance from 29.25 to 36.90 us, and factorization
from 43.97 to 46.27 us. The existing eight-lane floor supplies useful intra-tree
parallelism even when maximum breadth is only three. Changing the scalar packed
row builder from 48-thread blocks to 32 or 64 also regressed the complete graph
to 2.096 and 2.131 ms, respectively.

Direct equality matrix preparation now forms and equilibrates each diagonal
before assembling already-scaled off-diagonals. This removes a full sparse
matrix read/modify/write pass while retaining the FP32 fixed-pattern LLT. In a
20-frame Nsight Systems trace, diagonal preparation plus off-diagonal assembly
cost 133.58 us/substep versus 190.30 us for assembly, row scaling, and separate
equilibration (-29.8%). Two candidate medians averaged 10.047 ms/frame on 2,048
DR Legs worlds versus a matched 10.258 ms control (2.1% lower); the independent
2,000-world full-coordinate humanoid averaged 4.424 ms versus 4.507 ms (1.8%
lower). The one-frame scaled matrix differed by at most one FP32 ULP. Direct
mass-ratio, coupling, captured-shock, and walking quality gates pass; an 80-frame
64-world rollout stayed within 0.210 mm position, 0.00379 m/s linear velocity,
and 0.0639 rad/s angular velocity of the prior ordering.

The cooperative factor now keeps each freshly factorized diagonal tile
resident while processing its full off-diagonal panel rows instead of storing
and immediately reloading the same tile. A matched trace reduced factorization
from 261.79 to 247.54 us/substep (-5.4%). Two DR Legs candidate medians averaged
9.949 ms/frame versus a 10.056 ms control (1.1% lower); the independent
full-coordinate humanoid averaged 4.402 versus 4.432 ms (0.7% lower). An
80-frame DR Legs comparison kept every body pose and velocity byte-identical.
The related attempt to replace the serial partial-tail solve with a padded
cooperative tile was neutral at 100.32 versus 100.16 us and was removed.

Direct-system host setup now gathers and normalizes common axial joint axes in
bulk, constructs implicit-drive masks once, and vectorizes scalar axial dynamic
row ownership. With a warm kernel cache, the 20,000-world full-coordinate
humanoid's complete model build, solver setup, first frame, and CUDA-graph
capture decreased from 25.375 to 23.748 s (6.4%); the corresponding profiled
2,000-world construction decreased from 5.427 to 5.067 s (6.6%). A later
vectorized parent/joint transform composition reduced isolated 2,000-world
joint conversion from 0.4820 to 0.3855 s (20.0%) and current warm-cache total
Example construction from 2.872 to 2.768 s (3.6%). Every generated humanoid
joint array remained byte-identical to the scalar builder. These changes affect
only host setup and leave the captured runtime graph unchanged.

The direct contact Schur schedule is now restricted to worlds containing one
direct mechanism. Its single-owner sweep cannot represent a contact between two
separately factored mechanisms; partially owning only ground and same-mechanism
contacts left the remaining cross-mechanism friction rows split from their cable
equalities. In the 4,000-body cable pile, 615 of 883 settled contact points took
that split path. Keeping all contacts in the colored PGS/direct-alternation path
reduced 120-frame center drift from 3.99 to 0.078 mm, mean body XY displacement
from 8.54 to 3.04 mm, and maximum displacement from 99.55 to 72.42 mm. Captured
throughput improved from 34.73 to 52.02 FPS because the partial response build
and solves also disappeared. Drift remained 0.118 mm after 600 frames, and a
new example final-state check rejects regressions above 1 mm. One-mechanism-per-
world humanoid and DR Legs fleets retain the Schur fast path; a 20,000-world
humanoid census selected all 20,000 mechanisms. A single-world schedule with
one coupling sweep reached 74.53 FPS but raised maximum displacement to
92.02 mm, so that configuration remains rejected. Adding a second bias-free
coupling sweep improved both speed and local slip versus the corrected
multi-world schedule: 70.65 FPS, 0.237 mm center drift, and 62.88 mm maximum
displacement after 120 frames. At 600 frames, center drift remained 0.266 mm
and maximum displacement was 69.98 mm, versus 0.118 and 80.87 mm for the
multi-world schedule. The retained example is about 2.03x faster than the
original 34.73 FPS path. Reducing reserved contacts from 220,000 to 20,000 was
neutral at 52.29 FPS and is not retained.

Full-coordinate construction separately improved from
36.28 to 16.27 s; it is not included in FPS.

The default reduced point-contact path now refreshes cached relaxation
velocities inside the solve block that immediately consumes them, removing one
kernel launch per substep without changing row values or iteration ordering.
Three 100-frame CUDA-graph runs measured 124.1, 124.4, and 124.5 FPS versus
121.8, 123.3, and 123.2 FPS with only the fusion disabled (124.4 versus 123.2
FPS median). Cached-page reference parity and fused/separate contact-apply
regressions pass at 2e-6 tolerance.

A prototype kept all five 16-row tiles of the humanoid's grouped contact solve
in about 10 KiB of shared storage across both triangular passes. It measured
about 22.1 ms/frame, but failed the 80-frame bounded-state check while the
global-workspace control passed. Explicit barriers did not fix it. The likely
fault is an unsupported in-place triangular solve on aliased ``tile_view``
slices. A distinct-tile version passed the 80-frame check but regressed 29.77
to 30.14 ms. Native shared-view substitutions passed a tightened 1e-4 residual
gate and the rollout check, but one-thread-per-RHS measured 31.93 ms and a
four-thread subgroup version measured 34.06 ms. Revisit only if Warp gains a
correct optimized triangular solve for dense non-owning tile views.

Later reduced-coordinate residency and launch-amortization probes were also
removed. Topology-gated reuse of the existing resident relax-and-publish kernel
passed contact-count and publication parity tests but measured 122.4 FPS median
versus 124.4 FPS for the smaller retained refresh fusion. Mapping two contact
rows per thread halved the builder grid but left its kernel unchanged at
0.6282 ms versus 0.6283 ms and raised registers from 64 to 69. Folding factor
initialization into the reverse-depth kernel reduced their combined cost only
from 0.2388 to 0.2348 ms per substep, while first compilation grew to about
99 s. Compile-time publication/contact flags improved the isolated kernels by
about 0.077 ms per frame, but complete 20-warm/30-timed CUDA-event medians
regressed from 8.067 to 8.185 ms; specializing only the iteration count measured
8.145 ms. These results favor small producer-consumer fusion while keeping
larger factor, solve, and publication phases separate.

A fresh 20,000-world humanoid census found eight active contact points on only
two bodies per articulation, so twelve unit-wrench responses could represent
the current 24 contact rows. Exact 24-by-12-by-72 tile synthesis measured
176.25 us, but this does not reopen the compressed-basis direction: the earlier
production-matched oracle measured compressed prepare plus solve at 504 us
versus 566 us direct (1.12x), because reducing the row count does not halve the
latency-bound full-tree traversal. The extra coefficient/basis storage,
synthesis traffic, floating-point ordering change, and dispatch complexity
therefore remain unjustified.

Fewer substeps did not establish a PhoenX wall-to-quality advantage. Both
solvers remained finite at one, two, and four substeps over 10 s, but MJWarp at
two substeps stayed closer to its own four-substep trajectory. A PhoenX contact
refresh stride of two reached about 6.95 ms but changed the settled trajectory
and remains an opt-in quality/performance tradeoff, not an exact comparison.

## Representative production profiles

Before cooperative patch traversal, a refreshed 8,192-world, three-substep G1 trace attributed approximately:

- 13--14% to fused reduced advance/publication;
- 9--10% to packed contact-row construction;
- 9--10% to the two patch solves;
- 5--6% to external advance;
- about 10% to MinGRU forward/backward.

FP32 SGEMM was about 1.3% of GPU time after the retained cuBLAS rollout change. Later patch-traversal profiles are recorded below; percentages are snapshots, not a permanent ranking.
The next broad target is reuse/locality in reduced articulation and contact
traversals, not another dense-math rewrite.

## Rejected or low-value directions

Do not retry without new evidence or a materially different design.

| Direction | Result |
| --- | --- |
| Resident generalized-contact rows | Extra storage/traffic outweighed reuse. |
| Unit-wrench contact-response bases | Strong body reuse does not overcome the per-row traversal latency floor plus reconstruction traffic. |
| Reduced factor/contact stream overlap | Dependencies and capture scheduling prevented a useful gain. |
| Remove ABA generalized-acceleration publication | No end-to-end win. |
| Path-sparse packed contact Jacobian | Irregular traffic lost to recomputation. |
| Tiered contact sort | Brittle and not robustly faster. |
| Depth-major/level-synchronous ABA | Refuted the occupancy hypothesis; dependency latency remained. |
| Reduced block GS with Hessian cross-terms | Fixable, but low expected value for G1. |
| APGD/Nesterov colored GS | Structural convergence mismatch. |
| Fewer recipe iterations | Current recipe is near the acceptable quality floor. |
| Reuse factor/kinematics across substeps | Physics-changing and failed qualification. |
| Build-time patch-reduced rows | Extra staging and traffic lost decisively. |
| Standalone wide body-field loads | More bytes/instructions without useful latency reduction. |
| Two-substep cold start | Quality/performance tradeoff rejected. |
| Substep-0 articulation/ingest stream overlap | No useful overlap after dependencies. |
| Upper-triangle factor correction | Bookkeeping outweighed saved arithmetic. |
| Conditional reset FK/observation | Branching and launch complexity lost. |
| Coarser preparation refresh | Physics-changing. |
| Higher occupancy by register caps | Spills or recomputation worsened latency. |
| Further lossy inertia packing | Precision/range risk without a measured gain. |
| Contact-major/AoS body layouts | Larger footprint or conversion passes lost. |
| Cooperative grid-sync iterate megakernel | Direct CUDA cooperative launch was bitwise correct but 3.0--3.3x slower: captured launches took 12.65 us for 9 phases and 112.65 us for 90, versus 38.54 and 371.27 us with hardware grid barriers. |
| Single-block resident subdomain block GS | Morton-partition census of the settled tower (73,572 live contact columns) measured 55.3% interior contacts at `P = 188`, below the 60% gate; `P = 94` reaches 64.6% but idles half the SMs. Shared memory was never the limit (3.1 KB/part). Surface-to-volume rejects one block per part. `experimental/analysis_tools/kapla_subdomain_feasibility.py`. |
| Eight-lane cooperative contact manifold | Bitwise-exact scalar and cooperative probes were neutral at 4.095 and 4.099 us; allocating lanes to cached row streams reduces independent columns without helping scattered endpoints. |
| Cross-item Kapla prefetch by shrinking the grid | Settled regular colors have 4,294--5,529 rows and overflow has 32,247, all below the 48,128-thread production grid. Creating two-row regular-color work would use fewer than 87 of 188 SMs; the prior 4-blocks/SM A/B also lost. |
| Separate regular-color launch grid | Reducing regular colors from 48,128 to 11,360 threads measured 82.40 FPS versus fresh 82.76--82.78 FPS baselines. Lower launch waste did not repay lost latency hiding; removed. |
| Indexed AoSoA8 contact rows | A no-padding point-major layout reduced a synthetic 24-plane gather from 10.86 to 7.62 us, but the required dependent row-index load reduced full Kapla throughput to 78.17 FPS versus 82.76--82.78. Removed. |
| Per-substep packed endpoint mass/inertia | Corrected staging improved matched Kapla throughput only about 1.9% (82.76--82.78 to 84.02--84.62 FPS), required 14 planes and a new launch, and changed the floating-point trajectory; removed. Step-level staging is incorrect because world inertia refreshes every substep. |
| One-block-per-world all-substep megakernel | Register pressure and limited parallelism. |
| Multiple fused inner sweeps | Live-state cost exceeded launch savings. |
| 31-row direct panels | Hoberman measured 15.5 FPS versus 34.4 FPS with 32-row panels and compiled more slowly; an odd logical tile did not provide the proposed bank-conflict benefit in Warp's tile layout. |
| Wider DR Legs direct panels/workers | At 2,000 worlds and 5 substeps x 2 iterations, the retained 16-row/64-thread path measures 114.3 FPS. Solve-only 128-thread workers measure 96.6, factor-only 128-thread workers 113.5, 24-row/64-thread panels 110.8, and 32-row/128-thread panels 76.9 FPS. Many small mechanisms already supply enough independent blocks; keep the 16-row path. |
| Always-atomic direct panel scheduling | A product-factor plus push-solve queue improved 256 one-panel mechanisms from 2,202 to 2,440 FPS, but reduced a heterogeneous batch from 1,335 to 842 FPS and one 100-link chain from 831 to 295 FPS. Isolating the persistent factor queue reduced the heterogeneous batch 17% and the chain 30%; isolating push solves reduced them 23% and 50%. Keep block-grid load balancing for narrow/mechanism-rich systems and enable atomic inner-panel queues only when symbolic ready width exceeds mechanism parallelism. |
| Single-world multi-sweep iterate | Same register/dependency problem. |
| Split color-group sweeps by slab color | Bike transmission (182 rows in 28 colors, group size 2; the first color holds 138 rows on one block): one launch per color position over every slab, spread across 4x SM blocks, measured 13.54 ms per frame against 13.03 ms and changed the state hash, so slab colors are not as independent as the launch split assumed. Profiling the split showed about 24 us per launch whether it held the 138-row color or colors of one to four rows: the sweep is bound by the latency of one bilateral joint-row solve on the critical path, not by rows queued on one block. Shortening that row solve is the lever. Removed (2026-11-13). |
| One-block PCR RHS reduction | Bike transmission (one 38-tile chain, 6 levels, 960 RHS launches per frame at 2.0 us): running every level and both triangular solves for a mechanism in one block measured 29.9 us per solve against about 12 us for the six launches, and the bike fell from 76.6 to 62.8 FPS. One block walking dependent levels through global memory loses to 38 blocks per level; matched solutions (7e-10 relative) were not the problem. Removed (2026-11-13). |
| Small algebra/function-extraction rewrites | Neutral or negative generated code. |
| Lean greedy fixed-iteration coloring | Incorrect or slower on difficult graphs. |
| Patch-row cooperative traversal/layout rewrites | Sparse dependent access remained dominant. |
| Warp `array_noalias` annotations | Generalized solve improved about 1.8%, but contact rows were neutral, packed gather regressed about 1.3%, and settled G1 physics improved only about 1%. Do not depend on the experimental Warp branch. |
| Forced vec4 response layouts | Wide PTX loads/stores were emitted, but the best isolated vector-load gain was below 1% and every tested PhoenX response layout regressed end to end. |
| Always use coalesced packed-response transpose | Production throughput fell about 6.6%. |
| Tensor-core rollout crossover at 8,192 rows | Faster iterations but about 11% worse wall-to-quality; removed. |
| Active-action-only PPO likelihood | Changed the objective and failed training evidence. |
| Publication traversal fusion | Enlarged live state; fused advance/publish regressed about 2%. |
| Skip advance outputs overwritten by publication | Suppressing both outputs averaged only +0.14% with a divergent branch; suppressing only dead internal twists regressed about 2%. Removed. |
| Pack scalar joint work into inverse-factor rows | Same 28-byte footprint but only +0.08% in the production graph; retained SoA layout. |
| Depth-local reduced scalar/factor repacking | Scalar depth order was neutral; global inertia-component SoA was 75% slower; compact depth AoSoA and split joint-u/d storage were neutral. |
| Depth-major reduced-factor workspace | Bitwise-correct, but matched G1 patch throughput improved only 0.35%; removed. |
| Reuse checkpoint MinGRU kernel for read-only sequences | Only a 1.1% forward-subphase change and no measurable full-training gain. |
| Fuse next-layer BF16 shadows into MinGRU recurrence | Isolated recurrent graph improved 0.730 -> 0.713 ms, but the extra dependent store reduced full A/B/B/A throughput 1.940M -> 1.927M samples/s; removed. |

## Open ideas

- Sub-island contact dormancy. The settled tower leaves 63.9% of live contact
  columns with both endpoints at rest (v<0.01, w<0.05) and 86.5% at
  (0.02, 0.1) -- against an iterate kernel that is 52.3% of GPU time. The
  shipped `sleeping_velocity_threshold` path cannot reach it: the contact graph
  is 10 islands with one 7,100-body giant (62.6% of bodies) that a few spinning
  bricks keep permanently awake, capping island sleeping at 28.2% of bodies at
  threshold 0.15 and 31.2% at 0.3. Granularity is the defect, not the idea --
  a contact is skippable iff *both* endpoints are dormant, which is per-body
  state, and dormant endpoints behave as infinite mass (what copy-state slots
  already express). `experimental/analysis_tools/kapla_census.py --mode dormancy`.
- Cluster-scale resident subdomain block GS. The census that rejected one-block
  subdomains measures 83.8% interior at `P = 12` and 78.7% at `P = 24` -- part
  sizes reachable only with Blackwell clusters (16 blocks sharing distributed
  shared memory, 48 KB per cluster), which keep all 188 SMs busy. Blocked on a
  Warp cluster launch path (`cudaLaunchKernelEx` cluster dims plus a sync
  intrinsic). Changes GS ordering; gate on invariants and quality.
- Test a depth-ordered reduced-joint descriptor that coalesces invariant child,
  DOF, type, parent-lane, and child-range metadata only after auditing which
  fields are not already derivable or packed. Require at least 5% on fused
  advance/publish and bitwise trajectory parity.
- Improve reuse of topology/factor data within dependent packed-row traversal.
- Test truly world-interleaved hot joint/body fields only if profiling identifies
  repeated scalar transactions; depth-local packing and vec4 padding already lost.
- Benchmark FP32 cuBLAS backward contractions for non-production FP32 learner
  configurations.
- Benchmark complete Muon Newton--Schulz steps before routing its remaining
  fused GEMMs through cuBLAS.

### Kapla launch floor and work scaling

Measured 2026-07-27, RTX PRO 6000 Blackwell, captured-graph replay at the
production single-world geometry (1,504 blocks x 32 threads):

- An empty kernel of identical geometry costs **1.14 us/launch** (90 launches)
  to 1.37 us (9 launches). Against the 5.25 us production iterate that is a
  ~22% dispatch floor, so fusing launches is capped near 22% and is not the
  dominant lever.
- A synthetic three-level pointer chase (slot -> header -> two body states)
  over the same grid costs 1.39 us at 500 live items, 1.48 us at 5,000, and
  2.67 us at 32,000. A regular color (~5k rows) therefore sits ~0.34 us above
  the empty floor.

The production iterate is 5.25 us, i.e. ~3.8 us above floor at comparable item
counts. The address chase does not explain it -- the per-column solve does
(1-5 point manifold, sequential GS over points, friction cone). Two
consequences: do not model this kernel as address-latency-starved, and expect
work removal to pay mainly on the large overflow partition (~32k rows), where
item count is well above the floor knee, rather than on the ~5k regular colors.

## Correctness traps

- CUDA-graph state ping-pong requires either an even captured substep count or an
  explicit copy-back. Odd swaps can leave consumers reading stale state.
- Coloring changes alter floating-point PGS order. Compare invariants and quality,
  not bitwise trajectories, unless order is intentionally fixed.
- Never claim a throughput win from runs with materially different contacts.
- Do not infer a bandwidth bottleneck from sector utilization alone.

## Profiling

```bash
uv run python -m newton._src.solvers.phoenx.benchmarks.profile_phoenx
```

Use `nsys` for phase attribution and privileged `ncu` counters for dependency,
cache, and sector analysis. Record hardware, clocks, Warp/CUDA versions, command,
scene, contacts, and capture mode with every retained result.

Bottling plant, one captured window (nsys 2026.2.1):

```bash
env -u DEBUGINFOD_URLS PYTHONUNBUFFERED=1 timeout -k 30 1200 nsys profile --capture-range=cudaProfilerApi \
  --cuda-graph-trace=node -f true -o plant python scripts/benchmark_phoenx_bottling_plant.py \
  --viewer null --filling-room-physics --profile --window 600 660
nsys stats -q --report cuda_gpu_trace --format csv -o plant plant.nsys-rep
```

nsys stops the application when the capture range ends (its default
`stop-shutdown`), so the run prints no FPS line and exits with 143; that is
the normal end. With Ubuntu's `DEBUGINFOD_URLS` set, nsys then downloads
symbol files ("Press Ctrl-C to stop symbol files downloading") and can wait
on that indefinitely: on 2026-11-27 one profile sat there for nine minutes
holding the GPU lock with the application long gone, and its `.qdstrm` was
unusable; the same commit and options finished in about two minutes without
the variable. The round-6 hangs ("Connection to Agent lost", then an
incomplete `.qdstrm`) showed the same pattern, and the code, options, disk
and graph trace mode were ruled out by profiling the failing commit
unchanged. The `timeout` bounds any remaining hang; check `ps` for
leftover `nsys` processes before profiling.

## Detailed evidence and coverage

### Acceptance regimes

| Regime | Throughput case | Required gate |
| --- | --- | --- |
| Reduced robot fleets | G1, H1, and ANYmal at 8,192 worlds | Reduced CUDA-graph tests, finite-state screen, G1 exploration screen |
| Maximal robot fleets | G1 with patch friction | CUDA capture/replay regression |
| Large single world | 11,340-brick Kapla | Drift, speed, finite state, and contact count |
| RL training | G1 graph-leapfrog | Learning screen and wall-to-quality check |

Compact manifold friction rows improved captured reduced physics by 5.5% on
ANYmal, 3.7% on H1, and 1.8% on G1. Extending block-world scheduling to large
maximal patch-friction fleets improved G1 from 3.617M to 4.298M world-steps/s
(+18.8%); small fleets retain fast-tail scheduling.

For Kapla, device-selected 32-pair SAP chunks reduced dense sweep time 290 to
173 us and improved 107.14 to 109.36 FPS with identical diagnostics. Sparse
46k-body towers and 3,600-box grids stay on the legacy sweep. PGS accounts for
about 66% of kernel time; collision is about 8.4%. A contact-refresh stride of
two gained about 3% but changed trajectories and remains rejected. Eight
colored partitions is the measured stability floor for the production tower.
On a settled 11,340-brick snapshot, deterministic Morton partitions retained
75.3%, 67.8%, 58.2%, and 47.7% of contact points as partition-interior for
47, 94, 188, and 376 partitions. This supports a block-resident subdomain
oracle; it does not yet establish convergence or an end-to-end win.
The oracle rejected explicit shared caching at practical occupancy. With 188
subdomains, 61 bodies per subdomain, one 128-thread block per subdomain, and
58.2% interior points, two repeats measured 558.9/558.7 us with global body
state versus 553.1/552.2 us with explicit shared state (about 1.1%). The 42%
cache gain seen for 376 one-warp subdomains only recovered their insufficient
latency hiding; both shared variants converged near 2.5--2.6B simplified
point-iterations/s, close to production's useful iteration rate.

### Predicting training value

Use:

```text
expected training gain ~= isolated phase gain * phase share of training GPU time
```

The original graph-leapfrog trace was rollout-bound: about 0.45 s rollout versus
0.14 s update and 96% union-busy. Historically, FP16x2 rows improved their phase by 9.4%; that phase was about
11% of training GPU time, predicting roughly 1%. Measured G1 training improved
1.06% across three ABAB comparisons. The path was later removed because this
small gain did not justify its maintenance and qualification cost. Optimize phases that are
both large and limited by the proposed resource; do not extrapolate isolated
kernel speedups directly to training.

### Contact architecture laws

- At 8,192 G1 worlds, global response-row streaming beat on-chip
  warp-per-world by 13% excluding gather; the on-chip design wins at 512 worlds
  but loses residency at scale. Matrix-free per-sweep tree solves reached only
  0.36x because each warp walks a dependent joint chain.
- Warp emitted scalar global loads for hot vector types in the inspected PTX.
  Aliased wide loads help random per-row gathers only when fewer requests offset
  unpacking and footprint. They were neutral for already sector-efficient
  reduced rows at 8,192 worlds.
- FP16 without packing gained nothing. FP16x2 reduced requests and gained 9.4%;
  FP16x4 measured 8.3%. Request count, not only stored bytes, explained the win.

### Retained solver details

- Greedy single-world coloring selects the smallest free color during MIS
  commits, uses an `int64` forbidden mask, and falls back to JP above 64 colors.
  Fusing compact/scan into CSR construction saved about 1.5% on Kapla. Removing
  remaining-list compaction saved about 16% of step time.
- The parallel `int32` color-tag mirror reduced the hot greedy launch about 5%
  while the `int64` view remains required by JP fallback.
- Tail fusion drains only small trailing colors. Multi-world PGS preserves one
  global visit to every color per iteration; local multi-sweeps changed the
  coupled contact/joint fixed point and remain rejected.
- Revolute-only static specialization removes mode loads/branches from common
  all-revolute worlds but is only a modest standalone win.
- Cable rows use combined implicit-Euler PD coefficients, Nyquist stiffness
  clamping, a full quaternion log map, and no cross-substep bend/twist warm
  start. This is why `velocity_iterations=0` is valid.
- World inverse inertia is refreshed after every substep. Symmetric `vec6`
  storage reduced its hot footprint from 36 to 24 bytes; measured gains were
  +22% for dr_legs@4096 and +13% for H1@4096, neutral on Kapla.
- Auto threads-per-world uses 8, 16, or 32 lanes from topology/workload.
  Block-world scheduling improved representative 512/1024-world robot fleets
  by roughly 1.11--1.25x. Generalizing its selector to joint-heavy,
  contact-light fleets improved dr_legs@4096 from 2.18M to 2.57M env FPS.
- Greedy coloring always emits family offsets. Large mixed fleets consume joint
  and contact ranges directly, avoiding the per-row family branch.
- Contact preparation defers tangent effective masses until after sticky
  rejection. Soft-tet contacts omit the unused fourth tet vertex from coloring,
  but `MAX_BODIES` remains eight for other interaction families.

### Retained reduced-coordinate changes

- Register-forwarded ABA parent acceleration/twist reduced external advance
  94.14 to 85.46 us and fused advance/publication 226.22 to 220.61 us; a
  production bracket improved 1.718M to 1.739M samples/s.
- Removing dead first-pass link-twist stores later reduced fused
  advance/publication 222.0 to 214.6 us and external advance 85.9 to 81.0 us.
  The production leg-action trajectory remained JSON-identical.
- The reduced inverse-factor layout is DOF-row-major. Splitting factor work by
  DOF type retained a measured +2.82% physics gain.
- Cooperative patch-row construction keeps parent responses in registers and
  passes them through subgroup shuffles. Row construction fell 240.1 to
  150.3 us (-37.4%); production physics improved about 6.1% and full PPO about
  4.4%. Random 8/16/32-lane rows and a production G1 graph trajectory matched
  bitwise.
- That audit found a correctness bug for depths wider than 32 joints: a
  62-child tree differed from serial ABA by up to 0.604 rad/s. Reference paths
  now use exact serial advance for wide trees; persistent paths reject them
  until a correct multi-wave implementation exists.
- Lane-local patch application then reduced row-building solve 137.25 to
  126.45 us and cached solve 74.30 to 67.20 us. Production physics improved
  about 1.88% and PPO about 1.47%, with bitwise G1 trajectory parity. Shared or
  fully register-resident 32x36 response slabs each regressed about 10%.
- Specializing fused advance/publication for its topology-selected 8/16/32-lane
  width reduced the matched G1 kernel median 211.84 to 206.75 us (-2.4%).
  Eight interleaved 256-replay pairs improved environment-step throughput by
  1.03%. External advance did not benefit and retains its general kernel.

### Retained learner details

- Large BF16 cuBLAS contractions use FP32 accumulation and graph capture. FP32
  cuBLAS uses an 8,192-row/64-output crossover and retains the Warp fallback.
  Its maximum reported recurrent-projection difference was 4.96e-5.
- Fixed-order rollout diagnostics changed a production-scale reduction from
  about 1,000 to 41 us and removed reporting nondeterminism; these values do not
  feed PPO.
- Reusing the MinGRU backward candidate sigmoid reduced 114.6 to 109.5 us
  (-4.5%) with bitwise randomized-gradient parity.
- cuBLAS Muon Gram products changed ten-step parameters by at most 3.73e-8
  versus Warp. Full graph-leapfrog throughput was neutral because rollout hid
  the faster update; retain it for learner headroom, not a current training
  throughput claim.
- Active-action-only PPO likelihood improved short training statistics but
  failed the frozen-policy screen (`battery_perf=0.650`, collapsed +0.8 m/s
  tracking). Ignored action dimensions had acted as an implicit trust-region
  constraint; any retry needs dimension-normalized trust-region tuning.
- Parallel scan MinGRU recurrences lost at the production 512x64x128 shape:
  log-space scan 0.189 versus 0.047 ms and affine scan 0.174 versus 0.057 ms.
  Horizon 64 already exposes sufficient independent work.

### Profiler evidence

Production NCU measurements showed:

| Kernel | Time | DRAM | Eligible warps/scheduler | Main issue |
| --- | ---: | ---: | ---: | --- |
| Fused advance/publish | 235.20 us | 35.82% | 0.22 | 69.9% L1TEX dependency gaps; 101 registers |
| Packed contact rows | 234.75 us | 26.66% | 0.20 | 76.1% L1TEX dependency gaps |
| Patch build/solve | 175.68 us | 19.63% | 0.49 | 52.9% L1TEX dependency gaps |
| Cached patch solve | 91.46 us | 37.50% | 0.49 | 66.9% L1TEX dependency gaps |
| External advance | 107.74 us | 26.12% | 0.17 | Only 0.30 full-GPU waves |
| Factor | 66.56 us | balanced | 0.57 | Dependency latency despite 62.31% compute/cache |

The first counter wrappers accidentally used stale four/five-substep overrides;
the stall diagnosis is valid, but those timings are diagnostic rather than the
authoritative three-substep baseline.

- A later 8,192-world factor-initialization capture measured 72.3 us, 62.6%
  memory/L2 throughput, 9.4% compute, and 10.27M excessive sectors out of
  12.71M. Its 6x6 spatial inertia was already symmetric-packed to 21 floats.
- A component-parallel 21-float writer improved coalescing but reduced complete
  G1 physics throughput about 0.4%; the consumer-friendly AoS layout remains.
- Packing the source symmetric 3x3 inertia from nine to six floats reduced the
  initializer median 52.4 to 51.5 us, but was neutral end to end and added a
  persistent cache. Both experiments were removed.
- The fused advance/publish capture used 98 registers/thread, reached 22.9%
  occupancy, and spent 66.3% of its issue interval on long-scoreboard stalls.
  Memory/L2 throughput was 50.8% versus 22.9% compute, with 72.81M excessive
  sectors out of 87.66M; scalar accesses used about 4.3 bytes per 32-byte sector.
- Splitting momentum capture reduced the fused median only 210.4 to 208.7 us but
  added an 11.9 us kernel, so it was removed. An exact rigid-body operator using
  mass, COM, and local 3x3 inertia reduced the fused median to 206.3 us, while
  complete G1 physics stayed neutral. Serial-oracle comparisons passed on
  branched 8/16/32-lane trees, but the floating-point reorder had no pipeline
  payoff and was removed.

- Body-index component SoA regressed fused advance to 213.6 us. Depth-packed
  canonical scratch reached 208.8 us but slowed external advance 80.8 to
  85.4 us; shared scratch reached 241.3 us. All were removed. Restricting depth
  packing to the static fused recurrence retained canonical storage elsewhere:
  two Nsight repeats measured 205.2 and 206.2 us versus the 210.35 us baseline,
  external advance stayed near 80.9 us, and complete physics reached 2.04M
  steps/s. Serial-oracle 8/16/32-lane and production G1 analytical tests pass.
- A depth-indexed SoA topology descriptor removed joint-to-metadata dependent
  lookup chains and improved an isolated real-G1 three-pass metadata probe
  17.1%. The production integration passed analytical, warp-versus-serial, and
  fused-momentum tests, but a longer matched 8,192-world run regressed complete
  physics from 7.43M to 7.30M steps/s (1.8%). Its seven extra arrays increased
  cache traffic more than the pointer chasing cost; the integration was removed.

### Configuration and experimental boundaries

- Key knobs live in solver configuration: greedy coloring, tail-fuse threshold,
  threads per world, scheduler selection, solver/velocity iterations, substeps,
  and preparation refresh. Change defaults only with cross-regime qualification.
- Warp-local no-coloring PGS and color-grid actual-solve schedulers remain
  experimental oracles, not production alternatives.
- Multi-stream reduced-pipeline overlap is a design note, not implemented
  production behavior.
- Speculative coloring remains opt-in; deterministic greedy/JP paths are the
  supported defaults.

### Current learner and pipeline chronology

These later results supersede the early FP16/contact-row prioritization:

- Production rollout was about 273 ms per 524,288 samples versus nanoG1's
  270 ms; the initial PhoenX update was 250 ms versus about 94 ms. Enabling the
  configured BF16 MinGRU contractions reduced update to 231 ms and leapfrog
  iteration time 0.423 to 0.408 s (+3.6% samples/s).
- Reusing pre-update values instead of a redundant post-optimizer policy
  forward restored snapshot consistency and reduced update to about 209 ms;
  leapfrog throughput improved 1.284M to 1.364M samples/s (+6.2%).
- Giving rollout higher CUDA stream priority while launching update first
  improved 1.361M to 1.382M samples/s. Rollout-first measured 1.191M and was
  rejected. Save/resume and Anymal repeatability/finite-training gates passed.
- Reusing BF16 MinGRU inputs/weights reduced update 204.1 to 200.4 ms. Removing
  an unused FP32 combined-gradient materialization reduced 203.1 to 197.2 ms
  and improved leapfrog throughput about 1.7%.
- Grouping three compatible 128x384 Muon matrices reduced isolated update
  181.3 to 166.1 ms; grouped and independent updates were bit-identical. The
  end-to-end gain was only about 0.5% because rollout hid update work.
- The optional BF16 `cublasGemmEx` bridge reduced a 32768x128x384 forward,
  weight-gradient, and input-gradient contraction from 0.092/0.166/0.068 ms to
  0.025/0.019/0.017 ms. Isolated G1 update fell 165.6 to 112.6 ms; graph
  throughput improved about 10%. Warming Ant improved about 23%, with a finite
  120-iteration learning run.
- Seed 42 passed the frozen G1 gate at 131.07M samples (`battery_perf=0.9306`,
  zero falls). Seed 11 missed at 100M under both backends; this supports
  numerical safety, not equal multi-seed sample efficiency. Changing gate chunk
  size resets worlds/recurrent state and changes the trajectory.
- A 256-way priority CDF reduced priority sampling 14.2 to 2.5 ms/update and
  isolated update 123.0 to 113.9 ms. End-to-end improvement remained about
  0.5% under leapfrog overlap.
- Deterministic multi-block optimizer norm reductions reduced isolated update
  about 9.5% and the norm phase about 12.8 to 2.5 ms. Reducing log-standard-
  deviation partial chunks from 256 to 16 rows cut its partial kernel 6.27 to
  0.49 ms and brought isolated update to 99.3--99.8 ms. Both were neutral for
  rollout-bound G1 but improved Ant.
- Replacing the optimizer gradient-norm block reduction with a two-stage
  warp-shuffle reduction cut its barriers from eight to one and improved the
  isolated kernel 8--14%. Matched 8-update G1 runs reduced graph-captured
  PPO updates 96.94 to 96.39 ms and eager updates 104.89 to 103.96 ms;
  NumPy parity and exact graph replay pass.
- Reusing contact transforms during reduced gather removed a second per-column
  geometry traversal without changing hard-Hertz bias arithmetic. Long 8,192-world
  runs improved point contacts 1.378M to a 1.400M candidate mean (+1.62%) and
  patch contacts 1.478M to 1.503M steps/s (+1.72%) at identical contact counts.
  Bitwise patch trajectory, multipage, refresh-stride, fused-apply, and deterministic
  momentum regressions pass.
- Static omission of unused external-pass Coriolis publication reduced external
  advance 112.176 to 104.736 us. Reusing invariant patch effective masses cut
  cached patch solve about 18% and total patch solve 6.8%, with bitwise
  production trajectories.
- Removing abandoned response-basis metadata cut page counting 16.94 to 4.05 us;
  removing redundant internal twist stores reduced external advance about 7%
  and fused advance/publication about 2.4%.

### Current quality and audit caveats

- FP16x2 production contact rows are removed; production rows are FP32.
- Seed 42 was also the strongest early seed in a 11/29/42/47/73 screen. This is
  evidence of seed selection, not equal sample efficiency across simulators.
- Preserving MinGRU state across rollouts is supported but did not fix the
  acquisition gap and reduced throughput in the tested ablation.
- Exact weaker nanoG1 reward weights improved seed-42 acquisition; a later ramp
  toward robust weights improved tracking but narrowly missed stability gates.
  This motivates a multi-seed curriculum study, not a single-seed default change.
- Corrected production drive-convergence settings are three substeps, two
  iterations, reduced articulations, and explicit torque. Against a 20x8
  PhoenX reference, the tested perturbation had zero falls, 0.00059 rad joint-q
  RMS, 0.00665 rad/s joint-qd RMS, and 0.35 mm base-state RMS.
- Full-training throughput was broad and flat near 8,192--10,240 worlds:
  4,096/6,144/8,192/10,240/12,288 measured
  1.415/1.574/1.671/1.664/1.608M samples/s. Device-side batch search has no
  demonstrated payoff on this GPU.
- A 12-output policy gained only 1.4% and hurt acquisition robustness; removed.
  Adaptive KL reacted to noisy early observations and blocked acquisition;
  future controllers need normalized signals, confidence gates, and hysteresis.
- Single-GPU PBT workers execute through a Python loop, not concurrently. The
  eager G1 continuation once discarded interval history and produced `-inf`
  fitness; the shared corrected loop now has finite-history and continuation-
  equivalence regressions.
- Shared row slabs, resident row caches, and register-capped advance kernels are
  specifically rejected: they regressed 14%/8.6% or spilled 80-byte writes and
  44-byte reads per thread for a noise-level +0.19% median.

- A one-launch Kapla Nsight Compute capture attributed the worst sector
  inefficiency to scalar indexed endpoint-property loads in the persistent
  contact solve. Each instruction in the inverse-mass/inertia cluster reported
  about 10,213 excessive L2 sectors, and its consumers dominated sampled
  long-scoreboard stalls. Staging both inverse masses and both symmetric
  six-float world inverse inertias into the existing color-ordered header
  changed a matched 80-frame run from 83.03 to 85.30 median FPS (+2.7%) and
  82.09 to 83.49 mean FPS (+1.7%). It is fused into prepare, adds no launch,
  passed 20 packed-row/contact-force/tower tests, and was retained in
  `c29693f4f`.

- A post-integration Nsight Systems A/B localized that end-to-end gain: over
  60 steady frames the repeated PGS kernel fell 360.39 to 345.28 ms (-4.2%)
  and relax fell 38.53 to 34.43 ms (-10.6%), while prepare rose 68.66 to
  72.78 ms (+6.0%). A 5,500-contact layout oracle then measured 4.51 us for
  node-major random velocity reads/writes versus 3.40 us for coalesced
  contact-local reads with scattered successor writes (1.33x). This is only an
  upper bound: a production successor layout must preserve mass-splitting
  average/broadcast semantics and both deterministic sweep directions.

- Ordinal-major contact rows looked 1.23x faster in a 5,556-column isolated
  load/store oracle, but a capacity-safe hybrid implementation regressed the
  matched Kapla run from 84.10 to 80.67 FPS (-4.1%). Nsight Systems showed
  that the regression was inside the solver, not only its extra map build:
  repeated PGS rose 5.33 to 5.50 us, prepare 11.23 to 11.48 us, and relax
  5.31 to 7.01 us. The wider physical row extent and address/control overhead
  outweighed better sector use in the full working set. The implementation was
  removed; do not infer production wins from the small row-layout oracle.

- Row-local AoS packing also failed its isolated gate. Against the current SoA
  row stream at 8.14 us, scalar AoS took 10.39 us (-22%) and six aligned vec4
  chunks took 10.03 us (-19%). Cross-thread SoA coalescing is more valuable
  than per-thread row locality for this access pattern; no production code was
  changed.

- An eight-lane cooperative manifold oracle improved row fetch and sequential
  projection about 19.5% using width-eight shuffles. The real regular-color
  implementation preserved the packed-row dynamics tests but reduced matched
  Kapla throughput from 83.7 to 78.2 FPS (-6.6%). Assigning eight lanes per
  manifold reduced available manifold-level parallelism and increased register
  demand more than coalescing repaid. The implementation was removed.

- A fresh whole-frame Kapla trace assigned 49.2% of GPU time to repeated PGS,
  9.7% to prepare, 6.3% each to rigid mass-splitting average/broadcast and
  relax, 13.9% to collision sort/broad/narrow phase, and about 4% to graph
  selection/commit. An eight-lane rigid average/broadcast specialization
  reduced its real-copy-state kernel from 6.23--6.30 to 4.10--4.30 us
  (32--35%). Source-lane-ordered shuffle gathers are byte-exact to the scalar
  sum for randomized copy counts 0--33. Candidate/control/candidate Kapla
  measured 86.35/84.20/86.21 FPS, a 2.47% candidate-mean gain with identical
  contact counts and motion diagnostics. This path is selected by rigid
  velocity-level mass splitting, independent of whether its slots were
  produced by joints or contacts. Reduced-coordinate articulation blocks and
  the generic mixed/deformable synchronization path are unchanged.

- Kapla's production grid launches 48,128 threads although its eight regular
  colors contain only 4,287--5,535 constraints; overflow contains 32,256.
  Reducing residency to 4/2/1 blocks per SM measured 83.78/82.28/75.99 FPS
  versus 85.09--86.58 at 8 blocks per SM. A real-distribution next-column
  prefetch oracle was neutral with one item per thread and 25--33% slower with
  2--3 items per thread; its PTX also had substantially more live registers.
  Both production ideas were rejected and removed.

- A fresh current-recipe G1 trace at 8,192 worlds assigns about 30% of GPU time
  to reduced advance/publication, 13.9% to packed patch-row construction,
  19.9% to the two contact-solve variants, 9.5% to factorization, and 6.2% to
  factor initialization. Omitting the final internal twist-workspace store
  from fused publication reduced that kernel's median 200.35 to 198.09 us
  (1.1%), but complete throughput remained about 2.52M environment steps/s in
  the matched bracket. The candidate was removed as too small.

- Specializing the packed patch-row kernel for its already-selected 8-thread
  articulation tile did not improve G1 throughput. Seven candidate/control
  runs measured medians of 2.49936/2.49967M environment steps/s (-0.01%).
  Runtime tile-width division, masks, and shuffle width are therefore not a
  material bottleneck; the factory specialization was removed.

- Replacing the packed-row topology chase with full-size depth-ordered arrays
  increased its median from 150.24 to 160.59 us (+6.9%) and reduced complete
  G1 throughput about 1.1%. It preserved the number of PTX topology loads while
  increasing address state and footprint, so it was removed.

- Deduplicating repeated topology signatures and packing local joint offset,
  DOF offset/count, and parent lane into one aligned `vec4i` descriptor did
  emit `ld.global.v4.u32` and reduced the packed-row median from 150.24 to
  143.05 us (-4.8%). It passed byte-exact G1 scalar trajectory parity,
  heterogeneous-template checks, 8/16/32-wide scalar parity, mixed
  reduced/maximal contacts, analytical G1 torque, full-coordinate
  determinism, and momentum conservation. The final close bracket improved
  complete throughput only from 2.51573 to 2.52157M environment steps/s
  (+0.23%), too little for the added representation and native accessor. The
  production candidate was removed; reuse by the larger reduced-advance walk
  is the only justified follow-up.

- The `f9a0407` depth-descriptor follow-up from
  `twidmer/phoenx-kapla-sleeping` improved a five-run, 100-replay G1 median
  from 2.18080M to 2.18761M steps/s (+0.31%). Forcing every descriptor access
  to `ld.global.v4.u32` was neutral against NVCC's split loads. Pooling both
  descriptors and depth schedules by arbitrary repeated topology signatures
  reached 2.19042M (+0.44%). The gain does not justify another reduced-only
  representation, so none of these candidates or the branch commit were kept.

- The same trace assigned 32.3% of GPU time to packed-row construction, 21.3%
  to generalized contact solve, 7.2% to reduced contact gather, and only 7.5%
  to the two advance kernels. This bounds topology-only sharing to a
  low-single-digit opportunity in the current G1 pipeline. A future
  template/instance split should be tested as a compact cross-consumer data
  model, not added piecemeal to individual kernels.

- A PhoenX mini oracle gave each 128-thread articulation block the same
  36-DOF `joint_s`, `joint_u`, and factor workload as the packed-row builder.
  Cooperative shared-memory staging measured 63.596 us versus 63.658 us for
  direct global reads (1.001x). Hardware caching already handles this reuse;
  the oracle was removed. Row-builder work should be reduced algorithmically,
  not moved to shared memory.

- A second mini oracle tested eliminating the dense Jacobian stream. A
  path-compressed row solve took 50.49 us versus 40.96 us dense (-19%) because
  dynamic lane shuffles cost more than the coalesced loads. Contact-space state
  plus a matrix built from existing ABA body responses was better only for
  small contact sets: estimated solve pipelines improved 12.8% at four points
  and 6.0% at six, but lost 42.6% at eight. Standing G1 has about 33 points
  (`R > N`), so this cannot improve its current path. The oracle was removed;
  contact-space solve remains a possible general low-contact regime, not a G1
  optimization.

- Caching the ABA-computed patch-row diagonal in dead row scratch was tested in
  both scalar and cooperative builders. It removed redundant solve reductions
  but reduced complete G1 throughput about 0.8%; moving the scratch overwrite
  also invalidated the sequential scalar/cooperative parity harness. The
  candidate was fully reverted rather than complicating the data contract.

- Experimental `wp.array_noalias` did not clear the integration threshold.
  The generalized solve improved about 1.8%, contact-row construction was
  neutral, a gather regressed about 1.3%, and complete G1 improved only about
  1% within measurement noise. The implementation remains isolated in the
  Warp stash and should not be merged without new evidence.

- Warp commits `715e9478f` and `ddd354e64` add an explicit
  `wp.array_aligned[...]` contract
  without changing ordinary vector layout or array behavior. It validates
  pointer/stride alignment and emits 64/128-bit CUDA loads and stores for
  supported `vec2`/`vec4` types. CPU/CUDA tests cover exact repeated results,
  `wp.func`, generics, dimensions, raw/external descriptors, unsupported
  widths, and misalignment. The vec2 benchmark addition exposed generic
  specialization dropping the alignment qualifier; a fail-before-fix
  regression now guards generic kernels and `wp.func`, and PTX confirms wide
  accesses survive specialization. A ten-repeat ASV run measured the six-vec4
  gather at 16.1 versus 13.3 us (-17.4%). The analogous vec2 gather was neutral
  at 10.2 versus 10.1 us, as were bandwidth-saturated vec2/vec4 copies. The
  PhoenX mini packed-record gather improved 29.2% and its pipeline 5.1%; a
  production layout A/B is still required.

- A settled-Kapla oracle predicted 30% fewer copy-state velocity sectors from
  a deterministic first-use physical slot order and measured a 26% isolated
  state-stream gain. The full production layout reduced repeated PGS 2.6%,
  prepare 7.1%, and relax 10.3%, but increased rigid reconciliation 24% and
  added another full radix sort. End-to-end candidate runs reached
  111.51--112.10 FPS versus 112.28 for the identity-layout control and 113.68
  for the clean committed baseline, so the prototype was removed.

- Settled Kapla does not have an exactly stable contact graph: none of 29
  consecutive transitions were identical. It does retain 99.86--99.90% of
  body pairs, with only 10 pairs mean and 28 maximum count change among about
  71,361 pairs. Single-world greedy coloring already caches colors by body
  pair, validates them against current adjacency, and re-colors only
  new/conflicting rows. Any incremental follow-up must therefore reduce the
  surrounding adjacency, CSR, locality-sort, and cache-persistence work rather
  than add another matching scheme.

- The rotating warm-color repair was accidentally inactive because the build
  cleared ``num_colors`` before the rotate kernel read it. Moving the read
  before the reset made the feature active, but canonical Kapla mean drift
  rose to 6.4 cm and bricks left the tower even with periodic full recoloring
  retained. The activation was rejected; stable production behavior still
  relies on the every-fourth-step cold recolor.

- Nsight Compute measured the first required cold recolor directly. Speculative
  pick took 37.09 us at 5.1% DRAM and 8.2% SM throughput, with 55.5% of issue
  time in long-scoreboard stalls. Validate took 57.66 us at 3.9% DRAM and 4.6%
  SM throughput, with 63.6% long-scoreboard stalls and only 6.36 active lanes
  per warp. Registers were only 27/34 with no local memory. The next useful
  lever is eliminating dependent adjacency walks, not vec4 packing or register
  caps.

- Adjacency-free endpoint-owner coloring replaced irregular neighbor walks with
  deterministic per-body elections for capped single-world mass splitting. On
  the captured 71,991-constraint Kapla graph, the complete production coloring
  benchmark fell from 3.55 ms for uncapped greedy coloring to 2.00 ms at an
  eight-color cap. In the full 4-substep/10-iteration scene, eight colors
  reached 121.75--121.99 FPS but failed the strict 400-frame stationary-speed
  threshold. Nine colors passed that physics regression and reached
  114.17--115.27 FPS versus 110.08--110.82 FPS for the prior eight-color greedy
  default. Mixed 2/3/4/6/8-endpoint tests validate independence, overflow, and
  deterministic graph replay.

- Full-coordinate multi-world solves can overlap the direct equality LLT
  factorization with the independent regular-contact preparation. On the
  2,048-world DR Legs benchmark, matched closing medians improved from 9.999
  to 9.749 ms/frame (2.5%); the independent 2,000-world full-coordinate
  humanoid benchmark improved from 4.437 to 4.297 ms/frame (3.1%). An Nsight
  Systems trace found 199 of 200 steady factor/prepare pairs overlapped, with
  116.32 us mean overlap. The main stream waits before the first triangular
  solve, so equality ownership and numerical work are unchanged. Candidate
  versus control 80-frame state differences stayed within control-repeat CUDA
  variance, and the shock, direct-contact coupling, high-mass-ratio,
  multi-world graph-capture, and 600-frame DR Legs walking tests passed.

- Grouped mass-split contact PGS alternates with the exact direct joint
  projection. Dynamic contact groups retain both body states in registers for
  symmetric forward/reverse manifold sweeps and two normal residual
  corrections. Each row still applies equal-and-opposite impulses. A single
  bias-off velocity sweep reuses the current D6 tangent, while an independent
  global D6 factor overlaps contact preparation. On BikeTransmission, the
  11-substep, 2-iteration configuration measured 44.5--46.5 FPS with 0.040 mm
  maximum sampled joint attachment error, 0.0021 degree hinge error, and
  0.778 mm maximum sampled penetration after startup. The earlier 14-by-2
  configuration measured 29.4 FPS. A 10-by-2 configuration reached 48.5 FPS
  but exceeded the 0.8 mm penetration target and was rejected.

- Long block-tridiagonal direct-joint components now use block-16 parallel
  cyclic reduction. Selection depends only on the symbolic panel graph; other
  sparse graphs retain panel LLT. Two FP64-residual refinement passes are the
  fast path, with a per-mechanism correction-norm test conditionally adding two
  passes for ill-conditioned systems. The unchanged equality matrix and
  equal-and-opposite `J^T` impulse application preserve momentum. On the
  8-substep, 4-position-iteration, 1-velocity-iteration BikeTransmission
  benchmark, an identical 300-frame A/B improved from 49.99 to 54.54 FPS. A
  600-frame run sustained 54.92 FPS with 0.0173 mm maximum sampled joint gap,
  0.897 mm maximum sampled penetration, and finite state throughout. The two
  100-link direct-equality drift/impulse regressions exercise the conditional
  accuracy path and pass their existing analytic thresholds.

- PCR mechanisms now omit their duplicate LLT factorization unless a grouped
  direct-contact response batch requests it. Non-PCR mechanisms retain their
  existing factor path, and creating a grouped batch enables the required LLT
  factors before graph capture. The BikeTransmission trace had no grouped-RHS
  contact kernel, so its 10.0% LLT factor cost was dead work. Removing it raised
  the identical 300-frame benchmark from 54.54 to 58.48 FPS; two 600-frame runs
  sustained 58.65 and 58.78 FPS. Both remained finite with 0.010--0.013 mm
  maximum sampled joint gap and 0.878--0.994 mm maximum sampled penetration.

- The final PCR right-hand-side reduction now performs its independent tile
  solve before leaving the same kernel. This removes one graph node per PCR
  solve without changing the reduction, factor, refinement, or momentum path.
  A fresh 300-frame source-level A/B improved from 59.05 to 59.93 FPS; the
  candidate 600-frame run sustained 59.48 FPS with finite state, 0.0190 mm
  maximum sampled joint gap, and 0.997 mm maximum sampled penetration.

- A 64-world plate-piling workload with 120 SDF plates per world, two collision
  updates per 60 Hz frame, six integration substeps, eight position sweeps, and
  one velocity sweep sustained 41.9 FPS. Its sampled maximum penetration was
  0.0323 mm; settled linear and angular RMS speeds were 0.01484 mm/s and
  0.001164 rad/s. Nsight Systems attributed about 60% of solver time to the
  multi-world mass-splitting kernel. Lowering the color cap from 12 to 8 reached
  44.9 FPS but exceeded all three quality limits. Staged colors, a warp per
  column, and an iterative projected body-pair block solve reached only
  26.1, 25.3, and 22.5 FPS and were removed. Reusing the temporal grouped
  solver began fast but generated an excessive contact workload and fell to
  0.54 FPS; preserving shape-pair columns still fell to 0.59 FPS. Splitting
  each world's color across two synchronized blocks reached 40.4 FPS, below
  baseline, because its device barriers cost more than the extra occupancy
  saved. A useful next experiment must replace outer sweeps with a bounded
  small active-set pair solve; adding an iterative pair solve inside every
  sweep duplicates work and is slower. Two local sweeps per four outer sweeps,
  a 64-thread world block, and an exact zero-impulse branch reached 41.0, 40.6,
  and 40.9 FPS. Seven sweeps with 18--20 true colors met the quality limits
  (0.0138--0.0185 mm penetration), but added serial color work and reached only
  40.7--41.7 FPS. Six sweeps with 16 colors reached 48.1 FPS but failed settled
  linear and angular jitter limits.

- Contact-layout and local-order experiments on the same 64-world plate workload
  were rejected after sustained 300-frame runs. Transposing geometry and
  derived rows to contact-major storage reached 39.5 FPS; warp-interleaving
  manifold rows reached 37.0 FPS; reversing packed point order reached
  32.2 FPS; and stable sorting independent columns by manifold width reached
  36.8 FPS. The unchanged field-major, forward, stable color order remained at
  41.9 FPS. A separate real 64-world G1 scheduling screen measured the current
  world-local color loop at 0.700 ms versus 4.109 ms for dependency scanning.
  A production-shaped exact-predecessor prototype removed full color barriers
  but still fell to 37.1 FPS because completion atomics and spin waits cost
  more than the exposed overlap. Atomics and readiness tracking are therefore
  not useful replacements for these small colors.
- Contact-reduction screens on the 64-world plate workload showed that solver
  work can be cut materially, but the normal/support budget is an accuracy
  control. Six axis-normal bins with six support directions reached 49.4 FPS
  and preserved 0.0323 mm penetration, but angular RMS jitter rose to
  0.001284 rad/s (above the 0.001243 limit). Eight support directions reached
  48.3 FPS and fixed angular jitter, but linear RMS jitter rose to 0.01591 mm/s
  (above 0.0154). Seven and ten directions also failed a jitter limit. Keeping
  12 normal bins and reducing each patch from six to four support directions
  passed at 0.0323 mm penetration, 0.0143 mm/s linear jitter, and
  0.001171 rad/s angular jitter, but reached only 43.4 FPS versus 41.9 FPS. An
  eight-bin octahedral screen reached 42.3 FPS. Leave the validated 12-bin,
  six-direction global default unchanged; a leaner reducer needs a better
  stability mechanism before it can carry the 60 FPS target.

- A rigid-contact-only dispatcher specialization removed family-boundary
  arithmetic and a duplicate articulation-owner check from the dominant
  mass-splitting kernel, but sustained throughput was 42.1 FPS versus the
  41.9 FPS baseline. The compiler already eliminates enough of that dispatch
  that the extra specialization is not worthwhile, so it was removed. The
  multi-world dispatcher already alternates forward and reverse color order
  between PGS sweeps.

- Folding each rigid world's overflow batches into its existing one-block color
  sweep removed the separate global overflow launch and reproduced the
  qualified penetration and jitter values exactly. It reached 42.8 FPS over
  300 frames, but an identical sustained 600-frame A/B was only 41.4 versus
  41.2 FPS. The extra kernel arguments and duplicated overflow dispatcher are
  not justified by that 0.5% gain, so the prototype was removed.

- The rigid point-contact solver now defaults to its existing coupled
  normal/friction projection. The analytic normal-first equivalence regression
  proves the two paths produce identical impulses and velocities across hard,
  soft, speculative, frictionless, and stale-friction cases; the plate quality
  measurements were also unchanged at 0.0323 mm maximum penetration,
  0.01484 mm/s linear RMS jitter, and 0.001164 rad/s angular RMS jitter.
  Avoiding the split projection's larger generated kernel raised the 64-world
  120-plate workload from 41.2 to 43.3 FPS over 600 frames (44.0 FPS over the
  300-frame screen). Twenty-two targeted contact, momentum, packed-row, energy,
  speculative-contact, and Kapla tests passed; a 128-world G1 smoke remained
  finite. Seven position sweeps failed the linear-jitter gate at 0.0305 mm/s,
  so eight remain required.

- Further occupancy and scheduling screens were rejected. Ordering colors by
  support height reached 38.5 FPS and did not rescue four-sweep jitter. Splitting
  each color into separate two-block-per-world graph nodes reached 30.1 FPS;
  graph-node boundaries outweighed the extra blocks. A 256-thread world block
  reached 42.0 FPS, effectively neutral. Disabling both packed contact headers
  and rows reached 39.2 FPS; retaining headers but disabling packed rows reached
  40.3 FPS. The current packed layout and one persistent 128-thread block per
  world remain preferable.

- Caching the three off-diagonal contact-frame mobility terms during prepare
  removes repeated lever-arm cross products, inverse-inertia transforms, and
  dot products from every point-contact sweep. On the qualified 64-world SDF
  plate workload, sustained 600-frame throughput rose from 43.3 to 45.0 FPS
  (45.6 FPS over 300 frames). Quality remained at 0.0323 mm maximum
  penetration, 0.01485 mm/s settled linear RMS speed, and 0.001148 rad/s
  angular RMS speed. The cache costs 12 bytes per contact; keep it only on the
  rigid point-contact path, where eight position sweeps plus one velocity sweep
  amortize the extra traffic.

- Warm-start and partition-coupling screens did not close the remaining
  convergence gap. Only about 39--40% of all contacts match across 120 Hz
  updates, but 78% of currently penetrating contacts do; two deterministic
  second-choice predecessor rounds recovered no additional real matches.
  Relaxing the normal threshold from 0.995 to 0.99 changed match identities
  without changing dynamics, while 0.98 plus a 1 mm position threshold raised
  linear/angular jitter. Six sweeps still measured 0.112 mm/s and
  0.00386 rad/s settled RMS speed. Reconciling overflow before regular colors
  to make the partition coupling multiplicative only changed those results to
  0.107 mm/s and 0.00388 rad/s. The sustained fast-tail scheduler reached
  44.8 FPS versus 45.0 FPS for block-world auto. An algebraically equivalent
  unnormalized static-friction fast path was also rejected because its
  generated analytic module still compiled after three minutes. Keep the
  current thresholds, additive partition schedule, auto scheduler, and compact
  friction projection.

- Coupled rigid-contact projection now exits after the normal solve when the
  Coulomb disk has zero radius, while still clearing stale tangent impulses
  with an equal-and-opposite impulse. The exact 64-world, 120-plate SDF
  benchmark (32-voxel field, voxel-depth contacts disabled, 120 Hz collision,
  six temporal substeps, eight position sweeps, and one velocity sweep)
  sustained 45.5 FPS over 600 frames versus the committed 45.0 FPS result. A
  short Nsight trace reduced the dominant multi-world sweep from 253.1 to
  239.0 us (-5.6%). The analytic hard, soft, speculative, frictionless, and
  stale-impulse comparisons pass, as do rigid and reduced-coordinate energy
  and momentum checks. Moving the three cached cross-mobility reads behind the
  branch through another compile-time specialization regressed a heavier
  64-voxel workload from 28.9 to 28.2 FPS and was removed; its extra kernel
  footprint outweighed the skipped reads.

- The qualified plate workload's 956 tangent blocks were all well conditioned,
  so replacing the general FP64 fallback with a compact eigenspace fallback was
  screened. It retained the synthetic condition-number-10,000, rank-one,
  anisotropic-dissipation, and kinetic-energy checks, but sustained only
  46.1 FPS versus 45.5 FPS over 600 frames (+1.3%) while adding about 90 lines
  to the contact projection. A pure-FP32 version reached about 49.9 FPS in a
  short screen but failed the extreme-condition KKT residual. Both variants
  were removed: the accurate version does not justify its complexity, and the
  faster version does not meet the accuracy requirement.

- Keep benchmark configurations explicit. The qualified throughput workload
  uses a 32-voxel SDF with voxel-depth contacts disabled; the interactive
  64-voxel default with voxel-depth contacts enabled measures about 28.9 FPS
  and is not comparable. A one-world, 20-plate, 300-frame quality probe at the
  qualified contact settings measured 0.0323 mm maximum penetration,
  0.01757 mm/s linear RMS speed, and 0.001310 rad/s angular RMS speed. The last
  two values exceed the current settled gates, so this short probe must not be
  cited as a passing settled-quality run. The established 0.01485 mm/s and
  0.001148 rad/s values above remain the qualified measurements.

- Rigid multi-world mass splitting now keeps all biased iterations inside one
  world-owning block. Each block processes its regular colors and overflow
  batches, performs the same scalar-order copy-state average, and only then
  advances to the next alternating PGS sweep. This replaces 24 graph nodes per
  temporal substep (eight regular sweeps, eight overflow sweeps, and eight
  averages) with one launch while retaining all eight iterations and
  momentum-preserving reconciliation points. The qualified 64-world plate
  workload sustained 46.7 FPS over 600 frames versus 45.5 FPS, while a short
  Nsight trace reduced biased solve work from about 1.91 to 1.547 ms/substep
  (-19%) at 144 registers/thread. Eight deterministic multi-world stack steps
  are bitwise equal to the staged schedule; the plate quality probe is also
  unchanged at 0.0323 mm penetration, 0.01757 mm/s linear RMS, and
  0.001310 rad/s angular RMS. Fusing warm-start preparation into the same
  kernel regressed the 100-frame screen from 49.0 to 48.5 FPS, and 192- and
  256-thread world blocks were neutral at 46.6 FPS sustained; both experiments
  were removed.

- A settled 64-world plate contact census found 167,229 points in 21,918 body
  pairs. The 2,320 pairs with more than 16 points contained 74,212 points, and
  1,657 pairs with more than 32 points contained 60,934 points. Long SDF contact
  columns are therefore a material part of the remaining cost, rather than a
  rare tail. Future block contact work should target these columns and retain
  the existing pairwise momentum balance.

- Reducing every contact patch from six support directions to four reached
  48.2 FPS versus 46.4 FPS, but a full 1,200-frame moving-state comparison
  showed that reducing biased sweeps from eight to six increased linear and
  angular residual motion by 16% and 14%; five sweeps increased them by 26%
  and 27%. Four directions also failed the geometric-mesh activation regression
  at 15.10 micrometres penetration versus its 10-micrometre limit. Three
  directions reached 51.6 FPS but failed the short settled-jitter gates. Keep
  six directions and eight biased sweeps until convergence improves by a
  mechanism that passes the cross-scene checks.

- Reversing point order inside alternating body-pair contact columns worsened
  the short linear-jitter result to 0.0424 mm/s and weakened temporal contact
  matching. It was removed. A direct-regular-color plus mass-split-overflow
  prototype passed the focused per-world momentum and fused-schedule tests, but
  failed the physical stack immediately: motion grew to 40.9 m/s RMS and
  penetration to 119 m. Mixing direct body updates with the existing copy-state
  mass scaling is therefore invalid in that form; the prototype was removed.

- Grouping the same eight contact-column passes into four reconciliation
  rounds, with two local passes per body pair, worsened the one-world quality
  probe from 0.01757 to 0.1483 mm/s linear RMS and from 0.001310 to 0.01462
  rad/s angular RMS. Repeating a pair cannot replace propagation through the
  copy-state average; the prototype was removed.

- Reconciling split body state after every regular color was also rejected.
  Two outer sweeps reached 0.184 mm penetration, 0.683 mm/s linear RMS, and
  0.0588 rad/s angular RMS. Four recovered penetration to 0.0323 mm, but still
  measured 0.275 mm/s and 0.0266 rad/s. The current copy-count scaling spreads
  each color's correction over all partition copies, so additional averages do
  not produce direct colored Gauss-Seidel. A valid hybrid must build copy state
  only for overflow rows and leave regular colors on physical body state.

- The valid hybrid schedule removes regular colors from the copy graph and
  updates their conflict-free body pairs directly; only overflow batches use
  Tonge copies and exact averaging. A dedicated direct prepare path preserves
  packed-row source indices. At five position sweeps and one velocity sweep,
  the exact 64-world, 120-plate workload sustained 60.46, 60.61, and 60.73 FPS
  in independent 600-frame runs at 120 Hz collision detection, versus
  46.4--46.7 FPS for eight fully split sweeps. A 1,200-frame, one-world,
  20-plate settled probe measured 0.03230 mm maximum penetration, 0.01291 mm/s
  linear RMS speed, and 0.000883 rad/s angular RMS speed. Six and eight hybrid
  sweeps also passed, but reached only 58.56 and 49.26 FPS. The 64-world pile
  was still rearranging after 1,200 frames, so its moving-state velocities are
  retained as robustness data rather than mislabeled as settled jitter.

## Ragdoll iteration and contact coverage investigation (2026-10-12)

Full 32,000-ragdoll runs on `47bdd8fed` keep maximal-coordinate D6 joints,
eight substeps, one velocity iteration, sleeping off, and identical geometry.
OptiX/DLSS rendering and quality monitoring are included in FPS, measured over
frames 301--600. Quality peaks cover all 600 frames. Each run starts below
10% GPU utilization. These are separate collapse trajectories, so extrema
need not vary monotonically with the sweep count.

| D6 solve | Sweeps | Rendered FPS | Final joint gap (mm) | Peak floor depth (mm) | Final floor depth (mm) | Final boxes deeper than 5 mm |
|---|---:|---:|---:|---:|---:|---:|
| Exact mechanism | 4 | 30.691 | 0.136 | 122.824 | 25.887 | 4 |
| Exact mechanism | 3 | 33.296 | 0.103 | 195.081 | 49.302 | 25 |
| Exact mechanism | 2 | 36.051 | 0.192 | 155.573 | 83.071 | 99 |
| Colored local blocks | 4 | 26.909 | 20.728 | 166.506 | Not recorded | Not recorded |

Neither lower sweep count preserves contact quality. Keep four as the default;
the four-sweep reference itself still has unacceptable floor transients.
Small final joint errors and finite state are insufficient stability gates.
The exact path projects joints after every complete contact-color sweep and
again after the required bias-free velocity sweep.

The six-body figure has mass ratio 3.033:1. An independent joint-only dense
reference has Schur condition number 9.451 and block-Gauss--Seidel spectral
radius 0.255. CUDA color-boundary diagnostics find residuals below
`6e-8 m/s` immediately after each local joint solve for one impacted ragdoll,
and below `1.2e-7 m/s` for eight interacting ragdolls. Subsequent mixed colors
reintroduce residuals in other joints. No local D6 block defect is established
by these cases; they do not rule out a large-scene defect.

A frozen box--plane witness reproduction exposes a coverage issue independent
of iteration convergence. At a 5-degree tilt and 1 mm initial clearance, the
narrow phase retains two supporting vertices. After a 10-degree tilt reversal
and 20 mm COM descent, both retained vertices are 22.835 mm above the plane,
while an independent eight-corner oracle finds 19 mm penetration. Fresh narrow
phase correctly finds the new supports. Retaining future witnesses must also
preserve them through compaction and avoid capping positive speculative
`gap/dt`, which would cause distant witnesses to constrain closing speed too
early. A complete retained-witness fix is under investigation.

A reusable fused small-mechanism solve/accumulate/apply prototype passes mixed
D6 CUDA bitwise parity, including drives, shared static endpoints and larger
mechanism fallback. The full rendered run also matches the accepted final
state hash and quality peaks, but reaches only 29.941 FPS versus 30.691.
Its fused kernel costs 2.976 ms/frame (48 calls, 55 registers/thread, zero
reported local-memory bytes). The prototype is removed from production.

## Stackless implicit-tree queries (2026-10-12)

Replace per-level pair queues with one stackless query per leaf. Pair
ownership uses expanded AABB span, with leaf order breaking ties; cached
subtree span and last-leaf metadata prune subtrees without eligible owners.
This distributes unbounded-floor pairs across smaller leaves rather than
making the floor query serially visit every body. The existing exact pair
filter, output capacity counter, collision groups and world filters remain.
The constructor's queue capacity argument remains accepted for compatibility.

For 192,002 shapes, removing two intermediate queues saves approximately
197 MB of queue storage, offset by approximately 4 MB of node metadata.
The full rendered 32,000-ragdoll run reaches 36.762 FPS versus 35.872 before
this change, with eight substeps, four sweeps and one velocity iteration.
Sleeping remains off. The 600-frame state hash remains
`e16843d7597338d6200b9ca6bc8aa0ecfbeb86f38a726bedececfca9281e1c45`;
contact counts and quality peaks also match. This preserves the reference,
whose excessive transient floor penetration remains unresolved.

Conservative per-axis roundoff padding prevents missing moving overlaps
when the scene is translated to large coordinates. Tests compare candidate
pairs with the actual all-pairs predicate at the origin and at +/-2e6,
including filters, output overflow, append behavior and CUDA graph replay.
SAP is not an exact oracle at those translations because its projection
rounding can omit valid pairs. The memory-budget regression fails on the
previous queued implementation (100,812 bytes versus a 38,400-byte budget
for 96 shapes), and passes with the stackless implementation. The complete
CUDA regression passes.
