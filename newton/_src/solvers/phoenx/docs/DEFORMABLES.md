# PhoenX Deformables

State of cloth and soft-body support in PhoenX, what has been measured,
and what is left. Numbers come from scratch probes on a power-braked laptop
RTX 3080, so only ratios between runs mean anything.

## Architecture: one solver, not a side solver

Deformables already share the rigid machinery. There is no separate
deformable solve loop.

| Piece | Shared with rigid bodies? | Notes |
| --- | --- | --- |
| Constraint storage | Yes | Cloth triangles, bending hinges, tets and hexes are rows in the same `ConstraintContainer` cid space (`[joints, cloth tris, bending, tets, hexes, contacts]`). |
| Graph coloring / partitioning | Yes | The partitioner reads the unified body/particle indices of every row; particles live at `[num_bodies, num_bodies + num_particles)`. |
| Mass splitting | Yes | Deformable rows read and write particle copy states through the slot-aware helpers in `mass_splitting/access.py`. |
| Colour sweeps | Yes | `cloth_support=True` variants of the singleworld/multiworld prepare/iterate kernels dispatch the deformable row types by cid range. |
| Substep structure | Yes | `cloth_predict_kernel` runs inside `_integrate_forces_and_gravity`; `cloth_recover_kernel` closes the substep. Relax sweeps also run the deformable rows. |
| Contacts | Yes | Particle and triangle endpoints go through the shared contact columns (`contact_iterate_cloth_aware`). See "Collision notes". |
| Graph capture | Yes | No host syncs on the deformable path. |
| Sleeping | **No** | Sleeping kernels and islands ignore particles. |
| Row formulation | **Different** | Deformable rows are position-level XPBD (`access_mode` flips each particle to `POSITION_LEVEL`); rigid rows are velocity-level TGS-soft. |

`cloth_step.py` only holds the per-particle predict/recover kernels and the
triangle row stamper; it is not a separate solver.

The XPBD/TGS-soft split is not a unification gap in the sense that matters:
an XPBD row with compliance `alpha` and a TGS-soft row with stiffness
`k = 1 / alpha` are both implicit-Euler springs, and the rows already share
the coloring, mass splitting, sweeps and contacts. Rigid rows carry their
accumulated impulse into the next substep; deformable rows restart from
zero each substep, and carrying them over was tried and rejected (see
"Warm starting").

## Accuracy audit

Probe: a strip or bar hangs from its top edge under gravity with Poisson
ratio 0, so the response is uniaxial and the static elongation has a closed
form (lumped-mass, per row gap). The free end oscillates around equilibrium;
the time average over the second half of a 3 s run gives the static value.
`test_deformable_accuracy.py` turns this into regression tests.

### Findings

1. **Cloth triangle and ARAP tet compliance were missing the element
   measure.** Rows are `C = A (det F - 1)` and `C = A ||F - R||` (`V` for
   tets) but the compliance was `1 / k`. The XPBD energy `C^2 / (2 alpha)`
   was then `k A^2 ...` instead of `k A ...`, so the material was softer by
   a factor of the element area or volume, and the response depended on the
   mesh resolution. Fixed: `alpha = A / lambda`, `alpha = A / (2 mu)`
   (volume for tets). The factor 2 on `mu` matches linear elasticity
   (`psi = mu ||eps||^2 + lambda / 2 tr(eps)^2`) and Newton's VBD cloth.
2. **Block Neo-Hookean tets lacked the Lame remap.** Stable Neo-Hookean with
   parameters `(mu, lambda_nh)` linearizes to Lame `(mu, lambda_nh - mu)`.
   PhoenX used `lambda_nh = lambda`, so the volumetric stiffness was low by
   `mu` and became unstable for `lambda < mu` (`nu < 0.25`). Fixed with
   `lambda_nh = lambda + mu` (Smith et al. 2018), as SolverVBD does.
3. **Bending weights are resolution-independent, VBD's are not.** PhoenX
   uses `E = k / 2 theta^2` per hinge. Bending a regular cloth grid into a
   cylinder and comparing `sum theta^2` with `integral kappa^2 dA`: unit
   weights converge (0.875, 0.938, 0.969 at 8, 16, 32 cells), whereas VBD's
   `k * L_e` weights vanish with refinement (0.109, 0.059, 0.030), so the
   same `edge_ke` means different things in the two solvers. Discrete-shell
   (`3 |e|^2 / (A1 + A2)`) and Bergou quadratic weights also converge but are
   no less anisotropic on Newton's grid triangulation (about 2.5-3x between
   bending across and diagonal to the grid), so the bending model was left
   unchanged.
4. **Stiff materials are iteration-limited.** With 8 x 8 a stiff strip
   (`mu = 5000 N/m`, about 0.1% strain) stretches 6.9x the analytic value.
   Substeps fix this far better than iterations at equal sweep count (see
   below), which matches the "small steps" result for XPBD.

### Results (8 substeps, 8 iterations, 60 Hz)

Elongation divided by the lumped-mass analytic value (1.0 is exact).

| Case | PhoenX before | PhoenX now | SolverVBD |
| --- | --- | --- | --- |
| Cloth strip, `mu = 50 N/m`, cell 0.05 | about 1600x too soft (2 / A) | 1.010 | 1.008 |
| Cloth strip, cell 0.025 | -- | 1.010 | -- |
| ARAP tet bar, `E = 1 MPa` | 3258 | 1.030 | 1.033 (8 it), 1.004 (64 it) |
| Block Neo-Hookean tet bar, `E = 1 MPa` | unstable for `nu < 0.25` | 1.010 | -- |
| ARAP tet bar, `E = 10 MPa` | -- | 1.180 | -- |
| Stiff cloth, `mu = 5000 N/m` | 1607 | 6.85 | diverges (-64) |

`SolverXPBD` has no triangle FEM rows, so its cloth strip falls freely.

Stiff cloth at equal sweep count (substeps x iterations = 64):

| Substeps x iterations | 8 x 8 | 16 x 4 | 32 x 2 | 64 x 1 |
| --- | --- | --- | --- | --- |
| Elongation / analytic | 6.85 | 3.39 | 1.80 | 1.20 |

Poisson ratio sweep, hanging tet bar (`E = 0.2 MPa`, cell 0.05, 8 x 8):
elongation over the lumped uniaxial value, and mid-height lateral strain
over `-nu` times the axial strain there.

| `nu` | ARAP elongation | ARAP lateral | Neo-Hookean elongation | Neo-Hookean lateral |
| --- | --- | --- | --- | --- |
| 0 | 1.002 | -- | 0.987 | -- |
| 0.3 | 0.986 | 1.02 | 0.975 | 0.95 |
| 0.45 | 0.936 | 1.01 | 0.926 | 0.99 |
| 0.49 | 0.872 | 0.99 | 0.870 | 0.99 |

Both laws reproduce the Poisson contraction; the bar stiffens as `nu`
approaches 0.5 in the same way for both, so that is the linear tets
locking (and the pinned top face holding the section), not the law.
Inversion recovery and high-stiffness comparisons of the two laws are
still open.

### Warm starting (rejected)

Keeping the multipliers across substeps and applying the matching
correction `M^-1 grad C^T lambda` in prepare was implemented for triangles,
hinges and both tet types. Soft cases were unchanged (cloth 1.016, bar
1.06) but stiff ones diverged to NaN: the `mu = 5000 N/m` strip and the
`E = 10 MPa` bar. With few iterations the carried multiplier acts as a
lagged, explicit elastic force, which is unstable once the element
frequency exceeds about two over the substep. TGS-soft rigid rows avoid
this by bounding their hertz; physical material stiffness cannot be
bounded that way. Substeps are the stable way to buy stiffness.

## Performance audit

Cloth grids (`res x res`, triangles plus hinges) and a 32 x 8 x 8 tet block
(10240 tets), 8 substeps x 8 iterations, CUDA graph replay, ms/frame. The
laptop GPU's power brake comes and goes, so compare only numbers from the
same row.

| Scene | PhoenX | SolverVBD | Ratio |
| --- | --- | --- | --- |
| Cloth 64 x 64 (unbraked) | 67.0 | 8.1 | 8.2x |
| Cloth 128 x 128 (unbraked) | 87.7 | 22.2 | 4.0x |
| Cloth 64 x 64 (braked) | 287 | 30.6 | 9.4x |
| Tet block (braked) | 533 | 53.6 | 9.9x |

PhoenX cost barely grows with size (32 x 32: 82 ms, 64 x 64: 67 ms,
128 x 128: 88 ms, unbraked), so it is a per-colour floor of about 30 us per
colour step, not a per-row cost. The cloth graph has 27 colours of about
900 rows, the tet block 44 colours of about 400 rows. Hinges dominate the
cloth colour count: an interior vertex touches 6 triangles and 12 hinges,
so at least 18 colours are needed, while triangles alone need about 7. VBD
colours vertices instead and solves one 3x3 block per vertex.

Kernel split for the cloth: 72% iterate sweeps, 9% relax sweep, 5%
prepare, 3% fused tail, 5% per-frame coloring (`speculative_*`), 2%
particle predict.

Colour counts by colouring strategy (CPU study, `wp.utils` colourers and
Python DSatur on the same graphs):

| Mesh | Rows per vertex (max) | PhoenX random greedy | MCS | DSatur | Particle colouring (VBD-style) |
| --- | --- | --- | --- | --- | --- |
| Cloth 64 x 64 | 18 | 27 | 22 | 21 | 4 |
| Tet block | 32 | 44 | 36 | 34 | 4-5 |

Particle colouring (one block row per particle, VBD-style) would cut the
colour steps 5-9x, and the per-colour-step cost is already close to VBD's
(about 28 us vs 32 us), so it is the lever for the remaining 4-8x gap. It
does not fit the shared colouring today: partitioner elements hold at most
8 nodes (`vec8i`), while a particle row must own its whole 1-ring plus
hinge opposites (18-32 particles) to be race-free, and contact rows on
neighbouring particles would conflict with it. It needs variable-length
element node lists in the partitioner. VBD's block solve is also not more
robust: it diverged on the stiff strip where XPBD only stretched.

ncu on one iterate sweep (one-launch persistent kernel, 48 blocks x 256
threads): 255 registers, 2 warps per scheduler resident, 4% of cycles
issue, and 78% of stall cycles are warps waiting at the CTA barrier of the
grid-wide colour barrier. Each colour runs about 900 rows on 12288 lanes
and then waits for the slowest row. The row itself is slow because the
kernel spills: one sweep moves 424k local-load and 286k local-store sectors
next to 760k global-load sectors, about 20 spill sectors per row. ptxas
on the cached cloth iterate kernel: 255 registers, 736-byte stack frame,
978 bytes spill stores and 904 bytes spill loads per thread. Every row
family is inlined into the one dispatch function, so the deformable path
pays for the register pressure of the contact and joint paths it shares
colours with.

Splitting the deformable dispatch out was bounded first: the same sweep
compiled without the contact path (valid for contact-free scenes) still
uses 255 registers with 312-byte stack and 316 bytes spill stores, and is
only 5.7% (cloth) and 5.9% (tet block) faster over three interleaved
repeats. The deformable rows alone fill the register file, so a split is
worth doing only together with a different row model.

Particle-block rows, measured through SolverVBD (8 substeps x 8
iterations, ms/frame, two interleaved repeats agreeing within 0.5%):

| Scene | VBD tile per vertex | VBD one thread per vertex | PhoenX now |
| --- | --- | --- | --- |
| Cloth 64 x 64 | 8.0 | 28.8 | 52.9 |
| Tet block | 10.1 | 54.6 | 102.6 |
| Cloth 128 x 128 | 21.9 | 31.1 | 79.4 |

PhoenX rows run one thread per row, so particle-block rows in that model
are bounded by the middle column: about 1.8x (cloth 64, tets) to 2.6x
(cloth 128). VBD's further 3-5x comes from solving each vertex with a
whole tile of lanes over its incident elements; the PhoenX equivalent is
cooperative rows, as the joints and contacts already have.

**Scope decision.** PhoenX keeps per-constraint rows (one row per triangle,
hinge or tet) solved in colour sweeps with XPBD / soft-constraint
compliance. Particle-block (VBD-style, per-particle Gauss-Newton) rows are
out of scope for the main line by design. A prototype lives only on the
experiment branch `phoenx/exp-particle-blocks`; a dual (multiplier) form
of it turned out inconsistent, because multipliers shared by an element's
vertices get counted once per vertex, so a consistent version is primal
and needs an inertial target. It merges only if a head-to-head evidence
package against the best row-based version convinces.

Kept:

- **Particle-only state helpers in triangle, hinge and Neo-Hookean rows.**
  These rows only ever touch particles but went through the generic
  body-or-particle access helpers, which compile in the rigid quaternion
  synchronization branch. Using the particle helpers (as the ARAP tet row
  already did) takes the 64 x 64 cloth from 67.0 to 60.5 ms/frame (-10%,
  two interleaved repeats) with bitwise-identical results.

- **Static colouring order for deformable rows.** Deformable rows have
  static topology, but the per-frame speculative colouring with random
  priorities and body-pair warm starts needs 27-28 colours on the cloth and
  44-48 on the tet block. The warm-start key (two smallest node ids) is not
  unique for triangles and hinges, so seeded colours keep failing
  validation and get patched greedily. Now the world colours the deformable
  row conflict graph once on the host (MCS, as `ModelBuilder.color`), the
  partitioner skips warm-start seeding for those rows
  (`set_cold_element_range`), and the colour class becomes the high bits of
  each row's priority: 22 colours on the cloth, 36 on the tet block, stable
  every frame. A fixed class order biased the XPBD splitting (Neo-Hookean
  bar 1.008 -> 1.056 at 8 substeps, independent of iterations, vanishing at
  32 substeps); alternating sweep direction made it worse (ARAP bar 1.098)
  and a cyclic class shift only halved it, but a random class permutation
  per build restores the random colouring's accuracy. Any class order keeps
  the colour count, because every class is an independent set. Three
  interleaved repeats: cloth 60.0 -> 52.8 ms/frame (-12%), tet block
  125.3 -> 102.6 ms/frame (-18%); accuracy unchanged within noise
  (Neo-Hookean bar 1.006, ARAP bar 1.036, cloth 1.012, stiff cloth 6.95).

- **Hinges merged into triangle rows.** Hinge rows push a cloth grid from 7
  colours (triangles alone) to 22, and the per-colour cost is close to fixed
  (64 x 64 cloth: 14.9 ms/frame without hinges, 53.6 with). Each interior
  hinge now belongs to an adjacent triangle (at most three per triangle,
  balanced at populate); that triangle's row solves its own area and strain
  rows and then its hinges, with unchanged math and multipliers. The row's
  colour-graph nodes are the triangle plus each hinge's opposite vertex, so
  12 colours suffice. Not used with mass splitting, whose copy-state slots
  are per colored row. Three interleaved repeats: 64 x 64 cloth 52.8 ->
  43.2 ms/frame (-18%), 128 x 128 79.2 -> 59.6 ms/frame (-25%); hanging
  strip 1.0119 -> 1.0123, half cell 1.0104 -> 1.0071. The owned hinges still
  occupy colour 0 as no-op rows (one extra colour pass; see the rejected
  parking below).

- **Only the deformable families present are compiled.** The single-world
  sweep kernels compiled every deformable row type (triangle, hinge, ARAP
  and Neo-Hookean tet, hex) whenever any was present. They now take a
  `deformable_families` bitmask, so a cloth scene carries no tet or hex
  code and vice versa. ptxas (sm_86) on the cloth iterate sweep: stack
  816 -> 336 bytes, spill stores 1112 -> 360 bytes; relax 1296 -> 728
  bytes stack. Rigid-only kernels do not compile deformable code and are
  unchanged.

- **Rows load positions and access modes in one round trip.** Each
  deformable row flipped every vertex to position level and only then read
  the positions, and the possible store in the flip forced the reads (and
  the row data reads after it) to wait for the access-mode loads. Rows now
  read row data, previous-substep positions, positions and access modes
  together and take the flip path, followed by a re-read, only when a
  vertex is not at position level yet (after a contact row touched it).
  Same semantics; results differ only by fast-math reassociation.

  Interleaved ms/frame (8 substeps x 8 iterations):

  | Scene | HEAD | families | families + one round trip |
  | --- | --- | --- | --- |
  | Cloth 64 x 64 | 43.3, 43.8 | 43.3, 41.4 | 39.2, 38.4 |
  | Cloth 128 x 128 | 64.0 | -- | 58.2 |
  | Tet block | 127.9 | 110.3 | 101.9 |

Register attribution (ptxas, cloth iterate sweep, after the two changes
above): the kernel still uses 255 registers with 360 bytes of spills.
Compiled without the particle-aware contact rows
(`contact_iterate_cloth_aware`) but with the rigid contact rows it needs
244 registers and no spills; without any contact rows, 225 registers and
no spills (prepare: 72). So the remaining spills come from the
particle-aware contact path, not from the deformable rows. Removing them
is worth little on the cloth (39.8 vs 39.2 ms/frame with the contact path
compiled out, a contact-free scene) but 20% on the tet block (81.4 vs
101.9). Calling the contact rows out of line (`@wp.func(inline=False)`)
was rejected: the struct arguments are passed by value and the sweep's
stack frame grows to 10 KB.

**Particle-aware contact rows without copy-state slots.** Those spills came
from the endpoint vectors the particle-aware contact rows hold across their
contact loop: node ids plus copy-state slots and counts for up to four
nodes per side. Without mass splitting every slot is `-1` and every count
`1`, so the rows now take them as constants (a `has_mass_splitting`
variant of `contact_prepare_for_iteration_cloth_aware` and
`contact_iterate_cloth_aware`, picked by the sweep). ptxas: the tet
iterate sweep's spill stores drop from 368 to 40 bytes, the cloth's to
zero, and prepare from 1080 to about 200. Results are bitwise identical.
Interleaved ms/frame: tet block 90.8, 90.4 -> 84.3, 84.3; cloth 64 x 64
37.9 -> 36.0.

Rigid scenes are unaffected: big_box_grid, g1_flat (29-DOF reduced) and
Kapla hashes are bitwise identical, and the generated CUDA source of
every kernel those scenes compile is identical apart from module hashes.

Tried and rejected:

- **Fused single-block tail for whole colours** (raise the 256-row tail
  threshold so deformable colours skip the grid barrier and loop over rows
  in one block): 64 x 64 cloth 72 -> 944 ms/frame, tet block 555 -> 965
  ms/frame. One SM cannot hide the row latency.
- **Mass splitting** (12 colours plus a Jacobi overflow holding 45% of the
  rows): 67 -> 59 ms/frame on the cloth, a modest gain that converges more
  slowly; not a default.
- **Triangle row with its hinges on register-held positions** (all loads
  of the triangle and its up to three hinges issued up front, positions
  kept in registers between the sub-rows, one write-back). Same results,
  but slower once the contact rows stopped spilling: cloth 64 x 64 35.5
  -> 39.0 ms/frame, 128 x 128 51.0 -> 52.5 (three interleaved repeats).
  Its earlier host crash was the colouring heap corruption, not the row.
- **Parking the owned hinges' no-op rows outside the colouring** (the warm
  start seed tags empty rows with a reserved colour that is never emitted):
  no gain (64 x 64 cloth 43.7 -> 43.7 ms/frame, 128 x 128 60.2 -> 59.6) and
  it broke the hanging strip, so the extra colour-0 pass is not worth
  special-casing.

Where the time goes: with every deformable row replaced by an empty row
(same colours, same launches), the 64 x 64 cloth runs at 19.0 ms/frame
instead of 43.5 and the tet block at 48.7 instead of 110.7. About 56% of
the sweep time is row work and 44% the per-colour floor, so the row cost
(registers, spills, math) is now worth as much as the colour count.

### Benchmark and test crashes (fixed)

About a third of the benchmark runs and some test runs died with a host
access violation (`OSError: exception: access violation ...` or no
output at all). The faulthandler traceback points into
`wp.utils.graph_coloring_assign`, called by the host colouring of the
deformable rows. A boundary hinge row lists its edge vertex twice, so the
row conflict graph contained self-loops (48 on a 12 x 12 cloth), and the
native colouring writes out of bounds on them ("The node_idx -1 is out of
range!") and corrupts the heap; the process then crashed at a random later
point. Row incidences are now de-duplicated before the edges are built;
`test_deformable_coloring.py` checks the graph handed to the colouring.

Collapsing-cloth test after the fix
(`test_collapsing_cloth_does_not_pass_through_itself`, bound: at most 2
intersecting triangle pairs after 60 frames). Final pair counts over ten
runs: 1, 2, 3, 1, 0, 0, 1, 1, 8, 0, so it fails 2 of 10. The 8 is a real
pass-through that appears at frame 40 and stays. Before the fix 3 of 8
runs crashed in the colouring and the other five ended at 0, 0, 0, 1, 0.
The valid colouring changes the sweep order, and the self-contact
handling is marginal under that change; the bound was not loosened, since
a stuck pass-through is what the test exists to catch.

## Collision notes (for the collision study)

Observations only; no collision path was changed here.

- Deformable contacts come from Newton's `CollisionPipeline`
  (`enable_rigid_soft_full_surface_contact=True`, contact matching
  required) plus the VBD-style self-contact detector; PhoenX normalizes
  them into its contact columns (`setup_official_deformable_contacts`).
- Contact rows are velocity-level TGS-soft rows. A particle touched by both
  a contact row and an XPBD row flips `access_mode` between velocity and
  position level inside the same sweep; each flip is a finite difference
  over the substep. The flips are exact in exact arithmetic but add float
  round-off per flip. Contact rows warm-start their impulses across
  substeps; the elastic rows do not.
- Triangle endpoints use barycentric weights (`contact_endpoint.py`), so a
  rigid contact on a triangle interior distributes the impulse to three
  particles in one row. That row shares the colour graph with the
  triangle's elastic row.

## Heavy loads on light cloth

A ball dropped onto a 1 m, 16 x 16 cloth of 1 kg with its border pinned
(`tri_ke = tri_ka = 1e4`, 8 substeps x 8 iterations): 1 kg rests with
14 mm of penetration, 2 kg with 36 mm, and 4 kg and 8.4 kg fall through.

| Change (ball mass) | Result |
| --- | --- |
| 32 iterations, 8 substeps (4 kg) | held, 7 mm penetration, 5.5% strain |
| 8 iterations, 32 substeps (4 kg) | held, no penetration, 4.0% strain |
| 8 iterations, 32 substeps (8.4 kg) | held, no penetration, 5.9% strain |
| Rigid (unsoftened) particle contact rows (8.4 kg) | falls through |
| Warm-started triangle multipliers | NaN within a second, also at 1 kg; stiff strip NaN |
| Host colouring fix below (8.4 kg, 4 kg) | still falls through |

So it is not the soft-contact leak but Gauss-Seidel convergence at a
mass ratio of about 2400 between the ball and one cloth particle: each
contact iteration transfers only a particle's worth of momentum, because
the row sees the particle's mass, not the cloth's response at that point.
Substeps help because the contact impulses are warm-started across them.
The time series (8.4 kg) shows how: the ball reaches the cloth at about
1.4 m/s, the contacts deliver up to 1.3 times its weight, but penetration
grows from 9 mm to 88 mm within six frames, and once the ball's centre
is past the particles the normals flip.

### Contact response through the cloth (`cloth_contact_response.py`)

Contacts between cloth and a dynamic rigid body are solved through the
cloth's constrained mobility, as the articulation contact solvers do with
their mechanisms. The rows stay PGS rows; only their mobility changes.

- **Ownership.** After ingest, every column with one cloth side and one
  dynamic rigid side (no soft-contact spring) is a candidate and stays out
  of the colour sweep's iterate and relax passes (`articulation_owner`);
  the prepare sweep still prepares its geometry, bias and frame. Each
  substep owns the candidates that can touch within the substep
  (`gap <= 2 h |v| + 2 mm`) and whose body outweighs the cloth contact
  point (`1 / sum(b_i^2 w_i)`) at least tenfold, while 128 rows, 64
  particles and 8 bodies fit, and hands the others back to the sweep with
  their warm start. Light contacts converge in the sweep; without owned
  rows the rest of the response is skipped by graph conditionals.
- **Response, once per substep.** The triangle rows are linearized at the
  current positions. Only the triangles within 8 rings of the contacted
  particles respond. For each contacted particle DOF, block-Jacobi
  preconditioned CG (one block per column, 16 iterations) solves the
  constraint-space system `(J W J^T + alpha~) y = J W e`; the particles'
  velocity response is `W (e - J^T y)`, which equals
  `(M + J^T alpha~^-1 J)^-1 e`. Restricted to the contacted particles
  this gives the contact-DOF mobility.
- **Rows, each sweep.** One block runs a projected Gauss-Seidel pass over
  the owned rows on the contact DOFs (contacted particles and bodies) in
  shared memory: each row reads the DOF velocities, projects normal and
  Coulomb friction impulses with the same soft coefficients as the sweep,
  and updates the DOFs through the mobility. The bodies receive their
  impulses directly.
- **Applying the impulses to the cloth.** The triangle multipliers change
  by `-h y p` and every particle moves by `W (h p + J^T d_lambda)`. The
  triangle rows then see an unchanged residual, and the particles'
  momentum changes by exactly the contact impulse however inexact `y` is.

Measured on the scene above (8 substeps x 8 iterations, 2 s); penetration
is the depth of the deepest particle inside the ball (ball radius plus
particle radius), sampled every frame:

| Ball | Penetration | Max edge strain |
| --- | --- | --- |
| 1 kg | 1.0 mm (12 mm without the response) | 5.2% |
| 4 kg | 1.2 mm (falls through without) | 11.2% |
| 8.4 kg | 2.3 mm (falls through without) | 17.1% |

The ball bounces on the undamped membrane (`tri_kd = 0`), so the strain
peaks at the bottom of each bounce; the 8.4 kg ball oscillates between
z = -0.07 and +0.08 m.

The CG response matches a dense solve to 1.5e-6 (6 x 6 cloth), and a
ball thrown into a free cloth without gravity conserves momentum to
3e-6 relative (`test_cloth_heavy_load.py`). Time per frame on the 16 x 16
scene with a 1 kg ball, graph replay, two interleaved repeats: 1095,
1088 ms without and 1019, 1013 ms with the response; this scene's frame
is dominated by the per-substep self-contact refresh, not by the solve.

Cost on a 64 x 64 cloth (4225 particles, 8192 triangles) with an 8.4 kg
ball, 64 contacted particles and 92-128 owned rows, braked laptop GPU,
graph replay of the response kernels alone:

| Response | CG per substep | Sweep | Error vs full sparse solve |
| --- | --- | --- | --- |
| Whole cloth, 32 iterations | 52 ms | 0.62 ms | 2.4e-3 |
| 8 rings (2037 triangles), 32 iterations, flag tests | 20-33 ms | 0.67 ms | 4.4e-3 |
| 8 rings, compacted lists, 32 iterations | 14.5 ms | 0.74 ms | 2.7e-3 |
| 8 rings, compacted lists, 16 iterations (kept) | 7.1-7.7 ms | 0.76 ms | 1.2e-2 |
| 4 rings, compacted lists, 16 iterations | 3.0 ms | -- | 4.1e-2 |

The error of the region and of the truncated CG only slows convergence:
the impulses still conserve momentum. With 8 substeps and 9 sweeps per
substep the kept setting costs about 60 ms of CG and 55 ms of sweeps per
frame on this scene, down from about 460 ms; the 16 x 16 results hold
(8.4 kg: 1.4 mm, 20% peak strain). The sweep is now the larger part: one
lane projects the rows in order, about 6 us per row on the braked GPU.
Loading each row's mobility columns ahead of the projection did not help
(1.1 ms per sweep). The 64 x 64 heavy-ball scene itself is not a usable
benchmark yet: without the response the ball falls through and the cloth
reaches 2600% edge strain within 10 frames, with frames of seconds.

Cloth scenes without dynamic bodies never create the response: the 64 x 64
hanging cloth runs at 35.5, 35.4 ms/frame at HEAD and 35.4, 35.3 ms/frame
with it (interleaved, identical state hash).

Tried and rejected:

- **Primal response with exact momentum** (CG on
  `(M + J^T alpha~^-1 J) u = e`, then `d_lambda = -alpha~^-1 J (h U p)` and
  particles moved by `W (h p + J^T d_lambda)`): held the ball at 8
  substeps, but the CG error is multiplied by `alpha~^-1`; with 1 substep
  the cloth exploded. Solving for `y` in constraint space removes the
  amplification.
- **Gauss-Seidel on a dense Delassus matrix of the rows** (3 x 128 rows),
  updated by rank-one corrections from global memory: about 5 us per row
  on the braked laptop GPU. Working on the contact DOFs instead keeps every
  row's work in shared memory.

`test_cloth_heavy_load.py` uses 8 substeps. With 1 substep (h = 1/60 s)
the 8.4 kg ball still falls through: the cloth itself stretches by
170-280%, because 8 iterations cannot hold the stiff triangle rows at that
step (see "Stiff materials are iteration-limited").

## Open items

- **Sleeping for deformables.** Islands and sleeping kernels ignore
  particles; a resting cloth keeps paying full solve cost.
- **Damping semantics.** The XPBD damping is `gamma = beta * h` with
  `beta = 0.1` fixed by `populate_*_from_model`, which is negligible; the
  model's `tri_kd`, `edge_kd` and tet `k_damp` are ignored. Newton's
  solvers disagree on the meaning of these coefficients (VBD: absolute
  rate damping; XPBD bending: Rayleigh `kd / ke`), so mapping them needs a
  convention decision.
- **Soft hexahedra** (internal array path) still use `gamma = 1 + mu /
  lambda` without the Lame remap, and their trace-strain row is an energy
  used as a constraint (`C = U`), so its compliance is not a material
  compliance. Not covered by `SolverPhoenX`.
- **`ModelBuilder.add_soft_grid` mass.** Every particle gets a full cell
  mass (`density * cell volume`), so boundary-heavy grids are heavier than
  `density * volume` (31% for a 4 x 4 x 20 bar). Tests use the lumped
  masses actually stored.
