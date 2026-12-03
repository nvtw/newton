# Deformable Collision Study

Which collision detection should feed PhoenX's cloth and soft-body contact rows?
This study measures three candidates and two variants on one solver build
(`phoenx/bottling-plant` at `35cfdd502`), with the same thickness and detection
band, so only the contact source differs.

## Candidates

| Id | Deformable vs rigid | Deformable vs deformable | Where it lives |
| --- | --- | --- | --- |
| **O** (today) | `CollisionPipeline` soft contacts with `enable_rigid_soft_full_surface_contact`: vertex, edge, and face records per rigid shape | VBD `TriMeshCollisionDetector`: vertex-triangle and edge-edge pairs | `official_contacts.py` packs both into PhoenX rows |
| **A** (VBD-style) | Per-particle soft contacts only, as `SolverVBD` uses by default | VBD detector | O with full-surface off |
| **B** (shape-based) | Cloth triangles and soft tets become virtual `TRIANGLE` and `TETRAHEDRON` shapes in the rigid broad and narrow phase | Same narrow phase: triangle-triangle and tet-tet with a share-vertex filter | Path removed by "Use official deformable contacts in PhoenX", revived as a scratch prototype |
| **H** (hybrid) | B | VBD detector | Scratch prototype |
| **F** (pruned O) | O, then edge and face records are dropped unless the rigid surface reaches into the feature deeper than its corner vertex records already cover | VBD detector | Scratch prototype |

DAT truncation, VBD's penetration-free displacement clamp, is a solver mechanism rather than a detector. It is discussed under recommendations but was not measured.

## Method

- **Harness.** One CUDA-graph-captured frame of `collide` and then `step`, run through the public `SolverPhoenX` with `step_layout="single_world"`, 4 substeps, 8 iterations, 60 Hz. Thickness is 5 mm (particle radius and virtual shape margin) and the detection gap is 10 mm in every mode. Rigid shapes keep Newton's default `shape_gap = 0.1 m`.
- **Metrics,** sampled every frame:
  - Rigid-into-deformable penetration, measured at triangle level: closest point between the rigid feature and the cloth triangles.
  - Vertex penetration into every rigid shape.
  - Intersecting non-adjacent triangle pairs, from VBD's triangle-triangle test (excludes neighbors).
  - Inter-body penetration for soft stacks: vertex inside another body's tets, depth to its surface.
  - RMS particle speed over the last 20 frames (jitter).
  - Contact records, PhoenX contact columns, and graph colors.
  - Collision-only graph time.
- **Timing.** Laptop RTX 3080 under a power brake on a GPU shared with other agents, so only counts and ratios are meaningful. Frame times from the accuracy runs overlapped other jobs and are omitted. The perf table comes from one exclusive batch.
- **Scenes:**
  - `drape_sphere`: 16x16 cloth, 1 m, onto a 0.3 m sphere.
  - `rod`: coarse 8x8 cloth onto a 4 mm rod that lies mid-cell between particles.
  - `table_edge`: 8x8 cloth half over a box edge.
  - `self_fold`: 24x24 vertical cloth collapsing onto itself.
  - `projectile`: 5 cm ball at 20 m/s into a corner-pinned 24x24 cloth.
  - `soft_mesh`: 4^3 soft cube at 2 m/s onto a sharp pyramid mesh.
  - `soft_stack`: three 3^3 soft cubes.
  - `sandwich`: cloth / box / cloth / box drop.
- **Code.** The harness and the B, H and F prototypes stay in the scratchpad; they are not part of the repo.

## Results

Penetration is the maximum over the run [mm]. *tri/tri* is intersecting
triangle pairs, final value with peak in parentheses.

| Scene | Metric | O (today) | A | B | H | F |
| --- | --- | --- | --- | --- | --- | --- |
| rod (8x8) | cloth caught by rod | yes | **falls through** | yes | yes | yes |
| | rows / colors | 227 / 38 | 81 / 27 | 139 / 54 | 243 / 41 | 189 / 34 |
| table_edge (8x8) | vertex in box | 26.4 | 23.2 | **0.0** | **0.0** | 20.3 |
| | stays on table | no (slides off) | yes | yes | yes | no |
| | rest speed [m/s] | 0.021 | 0.077 | 0.006 | 0.007 | 0.119 |
| | rows / colors | 500 / **146** | 55 / 27 | 397 / 47 | 400 / 50 | 75 / 31 |
| table_edge, soft band 0.1 m | vertex in box / stays / rest [m/s] | **0.0 / yes / 0.005** | 0.0 / yes / 0.011 | | | 0.0 / yes / 0.006 |
| | rows / colors | 513 / 49 | 90 / 28 | | | 134 / 31 |
| drape_sphere (16x16) | sphere into cloth (tri level) | 29-50 | 46 | 32 | 32 | 32 |
| | rows | 580 | 78 | 483 | 476 | 382 |
| drape_sphere, soft band 0.1 m | sphere into cloth (tri level) | **3.6** | | | | 3.9 |
| | rows / colors | 1412 / 42 | | | | 585 / 39 |
| self_fold (24x24) | tri/tri final (peak) | 257 (336) | 199 (262) | 49 after 20 frames, 3.9 s/frame | 189 (224) | 194 (311) |
| | rows / colors | 7486 / 305 | 6300 / 272 | - | 8434 / 337 | 5217 / 252 |
| self_fold, soft band 0.1 m | tri/tri final (peak) | 196 (216) | | | | |
| self_fold, collide every substep | tri/tri final (peak) | **8 (52)** | | | | |
| projectile 20 m/s | tunnels | yes | yes | yes | yes | yes |
| soft_mesh (4^3) | apex inside soft body at end | yes, 14.8 | no, 16.9 | did not finish | yes, 6.4 | yes, 14.8 |
| | vertex penetration | 0.0 | 49.4 | - | **279** (unstable) | 0.0 |
| | rows / colors | 727 / 191 | 520 / 194 | - | 2483 / 462 | 663 / 176 |
| soft_stack (3x 3^3) | inter-body penetration | 38.4 | 37.7 | overflow | 57.4 | 38.6 |
| | tri/tri final | 994 | 1016 | - | 928 | 691 |
| | rows / colors | 2385 / 338 | 1701 / 290 | 53,384 (overflow) | 4251 / 545 | 1728 / 289 |
| sandwich (12x12) | columns | capped at 1000 | capped | capped | capped | capped |

"Did not finish" means a B run that had not completed 90 to 150 frames after
10 to 20 minutes. "Overflow" means 53,384 contacts for 405 tets, beyond the
47,680-contact buffer.

### What the numbers say

1. **A is not safe for rigid contact.** A rigid feature narrower than a cloth cell (rod, box edge, sharp apex) passes between particles. The rod drops the whole cloth.
2. **B is not viable for deformable-vs-deformable contact.**
   - Every non-adjacent triangle or tet within margin plus gap pairs up, interior tets included. One 405-tet stack produced 53,384 contacts; self_fold and soft_mesh did not finish.
   - Tets as convex shapes are unstable against meshes: H sank a vertex 279 mm.
   - The virtual-shape path also rotted silently: HEAD's broad phase culls static-static pairs, and virtual shapes have `shape_body = -1`. B produced zero contacts until the prototype hid the body map.
3. **B and H win on table_edge only because of the detection band.**
   - Rigid pairs add the rigid shape's 0.1 m `shape_gap`. Soft contacts use only `soft_contact_gap` plus radius (15 mm) and ignore `shape_gap`.
   - A cloth falling 1 m/s moves 17 mm per frame, so the soft band misses the first contact frame.
   - With `soft_contact_gap = 0.1 m`, O matches B on table_edge: 0 mm, the cloth stays on the table, and colors drop from 146 to 49. On drape_sphere O reaches 3.6 mm instead of 29 to 50.
   - The table slide-off was the same defect: particles caught 26 mm deep inside the box were pushed out sideways.
4. **Detection frequency dominates self-collision quality.**
   - Every detector leaves 190 to 260 intersecting pairs in self_fold.
   - Colliding every substep at the same substep dt leaves 8, a 32x reduction.
   - No detector choice comes close to that.
   - At 20 m/s every mode tunnels: the ball moves 33 cm per frame, and soft contacts have no velocity-based speculative extension.
5. **Today's full-surface records are redundant as PhoenX rows.**
   - O emits a vertex, an edge, and a face record for one flat patch: 500 rows where A needs 55 on table_edge.
   - Each record is its own pseudo shape pair, so it becomes its own column and adds 2 or 3 particle nodes to the coloring: 49 colors versus 28 with the 0.1 m band, and 146 when particles were trapped in the box.
   - F's pruning keeps the rod catch with 7x fewer rows and 4.7x fewer colors on table_edge, and 34 % fewer rows on drape_sphere.
   - It did not fix the table slide-off, so that defect is not caused by redundancy.
6. **Contact columns were silently capped.** With two or more rigid shapes, the column estimate is `max(1000, shape_pairs)`, but every deformable contact needs its own column. Sandwich had 3,596 contacts and 1,000 columns in every mode, so contacts were dropped. This is fixed on this branch (below).
7. **Collision detection is not the cost.** The collision graph takes 0.7 to 9 ms in every mode; frame cost follows the color count (see Performance).

### Performance

drape_sphere, 0.1 m soft band, exclusive GPU, CUDA graph, best of 5 x 10 replays.

| Res (particles) | Metric | O | A | F | H |
| --- | --- | --- | --- | --- | --- |
| 32 (1,089) | rows / colors | 5,746 / 43 | 952 / 29 | 2,287 / 41 | 1,933 / 54 |
| | collide / frame [ms] | 0.9 / 104 | 0.8 / 50 | 0.9 / 99 | 3.1 / 91 |
| 64 (4,225) | rows / colors | 22,406 / 44 | 3,833 / 29 | 9,244 / 43 | 7,797 / 52 |
| | collide / frame [ms] | 2.1 / 103 | 2.1 / 52 | 2.1 / 105 | 9.1 / 91 |

- At these sizes the frame cost follows the color count, not rows or collision time. Each color is a launch-bound sweep.
- Collision is 1 to 3 % of the frame in O, A, and F. H's narrow phase scales 3x worse (3.1 to 9.1 ms for 4x the triangles).
- Pruning (F) cuts rows 2.4x but not colors, so it buys little time here.
- Memory: O and F 51 MB, H 68 MB, B 61 MB at 16x16. For B and H the virtual-shape suffix and rigid contact buffers dominate.

## Recommendation

**Keep today's architecture (O): Newton's soft-contact pipeline for deformable-vs-rigid and VBD's triangle-mesh detector for self-contact. Do not move deformables into the shape pipeline (B or H), and do not fall back to per-particle contact (A).** It is the only candidate that is general (cloth and tets, primitives and meshes), stays bounded in rows, and has no silent miss on thin features. The measured weaknesses lie elsewhere, in this order of impact:

| Priority | Change | Evidence | Cost |
| --- | --- | --- | --- |
| 1 | **Fix contact-column sizing for deformables** (done) | sandwich dropped contacts above 1,000 columns | 4 lines, regression test |
| 2 | **Detect deformables within the rigid shapes' authored band** (done for the pipeline `SolverPhoenX` creates) | table_edge 26 mm to 0 mm; drape_sphere 29-50 mm to 3.6 mm | 5 lines, regression test |
| 3 | **Refresh deformable contacts every substep** (or every k substeps) instead of once per frame | self_fold 257 to 8 intersections | CUDA-graph-safe re-detection inside `step`; collide time is 1 to 5 ms, small next to the solve |
| 4 | **Prune redundant full-surface records** before ingest (mode F rule) | with the 0.1 m band: rows 2.4x lower on drape_sphere and 3.8x on table_edge; rod still caught; colors and frame time barely change | one keep-flag kernel, scan, and an offset in `pack_soft_contact_suffix_kernel`; deterministic |
| 5 | Velocity-based speculative extension for soft contacts | projectile tunnels at 20 m/s in every mode | `CollisionPipeline._generate_soft_contacts`, shared with VBD |
| 6 | Optional DAT-style displacement truncation for self-contact | not measured | the VBD kernels exist |

Trade-offs:
- Change 2 widens the band from 15 mm to the rigid gap (0.1 m by default). Rows grow (drape_sphere 580 to 1,412), but colors barely change (41 to 42). The rows are speculative and act only when closing, so accuracy does not suffer. Change 4 recovers the rows.
- Per-substep detection multiplies collision cost by the substep count; the measured collide time keeps it small.
- Pruning (4) uses a geometric rule: keep an edge or face record when its distance is below the barycentric interpolation of its corners' vertex distances.
- No new user parameters are needed for any of these.

### Implementation sketch for 3 to 5

1. **Substep refresh.**
   - In `PhoenXWorld.step`, before each substep's ingest (or every *k*th), run the bound pipeline's soft and self passes on `particles.position`: `_generate_soft_contacts` and `_detect_soft_self_contact`.
   - Repack with `_normalize_official_contacts` and re-ingest. Contact matching keeps warm starts across refreshes.
   - The rigid narrow phase stays per frame. Rigid-only scenes skip the branch, so they stay bitwise identical.
2. **Speculative band.** In `_generate_soft_contacts`, add `|v_rel| * dt` capped by `speculative_contact_gap_max`, matching rigid pairs. A per-shape `max(soft_contact_gap, shape_gap[s])` would generalize change 2 to user-built pipelines, but it also changes VBD.
3. **Pruning,** in `official_contacts.py`:
   - (a) Per particle, the minimum normal distance over its vertex records (`atomic_min`, order-independent).
   - (b) Per edge or face record, `keep = d < sum(b_i * dmin_i)`; a corner without a vertex record counts as infinitely far.
   - (c) `wp.utils.array_scan` of the keep flags.
   - (d) Pack at the scanned offset.

   The scratch prototype is `modes.py::install_prune`.

## Changes on this branch

Both `solver.py` changes touch only models with cloth or soft bodies, so rigid-only scenes keep their exact sizing and pipeline.

- **Column sizing:** contact columns reserve one column per soft and self contact on top of the rigid shape-pair estimate.
- **Detection band:** the pipeline `SolverPhoenX` creates for deformables sets `soft_contact_gap = max(0.01, max(shape_gap))`. User-supplied pipelines keep their own settings.
- **Tests,** in `tests/test_official_deformable_contacts.py`:
  - `test_every_deformable_contact_gets_a_column`: without the fix, columns stop at 1,000 of 6,273 contacts.
  - `test_cloth_dropped_on_table_edge_rests_outside_box`: without the band change, a particle reaches 16 mm into the box.
  - `test_coarse_cloth_hangs_on_rod_between_vertices`: guards full-surface coverage. Per-particle contacts drop the cloth to z = 0.005 m; today's path keeps it above the rod.

## Open questions

- In the rod test a cloth edge rose 0.21 m above its drop height within 0.75 s, which suggests energy gain at the fold.
- The drape_sphere peak penetration varied from 29 to 50 mm between identical O runs; contact matching appears nondeterministic in deformable scenes.
