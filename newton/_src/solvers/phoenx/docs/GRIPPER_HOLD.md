# Gripper Hold Accuracy

A payload pinched between two fingers by static friction alone must stay put
relative to the fingers however long it is held. This note records a campaign
that measured that drift in PhoenX and the defects it found. The regression
tests are in `tests/test_gripper_hold.py`.

## Scene

Each world holds one case: a 1 kg palm on a driven vertical prismatic lift joint
carries two 0.1 kg prismatic fingers (pads 20 x 60 x 50 mm) that squeeze an
80 mm payload with a known normal force `N` per finger. The fingers are driven by
equal and opposite efforts (`joint_f`), by stiff position targets, or by one
effort on a leader finger whose follower is a mimic joint. The fingers close on
the payload resting on the ground for 0.5 s, the palm lifts it 0.2 m along a
cosine profile in 1 s (peak acceleration about 1 m/s^2), and then holds it.
Payloads are a box, a cylinder, a sphere and a convex octagonal prism of
0.05, 0.5 or 2 kg; the grip margin is `s = 2 mu N / (m g)`.

The lift setpoint must be smooth. Stepping the target of a stiff lift drive
every other frame produces acceleration spikes of hundreds of m/s^2, and the
payload then slips for physical reasons.

## Results

60 s holds at 60 fps, 4 substeps, 8 iterations, one velocity iteration, 20
worlds per run (16 held cases with `s` of 3 or 1.2, four with `s = 0.6`). `Hold
creep` is the largest change of the payload height relative to its fingers over
the hold; `lift slip` is that change from the end of closing to the start of the
hold, which includes the soft contacts settling. `Rail drift` is the payload's
displacement along the finger axis relative to the palm, with the fingers.

| Joint mode | Fingers | Friction | Other | Held | Hold creep | Lift slip | Rail drift |
| --- | --- | --- | --- | --- | --- | --- | --- |
| maximal_direct | effort | point | | 16/16 | < 0.1 um | <= 0.37 mm | <= 76 mm |
| maximal_direct | effort | point | 8 substeps, 4 iterations | 16/16 | < 0.1 um | <= 0.36 mm | <= 96 mm |
| maximal_direct | effort | point | 2 substeps, 16 iterations | 16/16 | < 0.1 um | <= 0.22 mm | <= 89 mm |
| maximal_direct | effort | point | 120 fps | 16/16 | < 0.1 um | <= 0.40 mm | <= 38 mm |
| maximal_direct | effort | point | sleeping | 16/16 | < 0.1 um | <= 0.37 mm | <= 76 mm |
| maximal_direct | position | point | | 16/16 | < 0.1 um | <= 0.37 mm | 0 |
| maximal_direct | mimic | point | | 16/16 | < 0.1 um | <= 0.36 mm | 0 |
| reduced | effort | point | | 16/16 | < 0.1 um | < 1 um | <= 121 mm |
| reduced | effort | point | sleeping, before fix | 16/16 | <= 0.18 mm | <= 0.74 mm | <= 2.5 mm |
| reduced | effort | point | sleeping, after fix | 16/16 | < 0.1 um | < 1 um | <= 121 mm |
| reduced | mimic | point | | 16/16 | <= 1.5 um, < 0.1 um fixed | < 1 um | 0 |
| maximal_pgs | effort | point | | 7/16 | payloads drop | up to 34 mm | runaway |
| maximal_pgs | mimic | point | | 15/16 | <= 0.28 mm | up to 34 mm | 0 |
| maximal_direct | effort | patch | before fixes | 15/16 | up to 57 mm, spins 3 rad | <= 2.1 mm | <= 23 mm |
| maximal_direct | effort | patch | after fixes | 16/16 | < 0.1 um, no spin | <= 0.37 mm | <= 150 mm |
| reduced | effort | patch | before torsion row | 15/16 | up to 54 mm, spins | <= 1.8 mm | <= 113 mm |
| reduced | effort | patch | after torsion row | 16/16 | < 0.1 um, no spin | < 1 um | <= 106 mm |

Below the slip threshold (`s = 0.6`) no payload lifts. A firm grip loosened to
`s = 0.5` or `0.8` in the air slides down at `g (1 - s)` within 10%, and one
loosened to `s = 1.2` holds: the Coulomb cone and the kinetic limit are right.
No held case lost or gained contacts during the hold: matching kept every
friction anchor.

## Findings

- **No creep in the default configuration.** Friction anchors keep their
  material reference while a contact sticks, matching carries them across
  frames, and warm starting keeps the static impulse. A static grip shows no
  measurable creep in `maximal_direct` or `reduced` with point friction, at any
  tested substep, iteration or frame rate.
- **Soft coupling and loop rows reported a velocity the pose never had (fixed).**
  Mimic joints, MuJoCo joint equalities and reduced loop joints are soft rows.
  Their bias-free relax sweeps still applied the softness term `-c lambda`, so a
  loaded row ended every substep with a velocity proportional to its accumulated
  impulse that the next biased solve removed again: the poses did not move, but
  `body_qd` reported 1 to 9 mm/s for a held mimic grip and 2.8 mm/s for a loaded
  loop truss at rest. Relax sweeps now solve these rows rigidly, as Box2D v3 soft
  steps and PhoenX contact rows do.
- **Patch friction lost its warm start every frame (fixed).** The patch impulse
  was gathered through contact matches only when the contact buffer was reused
  without a new collision pass, and then through stale matches. With collision
  every frame each patch started cold, and held payloads crept by millimetres.
- **Patch friction had no torsional friction (fixed for maximal contacts).** A
  patch replaces its points' tangent rows by one central row, which cannot resist
  a relative spin about the patch normal: gripped payloads turned about the grip
  axis and slid, and a box spinning on the ground never stopped. Patch columns
  now add a torsion row bounded by `mu * sum(N_i |rho_i|)`, the moment the
  replaced point rows could carry, with its own warm start and an anchor-drift
  spin bias. Reduced-coordinate patch columns of two or more points add the
  same row as a generalized row after the page's tangent rows, in the tile and
  fused substep paths; a single point has no lever and no torsion row. The
  points carry the patch's torsion as forces about its centroid, so the warm
  start recovers it from the per-point impulses; each point keeps its twist
  `(t0 . v, t1 . v, |rho|)`, `v = n x rho`, from the gather, so the bound,
  bias, warm start and store need no centroid or lever per sweep.
- **What the reduced torsion row costs.** A first version, a third row for
  every column in a fused chunk shrunk from 10 to 8 points, cost the G1 patch
  benchmark (`bench_g1_shared_physics`, 4,096 worlds, reduced, patch) 24% of
  its throughput (177.5k to 135.6k physics steps/s). Shrinking the chunk was
  not the cost: with the old chunk size the fused kernels still took 30.6
  instead of 23.5 ms per step. It came from serial single-lane loops over the
  page's points (the torsion row gather, the row count and the patch warm
  start: about 2 ms), the torsion rows' sweep steps (about 1.3 ms), their
  formation and warm start (about 1 ms), and the products that made the
  torsion row see its column's tangent change in the same step (about 1.1
  ms). Registers (168) and occupancy (25%) did not change. Now the page's
  lanes gather the torsion rows, count them by ballot and warm-start the
  patches in parallel, the gather's tangent rows are compacted a lane per
  column, a column's torsion row is solved on its own lane beside its
  tangents (a Jacobi step between the tangent block and the torsion row,
  without the products), the column walk that sums the tangent bias also
  sums the twists, and a patch chunk takes points while their rows fit the
  32 lanes instead of 10 points: G1 pages of 32 points take 3 chunks instead
  of 4. G1 patch throughput drops 3.4%, from 177.5k to 171.4k physics
  steps/s (two interleaved pairs: 177.6k/177.5k before, 171.5k/171.4k
  after). Point friction scenes are unchanged (bitwise identical hashes).
- **Effort-driven fingers have an undamped mode.** With equal and opposite
  finger efforts nothing restores the grasp's position along the finger axis.
  The payload's release from the frictional ground gives it 0.3 to 2 mm/s along
  that axis, which it then keeps, with fingers and payload moving together (no
  slip). The kick vanishes with a frictionless ground. Position-driven or mimic
  fingers do not drift.
- **`maximal_pgs` cannot hold heavy payloads at 8 iterations.** A 2 kg payload
  on 0.1 kg fingers is a 20:1 mass ratio across the contact, and block
  Gauss-Seidel over the finger joints converges too slowly: during the lift the
  friction impulses stay inside the cone (`|lambda_t| / (mu lambda_n)` of 0.03 to
  0.99) yet the payload slips 27 mm, and in the hold the effort-driven rail mode
  runs away until the payload drops. 32 iterations remove the lift slip;
  16 substeps with 32 iterations also stop the runaway. Marking the lift and
  both finger joints in `direct_joint_mask` holds every payload at 8 iterations
  (lift slip <= 0.34 mm, no creep); marking only the lift joint does not. Use
  `maximal_direct` (default) or mark the gripper joints. This is a known limit
  of `maximal_pgs`, not changed automatically: no static property of the
  mechanism predicts the contact-induced mass ratio, and making small
  mechanisms exact by default would change what every `maximal_pgs` scene
  computes and costs.
- **A body held by a reduced articulation fell asleep in its grip (fixed).**
  Sleeping islands treated still reduced-articulation links as stationary
  supports, so the payload slept alone and froze. Its weight left the links,
  the palm drive moved the gripper 0.18 mm against it, and on waking its
  friction restarted cold: grips crept by up to 0.18 mm over 60 s. Links of an
  actuated reduced articulation (any DOF with drive gains or a target mode)
  now join the islands of the bodies they touch and keep them awake, since the
  articulation never sleeps. Links of passive trees stay supports, so a box
  resting against a still, unactuated tree still sleeps.
