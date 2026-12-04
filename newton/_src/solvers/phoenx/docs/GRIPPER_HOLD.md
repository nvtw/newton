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
| reduced | effort | point | sleeping | 16/16 | <= 0.18 mm | <= 0.74 mm | <= 2.5 mm |
| reduced | mimic | point | | 16/16 | <= 1.5 um, < 0.1 um fixed | < 1 um | 0 |
| maximal_pgs | effort | point | | 7/16 | payloads drop | up to 34 mm | runaway |
| maximal_pgs | mimic | point | | 15/16 | <= 0.28 mm | up to 34 mm | 0 |
| maximal_direct | effort | patch | before fixes | 15/16 | up to 57 mm, spins 3 rad | <= 2.1 mm | <= 23 mm |
| maximal_direct | effort | patch | after fixes | 16/16 | < 0.1 um, no spin | <= 0.37 mm | <= 150 mm |
| reduced | effort | patch | no torsion row | 15/16 | up to 54 mm, spins | <= 1.8 mm | <= 113 mm |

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
  spin bias. Reduced-coordinate patch contacts still lack it.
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
  `maximal_direct` (default) or mark the gripper joints.
- **Sleeping in reduced mode adds creep.** With sleeping enabled the reduced
  grips creep by up to 0.18 mm over 60 s and slip up to 0.74 mm while lifting;
  `maximal_direct` with sleeping matches the awake run exactly.
