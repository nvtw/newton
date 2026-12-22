# NablaPO in PhoenX

This is an independent Warp implementation of the algorithm in
[Lu et al.](https://arxiv.org/abs/2611.39503). By default it uses a learned model for
gradients. PhoenX supplies every forward transition. A residual MLP fits the
change in observation and the immediate reward from the current window.
The reverse pass evaluates that model along the recorded trajectories.
These derivatives approximate the physics and reward derivatives. No
NablaEngine installation, third-party model weights or motion data are required.

## Train Ant

Run from the repository root in a CUDA-enabled Newton environment.

```python
import warp as wp

import newton.rl as rl

env = rl.EnvAntPhoenX(
    rl.ConfigEnvAntPhoenX(world_count=1024, sim_substeps=2, joint_mode="reduced"),
    device="cuda:0",
)
config = rl.ConfigNablaPO(
    horizon=4,
    steps=4,
    actor_lr=0.0003,
    noise=0.2,
    observation_scale=(1.0,) + (0.5,) * 3 + (0.2,) * 3 + (1.0,) * 11 + (0.05,) * 8 + (1.0,) * 8,
)
trainer = rl.TrainerNablaPO(env, config=config)
graph = trainer.capture()
for _ in range(2000):
    wp.capture_launch(graph)
wp.synchronize_device(env.device)
actions = trainer.act(env.obs, averaged=True)
```

Capture runs one real warmup update. Each replay collects a fresh window,
fits the model, computes TD(lambda) targets, backpropagates through the
model and policy, and updates the actor, critic and moving average. Each
network takes `steps` Adam updates on batches sampled with replacement.
Keep the trainer and environment alive and use the same stream for replay.
Use `trainer.step()` for eager training. Read metrics such as
`trainer.rewards.numpy().mean()` outside capture. Inference returns reusable
storage. The next inference call may overwrite it.

## Opt in to analytical Ant gradients

Add `implicit_ant=True` to the configuration above. This requires the legacy
Ant task with reduced joints and nonzero observation scales. It skips model
creation and fitting. The trainer imports the adjoint kernels and allocates
the per-substep buffers only in this mode. The solver kernels are unchanged.

The backward model uses Newton's rigid contact kinematics, spatial Jacobian
and generalized mass matrix at each recorded substep. It solves a regularized
14 by 14 system for each world. The normal response uses a unit effective
mass penalty and 20% gap stabilization. Tangential stiffness decreases with
slip. These coefficients are heuristics. The contact set, normals, inertia,
Jacobians and slip coefficients are held fixed. The model includes implicit
joint damping and limits, clipped torque, semi-implicit integration and the
Ant reward. It ignores derivatives of velocity bias forces and approximates
orientation transport between observations. It does not differentiate the
actual finite PGS iteration sequence.

For central differences of one-step reward at zero torque (step 0.001),
the action gradient had less than 0.1% relative error at 0.9 m root height
and about 17% at the 0.7 m starting pose with ground contact (cosine 0.996).
At 0.45 m with deep penetration the relative error rose to about 70%.
These checks cover selected poses and do not establish long-window accuracy.

## Opt in to analytical G1 and ANYmal gradients

Use `implicit=True` with `joint_mode="reduced"`. This also works for
legacy Ant. The default environment joint mode for G1 and ANYmal is
`maximal_direct`, which has no analytical backward pass here.

```python
import warp as wp

import newton.rl as rl

env = rl.EnvG1PhoenX(
    rl.ConfigEnvG1PhoenX(world_count=256, joint_mode="reduced"),
    device="cuda:0",
)
trainer = rl.TrainerNablaPO(env, config=rl.ConfigNablaPO(implicit=True, horizon=4, steps=4))
graph = trainer.capture()
for _ in range(100):
    wp.capture_launch(graph)
wp.synchronize_device(env.device)
```

For ANYmal, replace the environment construction with

```python
env = rl.EnvAnymalPhoenX(
    rl.ConfigEnvAnymalPhoenX(world_count=256, joint_mode="reduced", reward_mode="dense_command"),
    device="cuda:0",
)
```

G1 uses `explicit_torque` and `nanog1_dense`. Both `nanog1` and
`isaaclab_flat` observations work. The actor outputs only the configured
controlled joints (12 by default). The 35-DOF solve includes all 29 joints.
ANYmal supports `dense_command` and `sparse_target` with an 18-DOF solve.
For sparse targets the gradient comes from smooth shaping terms such as
target progress. Discrete success and termination have zero derivative.

Each substep records the mass matrix and two tangent matrices. For 256
worlds and four policy steps at three substeps, those buffers take about
43 MiB on G1. Ordinary stepping skips the recorder. All backward storage
and kernels are opt-in. The backward pass holds contact geometry and the
set of positive normal impulses fixed. It uses a 32 kg normal penalty and
slip-dependent tangential stiffness. It freezes orientation at the input
observation, passes projected gravity through as an identity, and drops
state components absent from the observation between policy steps.
It omits changes in bias forces, joint friction, observation clipping and
optional G1 foot timing, sliding and joint regularization terms. The
swing-foot height derivative uses the last substep's Jacobian.

Finite differences are used only in tests. For example, with a 0.01
action and a 0.002 central difference step, G1's one-step reward gradient
had about 2% relative error in flight and 9% at the nominal starting pose.
A weighted sum of observed leg velocities at that pose had about 50%
gradient error (cosine 0.89). With ANYmal lowered 10 cm into contact,
reward gradient error was about 11% for dense command tracking and
12% for sparse target tracking. Use these as local approximations, especially
near changes in contact. Run the checks with

```bash
uv run -m pytest newton/_src/solvers/phoenx/tests/test_legged_adjoint.py
```

## Adapting to another task

The environment must support graph capture, have stable device buffers,
and automatically reset finished worlds. A window must span an even number
of simulation substeps so that state buffers return to their starting order.
Host counters do not advance on replay. Use device counters for randomization.
The trainer treats every done flag, including time limits, as terminal.

Observation scales are specific to the legacy Ant layout above. Omit them
for unscaled inputs. The policy outputs a tanh mean with Gaussian exploration.
Both noise and the target displacement `delta` use the units passed to
`env.step`. Convert physical displacements to those units if an environment
scales actions. The implementation clips action gradients relative to the
live median before policy feedback and again across the full window, then
normalizes their pooled RMS. The regression target starts at the sampled
action. The actor moving average uses a fixed update weight of 0.05.

## Compare time to return

```bash
uv run -m newton._src.solvers.phoenx.benchmarks.bench_ant_nablapo --methods ppo nablapo implicit
```

All three configurations train on 1,024 worlds using two 128-unit hidden layers.
For each 16-step PPO rollout the benchmark runs four 4-step NablaPO windows.
It warms up each method on 16,384 transitions, then times 8,192,000 additional
transitions with device synchronization at each measurement. Evaluation and
compilation are excluded. Every 409,600 transitions the benchmark evaluates
deterministic PPO and averaged NablaPO on 64 fixed noisy starts. It reports
the mean return up to termination or 200 steps, whichever comes first.
`first_hit` is the first sampled training time at or above the requested
return. A null value means the target has not been observed. This Ant
experiment cannot establish the published G1 motion-tracking speedup.

### Local results

RTX PRO 6000 Blackwell Workstation Edition, Warp 1.20.0, benchmark settings
above. No method reached the primary target of 250. The 150
milestone was selected after exploratory runs on other seeds. First hits
can be transient and are limited by evaluation frequency.

| Seed | Method | First return ≥150 (s) | Training (s) | Final return | Best return |
| --- | --- | ---: | ---: | ---: | ---: |
| 45 | PPO | 2.43 | 6.21 | 195.58 | 195.58 |
| 45 | NablaPO | 1.61 | 10.26 | 138.56 | 179.43 |
| 45 | Implicit Ant | 0.57 | 10.98 | 204.28 | 218.78 |
| 46 | PPO | 3.39 | 6.20 | 160.66 | 162.39 |
| 46 | NablaPO | 1.01 | 10.41 | 162.82 | 178.58 |
| 46 | Implicit Ant | 1.73 | 11.19 | 195.89 | 221.06 |
| 47 | PPO | 2.18 | 6.31 | 126.71 | 177.35 |
| 47 | NablaPO | 5.82 | 10.58 | 147.07 | 151.43 |
| 47 | Implicit Ant | 1.14 | 11.22 | 197.08 | 226.10 |

On the bottling-plant branch after merging main at `dd1489e4a`, the
implicit method reached 150 sooner than PPO on all three seeds. The
median first hit was 1.14 s versus 2.43 s. At a fixed sample count PPO
was faster (6.21 s versus 11.19 s). Other collision tests were compiling
during this run. Return includes a healthy bonus of 1 per step. A score
near 200 can come from remaining upright with little forward progress.

With recording disabled, a separate check compared captured Ant steps
against the same step with the two Python recorder checks removed. Across
14 alternating pairs of 240 replays on 1,024 worlds, median times were
553.3 and 553.6 microseconds respectively. This measures the recorder's
overhead on graph replay only.
