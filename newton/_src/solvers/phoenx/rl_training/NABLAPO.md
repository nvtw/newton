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

When comparing against Algorithm 1, account for the task differences.
PhoenX continues from the last on-policy state between windows. The
motion-tracking recipe samples start states from an asynchronous replay
buffer and schedules the actor moving average. PhoenX averages squared
regression errors over both samples and output coordinates, so the
actor loss has a factor of `1 / action_dim` relative to the sum over
coordinates in line 22. These differences matter for reproducing timing
and learning curves.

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

## Compare G1 and ANYmal locomotion

Run these commands from the repository root. The first screens horizons
on seed 42. The second repeats the selected horizon with fresh seeds.
The third checks action gradients separately from timed training.

```bash
uv run -m newton._src.solvers.phoenx.benchmarks.bench_legged_nablapo
uv run -m newton._src.solvers.phoenx.benchmarks.bench_legged_nablapo --horizons 16 --seeds 45 46 47 --updates 256 --interval 32
uv run -m newton._src.solvers.phoenx.benchmarks.bench_legged_nablapo --horizons 16 --seeds 45 46 47 --methods learned implicit --probe
```

The tasks use reduced joints, 12 policy actions, a fixed 0.8 m/s forward
command, a 250-step episode limit and each robot's native substeps.
G1 uses `nanog1_dense` and ANYmal uses `dense_command`. All methods use
two 128-unit ELU hidden layers, the same observation scales per robot,
an actor learning rate of 0.0003 and initial exploration standard
deviation of 0.2. PPO can learn its exploration scale. PPO uses a
16-step rollout and a replay ratio of four. Each NablaPO window takes
four optimizer steps, so shorter horizons increase updates per sample.
This comparison measures the combined effect of the horizon and update
schedule.

The benchmark uses 1,024 worlds. It excludes compilation, 16,384 warmup
transitions and evaluation from the training clock. G1 horizon one captures
two consecutive updates to restore the simulation buffer order. Every
evaluation starts from 32 fixed joint perturbations. The deterministic
policy (moving average for NablaPO) runs for up to 128 steps. The walking
target requires at least 80% survival, mean forward speed of at least
0.4 m/s and mean absolute lateral drift of at most 0.3 m/s. Speed and drift
use net displacement through the last step before termination divided by
the full 2.56 seconds. A fall can produce positive displacement.

The horizon screen, timing results and gradient checks below predate the
episode reset fixes. See the paired checks at the end for updated results.

### Horizon screen

Mean return over four evaluations spaced 262,144 samples apart.
Higher is better within each task. These are local measurements on
an RTX PRO 6000 Blackwell with Warp 1.20.0.

| Robot and gradient model | 1 | 2 | 4 | 8 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1 learned | 1.74 | 3.87 | 2.41 | 3.74 | 4.98 |
| G1 implicit | 1.98 | 3.01 | 3.37 | 4.51 | 8.71 |
| ANYmal learned | -7.14 | 11.32 | -33.23 | -15.88 | 24.81 |
| ANYmal implicit | -23.32 | -59.90 | -4.39 | 21.61 | 29.20 |

No configuration passed the walking target during the screen. The
16-step horizon had the highest mean return in all four rows. PPO's
16-step means were 10.73 on G1 and 44.03 on ANYmal.

### Fresh seeds

The table gives medians across seeds 45, 46 and 47 after 4,194,304
timed transitions. Pass counts include any of eight evaluations spaced
524,288 samples apart. Median speed covers all starts, including falls.

| Robot | Method | Seconds | Return | Survival | Forward m/s | Seeds passing |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| G1 | PPO | 4.81 | 15.73 | 100% | −0.002 | 0/3 |
| G1 | Learned | 4.31 | 0.28 | 0% | 0.121 | 0/3 |
| G1 | Implicit | 13.23 | 2.36 | 0% | 0.151 | 0/3 |
| ANYmal | PPO | 11.49 | 113.77 | 100% | 0.581 | 2/3 |
| ANYmal | Learned | 11.01 | 24.26 | 100% | 0.029 | 0/3 |
| ANYmal | Implicit | 16.08 | 24.05 | 97% | 0.066 | 0/3 |

ANYmal PPO first passed at 3,670,016 samples (10.66 s) on seed 46
and 4,194,304 (11.49 s) on seed 47. Seed 45 never passed. G1 PPO
learned to stand still. The measured runs provide no evidence for a
NablaPO time-to-walk speedup. This small-budget command-tracking
experiment does not reproduce the published motion-tracking task or
the longer PhoenX G1 training recipe.

Training sampled the raw action derivative at the start of the latest
window at each evaluation. Across post-warmup checks the largest
absolute component for learned versus implicit NablaPO reached 404.5
versus 0.55 on G1 and 45.7 versus 8.62 on ANYmal. These are pre-clipping
samples from different policies, not estimates of gradient accuracy.

### Gradient checks

For each seed and robot, the probe trains a fresh policy for 1,048,576
timed transitions, then collects a noisy 40-step rollout. Each frame has
a nominal world and 24 replicas perturbed along the 12 action axes by
±0.002. The probe measures the derivative of summed rewards, holding
later actions fixed. It skips windows with termination or mismatched
initial observations. This checks the open-loop derivative before
clipping, independently of the critic and policy feedback. Central
differences only run in this diagnostic.

Median cosine similarity to central differences across overlapping
windows from the three seeds. Each pair of rows with a learned policy
uses identical trajectories. A value of one means the gradient
directions agree. The 16-step column is a local sensitivity check.
Contact switches can make the numerical reference unstable.

| Task | Policy | Derivative | 1 step | 4 steps | 16 steps |
| --- | --- | --- | ---: | ---: | ---: |
| G1 | learned | learned | 0.27 | 0.08 | -0.02 |
| G1 | learned | implicit | 0.98 | 0.92 | 0.86 |
| G1 | implicit | implicit | 0.98 | 0.93 | 0.87 |
| ANYmal | learned | learned | 0.32 | 0.12 | -0.08 |
| ANYmal | learned | implicit | 0.96 | 0.81 | 0.21 |
| ANYmal | implicit | implicit | 0.98 | 0.88 | 0.30 |

The next table pools the one-step implicit estimates across both policy
types. Parentheses show frame counts. Touchdown and liftoff indicate
changes in the set of links carrying positive normal impulse. Slip means
a loaded contact has tangential speed above 0.1 m/s. Labels may overlap.

| Robot | Touchdown | Liftoff | Slip |
| --- | ---: | ---: | ---: |
| G1 | 0.99 (7) | 0.99 (8) | 0.98 (38) |
| ANYmal | 0.95 (47) | 0.97 (29) | 0.95 (143) |

## Isolate training stages

Run these checks from the repository root on CUDA.

```bash
uv run -m pytest -q newton/_src/solvers/phoenx/tests/test_{nablapo,legged_adjoint,ant_rl_training,anymal_rl_training,g1_rl_training}.py
uv run -m newton._src.solvers.phoenx.benchmarks.bench_nablapo_update
uv run -m newton._src.solvers.phoenx.benchmarks.bench_legged_nablapo --robots g1 --methods reward_only --horizons 16 --seeds 45 46 47 --updates 256 --interval 32
```

A toy environment separates the trainer from the solver. The tests
propagate NumPy Jacobians forward through the residual model to check
the GPU reverse pass with and without policy feedback and terminal
critic gradients. The reference follows measured trajectories and
cuts the state derivative at each reset. Separate tests check observation
scaling, exploration, transition alignment, TD(lambda), both clipping
stages, target RMS, sampling, two Adam steps for each network, the
moving average and replay. A linear reward checks the update sign.

On G1 and ANYmal, repeating a rollout used to change rewards despite
identical initial observations and first actions. Reset now invalidates
previous contact matches. Reduced position drives also forget the previous
effort bound, position error and inertia used to decide saturation.
The tests compare eager and captured trajectories and check that
resetting alternating worlds preserves their neighbors. The implicit
gradients allow small floating-point differences because contact
contributions use atomic additions.

### One policy update

The paired benchmark uses 512 worlds, seeds 45–47 and the same network
and optimizer settings as the 16-step legged benchmark. It tests the
initial policy and a policy after 64 updates. Each trial starts at the
nominal pose. Branches share initial weights, Adam history, minibatch
indices and training samples. Before scoring a change, the benchmark
repeats both unmodified rollouts and checks their rewards. It also
checks the training actions. A mismatch aborts the run.

Each branch fits the raw actor once (four minibatches). The score is
the change in discounted simulator reward over 16 steps, excluding
terminal value. The benchmark reports the mean change with the original
noise (`same`) and a second fixed noise sequence (`held`). Positive
changes favor the updated actor. The table shows median held-out changes
across three seeds, in each task's reward units.

| Robot | Derivative | Prior updates | Full | No feedback | No bootstrap | Neither | Centered | Noise only |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | Implicit | 0 | 0.0005 | 0.0007 | 0.0013 | 0.0012 | 0.0026 | −0.0010 |
| G1 | Implicit | 64 | −0.0156 | −0.0034 | 0.0247 | 0.0157 | 0.0242 | −0.0011 |
| G1 | Learned | 0 | −0.0023 | −0.0022 | −0.0012 | −0.0014 | −0.0004 | −0.0010 |
| G1 | Learned | 64 | −0.0073 | −0.0075 | −0.0082 | −0.0086 | −0.0069 | −0.0008 |
| ANYmal | Implicit | 0 | 0.8565 | 0.8625 | 0.8538 | 0.8584 | 0.9099 | 0.1202 |
| ANYmal | Implicit | 64 | 0.1842 | 0.1972 | 0.1458 | 0.1704 | 0.1356 | −0.0171 |
| ANYmal | Learned | 0 | 0.1021 | 0.0686 | 0.0858 | 0.1638 | 0.0506 | 0.1202 |
| ANYmal | Learned | 64 | −0.1650 | −0.2005 | 0.0503 | 0.0157 | −0.0098 | −0.1029 |

No bootstrap removes the critic's terminal derivative. No feedback
removes the policy derivative from the state update. Centered starts
the no-bootstrap target at the policy mean instead of the sampled action
in Algorithm 1. Noise only fits sampled actions without a gradient
displacement and retains optimizer momentum.

All 24 full updates reduced regression loss. Held-out return improved
in 3/6 G1 implicit trials, 1/6 G1 learned trials, 6/6 ANYmal implicit
trials and 4/6 ANYmal learned trials. Removing the terminal derivative
improved G1 implicit to 6/6. A critic can trade short-term reward for
predicted future reward. These short trials alone cannot validate that
trade or establish a faster time to walking.

### Training with corrected resets

We repeated the 4,194,304-transition comparison on seeds 45–47 with
the reset fixes. The table reports medians at the final evaluation.
Pass counts cover all eight evaluations. These runs shared a GPU, so
their elapsed times should not be used to compare training speed.

| Robot | Method | Return | Survival | Forward m/s | Seeds passing |
| --- | --- | ---: | ---: | ---: | ---: |
| G1 | PPO | 15.83 | 100% | −0.004 | 0/3 |
| G1 | Learned | 0.97 | 0% | 0.178 | 0/3 |
| G1 | Implicit | 2.46 | 0% | 0.205 | 0/3 |
| G1 | Implicit without bootstrap | 6.04 | 0% | 0.295 | 0/3 |
| ANYmal | PPO | 70.68 | 100% | 0.256 | 1/3 |
| ANYmal | Learned | 11.92 | 100% | 0.013 | 0/3 |
| ANYmal | Implicit | 11.78 | 100% | 0.058 | 0/3 |

Only ANYmal PPO seed 47 passed, at the last evaluation. The G1
`reward_only` experiment keeps critic fitting and omits its terminal
gradient from the actor update. Its higher median return still came
with zero survival. A fall can contribute positive displacement.
The benchmark leaves the trainer defaults unchanged.

In a separate idle-GPU check, we compared ordinary stepping with
differentiation disabled before and after the reset fixes. A graph
reset 1,024 worlds and ran 12 zero-action steps. Each of 12 alternating
pairs timed 15 replays per version. Median microseconds per step,
including the amortized full reset, changed from 416.7 to 416.9 on
Ant, 534.5 to 535.1 on G1 and 734.4 to 728.6 on ANYmal. These
sub-percent differences apply only to this workload.

### Matched training time on ANYmal

A separate local experiment used 512 worlds on an RTX PRO 6000
Blackwell, with the same fixed command and 32 evaluation poses as
above. Each run warmed up for 8,192 transitions, then trained for
12 seconds of synchronized graph launches. We checked elapsed time
every four launches. Final times ranged from 12.00 to 12.12 seconds,
excluding setup, warmup and evaluation. We reversed the method order
on the second seed.

NablaPO used horizon 8 and PPO used horizon 16 with the legged
benchmark settings. Flash SAC used its own default networks and
internal normalization on unscaled observations, one update per
interaction, two interactions per graph, a replay capacity of 524,288,
a minimum of 8,192 and a batch size of 1,024. Each cell below reports
the final mean return, survival fraction and forward speed in m/s.

| Method | Seed 107 | Seed 291 |
| --- | ---: | ---: |
| PPO | 112.02 / 100% / 0.700 | 67.91 / 100% / 0.161 |
| Flash SAC | 40.47 / 100% / 0.060 | 47.19 / 100% / 0.005 |
| NablaPO learned | −54.27 / 0% / −0.002 | 37.36 / 100% / 0.050 |
| NablaPO implicit | 12.28 / 0% / 0.184 | −7.91 / 100% / 0.027 |

Only PPO on seed 107 passed the walking target, with 0.023 m/s
lateral drift. This short test found no NablaPO speedup on ANYmal.
The task, evaluation metric and training budget differ from the
paper's 16-task comparison.

The Flash SAC row predates the episode-boundary fixes to reward
normalization. We repeated only Flash SAC under the same protocol
after those fixes. Seed 107 reached a return of 49.01 and 0.096 m/s
after 12.003 seconds. Seed 291 reached 45.12 and 0.008 m/s after
12.036 seconds. Both runs had 100% survival and missed the walking
target. These runs used single-step replay, so they do not measure
the change to multi-step timeout discounts.

### Numerical checks

We compared one-step reward gradients against central differences
at action perturbations of 0.002 and 0.001. Each seed (107 and 291)
used 48 randomized poses and velocities per robot in each of two
height settings. Airborne median cosine similarities exceeded 0.999.
At the lower setting, the median relative errors across the four
seed and perturbation combinations ranged from 26% to 29% on Ant,
34% to 37% on G1 and 11% to 12% on ANYmal. These checks exercise
the frozen-contact approximation, including transitions where the
contact set can change under a perturbation.

In a separate stability run, each NablaPO variant trained for 2,000
captured updates after warmup with 128 ANYmal worlds, horizon 4 and
seed 107. At 100-update intervals we checked observations, actions,
rewards, gradients, targets, parameters and Adam moments for finite
values. All sampled checks passed. For the implicit trainer we also
solved the last recorded substep's tangent system for a random right
hand side in each world. The maximum relative residual across 2,688
solves was 0.0000072 or less. This measures the accuracy of the
linear solve within the approximation.
