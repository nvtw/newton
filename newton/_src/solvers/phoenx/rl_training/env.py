# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Protocol

import warp as wp

from newton._src.sim import JointType
from newton._src.solvers.phoenx.constraints.constraint_container import constraint_container_clear_reset_worlds
from newton._src.solvers.phoenx.constraints.constraint_joint import joint_constraint_clear_reset_worlds
from newton._src.solvers.phoenx.constraints.contact_container import contact_container_clear_reset_worlds

from .kernels import seed_counter_increment_kernel
from .ppo import BufferRollout, TrainerPPO


@wp.kernel(enable_backward=False)
def _clear_drive_history(
    dones: wp.array[float],
    error: wp.array[float],
    bound: wp.array[float],
    mass: wp.array[float],
    joint_u: wp.array[wp.spatial_vector],
):
    world, dof = wp.tid()
    if dones[world] > 0.5:
        i = world * (error.shape[0] // dones.shape[0]) + dof
        error[i] = 0.0
        bound[i] = 0.0
        mass[i] = 0.0
        joint_u[i] = wp.spatial_vector()


def clear_reduced_drive_history(solver, dones=None):
    """Forget the last effort-limit decision and inertia for reset robots.

    The dense factor stores a mass diagonal. The recursive factor uses
    the product of the motion subspace and joint U instead. Both start
    cold when an episode begins. Assumes identical robots in all worlds.
    """
    reduced = solver._reduced_articulation
    if reduced is None:
        return
    system = reduced.system
    history = (system.joint_drive_error, system.joint_drive_bound, system.joint_mass_diagonal, system.joint_u_matrix)
    if dones is None:
        for array in history:
            array.zero_()
    else:
        wp.launch(
            _clear_drive_history,
            dim=(dones.size, history[0].size // dones.size),
            inputs=[dones, *history],
            device=dones.device,
        )


@wp.kernel(enable_backward=False)
def _reset_direct_rows(
    done: wp.array[float],
    joint_world: wp.array[int],
    joint_type: wp.array[int],
    joint_dims: wp.array2d[int],
    q_start: wp.array[int],
    qd_start: wp.array[int],
    q: wp.array[float],
    row_joint: wp.array[int],
    row_dynamic: wp.array[bool],
    row_dof: wp.array[int],
    limit: wp.array[int],
    saturated: wp.array[bool],
    impulse: wp.array[float],
    previous: wp.array[float],
    revolutions: wp.array[int],
):
    row = wp.tid()
    joint = row_joint[row]
    world = joint_world[joint]
    if world < 0 or done[world] <= 0.5:
        return
    # The direct solver uses the previous impulse to decide whether an
    # active limit releases. Reset both before the next factorization.
    limit[row] = 0
    saturated[row] = False
    impulse[row] = 0.0
    previous[row] = 0.0
    revolutions[row] = 0
    if not row_dynamic[row]:
        return
    # Seed the angle tracker from the actual reset pose, including noise.
    offset = row_dof[row] - qd_start[joint]
    angular = joint_type[joint] == JointType.D6 and joint_dims[joint, 1] == 1 and offset >= joint_dims[joint, 0]
    if joint_type[joint] == JointType.REVOLUTE or angular:
        angle = q[q_start[joint] + offset]
        turns = wp.floor((angle + wp.pi) / (2.0 * wp.pi))
        previous[row] = angle - turns * (2.0 * wp.pi)
        revolutions[row] = int(turns)


def clear_constraint_history(env) -> None:
    """Clear joint and contact warm starts for the worlds flagged in env.dones."""
    world = env.solver.world
    direct = env.solver._direct_equality_system
    if direct is not None and direct.enabled:
        model = env.model
        wp.launch(
            _reset_direct_rows,
            dim=direct.row_joint.size,
            inputs=[
                env.dones,
                model.joint_world,
                model.joint_type,
                model.joint_dof_dim,
                model.joint_q_start,
                model.joint_qd_start,
                env.state_0.joint_q,
                direct.row_joint,
                direct.row_dynamic,
                direct.row_dof,
            ],
            outputs=[
                direct.row_limit_state,
                direct.drive_saturated,
                direct.accumulated_impulse,
                direct.previous_coordinate,
                direct.coordinate_revolutions,
            ],
            device=env.device,
        )
    joint_constraint_clear_reset_worlds(
        world.constraints,
        world.bodies,
        world.num_joints,
        env.dones,
        device=env.device,
    )
    constraint_container_clear_reset_worlds(
        world.constraints,
        world._contact_offset,
        world.num_bodies,
        world.bodies.world_id,
        getattr(world, "_particle_world_id", None),
        env.dones,
        device=env.device,
    )
    shape_world = getattr(env.model, "shape_world", None)
    cid_of_contact_cur = getattr(world, "_cid_of_contact_cur", None)
    cid_of_contact_prev = getattr(world, "_cid_of_contact_prev", None)
    if shape_world is None or cid_of_contact_cur is None or cid_of_contact_prev is None:
        return
    contact_container_clear_reset_worlds(
        world._contact_container,
        cid_of_contact_cur,
        cid_of_contact_prev,
        env.contacts,
        shape_world,
        env.dones,
        device=env.device,
    )


def reset_maximal_history(env, *, all_worlds: bool = False) -> None:
    """Discard maximal solver history before the next episode starts."""
    if env.solver._reduced_articulation is not None:
        return
    if all_worlds:
        env.dones.fill_(1.0)
    clear_constraint_history(env)
    if all_worlds:
        env.dones.zero_()


class EnvRL(Protocol):
    """Common vectorized environment interface for PhoenX RL trainers."""

    world_count: int
    obs_dim: int
    action_dim: int
    device: wp.context.Device
    obs: wp.array

    def observe(self) -> wp.array:
        """Return the current batched observation array."""

    def step(self, actions: wp.array) -> tuple[wp.array, wp.array, wp.array]:
        """Advance the environment with batched actions."""


class EnvPPO(EnvRL, Protocol):
    """Vectorized environment interface needed by PPO rollout collection."""

    step_successes: wp.array


@wp.kernel
def rollout_store_pre_step_kernel(
    step: wp.int32,
    num_envs: wp.int32,
    obs_dim: wp.int32,
    action_dim: wp.int32,
    obs_src: wp.array2d[wp.float32],
    actions_src: wp.array2d[wp.float32],
    log_probs_src: wp.array[wp.float32],
    values_src: wp.array2d[wp.float32],
    value_col: wp.int32,
    obs_dst: wp.array2d[wp.float32],
    actions_dst: wp.array2d[wp.float32],
    log_probs_dst: wp.array[wp.float32],
    values_dst: wp.array[wp.float32],
):
    env, col = wp.tid()
    row = step * num_envs + env
    if col < obs_dim:
        obs_dst[row, col] = obs_src[env, col]
    if col < action_dim:
        actions_dst[row, col] = actions_src[env, col]
    if col == 0:
        log_probs_dst[row] = log_probs_src[env]
        values_dst[row] = values_src[env, value_col]


@wp.kernel
def rollout_store_puffer_step_kernel(
    step: wp.int32,
    num_envs: wp.int32,
    obs_dim: wp.int32,
    action_dim: wp.int32,
    obs_src: wp.array2d[wp.float32],
    actions_src: wp.array2d[wp.float32],
    log_probs_src: wp.array[wp.float32],
    values_src: wp.array2d[wp.float32],
    value_col: wp.int32,
    rewards_src: wp.array[wp.float32],
    dones_src: wp.array[wp.float32],
    successes_src: wp.array[wp.float32],
    obs_dst: wp.array2d[wp.float32],
    actions_dst: wp.array2d[wp.float32],
    log_probs_dst: wp.array[wp.float32],
    values_dst: wp.array[wp.float32],
    rewards_dst: wp.array[wp.float32],
    dones_dst: wp.array[wp.float32],
    successes_dst: wp.array[wp.float32],
):
    env, col = wp.tid()
    row = step * num_envs + env
    if col < obs_dim:
        obs_dst[row, col] = obs_src[env, col]
    if col < action_dim:
        actions_dst[row, col] = actions_src[env, col]
    if col == 0:
        log_probs_dst[row] = log_probs_src[env]
        values_dst[row] = values_src[env, value_col]
        rewards_dst[row] = rewards_src[env]
        dones_dst[row] = dones_src[env]
        successes_dst[row] = successes_src[env]


@wp.kernel
def rollout_store_post_step_kernel(
    step: wp.int32,
    num_envs: wp.int32,
    rewards_src: wp.array[wp.float32],
    dones_src: wp.array[wp.float32],
    successes_src: wp.array[wp.float32],
    rewards_dst: wp.array[wp.float32],
    dones_dst: wp.array[wp.float32],
    successes_dst: wp.array[wp.float32],
):
    env = wp.tid()
    row = step * num_envs + env
    rewards_dst[row] = rewards_src[env]
    dones_dst[row] = dones_src[env]
    successes_dst[row] = successes_src[env]


@wp.kernel
def rollout_store_bootstrap_values_kernel(
    values_src: wp.array2d[wp.float32],
    value_col: wp.int32,
    num_steps: wp.int32,
    num_envs: wp.int32,
    values_dst: wp.array[wp.float32],
):
    env = wp.tid()
    values_dst[num_steps * num_envs + env] = values_src[env, value_col]


def capture_env_steps(
    env: EnvPPO,
    actions: wp.array,
    *,
    steps_per_graph: int = 1,
    warmup_steps: int = 1,
):
    """Capture repeated environment steps into one CUDA graph.

    Args:
        env: Vectorized environment implementing :class:`EnvPPO`.
        actions: Persistent action array read by each captured step.
        steps_per_graph: Number of policy steps recorded in the graph.
        warmup_steps: Eager policy steps run before capture to compile kernels
            and allocate lazy scratch buffers.

    Returns:
        Captured CUDA graph ready for :func:`wp.capture_launch`.
    """

    steps = int(steps_per_graph)
    warmup = int(warmup_steps)
    if steps <= 0:
        raise ValueError("steps_per_graph must be positive")
    if warmup < 0:
        raise ValueError("warmup_steps must be non-negative")
    if not env.device.is_cuda or not wp.is_mempool_enabled(env.device):
        raise RuntimeError("environment graph capture requires a CUDA device with Warp mempool enabled")

    for _ in range(warmup):
        env.step(actions)
    with wp.ScopedCapture(device=env.device) as capture:
        for _ in range(steps):
            env.step(actions)
    return capture.graph


def make_seed_counter(seed: int, *, device: wp.context.Devicelike = None) -> wp.array[wp.int32]:
    """Allocate a one-element device seed counter for graph replay."""

    return wp.array([int(seed) & 0x7FFFFFFF], dtype=wp.int32, device=device)


def advance_seed_counter(
    seed_counter: wp.array[wp.int32], delta: int = 1, *, device: wp.context.Devicelike = None
) -> None:
    """Advance a device seed counter in a graph-capturable kernel."""

    counter_device = wp.get_device(device) if device is not None else seed_counter.device
    wp.launch(seed_counter_increment_kernel, dim=1, inputs=[seed_counter, int(delta)], device=counter_device)


def collect_ppo_rollout(
    env: EnvPPO,
    trainer: TrainerPPO,
    buffer: BufferRollout,
    *,
    seed: int,
    reset_state_at_start: bool = True,
) -> None:
    """Collect one PPO rollout from any vectorized Warp environment.

    Args:
        env: Vectorized environment implementing :class:`EnvPPO`.
        trainer: PPO trainer used for action sampling and value estimates.
        buffer: Rollout buffer to fill.
        seed: Base stochastic action seed.
        reset_state_at_start: Whether to clear recurrent policy state before
            collecting this rollout chunk.
    """

    _collect_ppo_rollout_impl(
        env, trainer, buffer, seed=int(seed), seed_counter=None, reset_state_at_start=reset_state_at_start
    )


def collect_ppo_rollout_seed_counter(
    env: EnvPPO,
    trainer: TrainerPPO,
    buffer: BufferRollout,
    *,
    seed_counter: wp.array[wp.int32],
    reset_state_at_start: bool = True,
) -> None:
    """Collect one PPO rollout using a graph-replay-safe device seed counter."""

    _collect_ppo_rollout_impl(
        env, trainer, buffer, seed=0, seed_counter=seed_counter, reset_state_at_start=reset_state_at_start
    )
    advance_seed_counter(seed_counter, buffer.num_steps, device=env.device)


def _collect_ppo_rollout_impl(
    env: EnvPPO,
    trainer: TrainerPPO,
    buffer: BufferRollout,
    *,
    seed: int,
    seed_counter: wp.array[wp.int32] | None,
    reset_state_at_start: bool,
) -> None:
    policy_action_dim = int(getattr(env, "policy_action_dim", env.action_dim))
    if buffer.num_envs != env.world_count or buffer.obs_dim != env.obs_dim or buffer.action_dim != policy_action_dim:
        raise ValueError("PPO buffer dimensions do not match environment")

    if reset_state_at_start:
        trainer.reset_rollout_state()
    trainer.snapshot_rollout_state(buffer, use_state=not reset_state_at_start)
    obs = env.observe()
    max_cols = max(env.obs_dim, policy_action_dim, 1)
    value_col = trainer.value_column
    puffer_layout = bool(getattr(trainer.config, "puffer_vtrace_advantage", False))
    if puffer_layout and (not hasattr(env, "step_rewards") or not hasattr(env, "step_dones")):
        raise TypeError("Puffer V-trace rollout collection requires env.step_rewards and env.step_dones")
    for step in range(buffer.num_steps):
        policy_obs = trainer.prepare_observations(obs, update_stats=True)
        if seed_counter is None:
            actions, log_probs, values = trainer.act_reuse(
                policy_obs, seed=int(seed) + step, observations_prepared=True
            )
        else:
            actions, log_probs, values = trainer.act_reuse_seed_counter(
                policy_obs, seed_counter=seed_counter, seed_offset=step, observations_prepared=True
            )
        if puffer_layout:
            wp.launch(
                rollout_store_puffer_step_kernel,
                dim=(env.world_count, max_cols),
                inputs=[
                    step,
                    env.world_count,
                    env.obs_dim,
                    policy_action_dim,
                    policy_obs,
                    actions,
                    log_probs,
                    values,
                    value_col,
                    env.step_rewards,
                    env.step_dones,
                    env.step_successes,
                ],
                outputs=[
                    buffer.obs,
                    buffer.actions,
                    buffer.old_log_probs,
                    buffer.values,
                    buffer.rewards,
                    buffer.dones,
                    buffer.successes,
                ],
                device=env.device,
            )
        else:
            wp.launch(
                rollout_store_pre_step_kernel,
                dim=(env.world_count, max_cols),
                inputs=[
                    step,
                    env.world_count,
                    env.obs_dim,
                    policy_action_dim,
                    policy_obs,
                    actions,
                    log_probs,
                    values,
                    value_col,
                ],
                outputs=[buffer.obs, buffer.actions, buffer.old_log_probs, buffer.values],
                device=env.device,
            )
        next_obs, rewards, dones = env.step(actions)
        if not puffer_layout:
            wp.launch(
                rollout_store_post_step_kernel,
                dim=env.world_count,
                inputs=[step, env.world_count, rewards, dones, env.step_successes],
                outputs=[buffer.rewards, buffer.dones, buffer.successes],
                device=env.device,
            )
        trainer.reset_rollout_state(dones)
        obs = next_obs

    final_policy_obs = trainer.prepare_observations(obs)
    if reset_state_at_start:
        final_values = trainer.value_reuse(final_policy_obs, observations_prepared=True)
    else:
        final_values = trainer.bootstrap_value_reuse(final_policy_obs, observations_prepared=True)
    wp.launch(
        rollout_store_bootstrap_values_kernel,
        dim=env.world_count,
        inputs=[final_values, value_col, buffer.num_steps, env.world_count],
        outputs=[buffer.values],
        device=env.device,
    )
    buffer.compute_returns(
        gamma=trainer.config.gamma,
        gae_lambda=trainer.config.gae_lambda,
        reward_clip=trainer.config.reward_clip,
    )
