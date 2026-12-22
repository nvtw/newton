# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Train the classic Ant locomotion task with PhoenX and Warp-only PPO.

This is an experimental validation target for the PhoenX RL stack. Ant is much
simpler than G1 but still exercises vectorized articulated contacts, direct
joint torques, PPO rollout/update code, and no-reset evaluation.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp

import newton
import newton.examples

from .env import (
    advance_seed_counter,
    collect_ppo_rollout,
    collect_ppo_rollout_seed_counter,
    make_seed_counter,
    reset_maximal_history,
)
from .flash_sac import ConfigFlashSAC
from .ppo import BufferRollout, ConfigPPO, TrainerPPO, load_ppo_checkpoint

logger = logging.getLogger(__name__)

ACTION_DIM_ANT = 8
OBS_DIM_ANT = 34
OBS_DIM_ANT_MRAKSHA = 36
_DEFAULT_ANT_Q = (0.0, 1.0, 0.0, -1.0, 0.0, -1.0, 0.0, 1.0)
_MRAKSHA_ANT_Q = (0.0, np.pi / 4.0, 0.0, -np.pi / 4.0, 0.0, -np.pi / 4.0, 0.0, np.pi / 4.0)


@wp.func
def _clip_float(x: wp.float32, lo: wp.float32, hi: wp.float32) -> wp.float32:
    return wp.min(wp.max(x, lo), hi)


@wp.func
def _quat_rotate_inverse_xyzw(qx: wp.float32, qy: wp.float32, qz: wp.float32, qw: wp.float32, v: wp.vec3) -> wp.vec3:
    q = wp.vec3(qx, qy, qz)
    a = v * (wp.float32(2.0) * qw * qw - wp.float32(1.0))
    b = wp.cross(q, v) * qw * wp.float32(2.0)
    c = q * (wp.dot(q, v) * wp.float32(2.0))
    return a - b + c


@wp.func
def _quat_rotate_xyzw(qx: wp.float32, qy: wp.float32, qz: wp.float32, qw: wp.float32, v: wp.vec3) -> wp.vec3:
    q = wp.vec3(qx, qy, qz)
    return v + wp.float32(2.0) * wp.cross(q, wp.cross(q, v) + qw * v)


@wp.kernel(enable_backward=False)
def ant_apply_actions_kernel(
    actions: wp.array2d[wp.float32],
    torque_limit: wp.float32,
    dof_stride: wp.int32,
    current_actions: wp.array2d[wp.float32],
    joint_f: wp.array[wp.float32],
):
    world, col = wp.tid()
    # Each actuator overwrites its own force. Only the free root needs clearing.
    if col < wp.int32(6):
        joint_f[world * dof_stride + col] = wp.float32(0.0)
    if col < ACTION_DIM_ANT:
        raw_action = actions[world, col]
        applied_action = _clip_float(raw_action, wp.float32(-1.0), wp.float32(1.0))
        current_actions[world, col] = raw_action
        joint_f[world * dof_stride + wp.int32(6) + col] = applied_action * torque_limit


@wp.kernel(enable_backward=False)
def ant_observe_reward_kernel(
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    current_actions: wp.array2d[wp.float32],
    previous_actions: wp.array2d[wp.float32],
    coord_stride: wp.int32,
    dof_stride: wp.int32,
    episode_steps: wp.array[wp.int32],
    max_episode_steps: wp.int32,
    min_height: wp.float32,
    max_height: wp.float32,
    min_upright_cos: wp.float32,
    max_abs_root_position: wp.float32,
    max_abs_root_linear_velocity: wp.float32,
    max_abs_root_angular_velocity: wp.float32,
    max_abs_joint_position: wp.float32,
    max_abs_joint_velocity: wp.float32,
    forward_reward_weight: wp.float32,
    healthy_reward: wp.float32,
    ctrl_cost_weight: wp.float32,
    action_rate_cost_weight: wp.float32,
    angular_cost_weight: wp.float32,
    vertical_cost_weight: wp.float32,
    termination_reward: wp.float32,
    target_velocity: wp.float32,
    obs: wp.array2d[wp.float32],
    rewards: wp.array[wp.float32],
    dones: wp.array[wp.float32],
    successes: wp.array[wp.float32],
    forward_velocities: wp.array[wp.float32],
):
    world, col = wp.tid()
    q_base = world * coord_stride
    qd_base = world * dof_stride

    qx = joint_q[q_base + wp.int32(3)]
    qy = joint_q[q_base + wp.int32(4)]
    qz = joint_q[q_base + wp.int32(5)]
    qw = joint_q[q_base + wp.int32(6)]
    lin_w = wp.vec3(joint_qd[qd_base], joint_qd[qd_base + wp.int32(1)], joint_qd[qd_base + wp.int32(2)])
    ang_w = wp.vec3(joint_qd[qd_base + wp.int32(3)], joint_qd[qd_base + wp.int32(4)], joint_qd[qd_base + wp.int32(5)])
    lin_b = _quat_rotate_inverse_xyzw(qx, qy, qz, qw, lin_w)
    ang_b = _quat_rotate_inverse_xyzw(qx, qy, qz, qw, ang_w)
    gravity_b = _quat_rotate_inverse_xyzw(qx, qy, qz, qw, wp.vec3(0.0, -1.0, 0.0))

    value = wp.float32(0.0)
    if col == wp.int32(0):
        value = joint_q[q_base + wp.int32(1)]
    elif col < wp.int32(4):
        value = lin_b[col - wp.int32(1)]
    elif col < wp.int32(7):
        value = ang_b[col - wp.int32(4)]
    elif col < wp.int32(10):
        value = gravity_b[col - wp.int32(7)]
    elif col < wp.int32(18):
        value = joint_q[q_base + wp.int32(7) + col - wp.int32(10)]
    elif col < wp.int32(26):
        value = joint_qd[qd_base + wp.int32(6) + col - wp.int32(18)]
    elif col < wp.int32(34):
        value = current_actions[world, col - wp.int32(26)]
    obs[world, col] = _clip_float(value, wp.float32(-100.0), wp.float32(100.0))

    if col == wp.int32(0):
        height = joint_q[q_base + wp.int32(1)]
        upright = _clip_float(-gravity_b[1], wp.float32(-1.0), wp.float32(1.0))
        bad_state = wp.int32(0)
        if not wp.isfinite(height):
            bad_state = wp.int32(1)
        if height < min_height or (max_height > wp.float32(0.0) and height > max_height) or upright < min_upright_cos:
            bad_state = wp.int32(1)
        for j in range(3):
            root_position = joint_q[q_base + j]
            root_linear_velocity = joint_qd[qd_base + j]
            root_angular_velocity = joint_qd[qd_base + wp.int32(3) + j]
            if (
                not wp.isfinite(root_position)
                or not wp.isfinite(root_linear_velocity)
                or not wp.isfinite(root_angular_velocity)
                or (max_abs_root_position > wp.float32(0.0) and wp.abs(root_position) > max_abs_root_position)
                or (
                    max_abs_root_linear_velocity > wp.float32(0.0)
                    and wp.abs(root_linear_velocity) > max_abs_root_linear_velocity
                )
                or (
                    max_abs_root_angular_velocity > wp.float32(0.0)
                    and wp.abs(root_angular_velocity) > max_abs_root_angular_velocity
                )
            ):
                bad_state = wp.int32(1)
        for j in range(ACTION_DIM_ANT):
            joint_position = joint_q[q_base + wp.int32(7) + j]
            joint_velocity = joint_qd[qd_base + wp.int32(6) + j]
            if (
                not wp.isfinite(joint_position)
                or not wp.isfinite(joint_velocity)
                or (max_abs_joint_position > wp.float32(0.0) and wp.abs(joint_position) > max_abs_joint_position)
                or (max_abs_joint_velocity > wp.float32(0.0) and wp.abs(joint_velocity) > max_abs_joint_velocity)
            ):
                bad_state = wp.int32(1)

        ctrl_cost = wp.float32(0.0)
        action_rate_cost = wp.float32(0.0)
        for j in range(ACTION_DIM_ANT):
            action = current_actions[world, j]
            delta = action - previous_actions[world, j]
            ctrl_cost = ctrl_cost + action * action
            action_rate_cost = action_rate_cost + delta * delta

        vertical_cost = lin_w[1] * lin_w[1]
        angular_cost = ang_b[0] * ang_b[0] + ang_b[2] * ang_b[2]
        forward_vel = lin_w[0]
        reward = (
            forward_reward_weight * forward_vel
            + healthy_reward
            - ctrl_cost_weight * ctrl_cost
            - action_rate_cost_weight * action_rate_cost
            - angular_cost_weight * angular_cost
            - vertical_cost_weight * vertical_cost
        )
        if not wp.isfinite(reward):
            bad_state = wp.int32(1)
        if bad_state != wp.int32(0):
            reward = termination_reward

        done = wp.float32(0.0)
        if bad_state != wp.int32(0):
            done = wp.float32(1.0)
        if max_episode_steps > wp.int32(0) and episode_steps[world] >= max_episode_steps:
            done = wp.float32(1.0)
        success = wp.float32(0.0)
        if bad_state == wp.int32(0) and forward_vel >= target_velocity:
            success = wp.float32(1.0)

        rewards[world] = reward
        dones[world] = done
        successes[world] = success
        forward_velocities[world] = forward_vel


@wp.kernel(enable_backward=False)
def ant_observe_reward_mraksha_kernel(
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    current_actions: wp.array2d[wp.float32],
    joint_limit_lower: wp.array[wp.float32],
    joint_limit_upper: wp.array[wp.float32],
    coord_stride: wp.int32,
    dof_stride: wp.int32,
    episode_steps: wp.array[wp.int32],
    max_episode_steps: wp.int32,
    min_height: wp.float32,
    max_abs_root_position: wp.float32,
    max_abs_root_linear_velocity: wp.float32,
    max_abs_root_angular_velocity: wp.float32,
    max_abs_joint_position: wp.float32,
    max_abs_joint_velocity: wp.float32,
    heading_weight: wp.float32,
    up_weight: wp.float32,
    energy_cost_scale: wp.float32,
    actions_cost_scale: wp.float32,
    alive_reward_scale: wp.float32,
    dof_velocity_scale: wp.float32,
    termination_reward: wp.float32,
    target_velocity: wp.float32,
    physics_dt: wp.float32,
    previous_root_x: wp.array[wp.float32],
    obs: wp.array2d[wp.float32],
    rewards: wp.array[wp.float32],
    dones: wp.array[wp.float32],
    successes: wp.array[wp.float32],
    forward_velocities: wp.array[wp.float32],
):
    world, col = wp.tid()
    q_base = world * coord_stride
    qd_base = world * dof_stride

    qx = joint_q[q_base + wp.int32(3)]
    qy = joint_q[q_base + wp.int32(4)]
    qz = joint_q[q_base + wp.int32(5)]
    qw = joint_q[q_base + wp.int32(6)]
    lin_w = wp.vec3(joint_qd[qd_base], joint_qd[qd_base + wp.int32(1)], joint_qd[qd_base + wp.int32(2)])
    ang_w = wp.vec3(
        joint_qd[qd_base + wp.int32(3)],
        joint_qd[qd_base + wp.int32(4)],
        joint_qd[qd_base + wp.int32(5)],
    )
    lin_b = _quat_rotate_inverse_xyzw(qx, qy, qz, qw, lin_w)
    ang_b = _quat_rotate_inverse_xyzw(qx, qy, qz, qw, ang_w)
    heading_w = _quat_rotate_xyzw(qx, qy, qz, qw, wp.vec3(1.0, 0.0, 0.0))
    up_w = _quat_rotate_xyzw(qx, qy, qz, qw, wp.vec3(0.0, 1.0, 0.0))
    yaw = wp.atan2(-heading_w[2], heading_w[0])
    roll = wp.atan2(up_w[2], up_w[1])
    up_proj = _clip_float(up_w[1], wp.float32(-1.0), wp.float32(1.0))
    heading_proj = _clip_float(heading_w[0], wp.float32(-1.0), wp.float32(1.0))

    value = wp.float32(0.0)
    if col == wp.int32(0):
        value = joint_q[q_base + wp.int32(1)]
    elif col < wp.int32(4):
        value = lin_b[col - wp.int32(1)]
    elif col < wp.int32(7):
        value = ang_b[col - wp.int32(4)]
    elif col == wp.int32(7):
        value = yaw
    elif col == wp.int32(8):
        value = roll
    elif col == wp.int32(9):
        value = -yaw
    elif col == wp.int32(10):
        value = up_proj
    elif col == wp.int32(11):
        value = heading_proj
    elif col < wp.int32(20):
        dof = qd_base + wp.int32(6) + col - wp.int32(12)
        q = joint_q[q_base + wp.int32(7) + col - wp.int32(12)]
        lo = joint_limit_lower[dof]
        hi = joint_limit_upper[dof]
        value = wp.float32(2.0) * (q - lo) / wp.max(hi - lo, wp.float32(1.0e-6)) - wp.float32(1.0)
    elif col < wp.int32(28):
        value = dof_velocity_scale * joint_qd[qd_base + wp.int32(6) + col - wp.int32(20)]
    elif col < wp.int32(36):
        value = current_actions[world, col - wp.int32(28)]
    obs[world, col] = _clip_float(value, wp.float32(-100.0), wp.float32(100.0))

    if col == wp.int32(0):
        height = joint_q[q_base + wp.int32(1)]
        bad_state = wp.int32(0)
        if not wp.isfinite(height) or height < min_height:
            bad_state = wp.int32(1)
        for j in range(3):
            root_position = joint_q[q_base + j]
            root_linear_velocity = joint_qd[qd_base + j]
            root_angular_velocity = joint_qd[qd_base + wp.int32(3) + j]
            if (
                not wp.isfinite(root_position)
                or not wp.isfinite(root_linear_velocity)
                or not wp.isfinite(root_angular_velocity)
                or (max_abs_root_position > wp.float32(0.0) and wp.abs(root_position) > max_abs_root_position)
                or (
                    max_abs_root_linear_velocity > wp.float32(0.0)
                    and wp.abs(root_linear_velocity) > max_abs_root_linear_velocity
                )
                or (
                    max_abs_root_angular_velocity > wp.float32(0.0)
                    and wp.abs(root_angular_velocity) > max_abs_root_angular_velocity
                )
            ):
                bad_state = wp.int32(1)

        actions_cost = wp.float32(0.0)
        electricity_cost = wp.float32(0.0)
        dof_at_limit_cost = wp.float32(0.0)
        for j in range(ACTION_DIM_ANT):
            dof = qd_base + wp.int32(6) + j
            q = joint_q[q_base + wp.int32(7) + j]
            qd = joint_qd[dof]
            scaled_q = wp.float32(2.0) * (q - joint_limit_lower[dof]) / wp.max(
                joint_limit_upper[dof] - joint_limit_lower[dof], wp.float32(1.0e-6)
            ) - wp.float32(1.0)
            action = current_actions[world, j]
            actions_cost = actions_cost + action * action
            electricity_cost = electricity_cost + wp.abs(action * qd * dof_velocity_scale)
            if scaled_q > wp.float32(0.98):
                dof_at_limit_cost = dof_at_limit_cost + wp.float32(1.0)
            if (
                not wp.isfinite(q)
                or not wp.isfinite(qd)
                or (max_abs_joint_position > wp.float32(0.0) and wp.abs(q) > max_abs_joint_position)
                or (max_abs_joint_velocity > wp.float32(0.0) and wp.abs(qd) > max_abs_joint_velocity)
            ):
                bad_state = wp.int32(1)

        heading_reward = heading_weight
        if heading_proj <= wp.float32(0.8):
            heading_reward = heading_weight * heading_proj / wp.float32(0.8)
        up_reward = wp.float32(0.0)
        if up_proj > wp.float32(0.93):
            up_reward = up_weight

        root_x = joint_q[q_base]
        progress_reward = (root_x - previous_root_x[world]) / physics_dt
        previous_root_x[world] = root_x
        reward = (
            progress_reward
            + alive_reward_scale
            + up_reward
            + heading_reward
            - actions_cost_scale * actions_cost
            - energy_cost_scale * electricity_cost
            - dof_at_limit_cost
        )
        if not wp.isfinite(reward):
            bad_state = wp.int32(1)
        if bad_state != wp.int32(0):
            reward = termination_reward

        done = wp.float32(0.0)
        if bad_state != wp.int32(0):
            done = wp.float32(1.0)
        if max_episode_steps > wp.int32(0) and episode_steps[world] >= max_episode_steps:
            done = wp.float32(1.0)
        forward_vel = lin_w[0]
        success = wp.float32(0.0)
        if bad_state == wp.int32(0) and forward_vel >= target_velocity and up_proj > wp.float32(0.8):
            success = wp.float32(1.0)

        rewards[world] = reward
        dones[world] = done
        successes[world] = success
        forward_velocities[world] = forward_vel


@wp.kernel(enable_backward=False)
def ant_increment_episode_steps_kernel(episode_steps: wp.array[wp.int32]):
    world = wp.tid()
    episode_steps[world] = episode_steps[world] + wp.int32(1)


@wp.kernel(enable_backward=False)
def ant_reset_done_worlds_kernel(
    dones: wp.array[wp.float32],
    default_joint_q: wp.array[wp.float32],
    default_joint_qd: wp.array[wp.float32],
    coord_stride: wp.int32,
    dof_stride: wp.int32,
    reset_seed: wp.array[wp.int32],
    joint_noise: wp.float32,
    velocity_noise: wp.float32,
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    previous_root_x: wp.array[wp.float32],
    episode_steps: wp.array[wp.int32],
    previous_actions: wp.array2d[wp.float32],
    current_actions: wp.array2d[wp.float32],
    reset_mask: wp.array[wp.bool],
):
    world, col = wp.tid()
    if col == 0:
        reset_mask[world] = dones[world] > wp.float32(0.5)
    if dones[world] <= wp.float32(0.5):
        return
    if col < coord_stride:
        idx = world * coord_stride + col
        value = default_joint_q[idx]
        if col >= wp.int32(7) and col < wp.int32(15):
            rng = wp.rand_init(reset_seed[0], world * wp.int32(97) + col)
            value = value + wp.randf(rng, -joint_noise, joint_noise)
        joint_q[idx] = value
    if col < dof_stride:
        idx = world * dof_stride + col
        value = default_joint_qd[idx]
        if col >= wp.int32(6):
            rng = wp.rand_init(reset_seed[0] + wp.int32(13), world * wp.int32(101) + col)
            value = value + wp.randf(rng, -velocity_noise, velocity_noise)
        joint_qd[idx] = value
    if col < ACTION_DIM_ANT:
        previous_actions[world, col] = wp.float32(0.0)
        current_actions[world, col] = wp.float32(0.0)
    if col == wp.int32(0):
        previous_root_x[world] = default_joint_q[world * coord_stride]
        episode_steps[world] = wp.int32(0)


@dataclass
class ConfigEnvAntPhoenX:
    """Experimental Ant locomotion environment backed by SolverPhoenX."""

    world_count: int = 2048
    frame_dt: float = 1.0 / 50.0
    sim_substeps: int = 4
    solver_iterations: int = 8
    velocity_iterations: int = 1
    joint_mode: str = "maximal_direct"
    torque_limit: float = 15.0
    max_episode_steps: int = 500
    min_height: float = 0.25
    max_height: float = 1.4
    min_upright_cos: float = 0.0
    max_abs_root_position: float = 100.0
    max_abs_root_linear_velocity: float = 50.0
    max_abs_root_angular_velocity: float = 100.0
    max_abs_joint_position: float = 20.0
    max_abs_joint_velocity: float = 200.0
    forward_reward_weight: float = 1.0
    healthy_reward: float = 1.0
    ctrl_cost_weight: float = 0.05
    action_rate_cost_weight: float = 0.002
    angular_cost_weight: float = 0.02
    vertical_cost_weight: float = 0.02
    termination_reward: float = -1.0
    target_velocity: float = 0.7
    joint_noise: float = 0.03
    velocity_noise: float = 0.05
    ground_friction: float = 1.5
    task_profile: str = "legacy"
    joint_damping: float | None = None
    joint_armature: float | None = None
    contact_gap: float | None = None
    heading_weight: float = 0.5
    up_weight: float = 0.1
    energy_cost_scale: float = 0.05
    actions_cost_scale: float = 0.005
    dof_velocity_scale: float = 0.2
    auto_reset: bool = True


def default_ant_flash_sac_config(**overrides: Any) -> ConfigFlashSAC:
    """Return the safe FlashSAC starting recipe for Ant."""

    values = {
        "buffer_max_length": 10_000_000,
        "buffer_min_length": 100_000,
        "sample_batch_size": 2048,
        "gamma": 0.99,
        "n_step": 3,
        "actor_lr": 3.0e-4,
        "critic_lr": 3.0e-4,
        "alpha_lr": 3.0e-4,
        "policy_frequency": 2,
        "tau": 0.01,
        "learning_rate_decay_steps": 100_000,
        "normalize_rewards": True,
        "use_amp": True,
    }
    values.update(overrides)
    return ConfigFlashSAC(**values)


class EnvAntPhoenX:
    """Vectorized Ant torque-control environment for PhoenX RL trainers."""

    obs_dim = OBS_DIM_ANT
    action_dim = ACTION_DIM_ANT
    policy_action_dim = ACTION_DIM_ANT

    def __init__(self, config: ConfigEnvAntPhoenX | None = None, *, device: wp.context.Devicelike = None):
        self.config = config or ConfigEnvAntPhoenX()
        self.device = wp.get_device(device)
        self.world_count = int(self.config.world_count)
        if self.world_count <= 0:
            raise ValueError("world_count must be positive")
        if int(self.config.sim_substeps) <= 0:
            raise ValueError("sim_substeps must be positive")
        if self.config.task_profile not in ("legacy", "mraksha"):
            raise ValueError("task_profile must be 'legacy' or 'mraksha'")
        self.obs_dim = OBS_DIM_ANT_MRAKSHA if self.config.task_profile == "mraksha" else OBS_DIM_ANT
        for name in (
            "max_abs_root_position",
            "max_abs_root_linear_velocity",
            "max_abs_root_angular_velocity",
            "max_abs_joint_position",
            "max_abs_joint_velocity",
        ):
            if float(getattr(self.config, name)) < 0.0:
                raise ValueError(f"{name} must be non-negative")

        self.model = self._build_model()
        self.coord_stride = int(self.model.joint_coord_count) // self.world_count
        self.dof_stride = int(self.model.joint_dof_count) // self.world_count
        if self.coord_stride != 15 or self.dof_stride != 14:
            raise ValueError(f"Expected Ant strides (15, 14), got ({self.coord_stride}, {self.dof_stride})")
        self.solver = newton.solvers.SolverPhoenX(
            self.model,
            substeps=1,
            solver_iterations=int(self.config.solver_iterations),
            velocity_iterations=int(self.config.velocity_iterations),
            joint_mode=str(self.config.joint_mode),
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.collision_pipeline = self.solver._collision_pipeline
        self.contacts = self.collision_pipeline.contacts()
        self.current_actions = wp.zeros((self.world_count, self.action_dim), dtype=wp.float32, device=self.device)
        self.previous_actions = wp.zeros((self.world_count, self.action_dim), dtype=wp.float32, device=self.device)
        self.episode_steps = wp.zeros(self.world_count, dtype=wp.int32, device=self.device)
        self.obs = wp.zeros((self.world_count, self.obs_dim), dtype=wp.float32, device=self.device)
        self.rewards = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self.dones = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self._reset_world_mask = wp.zeros(self.world_count + 1, dtype=wp.bool, device=self.device)
        self._reset_articulation_mask = self._reset_world_mask[: self.world_count]
        self.successes = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self.forward_velocities = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self.step_rewards = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self.step_dones = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self.step_successes = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self.step_forward_velocities = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self.previous_root_x = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self._reset_seed = make_seed_counter(0, device=self.device)
        self.sim_time = 0.0
        self.reset()

    def _build_model(self):
        ant_builder = newton.ModelBuilder(up_axis=newton.Axis.Y)
        ant_builder.default_shape_cfg.ke = 5.0e4
        ant_builder.default_shape_cfg.kd = 5.0e2
        ant_builder.default_shape_cfg.kf = 1.0e3
        ant_builder.default_shape_cfg.mu = float(self.config.ground_friction)
        ant_builder.add_mjcf(
            newton.examples.get_asset("nv_ant.xml"),
            up_axis="Y",
            parse_meshes=False,
            parse_visuals=False,
            ignore_names=("floor",),
            enable_self_collisions=False,
            parse_mujoco_options=False,
        )
        if self.config.task_profile == "mraksha":
            ant_builder.joint_q[:3] = [0.0, 0.5, 0.0]
            ant_builder.joint_q[7:15] = list(_MRAKSHA_ANT_Q)
        else:
            ant_builder.joint_q[:3] = [0.0, 0.70, 0.0]
            ant_builder.joint_q[7:15] = list(_DEFAULT_ANT_Q)
        for dof in range(6, 14):
            ant_builder.joint_target_mode[dof] = int(newton.JointTargetMode.EFFORT)
            ant_builder.joint_effort_limit[dof] = float(self.config.torque_limit)
            if self.config.joint_damping is not None:
                ant_builder.joint_damping[dof] = float(self.config.joint_damping)
            if self.config.joint_armature is not None:
                ant_builder.joint_armature[dof] = float(self.config.joint_armature)

        builder = newton.ModelBuilder(up_axis=newton.Axis.Y)
        builder.replicate(ant_builder, self.world_count)
        builder.default_shape_cfg.ke = 1.0e4
        builder.default_shape_cfg.kd = 1.0e2
        builder.default_shape_cfg.kf = 1.0e3
        builder.default_shape_cfg.mu = float(self.config.ground_friction)
        if self.config.contact_gap is not None:
            for shape in range(len(builder.shape_gap)):
                builder.shape_gap[shape] = float(self.config.contact_gap)
            builder.default_shape_cfg.gap = float(self.config.contact_gap)
        builder.add_ground_plane()
        model = builder.finalize(device=self.device)
        model.set_gravity((0.0, -9.81, 0.0))
        return model

    def observe(self) -> wp.array2d[wp.float32]:
        if self.config.task_profile == "mraksha":
            wp.launch(
                ant_observe_reward_mraksha_kernel,
                dim=(self.world_count, self.obs_dim),
                inputs=[
                    self.state_0.joint_q,
                    self.state_0.joint_qd,
                    self.current_actions,
                    self.model.joint_limit_lower,
                    self.model.joint_limit_upper,
                    self.coord_stride,
                    self.dof_stride,
                    self.episode_steps,
                    int(self.config.max_episode_steps),
                    float(self.config.min_height),
                    float(self.config.max_abs_root_position),
                    float(self.config.max_abs_root_linear_velocity),
                    float(self.config.max_abs_root_angular_velocity),
                    float(self.config.max_abs_joint_position),
                    float(self.config.max_abs_joint_velocity),
                    float(self.config.heading_weight),
                    float(self.config.up_weight),
                    float(self.config.energy_cost_scale),
                    float(self.config.actions_cost_scale),
                    float(self.config.healthy_reward),
                    float(self.config.dof_velocity_scale),
                    float(self.config.termination_reward),
                    float(self.config.target_velocity),
                    float(self.config.frame_dt) / float(self.config.sim_substeps),
                ],
                outputs=[
                    self.previous_root_x,
                    self.obs,
                    self.rewards,
                    self.dones,
                    self.successes,
                    self.forward_velocities,
                ],
                device=self.device,
            )
        else:
            wp.launch(
                ant_observe_reward_kernel,
                dim=(self.world_count, self.obs_dim),
                inputs=[
                    self.state_0.joint_q,
                    self.state_0.joint_qd,
                    self.current_actions,
                    self.previous_actions,
                    self.coord_stride,
                    self.dof_stride,
                    self.episode_steps,
                    int(self.config.max_episode_steps),
                    float(self.config.min_height),
                    float(self.config.max_height),
                    float(self.config.min_upright_cos),
                    float(self.config.max_abs_root_position),
                    float(self.config.max_abs_root_linear_velocity),
                    float(self.config.max_abs_root_angular_velocity),
                    float(self.config.max_abs_joint_position),
                    float(self.config.max_abs_joint_velocity),
                    float(self.config.forward_reward_weight),
                    float(self.config.healthy_reward),
                    float(self.config.ctrl_cost_weight),
                    float(self.config.action_rate_cost_weight),
                    float(self.config.angular_cost_weight),
                    float(self.config.vertical_cost_weight),
                    float(self.config.termination_reward),
                    float(self.config.target_velocity),
                ],
                outputs=[self.obs, self.rewards, self.dones, self.successes, self.forward_velocities],
                device=self.device,
            )
        return self.obs

    def reset(self) -> wp.array2d[wp.float32]:
        wp.copy(self.state_0.joint_q, self.model.joint_q)
        wp.copy(self.state_0.joint_qd, self.model.joint_qd)
        self.control.joint_f.zero_()
        self.current_actions.zero_()
        self.previous_actions.zero_()
        self.previous_root_x.zero_()
        reset_maximal_history(self, all_worlds=True)
        self.collision_pipeline.reset_contact_matching()
        self.episode_steps.zero_()
        self.dones.zero_()
        self.successes.zero_()
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.sim_time = 0.0
        return self.observe()

    def reset_done(self) -> None:
        max_cols = max(self.coord_stride, self.dof_stride, self.action_dim)
        advance_seed_counter(self._reset_seed, 1_000_003)
        wp.launch(
            ant_reset_done_worlds_kernel,
            dim=(self.world_count, max_cols),
            inputs=[
                self.dones,
                self.model.joint_q,
                self.model.joint_qd,
                self.coord_stride,
                self.dof_stride,
                self._reset_seed,
                float(self.config.joint_noise),
                float(self.config.velocity_noise),
            ],
            outputs=[
                self.state_0.joint_q,
                self.state_0.joint_qd,
                self.previous_root_x,
                self.episode_steps,
                self.previous_actions,
                self.current_actions,
                self._reset_world_mask,
            ],
            device=self.device,
        )
        reset_maximal_history(self)
        self.collision_pipeline.reset_contact_matching(self._reset_world_mask)
        newton.eval_fk(
            self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0, mask=self._reset_articulation_mask
        )

    def step(
        self, actions: wp.array2d[wp.float32], *, recorder=None, window_step: int = 0
    ) -> tuple[wp.array, wp.array, wp.array]:
        wp.launch(
            ant_apply_actions_kernel,
            dim=(self.world_count, self.action_dim),
            inputs=[actions, float(self.config.torque_limit), self.dof_stride],
            outputs=[self.current_actions, self.control.joint_f],
            device=self.device,
        )

        substeps = int(self.config.sim_substeps)
        sub_dt = float(self.config.frame_dt) / float(substeps)
        for substep in range(substeps):
            self.state_0.clear_forces()
            self.collision_pipeline.collide(self.state_0, self.contacts)
            if recorder is not None:
                recorder.record(window_step, substep)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                sub_dt,
                state_is_continuation=substep > 0,
                state_kinematics_valid=True,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0

        if recorder is not None:
            recorder.record(window_step, substeps)
        wp.launch(
            ant_increment_episode_steps_kernel, dim=self.world_count, outputs=[self.episode_steps], device=self.device
        )
        self.observe()
        wp.copy(self.step_rewards, self.rewards)
        wp.copy(self.step_dones, self.dones)
        wp.copy(self.step_successes, self.successes)
        wp.copy(self.step_forward_velocities, self.forward_velocities)
        wp.copy(self.previous_actions, self.current_actions)
        if self.config.auto_reset:
            self.reset_done()
            self.observe()
        self.sim_time += float(self.config.frame_dt)
        return self.obs, self.step_rewards, self.step_dones


@wp.kernel(enable_backward=False)
def ant_accumulate_evaluation_kernel(
    joint_q: wp.array[wp.float32],
    rewards: wp.array[wp.float32],
    dones: wp.array[wp.float32],
    successes: wp.array[wp.float32],
    forward_velocities: wp.array[wp.float32],
    coord_stride: wp.int32,
    alive: wp.array[wp.int32],
    survival_steps: wp.array[wp.int32],
    reward_sum: wp.array[wp.float32],
    done_sum: wp.array[wp.float32],
    success_sum: wp.array[wp.float32],
    forward_sum: wp.array[wp.float32],
    last_alive_x: wp.array[wp.float32],
):
    world = wp.tid()
    reward_sum[world] = reward_sum[world] + rewards[world]
    done_sum[world] = done_sum[world] + dones[world]
    if alive[world] == wp.int32(0):
        return
    success_sum[world] = success_sum[world] + successes[world]
    forward_sum[world] = forward_sum[world] + forward_velocities[world]
    last_alive_x[world] = joint_q[world * coord_stride]
    survival_steps[world] = survival_steps[world] + wp.int32(1)
    if dones[world] > wp.float32(0.5):
        alive[world] = wp.int32(0)


@dataclass(frozen=True)
class StatsEvaluateAntPPO:
    steps: int
    mean_reward: float
    mean_done: float
    fall_fraction: float
    mean_survival_steps: float
    mean_forward_velocity: float
    mean_displacement_x: float
    mean_success: float
    samples_per_second: float


def _format_checkpoint_path(path: str | None, iteration: int) -> str | None:
    if path is None:
        return None
    return str(path).format(iteration=int(iteration))


def _make_trainer(args: argparse.Namespace, env: EnvAntPhoenX) -> TrainerPPO:
    ppo_config = ConfigPPO(
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        clip_ratio=float(args.clip_ratio),
        entropy_coeff=float(args.entropy_coeff),
        value_loss_coeff=float(args.value_loss_coeff),
        value_clip_range=float(args.value_clip_range),
        actor_lr=float(args.learning_rate),
        critic_lr=float(args.learning_rate),
        adaptive_kl_target=float(args.desired_kl),
        train_epochs=int(args.train_epochs),
        minibatch_size=int(args.minibatch_size),
        replay_ratio=float(args.replay_ratio),
        normalize_advantages=True,
        reward_clip=float(args.reward_clip),
        max_grad_norm=float(args.max_grad_norm),
        manual_actor_backward=not bool(args.disable_manual_backward),
        manual_critic_backward=not bool(args.disable_manual_backward),
        manual_mlp_weight_grad_dtype=str(args.manual_mlp_weight_grad_dtype),
        manual_mlp_forward_dtype=str(args.manual_mlp_forward_dtype),
    )
    if args.resume_checkpoint is not None:
        trainer = load_ppo_checkpoint(args.resume_checkpoint, config=ppo_config, device=env.device)
        if trainer.obs_dim != env.obs_dim or trainer.action_dim != env.action_dim:
            raise ValueError("Checkpoint dimensions do not match Ant")
        return trainer
    return TrainerPPO(
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        hidden_layers=tuple(int(v) for v in args.hidden_layers),
        config=ppo_config,
        device=env.device,
        seed=int(args.seed),
        squash_actions=bool(args.squash_actions),
        activation=str(args.activation),
        log_std_init=float(args.log_std_init),
    )


def evaluate_ant_ppo(
    trainer: TrainerPPO, env_config: ConfigEnvAntPhoenX, args: argparse.Namespace
) -> StatsEvaluateAntPPO:
    eval_config = ConfigEnvAntPhoenX(
        **{**asdict(env_config), "world_count": int(args.eval_world_count), "auto_reset": False, "max_episode_steps": 0}
    )
    env = EnvAntPhoenX(eval_config, device=args.device)
    obs = env.reset()
    trainer.reset_rollout_state()
    q0 = env.state_0.joint_q.numpy().reshape(env.world_count, env.coord_stride)
    start_x = q0[:, 0].copy()
    alive = wp.ones(env.world_count, dtype=wp.int32, device=env.device)
    survival_steps = wp.zeros(env.world_count, dtype=wp.int32, device=env.device)
    reward_sum = wp.zeros(env.world_count, dtype=wp.float32, device=env.device)
    done_sum = wp.zeros(env.world_count, dtype=wp.float32, device=env.device)
    success_sum = wp.zeros(env.world_count, dtype=wp.float32, device=env.device)
    forward_sum = wp.zeros(env.world_count, dtype=wp.float32, device=env.device)
    last_alive_x = wp.array(start_x, dtype=wp.float32, device=env.device)

    # Preallocate policy reuse buffers before capture.
    trainer.reserve_buffers(env.world_count)
    t0 = time.perf_counter()
    graphs = []
    graph_count = 2 if int(env.config.sim_substeps) % 2 else 1
    for _ in range(graph_count):
        with wp.ScopedCapture(device=env.device) as capture:
            actions, _log_probs, _values = trainer.act_reuse(obs, seed=int(args.seed) + 10_000, deterministic=True)
            env.step(actions)
            wp.launch(
                ant_accumulate_evaluation_kernel,
                dim=env.world_count,
                inputs=[
                    env.state_0.joint_q,
                    env.step_rewards,
                    env.step_dones,
                    env.step_successes,
                    env.step_forward_velocities,
                    env.coord_stride,
                ],
                outputs=[
                    alive,
                    survival_steps,
                    reward_sum,
                    done_sum,
                    success_sum,
                    forward_sum,
                    last_alive_x,
                ],
                device=env.device,
            )
        graphs.append(capture.graph)
    for step in range(int(args.eval_steps)):
        wp.capture_launch(graphs[step % graph_count])
    elapsed = max(time.perf_counter() - t0, 1.0e-12)

    survival = survival_steps.numpy()
    alive_sample_count = int(np.sum(survival))
    total_samples = env.world_count * int(args.eval_steps)
    alive_den = float(max(alive_sample_count, 1))
    return StatsEvaluateAntPPO(
        steps=int(args.eval_steps),
        mean_reward=float(np.sum(reward_sum.numpy())) / float(max(total_samples, 1)),
        mean_done=float(np.sum(done_sum.numpy())) / float(max(total_samples, 1)),
        fall_fraction=float(np.mean(alive.numpy() == 0)),
        mean_survival_steps=float(np.mean(survival)),
        mean_forward_velocity=float(np.sum(forward_sum.numpy())) / alive_den,
        mean_displacement_x=float(np.mean(last_alive_x.numpy() - start_x)),
        mean_success=float(np.sum(success_sum.numpy())) / alive_den,
        samples_per_second=float(total_samples) / elapsed,
    )


def train(args: argparse.Namespace) -> dict[str, object]:
    env_config = ConfigEnvAntPhoenX(
        world_count=int(args.world_count),
        frame_dt=float(args.frame_dt),
        sim_substeps=int(args.sim_substeps),
        solver_iterations=int(args.solver_iterations),
        velocity_iterations=int(args.velocity_iterations),
        joint_mode=str(args.joint_mode),
        torque_limit=float(args.torque_limit),
        max_episode_steps=int(args.max_episode_steps),
        min_height=float(args.min_height),
        max_height=float(args.max_height),
        min_upright_cos=float(args.min_upright_cos),
        max_abs_root_position=float(args.max_abs_root_position),
        max_abs_root_linear_velocity=float(args.max_abs_root_linear_velocity),
        max_abs_root_angular_velocity=float(args.max_abs_root_angular_velocity),
        max_abs_joint_position=float(args.max_abs_joint_position),
        max_abs_joint_velocity=float(args.max_abs_joint_velocity),
        forward_reward_weight=float(args.forward_reward_weight),
        healthy_reward=float(args.healthy_reward),
        ctrl_cost_weight=float(args.ctrl_cost_weight),
        action_rate_cost_weight=float(args.action_rate_cost_weight),
        angular_cost_weight=float(args.angular_cost_weight),
        vertical_cost_weight=float(args.vertical_cost_weight),
        termination_reward=float(args.termination_reward),
        target_velocity=float(args.target_velocity),
        joint_noise=float(args.joint_noise),
        velocity_noise=float(args.velocity_noise),
        ground_friction=float(args.ground_friction),
        task_profile=str(args.task_profile),
        joint_damping=float(args.joint_damping) if args.joint_damping is not None else None,
        joint_armature=float(args.joint_armature) if args.joint_armature is not None else None,
        contact_gap=float(args.contact_gap) if args.contact_gap is not None else None,
        heading_weight=float(args.heading_weight),
        up_weight=float(args.up_weight),
        energy_cost_scale=float(args.energy_cost_scale),
        actions_cost_scale=float(args.actions_cost_scale),
        dof_velocity_scale=float(args.dof_velocity_scale),
    )
    env = EnvAntPhoenX(env_config, device=args.device)
    trainer = _make_trainer(args, env)
    if bool(args.eval_only):
        if args.resume_checkpoint is None:
            raise ValueError("--eval-only requires --resume-checkpoint")
        eval_stats = evaluate_ant_ppo(trainer, env_config, args)
        result = {
            "elapsed_seconds": 0.0,
            "final_checkpoint": args.resume_checkpoint,
            "final_train_stats": {},
            "eval_stats": asdict(eval_stats),
        }
        if args.summary_path is not None:
            Path(args.summary_path).parent.mkdir(parents=True, exist_ok=True)
            Path(args.summary_path).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        logger.info("%s", json.dumps(result, sort_keys=True))
        return result
    buffer = BufferRollout(
        num_steps=int(args.rollout_steps),
        num_envs=env.world_count,
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        device=env.device,
    )
    trainer.reserve_buffers(buffer.num_samples)

    history: list[dict[str, float]] = []
    start_iteration = int(getattr(trainer, "iteration", 0))
    t0 = time.perf_counter()
    if args.execution_mode == "graph":
        seed_counter = make_seed_counter(int(args.seed) + start_iteration * int(args.rollout_steps), device=env.device)
        trainer.reserve_update_buffers(buffer)
        with wp.ScopedCapture(device=env.device) as capture:
            collect_ppo_rollout_seed_counter(env, trainer, buffer, seed_counter=seed_counter)
            trainer.update(buffer, read_stats=False)
        graph = capture.graph
        for local_iteration in range(int(args.iterations)):
            iteration = start_iteration + local_iteration
            wp.capture_launch(graph)
            should_log = int(args.log_interval) > 0 and (
                iteration % int(args.log_interval) == 0 or local_iteration == int(args.iterations) - 1
            )
            if should_log:
                mean_reward, mean_done, mean_success = buffer.reward_done_success_means()
                mean_forward_velocity = float(np.mean(env.step_forward_velocities.numpy()))
                completed_samples = (local_iteration + 1) * buffer.num_samples
                elapsed = max(time.perf_counter() - t0, 1.0e-12)
                stats = {
                    "iteration": float(iteration),
                    "mean_reward": float(mean_reward),
                    "mean_done": float(mean_done),
                    "mean_success": float(mean_success),
                    "mean_forward_velocity": mean_forward_velocity,
                    "samples_per_second": float(completed_samples) / elapsed,
                    "rollout_seconds": float("nan"),
                    "update_seconds": float("nan"),
                    "policy_loss": float("nan"),
                    "value_loss": float("nan"),
                    "approx_kl": float("nan"),
                    "clip_fraction": float("nan"),
                }
                history.append(stats)
                logger.info(
                    "iter=%04d reward=%.3f done=%.4f success=%.3f vx=%.3f sps=%.0f",
                    iteration,
                    mean_reward,
                    mean_done,
                    mean_success,
                    mean_forward_velocity,
                    stats["samples_per_second"],
                )
            trainer.iteration = iteration + 1
            if (
                args.checkpoint_path is not None
                and int(args.checkpoint_interval) > 0
                and trainer.iteration % int(args.checkpoint_interval) == 0
            ):
                path = _format_checkpoint_path(args.checkpoint_path, trainer.iteration)
                assert path is not None
                trainer.save_checkpoint(path, iteration=trainer.iteration)
    else:
        for local_iteration in range(int(args.iterations)):
            iteration = start_iteration + local_iteration
            iter_t0 = time.perf_counter()
            collect_ppo_rollout(env, trainer, buffer, seed=int(args.seed) + iteration * int(args.rollout_steps))
            rollout_seconds = time.perf_counter() - iter_t0
            mean_reward, mean_done, mean_success = buffer.reward_done_success_means()
            update_t0 = time.perf_counter()
            update_stats = trainer.update(buffer)
            update_seconds = time.perf_counter() - update_t0
            mean_forward_velocity = float(np.mean(env.step_forward_velocities.numpy()))
            samples = int(args.rollout_steps) * env.world_count
            stats = {
                "iteration": float(iteration),
                "mean_reward": float(mean_reward),
                "mean_done": float(mean_done),
                "mean_success": float(mean_success),
                "mean_forward_velocity": mean_forward_velocity,
                "samples_per_second": float(samples) / max(rollout_seconds + update_seconds, 1.0e-12),
                "rollout_seconds": float(rollout_seconds),
                "update_seconds": float(update_seconds),
                "policy_loss": float(update_stats.policy_loss),
                "value_loss": float(update_stats.value_loss),
                "approx_kl": float(update_stats.approx_kl),
                "clip_fraction": float(update_stats.clip_fraction),
            }
            history.append(stats)
            if int(args.log_interval) > 0 and (
                iteration % int(args.log_interval) == 0 or local_iteration == int(args.iterations) - 1
            ):
                logger.info(
                    "iter=%04d reward=%.3f done=%.4f success=%.3f vx=%.3f sps=%.0f rollout=%.3fs update=%.3fs "
                    "pi_loss=%.4f v_loss=%.4f",
                    iteration,
                    mean_reward,
                    mean_done,
                    mean_success,
                    mean_forward_velocity,
                    stats["samples_per_second"],
                    rollout_seconds,
                    update_seconds,
                    update_stats.policy_loss,
                    update_stats.value_loss,
                )
            trainer.iteration = iteration + 1
            if (
                args.checkpoint_path is not None
                and int(args.checkpoint_interval) > 0
                and trainer.iteration % int(args.checkpoint_interval) == 0
            ):
                path = _format_checkpoint_path(args.checkpoint_path, trainer.iteration)
                assert path is not None
                trainer.save_checkpoint(path, iteration=trainer.iteration)

    final_checkpoint = _format_checkpoint_path(args.checkpoint_path, start_iteration + int(args.iterations))
    if final_checkpoint is not None:
        Path(final_checkpoint).parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(final_checkpoint, iteration=start_iteration + int(args.iterations))
    eval_stats = evaluate_ant_ppo(trainer, env_config, args) if not bool(args.no_eval) else None
    result = {
        "elapsed_seconds": time.perf_counter() - t0,
        "final_checkpoint": final_checkpoint,
        "final_train_stats": history[-1] if history else {},
        "eval_stats": asdict(eval_stats) if eval_stats is not None else None,
    }
    if args.summary_path is not None:
        Path(args.summary_path).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_path).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    logger.info("%s", json.dumps(result, sort_keys=True))
    return result


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=8123)
    parser.add_argument("--task-profile", choices=("legacy", "mraksha"), default="mraksha")
    parser.add_argument("--world-count", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--execution-mode", choices=("graph", "eager"), default="graph")
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=0)
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--summary-path", default=None)
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument(
        "--eval-only", action="store_true", help="Load --resume-checkpoint and run deterministic no-reset eval only."
    )

    parser.add_argument("--frame-dt", type=float, default=1.0 / 60.0)
    parser.add_argument("--sim-substeps", type=int, default=2)
    parser.add_argument("--solver-iterations", type=int, default=8)
    parser.add_argument(
        "--joint-mode",
        choices=("maximal_direct", "maximal_projected", "maximal_articulated", "hybrid", "reduced"),
        default="reduced",
    )
    parser.add_argument("--velocity-iterations", type=int, default=1)
    parser.add_argument("--torque-limit", type=float, default=7.5)
    parser.add_argument("--max-episode-steps", type=int, default=900)
    parser.add_argument("--min-height", type=float, default=0.31)
    parser.add_argument("--max-height", type=float, default=0.0)
    parser.add_argument("--min-upright-cos", type=float, default=-1.0)
    parser.add_argument("--max-abs-root-position", type=float, default=100.0)
    parser.add_argument("--max-abs-root-linear-velocity", type=float, default=50.0)
    parser.add_argument("--max-abs-root-angular-velocity", type=float, default=100.0)
    parser.add_argument("--max-abs-joint-position", type=float, default=20.0)
    parser.add_argument("--max-abs-joint-velocity", type=float, default=200.0)
    parser.add_argument("--ground-friction", type=float, default=1.0)
    parser.add_argument("--joint-noise", type=float, default=0.0)
    parser.add_argument("--velocity-noise", type=float, default=0.0)
    parser.add_argument("--joint-damping", type=float, default=0.1)
    parser.add_argument("--joint-armature", type=float, default=0.05)
    parser.add_argument("--contact-gap", type=float, default=0.005)

    parser.add_argument("--forward-reward-weight", type=float, default=1.0)
    parser.add_argument("--healthy-reward", type=float, default=0.5)
    parser.add_argument("--ctrl-cost-weight", type=float, default=0.05)
    parser.add_argument("--action-rate-cost-weight", type=float, default=0.002)
    parser.add_argument("--angular-cost-weight", type=float, default=0.02)
    parser.add_argument("--vertical-cost-weight", type=float, default=0.02)
    parser.add_argument("--termination-reward", type=float, default=-2.0)
    parser.add_argument("--target-velocity", type=float, default=0.7)
    parser.add_argument("--heading-weight", type=float, default=0.5)
    parser.add_argument("--up-weight", type=float, default=0.1)
    parser.add_argument("--energy-cost-scale", type=float, default=0.05)
    parser.add_argument("--actions-cost-scale", type=float, default=0.005)
    parser.add_argument("--dof-velocity-scale", type=float, default=0.2)

    parser.add_argument("--hidden-layers", type=int, nargs="+", default=[400, 200, 100])
    parser.add_argument("--activation", choices=("relu", "elu", "tanh"), default="elu")
    parser.add_argument("--squash-actions", action="store_true")
    parser.add_argument("--log-std-init", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=5.0e-4)
    parser.add_argument("--desired-kl", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--entropy-coeff", type=float, default=0.0)
    parser.add_argument("--value-loss-coeff", type=float, default=1.0)
    parser.add_argument("--value-clip-range", type=float, default=0.2)
    parser.add_argument("--train-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=32768)
    parser.add_argument("--replay-ratio", type=float, default=5.0)
    parser.add_argument("--reward-clip", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--disable-manual-backward", action="store_true")
    parser.add_argument("--manual-mlp-weight-grad-dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--manual-mlp-forward-dtype", choices=("float32", "bfloat16"), default="bfloat16")

    parser.add_argument("--eval-world-count", type=int, default=64)
    parser.add_argument("--eval-steps", type=int, default=500)
    return parser


def main(argv: list[str] | None = None) -> int:
    train(_make_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    # This script skips newton.examples.init(), which prints the script's INFO records.
    newton.utils.setup_console_logging(rich=False)
    raise SystemExit(main())
