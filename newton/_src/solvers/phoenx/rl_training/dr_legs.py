# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

import newton
import newton.utils

from .command_observation import advance_command_seed_kernel, sample_done_velocity_commands_kernel
from .contact_observation import scan_two_body_contacts_kernel
from .env import reset_maximal_history
from .flash_sac import ConfigFlashSAC
from .reward_functions import gaussian_reward, projected_gravity_flat_penalty, tracking_reward_2d

ACTION_DIM_DR_LEGS = 12
OBS_DIM_DR_LEGS_HOLD = 42
OBS_DIM_DR_LEGS_WALK = 62
TASK_DR_LEGS_HOLD = 0
TASK_DR_LEGS_WALK = 1

_DR_LEGS_ACTUATED_JOINT_NAMES = (
    "j1_l_i",
    "j2_l_i",
    "j6_l_i",
    "j7_l_i",
    "j2_l_o",
    "j7_l_o",
    "j1_r_i",
    "j2_r_i",
    "j6_r_i",
    "j7_r_i",
    "j2_r_o",
    "j7_r_o",
)


@wp.func
def _clip_dr_legs(x: wp.float32, lo: wp.float32, hi: wp.float32) -> wp.float32:
    return wp.min(wp.max(x, lo), hi)


@wp.func
def _quat_rotate_inverse_dr_legs(q: wp.quat, v: wp.vec3) -> wp.vec3:
    qv = wp.vec3(q[0], q[1], q[2])
    return (
        v * (wp.float32(2.0) * q[3] * q[3] - wp.float32(1.0))
        - wp.cross(qv, v) * (wp.float32(2.0) * q[3])
        + qv * (wp.float32(2.0) * wp.dot(qv, v))
    )


@wp.kernel(enable_backward=False)
def dr_legs_apply_actions_kernel(
    actions: wp.array2d[wp.float32],
    actuated_joint_target: wp.array[wp.int32],
    action_scale: wp.float32,
    joint_target_stride: wp.int32,
    previous_actions: wp.array2d[wp.float32],
    previous_previous_actions: wp.array2d[wp.float32],
    current_actions: wp.array2d[wp.float32],
    joint_target_q: wp.array[wp.float32],
    episode_steps: wp.array[wp.int32],
):
    world, action = wp.tid()
    if action == wp.int32(0):
        episode_steps[world] = episode_steps[world] + wp.int32(1)
    value = _clip_dr_legs(actions[world, action], wp.float32(-1.0), wp.float32(1.0))
    # Shift once per action so repeated observations expose the same history.
    previous_previous_actions[world, action] = previous_actions[world, action]
    previous_actions[world, action] = current_actions[world, action]
    current_actions[world, action] = value
    joint_target_q[world * joint_target_stride + actuated_joint_target[action]] = action_scale * value


@wp.kernel(enable_backward=False)
def dr_legs_publish_joint_state_kernel(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    joint_parent: wp.array[wp.int32],
    joint_child: wp.array[wp.int32],
    joint_xform_parent: wp.array[wp.transform],
    joint_xform_child: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_type: wp.array[wp.int32],
    joint_q_start: wp.array[wp.int32],
    joint_qd_start: wp.array[wp.int32],
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
):
    joint = wp.tid()
    if joint_type[joint] != wp.int32(newton.JointType.REVOLUTE):
        return
    parent = joint_parent[joint]
    child = joint_child[joint]
    parent_joint = body_q[parent] * joint_xform_parent[joint]
    child_joint = body_q[child] * joint_xform_child[joint]
    parent_rotation = wp.transform_get_rotation(parent_joint)
    child_rotation = wp.transform_get_rotation(child_joint)
    relative_rotation = wp.quat_inverse(parent_rotation) * child_rotation
    dof = joint_qd_start[joint]
    axis = joint_axis[dof]
    twist = wp.quat_twist(axis, relative_rotation)
    angle = wp.acos(_clip_dr_legs(twist[3], wp.float32(-1.0), wp.float32(1.0))) * wp.float32(2.0)
    angle = angle * wp.sign(wp.dot(axis, wp.vec3(twist[0], twist[1], twist[2])))
    parent_angular = wp.spatial_bottom(body_qd[parent])
    child_angular = wp.spatial_bottom(body_qd[child])
    axis_world = wp.transform_vector(parent_joint, axis)
    joint_q[joint_q_start[joint]] = angle
    joint_qd[dof] = wp.dot(child_angular - parent_angular, axis_world)


@wp.kernel(enable_backward=False)
def dr_legs_observe_reward_kernel(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    actuated_joint_q: wp.array[wp.int32],
    actuated_joint_qd: wp.array[wp.int32],
    current_actions: wp.array2d[wp.float32],
    previous_actions: wp.array2d[wp.float32],
    previous_previous_actions: wp.array2d[wp.float32],
    command: wp.array2d[wp.float32],
    foot_contacts: wp.array2d[wp.float32],
    episode_steps: wp.array[wp.int32],
    body_stride: wp.int32,
    joint_q_stride: wp.int32,
    joint_qd_stride: wp.int32,
    obs_dim: wp.int32,
    task: wp.int32,
    max_episode_steps: wp.int32,
    frame_dt: wp.float32,
    action_scale: wp.float32,
    joint_stiffness: wp.float32,
    joint_damping: wp.float32,
    gait_period: wp.float32,
    left_foot_body: wp.int32,
    right_foot_body: wp.int32,
    min_base_height: wp.float32,
    min_upright_cos: wp.float32,
    obs: wp.array2d[wp.float32],
    rewards: wp.array[wp.float32],
    dones: wp.array[wp.float32],
    successes: wp.array[wp.float32],
    forward_velocities: wp.array[wp.float32],
):
    world, col = wp.tid()
    pelvis = world * body_stride
    pelvis_transform = body_q[pelvis]
    rotation = wp.transform_get_rotation(pelvis_transform)
    position = wp.transform_get_translation(pelvis_transform)
    velocity = body_qd[pelvis]
    linear_world = wp.spatial_top(velocity)
    angular_world = wp.spatial_bottom(velocity)
    linear_body = _quat_rotate_inverse_dr_legs(rotation, linear_world)
    angular_body = _quat_rotate_inverse_dr_legs(rotation, angular_world)
    gravity_body = _quat_rotate_inverse_dr_legs(rotation, wp.vec3(0.0, 0.0, -1.0))

    value = wp.float32(0.0)
    if col < wp.int32(3):
        value = gravity_body[col]
    elif col < wp.int32(6):
        value = angular_body[col - wp.int32(3)]
    elif col < wp.int32(18):
        action = col - wp.int32(6)
        value = joint_q[world * joint_q_stride + actuated_joint_q[action]]
    elif col < wp.int32(30):
        action = col - wp.int32(18)
        value = action_scale * previous_actions[world, action]
    elif col < wp.int32(42):
        action = col - wp.int32(30)
        value = action_scale * current_actions[world, action]
    elif task == TASK_DR_LEGS_WALK and col < wp.int32(45):
        value = command[world, col - wp.int32(42)]
    elif task == TASK_DR_LEGS_WALK and col < wp.int32(47):
        phase = wp.float32(2.0) * wp.pi * wp.float32(episode_steps[world]) * frame_dt / gait_period
        if col == wp.int32(45):
            value = wp.sin(phase)
        else:
            value = wp.cos(phase)
    elif task == TASK_DR_LEGS_WALK and col < wp.int32(50):
        value = linear_body[col - wp.int32(47)]
    elif task == TASK_DR_LEGS_WALK and col < obs_dim:
        action = col - wp.int32(50)
        value = wp.float32(0.2) * joint_qd[world * joint_qd_stride + actuated_joint_qd[action]]
    if not wp.isfinite(value):
        value = wp.float32(0.0)
    obs[world, col] = _clip_dr_legs(value, wp.float32(-100.0), wp.float32(100.0))

    if col == wp.int32(0):
        action_rate = wp.float32(0.0)
        action_acceleration = wp.float32(0.0)
        joint_deviation = wp.float32(0.0)
        torque_proxy = wp.float32(0.0)
        for action in range(ACTION_DIM_DR_LEGS):
            q = joint_q[world * joint_q_stride + actuated_joint_q[action]]
            qd = joint_qd[world * joint_qd_stride + actuated_joint_qd[action]]
            target = action_scale * current_actions[world, action]
            torque = joint_stiffness * (target - q) - joint_damping * qd
            delta = current_actions[world, action] - previous_actions[world, action]
            delta2 = (
                current_actions[world, action]
                - wp.float32(2.0) * previous_actions[world, action]
                + previous_previous_actions[world, action]
            )
            action_rate = action_rate + delta * delta
            action_acceleration = action_acceleration + delta2 * delta2
            joint_deviation = joint_deviation + wp.abs(q)
            torque_proxy = torque_proxy + torque * torque

        upright = -gravity_body[2]
        flat_penalty = projected_gravity_flat_penalty(gravity_body)
        base_linear_cost = wp.dot(linear_body, linear_body)
        base_angular_cost = wp.dot(angular_body, angular_body)
        reward = (
            wp.float32(5.0)
            - flat_penalty
            - (position[2] - wp.float32(0.265)) * (position[2] - wp.float32(0.265))
            - base_linear_cost
            - wp.float32(0.5) * base_angular_cost
            - wp.float32(1.0e-5) * torque_proxy
            - wp.float32(0.1) * action_rate
            - wp.float32(0.01) * action_acceleration
            - wp.float32(2.0) * joint_deviation
        )
        success = gaussian_reward(position[2] - wp.float32(0.265), wp.float32(0.05)) * _clip_dr_legs(
            upright, wp.float32(0.0), wp.float32(1.0)
        )
        if task == TASK_DR_LEGS_WALK:
            linear_tracking = tracking_reward_2d(
                linear_body[0], linear_body[1], command[world, 0], command[world, 1], wp.sqrt(wp.float32(0.125))
            )
            yaw_tracking = gaussian_reward(angular_body[2] - command[world, 2], wp.sqrt(wp.float32(0.5)))
            root_tilt_sq = wp.float32(0.5) * (wp.float32(1.0) - upright)
            orientation_reward = wp.exp(-root_tilt_sq / wp.float32(0.08))
            gait_phase = wp.float32(episode_steps[world]) * frame_dt / gait_period
            gait_phase = gait_phase - wp.floor(gait_phase)
            left_reference = gait_phase < wp.float32(0.5)
            right_reference = not left_reference
            left_contact = foot_contacts[world, 0] > wp.float32(0.5)
            right_contact = foot_contacts[world, 1] > wp.float32(0.5)
            contact_reward = wp.float32(-1.0)
            if left_contact == left_reference:
                contact_reward = contact_reward + wp.float32(1.0)
            if right_contact == right_reference:
                contact_reward = contact_reward + wp.float32(1.0)

            left_transform = body_q[world * body_stride + left_foot_body]
            right_transform = body_q[world * body_stride + right_foot_body]
            left_rotation = wp.transform_get_rotation(left_transform)
            right_rotation = wp.transform_get_rotation(right_transform)
            left_position = wp.transform_get_translation(left_transform)
            right_position = wp.transform_get_translation(right_transform)
            left_target = wp.float32(0.065) * wp.max(
                wp.sin(wp.float32(2.0) * wp.pi * (gait_phase - wp.float32(0.5))), wp.float32(0.0)
            )
            right_target = wp.float32(0.065) * wp.max(wp.sin(wp.float32(2.0) * wp.pi * gait_phase), wp.float32(0.0))
            clearance_reward = wp.float32(0.0)
            if left_target > wp.float32(0.0):
                left_error = left_target - left_position[2]
                clearance_reward = clearance_reward + wp.exp(-(left_error * left_error) / wp.float32(0.0002))
            if right_target > wp.float32(0.0):
                right_error = right_target - right_position[2]
                clearance_reward = clearance_reward + wp.exp(-(right_error * right_error) / wp.float32(0.0002))

            left_forward = wp.quat_rotate(left_rotation, wp.vec3(1.0, 0.0, 0.0))
            right_forward = wp.quat_rotate(right_rotation, wp.vec3(1.0, 0.0, 0.0))
            left_xy = wp.vec2(left_forward[0], left_forward[1])
            right_xy = wp.vec2(right_forward[0], right_forward[1])
            parallel_cos = wp.dot(left_xy, right_xy) / wp.max(
                wp.length(left_xy) * wp.length(right_xy), wp.float32(1.0e-6)
            )
            parallel_error = wp.float32(0.5) * (
                wp.float32(1.0) - _clip_dr_legs(parallel_cos, wp.float32(-1.0), wp.float32(1.0))
            )
            parallel_reward = wp.exp(-parallel_error / wp.float32(0.08))
            left_up = wp.quat_rotate(left_rotation, wp.vec3(0.0, 0.0, 1.0))[2]
            right_up = wp.quat_rotate(right_rotation, wp.vec3(0.0, 0.0, 1.0))[2]
            left_flat = wp.exp(-wp.float32(0.5) * (wp.float32(1.0) - left_up) / wp.float32(0.08))
            right_flat = wp.exp(-wp.float32(0.5) * (wp.float32(1.0) - right_up) / wp.float32(0.08))
            flat_feet_reward = wp.float32(0.5) * (left_flat + right_flat)
            left_foot_velocity = wp.spatial_top(body_qd[world * body_stride + left_foot_body])
            right_foot_velocity = wp.spatial_top(body_qd[world * body_stride + right_foot_body])
            touchdown_velocity = wp.float32(0.0)
            if left_contact:
                touchdown_velocity = touchdown_velocity + wp.max(-left_foot_velocity[2], wp.float32(0.0))
            if right_contact:
                touchdown_velocity = touchdown_velocity + wp.max(-right_foot_velocity[2], wp.float32(0.0))
            reward = (
                wp.float32(10.0)
                + wp.float32(10.0) * contact_reward
                + wp.float32(5.0) * linear_tracking
                + wp.float32(5.0) * orientation_reward
                + wp.float32(5.0) * clearance_reward
                + wp.float32(2.0) * yaw_tracking
                + wp.float32(2.0) * parallel_reward
                + wp.float32(2.0) * flat_feet_reward
                - wp.float32(2.0) * touchdown_velocity
                - wp.float32(0.5) * linear_body[2] * linear_body[2]
                - wp.float32(0.5) * (angular_body[0] * angular_body[0] + angular_body[1] * angular_body[1])
                - wp.float32(0.001) * torque_proxy
                - wp.float32(0.001) * action_rate
                - wp.float32(5.0e-5) * action_acceleration
            )
            success = linear_tracking * yaw_tracking * _clip_dr_legs(upright, wp.float32(0.0), wp.float32(1.0))

        if (
            not wp.isfinite(position)
            or not wp.isfinite(linear_body)
            or not wp.isfinite(angular_body)
            or not wp.isfinite(reward)
            or not wp.isfinite(success)
        ):
            rewards[world] = wp.float32(0.0)
            dones[world] = wp.float32(1.0)
            successes[world] = wp.float32(0.0)
            forward_velocities[world] = wp.float32(0.0)
            return
        done = wp.float32(0.0)
        if position[2] < min_base_height or upright < min_upright_cos:
            done = wp.float32(1.0)
        if max_episode_steps > wp.int32(0) and episode_steps[world] >= max_episode_steps:
            done = wp.float32(1.0)
        rewards[world] = reward
        dones[world] = done
        successes[world] = success
        forward_velocities[world] = linear_body[0]


@wp.kernel(enable_backward=False)
def dr_legs_reset_done_kernel(
    dones: wp.array[wp.float32],
    default_body_q: wp.array[wp.transform],
    default_body_qd: wp.array[wp.spatial_vector],
    default_joint_q: wp.array[wp.float32],
    default_joint_qd: wp.array[wp.float32],
    body_stride: wp.int32,
    joint_q_stride: wp.int32,
    joint_qd_stride: wp.int32,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    episode_steps: wp.array[wp.int32],
    previous_actions: wp.array2d[wp.float32],
    previous_previous_actions: wp.array2d[wp.float32],
    current_actions: wp.array2d[wp.float32],
    reset_mask: wp.array[wp.bool],
):
    world, col = wp.tid()
    if col == wp.int32(0):
        reset_mask[world] = dones[world] > wp.float32(0.5)
    if dones[world] <= wp.float32(0.5):
        return
    if col < body_stride:
        body = world * body_stride + col
        body_q[body] = default_body_q[body]
        body_qd[body] = default_body_qd[body]
    if col < joint_q_stride:
        joint = world * joint_q_stride + col
        joint_q[joint] = default_joint_q[joint]
    if col < joint_qd_stride:
        joint = world * joint_qd_stride + col
        joint_qd[joint] = default_joint_qd[joint]
    if col < ACTION_DIM_DR_LEGS:
        previous_actions[world, col] = wp.float32(0.0)
        previous_previous_actions[world, col] = wp.float32(0.0)
        current_actions[world, col] = wp.float32(0.0)
    if col == wp.int32(0):
        episode_steps[world] = wp.int32(0)


def _filter_nearby_dr_legs_bodies(builder: newton.ModelBuilder, max_hops: int = 2) -> None:
    adjacency = [set() for _ in builder.body_q]
    for parent, child in zip(builder.joint_parent, builder.joint_child, strict=True):
        if parent >= 0 and child >= 0:
            adjacency[parent].add(child)
            adjacency[child].add(parent)
    shapes_by_body: list[list[int]] = [[] for _ in builder.body_q]
    for shape, body in enumerate(builder.shape_body):
        if body >= 0:
            shapes_by_body[body].append(shape)
    for body in range(len(adjacency)):
        visited = {body}
        frontier = {body}
        for _ in range(max_hops):
            frontier = {neighbor for current in frontier for neighbor in adjacency[current]} - visited
            visited.update(frontier)
        for other in visited:
            if other < body:
                continue
            for shape_a in shapes_by_body[body]:
                for shape_b in shapes_by_body[other]:
                    if shape_a != shape_b:
                        builder.add_shape_collision_filter_pair(shape_a, shape_b)


@dataclass
class ConfigEnvDrLegsPhoenX:
    """Configuration for :class:`EnvDrLegsPhoenX`."""

    task: str = "hold"
    world_count: int = 4096
    frame_dt: float = 1.0 / 50.0
    sim_substeps: int = 5
    collision_refresh_interval: int = 4
    solver_iterations: int = 8
    velocity_iterations: int = 1
    action_scale: float = 0.3
    joint_stiffness: float = 5.0
    joint_damping: float = 0.2
    joint_effort_limit: float = 3.1
    joint_armature: float = 0.011
    command: tuple[float, float, float] = (0.3, 0.0, 0.0)
    randomize_commands: bool = False
    command_x_range: tuple[float, float] = (-0.3, 0.3)
    command_y_range: tuple[float, float] = (-0.3, 0.3)
    command_yaw_range: tuple[float, float] = (-0.8, 0.8)
    standing_probability: float = 0.1
    command_seed: int = 42
    gait_period: float = 1.0
    foot_contact_normal_impulse_threshold: float = 1.0e-6
    max_episode_steps: int = 500
    min_base_height: float = 0.12
    min_upright_cos: float = math.cos(1.0)
    ground_friction: float = 0.8
    auto_reset: bool = True


def default_dr_legs_flash_sac_config(**overrides: Any) -> ConfigFlashSAC:
    """Return a conservative FlashSAC baseline for DR Legs experiments."""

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


class EnvDrLegsPhoenX:
    """Warp-only DR Legs closed-loop hold-pose or walking environment."""

    action_dim = ACTION_DIM_DR_LEGS

    def __init__(self, config: ConfigEnvDrLegsPhoenX | None = None, *, device: wp.context.Devicelike = None):
        self.config = config or ConfigEnvDrLegsPhoenX()
        self.device = wp.get_device(device)
        self.world_count = int(self.config.world_count)
        if self.config.task not in ("hold", "walk"):
            raise ValueError("task must be 'hold' or 'walk'")
        if self.world_count <= 0:
            raise ValueError("world_count must be positive")
        if int(self.config.sim_substeps) <= 0:
            raise ValueError("sim_substeps must be positive")
        if int(self.config.collision_refresh_interval) <= 0:
            raise ValueError("collision_refresh_interval must be positive")
        for name, value in (
            ("joint_stiffness", self.config.joint_stiffness),
            ("joint_damping", self.config.joint_damping),
            ("joint_effort_limit", self.config.joint_effort_limit),
            ("joint_armature", self.config.joint_armature),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name, limits in (
            ("x", self.config.command_x_range),
            ("y", self.config.command_y_range),
            ("yaw", self.config.command_yaw_range),
        ):
            if float(limits[1]) < float(limits[0]):
                raise ValueError(f"command {name} range must be ordered")
        self.task = TASK_DR_LEGS_WALK if self.config.task == "walk" else TASK_DR_LEGS_HOLD
        self.obs_dim = OBS_DIM_DR_LEGS_WALK if self.task == TASK_DR_LEGS_WALK else OBS_DIM_DR_LEGS_HOLD

        self.model = self._build_model()
        self.body_stride = int(self.model.body_count) // self.world_count
        self.joint_stride = int(self.model.joint_coord_count) // self.world_count
        self.joint_dof_stride = int(self.model.joint_dof_count) // self.world_count
        if self.body_stride != 31:
            raise RuntimeError(f"Expected DR Legs body stride 31, got {self.body_stride}")
        self.solver = newton.solvers.SolverPhoenX(
            self.model,
            substeps=1,
            solver_iterations=int(self.config.solver_iterations),
            velocity_iterations=int(self.config.velocity_iterations),
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.collision_pipeline = self.solver._collision_pipeline
        self.contacts = self.collision_pipeline.contacts()
        self._can_scan_foot_contacts = self.model.shape_body is not None and self.model.shape_world is not None
        self.actuated_joint = wp.array(self._actuated_joint_q, dtype=wp.int32, device=self.device)
        self.actuated_joint_qd = wp.array(self._actuated_joint_qd, dtype=wp.int32, device=self.device)
        self.actuated_joint_target = wp.array(self._actuated_joint_q, dtype=wp.int32, device=self.device)
        self.joint_target_stride = self.joint_stride
        command_np = np.tile(np.asarray(self.config.command, dtype=np.float32), (self.world_count, 1))
        self.command = wp.array(command_np, dtype=wp.float32, device=self.device)
        self._command_seed_counter = wp.array([int(self.config.command_seed)], dtype=wp.int32, device=self.device)
        self.foot_contacts = wp.zeros((self.world_count, 2), dtype=wp.float32, device=self.device)
        self.current_actions = wp.zeros((self.world_count, self.action_dim), dtype=wp.float32, device=self.device)
        self.previous_actions = wp.zeros((self.world_count, self.action_dim), dtype=wp.float32, device=self.device)
        self.previous_previous_actions = wp.zeros(
            (self.world_count, self.action_dim), dtype=wp.float32, device=self.device
        )
        self.episode_steps = wp.zeros(self.world_count, dtype=wp.int32, device=self.device)
        self.obs = wp.zeros((self.world_count, self.obs_dim), dtype=wp.float32, device=self.device)
        self.rewards = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self.dones = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self._reset_world_mask = wp.zeros(self.world_count + 1, dtype=wp.bool, device=self.device)
        self.successes = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self.step_rewards = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self.forward_velocities = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self.step_dones = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self.step_successes = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self.sim_time = 0.0
        self.step_forward_velocities = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self.reset()

    def _build_model(self):
        robot = newton.ModelBuilder(up_axis=newton.Axis.Z)
        robot.default_shape_cfg.ke = 5.0e4
        robot.default_shape_cfg.kd = 5.0e2
        robot.default_shape_cfg.kf = 1.0e3
        robot.default_shape_cfg.mu = float(self.config.ground_friction)
        asset_path = newton.utils.download_asset("disneyresearch")
        robot.add_usd(
            str(asset_path / "dr_legs" / "usd" / "dr_legs_with_meshes_and_boxes.usda"),
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.265)),
            joint_ordering=None,
            force_show_colliders=True,
            force_position_velocity_actuation=True,
            collapse_fixed_joints=False,
            enable_self_collisions=False,
            hide_collision_shapes=True,
        )
        if len(robot.body_q) != 31:
            raise RuntimeError(f"Expected DR Legs body count 31, got {len(robot.body_q)}")
        revolute_joints = [
            joint
            for joint, joint_type in enumerate(robot.joint_type)
            if int(joint_type) == int(newton.JointType.REVOLUTE)
        ]
        if len(revolute_joints) != 36:
            raise RuntimeError(f"Expected 36 DR Legs revolute joints, got {len(revolute_joints)}")
        revolute_by_name = {robot.joint_label[joint].rsplit("/", 1)[-1]: joint for joint in revolute_joints}
        missing = [name for name in _DR_LEGS_ACTUATED_JOINT_NAMES if name not in revolute_by_name]
        if missing:
            raise RuntimeError(f"DR Legs asset is missing actuated joints: {missing}")
        actuated_joints = [revolute_by_name[name] for name in _DR_LEGS_ACTUATED_JOINT_NAMES]
        self._actuated_joint_q = tuple(int(robot.joint_q_start[joint]) for joint in actuated_joints)
        self._actuated_joint_qd = tuple(int(robot.joint_qd_start[joint]) for joint in actuated_joints)
        foot_bodies = {
            label.rsplit("/", 1)[-1]: body
            for body, label in enumerate(robot.body_label)
            if label.rsplit("/", 1)[-1] in ("foot_l", "foot_r")
        }
        if set(foot_bodies) != {"foot_l", "foot_r"}:
            raise RuntimeError("Expected DR Legs foot_l and foot_r bodies")
        self._left_foot_body_local = foot_bodies["foot_l"]
        self._right_foot_body_local = foot_bodies["foot_r"]
        for dof in range(len(robot.joint_target_ke)):
            robot.joint_target_ke[dof] = 0.0
            robot.joint_target_kd[dof] = 0.0
            robot.joint_target_mode[dof] = int(newton.JointTargetMode.NONE)
            robot.joint_effort_limit[dof] = 400.0
        for dof in self._actuated_joint_qd:
            robot.joint_target_ke[dof] = float(self.config.joint_stiffness)
            robot.joint_target_kd[dof] = float(self.config.joint_damping)
            robot.joint_armature[dof] = float(self.config.joint_armature)
            robot.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
            robot.joint_effort_limit[dof] = float(self.config.joint_effort_limit)
        _filter_nearby_dr_legs_bodies(robot, max_hops=2)

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.replicate(robot, self.world_count)
        builder.default_shape_cfg.ke = 1.0e3
        builder.default_shape_cfg.kd = 1.0e2
        builder.default_shape_cfg.kf = 1.0e3
        builder.default_shape_cfg.mu = float(self.config.ground_friction)
        builder.add_ground_plane()
        model = builder.finalize(device=self.device, skip_validation_joints=True)
        model.set_gravity((0.0, 0.0, -9.81))
        return model

    def set_command(self, command: tuple[float, float, float]) -> None:
        """Set the same body-frame walking command in every world [m/s, m/s, rad/s]."""

        values = tuple(float(value) for value in command)
        self.config.command = values
        self.command.assign(np.tile(np.asarray(values, dtype=np.float32), (self.world_count, 1)))

    def _sample_done_commands(self) -> None:
        if self.task != TASK_DR_LEGS_WALK or not self.config.randomize_commands:
            return
        wp.launch(
            sample_done_velocity_commands_kernel,
            dim=self.world_count,
            inputs=[
                self._command_seed_counter,
                self.dones,
                float(self.config.command_x_range[0]),
                float(self.config.command_x_range[1]),
                float(self.config.command_y_range[0]),
                float(self.config.command_y_range[1]),
                float(self.config.command_yaw_range[0]),
                float(self.config.command_yaw_range[1]),
                float(self.config.standing_probability),
            ],
            outputs=[self.command],
            device=self.device,
        )
        wp.launch(advance_command_seed_kernel, dim=1, inputs=[self._command_seed_counter], device=self.device)

    def observe(self) -> wp.array:
        self.foot_contacts.zero_()
        contact_container = getattr(self.solver.world, "_contact_container", None)
        if self._can_scan_foot_contacts and contact_container is not None and int(self.contacts.rigid_contact_max) > 0:
            wp.launch(
                scan_two_body_contacts_kernel,
                dim=int(self.contacts.rigid_contact_max),
                inputs=[
                    self.contacts.rigid_contact_count,
                    self.contacts.rigid_contact_shape0,
                    self.contacts.rigid_contact_shape1,
                    self.model.shape_body,
                    self.model.shape_world,
                    contact_container,
                    self.body_stride,
                    self._left_foot_body_local,
                    self._right_foot_body_local,
                    float(self.config.foot_contact_normal_impulse_threshold),
                    self.episode_steps,
                ],
                outputs=[self.foot_contacts],
                device=self.device,
            )
        wp.launch(
            dr_legs_observe_reward_kernel,
            dim=(self.world_count, self.obs_dim),
            inputs=[
                self.state_0.body_q,
                self.state_0.body_qd,
                self.state_0.joint_q,
                self.state_0.joint_qd,
                self.actuated_joint,
                self.actuated_joint_qd,
                self.current_actions,
                self.previous_actions,
                self.previous_previous_actions,
                self.command,
                self.foot_contacts,
                self.episode_steps,
                self.body_stride,
                self.joint_stride,
                self.joint_dof_stride,
                self.obs_dim,
                self.task,
                int(self.config.max_episode_steps),
                float(self.config.frame_dt),
                float(self.config.action_scale),
                float(self.config.joint_stiffness),
                float(self.config.joint_damping),
                float(self.config.gait_period),
                self._left_foot_body_local,
                self._right_foot_body_local,
                float(self.config.min_base_height),
                float(self.config.min_upright_cos),
            ],
            outputs=[self.obs, self.rewards, self.dones, self.successes, self.forward_velocities],
            device=self.device,
        )
        return self.obs

    def reset(self) -> wp.array:
        wp.copy(self.state_0.body_q, self.model.body_q)
        wp.copy(self.state_0.body_qd, self.model.body_qd)
        wp.copy(self.state_0.joint_q, self.model.joint_q)
        wp.copy(self.state_0.joint_qd, self.model.joint_qd)
        self.current_actions.zero_()
        self.previous_actions.zero_()
        self.previous_previous_actions.zero_()
        self.foot_contacts.zero_()
        reset_maximal_history(self, all_worlds=True)
        self.collision_pipeline.reset_contact_matching()
        self.episode_steps.zero_()
        self.dones.zero_()
        self.successes.zero_()
        self.sim_time = 0.0
        self.forward_velocities.zero_()
        self.step_forward_velocities.zero_()
        return self.observe()

    def reset_done(self) -> None:
        self._sample_done_commands()
        wp.launch(
            dr_legs_reset_done_kernel,
            dim=(
                self.world_count,
                max(self.body_stride, self.joint_stride, self.joint_dof_stride, self.action_dim),
            ),
            inputs=[
                self.dones,
                self.model.body_q,
                self.model.body_qd,
                self.model.joint_q,
                self.model.joint_qd,
                self.body_stride,
                self.joint_stride,
                self.joint_dof_stride,
            ],
            outputs=[
                self.state_0.body_q,
                self.state_0.body_qd,
                self.state_0.joint_q,
                self.state_0.joint_qd,
                self.episode_steps,
                self.previous_actions,
                self.previous_previous_actions,
                self.current_actions,
                self._reset_world_mask,
            ],
            device=self.device,
        )
        reset_maximal_history(self)
        self.collision_pipeline.reset_contact_matching(self._reset_world_mask)

    def step(self, actions: wp.array) -> tuple[wp.array, wp.array, wp.array]:
        wp.launch(
            dr_legs_apply_actions_kernel,
            dim=(self.world_count, self.action_dim),
            inputs=[
                actions,
                self.actuated_joint_target,
                float(self.config.action_scale),
                self.joint_target_stride,
            ],
            outputs=[
                self.previous_actions,
                self.previous_previous_actions,
                self.current_actions,
                self.control.joint_target_q,
                self.episode_steps,
            ],
            device=self.device,
        )
        sub_dt = float(self.config.frame_dt) / float(self.config.sim_substeps)
        refresh = int(self.config.collision_refresh_interval)
        for substep in range(int(self.config.sim_substeps)):
            self.state_0.clear_forces()
            if substep % refresh == 0:
                self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.reuse_partition = substep % refresh != 0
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
        wp.launch(
            dr_legs_publish_joint_state_kernel,
            dim=self.model.joint_count,
            inputs=[
                self.state_0.body_q,
                self.state_0.body_qd,
                self.model.joint_parent,
                self.model.joint_child,
                self.model.joint_X_p,
                self.model.joint_X_c,
                self.model.joint_axis,
                self.model.joint_type,
                self.model.joint_q_start,
                self.model.joint_qd_start,
            ],
            outputs=[self.state_0.joint_q, self.state_0.joint_qd],
            device=self.device,
        )
        self.observe()
        wp.copy(self.step_rewards, self.rewards)
        wp.copy(self.step_dones, self.dones)
        wp.copy(self.step_successes, self.successes)
        wp.copy(self.step_forward_velocities, self.forward_velocities)
        if self.config.auto_reset:
            self.reset_done()
            self.observe()
        self.sim_time += float(self.config.frame_dt)
        return self.obs, self.step_rewards, self.step_dones
