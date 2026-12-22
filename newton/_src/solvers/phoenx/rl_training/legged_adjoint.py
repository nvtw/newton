# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Analytical drive, observation and reward derivatives for reduced G1 and ANYmal."""

from __future__ import annotations

import warp as wp

from .anymal import EnvAnymalPhoenX
from .g1 import EnvG1PhoenX
from .reduced_adjoint import ReducedAdjoint, _column


@wp.struct
class _Task:
    g1: int
    nano: int
    sparse: int
    joints: int
    bodies: int
    pos: int
    ke: wp.array[float]
    kd: wp.array[float]
    passive: wp.array[float]
    effort_lower: wp.array[float]
    effort_upper: wp.array[float]
    rest: wp.array[float]
    order: wp.array[int]
    lower: wp.array[float]
    upper: wp.array[float]
    com: wp.array[wp.vec3]
    scale: float
    reward_dt: float
    track: float
    yaw: float
    sigma2: float
    yaw_sigma2: float
    progress: float
    vertical: float
    angular: float
    flat: float
    rate: float
    torque: float
    height: float
    height_sigma2: float
    height_target: float
    hip: float
    position: float
    speed: float
    energy: float


@wp.kernel(enable_backward=False)
def _drive(
    task: _Task,
    dt: float,
    q: wp.array[float],
    v: wp.array[float],
    target: wp.array[float],
    bound: wp.array[float],
    limit_lower: wp.array[float],
    limit_upper: wp.array[float],
    h: wp.array3d[float],
    k: wp.array3d[float],
    active: wp.array2d[float],
):
    w, j = wp.tid()
    i = j + 6
    d = w * (task.joints + 6) + i
    p = d + w + 1
    live = float(0.0)
    if task.g1 != 0:
        torque = task.ke[j] * (target[p] - q[p]) - task.kd[j] * v[d]
        if torque > task.effort_lower[j] and torque < task.effort_upper[j]:
            live = 1.0
    elif bound[d] == 0.0:
        # PhoenX replaces saturated position drives with constant effort
        # and replaces a drive at a joint limit with the limit spring.
        predicted = q[p] + dt * v[d]
        if wp.min(q[p], predicted) >= limit_lower[d] and wp.max(q[p], predicted) <= limit_upper[d]:
            live = 1.0
    active[w, j] = live
    # Position drives use end-of-step velocity. G1 explicit torque uses
    # the starting velocity and contributes to the RHS in reverse instead.
    if task.g1 == 0:
        stiffness = dt * task.ke[j] * live
        h[w, i, i] += dt * (task.kd[j] * live + stiffness)
        k[w, i, i] += stiffness


@wp.func
def _rot(q: wp.array[float], p: int):
    return wp.quat(q[p + 3], q[p + 4], q[p + 5], q[p + 6])


@wp.func
def _vec(a: wp.array[float], i: int):
    return wp.vec3(a[i], a[i + 1], a[i + 2])


@wp.kernel(enable_backward=False)
def _seed_root(
    task: _Task,
    q: wp.array[float],
    v: wp.array[float],
    obs: wp.array2d[float],
    seed: wp.array2d[float],
    scale: wp.array[float],
    target: wp.array2d[float],
    qb: wp.array2d[float],
    vb: wp.array2d[float],
):
    w = wp.tid()
    d = w * (task.joints + 6)
    p = d + w
    rot = _rot(q, p)
    lin = wp.quat_rotate_inv(rot, _vec(v, d))
    ang = wp.quat_rotate_inv(rot, _vec(v, d + 3))
    gravity = wp.quat_rotate_inv(rot, wp.vec3(0.0, 0.0, -1.0))
    if task.g1 != 0:
        lin -= wp.cross(ang, task.com[w * task.bodies])
    weight = seed[w, obs.shape[1]] * task.reward_dt
    offset = 3 - 3 * task.nano
    gl = wp.vec3(0.0)
    ga = wp.vec3(0.0)
    gg = wp.vec3(0.0)
    cmd = wp.vec3(0.0)
    for i in range(3):
        if task.nano == 0:
            gl[i] = seed[w, i] * scale[i]
        ga[i] = seed[w, offset + i] * scale[offset + i]
        gg[i] = seed[w, offset + 3 + i] * scale[offset + 3 + i]
        cmd[i] = obs[w, offset + 6 + i] / scale[offset + 6 + i]
    if task.nano != 0:
        ga *= 0.25
    gp = wp.vec3(0.0)
    gr = wp.vec3(0.0)
    if task.sparse != 0:
        delta = wp.vec3(target[w, 0] - q[p], target[w, 1] - q[p + 1], 0.0)
        gd = wp.quat_rotate(rot, wp.vec3(seed[w, 9] * scale[9], seed[w, 10] * scale[10], 0.0))
        gp = weight * task.progress * delta / wp.max(wp.length(delta), 1.0e-6) - wp.vec3(gd[0], gd[1], 0.0)
        gr = wp.cross(gd, delta)
    else:
        err = wp.vec3(cmd[0] - lin[0], cmd[1] - lin[1], 0.0)
        yaw = cmd[2] - ang[2]
        gate = float(1.0)
        if task.g1 != 0:
            gate = wp.clamp((-gravity[2] - 0.75) * 4.0, 0.0, 1.0)
            if gate > 0.0 and gate < 1.0:
                gg[2] -= (
                    4.0
                    * weight
                    * (
                        task.angular * (ang[0] * ang[0] + ang[1] * ang[1])
                        + task.flat * (gravity[0] * gravity[0] + gravity[1] * gravity[1])
                    )
                )
        gl += 2.0 * weight * task.track * wp.exp(-wp.dot(err, err) / task.sigma2) / task.sigma2 * err
        gl += weight * wp.vec3(task.progress * cmd[0], task.progress * cmd[1], 2.0 * task.vertical * lin[2])
        ga += (
            2.0
            * weight
            * wp.vec3(
                gate * task.angular * ang[0],
                gate * task.angular * ang[1],
                task.yaw * wp.exp(-yaw * yaw / task.yaw_sigma2) * yaw / task.yaw_sigma2,
            )
        )
        gg += 2.0 * weight * gate * task.flat * wp.vec3(gravity[0], gravity[1], 0.0)
        if task.g1 != 0:
            ga[2] += weight * task.progress * cmd[2]
    dz = q[p + 2] - task.height_target
    if task.g1 != 0:
        gp[2] = 2.0 * weight * task.height * dz
        ga += wp.cross(gl, task.com[w * task.bodies])
    else:
        dz -= obs[w, 12] / scale[12]
        gp[2] = -2.0 * weight * task.height * dz * wp.exp(-dz * dz / task.height_sigma2) / task.height_sigma2
    gl = wp.quat_rotate(rot, gl)
    ga = wp.quat_rotate(rot, ga)
    gr += (
        wp.cross(gl, _vec(v, d))
        + wp.cross(ga, _vec(v, d + 3))
        + wp.cross(wp.quat_rotate(rot, gg), wp.vec3(0.0, 0.0, -1.0))
    )
    for i in range(3):
        qb[w, i] = gp[i]
        qb[w, 3 + i] = gr[i]
        vb[w, i] = gl[i]
        vb[w, 3 + i] = ga[i]


@wp.kernel(enable_backward=False)
def _seed_joints(
    task: _Task,
    q: wp.array[float],
    v: wp.array[float],
    obs: wp.array2d[float],
    actions: wp.array2d[float],
    seed: wp.array2d[float],
    scale: wp.array[float],
    qb: wp.array2d[float],
    vb: wp.array2d[float],
    out: wp.array2d[float],
):
    w, a = wp.tid()
    j = task.order[a]
    i = 6 + j
    d = w * (task.joints + 6) + i
    pos = task.pos + a
    vel = pos + task.joints
    hist = vel + task.joints
    weight = seed[w, obs.shape[1]] * task.reward_dt
    angle = q[d + w + 1]
    x = angle - task.rest[j]
    u = v[d]
    gq = seed[w, pos] * scale[pos] + 2.0 * weight * task.position * x
    gv = seed[w, vel] * scale[vel]
    if task.nano != 0:
        gv *= 0.05
    if task.g1 != 0:
        if j == 1 or j == 2 or j == 7 or j == 8:
            gq += 2.0 * weight * task.hip * x
    else:
        if a < 4:
            gq += 2.0 * weight * task.hip * angle
        gv += 2.0 * weight * task.speed * u
    out[w, hist] = -seed[w, hist]
    if a < actions.shape[1]:
        action = actions[w, a]
        clipped = task.g1 != 0 and wp.abs(action) >= 1.0
        if clipped:
            action = wp.clamp(action, -1.0, 1.0)
        rate = 2.0 * weight * task.rate * (action - obs[w, hist] / scale[hist])
        out[w, hist] -= rate / scale[hist]
        grad = seed[w, hist] * scale[hist] + rate
        if task.g1 == 0:
            torque = task.ke[j] * (task.scale * action - x) - task.kd[j] * u
            power = weight * task.energy * wp.sign(torque * u)
            gq -= power * u * task.ke[j]
            gv += power * (torque - u * task.kd[j])
            grad += power * u * task.ke[j] * task.scale
        out[w, obs.shape[1] + a] = 0.0 if clipped else grad
    qb[w, i] = gq
    vb[w, i] = gv


@wp.kernel(enable_backward=False)
def _add_swing(swing: wp.array2d[float], seed: wp.array2d[float], dt: float, q: wp.array2d[float]):
    w, i = wp.tid()
    q[w, i] += swing[w, i] * dt * seed[w, seed.shape[1] - 1]


@wp.kernel(enable_backward=False)
def _propagate(
    task: _Task,
    m: wp.array3d[float],
    k: wp.array3d[float],
    z: wp.array2d[float],
    active: wp.array2d[float],
    dt: float,
    force: wp.array2d[float],
    last: int,
    seed: wp.array2d[float],
    qb: wp.array2d[float],
    vb: wp.array2d[float],
    target_grad: wp.array2d[float],
):
    w, i = wp.tid()
    q = qb[w, i]
    v = float(0.0)
    for r in range(m.shape[1]):
        v += m[w, r, i] * z[w, r]
        q -= k[w, r, i] * z[w, r]
    if i >= 6:
        j = i - 6
        g = dt * z[w, i]
        if task.g1 != 0:
            if last != 0:
                g += 2.0 * task.torque * task.reward_dt * seed[w, seed.shape[1] - 1] * force[w, j]
            g *= active[w, j]
            q -= task.ke[j] * g
            v -= task.kd[j] * g + dt * task.passive[j] * z[w, i]
        else:
            g *= active[w, j]
        target_grad[w, j] += task.ke[j] * g
    qb[w, i] = q
    vb[w, i] = v


@wp.kernel(enable_backward=False)
def _finish(
    task: _Task,
    obs: wp.array2d[float],
    start: wp.array[float],
    actions: wp.array2d[float],
    seed: wp.array2d[float],
    scale: wp.array[float],
    qb: wp.array2d[float],
    vb: wp.array2d[float],
    target_grad: wp.array2d[float],
    out: wp.array2d[float],
):
    w, a = wp.tid()
    j = task.order[a]
    pos = task.pos + a
    vel = pos + task.joints
    out[w, pos] = qb[w, 6 + j] / scale[pos] - seed[w, pos]
    out[w, vel] = vb[w, 6 + j] / scale[vel] * (20.0 if task.nano != 0 else 1.0) - seed[w, vel]
    if a < actions.shape[1]:
        action = actions[w, a]
        target = task.rest[j] + task.scale * action
        if task.g1 == 0 or (wp.abs(action) < 1.0 and target > task.lower[j] and target < task.upper[j]):
            out[w, scale.shape[0] + a] += task.scale * target_grad[w, j]
    if a == 0:
        p = w * (task.joints + 7)
        rot = _rot(start, p)
        lin = wp.quat_rotate_inv(rot, wp.vec3(vb[w, 0], vb[w, 1], vb[w, 2]))
        ang = wp.quat_rotate_inv(rot, wp.vec3(vb[w, 3], vb[w, 4], vb[w, 5]))
        if task.g1 != 0 and task.nano == 0:
            ang += wp.cross(task.com[w * task.bodies], lin)
        offset = 3 - 3 * task.nano
        for i in range(3):
            if task.nano == 0:
                out[w, i] = lin[i] / scale[i] - seed[w, i]
            out[w, offset + i] = ang[i] * (4.0 if task.nano != 0 else 1.0) / scale[offset + i] - seed[w, offset + i]
        if task.sparse != 0:
            # At fixed target, a change in relative position is the negative
            # root displacement. Include the starting distance in progress.
            g = wp.quat_rotate_inv(rot, wp.vec3(qb[w, 0], qb[w, 1], 0.0))
            delta = wp.vec3(obs[w, 9] / scale[9], obs[w, 10] / scale[10], 0.0)
            g -= task.progress * seed[w, scale.shape[0]] * delta / wp.max(wp.length(delta), 1.0e-6)
            for i in range(2):
                out[w, 9 + i] = -g[i] / scale[9 + i] - seed[w, 9 + i]


@wp.kernel(enable_backward=False)
def _swing(
    jac: wp.array3d[float],
    pose: wp.array[wp.transform],
    com: wp.array[wp.vec3],
    contacts: wp.array2d[float],
    left: int,
    right: int,
    desired: float,
    weight: float,
    result: wp.array2d[float],
):
    w, i = wp.tid()
    g = float(0.0)
    for foot in range(2):
        if contacts[w, foot] < 0.5:
            link = left if foot == 0 else right
            body = w * (jac.shape[1] / 6) + link
            origin = wp.transform_get_translation(pose[body])
            r = origin - wp.transform_point(pose[body], com[body])
            g += 2.0 * weight * (origin[2] - desired) * _column(jac, w, link, i, r)[2]
    result[w, i] = g


class LeggedAdjoint(ReducedAdjoint):
    """Linearize a reduced position-driven ANYmal or explicit-torque G1."""

    def __init__(self, env, horizon):
        c = env.config
        if not isinstance(env, (EnvAnymalPhoenX, EnvG1PhoenX)) or c.joint_mode != "reduced":
            raise ValueError("Implicit gradients require reduced Ant, ANYmal or G1")
        g1 = isinstance(env, EnvG1PhoenX)
        if g1 and (c.actuation_model != "explicit_torque" or c.reward_mode != "nanog1_dense"):
            raise ValueError("Implicit G1 requires explicit_torque with nanog1_dense reward")
        super().__init__(env, horizon, c.ground_friction if g1 else 0.75)
        self.drive_bound = env.solver._reduced_articulation.system.joint_drive_bound
        self.solved = True
        # Approximate loaded contacts as stiff constraints. This finite
        # penalty in kg keeps the per-world system positive definite.
        self.penalty = 32.0
        self.swing = [wp.empty_like(self.qbar) for _ in self.frames] if g1 and c.w_gait_swing else None
        task = _Task()
        task.g1 = int(g1)
        task.joints = env.action_dim
        task.bodies = env.body_stride
        task.rest = env.default_joint_pos
        task.scale = c.action_scale
        task.com = env.model.body_com
        if g1:
            task.nano = int(c.observation_mode == "nanog1")
            task.pos = 9 if task.nano else 12
            task.order = wp.array(list(range(env.action_dim)), dtype=int, device=env.device)
            task.ke = env.actuator_force_kp
            task.kd = env.actuator_force_kd
            task.passive = env.passive_damping
            task.effort_lower = env.actuator_force_lower
            task.effort_upper = env.actuator_force_upper
            task.lower = env.ctrl_lower
            task.upper = env.ctrl_upper
            task.reward_dt = c.frame_dt
            task.track = c.w_track_lin
            task.yaw = c.w_track_ang
            task.sigma2 = task.yaw_sigma2 = 0.25
            task.progress = c.w_command_progress
            task.vertical = c.w_lin_vel_z
            task.angular = c.w_ang_vel_xy
            task.flat = c.w_orientation
            task.rate = c.w_action_rate
            task.torque = c.w_torque
            task.height = c.w_base_height
            task.height_target = c.base_height_target
            task.hip = c.w_gait_hip
        else:
            task.pos = 13
            task.order = env.lab_to_mujoco
            task.sparse = int(c.reward_mode == "sparse_target")
            task.ke = env.model.joint_target_ke[6 : 6 + env.action_dim]
            task.kd = env.model.joint_target_kd[6 : 6 + env.action_dim]
            task.reward_dt = 1.0
            task.track = c.lin_vel_reward_scale
            task.yaw = c.yaw_rate_reward_scale
            task.sigma2 = max(1.0e-6, c.lin_vel_tracking_sigma**2)
            task.yaw_sigma2 = max(1.0e-6, c.yaw_rate_tracking_sigma**2)
            task.progress = c.target_progress_reward_scale if task.sparse else c.forward_progress_reward_scale
            task.vertical = c.z_vel_reward_scale
            task.angular = c.ang_vel_reward_scale
            task.flat = c.flat_orientation_reward_scale
            task.rate = 0.0 if task.sparse else c.action_rate_reward_scale
            task.height = c.base_height_reward_scale
            task.height_target = c.target_base_height
            task.height_sigma2 = max(1.0e-6, c.base_height_tracking_sigma**2)
            task.hip = c.hip_abduction_reward_scale
            task.position = c.joint_position_reward_scale
            task.speed = 0.0 if task.sparse else c.joint_speed_reward_scale
            task.energy = c.energy_reward_scale
        self.task = task
        self.active = [wp.empty_like(env.current_actions) for _ in self.data]
        self.target_grad = wp.empty_like(env.current_actions)
        self.force = [wp.empty_like(env.current_actions) for _ in self.frames] if g1 else None
        self.targets = [wp.empty_like(env.target_position) for _ in self.frames] if task.sparse else None

    def record(self, t, substep):
        super().record(t, substep)
        env = self.env
        if substep == self.steps:
            if self.swing is not None:
                # Freeze the foot contact indicators and evaluate the foot
                # height Jacobian at the last substep's linearization.
                wp.launch(
                    _swing,
                    dim=self.qbar.shape,
                    inputs=[
                        self.jac,
                        env.state_0.body_q,
                        env.model.body_com,
                        env.foot_contacts,
                        env._left_foot_body_local,
                        env._right_foot_body_local,
                        env.config.gait_foot_height,
                        env.config.w_gait_swing,
                        self.swing[t],
                    ],
                    device=env.device,
                )
            if self.force is not None:
                wp.copy(self.force[t], env.actuator_force)
            if self.targets is not None:
                wp.copy(self.targets[t], env.target_position)
            return
        index = t * self.steps + substep
        _, h, k = self.data[index]
        wp.launch(
            _drive,
            dim=env.current_actions.shape,
            inputs=[
                self.task,
                self.dt,
                env.state_0.joint_q,
                env.state_0.joint_qd,
                env.control.joint_target_q,
                self.drive_bound,
                env.model.joint_limit_lower,
                env.model.joint_limit_upper,
                h,
                k,
                self.active[index],
            ],
            device=env.device,
        )

    def backward(self, t, obs, actions, rewards, dones, seed, scale, out):
        env = self.env
        start, end, v = self.frames[t]
        out.zero_()
        self.target_grad.zero_()
        target = self.targets[t] if self.targets is not None else env.target_position
        force = self.force[t] if self.force is not None else env.current_actions
        wp.launch(
            _seed_root,
            dim=self.b,
            inputs=[self.task, end, v, obs, seed, scale, target, self.qbar, self.vbar],
            device=env.device,
        )
        wp.launch(
            _seed_joints,
            dim=env.current_actions.shape,
            inputs=[self.task, end, v, obs, actions, seed, scale, self.qbar, self.vbar, out],
            device=env.device,
        )
        if self.swing is not None:
            wp.launch(
                _add_swing,
                dim=self.qbar.shape,
                inputs=[self.swing[t], seed, self.task.reward_dt, self.qbar],
                device=env.device,
            )
        for sub in reversed(range(self.steps)):
            index = t * self.steps + sub
            m, h, k = self.data[index]
            wp.launch_tiled(
                self.solve,
                dim=self.b,
                inputs=[h, self.qbar, self.vbar, self.dt, self.z],
                block_dim=32,
                device=env.device,
            )
            wp.launch(
                _propagate,
                dim=self.z.shape,
                inputs=[
                    self.task,
                    m,
                    k,
                    self.z,
                    self.active[index],
                    self.dt,
                    force,
                    int(sub == self.steps - 1),
                    seed,
                    self.qbar,
                    self.vbar,
                    self.target_grad,
                ],
                device=env.device,
            )
        wp.launch(
            _finish,
            dim=env.current_actions.shape,
            inputs=[self.task, obs, start, actions, seed, scale, self.qbar, self.vbar, self.target_grad, out],
            device=env.device,
        )
