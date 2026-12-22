# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Frozen-geometry implicit backward model for the reduced PhoenX Ant.

Linearize each substep as H dv' = M dv - K dq + dt d(torque),
dq' = dq + dt dv'. H includes implicit damping and regularized contact
constraints. K includes joint limits and normal gap stabilization. The
adjoint solves H.T z = v_bar + dt q_bar with one Cholesky solve per world.
This approximates the local response, not the individual PGS iterates.
"""

from __future__ import annotations

import warp as wp

import newton

from .ant import EnvAntPhoenX


@wp.kernel(enable_backward=False)
def _system(
    mass: wp.array3d[float],
    q: wp.array[float],
    v: wp.array[float],
    damping: wp.array[float],
    lower: wp.array[float],
    upper: wp.array[float],
    ke: wp.array[float],
    kd: wp.array[float],
    dt: float,
    h: wp.array3d[float],
    k: wp.array3d[float],
):
    w, i, j = wp.tid()
    x = mass[w, i, j]
    y = float(0.0)
    if i == j and i >= 6:
        dof = w * 14 + i
        pos = q[w * 15 + i + 1]
        pred = pos + dt * v[dof]
        x += dt * damping[dof]
        if wp.min(pos, pred) < lower[dof] or wp.max(pos, pred) > upper[dof]:
            y = dt * ke[dof]
            x += dt * (kd[dof] + y)
    h[w, i, j] = x
    k[w, i, j] = y


@wp.func
def _column(jac: wp.array3d[float], w: int, link: int, i: int, r: wp.vec3):
    row = link * 6
    linear = wp.vec3(jac[w, row, i], jac[w, row + 1, i], jac[w, row + 2, i])
    angular = wp.vec3(jac[w, row + 3, i], jac[w, row + 4, i], jac[w, row + 5, i])
    return linear + wp.cross(angular, r)


@wp.kernel(enable_backward=False)
def _contact(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    com: wp.array[wp.vec3],
    distance: wp.array[float],
    p0: wp.array[wp.vec3],
    p1: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    jac: wp.array3d[float],
    dt: float,
    mu: float,
    h: wp.array3d[float],
    k: wp.array3d[float],
):
    c, i = wp.tid()
    if c >= count[0]:
        return
    # Ant has no self collisions. Orient the normal from the plane toward the body.
    body = shape_body[shape1[c]]
    point = p1[c]
    n = normal[c]
    if body < 0:
        body = shape_body[shape0[c]]
        point = p0[c]
        n = -n
    if body < 0:
        return
    r = point - wp.transform_point(body_q[body], com[body])
    twist = body_qd[body]
    velocity = wp.spatial_top(twist) + wp.cross(wp.spatial_bottom(twist), r)
    speed = wp.dot(n, velocity)
    if distance[c] + dt * wp.min(speed, 0.0) > 0.0:
        return
    # Quadratic normal compliance and a smooth loss of tangential stiffness
    # with slip. Coefficients are frozen for this linearization.
    slip = velocity - speed * n
    tangent = mu * 0.2 / wp.sqrt(1.0 + 25.0 * wp.dot(slip, slip))
    w = body / 9
    link = body % 9
    a = _column(jac, w, link, i, r)
    an = wp.dot(a, n)
    for j in range(14):
        b = _column(jac, w, link, j, r)
        nn = an * wp.dot(b, n)
        wp.atomic_add(h, w, i, j, nn + tangent * (wp.dot(a, b) - nn))
        wp.atomic_add(k, w, i, j, (0.2 / dt) * nn)


@wp.kernel(enable_backward=False)
def _solve(h: wp.array3d[float], qbar: wp.array2d[float], vbar: wp.array2d[float], dt: float, z: wp.array2d[float]):
    w = wp.tid()
    a = wp.tile_load(h[w], shape=(14, 14))
    g = wp.tile_load(vbar[w], shape=(14,))
    q = wp.tile_load(qbar[w], shape=(14,))
    rhs = g + q * dt
    wp.tile_store(z[w], wp.tile_cholesky_solve(wp.tile_cholesky(a), rhs))


@wp.kernel(enable_backward=False)
def _propagate(
    m: wp.array3d[float],
    k: wp.array3d[float],
    z: wp.array2d[float],
    action: wp.array2d[float],
    gain: float,
    qbar: wp.array2d[float],
    vbar: wp.array2d[float],
    out: wp.array2d[float],
):
    w, i = wp.tid()
    v = float(0.0)
    q = qbar[w, i]
    for j in range(14):
        v += m[w, j, i] * z[w, j]
        q -= k[w, j, i] * z[w, j]
    vbar[w, i] = v
    qbar[w, i] = q
    if i >= 6 and wp.abs(action[w, i - 6]) < 1.0:
        out[w, 34 + i - 6] += gain * z[w, i]


@wp.func
def _rotation(q: wp.array[float], w: int):
    i = 15 * w + 3
    return wp.quat(q[i], q[i + 1], q[i + 2], q[i + 3])


@wp.kernel(enable_backward=False)
def _seed(
    q: wp.array[float],
    v: wp.array[float],
    obs: wp.array2d[float],
    act: wp.array2d[float],
    seed: wp.array2d[float],
    scale: wp.array[float],
    reward: wp.array[float],
    done: wp.array[float],
    termination: float,
    forward: float,
    vertical: float,
    angular: float,
    control: float,
    rate: float,
    qbar: wp.array2d[float],
    vbar: wp.array2d[float],
    out: wp.array2d[float],
):
    w = wp.tid()
    rot = _rotation(q, w)
    weight = seed[w, 34]
    if done[w] > 0.5 and reward[w] == termination:
        weight = 0.0
    lin = wp.vec3(v[14 * w], v[14 * w + 1], v[14 * w + 2])
    ang = wp.quat_rotate_inv(rot, wp.vec3(v[14 * w + 3], v[14 * w + 4], v[14 * w + 5]))
    gl = wp.vec3(0.0)
    ga = wp.vec3(0.0)
    gg = wp.vec3(0.0)
    for j in range(3):
        gl[j] = seed[w, 1 + j] * scale[1 + j]
        ga[j] = seed[w, 4 + j] * scale[4 + j]
        gg[j] = seed[w, 7 + j] * scale[7 + j]
    ga -= 2.0 * weight * angular * wp.vec3(ang[0], 0.0, ang[2])
    gl = wp.quat_rotate(rot, gl)
    ga = wp.quat_rotate(rot, ga)
    # Local world rotation vector, with the observation frame held fixed at input.
    gr = (
        wp.cross(gl, lin)
        + wp.cross(ga, wp.quat_rotate(rot, ang))
        + wp.cross(wp.quat_rotate(rot, gg), wp.vec3(0.0, -1.0, 0.0))
    )
    gl += weight * wp.vec3(forward, -2.0 * vertical * lin[1], 0.0)
    for j in range(3):
        qbar[w, j] = 0.0
        qbar[w, j + 3] = gr[j]
        vbar[w, j] = gl[j]
        vbar[w, j + 3] = ga[j]
    qbar[w, 1] = seed[w, 0] * scale[0]
    for j in range(8):
        qbar[w, 6 + j] = seed[w, 10 + j] * scale[10 + j]
        vbar[w, 6 + j] = seed[w, 18 + j] * scale[18 + j]
        a = act[w, j]
        dr = 2.0 * weight * rate * (a - obs[w, 26 + j] / scale[26 + j])
        out[w, 26 + j] = dr / scale[26 + j] - seed[w, 26 + j]
        out[w, 34 + j] = seed[w, 26 + j] * scale[26 + j] - 2.0 * weight * control * a - dr


@wp.kernel(enable_backward=False)
def _finish(
    q: wp.array[float],
    qbar: wp.array2d[float],
    vbar: wp.array2d[float],
    seed: wp.array2d[float],
    scale: wp.array[float],
    out: wp.array2d[float],
):
    # Trainer adds the residual identity term. Pass gravity through unchanged.
    w = wp.tid()
    rot = _rotation(q, w)
    out[w, 0] = qbar[w, 1] / scale[0] - seed[w, 0]
    for group in range(2):
        i = group * 3
        v = wp.quat_rotate_inv(rot, wp.vec3(vbar[w, i], vbar[w, i + 1], vbar[w, i + 2]))
        for j in range(3):
            out[w, 1 + i + j] = v[j] / scale[1 + i + j] - seed[w, 1 + i + j]
    for j in range(3):
        out[w, 7 + j] = 0.0
    for j in range(8):
        out[w, 10 + j] = qbar[w, 6 + j] / scale[10 + j] - seed[w, 10 + j]
        out[w, 18 + j] = vbar[w, 6 + j] / scale[18 + j] - seed[w, 18 + j]


class AntAdjoint:
    """Per-window storage and launches, created only on explicit opt-in."""

    def __init__(self, env, horizon):
        if (
            not isinstance(env, EnvAntPhoenX)
            or env.config.joint_mode != "reduced"
            or env.config.task_profile != "legacy"
        ):
            raise ValueError("The implicit adjoint requires reduced legacy Ant")
        self.env = env
        m = env.model
        b = env.world_count
        self.b = b
        self.steps = env.config.sim_substeps
        self.dt = env.config.frame_dt / self.steps

        def alloc(*shape, dtype=float):
            return wp.empty(shape, dtype=dtype, device=env.device)

        self.frames = [(alloc(15 * b), alloc(15 * b), alloc(14 * b)) for _ in range(horizon)]
        self.data = [(alloc(b, 14, 14), alloc(b, 14, 14), alloc(b, 14, 14)) for _ in range(horizon * self.steps)]
        self.jac = alloc(b, 54, 14)
        self.s = alloc(m.joint_dof_count, dtype=wp.spatial_vector)
        self.inertia = alloc(m.body_count, dtype=wp.spatial_matrix)
        cap = env.contacts.rigid_contact_max
        self.distance = alloc(cap)
        self.p0 = alloc(cap, dtype=wp.vec3)
        self.p1 = alloc(cap, dtype=wp.vec3)
        self.qbar, self.vbar, self.z = alloc(b, 14), alloc(b, 14), alloc(b, 14)

    def record(self, t, substep):
        env = self.env
        m, state, c = env.model, env.state_0, env.contacts
        if substep == 0:
            wp.copy(self.frames[t][0], state.joint_q)
        if substep == self.steps:
            wp.copy(self.frames[t][1], state.joint_q)
            wp.copy(self.frames[t][2], state.joint_qd)
            return
        mass, h, k = self.data[t * self.steps + substep]
        newton.eval_jacobian(m, state, J=self.jac, joint_S_s=self.s)
        newton.eval_mass_matrix(m, state, H=mass, body_I_s=self.inertia, joint_S_s=self.s)
        newton.eval_rigid_contact_kinematics(
            m, state, c, out_distance=self.distance, out_point0_world=self.p0, out_point1_world=self.p1
        )
        wp.launch(
            _system,
            dim=mass.shape,
            inputs=[
                mass,
                state.joint_q,
                state.joint_qd,
                m.joint_damping,
                m.joint_limit_lower,
                m.joint_limit_upper,
                m.joint_limit_ke,
                m.joint_limit_kd,
                self.dt,
                h,
                k,
            ],
            device=env.device,
        )
        wp.launch(
            _contact,
            dim=(c.rigid_contact_max, 14),
            inputs=[
                c.rigid_contact_count,
                c.rigid_contact_shape0,
                c.rigid_contact_shape1,
                m.shape_body,
                state.body_q,
                state.body_qd,
                m.body_com,
                self.distance,
                self.p0,
                self.p1,
                c.rigid_contact_normal,
                self.jac,
                self.dt,
                env.config.ground_friction,
                h,
                k,
            ],
            device=env.device,
        )

    def backward(self, t, obs, actions, rewards, dones, seed, scale, out):
        c = self.env.config
        device = self.env.device
        start, end, v = self.frames[t]
        wp.launch(
            _seed,
            dim=self.b,
            inputs=[
                end,
                v,
                obs,
                actions,
                seed,
                scale,
                rewards,
                dones,
                c.termination_reward,
                c.forward_reward_weight,
                c.vertical_cost_weight,
                c.angular_cost_weight,
                c.ctrl_cost_weight,
                c.action_rate_cost_weight,
                self.qbar,
                self.vbar,
                out,
            ],
            device=device,
        )
        for substep in reversed(range(self.steps)):
            mass, h, k = self.data[t * self.steps + substep]
            wp.launch_tiled(
                _solve, dim=self.b, inputs=[h, self.qbar, self.vbar, self.dt, self.z], block_dim=32, device=device
            )
            wp.launch(
                _propagate,
                dim=(self.b, 14),
                inputs=[mass, k, self.z, actions, self.dt * c.torque_limit, self.qbar, self.vbar, out],
                device=device,
            )
        wp.launch(_finish, dim=self.b, inputs=[start, self.qbar, self.vbar, seed, scale, out], device=device)
