# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Task-specific derivatives for reduced legacy Ant."""

from __future__ import annotations

import warp as wp

from .ant import EnvAntPhoenX
from .reduced_adjoint import ReducedAdjoint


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


class AntAdjoint(ReducedAdjoint):
    """Per-window storage and launches, created only on explicit opt-in."""

    def __init__(self, env, horizon):
        if (
            not isinstance(env, EnvAntPhoenX)
            or env.config.joint_mode != "reduced"
            or env.config.task_profile != "legacy"
        ):
            raise ValueError("The implicit adjoint requires reduced legacy Ant")
        super().__init__(env, horizon, env.config.ground_friction)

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
                self.solve, dim=self.b, inputs=[h, self.qbar, self.vbar, self.dt, self.z], block_dim=32, device=device
            )
            wp.launch(
                _propagate,
                dim=(self.b, 14),
                inputs=[mass, k, self.z, actions, self.dt * c.torque_limit, self.qbar, self.vbar, out],
                device=device,
            )
        wp.launch(_finish, dim=self.b, inputs=[start, self.qbar, self.vbar, seed, scale, out], device=device)
