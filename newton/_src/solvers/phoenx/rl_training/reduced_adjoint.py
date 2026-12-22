# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Frozen-geometry implicit backward model for reduced PhoenX articulations.

Linearize each substep as H dv' = M dv - K dq + dt d(torque),
dq' = dq + dt dv'. H includes implicit damping and regularized contact
constraints. K includes joint limits and normal gap stabilization. The
adjoint solves H.T z = v_bar + dt q_bar with one Cholesky solve per world.
This approximates the local response, not the individual PGS iterates.
"""

from __future__ import annotations

from functools import lru_cache

import warp as wp

import newton

from ..constraints.contact_container import ContactContainer, cc_get_normal_lambda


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
        dof = w * mass.shape[1] + i
        pos = q[w * (mass.shape[1] + 1) + i + 1]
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
    solved: int,
    contacts: ContactContainer,
    penalty: float,
    h: wp.array3d[float],
    k: wp.array3d[float],
):
    c, i = wp.tid()
    if c >= count[0]:
        return
    # The supported environments disable self collisions. Orient the normal from the plane toward the body.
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
    if solved != 0:
        if cc_get_normal_lambda(contacts, c) <= 0.0:
            return
    elif distance[c] + dt * wp.min(speed, 0.0) > 0.0:
        return
    # Quadratic normal compliance and a smooth loss of tangential stiffness
    # with slip. Coefficients are frozen for this linearization.
    slip = velocity - speed * n
    tangent = mu * 0.2 / wp.sqrt(1.0 + 25.0 * wp.dot(slip, slip))
    links = jac.shape[1] / 6
    w = body / links
    link = body % links
    a = _column(jac, w, link, i, r)
    an = wp.dot(a, n)
    for j in range(h.shape[1]):
        b = _column(jac, w, link, j, r)
        nn = an * wp.dot(b, n)
        wp.atomic_add(h, w, i, j, penalty * (nn + tangent * (wp.dot(a, b) - nn)))
        wp.atomic_add(k, w, i, j, penalty * (0.2 / dt) * nn)


@lru_cache
def _make_solve(size):
    """Specialize the register tile dimensions once per robot."""

    @wp.kernel(enable_backward=False, module="unique")
    def _solve(h: wp.array3d[float], qbar: wp.array2d[float], vbar: wp.array2d[float], dt: float, z: wp.array2d[float]):
        w = wp.tid()
        a = wp.tile_load(h[w], shape=(size, size))
        g = wp.tile_load(vbar[w], shape=(size,))
        q = wp.tile_load(qbar[w], shape=(size,))
        rhs = g + q * dt
        wp.tile_store(z[w], wp.tile_cholesky_solve(wp.tile_cholesky(a), rhs))

    return _solve


class ReducedAdjoint:
    """Record mass and tangent matrices for one floating robot per world."""

    def __init__(self, env, horizon, friction):
        self.friction = friction
        self.solved = False
        self.penalty = 1.0
        n = env.dof_stride
        self.solve = _make_solve(n)
        self.env = env
        m = env.model
        b = env.world_count
        self.b = b
        self.steps = env.config.sim_substeps
        self.dt = env.config.frame_dt / self.steps

        def alloc(*shape, dtype=float):
            return wp.empty(shape, dtype=dtype, device=env.device)

        self.frames = [(alloc((n + 1) * b), alloc((n + 1) * b), alloc(n * b)) for _ in range(horizon)]
        self.data = [(alloc(b, n, n), alloc(b, n, n), alloc(b, n, n)) for _ in range(horizon * self.steps)]
        self.jac = alloc(b, 6 * (m.body_count // b), n)
        self.s = alloc(m.joint_dof_count, dtype=wp.spatial_vector)
        self.inertia = alloc(m.body_count, dtype=wp.spatial_matrix)
        cap = env.contacts.rigid_contact_max
        self.distance = alloc(cap)
        self.p0 = alloc(cap, dtype=wp.vec3)
        self.p1 = alloc(cap, dtype=wp.vec3)
        self.qbar, self.vbar, self.z = alloc(b, n), alloc(b, n), alloc(b, n)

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
            dim=(c.rigid_contact_max, env.dof_stride),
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
                self.friction,
                int(self.solved),
                env.solver.world._contact_container,
                self.penalty,
                h,
                k,
            ],
            device=env.device,
        )
