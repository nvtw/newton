# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A payload pinched by two prismatic fingers must hold still by static friction alone.

Each world holds one case: a palm on a driven vertical prismatic lift joint carries
two prismatic fingers that squeeze a payload with a known normal force ``N`` per
finger. The palm lifts the payload off the ground and holds it in the air. The
payload's slip relative to the mean of its fingers is the measured quantity.

Coulomb friction holds the payload when ``2 mu N >= m g``. With the grip margin
``s = 2 mu N / (m g)`` above one the slip must stay below a small bound however long
the hold lasts; below one the payload must slide down at the kinetic rate
``a = g (1 - s)``.
"""

from __future__ import annotations

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.phoenx.tests._test_helpers import require_cuda_graph_capture

_G = 9.81
_FPS = 60
_HALF = 0.04  # payload half width [m]
_PAD = (0.01, 0.03, 0.025)  # finger pad half extents [m]
_FINGER_MASS = 0.1
_PALM_MASS = 1.0
_PALM_DROP = 0.1  # palm height above the fingers [m]
_LIFT = 0.2  # lift height [m]
_CLOSE = 0.5  # finger closing time before the lift [s]
_LIFT_TIME = 1.0  # lift duration [s]
_POSITION_KE = 2000.0  # finger drive stiffness [N/m] of position-driven grips


def _octagonal_prism(radius: float, half_height: float) -> newton.Mesh:
    """Return a convex octagonal prism whose side faces are ``radius`` from its axis, two of them normal to x."""
    corner = radius / math.cos(math.pi / 8.0)
    vertices = [
        (corner * math.cos(math.pi / 8.0 + k * math.pi / 4.0), corner * math.sin(math.pi / 8.0 + k * math.pi / 4.0), z)
        for z in (-half_height, half_height)
        for k in range(8)
    ]
    indices = []
    for k in range(8):
        a, b = k, (k + 1) % 8
        indices += [a, b, 8 + b, a, 8 + b, 8 + a]
    for k in range(1, 7):
        indices += [0, k + 1, k, 8, 8 + k, 8 + k + 1]
    return newton.Mesh(np.asarray(vertices, dtype=np.float32), np.asarray(indices, dtype=np.int32))


def _add_gripper_world(builder: newton.ModelBuilder, shape: str, mass: float, mu: float, margin: float, drive: str):
    """Add one gripper and payload; return (payload, palm, lift joint, finger joints, finger normal force)."""
    force = margin * mass * _G / (2.0 * mu)
    material = newton.ModelBuilder.ShapeConfig(density=0.0, mu=mu)
    no_collision = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False)
    inertia = wp.mat33(np.eye(3) * mass * (2.0 * _HALF) ** 2 / 6.0)
    payload = builder.add_body(xform=wp.transform((0.0, 0.0, _HALF), wp.quat_identity()), mass=mass, inertia=inertia)
    if shape == "box":
        builder.add_shape_box(payload, hx=_HALF, hy=_HALF, hz=_HALF, cfg=material)
    elif shape == "cylinder":
        builder.add_shape_cylinder(payload, radius=_HALF, half_height=_HALF, cfg=material)
    elif shape == "sphere":
        builder.add_shape_sphere(payload, radius=_HALF, cfg=material)
    else:
        builder.add_shape_convex_hull(payload, mesh=_octagonal_prism(_HALF, _HALF), cfg=material)

    palm_z = _HALF + _PALM_DROP
    palm = builder.add_link(
        xform=wp.transform((0.0, 0.0, palm_z), wp.quat_identity()), mass=_PALM_MASS, inertia=wp.mat33(np.eye(3) * 1e-2)
    )
    builder.add_shape_box(palm, hx=0.08, hy=0.03, hz=0.01, cfg=no_collision)
    total = _PALM_MASS + 2.0 * _FINGER_MASS + mass
    lift_ke = 2.0e4 * total
    joints = [
        builder.add_joint_prismatic(
            parent=-1,
            child=palm,
            axis=(0.0, 0.0, 1.0),
            parent_xform=wp.transform((0.0, 0.0, palm_z), wp.quat_identity()),
            target_ke=lift_ke,
            target_kd=2.0 * math.sqrt(lift_ke * total),
            actuator_mode=newton.JointTargetMode.POSITION_VELOCITY,
        )
    ]
    for side in (-1.0, 1.0):
        x = side * (_HALF + _PAD[0] + 5.0e-4)
        finger = builder.add_link(
            xform=wp.transform((x, 0.0, _HALF), wp.quat_identity()),
            mass=_FINGER_MASS,
            inertia=wp.mat33(np.eye(3) * 1e-4),
        )
        builder.add_shape_box(finger, hx=_PAD[0], hy=_PAD[1], hz=_PAD[2], cfg=material)
        if drive == "mimic" and side > 0.0:
            actuation = {"actuator_mode": newton.JointTargetMode.NONE}
        elif drive == "position":
            actuation = {
                "target_ke": _POSITION_KE,
                "target_kd": 2.0 * math.sqrt(_POSITION_KE * _FINGER_MASS),
                "actuator_mode": newton.JointTargetMode.POSITION,
            }
        else:
            actuation = {"actuator_mode": newton.JointTargetMode.EFFORT}
        joints.append(
            builder.add_joint_prismatic(
                parent=palm,
                child=finger,
                axis=(1.0, 0.0, 0.0),
                parent_xform=wp.transform((x, 0.0, -_PALM_DROP), wp.quat_identity()),
                **actuation,
            )
        )
    builder.add_articulation(joints)
    if drive == "mimic":
        builder.set_joint_mimic(joints[2], joints[1], coeffs=(0.0, -1.0))
    return payload, palm, joints[0], joints[1:], force


@wp.kernel(enable_backward=False)
def _lift_setpoint_kernel(
    clock: wp.array[wp.float32],
    start: wp.float32,
    duration: wp.float32,
    height: wp.float32,
    target_index: wp.array[wp.int32],
    dof_index: wp.array[wp.int32],
    target_q: wp.array[wp.float32],
    target_qd: wp.array[wp.float32],
):
    """Command a cosine lift profile ``height (1 - cos(pi u)) / 2`` with its velocity, ``u = (t - start) / duration``."""
    world = wp.tid()
    u = wp.clamp((clock[0] - start) / duration, 0.0, 1.0)
    speed = wp.float32(0.0)
    if u > 0.0 and u < 1.0:
        speed = 0.5 * height * wp.pi / duration * wp.sin(wp.pi * u)
    target_q[target_index[world]] = 0.5 * height * (1.0 - wp.cos(wp.pi * u))
    target_qd[dof_index[world]] = speed


@wp.kernel(enable_backward=False)
def _advance_clock_kernel(clock: wp.array[wp.float32], dt: wp.float32):
    clock[0] = clock[0] + dt


class _GripperScene:
    """Several gripper worlds stepped by one captured CUDA graph.

    The fingers close for ``_CLOSE`` seconds, the palm then lifts ``_LIFT`` along a
    cosine profile over ``_LIFT_TIME`` seconds (peak acceleration about 1 m/s^2),
    and holds. The lift setpoint is computed on the device, so the whole run
    replays one graph.
    """

    def __init__(self, cases, *, drive="force", substeps=4, iterations=8, **solver_kwargs):
        device = require_cuda_graph_capture("PhoenX gripper tests")
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        worlds = []
        for shape, mass, mu, margin in cases:
            builder.begin_world()
            worlds.append(_add_gripper_world(builder, shape, mass, mu, margin, drive))
            builder.end_world()
        self.model = builder.finalize(device=device)
        kwargs = {"substeps": substeps, "solver_iterations": iterations, "velocity_iterations": 1}
        kwargs.update(solver_kwargs)
        if kwargs.get("joint_mode") == "maximal_pgs":
            kwargs.setdefault("step_layout", "single_world")
        self.solver = newton.solvers.SolverPhoenX(self.model, **kwargs)
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.contacts = self.model._collision_pipeline.contacts()
        self.dt = 1.0 / _FPS
        self.time = 0.0
        self.payload = np.array([w[0] for w in worlds])
        self.palm = np.array([w[1] for w in worlds])
        self.fingers = np.array([[self.model.joint_child.numpy()[j] for j in w[3]] for w in worlds])
        self.normal_force = np.array([w[4] for w in worlds])
        self._finger_joints = [w[3] for w in worlds]
        qd_start = self.model.joint_qd_start.numpy()
        target_start = self.model.joint_target_q_start.numpy()
        self._lift_targets = wp.array([target_start[w[2]] for w in worlds], dtype=wp.int32, device=device)
        self._lift_dofs = wp.array([qd_start[w[2]] for w in worlds], dtype=wp.int32, device=device)
        target = self.model.joint_target_q.numpy().copy()
        effort = np.zeros(self.model.joint_dof_count, dtype=np.float32)
        for _payload, _palm, _lift, (left, right), force in worlds:
            left_dof, right_dof = qd_start[left], qd_start[right]
            if drive == "position":
                push = 5.0e-4 + force / _POSITION_KE
                target[target_start[left]], target[target_start[right]] = push, -push
            elif drive == "mimic":
                # The leader closes both fingers through the mimic row: each takes half its force.
                effort[left_dof] = 2.0 * force
            else:
                effort[left_dof], effort[right_dof] = force, -force
        self.control.joint_f.assign(effort)
        self.control.joint_target_q.assign(target)
        self._clock = wp.zeros(1, dtype=wp.float32, device=device)
        self._graph = None

    def _step_pair(self):
        for _ in range(2):
            wp.launch(
                _lift_setpoint_kernel,
                dim=len(self.payload),
                inputs=[
                    self._clock,
                    _CLOSE,
                    _LIFT_TIME,
                    _LIFT,
                    self._lift_targets,
                    self._lift_dofs,
                    self.control.joint_target_q,
                    self.control.joint_target_qd,
                ],
                device=self.model.device,
            )
            self.state_0.clear_forces()
            self.solver.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.dt)
            self.state_0, self.state_1 = self.state_1, self.state_0
            wp.launch(_advance_clock_kernel, dim=1, inputs=[self._clock, self.dt], device=self.model.device)

    def advance(self, seconds: float):
        """Advance by ``seconds``, rounded to whole frame pairs."""
        pairs = max(1, round(seconds * _FPS / 2.0))
        self.time += 2.0 * pairs * self.dt
        if self._graph is None:
            self._step_pair()
            with wp.ScopedCapture(device=self.model.device) as capture:
                self._step_pair()
            self._graph = capture.graph
            pairs -= 2
        for _ in range(max(0, pairs)):
            wp.capture_launch(self._graph)

    def grip_and_lift(self):
        """Close the fingers, lift the payload, and let the lift settle for 0.5 s."""
        self.advance(_CLOSE + _LIFT_TIME + 0.5)

    def slip(self) -> np.ndarray:
        """Payload position relative to the mean of its fingers [m], one row per world."""
        q = self.state_0.body_q.numpy().astype(np.float64)
        return q[self.payload, :3] - q[self.fingers, :3].mean(axis=1)

    def slip_velocity(self) -> np.ndarray:
        """Payload linear velocity relative to the mean of its fingers [m/s], one row per world."""
        qd = self.state_0.body_qd.numpy().astype(np.float64)
        return qd[self.payload, :3] - qd[self.fingers, :3].mean(axis=1)

    def payload_turn(self) -> np.ndarray:
        """Rotation angle [rad] of each payload relative to its palm."""
        q = self.state_0.body_q.numpy().astype(np.float64)
        dot = np.abs(np.sum(q[self.payload, 3:7] * q[self.palm, 3:7], axis=1))
        return 2.0 * np.arccos(np.clip(dot, -1.0, 1.0))

    def payload_height(self) -> np.ndarray:
        return self.state_0.body_q.numpy()[self.payload, 2].astype(np.float64)

    def set_grip_margin(self, cases, drive: str = "force"):
        """Set the finger effort of each world to the grip margin of its case."""
        qd_start = self.model.joint_qd_start.numpy()
        effort = np.zeros(self.model.joint_dof_count, dtype=np.float32)
        for world, (_shape, mass, mu, margin) in enumerate(cases):
            force = margin * mass * _G / (2.0 * mu)
            left, right = self._finger_joints[world]
            if drive == "mimic":
                effort[qd_start[left]] = 2.0 * force
            else:
                effort[qd_start[left]], effort[qd_start[right]] = force, -force
        self.control.joint_f.assign(effort)


# Shapes, masses [kg], friction coefficients and grip margins s = 2 mu N / (m g) of one firm-grip campaign.
_FIRM = [(shape, mass, 0.8, 3.0) for shape in ("box", "cylinder", "sphere", "hull") for mass in (0.05, 2.0)]
# Just above the slip threshold: the 1 m/s^2 lift needs s > 1.1.
_MARGINAL = [(shape, 0.5, 0.5, 1.2) for shape in ("box", "cylinder", "sphere", "hull")]
# Largest payload creep [m] relative to the fingers over the hold. Static friction carries a constant load
# without motion, so the exact answer is zero; a creep of 0.1 mm per minute would be visible to a robot.
# Five seconds at that rate is 8 um; the solver measures below 0.1 um.
_HOLD_CREEP = 5.0e-6
# Largest reported payload speed [m/s] relative to the fingers during the hold. The poses do not
# move, so the reported velocity must not either; held grips report below 1 um/s.
_HOLD_SPEED = 1.0e-4
# Largest slip [m] while closing and lifting: the soft contact settles by a fraction of a millimetre.
_LIFT_SLIP = 1.0e-3


@unittest.skipUnless(wp.is_cuda_available(), "PhoenX gripper tests require CUDA")
class TestGripperHold(unittest.TestCase):
    """A payload pinched by static friction stays put relative to the fingers."""

    def _hold(self, cases, seconds=5.0, **kwargs):
        scene = _GripperScene(cases, **kwargs)
        start = scene.slip()
        scene.grip_and_lift()
        lifted = scene.slip()
        heights = scene.payload_height()
        scene.advance(seconds)
        self.hold_velocity = scene.slip_velocity()
        return scene, lifted - start, scene.slip() - lifted, heights

    def _assert_held(self, cases, lift_slip, hold_slip, heights):
        for world, case in enumerate(cases):
            with self.subTest(case=case):
                self.assertGreater(heights[world], _HALF + 0.9 * _LIFT, "payload was not lifted")
                self.assertLess(abs(lift_slip[world, 2]), _LIFT_SLIP)
                self.assertLess(abs(hold_slip[world, 2]), _HOLD_CREEP)
                # A payload at rest on its fingers must also report no relative velocity.
                self.assertLess(np.linalg.norm(self.hold_velocity[world]), _HOLD_SPEED)

    def test_firm_and_marginal_grips_hold_still(self):
        """Lift twelve payloads of four shapes and hold them five seconds without creep."""
        cases = _FIRM + _MARGINAL
        _scene, lift_slip, hold_slip, heights = self._hold(cases)
        self._assert_held(cases, lift_slip, hold_slip, heights)

    def test_reduced_and_mimic_grippers_hold_still(self):
        """Hold firm grips with reduced joints, and with a mimic finger in maximal and reduced coordinates."""
        cases = [("box", 2.0, 0.8, 3.0), ("hull", 0.05, 0.8, 3.0), ("cylinder", 0.5, 0.5, 1.2)]
        for joint_mode, drive in (("reduced", "force"), ("maximal_direct", "mimic"), ("reduced", "mimic")):
            with self.subTest(joint_mode=joint_mode, drive=drive):
                _scene, lift_slip, hold_slip, heights = self._hold(cases, joint_mode=joint_mode, drive=drive)
                self._assert_held(cases, lift_slip, hold_slip, heights)

    def test_patch_friction_grips_hold_still(self):
        """Patch friction holds grips in maximal and reduced coordinates without creep or spin.

        A patch replaces its points' tangent rows by one central row. Without a torsion row
        about the patch normal the payloads turned about the grip axis and slid down.
        """
        cases = [("box", 0.5, 0.8, 3.0), ("hull", 2.0, 0.8, 3.0), ("cylinder", 0.5, 0.5, 1.2), ("hull", 0.5, 0.5, 1.2)]
        for joint_mode in ("maximal_direct", "reduced"):
            with self.subTest(joint_mode=joint_mode):
                scene, lift_slip, hold_slip, heights = self._hold(
                    cases, joint_mode=joint_mode, contact_friction_model="patch"
                )
                self._assert_held(cases, lift_slip, hold_slip, heights)
                turned = scene.payload_turn()
                for world, case in enumerate(cases):
                    with self.subTest(case=case):
                        self.assertLess(turned[world], 1.0e-3)

    def test_reduced_grip_with_sleeping_holds_still(self):
        """A payload held by a reduced articulation stays awake with it and does not creep.

        The fingers are reduced-articulation links, which never sleep. A payload that fell
        asleep in their grip would freeze and drop its weight from the links, which then
        move against it, and its friction would restart cold on waking: it crept by up to
        0.18 mm per sleep.
        """
        cases = [("box", 2.0, 0.8, 3.0), ("hull", 0.5, 0.8, 3.0), ("cylinder", 0.5, 0.5, 1.2)]
        scene = _GripperScene(cases, joint_mode="reduced", sleeping_velocity_threshold=0.01)
        scene.grip_and_lift()
        lifted = scene.slip()[:, 2]
        largest = np.zeros(len(cases))
        for _ in range(90):
            scene.advance(2.0 / _FPS)
            largest = np.maximum(largest, np.abs(scene.slip()[:, 2] - lifted))
        for world, case in enumerate(cases):
            with self.subTest(case=case):
                self.assertLess(largest[world], _HOLD_CREEP)

    def test_loosened_grip_slips_at_the_kinetic_rate(self):
        """Loosen a firm grip: below the slip threshold the payload slides down at ``g (1 - s)``, above it holds."""
        margins = (0.5, 0.8, 1.2)
        shapes = ("box", "cylinder", "sphere", "hull")
        cases = [(shape, 0.5, 0.6, 3.0) for shape in shapes for _ in margins]
        scene = _GripperScene(cases)
        scene.grip_and_lift()
        loosened = [
            (shape, mass, mu, margin) for (shape, mass, mu, _), margin in zip(cases, margins * len(shapes), strict=True)
        ]
        scene.set_grip_margin(loosened)
        start = scene.slip()[:, 2]
        times, drops = [0.0], [np.zeros(len(cases))]
        for pair in range(4):
            scene.advance(2.0 / _FPS)
            times.append(2.0 * (pair + 1) / _FPS)
            drops.append(scene.slip()[:, 2] - start)
        drops = np.asarray(drops)
        scene.advance(1.0)
        settled = scene.slip()[:, 2] - start
        for world, (shape, _mass, _mu, margin) in enumerate(loosened):
            with self.subTest(shape=shape, margin=margin):
                if margin < 1.0:
                    acceleration = 2.0 * np.polyfit(times, drops[:, world], 2)[0]
                    self.assertAlmostEqual(acceleration, -_G * (1.0 - margin), delta=0.1 * _G * (1.0 - margin))
                else:
                    self.assertLess(abs(settled[world]), 1.0e-3)


if __name__ == "__main__":
    unittest.main()
