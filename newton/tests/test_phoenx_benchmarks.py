# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for the PhoenX comparison benchmark validation."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.phoenx.articulations.reduced_contact_block import _fallback_world_block_dim
from newton._src.solvers.phoenx.benchmarks.quality import make_robot_validate
from newton._src.solvers.phoenx.benchmarks.runner import SceneHandle, run_one
from newton._src.solvers.phoenx.benchmarks.scenarios.feather_pgs_common import _validate_simulation_state


class _FakeArray:
    def __init__(self, values):
        self._values = np.asarray(values)

    def numpy(self):
        return self._values.copy()


class _FakeState:
    def __init__(self, *, body_q, body_qd):
        self.joint_q = _FakeArray([0.0])
        self.joint_qd = _FakeArray([0.0])
        self.body_q = _FakeArray(body_q)
        self.body_qd = _FakeArray(body_qd)


class _FakeContacts:
    def __init__(self, count):
        self.rigid_contact_count = _FakeArray([count])


class TestPhoenXBenchmarkValidation(unittest.TestCase):
    def test_fallback_world_launch_exposes_small_workloads(self):
        """Use small blocks until serial world work saturates the GPU."""
        self.assertEqual(_fallback_world_block_dim(1024, 188), 1)
        self.assertEqual(_fallback_world_block_dim(2048, 188), 1)
        self.assertEqual(_fallback_world_block_dim(4096, 188), 32)

    def test_validate_simulation_state_accepts_useful_work(self):
        """Accept finite motion with normalized rotations and contacts."""
        initial_body_q = np.asarray([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]])
        state = _FakeState(
            body_q=[[0.1, 0.0, 0.9, 0.0, 0.0, 0.0, 1.0]],
            body_qd=[[0.0, 0.0, 0.0, 0.1, 0.0, -0.1]],
        )

        metrics = _validate_simulation_state(state, initial_body_q, _FakeContacts(2))

        self.assertGreater(metrics["validation_max_translation_m"], 0.0)
        self.assertEqual(metrics["validation_rigid_contact_count"], 2)

    def test_validate_simulation_state_rejects_no_motion(self):
        """Reject a benchmark whose rigid bodies did not advance."""
        initial_body_q = np.asarray([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]])
        state = _FakeState(
            body_q=initial_body_q,
            body_qd=[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        )

        with self.assertRaisesRegex(RuntimeError, "did not move"):
            _validate_simulation_state(state, initial_body_q, _FakeContacts(1))

    def test_validate_simulation_state_rejects_runaway_motion(self):
        """Reject a benchmark whose bodies escaped the intended scene."""
        initial_body_q = np.asarray([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]])
        state = _FakeState(
            body_q=[[6.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]],
            body_qd=[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        )

        with self.assertRaisesRegex(RuntimeError, "translation is implausibly high"):
            _validate_simulation_state(state, initial_body_q, _FakeContacts(1))

    def test_run_one_calls_validation_after_measurement(self):
        """Run the validation callback once after all measured frames."""
        events = []

        def simulate():
            events.append("simulate")

        def validate():
            events.append("validate")
            return {"validation_marker": 1}

        handle = SceneHandle(
            name="test",
            solver_name="test",
            num_worlds=1,
            substeps=1,
            solver_iterations=1,
            simulate_one_frame=simulate,
            validate=validate,
        )
        with wp.ScopedDevice("cpu"):
            result = run_one(handle, warmup_frames=1, measure_frames=2)

        self.assertEqual(events, ["simulate", "simulate", "simulate", "validate"])
        self.assertEqual(result["validation_marker"], 1)

    def test_robot_validate_measures_quality_from_state(self):
        """Report root heights, falls, ground penetration and loop-closure error."""
        radius = 0.1
        robot = newton.ModelBuilder()
        robot.rigid_gap = 0.0
        root = robot.add_link(xform=wp.transform((0.0, 0.0, radius - 0.004), wp.quat_identity()))
        robot.add_shape_sphere(root, radius=radius)
        leg = robot.add_link(xform=wp.transform((0.5, 0.0, 1.0), wp.quat_identity()))
        tree = [
            robot.add_joint_free(root),
            robot.add_joint_revolute(root, leg, parent_xform=wp.transform((0.5, 0.0, 0.0), wp.quat_identity())),
        ]
        robot.add_articulation(tree)
        # A loop closure whose two frames sit 0.02 m apart.
        robot.add_joint_ball(
            root,
            leg,
            parent_xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform((-0.52, 0.0, 0.0), wp.quat_identity()),
        )
        builder = newton.ModelBuilder()
        builder.replicate(robot, 2)
        builder.rigid_gap = 0.0
        builder.add_ground_plane()
        model = builder.finalize()
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)

        metrics = make_robot_validate(model, lambda: state, fall_height=0.2)()

        self.assertAlmostEqual(metrics["root_z_mean"], radius - 0.004, places=5)
        self.assertEqual(metrics["fallen_frac"], 1.0)
        self.assertAlmostEqual(metrics["ground_pen_max_mm"], 4.0, places=2)
        self.assertAlmostEqual(metrics["loop_err_max_mm"], 20.0, places=2)


if __name__ == "__main__":
    unittest.main()
