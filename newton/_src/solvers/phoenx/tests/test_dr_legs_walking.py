# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Walking DR Legs regressions for ``SolverPhoenX``.

These tests pin configurations that are known to walk with the bundled
open-loop animation. They check pelvis trajectory and uprightness, not just
finite state, so soft/limp drive regressions fail even if the simulation
remains numerically stable.
"""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.phoenx.benchmarks.scenarios import dr_legs
from newton.examples.robot.example_robot_dr_legs_phoenx import _LOOP_CLOSER_JOINTS

_PELVIS_LABEL = "/DR_Legs/RigidBodies/pelvis"
_SAMPLE_FRAMES = (0, 120, 240, 360, 480, 600)
_REFERENCE_PELVIS_XY_5_SUBSTEPS = np.array(
    [
        [0.00210191, -0.00000001],
        [0.07753123, -0.07548883],
        [0.16516693, 0.04843618],
        [0.24390568, -0.04104612],
        [0.32787579, -0.00862035],
        [0.40740278, -0.01539288],
    ],
    dtype=np.float32,
)


def _quat_up_z_xyzw(q: np.ndarray) -> float:
    """World z component of local +z rotated by quaternion ``(x, y, z, w)``."""
    x, y, _z, _w = (float(v) for v in q)
    return 1.0 - 2.0 * (x * x + y * y)


def _recover_model_state(handle) -> tuple[newton.Model, newton.State]:
    model = None
    state = None
    for cell in handle.simulate_one_frame.__closure__ or ():
        obj = cell.cell_contents
        if isinstance(obj, newton.Model):
            model = obj
        elif isinstance(obj, newton.State):
            state = obj
    if model is None or state is None:
        raise RuntimeError("failed to recover DR Legs model/state from scenario closure")
    return model, state


@unittest.skipUnless(wp.is_cuda_available(), "DR Legs PhoenX walking regression requires CUDA")
class TestDrLegsWalking(unittest.TestCase):
    """DR Legs should walk and stay roughly upright."""

    def _assert_single_dr_legs_walks(
        self,
        *,
        substeps: int,
        armature: float,
        prepare_refresh_stride: int | str,
        reference_pelvis_xy: np.ndarray,
        min_up_z_limit: float = 0.85,
    ) -> None:
        try:
            handle = dr_legs.build(
                num_worlds=1,
                solver_name="phoenx",
                substeps=substeps,
                solver_iterations=8,
                velocity_iterations=1,
                animation=True,
                armature=armature,
                step_layout="multi_world",
                prepare_refresh_stride=prepare_refresh_stride,
            )
        except ImportError as e:
            raise unittest.SkipTest(f"DR Legs USD dependencies unavailable: {e}") from e

        model, state = _recover_model_state(handle)
        pelvis = list(model.body_label).index(_PELVIS_LABEL)

        samples_xy = []
        min_up_z = 1.0
        min_body_z = float("inf")
        max_abs_body_speed = 0.0
        max_abs_joint_speed = 0.0

        for frame in range(_SAMPLE_FRAMES[-1] + 1):
            if frame > 0:
                handle.simulate_one_frame()

            body_q = state.body_q.numpy()
            body_qd = state.body_qd.numpy()
            joint_qd = state.joint_qd.numpy()

            self.assertTrue(np.isfinite(body_q).all(), f"body_q became non-finite at frame {frame}")
            self.assertTrue(np.isfinite(body_qd).all(), f"body_qd became non-finite at frame {frame}")
            self.assertTrue(np.isfinite(joint_qd).all(), f"joint_qd became non-finite at frame {frame}")

            pelvis_q = body_q[pelvis]
            min_up_z = min(min_up_z, _quat_up_z_xyzw(pelvis_q[3:7]))
            min_body_z = min(min_body_z, float(np.min(body_q[:, 2])))
            max_abs_body_speed = max(max_abs_body_speed, float(np.max(np.abs(body_qd[:, :3]))))
            max_abs_joint_speed = max(max_abs_joint_speed, float(np.max(np.abs(joint_qd))))

            if frame in _SAMPLE_FRAMES:
                samples_xy.append(pelvis_q[:2].copy())

        samples_xy_np = np.asarray(samples_xy, dtype=np.float32)
        xy_error = np.linalg.norm(samples_xy_np - reference_pelvis_xy, axis=1)
        displacement = samples_xy_np[-1] - samples_xy_np[0]

        self.assertGreater(float(displacement[0]), 0.32, "DR Legs did not walk forward far enough")
        self.assertLess(abs(float(displacement[1])), 0.20, "DR Legs lateral drifted too far while walking")
        self.assertLess(float(np.max(xy_error)), 0.12, "DR Legs pelvis trajectory drifted from the walking reference")
        self.assertGreater(min_up_z, min_up_z_limit, "DR Legs pelvis tipped too far from upright")
        self.assertGreater(min_body_z, -0.02, "DR Legs body penetrated/fell below the ground tolerance")
        self.assertLess(max_abs_body_speed, 2.0, "DR Legs developed excessive body linear speed")
        self.assertLess(max_abs_joint_speed, 20.0, "DR Legs developed excessive joint speed")

    def test_reduced_dr_legs_walks_upright(self) -> None:
        """Keep reduced DR Legs upright with closed loops through the walking animation.

        The six loop closures leave the tree and hold its passive knees and ankles. Soft loop
        rows stretched 0.3-0.7 mm under the stance load, the ankles folded, and the robot
        sat on its pelvis within 3 s; the rows must stay rigid, and the contacts must answer
        through the closed chain, as in ``maximal_direct``.
        """
        try:
            handle = dr_legs.build(
                num_worlds=1,
                solver_name="phoenx",
                substeps=4,
                solver_iterations=8,
                velocity_iterations=1,
                animation=True,
                joint_mode="reduced",
            )
        except ImportError as e:
            raise unittest.SkipTest(f"DR Legs USD dependencies unavailable: {e}") from e

        model, state = _recover_model_state(handle)
        pelvis = list(model.body_label).index(_PELVIS_LABEL)
        labels = list(model.joint_label)
        loops = [labels.index(path) for path in _LOOP_CLOSER_JOINTS]
        joint_parent = model.joint_parent.numpy()
        joint_child = model.joint_child.numpy()
        joint_x_p = model.joint_X_p.numpy()
        joint_x_c = model.joint_X_c.numpy()

        def anchor(body_q: np.ndarray, body: int, local: np.ndarray) -> np.ndarray:
            transform = wp.transform(wp.vec3(*body_q[body, :3]), wp.quat(*body_q[body, 3:7]))
            return np.array(wp.transform_point(transform, wp.vec3(*local[:3])))

        start_xy = None
        min_pelvis_z = float("inf")
        min_up_z = 1.0
        max_loop_gap = 0.0
        for frame in range(601):
            if frame > 0:
                handle.simulate_one_frame()
            body_q = state.body_q.numpy()
            self.assertTrue(np.isfinite(body_q).all(), f"body_q became non-finite at frame {frame}")
            pelvis_q = body_q[pelvis]
            if start_xy is None:
                start_xy = pelvis_q[:2].copy()
            min_pelvis_z = min(min_pelvis_z, float(pelvis_q[2]))
            min_up_z = min(min_up_z, _quat_up_z_xyzw(pelvis_q[3:7]))
            if frame % 30 == 0:
                for joint in loops:
                    gap = anchor(body_q, joint_parent[joint], joint_x_p[joint]) - anchor(
                        body_q, joint_child[joint], joint_x_c[joint]
                    )
                    max_loop_gap = max(max_loop_gap, float(np.linalg.norm(gap)))

        displacement = body_q[pelvis, :2] - start_xy
        # maximal_direct keeps the pelvis at 0.22-0.24 m; a fallen robot rests near 0.05 m.
        self.assertGreater(min_pelvis_z, 0.18, "reduced DR Legs pelvis sank: the robot fell")
        self.assertGreater(min_up_z, 0.85, "reduced DR Legs pelvis tipped too far from upright")
        self.assertGreater(float(displacement[0]), 0.2, "reduced DR Legs did not walk forward")
        self.assertLess(max_loop_gap, 2.0e-4, "reduced DR Legs loop closures opened")

    def test_single_dr_legs_walks_with_five_substeps(self) -> None:
        """Keep the driven robot walking robustly with five substeps."""
        self._assert_single_dr_legs_walks(
            substeps=5,
            armature=0.001,
            prepare_refresh_stride="auto",
            reference_pelvis_xy=_REFERENCE_PELVIS_XY_5_SUBSTEPS,
        )


if __name__ == "__main__":
    unittest.main()
