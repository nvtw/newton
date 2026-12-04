# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Solver-agnostic physical-quality metrics for the robot benchmark scenarios.

:func:`make_robot_validate` returns a :attr:`SceneHandle.validate
<newton._src.solvers.phoenx.benchmarks.runner.SceneHandle.validate>` callback that
reads only Newton state, so PhoenX, MuJoCo Warp and Steel are judged by the same
numbers. It runs after the timed region and may allocate.

Metrics (lengths in millimetres unless noted):

- ``root_z_mean`` / ``root_z_min`` / ``root_z_max`` [m]: articulation root heights.
- ``fallen_frac``: fraction of roots below ``fall_height`` or with a non-finite pose.
- ``root_speed_max`` [m/s]: largest root linear speed, a jitter and explosion indicator.
- ``root_up_min``: smallest world-z component of a root's local z axis (1 upright).
- ``root_xy_travel_mean`` [m]: mean horizontal root distance from the initial pose.
- ``ground_pen_max_mm`` / ``ground_pen_mean_mm``: deepest and mean penetration over the
  contacts between a body and static geometry, from a collision pass of a private
  pipeline at the current state (the scene's own contact buffers stay untouched).
- ``loop_err_max_mm``: largest distance between the two frames of a loop-closing joint,
  for scenes with joints outside every articulation.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

import newton


def articulation_root_bodies(model: newton.Model) -> np.ndarray:
    """Return the child body of the first joint of every articulation."""
    starts = model.articulation_start.numpy()[:-1]
    return model.joint_child.numpy()[starts]


def loop_joints(model: newton.Model) -> np.ndarray:
    """Return the joints that belong to no articulation and connect two bodies."""
    if model.joint_articulation is None:
        return np.zeros(0, dtype=np.int64)
    articulation = model.joint_articulation.numpy()
    parent = model.joint_parent.numpy()
    return np.flatnonzero((articulation < 0) & (parent >= 0))


def _transform_points(body_q: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply ``wp.transform`` rows ``(px, py, pz, qx, qy, qz, qw)`` to points."""
    p, q = body_q[:, :3], body_q[:, 3:]
    u, w = q[:, :3], q[:, 3:4]
    t = 2.0 * np.cross(u, points)
    return points + w * t + np.cross(u, t) + p


def _compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Translation of ``a * b`` for transform rows ``a`` and ``b``."""
    return _transform_points(a, b[:, :3])


def make_robot_validate(
    model: newton.Model,
    state: Callable[[], newton.State],
    *,
    fall_height: float,
) -> Callable[[], dict[str, float]]:
    """Build a quality callback for a scene of replicated articulated robots.

    Args:
        model: The scene's model.
        state: Returns the state holding the current pose (scenes swap buffers).
        fall_height: Root height below which a world counts as fallen [m].
    """
    roots = articulation_root_bodies(model)
    root_xy_initial = model.body_q.numpy()[roots, :2]
    loops = loop_joints(model)
    shape_body = model.shape_body.numpy()
    if len(loops):
        joint_parent = model.joint_parent.numpy()[loops]
        joint_child = model.joint_child.numpy()[loops]
        x_p = model.joint_X_p.numpy()[loops]
        x_c = model.joint_X_c.numpy()[loops]
    cache: dict[str, object] = {}

    def validate() -> dict[str, float]:
        current = state()
        body_q = current.body_q.numpy()
        body_qd = current.body_qd.numpy()
        root_q = body_q[roots]
        z = root_q[:, 2]
        finite = np.isfinite(root_q).all(axis=1)
        metrics: dict[str, float] = {
            "root_z_mean": float(np.mean(z[finite])) if finite.any() else float("nan"),
            "root_z_min": float(np.min(z[finite])) if finite.any() else float("nan"),
            "root_z_max": float(np.max(z[finite])) if finite.any() else float("nan"),
            "fallen_frac": float(np.mean(~finite | (z < fall_height))),
            "root_speed_max": float(np.nanmax(np.linalg.norm(body_qd[roots, :3], axis=1))),
            # z component of the root's local up axis: 1 upright, below 0 upside down.
            "root_up_min": float(np.nanmin(1.0 - 2.0 * (root_q[:, 3] ** 2 + root_q[:, 4] ** 2))),
            "root_xy_travel_mean": float(np.nanmean(np.linalg.norm(root_q[:, :2] - root_xy_initial, axis=1))),
        }

        # Penetration from an independent collision pass at the current pose.
        if "pipeline" not in cache:
            cache["pipeline"] = newton.CollisionPipeline(model)
            cache["contacts"] = cache["pipeline"].contacts()
        contacts = cache["contacts"]
        cache["pipeline"].collide(current, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        s0 = contacts.rigid_contact_shape0.numpy()[:count]
        s1 = contacts.rigid_contact_shape1.numpy()[:count]
        b0, b1 = shape_body[s0], shape_body[s1]
        ground = (b0 < 0) ^ (b1 < 0)
        pen = np.zeros(0)
        if ground.any():
            sel = np.flatnonzero(ground)
            identity = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
            x0 = np.where((b0[sel] >= 0)[:, None], body_q[np.maximum(b0[sel], 0)], identity)
            x1 = np.where((b1[sel] >= 0)[:, None], body_q[np.maximum(b1[sel], 0)], identity)
            p0 = _transform_points(x0, contacts.rigid_contact_point0.numpy()[sel])
            p1 = _transform_points(x1, contacts.rigid_contact_point1.numpy()[sel])
            normal = contacts.rigid_contact_normal.numpy()[sel]
            thickness = contacts.rigid_contact_margin0.numpy()[sel] + contacts.rigid_contact_margin1.numpy()[sel]
            distance = np.einsum("ij,ij->i", normal, p1 - p0) - thickness
            pen = np.maximum(-distance, 0.0)
        metrics["ground_pen_max_mm"] = 1.0e3 * float(pen.max()) if len(pen) else 0.0
        metrics["ground_pen_mean_mm"] = 1.0e3 * float(pen.mean()) if len(pen) else 0.0

        if len(loops):
            parent_x = _compose(body_q[joint_parent], x_p)
            child_x = _compose(body_q[joint_child], x_c)
            metrics["loop_err_max_mm"] = 1.0e3 * float(np.nanmax(np.linalg.norm(parent_x - child_x, axis=1)))
        return metrics

    return validate


def accumulate(history: dict[str, float], sample: dict[str, float]) -> dict[str, float]:
    """Fold a validation sample into worst-over-time ``*_worst`` entries of ``history``.

    Penetration, loop error, speed and fallen fraction keep their maximum; the minimum
    root height keeps its minimum.
    """
    for key in ("ground_pen_max_mm", "loop_err_max_mm", "root_speed_max", "fallen_frac"):
        if key in sample:
            history[f"{key}_worst"] = max(history.get(f"{key}_worst", 0.0), sample[key])
    if "root_z_min" in sample:
        history["root_z_min_worst"] = min(history.get("root_z_min_worst", float("inf")), sample["root_z_min"])
    return history


__all__ = ["accumulate", "articulation_root_bodies", "loop_joints", "make_robot_validate"]
