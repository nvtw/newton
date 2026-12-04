# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Pull blocks out of a Jenga tower in PhoenX, then knock it over.

Command: python -m newton.examples phoenx_jenga

A tower of 18 levels of three wooden blocks (75 x 25 x 15 mm, 17 g, friction 0.5) stands on
the ground. A kinematic finger pushes the middle block out of five levels, one after the
other, while the tower stands on the two side blocks of each opened level. Each pushed block
slides out of the far side of the tower and drops to the ground. Then a kinematic paddle sweeps
through the upper half of the tower, and it collapses into a heap.

Extracting a block needs accurate static friction: the side blocks of the opened level and
every block above must not creep while the middle block slides past them. The collapse
tests a pile of 54 tightly stacked boxes falling into each other.

Success criteria: in test mode, all states stay finite, every pushed block leaves the
tower's footprint, the blocks that are not pushed sit less than 3 mm from their start
once the tower has settled after each push (the tower may sway more during a push), the sweep brings the tower top below a third of its height, and at the end no block
lies deeper than 1 mm below the ground.

Runs:
- `python -m newton.examples phoenx_jenga`
- `python -m newton.examples phoenx_jenga --viewer null --num-frames 2400 --test`
"""

import logging
import math

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.solvers import SolverPhoenX

logger = logging.getLogger(__name__)

LENGTH, WIDTH, HEIGHT = 0.075, 0.025, 0.015  # block size [m]
BLOCK_MASS = 0.017  # [kg]
LEVELS = 18
SIDE_GAP = 0.0005  # gap between neighbouring blocks of a level [m]
FRICTION = 0.5
CONTACT_GAP = 0.002  # [m]
PUSH_LEVELS = (4, 7, 10, 13, 2)  # levels whose middle block is pushed out, from the bottom
SETTLE = 1.0  # [s] before the first push
PUSH_SPEED = 0.05  # [m/s]
FINGER_HALF = (0.005, 0.004, 0.0035)  # [m]; the finger pushes along its local x axis
PADDLE_HALF = (0.01, 0.08, 0.04)  # [m]
SWEEP_SPEED = 0.6  # [m/s]
SWEEP_HEIGHT = 0.7  # fraction of the tower height
PARK = 0.25  # distance of the parked tools from the tower axis [m]
OFFSET = 0.12  # distance of the finger from the tower axis when it starts a push [m]


def level_axis(level: int) -> np.ndarray:
    """Long axis of the blocks of a level."""
    return np.array((1.0, 0.0, 0.0)) if level % 2 == 0 else np.array((0.0, 1.0, 0.0))


def level_z(level: int) -> float:
    return 0.5 * HEIGHT + level * HEIGHT


def finger_waypoints() -> tuple[list[tuple[float, np.ndarray]], list[float]]:
    """Times [s] and finger positions [m] of the push sequence, and the times the tower has settled."""
    park = np.array((-PARK, -PARK, 0.5 * HEIGHT * LEVELS))
    waypoints = [(0.0, park), (SETTLE, park)]
    settled = []
    t = SETTLE
    for level in PUSH_LEVELS:
        axis = level_axis(level)
        z = np.array((0.0, 0.0, level_z(level)))
        start = -axis * OFFSET + z
        outside = start - axis * 0.05 + np.cross(axis, (0.0, 0.0, 1.0)) * 0.1
        contact = -axis * (0.5 * LENGTH + FINGER_HALF[0] + 0.001) + z
        through = axis * (0.5 * LENGTH) + z  # the finger's front leaves the far face of the tower
        t += 1.0
        waypoints.append((t, outside))
        t += 0.5
        waypoints.append((t, start))
        t += 1.0
        waypoints.append((t, contact))
        t += float(np.linalg.norm(through - contact)) / PUSH_SPEED
        waypoints.append((t, through))
        t += 1.0
        waypoints.append((t, start))
        t += 0.5
        waypoints.append((t, outside))
        t += 1.0  # let the tower settle before the next push
        waypoints.append((t, outside))
        settled.append(t)
    t += 1.0
    waypoints.append((t, park))
    return waypoints, settled


@wp.kernel
def _drive_tool(
    time: wp.array[float],
    offset: float,
    dt: float,
    body: int,
    rotation: wp.quat,
    times: wp.array[float],
    points: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    """Move a kinematic tool along its waypoints with smoothstep blends between them."""
    t = time[0] + offset
    n = times.shape[0]
    position = points[n - 1]
    for i in range(n - 1):
        if t >= times[i] and t < times[i + 1]:
            s = (t - times[i]) / (times[i + 1] - times[i])
            s = s * s * (3.0 - 2.0 * s)
            position = points[i] + (points[i + 1] - points[i]) * s
    velocity = (position - wp.transform_get_translation(body_q[body])) / dt
    body_q[body] = wp.transform(position, rotation)
    body_qd[body] = wp.spatial_vector(velocity, wp.vec3(0.0))


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_steps = args.collision_steps
        self.sim_dt = self.frame_dt / self.sim_steps
        self.sim_time = 0.0

        builder = newton.ModelBuilder()
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=FRICTION, gap=CONTACT_GAP))
        cfg = newton.ModelBuilder.ShapeConfig(
            density=BLOCK_MASS / (LENGTH * WIDTH * HEIGHT), mu=FRICTION, gap=CONTACT_GAP
        )
        rng = np.random.default_rng(5)
        self.blocks = []
        self.middle = {}
        for level in range(LEVELS):
            axis = level_axis(level)
            across = np.cross((0.0, 0.0, 1.0), axis)
            yaw = 0.0 if level % 2 == 0 else 0.5 * math.pi
            for slot in (-1, 0, 1):
                center = across * slot * (WIDTH + SIDE_GAP) + (0.0, 0.0, level_z(level))
                body = builder.add_body(
                    xform=wp.transform(wp.vec3(*center), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)),
                    label=f"block_{level}_{slot + 1}",
                )
                shade = float(rng.uniform(0.85, 1.0))
                builder.add_shape_box(
                    body,
                    hx=0.5 * LENGTH,
                    hy=0.5 * WIDTH,
                    hz=0.5 * HEIGHT,
                    cfg=cfg,
                    color=(0.86 * shade, 0.72 * shade, 0.52 * shade),
                )
                self.blocks.append(body)
                if slot == 0:
                    self.middle[level] = body

        tool_cfg = newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.3, gap=CONTACT_GAP)
        waypoints, self.settled = finger_waypoints()
        self.finger = builder.add_body(
            xform=wp.transform(wp.vec3(*waypoints[0][1]), wp.quat_identity()), is_kinematic=True, label="finger"
        )
        builder.add_shape_box(
            self.finger, hx=FINGER_HALF[0], hy=FINGER_HALF[1], hz=FINGER_HALF[2], cfg=tool_cfg, color=(0.15, 0.35, 0.8)
        )
        self.push_end = waypoints[-1][0]
        self.sweep_start = self.push_end + 0.5
        tower = HEIGHT * LEVELS
        sweep_z = SWEEP_HEIGHT * tower
        paddle_path = [
            (0.0, np.array((-PARK, 0.0, sweep_z))),
            (self.sweep_start, np.array((-PARK, 0.0, sweep_z))),
            (self.sweep_start + 2.0 * PARK / SWEEP_SPEED, np.array((PARK, 0.0, sweep_z))),
        ]
        self.paddle = builder.add_body(
            xform=wp.transform(wp.vec3(*paddle_path[0][1]), wp.quat_identity()), is_kinematic=True, label="paddle"
        )
        builder.add_shape_box(
            self.paddle, hx=PADDLE_HALF[0], hy=PADDLE_HALF[1], hz=PADDLE_HALF[2], cfg=tool_cfg, color=(0.8, 0.2, 0.15)
        )
        self.end_time = paddle_path[-1][0] + 3.0
        self.model = builder.finalize()

        def path_arrays(path):
            return (
                wp.array([p[0] for p in path], dtype=float),
                wp.array([wp.vec3(*p[1]) for p in path], dtype=wp.vec3),
            )

        self.finger_path = path_arrays(waypoints)
        self.paddle_path = path_arrays(paddle_path)

        self.solver = SolverPhoenX(
            self.model,
            step_layout="single_world",
            substeps=args.substeps,
            solver_iterations=args.iterations,
        )
        self.pipeline = self.model._collision_pipeline
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.contacts = self.pipeline.contacts()
        self.time = wp.zeros(1, dtype=float)
        self.initial = self.state_0.body_q.numpy()[:, :3].copy()
        self.max_drift = 0.0
        self.max_sway = 0.0
        self.pushed_out = set()

        viewer.set_model(self.model)
        viewer.set_camera(wp.vec3(0.45, -0.45, 0.3), pitch=-15.0, yaw=135.0)

        self.graph = None
        if self.model.device.is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        for step in range(self.sim_steps):
            for body, rotation, (times, points) in (
                (self.finger, wp.quat_identity(), self.finger_path),
                (self.paddle, wp.quat_identity(), self.paddle_path),
            ):
                wp.launch(
                    _drive_tool,
                    dim=1,
                    inputs=[
                        self.time,
                        (step + 1) * self.sim_dt,
                        self.sim_dt,
                        body,
                        rotation,
                        times,
                        points,
                        self.state_0.body_q,
                        self.state_0.body_qd,
                    ],
                )
            self.pipeline.collide(self.state_0, self.contacts, dt=self.sim_dt)
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            # Copy back instead of swapping so the captured graph always reads state_0.
            wp.copy(self.state_0.body_q, self.state_1.body_q)
            wp.copy(self.state_0.body_qd, self.state_1.body_qd)

    def step(self):
        self.time.fill_(self.sim_time)
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def test_post_step(self):
        """Once the tower has settled after a push, blocks that are not pushed must be in place."""
        settled = any(self.sim_time - self.frame_dt < t <= self.sim_time for t in self.settled)
        if not settled and round(self.sim_time / self.frame_dt) % 15 != 0:
            return
        positions = self.state_0.body_q.numpy()[:, :3]
        assert np.isfinite(positions).all(), "nonfinite body pose"
        if self.sim_time >= self.sweep_start:
            return
        pushed = {self.middle[level] for level in PUSH_LEVELS}
        standing = [b for b in self.blocks if b not in pushed]
        drift = np.linalg.norm(positions[standing] - self.initial[standing], axis=1)
        # A push drags the tower along by friction and it sways back; only the rest pose counts.
        self.max_sway = max(self.max_sway, float(drift.max()))
        if settled:
            self.max_drift = max(self.max_drift, float(drift.max()))
            assert drift.max() < 0.003, f"block {standing[int(drift.argmax())]} crept {drift.max() * 1000:.2f} mm"
        for level in PUSH_LEVELS:
            body = self.middle[level]
            p = positions[body]
            if max(abs(p[0]), abs(p[1])) > 0.5 * LENGTH + 0.5 * WIDTH:
                self.pushed_out.add(level)

    def test_final(self):
        positions = self.state_0.body_q.numpy()[:, :3]
        assert np.isfinite(positions).all()
        logger.info(
            "Jenga: standing blocks crept at most %.2f mm at rest, swayed at most %.2f mm",
            self.max_drift * 1000.0,
            self.max_sway * 1000.0,
        )
        if self.sim_time >= self.sweep_start:
            assert self.pushed_out == set(PUSH_LEVELS), f"not every block was pushed out: {sorted(self.pushed_out)}"
        if self.sim_time >= self.end_time:
            top = float(positions[self.blocks, 2].max())
            assert top < HEIGHT * LEVELS / 3.0, f"the tower still stands {top:.3f} m tall"
        # Box corners lie at most half the block diagonal below the center; check centers instead.
        lowest = float(positions[self.blocks, 2].min())
        assert lowest > 0.5 * HEIGHT - 0.001, f"a block sank into the ground: {lowest:.4f} m"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument("--substeps", type=int, default=4, help="PhoenX substeps per collision step.")
        parser.add_argument("--iterations", type=int, default=6, help="Solver iterations per substep.")
        parser.add_argument("--collision-steps", type=int, default=2, help="Collision steps per frame.")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
