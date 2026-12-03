# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Throw rings onto a spear sticking out of a wall in PhoenX.

Command: python -m newton.examples phoenx_ring_toss

A thin spear sticks out of a wall 1.5 m above the ground. A launcher throws 24 spinning
torus meshes at its tip, one every 0.4 s, with some aim scatter. Rings that thread onto
the spear slide along it and pile up against the wall; the others bounce off the spear,
the wall and each other and fall to the ground. Each torus is a concave, genus-one
triangle mesh that collides through its signed distance field, so a ring can only hang on
the spear through its hole.

The rings wait outside the scene until the launcher places them at the throw position
with their throw velocity, so the whole run is one captured CUDA graph.

Success criteria: in test mode, all states stay finite and no ring falls through the
ground; at the end at least 8 of the 24 rings hang on the spear, and every ring on the
spear has the spear through its hole.

Runs:
- `python -m newton.examples phoenx_ring_toss`
- `python -m newton.examples phoenx_ring_toss --viewer null --num-frames 840 --test`
"""

import logging
import math

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.solvers import SolverPhoenX

logger = logging.getLogger(__name__)

RING_RADIUS, TUBE_RADIUS = 0.12, 0.025  # torus major and minor radius [m]
RING_MASS = 0.2  # [kg]
RINGS = 24
INTERVAL = 0.4  # [s] between throws
SPEAR_RADIUS, SPEAR_LENGTH, SPEAR_HEIGHT = 0.02, 1.0, 1.5  # [m]; the spear points along +x from the wall at x = 0
THROW_FROM = (4.5, 0.0, 1.7)  # [m]
FLIGHT_TIME = 0.55  # [s] to the spear tip
AIM_SCATTER = 0.06  # standard deviation of the aim point around the tip [m]
SPIN = 15.0  # spin about the ring axis [rad/s]
FRICTION = 0.4
CONTACT_GAP = 0.01  # [m]
SPECULATIVE_GAP_MAX = 0.15  # [m], above the distance a body falls or flies in one collision step
GRAVITY = 9.81


def torus_mesh(major: int = 40, minor: int = 16) -> newton.Mesh:
    """A torus about the local x axis, so a ring thrown along x threads onto the spear."""
    u = np.linspace(0.0, 2.0 * math.pi, major, endpoint=False)
    v = np.linspace(0.0, 2.0 * math.pi, minor, endpoint=False)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    r = RING_RADIUS + TUBE_RADIUS * np.cos(vv)
    vertices = np.stack((TUBE_RADIUS * np.sin(vv), r * np.cos(uu), r * np.sin(uu)), axis=-1).reshape(-1, 3)
    faces = []
    for i in range(major):
        for j in range(minor):
            a = i * minor + j
            b = ((i + 1) % major) * minor + j
            c = ((i + 1) % major) * minor + (j + 1) % minor
            d = i * minor + (j + 1) % minor
            faces += [(a, b, c), (a, c, d)]
    faces = np.asarray(faces, dtype=np.int32)
    tri = vertices[faces]
    volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0
    if volume < 0.0:
        faces = faces[:, ::-1].copy()
    mesh = newton.Mesh(vertices.astype(np.float32), faces.flatten())
    mesh.build_sdf(max_resolution=64, narrow_band_range=(-TUBE_RADIUS, 0.03), margin=0.03)
    return mesh


@wp.kernel
def _launch_rings(
    time: wp.array[float],
    offset: float,
    dt: float,
    first_body: int,
    interval: float,
    positions: wp.array[wp.vec3],
    velocities: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    """Place ring ``i`` at the throw position with its throw velocity during its launch step."""
    i = wp.tid()
    t = time[0] + offset
    launch = float(i) * interval
    if t >= launch and t < launch + dt * 0.999:
        body_q[first_body + i] = wp.transform(positions[i], wp.quat_identity())
        body_qd[first_body + i] = velocities[i]


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_steps = args.collision_steps
        self.sim_dt = self.frame_dt / self.sim_steps
        self.sim_time = 0.0

        builder = newton.ModelBuilder()
        static_cfg = newton.ModelBuilder.ShapeConfig(mu=FRICTION, gap=CONTACT_GAP)
        builder.add_ground_plane(cfg=static_cfg)
        builder.add_shape_box(
            -1,
            xform=wp.transform((-0.1, 0.0, 1.5), wp.quat_identity()),
            hx=0.1,
            hy=1.5,
            hz=1.5,
            cfg=static_cfg,
            color=(0.6, 0.58, 0.55),
        )
        builder.add_shape_capsule(
            -1,
            xform=wp.transform(
                (0.5 * SPEAR_LENGTH, 0.0, SPEAR_HEIGHT), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * math.pi)
            ),
            radius=SPEAR_RADIUS,
            half_height=0.5 * SPEAR_LENGTH,
            cfg=static_cfg,
            color=(0.25, 0.25, 0.27),
        )

        ring = torus_mesh()
        ring_cfg = newton.ModelBuilder.ShapeConfig(density=RING_MASS / float(ring.mass), mu=FRICTION, gap=CONTACT_GAP)
        palette = ((0.85, 0.15, 0.1), (0.1, 0.55, 0.85), (0.95, 0.75, 0.1), (0.2, 0.7, 0.3))
        self.rings = []
        for i in range(RINGS):
            # Waiting rings lie flat in a row behind the launcher until their throw.
            parked = wp.transform(
                (6.0 + 0.3 * (i % 8), 0.3 * (i // 8) - 0.3, TUBE_RADIUS + 0.002),
                wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * math.pi),
            )
            body = builder.add_body(xform=parked, label=f"ring_{i}")
            builder.add_shape_mesh(body, mesh=ring, cfg=ring_cfg, color=palette[i % 4])
            self.rings.append(body)

        rng = np.random.default_rng(3)
        start = np.asarray(THROW_FROM)
        positions, velocities = [], []
        for _ in range(RINGS):
            target = np.array((SPEAR_LENGTH, 0.0, SPEAR_HEIGHT + 0.5 * RING_RADIUS))
            target[1:] += rng.normal(scale=AIM_SCATTER, size=2)
            velocity = (target - start) / FLIGHT_TIME
            velocity[2] += 0.5 * GRAVITY * FLIGHT_TIME
            positions.append(wp.vec3(*start))
            velocities.append(wp.spatial_vector(*velocity, -SPIN, 0.0, 0.0))
        self.launch_positions = wp.array(positions, dtype=wp.vec3)
        self.launch_velocities = wp.array(velocities, dtype=wp.spatial_vector)
        self.end_time = RINGS * INTERVAL + 4.0
        self.model = builder.finalize()

        # Speculative contacts catch fast bodies before they pass a thin wall within one collision step.
        self.pipeline = newton.CollisionPipeline(
            self.model,
            broad_phase="sap",
            contact_matching="sticky",
            speculative_contact_gap_max=SPECULATIVE_GAP_MAX,
        )
        self.solver = SolverPhoenX(
            self.model,
            collision_pipeline=self.pipeline,
            step_layout="single_world",
            substeps=args.substeps,
            solver_iterations=args.iterations,
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.contacts = self.pipeline.contacts()
        self.time = wp.zeros(1, dtype=float)

        viewer.set_model(self.model)
        viewer.set_camera(wp.vec3(2.6, -2.6, 2.0), pitch=-15.0, yaw=135.0)

        self.graph = None
        if self.model.device.is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        for step in range(self.sim_steps):
            wp.launch(
                _launch_rings,
                dim=RINGS,
                inputs=[
                    self.time,
                    step * self.sim_dt,
                    self.sim_dt,
                    self.rings[0],
                    INTERVAL,
                    self.launch_positions,
                    self.launch_velocities,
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

    def rings_on_spear(self, body_q: np.ndarray) -> list[int]:
        """Rings whose center lies within the ring radius of the spear axis, along the spear."""
        on = []
        for body in self.rings:
            x, y, z = body_q[body, :3]
            if 0.0 < x < SPEAR_LENGTH and math.hypot(y, z - SPEAR_HEIGHT) < RING_RADIUS:
                on.append(body)
        return on

    def test_post_step(self):
        if round(self.sim_time / self.frame_dt) % 30 != 0:
            return
        body_q = self.state_0.body_q.numpy()
        assert np.isfinite(body_q).all(), "nonfinite body pose"
        lowest = float(body_q[self.rings, 2].min())
        assert lowest > 0.0, f"a ring fell through the ground: z = {lowest:.3f} m"

    def test_final(self):
        body_q = self.state_0.body_q.numpy()
        assert np.isfinite(body_q).all()
        on = self.rings_on_spear(body_q)
        logger.info("Ring toss: %d of %d rings on the spear", len(on), RINGS)
        for body in on:
            # The spear passes through the hole: the ring axis lies close to the spear axis.
            axis = wp.quat_rotate(wp.quat(*body_q[body, 3:7]), wp.vec3(1.0, 0.0, 0.0))
            assert abs(axis[0]) > 0.5, f"ring {body} lies across the spear (axis x {axis[0]:.2f})"
        if self.sim_time >= self.end_time - 0.05:
            assert len(on) >= 8, f"only {len(on)} rings hang on the spear"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument("--substeps", type=int, default=4, help="PhoenX substeps per collision step.")
        parser.add_argument("--iterations", type=int, default=4, help="Solver iterations per substep.")
        parser.add_argument("--collision-steps", type=int, default=2, help="Collision steps per frame.")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
