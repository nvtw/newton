# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Throw mixed triangle meshes into a hexagonal planter in PhoenX.

Command: python -m newton.examples phoenx_mesh_toybox

A launcher throws 96 bodies, one every 0.12 s, into a hexagonal stone planter: sphere
meshes, tori, Suzanne monkeys, and small bowls. Every body, and the planter, is a triangle
mesh that collides through its signed distance field, convex or concave alike. The bodies
pile up in the basin, tori hook over monkeys and bowls catch other bodies, and the late
throws overflow the rim and roll out onto the floor.

The bodies wait parked on the floor behind the launcher until a kernel places them at the launcher with
their throw velocity and spin, so the whole run is one captured CUDA graph.

The Suzanne model is CC0-1.0 (Khronos glTF sample assets, see
``newton/examples/assets/suzanne/suzanne.obj``).

Success criteria: in test mode, all states stay finite and no thrown body ends below the
floor; at the end at least 60 bodies lie in the planter and the pile has come to rest
(median speed below 5 cm/s).

Runs:
- `python -m newton.examples phoenx_mesh_toybox`
- `python -m newton.examples phoenx_mesh_toybox --viewer null --num-frames 960 --test`
"""

import logging
import math

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.examples.phoenx.example_phoenx_monkey_bucket import cup_mesh
from newton.examples.phoenx.example_phoenx_ring_toss import torus_mesh
from newton.examples.phoenx.example_phoenx_suzanne_flood import suzanne_mesh
from newton.solvers import SolverPhoenX

logger = logging.getLogger(__name__)

PLANTER = (1.1, 1.4, 0.5, 0.12)  # bottom and top outer radius, height, wall [m]; hexagonal
BODIES = 96
INTERVAL = 0.12  # [s] between throws
THROW_FROM = (-4.0, -1.0, 1.4)  # [m]
FLIGHT_TIME = 0.8  # [s]
AIM_RADIUS = 0.7  # aim points are spread over a disk of this radius in the basin [m]
FRICTION = 0.5
CONTACT_GAP = 0.01  # [m]
SPECULATIVE_GAP_MAX = 0.15  # [m], above the distance a thrown body flies in one collision step
GRAVITY = 9.81
PALETTE = ((0.9, 0.9, 0.92), (0.85, 0.2, 0.1), (0.1, 0.5, 0.85), (0.95, 0.75, 0.1), (0.2, 0.7, 0.3))


def icosphere_mesh(radius: float, subdivisions: int = 2) -> newton.Mesh:
    """A sphere as a triangle mesh (320 triangles), like the faceted spheres of the video."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    vertices = [
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
        (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ]  # fmt: skip
    vertices = [np.asarray(v, dtype=np.float64) / np.linalg.norm(v) for v in vertices]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
        (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
        (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]  # fmt: skip
    midpoints = {}

    def midpoint(a, b):
        key = (min(a, b), max(a, b))
        if key not in midpoints:
            m = vertices[a] + vertices[b]
            vertices.append(m / np.linalg.norm(m))
            midpoints[key] = len(vertices) - 1
        return midpoints[key]

    for _ in range(subdivisions):
        midpoints.clear()
        refined = []
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            refined += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = refined
    mesh = newton.Mesh((np.asarray(vertices) * radius).astype(np.float32), np.asarray(faces, dtype=np.int32).flatten())
    mesh.build_sdf(max_resolution=32, narrow_band_range=(-0.5 * radius, 0.03), margin=0.03)
    return mesh


@wp.kernel
def _launch(
    time: wp.array[float],
    offset: float,
    dt: float,
    first_body: int,
    interval: float,
    positions: wp.array[wp.vec3],
    rotations: wp.array[wp.quat],
    velocities: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    """Place body ``i`` at the launcher with its throw velocity during its launch step."""
    i = wp.tid()
    t = time[0] + offset
    launch = float(i) * interval
    if t >= launch and t < launch + dt * 0.999:
        body_q[first_body + i] = wp.transform(positions[i], rotations[i])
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
        bottom, top, height, wall = PLANTER
        builder.add_shape_mesh(
            -1,
            mesh=cup_mesh(bottom, top, height, wall, segments=6, sdf_resolution=128),
            cfg=static_cfg,
            color=(0.62, 0.6, 0.55),
        )

        kinds = [
            ("sphere", icosphere_mesh(0.08), 0.3),
            ("torus", torus_mesh(), 0.2),
            ("monkey", suzanne_mesh(0.2), 0.5),
            ("bowl", cup_mesh(0.07, 0.12, 0.08, 0.012, segments=24, sdf_resolution=64), 0.15),
        ]
        self.kind_of = []
        self.bodies = []
        for i in range(BODIES):
            name, mesh, mass = kinds[i % len(kinds)]
            cfg = newton.ModelBuilder.ShapeConfig(density=mass / float(mesh.mass), mu=FRICTION, gap=CONTACT_GAP)
            # Waiting bodies rest in a grid on the floor behind the launcher.
            parked = wp.transform((-8.0 - 0.5 * (i % 12), 0.5 * (i // 12) - 2.0, 0.2), wp.quat_identity())
            body = builder.add_body(xform=parked, label=f"{name}_{i}")
            builder.add_shape_mesh(body, mesh=mesh, cfg=cfg, color=PALETTE[i % len(PALETTE)])
            self.bodies.append(body)
            self.kind_of.append(name)

        rng = np.random.default_rng(11)
        start = np.asarray(THROW_FROM)
        positions, rotations, velocities = [], [], []
        for _ in range(BODIES):
            radius = AIM_RADIUS * math.sqrt(rng.uniform())
            phi = rng.uniform(0.0, 2.0 * math.pi)
            target = np.array((radius * math.cos(phi), radius * math.sin(phi), height + 0.2))
            velocity = (target - start) / FLIGHT_TIME
            velocity[2] += 0.5 * GRAVITY * FLIGHT_TIME
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            positions.append(wp.vec3(*start))
            rotations.append(wp.quat_from_axis_angle(wp.vec3(*axis), rng.uniform(0.0, 2.0 * math.pi)))
            velocities.append(wp.spatial_vector(*velocity, *rng.normal(scale=4.0, size=3)))
        self.launch_positions = wp.array(positions, dtype=wp.vec3)
        self.launch_rotations = wp.array(rotations, dtype=wp.quat)
        self.launch_velocities = wp.array(velocities, dtype=wp.spatial_vector)
        self.end_time = BODIES * INTERVAL + 4.5
        self.model = builder.finalize()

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
        viewer.set_camera(wp.vec3(2.6, -2.6, 2.4), pitch=-35.0, yaw=135.0)

        self.graph = None
        if self.model.device.is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        for step in range(self.sim_steps):
            wp.launch(
                _launch,
                dim=BODIES,
                inputs=[
                    self.time,
                    step * self.sim_dt,
                    self.sim_dt,
                    self.bodies[0],
                    INTERVAL,
                    self.launch_positions,
                    self.launch_rotations,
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

    def thrown(self) -> list[int]:
        count = min(BODIES, int(self.sim_time / INTERVAL) + 1)
        return self.bodies[:count]

    def in_planter(self, body_q: np.ndarray) -> int:
        bottom, top, height, wall = PLANTER
        x, y, z = body_q[self.bodies, 0], body_q[self.bodies, 1], body_q[self.bodies, 2]
        # The inscribed radius of the hexagonal basin's inner wall at each body's height.
        inner = (bottom - wall + (top - bottom) * np.clip(z, 0.0, height) / height) * math.cos(math.pi / 6.0)
        return int(np.count_nonzero((np.hypot(x, y) < inner) & (z > 0.0) & (z < height + 0.5)))

    def test_post_step(self):
        if round(self.sim_time / self.frame_dt) % 30 != 0:
            return
        body_q = self.state_0.body_q.numpy()
        assert np.isfinite(body_q).all(), "nonfinite body pose"
        thrown = self.thrown()[:-1]
        if thrown:
            lowest = float(body_q[thrown, 2].min())
            assert lowest > -0.01, f"a thrown body fell through the floor: z = {lowest:.3f} m"

    def test_final(self):
        body_q = self.state_0.body_q.numpy()
        assert np.isfinite(body_q).all()
        if self.sim_time < self.end_time - 0.05:
            return
        inside = self.in_planter(body_q)
        speed = np.linalg.norm(self.state_0.body_qd.numpy()[self.bodies, :3], axis=1)
        logger.info("Toybox: %d of %d bodies in the planter, median speed %.3f m/s", inside, BODIES, np.median(speed))
        assert inside >= 60, f"only {inside} bodies landed in the planter"
        assert np.median(speed) < 0.05, f"the pile is still moving (median speed {np.median(speed):.3f} m/s)"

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
