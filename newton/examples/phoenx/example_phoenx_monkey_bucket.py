# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Fill a thin-walled bucket with Suzanne monkeys in PhoenX, then tip it over.

Command: python -m newton.examples phoenx_monkey_bucket

A wooden bucket with 2 cm walls and a swinging handle stands on the ground. Eighty-one
concave Suzanne monkeys drop into it from a column above and pile up inside. Then a
spring grabs the bucket, like the mouse grab in the video, tips it over its bottom
edge and lifts it, holds it upside down, and lets go, and the monkeys pour out onto the floor. The bucket and every monkey are triangle meshes that collide through signed distance
fields; the handle hangs on a revolute joint and is built from capsules.

The scene tests a confined pile of concave bodies inside a thin concave container that
is itself free to move: the walls must hold the pile without letting monkeys pass through
them, and the full bucket must tip and pour rather than slide. Collision runs twice per
frame (120 Hz): monkeys that fall together have no relative speed to predict a contact
from, and when the lower one lands the upper one closes the gap within one collision
step, so at 60 Hz an ear can sink past the middle of its neighbour and stay trapped.

The Suzanne model is CC0-1.0 (Khronos glTF sample assets, see
``newton/examples/assets/suzanne/suzanne.obj``).

Success criteria: in test mode, all states stay finite and no body falls through the
ground; when the pile has settled, at least 70 of the 81 monkeys are inside the bucket;
at the end the bucket lies on its side and at least 30 monkeys have poured out of it.

Runs:
- `python -m newton.examples phoenx_monkey_bucket`
- `python -m newton.examples phoenx_monkey_bucket --viewer null --num-frames 780 --test`
"""

import itertools
import logging
import math

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.examples.phoenx.example_phoenx_suzanne_flood import PALETTE, suzanne_mesh
from newton.solvers import SolverPhoenX

logger = logging.getLogger(__name__)

RADIUS_BOTTOM, RADIUS_TOP, BUCKET_HEIGHT = 0.25, 0.30, 0.50  # outer bucket size [m]
WALL = 0.02  # wall and floor thickness [m]
BUCKET_DENSITY = 500.0  # [kg/m^3]
HANDLE_RADIUS = 0.01  # [m]
SUZANNE_WIDTH = 0.12  # [m]
SUZANNE_MASS = 0.15  # [kg]
COLUMN = (3, 3, 9)  # monkeys per row, per column, and layers of the dropping column
FRICTION = 0.5
GROUND_FRICTION = 0.8  # bucket and ground; high enough that the bucket tips before it slides
HANDLE_REST = 1.5  # [rad] the handle starts lying on the rim, clear of the opening
CONTACT_GAP = 0.01  # [m]
SPECULATIVE_GAP_MAX = 0.1  # [m], above the distance a body falls or flies in one collision step
SETTLE_TIME = 6.0  # [s] until the grab starts
TIP_TIME = 2.5  # [s] for the grab target to swing over the bucket's edge
TIP_ANGLE = 2.4  # [rad] the grab target swings about the bucket's far bottom edge, mouth down
TIP_LIFT = 0.5  # [m] the grab lifts the bucket while it turns, so the mouth clears the floor
HOLD_TIME = 2.0  # [s] the grab holds the bucket upside down before it lets go
GRAB_STIFFNESS, GRAB_DAMPING = 3000.0, 300.0  # [N/m], [N s/m]
GRAB_ROT_STIFFNESS, GRAB_ROT_DAMPING = 400.0, 30.0  # [N m/rad], [N m s/rad]; explicit, once per frame


def cup_mesh(
    radius_bottom: float = RADIUS_BOTTOM,
    radius_top: float = RADIUS_TOP,
    height: float = BUCKET_HEIGHT,
    wall: float = WALL,
    segments: int = 48,
    sdf_resolution: int = 128,
) -> newton.Mesh:
    """A watertight tapered cup with a floor, revolved about +z; few segments give a polygonal basin."""
    inner_bottom = radius_bottom - wall + wall * (radius_top - radius_bottom) / height
    profile = [
        (radius_bottom, 0.0),
        (radius_top, height),
        (radius_top - wall, height),
        (inner_bottom, wall),
    ]
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    rings = [np.stack((r * np.cos(angles), r * np.sin(angles), np.full(segments, z)), axis=1) for r, z in profile]
    vertices = np.concatenate([*rings, [(0.0, 0.0, 0.0), (0.0, 0.0, wall)]])
    bottom, top = len(vertices) - 2, len(vertices) - 1
    faces = []
    for i in range(segments):
        j = (i + 1) % segments
        faces.append((bottom, j, i))  # outer floor, facing -z
        for ring in range(len(profile) - 1):
            a, b = ring * segments, (ring + 1) * segments
            faces.append((a + i, a + j, b + j))
            faces.append((a + i, b + j, b + i))
        last = (len(profile) - 1) * segments
        faces.append((top, last + i, last + j))  # inner floor, facing +z
    faces = np.asarray(faces, dtype=np.int32)
    tri = vertices[faces]
    volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0
    if volume < 0.0:
        faces = faces[:, ::-1].copy()
    mesh = newton.Mesh(vertices.astype(np.float32), faces.flatten())
    mesh.build_sdf(max_resolution=sdf_resolution, narrow_band_range=(-wall, 2.0 * wall), margin=2.0 * wall)
    return mesh


@wp.kernel
def _tip_bucket(
    time: wp.array[float],
    offset: float,
    body: int,
    pivot: wp.vec3,
    start_time: float,
    duration: float,
    hold: float,
    angle: float,
    lift: float,
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_f: wp.array[wp.spatial_vector],
):
    """Pull the bucket with a 6-DOF spring toward its rest pose rotated about its far bottom edge and lifted."""
    t = time[0] + offset - start_time
    if t < 0.0 or t > duration + hold:
        return
    s = wp.min(t / duration, 1.0)
    s = s * s * (3.0 - 2.0 * s)
    # The rest pose is the identity at the origin; the pivot edge is a line along +y.
    rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle * s)
    com = body_com[body]
    target = pivot + wp.quat_rotate(rotation, com - pivot) + wp.vec3(0.0, 0.0, lift * s)
    X = body_q[body]
    qd = body_qd[body]
    force = GRAB_STIFFNESS * (target - wp.transform_point(X, com)) - GRAB_DAMPING * wp.spatial_top(qd)
    error = rotation * wp.quat_inverse(wp.transform_get_rotation(X))
    if error[3] < 0.0:
        error = -error
    axis = wp.vec3(0.0)
    turn = float(0.0)
    wp.quat_to_axis_angle(error, axis, turn)
    torque = GRAB_ROT_STIFFNESS * axis * turn - GRAB_ROT_DAMPING * wp.spatial_bottom(qd)
    wp.atomic_add(body_f, body, wp.spatial_vector(force, torque))


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_steps = args.collision_steps
        self.sim_dt = self.frame_dt / self.sim_steps
        self.sim_time = 0.0

        builder = newton.ModelBuilder()
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=GROUND_FRICTION, gap=CONTACT_GAP))

        # Bucket with a handle on a revolute joint about the x axis.
        bucket_cfg = newton.ModelBuilder.ShapeConfig(density=BUCKET_DENSITY, mu=GROUND_FRICTION, gap=CONTACT_GAP)
        self.bucket = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), label="bucket")
        builder.add_shape_mesh(self.bucket, mesh=cup_mesh(), cfg=bucket_cfg, color=(0.55, 0.36, 0.2))
        free = builder.add_joint_free(self.bucket)
        pivot_z = BUCKET_HEIGHT - 0.04
        pivot_r = RADIUS_TOP - 0.5 * WALL + 0.02
        self.handle = builder.add_link(
            xform=wp.transform(
                wp.vec3(0.0, 0.0, pivot_z), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), HANDLE_REST)
            ),
            label="handle",
        )
        handle_cfg = newton.ModelBuilder.ShapeConfig(density=2000.0, mu=FRICTION, gap=CONTACT_GAP)
        arc = np.linspace(0.0, math.pi, 9)
        points = np.stack((pivot_r * np.cos(arc), np.zeros_like(arc), pivot_r * np.sin(arc)), axis=1)
        for p, q in itertools.pairwise(points):
            d = q - p
            yaw = math.atan2(d[2], d[0])
            builder.add_shape_capsule(
                self.handle,
                xform=wp.transform(
                    wp.vec3(*(0.5 * (p + q))), wp.quat_from_axis_angle(wp.vec3(0.0, -1.0, 0.0), 0.5 * math.pi + yaw)
                ),
                radius=HANDLE_RADIUS,
                half_height=0.5 * float(np.linalg.norm(d)),
                cfg=handle_cfg,
                color=(0.3, 0.3, 0.32),
            )
        hinge = builder.add_joint_revolute(
            self.bucket,
            self.handle,
            axis=newton.Axis.X,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, pivot_z), wp.quat_identity()),
            child_xform=wp.transform_identity(),
            limit_lower=-0.5 * math.pi,
            limit_upper=0.5 * math.pi,
        )
        builder.joint_q[builder.joint_q_start[hinge]] = HANDLE_REST
        builder.add_articulation([free, hinge], label="bucket")

        # The monkeys drop from a column above the bucket.
        monkey = suzanne_mesh(SUZANNE_WIDTH)
        # Mesh mass properties are computed at unit density, so the mass is the volume.
        density = SUZANNE_MASS / float(monkey.mass)
        monkey_cfg = newton.ModelBuilder.ShapeConfig(density=density, mu=FRICTION, gap=CONTACT_GAP)
        rng = np.random.default_rng(7)
        self.monkeys = []
        nx, ny, nz = COLUMN
        spacing = 1.05 * SUZANNE_WIDTH
        for k in range(nz):
            for i in range(nx):
                for j in range(ny):
                    center = (
                        (i - 0.5 * (nx - 1)) * spacing,
                        (j - 0.5 * (ny - 1)) * spacing,
                        BUCKET_HEIGHT + 0.15 + k * spacing,
                    )
                    axis = rng.normal(size=3)
                    rotation = wp.quat_from_axis_angle(
                        wp.vec3(*(axis / np.linalg.norm(axis))), rng.uniform(0, 2 * math.pi)
                    )
                    body = builder.add_body(xform=wp.transform(wp.vec3(*center), rotation))
                    builder.add_shape_mesh(body, mesh=monkey, cfg=monkey_cfg, color=PALETTE[len(self.monkeys) % 4])
                    self.monkeys.append(body)

        # A spring grabs the bucket and tips it over its far bottom edge, toward +x.
        self.pivot = wp.vec3(RADIUS_BOTTOM, 0.0, 0.0)
        self.end_time = SETTLE_TIME + TIP_TIME + HOLD_TIME + 2.0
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
        self.inside_settled = None

        viewer.set_model(self.model)
        viewer.set_camera(wp.vec3(1.6, -1.6, 1.2), pitch=-25.0, yaw=135.0)

        self.graph = None
        if self.model.device.is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        for step in range(self.sim_steps):
            self.pipeline.collide(self.state_0, self.contacts, dt=self.sim_dt)
            self.state_0.clear_forces()
            wp.launch(
                _tip_bucket,
                dim=1,
                inputs=[
                    self.time,
                    step * self.sim_dt,
                    self.bucket,
                    self.pivot,
                    SETTLE_TIME,
                    TIP_TIME,
                    HOLD_TIME,
                    TIP_ANGLE,
                    TIP_LIFT,
                    self.state_0.body_q,
                    self.state_0.body_qd,
                    self.model.body_com,
                ],
                outputs=[self.state_0.body_f],
            )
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

    def monkeys_inside(self, body_q: np.ndarray) -> int:
        """Monkeys whose center lies inside the bucket's cup, in the bucket frame."""
        bucket = body_q[self.bucket]
        rotation = wp.quat(*bucket[3:7])
        count = 0
        for body in self.monkeys:
            local = wp.quat_rotate_inv(rotation, wp.vec3(*(body_q[body, :3] - bucket[:3])))
            radius = (
                RADIUS_BOTTOM + (RADIUS_TOP - RADIUS_BOTTOM) * min(max(local[2], 0.0), BUCKET_HEIGHT) / BUCKET_HEIGHT
            )
            if 0.0 < local[2] < BUCKET_HEIGHT + 0.5 * SUZANNE_WIDTH and math.hypot(local[0], local[1]) < radius:
                count += 1
        return count

    def bucket_up(self, body_q: np.ndarray) -> float:
        """z component of the bucket's axis."""
        return float(wp.quat_rotate(wp.quat(*body_q[self.bucket, 3:7]), wp.vec3(0.0, 0.0, 1.0))[2])

    def test_post_step(self):
        frame = round(self.sim_time / self.frame_dt)
        checkpoint = self.inside_settled is None and self.sim_time >= SETTLE_TIME - 0.05
        if frame % 30 != 0 and not checkpoint:
            return
        body_q = self.state_0.body_q.numpy()
        assert np.isfinite(body_q).all(), "nonfinite body pose"
        lowest = float(body_q[self.monkeys, 2].min())
        assert lowest > 0.0, f"a monkey fell through the ground: z = {lowest:.3f} m"
        if checkpoint:
            self.inside_settled = self.monkeys_inside(body_q)
            logger.info("Bucket: %d of %d monkeys inside after settling", self.inside_settled, len(self.monkeys))
            assert self.inside_settled >= 70, f"only {self.inside_settled} monkeys landed in the bucket"

    def test_final(self):
        body_q = self.state_0.body_q.numpy()
        assert np.isfinite(body_q).all()
        if self.sim_time >= self.end_time - 0.05:
            inside = self.monkeys_inside(body_q)
            up = self.bucket_up(body_q)
            logger.info("Bucket: axis z %.2f, %d monkeys still inside", up, inside)
            assert up < 0.5, f"the bucket did not tip over (axis z {up:.2f})"
            assert len(self.monkeys) - inside >= 30, f"only {len(self.monkeys) - inside} monkeys poured out"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument("--substeps", type=int, default=2, help="PhoenX substeps per collision step.")
        parser.add_argument("--iterations", type=int, default=4, help="Solver iterations per substep.")
        parser.add_argument("--collision-steps", type=int, default=2, help="Collision steps per frame.")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
