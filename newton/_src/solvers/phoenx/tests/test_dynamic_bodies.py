# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Runtime body, shape, and joint creation in :class:`SolverPhoenX`.

Every scene creates and removes rows from device kernels inside the same CUDA graph that
collides and steps, so the tests cover the capturable end-to-end path.
"""

from __future__ import annotations

import ctypes
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.geometry.broad_phase_implicit_tree import BroadPhaseImplicitTree
from newton.solvers import phoenx

_HALF = 0.05
_DT = 1.0 / 60.0


@wp.func
def _add_box(dyn: phoenx.DynamicsData, position: wp.vec3, world: int) -> int:
    body_desc = phoenx.BodyDesc()
    body_desc.pose = wp.transform(position, wp.quat_identity())
    body_desc.mass = 1.0
    moment = 2.0 / 3.0 * _HALF * _HALF
    body_desc.inertia = wp.mat33(moment, 0.0, 0.0, 0.0, moment, 0.0, 0.0, 0.0, moment)
    body_desc.world = world
    body = phoenx.add_body(dyn, body_desc)
    if body < 0:
        return body
    shape = phoenx.ShapeDesc()
    shape.type = int(newton.GeoType.BOX)
    shape.transform = wp.transform_identity()
    shape.scale = wp.vec3(_HALF)
    shape.gap = 0.01
    shape.mu = 0.8
    shape.collision_group = 1
    shape.flags = int(newton.ShapeFlags.COLLIDE_SHAPES | newton.ShapeFlags.VISIBLE)
    shape.prototype = -1
    phoenx.add_shape(dyn, body, shape)
    return body


@wp.kernel
def _spawn_column_kernel(dyn: phoenx.DynamicsData, x: wp.array[float], z: float, out: wp.array[int]):
    """Spawn one box per entry of ``x`` once ``x`` is armed; each launch disarms it."""
    i = wp.tid()
    out[i] = _add_box(dyn, wp.vec3(x[i], 0.0, z), 0)


@wp.kernel
def _spawn_per_world_kernel(dyn: phoenx.DynamicsData, out: wp.array[int]):
    """One box per world, stacked at one spot; worlds must not collide with each other."""
    i = wp.tid()
    out[i] = _add_box(dyn, wp.vec3(0.0, 0.0, _HALF + 2.0 * _HALF * float(i)), i)


@wp.kernel
def _remove_bodies_kernel(dyn: phoenx.DynamicsData, bodies: wp.array[int]):
    phoenx.remove_body(dyn, bodies[wp.tid()])


@wp.kernel
def _pendulum_kernel(dyn: phoenx.DynamicsData, drive_angle: float, out: wp.array[int]):
    bob = _add_box(dyn, wp.vec3(0.5, 0.0, 2.0), 0)
    desc = phoenx.joint_desc(
        -1,
        bob,
        wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity()),
        wp.transform(wp.vec3(-0.5, 0.0, 0.0), wp.quat_identity()),
    )
    desc.angular_axes = wp.mat33(0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    desc.angular_count = 1
    if drive_angle != 0.0:
        desc.target_mode[0] = int(newton.JointTargetMode.POSITION)
        desc.target_ke[0] = 2000.0
        desc.target_kd[0] = 50.0
    out[0] = bob
    out[1] = phoenx.add_joint(dyn, desc)


@wp.kernel
def _attach_existing_kernel(dyn: phoenx.DynamicsData, joints: wp.array[int]):
    desc = phoenx.joint_desc(0, 1, wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_identity()), wp.transform_identity())
    joints[0] = phoenx.add_joint(dyn, desc)


@wp.kernel
def _spawn_hull_kernel(dyn: phoenx.DynamicsData, prototype: int, scale: float, out: wp.array[int]):
    body_desc = phoenx.BodyDesc()
    body_desc.pose = wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity())
    body_desc.mass = 1.0
    body_desc.inertia = wp.identity(3, dtype=float) * 0.01
    body = phoenx.add_body(dyn, body_desc)
    shape = phoenx.ShapeDesc()
    shape.type = int(newton.GeoType.CONVEX_MESH)
    shape.transform = wp.transform_identity()
    shape.scale = wp.vec3(scale)
    shape.gap = 0.01
    shape.mu = 0.8
    shape.collision_group = 1
    shape.flags = int(newton.ShapeFlags.COLLIDE_SHAPES | newton.ShapeFlags.VISIBLE)
    shape.prototype = prototype
    out[0] = body
    out[1] = phoenx.add_shape(dyn, body, shape)


@wp.func
def _add_welded_box(dyn: phoenx.DynamicsData, out: wp.array[int]):
    """A box fixed to the world; a helper that forwards ``dyn`` one more level."""
    box = _add_box(dyn, wp.vec3(0.5, 0.0, 2.0), 0)
    out[0] = box
    out[1] = phoenx.add_joint(dyn, phoenx.joint_desc(-1, box, wp.transform_identity(), wp.transform_identity()))


@wp.kernel
def _spawn_and_remove_kernel(dyn: phoenx.DynamicsData, out: wp.array[int]):
    """Add a welded box and remove the body again before the next step commits it."""
    _add_welded_box(dyn, out)
    phoenx.remove_body(dyn, out[0])


@wp.kernel
def _remove_joint_kernel(dyn: phoenx.DynamicsData, joints: wp.array[int]):
    phoenx.remove_joint(dyn, joints[wp.tid()])


@wp.kernel
def _add_slider_drive_kernel(dyn: phoenx.DynamicsData, body: int, x: float, joints: wp.array[int]):
    """Attach a horizontal position servo to an existing resting box."""
    desc = phoenx.joint_desc(
        -1,
        body,
        wp.transform(wp.vec3(x, 0.0, _HALF), wp.quat_identity()),
        wp.transform_identity(),
    )
    desc.linear_count = 1
    desc.target_mode[0] = int(newton.JointTargetMode.POSITION)
    desc.target_ke[0] = 1000.0
    desc.target_kd[0] = 50.0
    joints[0] = phoenx.add_joint(dyn, desc)


_CHAIN_SPACING = 0.15


@wp.kernel
def _link_chain_kernel(dyn: phoenx.DynamicsData, bodies: wp.array[int], order: wp.array[int], handles: wp.array[int]):
    """Join a row of boxes into a hanging ball-joint chain, one link per thread in ``order``."""
    link = order[wp.tid()]
    parent = -1
    parent_xform = wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity())
    if link > 0:
        parent = bodies[link - 1]
        parent_xform = wp.transform(wp.vec3(_CHAIN_SPACING, 0.0, 0.0), wp.quat_identity())
    desc = phoenx.joint_desc(parent, bodies[link], parent_xform, wp.transform_identity())
    desc.angular_axes = wp.identity(3, dtype=float)
    desc.angular_count = 3
    handles[link] = phoenx.add_joint(dyn, desc)


@wp.kernel
def _joint_rows_kernel(dyn: phoenx.DynamicsData, handles: wp.array[int], rows: wp.array[int]):
    rows[wp.tid()] = phoenx.joint_index(dyn, handles[wp.tid()])


def _run_chain(order: list[int], remove_last: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Link a chain in the given thread order; return its joint rows and final poses."""
    links = len(order)
    builder = newton.ModelBuilder()
    bodies = []
    for link in range(links):
        body = builder.add_body(xform=wp.transform(wp.vec3(_CHAIN_SPACING * link, 0.0, 2.0), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.04, hy=0.04, hz=0.04)
        bodies.append(body)
    builder.reserve_dynamic_capacity(joints=links)
    model = builder.finalize()
    solver = newton.solvers.SolverPhoenX(model, joint_mode="maximal_pgs", step_layout="single_world", substeps=4)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    handles = wp.zeros(links, dtype=int)
    wp.launch(
        _link_chain_kernel,
        dim=links,
        inputs=[solver.dynamics.data, wp.array(bodies, dtype=int), wp.array(order, dtype=int), handles],
    )

    def step():
        solver.step(state_0, state_1, control, None, _DT)
        state_0.assign(state_1)

    with wp.ScopedCapture() as capture:
        step()
    for _ in range(30):
        wp.capture_launch(capture.graph)
    rows = wp.zeros(links, dtype=int)
    wp.launch(_joint_rows_kernel, dim=links, inputs=[solver.dynamics.data, handles, rows])
    if remove_last:
        wp.launch(_remove_joint_kernel, dim=1, inputs=[solver.dynamics.data, handles[links - 1 :]])
        for _ in range(30):
            wp.capture_launch(capture.graph)
    return rows.numpy(), state_0.body_q.numpy()


@wp.kernel
def _hang_kernel(dyn: phoenx.DynamicsData, bodies: wp.array[int], link: int, handles: wp.array[int]):
    """Hang box ``link`` from the world by a ball joint at its centre."""
    body = bodies[link]
    anchor = wp.transform(wp.vec3(_CHAIN_SPACING * float(link), 0.0, 2.0), wp.quat_identity())
    desc = phoenx.joint_desc(-1, body, anchor, wp.transform_identity())
    desc.angular_axes = wp.identity(3, dtype=float)
    desc.angular_count = 3
    handles[link] = phoenx.add_joint(dyn, desc)


def _rehang(first: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Hang boxes in the thread order ``first``, release them, then hang box 2 alone.

    Returns the rows of the final joint and the final poses.
    """
    builder = newton.ModelBuilder()
    bodies = []
    for link in range(3):
        body = builder.add_body(xform=wp.transform(wp.vec3(_CHAIN_SPACING * link, 0.0, 2.0), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.04, hy=0.04, hz=0.04)
        bodies.append(body)
    builder.reserve_dynamic_capacity(joints=4)
    model = builder.finalize()
    solver = newton.solvers.SolverPhoenX(model, joint_mode="maximal_pgs", step_layout="single_world", substeps=4)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    dyn = solver.dynamics.data
    body_array = wp.array(bodies, dtype=int)
    handles = wp.full(3, -1, dtype=int)

    def step():
        solver.step(state_0, state_1, control, None, _DT)
        state_0.assign(state_1)

    with wp.ScopedCapture() as capture:
        step()
    for link in first:
        # One launch per joint fixes the order in which handles are popped.
        wp.launch(_hang_kernel, dim=1, inputs=[dyn, body_array, link, handles])
    for _ in range(3):
        wp.capture_launch(capture.graph)
    wp.launch(_remove_joint_kernel, dim=len(first), inputs=[dyn, handles])
    for _ in range(3):
        wp.capture_launch(capture.graph)
    wp.launch(_hang_kernel, dim=1, inputs=[dyn, body_array, 2, handles])
    for _ in range(10):
        wp.capture_launch(capture.graph)
    rows = wp.zeros(1, dtype=int)
    wp.launch(_joint_rows_kernel, dim=1, inputs=[dyn, handles[2:], rows])
    return rows.numpy(), state_0.body_q.numpy()


class _Scene:
    """Ground plane plus reserved rows, stepped by one captured collide + step graph."""

    def __init__(
        self,
        bodies: int,
        shapes: int,
        joints: int = 0,
        prototype: bool = False,
        worlds: int = 0,
        broad_phase: str | None = None,
        **solver_kwargs,
    ):
        builder = newton.ModelBuilder()
        for _ in range(worlds):
            builder.begin_world()
            builder.end_world()
        builder.add_ground_plane()
        prototypes = []
        if prototype:
            hull = newton.Mesh.create_box(_HALF, duplicate_vertices=False)
            prototypes.append(builder.add_shape_convex_hull(-1, xform=wp.transform((5.0, 0.0, 0.0)), mesh=hull))
        self.prototype = prototypes[0] if prototypes else -1
        builder.reserve_dynamic_capacity(bodies=bodies, shapes=shapes, joints=joints, prototype_shapes=prototypes)
        self.model = builder.finalize()
        kwargs = {"joint_mode": "maximal_pgs", "step_layout": "single_world", "substeps": 4}
        kwargs.update(solver_kwargs)
        if broad_phase is not None:
            kwargs["collision_pipeline"] = newton.CollisionPipeline(
                self.model, broad_phase=broad_phase, contact_matching="sticky", rigid_contact_max=8 * shapes
            )
        self.solver = newton.solvers.SolverPhoenX(self.model, **kwargs)
        self.dyn = self.solver.dynamics
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.contacts = self.model._collision_pipeline.contacts()
        self.graph = None

    def _simulate(self):
        self.solver.collide(self.state_0, self.contacts)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, _DT)
        wp.copy(self.state_0.body_q, self.state_1.body_q)
        wp.copy(self.state_0.body_qd, self.state_1.body_qd)

    def run(self, frames: int):
        if self.graph is None:
            with wp.ScopedCapture() as capture:
                self._simulate()
            self.graph = capture.graph
        for _ in range(frames):
            wp.capture_launch(self.graph)

    def body_q(self, bodies) -> np.ndarray:
        return self.state_0.body_q.numpy()[np.asarray(bodies)]


class TestDynamicsHandle(unittest.TestCase):
    def test_device_handle_stays_small(self):
        # Warp passes structs to functions by value; once a struct exceeds about 8 KB, forwarding
        # it through nested functions (a user helper calling add_body) copies it through local
        # memory on every call, which made each add_body cost tens of microseconds.
        self.assertLess(ctypes.sizeof(phoenx.DynamicsData.ctype), 8192)


@unittest.skipUnless(wp.is_cuda_available(), "runtime creation tests require CUDA graph capture")
class TestDynamicBodies(unittest.TestCase):
    def test_spawned_boxes_settle_on_ground(self):
        scene = _Scene(bodies=4, shapes=4)
        bodies = wp.zeros(4, dtype=int)
        x = wp.array([0.0, 0.3, 0.6, 0.9], dtype=float)
        wp.launch(_spawn_column_kernel, dim=4, inputs=[scene.dyn.data, x, 0.3, bodies])
        scene.run(90)
        z = scene.body_q(bodies.numpy())[:, 2]
        np.testing.assert_allclose(z, _HALF, atol=2.0e-3)
        self.assertEqual(int(scene.dyn.error_count.numpy()[0]), 0)

    def test_tree_broad_phase_spawns_onto_sleeping_body(self):
        # Runtime shapes work with the implicit tree as with sweep and prune. With sleeping
        # the tree queries only from awake shapes, so a box spawned above a sleeping box
        # must still find it.
        scene = _Scene(bodies=4, shapes=4, broad_phase="tree", sleeping_velocity_threshold=0.05)
        self.assertIsInstance(scene.model._collision_pipeline.broad_phase, BroadPhaseImplicitTree)
        bottom = wp.zeros(1, dtype=int)
        top = wp.zeros(1, dtype=int)
        x = wp.zeros(1, dtype=float)
        wp.launch(_spawn_column_kernel, dim=1, inputs=[scene.dyn.data, x, _HALF, bottom])
        scene.run(90)
        slot = int(bottom.numpy()[0]) - scene.model._dynamic_capacity.body_start + 1
        self.assertGreaterEqual(int(scene.solver.world.bodies.island_root.numpy()[slot]), 0)  # asleep
        wp.launch(_spawn_column_kernel, dim=1, inputs=[scene.dyn.data, x, 0.4, top])
        scene.run(90)
        np.testing.assert_allclose(scene.body_q(top.numpy())[0, 2], 3.0 * _HALF, atol=3.0e-3)
        self.assertEqual(int(scene.dyn.error_count.numpy()[0]), 0)

    def test_spare_reserved_slots_survive_commit(self):
        # Rebuilding the free lists of the body and shape pools once read an empty per-row
        # slot array for every still-free slot, an illegal memory access in any scene that
        # reserves more rows than it fills.
        scene = _Scene(bodies=4, shapes=4)
        body = wp.zeros(1, dtype=int)
        x = wp.array([0.0], dtype=float)
        wp.launch(_spawn_column_kernel, dim=1, inputs=[scene.dyn.data, x, 0.3, body])
        scene.run(2)
        wp.synchronize()
        self.assertLess(scene.body_q(body.numpy())[0, 2], 0.3)
        self.assertEqual(int(scene.dyn.error_count.numpy()[0]), 0)

    def test_contact_capacity_budgets_reserved_shapes(self):
        # Newton's neighbor budget only sees the finalized shapes. A scene that spawns all its
        # bodies at runtime once got the minimum capacity and dropped contacts of a cube pile.
        scene = _Scene(bodies=512, shapes=512)
        self.assertGreaterEqual(scene.contacts.rigid_contact_max, 512 * 8 * 10)

    def test_removed_support_drops_box_and_slot_is_reused(self):
        scene = _Scene(bodies=2, shapes=2)
        bottom = wp.zeros(1, dtype=int)
        top = wp.zeros(1, dtype=int)
        wp.launch(_spawn_column_kernel, dim=1, inputs=[scene.dyn.data, wp.array([0.0], dtype=float), _HALF, bottom])
        wp.launch(_spawn_column_kernel, dim=1, inputs=[scene.dyn.data, wp.array([0.0], dtype=float), 3 * _HALF, top])
        scene.run(60)
        self.assertAlmostEqual(float(scene.body_q(top.numpy())[0, 2]), 3 * _HALF, delta=3.0e-3)

        wp.launch(_remove_bodies_kernel, dim=1, inputs=[scene.dyn.data, bottom])
        scene.run(60)
        self.assertAlmostEqual(float(scene.body_q(top.numpy())[0, 2]), _HALF, delta=3.0e-3)
        # The removed slot was quarantined for one commit, then freed for reuse.
        np.testing.assert_array_equal(scene.dyn.bodies.data.counts.numpy()[:2], [1, 1])

        # The reused slot starts clean far from its previous contacts.
        again = wp.zeros(1, dtype=int)
        wp.launch(_spawn_column_kernel, dim=1, inputs=[scene.dyn.data, wp.array([1.0], dtype=float), _HALF, again])
        self.assertEqual(int(again.numpy()[0]), int(bottom.numpy()[0]))
        scene.run(30)
        q = scene.body_q(again.numpy())[0]
        np.testing.assert_allclose(q[:3], [1.0, 0.0, _HALF], atol=3.0e-3)
        qd = scene.state_0.body_qd.numpy()[again.numpy()[0]]
        self.assertLess(float(np.linalg.norm(qd)), 1.0e-2)

    def test_convex_hull_from_prototype_is_rescaled(self):
        scene = _Scene(bodies=1, shapes=1, prototype=True)
        ids = wp.zeros(2, dtype=int)
        wp.launch(_spawn_hull_kernel, dim=1, inputs=[scene.dyn.data, scene.prototype, 2.0, ids])
        scene.run(90)
        self.assertAlmostEqual(float(scene.body_q([ids.numpy()[0]])[0, 2]), 2.0 * _HALF, delta=3.0e-3)
        shape = int(ids.numpy()[1])
        np.testing.assert_allclose(scene.model.shape_collision_aabb_upper.numpy()[shape], 2.0 * _HALF, rtol=1.0e-5)
        # The prototype only lends geometry.
        self.assertFalse(scene.model.shape_flags.numpy()[scene.prototype] & int(newton.ShapeFlags.COLLIDE_SHAPES))

    def test_runtime_shapes_respect_worlds(self):
        scene = _Scene(bodies=2, shapes=2, worlds=2)
        ids = wp.zeros(2, dtype=int)
        wp.launch(_spawn_per_world_kernel, dim=2, inputs=[scene.dyn.data, ids])
        scene.run(60)
        np.testing.assert_allclose(scene.body_q(ids.numpy())[:, 2], _HALF, atol=3.0e-3)

    def test_full_pool_reports_errors(self):
        scene = _Scene(bodies=2, shapes=2)
        bodies = wp.zeros(3, dtype=int)
        wp.launch(
            _spawn_column_kernel, dim=3, inputs=[scene.dyn.data, wp.array([0.0, 0.3, 0.6], dtype=float), 0.3, bodies]
        )
        self.assertEqual(int(np.count_nonzero(bodies.numpy() < 0)), 1)
        self.assertEqual(int(scene.dyn.error_count.numpy()[0]), 1)

    def test_runtime_revolute_holds_hinge_and_drive(self):
        scene = _Scene(bodies=1, shapes=1, joints=1)
        ids = wp.zeros(2, dtype=int)
        wp.launch(_pendulum_kernel, dim=1, inputs=[scene.dyn.data, 0.0, ids])
        scene.run(60)
        bob = scene.body_q([ids.numpy()[0]])[0]
        rotation = wp.quat(*bob[3:].tolist())
        anchor = np.asarray(bob[:3]) + np.asarray(wp.quat_rotate(rotation, wp.vec3(-0.5, 0.0, 0.0)))
        np.testing.assert_allclose(anchor, [0.0, 0.0, 2.0], atol=5.0e-3)
        self.assertLess(float(bob[2]), 1.9)  # swinging

        # A position drive to the authored zero angle holds the bob horizontal.
        driven = _Scene(bodies=1, shapes=1, joints=1)
        wp.launch(_pendulum_kernel, dim=1, inputs=[driven.dyn.data, 1.0, ids])
        driven.run(60)
        self.assertAlmostEqual(float(driven.body_q([ids.numpy()[0]])[0, 2]), 2.0, delta=0.05)

        # Removing the joint releases the bob.
        wp.launch(_remove_joint_kernel, dim=1, inputs=[driven.dyn.data, ids[1:]])
        driven.run(30)
        self.assertLess(float(driven.body_q([ids.numpy()[0]])[0, 2]), 1.7)

    def test_joints_added_in_one_step_ignore_thread_order(self):
        """Solve joints added by concurrent threads in descriptor order, independent of thread order.

        Handles keep addressing their joints after the step assigns the rows.
        """
        forward_rows, forward_q = _run_chain(list(range(8)))
        reverse_rows, reverse_q = _run_chain(list(reversed(range(8))))
        np.testing.assert_array_equal(forward_rows, reverse_rows)
        np.testing.assert_array_equal(forward_q, reverse_q)
        self.assertLess(float(forward_q[-1, 2]), 1.95, "the chain did not swing")

        # Removing the last link's handle detaches only that box.
        _, released_q = _run_chain(list(reversed(range(8))), remove_last=True)
        gaps = np.linalg.norm(np.diff(released_q[:, :3], axis=0), axis=1)
        self.assertGreater(float(gaps[-1]), 2.0 * _CHAIN_SPACING)
        np.testing.assert_allclose(gaps[:-1], _CHAIN_SPACING, atol=0.01)

    def test_rows_of_later_joints_ignore_earlier_thread_order(self):
        """Joints added after earlier ones were released take the same rows whatever order those were added in.

        Thread order decides which handle each earlier joint got; its row follows its descriptor.
        A later joint must not inherit the handles' order through the free list.
        """
        forward_rows, forward_q = _rehang([0, 1])
        reverse_rows, reverse_q = _rehang([1, 0])
        np.testing.assert_array_equal(forward_rows, reverse_rows)
        np.testing.assert_array_equal(forward_q, reverse_q)

    def test_body_removal_cascades_to_shapes_and_joints(self):
        scene = _Scene(bodies=1, shapes=1, joints=1)
        ids = wp.zeros(2, dtype=int)
        wp.launch(_pendulum_kernel, dim=1, inputs=[scene.dyn.data, 0.0, ids])
        scene.run(5)
        wp.launch(_remove_bodies_kernel, dim=1, inputs=[scene.dyn.data, ids[:1]])
        scene.run(3)
        for pool in (scene.dyn.bodies, scene.dyn.shapes, scene.dyn.joints):
            np.testing.assert_array_equal(pool.data.counts.numpy()[:2], [0, 1])

    def test_runtime_servo_wakes_sleeping_body_and_releases_it(self):
        """Wake a sleeping box with an inserted servo and allow sleep after removal and reuse."""
        scene = _Scene(bodies=1, shapes=1, joints=1, sleeping_velocity_threshold=0.05, sleeping_time_required=5 * _DT)
        bodies = wp.zeros(1, dtype=int)
        joints = wp.zeros(1, dtype=int)
        wp.launch(_spawn_column_kernel, dim=1, inputs=[scene.dyn.data, wp.array([0.0], dtype=float), _HALF, bodies])
        scene.run(60)
        body = int(bodies.numpy()[0])
        self.assertGreaterEqual(int(scene.solver.bodies.island_root.numpy()[body + 1]), 0)
        joint = scene.dyn.capacity.joint_start
        target = int(scene.model.joint_target_q_start.numpy()[joint])
        targets = scene.control.joint_target_q.numpy()
        targets[target] = 0.2
        scene.control.joint_target_q.assign(targets)

        # Reuse the captured graph and the same quarantined joint slot for both commands.
        for _ in range(2):
            x = float(scene.body_q([body])[0, 0])
            wp.launch(_add_slider_drive_kernel, dim=1, inputs=[scene.dyn.data, body, x, joints])
            self.assertEqual(int(joints.numpy()[0]), joint)
            scene.run(1)
            self.assertEqual(int(scene.solver.bodies.island_root.numpy()[body + 1]), -1)
            scene.run(29)
            self.assertGreater(float(scene.body_q([body])[0, 0]) - x, 0.1)
            wp.launch(_remove_joint_kernel, dim=1, inputs=[scene.dyn.data, joints])
            scene.run(60)
            self.assertGreaterEqual(int(scene.solver.bodies.island_root.numpy()[body + 1]), 0)
            np.testing.assert_array_equal(scene.dyn.joints.data.counts.numpy()[:2], [0, 1])
        self.assertEqual(int(scene.dyn.error_count.numpy()[0]), 0)

    def test_rows_removed_before_their_commit_are_never_written(self):
        scene = _Scene(bodies=1, shapes=1, joints=1)
        ids = wp.zeros(2, dtype=int)
        wp.launch(_spawn_and_remove_kernel, dim=1, inputs=[scene.dyn.data, ids])
        mass = scene.model.body_mass.numpy()[ids.numpy()[0]]
        scene.run(2)  # cancelled, then out of quarantine
        for pool in (scene.dyn.bodies, scene.dyn.shapes, scene.dyn.joints):
            np.testing.assert_array_equal(pool.data.counts.numpy()[:2], [0, 1])
        self.assertEqual(scene.model.body_mass.numpy()[ids.numpy()[0]], mass)
        self.assertEqual(int(scene.dyn.error_count.numpy()[0]), 0)

        # The slots are handed out again and simulate normally.
        bodies = wp.zeros(1, dtype=int)
        wp.launch(_spawn_column_kernel, dim=1, inputs=[scene.dyn.data, wp.array([0.0], dtype=float), 0.3, bodies])
        self.assertEqual(int(bodies.numpy()[0]), int(ids.numpy()[0]))
        scene.run(90)
        self.assertAlmostEqual(float(scene.body_q(bodies.numpy())[0, 2]), _HALF, delta=3.0e-3)

    def test_runtime_grasp_couples_to_exact_mechanism(self):
        """A block-owned grasp holds a payload against gravity, then releases it."""
        builder = newton.ModelBuilder()
        anchor = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(np.eye(3) * 0.1),
        )
        builder.add_link(
            xform=wp.transform(wp.vec3(0.5, 0.0, 2.0), wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(np.eye(3) * 0.1),
        )
        joint = builder.add_joint_fixed(
            -1, anchor, parent_xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity())
        )
        builder.add_articulation([joint])
        builder.reserve_dynamic_capacity(joints=1)
        model = builder.finalize()
        exact = np.zeros(model.joint_count, dtype=bool)
        exact[joint] = True
        pipeline = newton.CollisionPipeline(model)
        solver = newton.solvers.SolverPhoenX(
            model,
            collision_pipeline=pipeline,
            joint_mode="maximal_pgs",
            direct_joint_mask=exact,
            step_layout="single_world",
            substeps=4,
            solver_iterations=8,
            velocity_iterations=1,
        )
        state, control = model.state(), model.control()
        ids = wp.full(1, -1, dtype=int)
        wp.launch(_attach_existing_kernel, dim=1, inputs=[solver.dynamics.data, ids])
        with wp.ScopedCapture() as capture:
            state.clear_forces()
            solver.step(state, state, control, None, _DT)
        for _ in range(30):
            wp.capture_launch(capture.graph)
        np.testing.assert_allclose(state.body_q.numpy()[:, :3], ((0.0, 0.0, 2.0), (0.5, 0.0, 2.0)), atol=1e-3)
        wp.launch(_remove_joint_kernel, dim=1, inputs=[solver.dynamics.data, ids])
        for _ in range(30):
            wp.capture_launch(capture.graph)
        self.assertLess(float(state.body_q.numpy()[1, 2]), 1.0)
        self.assertAlmostEqual(float(state.body_q.numpy()[0, 2]), 2.0, delta=1e-4)
        self.assertEqual(int(solver.dynamics.error_count.numpy()[0]), 0)
        exact[-1] = True
        with self.assertRaisesRegex(ValueError, "Reserved runtime joints"):
            newton.solvers.SolverPhoenX(
                model, joint_mode="maximal_pgs", direct_joint_mask=exact, step_layout="single_world"
            )

    def test_unsupported_configurations_raise(self):
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        builder.reserve_dynamic_capacity(bodies=1, shapes=1, joints=1)
        model = builder.finalize()
        with self.assertRaises(ValueError):
            newton.CollisionPipeline(model, broad_phase="explicit")
        with self.assertRaises(ValueError):
            newton.solvers.SolverPhoenX(model, joint_mode="maximal_direct")

    def test_runtime_body_falls_in_a_reduced_articulation_scene(self):
        """Reduced scenes still integrate runtime bodies, whose rows start static."""
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        link = builder.add_link(xform=wp.transform(wp.vec3(3.0, 0.0, 0.2), wp.quat_identity()))
        builder.add_shape_box(link, hx=0.2, hy=0.2, hz=0.2)
        builder.add_articulation([builder.add_joint_free(link)])
        builder.reserve_dynamic_capacity(bodies=1, shapes=1)
        model = builder.finalize()
        solver = newton.solvers.SolverPhoenX(model, joint_mode="reduced")
        bodies = wp.zeros(1, dtype=int)
        wp.launch(_spawn_column_kernel, dim=1, inputs=[solver.dynamics.data, wp.array([0.0], dtype=float), 2.0, bodies])
        state_0, state_1, control = model.state(), model.state(), model.control()
        contacts = model._collision_pipeline.contacts()
        with wp.ScopedCapture() as capture:
            solver.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, _DT)
            for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
                wp.copy(getattr(state_0, name), getattr(state_1, name))
        for _ in range(90):
            wp.capture_launch(capture.graph)
        np.testing.assert_allclose(state_0.body_q.numpy()[bodies.numpy()[0]][2], _HALF, atol=5.0e-3)

    def test_runtime_bodies_join_and_leave_fused_trees(self):
        """Bodies spawned onto fused trees are solved with the tree they touch, and removal frees them.

        A spawned box that lands on one tree joins that tree's fused substep for as long as only
        that tree touches it. One that lands across two trees is solved by both, each with half
        of its mass. Removing a box leaves the trees at rest and its row reusable.
        """
        builder = newton.ModelBuilder()
        # The trees lie 4 cm apart: keep their contact gap below that.
        builder.default_shape_cfg.gap = 0.005
        builder.add_ground_plane()
        half = 0.14
        for start in (0.0, 0.62):
            first = builder.joint_count
            previous = -1
            for i in range(2):
                link = builder.add_link(xform=wp.transform(wp.vec3(start + 0.3 * i, 0.0, half), wp.quat_identity()))
                builder.add_shape_box(link, hx=half, hy=half, hz=half)
                if previous < 0:
                    builder.add_joint_free(link)
                else:
                    builder.add_joint_revolute(
                        previous,
                        link,
                        parent_xform=wp.transform(wp.vec3(0.15, 0.0, 0.0), wp.quat_identity()),
                        child_xform=wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity()),
                        axis=newton.Axis.Y,
                    )
                previous = link
            builder.add_articulation(list(range(first, builder.joint_count)))
        builder.reserve_dynamic_capacity(bodies=1, shapes=1)
        model = builder.finalize()
        solver = newton.solvers.SolverPhoenX(model, joint_mode="reduced", substeps=4)
        reduced = solver._reduced_articulation
        self.assertIsNotNone(reduced.fused_substep)
        state_0, state_1, control = model.state(), model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
        contacts = model._collision_pipeline.contacts()
        with wp.ScopedCapture() as capture:
            solver.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, _DT)
            for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
                wp.copy(getattr(state_0, name), getattr(state_1, name))

        bodies = wp.zeros(1, dtype=int)
        top = 2.0 * half + _HALF

        def spawn(x: float) -> int:
            wp.launch(
                _spawn_column_kernel, dim=1, inputs=[solver.dynamics.data, wp.array([x], dtype=float), 0.5, bodies]
            )
            return int(bodies.numpy()[0])

        def settle() -> tuple[np.ndarray, int, int]:
            for _ in range(90):
                wp.capture_launch(capture.graph)
            owners = solver.world.bodies.reduced.external_owner.numpy()[1:]
            cross = int(reduced.contact_block_system.cross_column_count.numpy()[0])
            return state_0.body_q.numpy(), owners, cross

        links = np.arange(4)
        for x, owner in ((0.15, 0), (0.77, 1)):
            with self.subTest(owner=owner):
                box = spawn(x)
                self.assertGreaterEqual(box, 0)
                body_q, owners, cross = settle()
                # The box rests on the tree below it, which solves it in its own block.
                np.testing.assert_allclose(body_q[box, 2], top, atol=5.0e-3)
                np.testing.assert_allclose(body_q[links, 2], half, atol=5.0e-3)
                self.assertEqual(int(owners[box]), owner)
                self.assertEqual(cross, 0)
                wp.launch(_remove_bodies_kernel, dim=1, inputs=[solver.dynamics.data, bodies])
                body_q, owners, cross = settle()
                np.testing.assert_allclose(body_q[links, 2], half, atol=5.0e-3)
                self.assertTrue(np.all(owners < 0))
                self.assertEqual(cross, 0)

        # Across the gap between the trees both carry the box: each solves it with half its mass.
        box = spawn(0.46)
        body_q, owners, cross = settle()
        np.testing.assert_allclose(body_q[box, 2], top, atol=5.0e-3)
        np.testing.assert_allclose(body_q[links, 2], half, atol=5.0e-3)
        self.assertEqual(int(owners[box]), -2)
        self.assertEqual(cross, 0)
        self.assertEqual(int(solver.dynamics.error_count.numpy()[0]), 0)


@unittest.skipUnless(wp.is_cuda_available(), "runtime creation tests require CUDA graph capture")
class TestDeviceSpawnDeterminism(unittest.TestCase):
    def test_suzanne_flood_is_bitwise_reproducible(self):
        # The flood throws monkeys from a device kernel. Spawning from parallel threads handed
        # out body rows in thread order, so two identical runs diverged within 100 frames.
        import newton.viewer  # noqa: PLC0415
        from newton.examples.phoenx.example_phoenx_suzanne_flood import Example  # noqa: PLC0415

        def run():
            args = Example.create_parser().parse_args(["--procedural", "--max-bodies", "160"])
            example = Example(newton.viewer.ViewerNull(), args)
            for _ in range(150):
                example.step()
            count = int(example.contacts.rigid_contact_count.numpy()[0])
            return example.state_0.body_q.numpy(), count, example.live_bodies()

        q_a, contacts_a, live_a = run()
        q_b, contacts_b, live_b = run()
        self.assertEqual(live_a, 160)
        self.assertGreater(contacts_a, 0)
        self.assertEqual((live_a, contacts_a), (live_b, contacts_b))
        np.testing.assert_array_equal(q_a, q_b)


if __name__ == "__main__":
    unittest.main()
