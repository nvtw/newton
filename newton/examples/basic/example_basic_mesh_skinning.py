# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Mesh Skinning

Rigs a plain triangle mesh automatically and animates it in real time. The
mesh is a cartoon quadruped built procedurally with marching cubes; any
triangle mesh works the same way. A skeleton is extracted from the mesh surface, skinning weights are computed by
bone heat diffusion, and every frame the joints are rotated procedurally and
the mesh is deformed on the GPU. On CUDA devices the whole frame update
(animation, forward kinematics, skinning) runs as one captured CUDA graph.

Success criteria:
- A four-legged creature stands on the ground, with its extracted skeleton
  drawn as lines through its body; legs, neck, head and tail each have their
  own bones and no bone leaves the body.
- The creature's limbs, head and tail swing smoothly, and the mesh bends at the
  joints without tearing, collapsing, or bulging.
- The Skinning combo switches between linear blend, dual quaternion and
  center-of-rotation skinning; linear blend visibly thins bent joints.

Runs:
- `python -m newton.examples basic_mesh_skinning`
"""

import math

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.geometry import MeshSkinning, compute_mesh_skeleton, compute_mesh_skinning_weights


@wp.kernel
def advance_time(time: wp.array[float], dt: float):
    time[0] = time[0] + dt


@wp.kernel
def animate_joints(
    time: wp.array[float],
    axes: wp.array[wp.vec3],
    amplitudes: wp.array[float],
    phases: wp.array[float],
    frequency: float,
    rotations: wp.array[wp.quat],
):
    j = wp.tid()
    angle = amplitudes[j] * wp.sin(2.0 * wp.pi * frequency * time[0] + phases[j])
    rotations[j] = wp.quat_from_axis_angle(axes[j], angle)


@wp.kernel
def bone_lines(
    parents: wp.array[wp.int32],
    transforms: wp.array[wp.transform],
    starts: wp.array[wp.vec3],
    ends: wp.array[wp.vec3],
):
    j = wp.tid()
    p = parents[j]
    end = wp.transform_get_translation(transforms[j])
    start = end
    if p >= 0:
        start = wp.transform_get_translation(transforms[p])
    starts[j] = start
    ends[j] = end


# Capsules (start [m], end [m], radius [m]) of a cartoon quadruped: torso, neck, head, snout,
# tail, and four legs. Their smooth union is meshed into one plain triangle mesh.
CREATURE = [
    ((-0.30, 0.0, 0.42), (0.30, 0.0, 0.44), 0.17),
    ((0.30, 0.0, 0.46), (0.48, 0.0, 0.64), 0.09),
    ((0.52, 0.0, 0.70), (0.60, 0.0, 0.70), 0.11),
    ((0.60, 0.0, 0.66), (0.72, 0.0, 0.64), 0.06),
    ((-0.30, 0.0, 0.46), (-0.62, 0.0, 0.62), 0.04),
] + [((x, y, 0.36), (x + 0.03, y, 0.04), 0.06) for x in (-0.25, 0.25) for y in (-0.1, 0.1)]


def creature_mesh(voxel_size=0.012, blend=0.05):
    """Mesh the smooth union of the creature's capsules with marching cubes."""
    from warp.geometry import IsoSurfaceMarchingCubes  # noqa: PLC0415

    lower = np.array([-0.75, -0.3, -0.05])
    upper = np.array([0.85, 0.3, 0.9])
    count = np.ceil((upper - lower) / voxel_size).astype(int) + 1
    axes = [lower[i] + voxel_size * np.arange(count[i]) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    sdf = None
    for a, b, r in CREATURE:
        a, b = np.asarray(a), np.asarray(b)
        ab = b - a
        t = np.clip(((grid - a) @ ab) / (ab @ ab), 0.0, 1.0)
        d = np.linalg.norm(grid - (a + t[..., None] * ab), axis=-1) - r
        if sdf is None:
            sdf = d
            continue
        h = np.clip(0.5 + 0.5 * (d - sdf) / blend, 0.0, 1.0)  # smooth minimum
        sdf = d * (1.0 - h) + sdf * h - blend * h * (1.0 - h)
    points, indices = IsoSurfaceMarchingCubes.extract(
        wp.array(sdf.astype(np.float32), dtype=float),
        0.0,
        lower=tuple(lower),
        upper=tuple(lower + voxel_size * (count - 1)),
    )
    points = points.numpy().astype(np.float64)
    indices = indices.numpy().reshape(-1, 3)
    # Orient the triangles outward.
    signed = np.einsum("ij,ij->i", points[indices[:, 0]], np.cross(points[indices[:, 1]], points[indices[:, 2]]))
    if signed.sum() < 0.0:
        indices = indices[:, ::-1]
    return points, np.ascontiguousarray(indices, dtype=np.int32)


class Example:
    METHODS = ("Linear blend", "Dual quaternion", "Center of rotation")

    def __init__(self, viewer, args):
        self.viewer = viewer
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.device = wp.get_device()

        # Rig a plain triangle mesh: skeleton, then weights, then the GPU deformer.
        self.points, self.indices = creature_mesh()
        self.skeleton = compute_mesh_skeleton(self.points, self.indices)
        joints, weights = compute_mesh_skinning_weights(self.points, self.indices, self.skeleton)
        self.skinning = MeshSkinning(self.points, self.indices, self.skeleton, joints, weights)

        # Procedural animation: each joint swings about the horizontal axis normal to its bone,
        # with phases that travel from the root to the tips.
        positions = self.skeleton.joint_positions
        parents = self.skeleton.joint_parents
        count = self.skeleton.joint_count
        depth = np.zeros(count)
        thin = float(np.median(self.skeleton.joint_radii))
        axes = np.tile([0.0, 1.0, 0.0], (count, 1))
        amplitudes = np.zeros(count)
        for j in range(1, count):
            depth[j] = depth[parents[j]] + 1.0
            children = np.nonzero(parents == j)[0]
            if len(children) == 0:
                continue
            bone = positions[children].mean(axis=0) - positions[j]
            axis = np.cross(bone, [0.0, 0.0, 1.0])
            if np.linalg.norm(axis) < 1.0e-6 * max(np.linalg.norm(bone), 1.0e-12):
                axis = np.array([0.0, 1.0, 0.0])
            axes[j] = axis / np.linalg.norm(axis)
            # Thin limbs swing widely; the thick torso bends only slightly.
            amplitudes[j] = 0.4 * min(1.0, (thin / self.skeleton.joint_radii[j]) ** 2)
        self.axes = wp.array(axes, dtype=wp.vec3)
        self.amplitudes = wp.array(amplitudes, dtype=float)
        self.phases = wp.array(0.7 * depth, dtype=float)

        self.time = wp.zeros(1, dtype=float)
        self.rotations = self.skinning.rest_joint_rotations()
        self.transforms = wp.empty(count, dtype=wp.transform)
        self.deformed = wp.empty(self.skinning.vertex_count, dtype=wp.vec3)
        self.normals = wp.empty(self.skinning.vertex_count, dtype=wp.vec3)
        self.bone_starts = wp.empty(count, dtype=wp.vec3)
        self.bone_ends = wp.empty(count, dtype=wp.vec3)
        self.indices_wp = wp.array(self.indices.reshape(-1), dtype=wp.int32)
        self.sim_time = 0.0

        self.method = MeshSkinning.Method.CENTER_OF_ROTATION
        self.show_skeleton = True
        self.graphs = {}
        self.capture()

        self.ground = wp.array([wp.transform_identity()], dtype=wp.transform)
        self.ground_color = wp.array([wp.vec3(0.3, 0.32, 0.35)], dtype=wp.vec3)
        self.ground_material = wp.array([wp.vec4(0.5, 0.0, 1.0, 0.0)], dtype=wp.vec4)
        self.viewer.set_camera(wp.vec3(1.45, -1.85, 0.85), pitch=-12.0, yaw=128.0)

    def update(self):
        wp.launch(advance_time, dim=1, inputs=[self.time, self.frame_dt])
        wp.launch(
            animate_joints,
            dim=self.skeleton.joint_count,
            inputs=[self.time, self.axes, self.amplitudes, self.phases, 0.5],
            outputs=[self.rotations],
        )
        self.skinning.compute_joint_transforms(self.rotations, out_transforms=self.transforms)
        self.skinning.deform(self.transforms, out_vertices=self.deformed)
        self.skinning.compute_normals(self.deformed, out_normals=self.normals)
        wp.launch(
            bone_lines,
            dim=self.skeleton.joint_count,
            inputs=[self.skinning.joint_parents, self.transforms],
            outputs=[self.bone_starts, self.bone_ends],
        )

    def capture(self):
        """Capture one frame update per skinning method in a CUDA graph."""
        self.skinning.method = self.method
        if not self.device.is_cuda or self.method in self.graphs:
            return
        self.update()  # load modules before capturing
        wp.copy(self.time, wp.zeros(1, dtype=float))
        with wp.ScopedCapture() as capture:
            self.update()
        self.graphs[self.method] = capture.graph

    def gui(self, ui):
        changed, index = ui.combo("Skinning", int(self.method), list(self.METHODS))
        if changed:
            self.method = MeshSkinning.Method(index)
            self.capture()
        _changed, self.show_skeleton = ui.checkbox("Show Skeleton", self.show_skeleton)

    def step(self):
        graph = self.graphs.get(self.method)
        if graph is not None:
            wp.capture_launch(graph)
        else:
            self.update()
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_shapes(
            "/ground", newton.GeoType.PLANE, (5.0, 5.0), self.ground, self.ground_color, self.ground_material
        )
        self.viewer.log_mesh(
            "/creature",
            self.deformed,
            self.indices_wp,
            self.normals,
            color=(0.62, 0.45, 0.3),
            dynamic=True,
            opacity=0.55 if self.show_skeleton else 1.0,
        )
        self.viewer.log_lines(
            "/skeleton", self.bone_starts, self.bone_ends, (1.0, 0.85, 0.1), hidden=not self.show_skeleton
        )
        self.viewer.end_frame()

    def test_final(self):
        points = self.deformed.numpy()
        assert np.all(np.isfinite(points)), "deformed mesh has non-finite vertices"
        # The creature keeps its size: no vertex moves by more than its height.
        assert np.abs(points - self.points).max() < 1.0, "deformed mesh moved too far"
        # Every leg, the head and the tail get a branch: at least 6 leaves.
        parents = self.skeleton.joint_parents
        leaves = np.setdiff1d(np.arange(self.skeleton.joint_count), parents)
        assert len(leaves) >= 6, f"expected at least 6 skeleton end joints, got {len(leaves)}"
        # The rest pose reproduces the input mesh.
        rest = self.skinning.deform(self.skinning.compute_joint_transforms(self.skinning.rest_joint_rotations()))
        assert np.abs(rest.numpy() - self.points).max() < 1.0e-4, "rest pose does not reproduce the mesh"
        assert math.isfinite(self.sim_time)


if __name__ == "__main__":
    viewer, args = newton.examples.init()
    newton.examples.run(Example(viewer, args), args)
