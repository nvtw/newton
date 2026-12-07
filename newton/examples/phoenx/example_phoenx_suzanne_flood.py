# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Flood a courtyard with thousands of thrown Suzanne monkeys in PhoenX.

Command: python -m newton.examples phoenx_suzanne_flood

A launcher in the middle of an open courtyard, just below the eaves, throws Suzanne monkeys
outward and downward at up to 11 m/s, about 500 per simulated second. Throws toward a nearby
wall are slower, so no monkey is hammered into it, and no throw rises above the launcher, so
no monkey clears the roof; the monkeys bounce off the arcades and pile up on the floor and the
galleries until the pile buries the launcher, at about 43,000 monkeys in Sponza. Every
monkey is the same concave triangle mesh (ears and open eye sockets included), rendered with
999 triangles and collided as a 499-triangle decimation within 4 mm of it (99th percentile)
through a signed distance field baked once for all of them. The courtyard is one static triangle mesh with its own signed distance
field. Bodies are created at runtime from device code, so the whole flood runs inside one
CUDA graph. Speculative contacts catch fast throws before they tunnel into the pile.
Contacts are solved with graph coloring and mass splitting, and each settled
monkey sleeps on its own while the rest of the pile still moves.

The courtyard is the Crytek Sponza atrium when ``Sponza.gltf`` and ``Sponza.bin`` from the
Khronos glTF-Sample-Assets repository (Cryengine Limited License, not distributed with
Newton) are in ``newton.examples.get_local_asset_directory("sponza")``; with the
repository's texture images next to them, the atrium is rendered textured. Otherwise it is a
procedural courtyard with two arcade stories and sloped roofs. The Suzanne meshes
(``assets/suzanne/suzanne.obj`` and ``suzanne_collision.obj``) are decimated from the
Suzanne model of the same repository, which is CC0-1.0.

Success criteria: in test mode, all monkey states stay finite, the live count follows the
spawn rate up to the cap, and no monkey falls through the ground below the courtyard.

Runs:
- `python -m newton.examples phoenx_suzanne_flood`
- `python -m newton.examples phoenx_suzanne_flood --max-bodies 4000`
- `python -m newton.examples phoenx_suzanne_flood --max-bodies 24000`
  - Stops at 24,000 monkeys, about half full.
- `python -m newton.examples phoenx_suzanne_flood --viewer null --num-frames 3600`
- `python -m newton.examples phoenx_suzanne_flood --procedural`
  - Uses the procedural courtyard even when Sponza is installed.
"""

import json
import logging
import math
import tempfile
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.solvers import SolverPhoenX, phoenx

logger = logging.getLogger(__name__)

SUZANNE_WIDTH = 0.4  # ear to ear [m]
SUZANNE_MASS = 2.0  # [kg]
FRICTION = 0.5
CONTACT_GAP = 0.02  # [m]
SDF_RESOLUTION = 64
SPEED_MAX = 11.0  # throw speed [m/s]
# A throw takes at least this long to reach the wall ahead of its spot [s], so monkeys thrown
# at a nearby wall are slow instead of being hammered into it.
WALL_TIME = 0.3
# Speculative contact reach [m]: monkeys thrown down from the launcher land at up to about
# 17 m/s; contacts within this reach are found before they pass a 2 cm gap into the pile.
SPECULATIVE_GAP = 0.25
ELEVATION_RANGE = (-50.0, 0.0)  # throw elevation [deg]
GROUND_DEPTH = 1.0  # the ground plane lies this far below the courtyard floor [m]
SPONZA_SCALE = 0.008  # node scale of the Khronos Sponza asset
PALETTE = ((0.62, 0.20, 0.16), (0.13, 0.29, 0.17), (0.22, 0.31, 0.55), (0.85, 0.65, 0.04))


def _load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            vertices.append([float(v) for v in line.split()[1:4]])
        elif line.startswith("f "):
            faces.append([int(token.split("/")[0]) - 1 for token in line.split()[1:4]])
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int32)


_GLTF_DTYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_GLTF_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}


def _gltf_accessor(doc: dict, buffers: list[bytes], index: int) -> np.ndarray:
    accessor = doc["accessors"][index]
    view = doc["bufferViews"][accessor["bufferView"]]
    dtype = np.dtype(_GLTF_DTYPES[accessor["componentType"]])
    width = _GLTF_WIDTH[accessor["type"]]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    stride = view.get("byteStride", 0) or dtype.itemsize * width
    count = accessor["count"]
    raw = np.frombuffer(buffers[view["buffer"]], np.uint8, stride * (count - 1) + dtype.itemsize * width, offset)
    rows = np.lib.stride_tricks.as_strided(raw, (count, dtype.itemsize * width), (stride, 1))
    return rows.copy().view(dtype).reshape(count, width)


def _load_gltf_triangles(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """All triangles of a glTF file's meshes, ignoring materials and node transforms."""
    doc = json.loads(path.read_text())
    buffers = [(path.parent / buffer["uri"]).read_bytes() for buffer in doc["buffers"]]
    vertices, faces, base = [], [], 0
    for mesh in doc["meshes"]:
        for primitive in mesh["primitives"]:
            if primitive.get("mode", 4) != 4:
                continue
            points = _gltf_accessor(doc, buffers, primitive["attributes"]["POSITION"])
            vertices.append(points)
            faces.append(_gltf_accessor(doc, buffers, primitive["indices"]).reshape(-1, 3).astype(np.int64) + base)
            base += len(points)
    return np.concatenate(vertices).astype(np.float64), np.concatenate(faces).astype(np.int32)


def _y_up_to_z_up(vertices: np.ndarray) -> np.ndarray:
    return np.stack([vertices[:, 0], -vertices[:, 2], vertices[:, 1]], axis=1)


def suzanne_mesh(width: float = SUZANNE_WIDTH, decimated: bool = False) -> newton.Mesh:
    """The Suzanne mesh, ``width`` [m] from ear to ear, centered on the center of mass of the full mesh.

    ``decimated`` selects the 499-triangle decimation of the 999-triangle mesh. At the default
    width its surface deviates from the full mesh by 0.6 mm (median) and 3.8 mm (99th percentile),
    and it halves the edges every mesh-mesh contact pair samples.
    """
    folder = Path(newton.examples.get_asset_directory()) / "suzanne"
    full_vertices, full_faces = _load_obj(folder / "suzanne.obj")
    full_vertices = _y_up_to_z_up(full_vertices)
    scale = width / np.ptp(full_vertices[:, 0])
    center = np.asarray(newton.Mesh(full_vertices * scale, full_faces.flatten()).com, dtype=np.float64)
    if decimated:
        vertices, faces = _load_obj(folder / "suzanne_collision.obj")
        vertices = _y_up_to_z_up(vertices)
    else:
        vertices, faces = full_vertices, full_faces
    vertices = vertices * scale - center
    mesh = newton.Mesh(vertices.astype(np.float32), faces.flatten())
    scale = width / SUZANNE_WIDTH
    mesh.build_sdf(
        max_resolution=SDF_RESOLUTION,
        narrow_band_range=(-0.03 * scale, 0.05 * scale),
        margin=0.05 * scale,
        cache_dir=str(Path(tempfile.gettempdir()) / "newton_suzanne_flood_sdf"),
    )
    return mesh


def sponza_mesh() -> newton.Mesh | None:
    """The Sponza courtyard as one static triangle mesh, or ``None`` when it is not installed."""
    path = Path(newton.examples.get_local_asset_directory("sponza")) / "Sponza.gltf"
    if not path.exists():
        return None
    vertices, faces = _load_gltf_triangles(path)
    vertices = _y_up_to_z_up(vertices * SPONZA_SCALE)
    return newton.Mesh(vertices.astype(np.float32), faces.flatten(), compute_inertia=False, color=(0.72, 0.66, 0.55))


def sponza_visual_meshes() -> list[newton.Mesh]:
    """Sponza's render meshes, one per material with its base-color texture.

    Empty when the texture images of the glTF-Sample-Assets Sponza are not installed next to
    ``Sponza.gltf``; the collision mesh is then rendered instead.
    """
    path = Path(newton.examples.get_local_asset_directory("sponza")) / "Sponza.gltf"
    if not path.exists():
        return []
    doc = json.loads(path.read_text())
    buffers = [(path.parent / buffer["uri"]).read_bytes() for buffer in doc["buffers"]]
    groups: dict[int, list[dict]] = {}
    for mesh in doc["meshes"]:
        for primitive in mesh["primitives"]:
            if primitive.get("mode", 4) == 4 and "TEXCOORD_0" in primitive["attributes"]:
                groups.setdefault(primitive.get("material", -1), []).append(primitive)
    meshes = []
    for material, primitives in groups.items():
        pbr = doc["materials"][material].get("pbrMetallicRoughness", {}) if material >= 0 else {}
        texture = pbr.get("baseColorTexture")
        image = None
        if texture is not None:
            image = path.parent / doc["images"][doc["textures"][texture["index"]]["source"]]["uri"]
            if not image.exists():
                return []
        vertices, faces, uvs, base = [], [], [], 0
        for primitive in primitives:
            points = _gltf_accessor(doc, buffers, primitive["attributes"]["POSITION"])
            vertices.append(points)
            uvs.append(_gltf_accessor(doc, buffers, primitive["attributes"]["TEXCOORD_0"]))
            faces.append(_gltf_accessor(doc, buffers, primitive["indices"]).reshape(-1, 3).astype(np.int64) + base)
            base += len(points)
        meshes.append(
            newton.Mesh(
                _y_up_to_z_up(np.concatenate(vertices).astype(np.float64) * SPONZA_SCALE).astype(np.float32),
                np.concatenate(faces).astype(np.int32).flatten(),
                uvs=np.concatenate(uvs).astype(np.float32),
                texture=None if image is None else str(image),
                color=tuple(pbr.get("baseColorFactor", (1.0, 1.0, 1.0))[:3]),
                compute_inertia=False,
            )
        )
    return meshes


def _box(center, half) -> tuple[np.ndarray, np.ndarray]:
    box = newton.Mesh.create_box(*half, duplicate_vertices=False, compute_inertia=False)
    return np.asarray(box.vertices) + np.asarray(center), np.asarray(box.indices).reshape(-1, 3)


def courtyard_mesh() -> newton.Mesh:
    """A procedural courtyard: floor, outer walls, two arcade stories, and roofs sloping inward."""
    parts = []
    length, width = 24.0, 14.0  # outer size [m]
    court_x, court_y = 8.0, 3.5  # open atrium half size [m]
    wall = 0.5
    parts.append(_box((0.0, 0.0, -0.25), (0.5 * length, 0.5 * width, 0.25)))
    for sign in (-1.0, 1.0):
        parts.append(_box((sign * (0.5 * length - 0.5 * wall), 0.0, 4.5), (0.5 * wall, 0.5 * width, 4.5)))
        parts.append(_box((0.0, sign * (0.5 * width - 0.5 * wall), 4.5), (0.5 * length, 0.5 * wall, 4.5)))
    # Upper gallery floor: a ring slab around the atrium with a parapet along its inner edge.
    ring_outer_x, ring_outer_y = 0.5 * length - wall, 0.5 * width - wall
    for sign in (-1.0, 1.0):
        parts.append(
            _box(
                (0.0, sign * 0.5 * (court_y + ring_outer_y), 4.0), (ring_outer_x, 0.5 * (ring_outer_y - court_y), 0.15)
            )
        )
        parts.append(
            _box((sign * 0.5 * (court_x + ring_outer_x), 0.0, 4.0), (0.5 * (ring_outer_x - court_x), court_y, 0.15))
        )
        parts.append(_box((0.0, sign * (court_y + 0.1), 4.6), (court_x + 0.2, 0.1, 0.45)))
        parts.append(_box((sign * (court_x + 0.1), 0.0, 4.6), (0.1, court_y, 0.45)))
    # Arcade columns along the atrium edge on both stories.
    for z, half_height in ((1.925, 1.925), (6.075, 1.925)):
        for x in np.arange(-court_x, court_x + 0.1, 2.0):
            for sign in (-1.0, 1.0):
                parts.append(_box((x, sign * (court_y + 0.2), z), (0.2, 0.2, half_height)))
        for y in np.arange(-court_y + 1.75, court_y - 1.0, 1.75):
            for sign in (-1.0, 1.0):
                parts.append(_box((sign * (court_x + 0.2), y, z), (0.2, 0.2, half_height)))
    # Roofs over the galleries slope down toward the atrium.
    slope = math.radians(18.0)
    for sign in (-1.0, 1.0):
        depth = ring_outer_y - court_y + 0.6
        center_y = sign * (court_y - 0.3 + 0.5 * depth)
        rise = 0.5 * depth * math.tan(slope)
        quat = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), sign * slope)
        box_vertices, box_faces = _box((0.0, 0.0, 0.0), (0.5 * length, 0.5 * depth / math.cos(slope), 0.12))
        rotated = np.asarray([wp.quat_rotate(quat, wp.vec3(*v)) for v in box_vertices])
        parts.append((rotated + np.asarray((0.0, center_y, 8.4 + rise)), box_faces))
        depth = ring_outer_x - court_x + 0.6
        center_x = sign * (court_x - 0.3 + 0.5 * depth)
        rise = 0.5 * depth * math.tan(slope)
        quat = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -sign * slope)
        box_vertices, box_faces = _box((0.0, 0.0, 0.0), (0.5 * depth / math.cos(slope), court_y + 0.3, 0.12))
        rotated = np.asarray([wp.quat_rotate(quat, wp.vec3(*v)) for v in box_vertices])
        parts.append((rotated + np.asarray((center_x, 0.0, 8.4 + rise)), box_faces))
    vertices, faces, base = [], [], 0
    for part_vertices, part_faces in parts:
        vertices.append(part_vertices)
        faces.append(part_faces + base)
        base += len(part_vertices)
    return newton.Mesh(
        np.concatenate(vertices).astype(np.float32),
        np.concatenate(faces).flatten().astype(np.int32),
        compute_inertia=False,
        color=(0.72, 0.66, 0.55),
    )


def launch_directions(count: int) -> np.ndarray:
    """Unit throw directions spread evenly over the elevation band (Fibonacci spiral)."""
    low, high = (math.sin(math.radians(e)) for e in ELEVATION_RANGE)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    directions = []
    for i in range(count):
        z = low + (high - low) * (i + 0.5) / count
        r = math.sqrt(1.0 - z * z)
        directions.append((r * math.cos(golden * i), r * math.sin(golden * i), z))
    return np.asarray(directions, dtype=np.float32)


@wp.kernel
def _occupied_spots_kernel(
    dyn: phoenx.DynamicsData,
    body_q: wp.array[wp.transform],
    body_start: int,
    origin: wp.vec3,
    radius: float,
    directions: wp.array[wp.vec3],
    reach: float,
    occupied: wp.array[wp.int32],
):
    """Flag the spots a live monkey is close enough to overlap a monkey thrown from there."""
    body = body_start + wp.tid()
    if not phoenx.is_body_active(dyn, body):
        return
    position = wp.transform_get_translation(body_q[body])
    for spot in range(directions.shape[0]):
        if wp.length(position - (origin + directions[spot] * radius)) < reach:
            occupied[spot] = 1


@wp.kernel
def _spawn_kernel(
    dyn: phoenx.DynamicsData,
    origin: wp.vec3,
    radius: float,
    directions: wp.array[wp.vec3],
    speeds: wp.array[float],
    occupied: wp.array[wp.int32],
    budget: int,
    cap: int,
    prototype: int,
    inertia: wp.mat33,
    counters: wp.array[wp.int32],
    alive: wp.array[wp.int32],
):
    """Throw up to ``budget`` monkeys from spots no live monkey overlaps.

    ``counters`` holds ``[frame, spawned this frame, total spawned]``. One thread visits the
    spots in a fixed order: device-side :func:`phoenx.add_body` hands out rows in call order,
    so a serial loop keeps the spawned set and its body rows deterministic.
    """
    n = directions.shape[0]
    frame = counters[0]
    for i in range(n):
        spot = (i + frame * 17) % n
        direction = directions[spot]
        start = origin + direction * radius
        if occupied[spot] == 0 and counters[1] < budget and counters[2] < cap:
            counters[1] = counters[1] + 1
            counters[2] = counters[2] + 1
            rng = wp.rand_init(4321, frame * n + spot)
            axis = wp.normalize(wp.vec3(wp.randf(rng, -1.0, 1.0), wp.randf(rng, -1.0, 1.0), wp.randf(rng, -1.0, 1.0)))
            speed = speeds[spot] * wp.randf(rng, 0.55, 1.0)
            spin = wp.vec3(wp.randf(rng, -4.0, 4.0), wp.randf(rng, -4.0, 4.0), wp.randf(rng, -4.0, 4.0))
            body_desc = phoenx.BodyDesc()
            body_desc.pose = wp.transform(start, wp.quat_from_axis_angle(axis, wp.randf(rng, 0.0, 6.28)))
            body_desc.velocity = wp.spatial_vector(direction * speed, spin)
            body_desc.mass = SUZANNE_MASS
            body_desc.inertia = inertia
            body = phoenx.add_body(dyn, body_desc)
            if body >= 0:
                shape = phoenx.ShapeDesc()
                shape.type = int(newton.GeoType.MESH)
                shape.transform = wp.transform_identity()
                shape.scale = wp.vec3(1.0)
                shape.gap = CONTACT_GAP
                shape.mu = FRICTION
                shape.collision_group = 1
                shape.flags = int(newton.ShapeFlags.COLLIDE_SHAPES)
                shape.prototype = prototype
                phoenx.add_shape(dyn, body, shape)
                alive[0] = alive[0] + 1


@wp.kernel
def _spot_speed_kernel(
    environment: wp.uint64,
    origin: wp.vec3,
    radius: float,
    directions: wp.array[wp.vec3],
    speeds: wp.array[float],
):
    """Cap each spot's throw speed so a monkey needs at least ``WALL_TIME`` to reach the wall ahead."""
    i = wp.tid()
    direction = directions[i]
    hit = wp.mesh_query_ray(environment, origin + direction * radius, direction, 1.0e6)
    room = wp.where(hit.result, hit.t, 1.0e6)
    speeds[i] = wp.min(room / WALL_TIME, SPEED_MAX)


@wp.kernel
def _advance_frame_kernel(counters: wp.array[wp.int32]):
    counters[0] = counters[0] + 1
    counters[1] = 0


@wp.kernel
def _monkey_xforms_kernel(
    dyn: phoenx.DynamicsData, body_q: wp.array[wp.transform], body_start: int, xforms: wp.array[wp.transform]
):
    """Instance transforms of every reserved monkey; unused rows are parked far below."""
    slot = wp.tid()
    body = body_start + slot
    if phoenx.is_body_active(dyn, body):
        xforms[slot] = body_q[body]
    else:
        xforms[slot] = wp.transform(wp.vec3(0.0, 0.0, -1000.0), wp.quat_identity())


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.frame_dt = 1.0 / 60.0
        self.sim_time = 0.0
        self.frame = 0
        self.cap = args.max_bodies
        self.budget = max(1, round(args.spawn_rate * self.frame_dt))
        capacity = self.cap

        builder = newton.ModelBuilder()
        environment = None if args.procedural else sponza_mesh()
        self.uses_sponza = environment is not None
        if environment is None:
            environment = courtyard_mesh()
            self.origin = wp.vec3(0.0, 0.0, 6.5)
        else:
            self.origin = wp.vec3(-0.5, 0.3, 10.0)
        points = np.asarray(environment.vertices)
        self.floor_z = float(points[:, 2].min())
        builder.add_ground_plane(height=self.floor_z - GROUND_DEPTH)
        if args.environment_voxel > 0.0:
            environment.build_sdf(
                target_voxel_size=args.environment_voxel,
                narrow_band_range=(-4.0 * args.environment_voxel, 4.0 * args.environment_voxel),
                margin=0.1,
                cache_dir=str(Path(tempfile.gettempdir()) / "newton_suzanne_flood_sdf"),
            )
        # Sponza's walls are open single-sided sheets, which no SDF sign resolves: the baked field
        # only dips to about half a voxel at a sheet. A contact margin above that depth gives every
        # sheet a solid skin, so monkeys pressed against a wall by the pile cannot squeeze through.
        environment_margin = 0.6 * args.environment_voxel
        visuals = sponza_visual_meshes() if self.uses_sponza else []
        builder.add_shape_mesh(
            -1,
            mesh=environment,
            cfg=newton.ModelBuilder.ShapeConfig(
                mu=FRICTION, gap=CONTACT_GAP, margin=environment_margin, is_visible=not visuals
            ),
        )
        # Textured render meshes, when installed, stand in for the collision mesh on screen.
        visual_cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False)
        for visual in visuals:
            builder.add_shape_mesh(-1, mesh=visual, cfg=visual_cfg)

        # Monkeys collide as the decimated mesh and render as the full one.
        self.monkey = suzanne_mesh(decimated=True)
        self.monkey_render = suzanne_mesh()
        # The prototype only lends its geometry and SDF to the runtime shapes.
        self.prototype = builder.add_shape_mesh(
            -1, xform=wp.transform((0.0, 0.0, -500.0), wp.quat_identity()), mesh=self.monkey
        )
        unit_mass = float(self.monkey.mass)
        self.inertia = wp.mat33(np.asarray(self.monkey.inertia) * (SUZANNE_MASS / unit_mass))
        builder.reserve_dynamic_capacity(bodies=capacity, shapes=capacity, prototype_shapes=[self.prototype])
        self.model = builder.finalize()
        self.body_start = self.model._dynamic_capacity.body_start
        # Own pipeline for the speculative gap; deep concave piles need explicit per-monkey budgets.
        self.pipeline = newton.CollisionPipeline(
            self.model,
            broad_phase="sap",
            contact_matching="sticky",
            speculative_contact_gap_max=SPECULATIVE_GAP,
            shape_pairs_max=args.pairs_per_body * capacity,
            rigid_contact_max=args.contacts_per_body * capacity,
        )
        self.solver = SolverPhoenX(
            self.model,
            collision_pipeline=self.pipeline,
            substeps=args.substeps,
            solver_iterations=args.iterations,
            sleeping_velocity_threshold=args.sleep_threshold,
            sleeping_granularity=args.sleep_granularity,
            mass_splitting=args.colors > 0,
            mass_splitting_overflow_only=args.colors > 0,
            max_colored_partitions=max(args.colors, 1),
        )
        self.dyn = self.solver.dynamics.data
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.contacts = self.pipeline.contacts()

        # A monkey thrown from a spot overlaps a live one whose center is within two bounding radii.
        self.spawn_reach = 2.0 * float(np.linalg.norm(np.asarray(self.monkey.vertices), axis=1).max())
        # Spots sit on a sphere around the launcher, at least spawn_reach apart so monkeys thrown
        # in the same frame never overlap; a spot is reused once no live monkey overlaps it.
        self.spots = args.launch_spots
        directions = launch_directions(self.spots)
        spacing = np.linalg.norm(directions[:, None] - directions[None], axis=-1)
        np.fill_diagonal(spacing, np.inf)
        self.launch_radius = self.spawn_reach / float(spacing.min())
        self.directions = wp.array(directions, dtype=wp.vec3)
        self.speeds = wp.empty(self.spots, dtype=float)
        walls = wp.Mesh(
            points=wp.array(np.asarray(environment.vertices), dtype=wp.vec3),
            indices=wp.array(np.asarray(environment.indices, dtype=np.int32).ravel(), dtype=wp.int32),
        )
        wp.launch(
            _spot_speed_kernel,
            dim=self.spots,
            inputs=[walls.id, self.origin, self.launch_radius, self.directions],
            outputs=[self.speeds],
        )
        wp.synchronize_device()  # keep the temporary ray-cast mesh alive until the caps are set
        self.occupied = wp.zeros(self.spots, dtype=wp.int32)
        self.counters = wp.zeros(3, dtype=wp.int32)
        self.alive = wp.zeros(1, dtype=wp.int32)
        self.xforms = wp.zeros(capacity, dtype=wp.transform)
        rng = np.random.default_rng(3)
        self.colors = wp.array(np.asarray(PALETTE)[rng.integers(0, len(PALETTE), capacity)], dtype=wp.vec3)
        self.materials = wp.array(np.tile((0.7, 0.0, 0.0, 0.0), (capacity, 1)), dtype=wp.vec4)

        viewer.set_model(self.model)
        if self.uses_sponza:
            # Inside the courtyard's west end, above the highest throws.
            viewer.set_camera(wp.vec3(-7.6, 0.3, 10.4), pitch=-34.0, yaw=0.0)
            if isinstance(viewer, newton.viewer.ViewerOptix):
                # The courtyard is 3.4 m wide and 11.4 m deep: point the noon sun along its length
                # so it reaches the floor, and brighten the shaded arcades.
                viewer.sky_azimuth = -90.0
                viewer.exposure = 0.9
        else:
            viewer.set_camera(wp.vec3(-15.0, -13.0, 20.0), pitch=-45.0, yaw=40.0)

        self.graph = None
        if self.model.device.is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        self.occupied.zero_()
        wp.launch(
            _occupied_spots_kernel,
            dim=self.cap,
            inputs=[
                self.dyn,
                self.state_0.body_q,
                self.body_start,
                self.origin,
                self.launch_radius,
                self.directions,
                self.spawn_reach,
                self.occupied,
            ],
        )
        wp.launch(
            _spawn_kernel,
            dim=1,
            inputs=[
                self.dyn,
                self.origin,
                self.launch_radius,
                self.directions,
                self.speeds,
                self.occupied,
                self.budget,
                self.cap,
                self.prototype,
                self.inertia,
                self.counters,
                self.alive,
            ],
        )
        wp.launch(_advance_frame_kernel, dim=1, inputs=[self.counters])
        self.pipeline.collide(self.state_0, self.contacts, dt=self.frame_dt)
        self.state_0.clear_forces()
        self.viewer.apply_forces(self.state_0)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.frame_dt)
        # Copy back instead of swapping so the captured graph always reads state_0.
        wp.copy(self.state_0.body_q, self.state_1.body_q)
        wp.copy(self.state_0.body_qd, self.state_1.body_qd)

    def step(self):
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt
        self.frame += 1

    def _update_xforms(self):
        wp.launch(
            _monkey_xforms_kernel,
            dim=self.xforms.shape[0],
            inputs=[self.dyn, self.state_0.body_q, self.body_start, self.xforms],
        )

    def render(self):
        self._update_xforms()
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_shapes(
            "/monkeys",
            newton.GeoType.MESH,
            1.0,
            self.xforms,
            self.colors,
            self.materials,
            geo_src=self.monkey_render,
        )
        self.viewer.end_frame()

    # Statistics, read outside the captured step.

    def live_bodies(self) -> int:
        return int(self.alive.numpy()[0])

    def monkey_positions(self) -> np.ndarray:
        self._update_xforms()
        xforms = self.xforms.numpy()
        return xforms[xforms[:, 2] > -100.0, :3]

    def awake_fraction(self) -> float:
        """Fraction of live monkeys that are awake (1.0 when sleeping is off)."""
        world = self.solver.world
        if not world._sleeping_enabled:
            return 1.0
        roots = world.bodies.island_root.numpy()
        self._update_xforms()
        live = self.xforms.numpy()[:, 2] > -100.0
        slots = np.flatnonzero(live) + self.body_start + 1  # PhoenX slot 0 is the world anchor
        if len(slots) == 0:
            return 1.0
        return float(np.mean(roots[slots] < 0))

    def test_post_step(self):
        """Every second, check finite states and that no monkey fell through the floor."""
        if self.frame % 60 != 0:
            return
        positions = self.monkey_positions()
        assert np.isfinite(positions).all(), "nonfinite monkey pose"
        if len(positions):
            lowest = float(positions[:, 2].min())
            assert lowest > self.floor_z - GROUND_DEPTH - 0.05, f"a monkey fell through the ground: {lowest:.3f} m"

    def test_final(self):
        """The live count follows the spawn rate, and the pile stays put."""
        expected = min(self.cap, self.frame * self.budget)
        live = self.live_bodies()
        logger.info("Suzanne flood: %d live monkeys after %d frames", live, self.frame)
        assert live >= 0.8 * expected, f"spawning fell behind: {live} of {expected} monkeys"
        assert live <= self.cap
        assert int(self.solver.dynamics.error_count.numpy()[0]) == 0

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(viewer="optix", optix_max_instances=131072)
        parser.add_argument("--max-bodies", type=int, default=48000, help="Monkeys thrown in total.")
        parser.add_argument("--spawn-rate", type=float, default=500.0, help="Monkeys thrown per simulated second.")
        parser.add_argument("--substeps", type=int, default=4, help="Physics substeps per frame.")
        parser.add_argument("--iterations", type=int, default=4, help="Solver iterations per substep.")
        parser.add_argument(
            "--launch-spots", type=int, default=48, help="Spawn spots around the launcher; more allow faster spawning."
        )
        parser.add_argument("--pairs-per-body", type=int, default=32, help="Broad-phase pair capacity per monkey.")
        parser.add_argument("--contacts-per-body", type=int, default=128, help="Rigid contact capacity per monkey.")
        parser.add_argument(
            "--sleep-threshold", type=float, default=0.05, help="Sleeping velocity threshold [m/s]; 0 disables."
        )
        parser.add_argument(
            "--sleep-granularity",
            choices=("island", "body"),
            default="body",
            help="Sleep whole contact islands or each quiet body.",
        )
        parser.add_argument(
            "--environment-voxel",
            type=float,
            default=0.05,
            help="Voxel size of a signed distance field for the courtyard mesh [m]; 0 keeps its triangle BVH.",
        )
        parser.add_argument(
            "--colors", type=int, default=9, help="Graph colors before mass splitting takes over; 0 disables it."
        )
        parser.add_argument("--procedural", action="store_true", help="Use the procedural courtyard.")
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
