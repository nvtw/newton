# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from collections import deque
from functools import lru_cache
from typing import Any

import numpy as np
import warp as wp

from ..geometry.contact_data import (
    SHAPE_PAIR_HFIELD_BIT,
    SHAPE_PAIR_INDEX_MASK,
    ContactData,
    mesh_search_envelope,
    speculative_pair_search_gap,
)
from ..geometry.sdf_texture import (
    TextureSDFCellBounds,
    TextureSDFData,
    _locate_cell_coords,
    _texture_sample_sdf_hw_clamped,
    _texture_sample_sdf_hw_pair,
    _texture_sdf_cell_radius,
    texture_sample_sdf,
    texture_sample_sdf_grad_only_hw,
    texture_sample_sdf_hw,
    texture_sdf_is_far_field,
)
from ..geometry.types import GeoType
from ..utils.heightfield import HeightfieldData, sample_sdf_grad_heightfield, sample_sdf_heightfield
from .broad_phase_common import check_aabb_overlap, check_aabb_sweep
from .collision_core import sat_box_intersection
from .contact_reduction_global import (
    GlobalContactReducerData,
    _export_and_reduce_contact_centered_two_spatial_depths,
    export_and_reduce_predictive_contact,
)
from .flags import MeshSignMethod
from .implicit_bvh import (
    ImplicitBvh,
    ImplicitBvhAabbQuery,
    ImplicitBvhData,
    implicit_bvh_node_overlaps,
    implicit_bvh_query_aabb_next_in_subtree,
)
from .kernels import mesh_query_point_sign, resolve_mesh_sign_method, triangle_closest_point
from .sdf_planar_recovery import MeshRecoveryData, pair_was_recovered
from .utils import WARP_DETERMINISM_OFF, scan_with_total

# Collision kernels follow the ``deterministic`` argument of the collision pipeline, not Warp's deterministic
# option, which rejects some of them.
wp.set_module_options(WARP_DETERMINISM_OFF)

# Upper bound (mesh-local units) on the closest-point search for the mesh sign
# queries below. It is not a physical contact range: culling uses the tight
# ``_SDF_QUERY_RADIUS_SLACK * threshold`` bounds, with a full-query retry for
# bounded misses inside the mesh bounds. The queries operate in mesh-local
# coordinates (per-shape scale is divided out), so there is no global unit to
# tie it to; 1e11 is effectively
# unbounded for any asset under any unit convention (~8x Earth's diameter in
# millimeters). Going much larger is unsafe: Warp's mesh queries square
# ``max_dist`` internally, and the no-hit branches return it as a sentinel that
# contact math multiplies by per-shape scale (budgeted up to 1e6 for extreme
# unit conversions): (1e11 * 1e6)^2 = 1e34 clears float32 max (~3.4e38) by
# four orders of magnitude, where values near sqrt(FLT_MAX) ~ 1.8e19 would
# overflow. Kept finite (rather than ``wp.inf``) for the same reason.
_MESH_QUERY_MAX_DIST = 1.0e11

# Search-radius slack over the narrow-band culling threshold for midpoint SDF
# queries. Slightly exceeding the threshold guarantees points right at the
# threshold are classified by a real closest-point query instead of falling
# into the no-hit sentinel branch.
_SDF_QUERY_RADIUS_SLACK = 1.01

# Largest block size for the mesh-SDF narrow-phase kernels. It sets the
# launch bounds of ``mesh_sdf_collision_global_reduce_kernel`` (four blocks
# of 128 threads per SM at the 128-register cap) and sizes the tile stack
# below. Launches may use a smaller ``block_dim``: the stack margin only
# needs ``wp.block_dim() <= MESH_SDF_BLOCK_DIM``.
MESH_SDF_BLOCK_DIM = 128

# Block size of the mesh-SDF launches on CUDA. One warp per block keeps the
# same 16 resident warps per SM as four 128-thread blocks, but each warp
# works on its own pair chunk. Small meshes (a box mesh has 18 edges per
# side) then fill one warp instead of one warp in four, and the culling
# loop barriers synchronize one warp instead of four. The launches use
# ``MESH_SDF_BLOCK_DIM // MESH_SDF_CUDA_BLOCK_DIM`` times more blocks, so
# the thread count per launch is unchanged. Meshes of a few thousand edges
# measured up to 24 % slower with one-warp blocks at 256 worlds, so they are
# used only when no mesh-SDF shape has more than
# ``MESH_SDF_CUDA_BLOCK_MAX_EDGES`` edges.
MESH_SDF_CUDA_BLOCK_DIM = 32
MESH_SDF_CUDA_BLOCK_MAX_EDGES = 1024

# Capacity of the cooperative edge-selection tile stack. Sized to
# ``2 * MESH_SDF_BLOCK_DIM`` so that the inner push loop can never
# overflow: the loop gate ``count < MESH_SDF_BLOCK_DIM`` caps pre-push
# ``count`` at ``MESH_SDF_BLOCK_DIM - 1``, and a single cooperative push
# from ``MESH_SDF_BLOCK_DIM`` threads adds at most ``MESH_SDF_BLOCK_DIM``
# more — fits within ``2 * MESH_SDF_BLOCK_DIM`` regardless of how many
# edges pass the culling test. The consumer-side invariant — "every
# pushed edge is eventually processed" — is maintained by draining the
# stack completely (inner ``while count > 0`` pop loop) before the next
# outer iteration runs.
STACK_CAPACITY = 2 * MESH_SDF_BLOCK_DIM


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __frsqrt_rn(value);
#else
return 1.0f / sqrtf(value);
#endif
""")
def _sdf_rsqrt_rn(value: float) -> float:
    """Return a round-to-nearest reciprocal square root."""
    ...


@wp.func
def mesh_sdf_contact_search_precision(
    inner_contact_threshold: float,
    min_sdf_scale: float,
    voxel_radius: float,
    use_texture_sdf: bool,
) -> float:
    """Return SDF edge-search precision without letting contact gap loosen it."""
    search_precision = inner_contact_threshold / min_sdf_scale
    if use_texture_sdf:
        search_precision = wp.min(search_precision, voxel_radius)
    return search_precision


@wp.func
def mesh_sdf_contact_passes_inner_cull_consistency(
    distance_world: float,
    inner_contact_threshold: float,
    midpoint_sdf: float,
    bsphere_center: wp.vec3,
    bsphere_radius: float,
    sdf_aabb_lower: wp.vec3,
    sdf_aabb_upper: wp.vec3,
    min_sdf_scale: float,
    use_texture_bounds: bool,
) -> bool:
    """Reject gap-found penetrations that fail the inner edge cull."""
    if distance_world >= inner_contact_threshold:
        return True

    inner_threshold_unscaled = inner_contact_threshold / min_sdf_scale
    culling_radius = bsphere_radius + inner_threshold_unscaled
    if use_texture_bounds:
        clamped = wp.min(wp.max(bsphere_center, sdf_aabb_lower), sdf_aabb_upper)
        if wp.length_sq(bsphere_center - clamped) > culling_radius * culling_radius:
            return False

    return midpoint_sdf <= culling_radius


@wp.func
def safe_sdf_scale_inverse(sdf_scale: wp.vec3) -> tuple[wp.vec3, float]:
    """Sign-preserving safe inverse of an SDF shape's per-axis scale.

    Returns ``(inv_sdf_scale, min_abs_sdf_scale)``. Negative components are
    preserved (mirroring an SDF reflects its gradient field), but components
    near zero are guarded with a small epsilon to avoid divide-by-zero. The
    minimum is taken on magnitudes because it is used as a conservative
    distance scaling factor and must always be positive.
    """
    eps = float(1.0e-10)
    sx = wp.where(wp.abs(sdf_scale[0]) > eps, sdf_scale[0], wp.where(sdf_scale[0] >= 0.0, eps, -eps))
    sy = wp.where(wp.abs(sdf_scale[1]) > eps, sdf_scale[1], wp.where(sdf_scale[1] >= 0.0, eps, -eps))
    sz = wp.where(wp.abs(sdf_scale[2]) > eps, sdf_scale[2], wp.where(sdf_scale[2] >= 0.0, eps, -eps))
    inv = wp.vec3(1.0 / sx, 1.0 / sy, 1.0 / sz)
    min_abs = wp.min(wp.min(wp.abs(sx), wp.abs(sy)), wp.abs(sz))
    return inv, min_abs


@wp.struct
class EdgeCullResult:
    """Packed result from the mesh-SDF midphase edge-culling pass.

    Stores the edge index together with the midpoint SDF value computed
    during culling, so a single cooperative stack can carry both values
    atomically. Splitting them across two separate stacks would break
    the pairing because ``wp.tile_stack_pop`` races for slots
    independently on each stack.
    """

    edge_idx: int
    midpoint_sdf: float


MESH_EDGE_TREE_MIN_EDGES = 8192
"""Edge sets with at least this many edges get a BVH in their :class:`MeshEdgeTree`.

A pair against a texture SDF whose box covers little of the set (see
:func:`mesh_edge_set_coverage`) then visits only the edges near the SDF box instead
of walking every edge of the set. Smaller sets walk their edge clusters, which
cull ``MESH_SDF_BLOCK_DIM`` clusters per pass and beat the serial tree traversal
until a set needs many passes."""

MESH_FLAT_EDGE_CAPACITY = 256
"""Flat samples listed per mesh-mesh block for the flat pass; a block with more replays all its edges.

The kernels derive the capacity from the length of the list array."""

MESH_EDGE_CLUSTER_SIZE = 32
"""Edges per cluster of an edge set (a power of two, see :class:`MeshEdgeTree`)."""

MESH_EDGE_CLUSTER_SHIFT = wp.constant(5)
assert 1 << MESH_EDGE_CLUSTER_SHIFT == MESH_EDGE_CLUSTER_SIZE


@wp.struct
class MeshEdgeTree:
    """Acceleration data of one packed mesh edge set: spatial edge clusters and, for large sets, a BVH.

    Leaf ``i`` of the BVH bounds edge ``edge_start + i`` by its unscaled center plus or minus
    its half-length, both read from the packed edge centers. Sets below
    :data:`MESH_EDGE_TREE_MIN_EDGES` edges carry an empty tree (``tree.item_count == 0``).

    Every set is also split into clusters of :data:`MESH_EDGE_CLUSTER_SIZE` edges that are
    close in space. ``cluster_items[edge_start + p]`` is the set-relative index of the edge at
    position ``p`` of the clustered order, and cluster ``k`` holds positions
    ``[k * MESH_EDGE_CLUSTER_SIZE, (k + 1) * MESH_EDGE_CLUSTER_SIZE)``. Its unscaled bounding
    sphere, which contains every bounding sphere of its edges, is
    ``cluster_bounds[edge_start + k * MESH_EDGE_CLUSTER_SIZE]`` (center xyz, radius w). Both
    arrays are shared by all sets and run parallel to the packed edge arrays, as do the cluster
    extents :func:`build_mesh_edge_trees` returns beside the table.
    """

    tree: ImplicitBvhData
    edge_start: wp.int32
    """Start of the edge set in the packed edge arrays; ``-1`` marks the empty sentinel."""
    max_radius: wp.float32
    """Largest unscaled edge half-length of the set [m]."""
    lower: wp.vec3
    """Unscaled lower corner of the box around all edge bounding spheres of the set [m]."""
    upper: wp.vec3
    """Unscaled upper corner of the box around all edge bounding spheres of the set [m]."""
    cluster_items: wp.array[wp.int32]
    cluster_bounds: wp.array[wp.vec4]


def empty_mesh_edge_trees(device: wp.DeviceLike = None) -> wp.array[MeshEdgeTree]:
    """Return a table holding only the sentinel, for scenes without edge acceleration data."""
    sentinel = MeshEdgeTree()
    sentinel.edge_start = -1
    return wp.array([sentinel], dtype=MeshEdgeTree, device=device)


def _morton_code(points: np.ndarray) -> np.ndarray:
    """30-bit Morton codes of ``points`` quantized over their bounding box."""
    lower = points.min(axis=0)
    extent = np.maximum(points.max(axis=0) - lower, 1.0e-30)
    q = np.clip(((points - lower) / extent * 1023.0).astype(np.int64), 0, 1023)

    def spread(x: np.ndarray) -> np.ndarray:
        x = (x | (x << 16)) & 0x030000FF
        x = (x | (x << 8)) & 0x0300F00F
        x = (x | (x << 4)) & 0x030C30C3
        return (x | (x << 2)) & 0x09249249

    return spread(q[:, 0]) | (spread(q[:, 1]) << 1) | (spread(q[:, 2]) << 2)


def mesh_edge_clusters(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group the edges of one set into clusters of :data:`MESH_EDGE_CLUSTER_SIZE` edges along a Morton curve.

    Args:
        centers: Unscaled edge centers (xyz) and half-lengths (w) [m], shape ``[count, 4]``.

    Returns:
        The set-relative edge order, shape ``[count]``, and two arrays of shape ``[count, 4]``
        whose rows at the position of the first edge of each cluster describe it (other rows
        are zero). The bounds hold the bounding-box center of the cluster's edge centers and
        the largest distance from it to a point of an edge's bounding sphere; the extents hold
        the half-extents of that box around the stored center and the largest edge half-length.
    """
    count = len(centers)
    order = np.lexsort((np.arange(count), _morton_code(centers[:, :3].astype(np.float64))))
    bounds = np.zeros((count, 4), dtype=np.float32)
    extents = np.zeros((count, 4), dtype=np.float32)
    for first in range(0, count, MESH_EDGE_CLUSTER_SIZE):
        members = centers[order[first : first + MESH_EDGE_CLUSTER_SIZE]].astype(np.float64)
        center = 0.5 * (members[:, :3].min(axis=0) + members[:, :3].max(axis=0))
        radius = (np.linalg.norm(members[:, :3] - center, axis=1) + members[:, 3]).max()
        # Round outward so the float32 sphere still contains every edge sphere.
        bounds[first, :3] = center
        bounds[first, 3] = np.nextafter(np.float32(radius * (1.0 + 1.0e-6)), np.float32(np.inf))
        half = np.abs(members[:, :3] - bounds[first, :3].astype(np.float64)).max(axis=0)
        extents[first, :3] = np.nextafter(np.float32(half * (1.0 + 1.0e-6)), np.float32(np.inf))
        extents[first, 3] = members[:, 3].max()
    return order.astype(np.int32), bounds, extents


EDGE_ENDPOINT_TIE_SLOPE = 1.0e-4
"""SDF change per unit edge length below which an owned endpoint ties with the edge minimum."""

EDGE_ENDPOINT_TIE_MIN_T = 0.05
"""Edge fraction an owned endpoint must lie from the search's winner to take over a tie.

A winner closer to the endpoint already stands for it (the search resolves the edge to about
1% of its length), so its contact stays as it is.
"""


def mesh_edge_endpoint_ownership(canonical_edges: np.ndarray, points: np.ndarray | None = None) -> np.ndarray:
    """Assign every mesh vertex to one incident edge that reports it as a corner contact.

    Each vertex starts with the first edge that contains it. An edge left owning both
    of its endpoints hands one of them on along the shortest augmenting path (vertex ->
    incident edge -> that edge's owned endpoint -> ...) that ends at an edge owning no
    vertex, so afterwards every edge owns at most one endpoint whenever the edge's
    connected component has at least as many edges as vertices (any closed mesh).

    The edge search prefers an owned endpoint that ties with its interior minimum. With
    one owned endpoint per edge, a vertex that is the deepest point of the mesh is
    always reported by its owner, even when the owner lies flat on the SDF, where every
    point of the edge ties.

    A vertex handed on directly prefers the free incident edge that leaves it most nearly in
    the direction of its old edge, so it is reported in about the same cases as before.

    Args:
        canonical_edges: Edge endpoints as canonical vertex ids, shape [edge_count, 2].
        points: Optional vertex positions indexed by canonical id, shape [vertex_count, 3],
            for the direction preference.

    Returns:
        Boolean ownership of the first and second endpoint, shape [edge_count, 2].
    """
    count = len(canonical_edges)
    if count == 0:
        return np.zeros((0, 2), dtype=bool)
    flat = np.asarray(canonical_edges, dtype=np.int64).reshape(-1)
    vertex_count = int(flat.max()) + 1
    endpoint_indices = np.arange(2 * count, dtype=np.int64)
    first_endpoint = np.full(vertex_count, 2 * count, dtype=np.int64)
    np.minimum.at(first_endpoint, flat, endpoint_indices)
    owned = first_endpoint < 2 * count
    owner = np.full(vertex_count, -1, dtype=np.int64)
    owner[owned] = first_endpoint[owned] // 2
    pairs = flat.reshape(-1, 2)
    owned_count = np.bincount(owner[owned], minlength=count)
    doubles = np.flatnonzero((owned_count == 2) & (pairs[:, 0] != pairs[:, 1]))
    if len(doubles) > 0:
        # Incident edges per vertex in edge order (CSR), for deterministic searches.
        order = np.argsort(flat, kind="stable")
        incident = order // 2
        starts = np.searchsorted(flat[order], np.arange(vertex_count + 1))
        for edge in doubles.tolist():
            if points is not None:
                # Direct hand-on: the free edge at either endpoint best aligned with ``edge``
                # (both leaving the moved vertex).
                best = None
                for keep, move in (
                    (int(pairs[edge, 0]), int(pairs[edge, 1])),
                    (int(pairs[edge, 1]), int(pairs[edge, 0])),
                ):
                    back = points[keep] - points[move]
                    back = back / max(float(np.linalg.norm(back)), 1.0e-30)
                    for f in incident[starts[move] : starts[move + 1]].tolist():
                        if owned_count[f] != 0:
                            continue
                        other = int(pairs[f, 0]) + int(pairs[f, 1]) - move
                        step = points[other] - points[move]
                        cosine = float(np.dot(step, back)) / max(float(np.linalg.norm(step)), 1.0e-30)
                        if best is None or cosine > best[0]:
                            best = (cosine, move, f)
                if best is not None:
                    owner[best[1]] = best[2]
                    owned_count[edge] -= 1
                    owned_count[best[2]] += 1
                    continue
            for start_vertex in (int(pairs[edge, 1]), int(pairs[edge, 0])):
                # Breadth-first search for an edge without a vertex; ``came`` records the
                # edge each visited vertex would move to.
                came = {start_vertex: -1}
                parent = {start_vertex: -1}
                queue = deque([start_vertex])
                free_edge = -1
                free_vertex = -1
                while queue and free_edge < 0:
                    vertex = queue.popleft()
                    for f in incident[starts[vertex] : starts[vertex + 1]].tolist():
                        if f == owner[vertex]:
                            continue
                        if owned_count[f] == 0:
                            free_edge, free_vertex = f, vertex
                            break
                        a, b = int(pairs[f, 0]), int(pairs[f, 1])
                        nxt = a if owner[a] == f else b
                        if nxt not in came:
                            came[nxt] = f
                            parent[nxt] = vertex
                            queue.append(nxt)
                if free_edge < 0:
                    continue
                # Shift ownership along the path: each vertex moves to the edge its
                # successor frees, the last one to the free edge.
                owned_count[edge] -= 1
                owned_count[free_edge] += 1
                vertex, target = free_vertex, free_edge
                while vertex != -1:
                    owner[vertex], target = target, came[vertex]
                    vertex = parent[vertex]
                break
    owns = owner[pairs] == np.arange(count, dtype=np.int64)[:, None]
    # A degenerate edge (both endpoints the same vertex) reports it through its first endpoint.
    owns[pairs[:, 0] == pairs[:, 1], 1] = False
    return owns


def build_mesh_edge_trees(
    edge_sets: list[tuple[int, np.ndarray]], edge_count: int, device: wp.DeviceLike = None
) -> tuple[wp.array[MeshEdgeTree], wp.array[wp.vec4], list]:
    """Build a :class:`MeshEdgeTree` for every packed edge set.

    Sets with at least :data:`MESH_EDGE_TREE_MIN_EDGES` edges also get a BVH.

    Args:
        edge_sets: ``(start, centers)`` of each packed edge set, where ``centers`` holds the
            unscaled edge centers (xyz) and half-lengths (w) [m], shape ``[count, 4]``.
        edge_count: Length of the packed edge arrays.
        device: Device to build on.

    Returns:
        The table sorted by edge-set start (the sentinel alone when there is no set); the
        cluster extents, parallel to the packed edge arrays like ``cluster_bounds`` (see
        :func:`mesh_edge_clusters`; empty when there is no set), kept out of the table so
        kernels that read its entries do not load them; and the objects the table
        references, which the caller keeps alive while the table is in use.
    """
    edge_sets = [(start, centers) for start, centers in sorted(edge_sets, key=lambda item: item[0]) if len(centers)]
    if not edge_sets:
        return empty_mesh_edge_trees(device), wp.zeros(0, dtype=wp.vec4, device=device), []
    items = np.zeros(max(edge_count, 1), dtype=np.int32)
    cluster_bounds = np.zeros((max(edge_count, 1), 4), dtype=np.float32)
    cluster_extents = np.zeros((max(edge_count, 1), 4), dtype=np.float32)
    for start, centers in edge_sets:
        order, bounds, extents = mesh_edge_clusters(centers)
        items[start : start + len(centers)] = order
        cluster_bounds[start : start + len(centers)] = bounds
        cluster_extents[start : start + len(centers)] = extents
    items_wp = wp.array(items, dtype=wp.int32, device=device)
    bounds_wp = wp.array(cluster_bounds, dtype=wp.vec4, device=device)
    extents_wp = wp.array(cluster_extents, dtype=wp.vec4, device=device)
    entries = []
    keep_alive: list = [items_wp, bounds_wp]
    for start, centers in edge_sets:
        entry = MeshEdgeTree()
        entry.edge_start = int(start)
        entry.max_radius = float(centers[:, 3].max())
        entry.lower = wp.vec3(*(centers[:, :3] - centers[:, 3:]).min(axis=0))
        entry.upper = wp.vec3(*(centers[:, :3] + centers[:, 3:]).max(axis=0))
        entry.cluster_items = items_wp
        entry.cluster_bounds = bounds_wp
        if len(centers) >= MESH_EDGE_TREE_MIN_EDGES:
            radius = centers[:, 3:4]
            lowers = wp.array(centers[:, :3] - radius, dtype=wp.vec3, device=device)
            uppers = wp.array(centers[:, :3] + radius, dtype=wp.vec3, device=device)
            tree = ImplicitBvh.from_boxes(lowers, uppers, device=device)
            entry.tree = tree.data
            keep_alive.append(tree)
        entries.append(entry)
    return wp.array(entries, dtype=MeshEdgeTree, device=device), extents_wp, keep_alive


@wp.func
def pair_voxel_shape(
    shape_a: int,
    shape_b: int,
    shape_collision_aabb_lower: wp.array[wp.vec3],
    shape_collision_aabb_upper: wp.array[wp.vec3],
) -> int:
    """Return the shape whose frame and voxel grid index a mesh pair's voxel depth slots.

    Both search directions of a pair write the same voxel slots, so they must
    index them in one grid. The smaller shape's grid (by local AABB diagonal)
    resolves the contact region more finely; ties keep ``shape_a``.
    """
    diag_a = shape_collision_aabb_upper[shape_a] - shape_collision_aabb_lower[shape_a]
    diag_b = shape_collision_aabb_upper[shape_b] - shape_collision_aabb_lower[shape_b]
    if wp.length_sq(diag_b) < wp.length_sq(diag_a):
        return shape_b
    return shape_a


@wp.func
def find_mesh_edge_tree(mesh_edge_trees: wp.array[MeshEdgeTree], edge_start: int) -> int:
    """Return the index of the tree over the edge set starting at ``edge_start``, or ``-1``."""
    lo = int(0)
    hi = mesh_edge_trees.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if mesh_edge_trees[mid].edge_start < edge_start:
            lo = mid + 1
        else:
            hi = mid
    if edge_start >= 0 and lo < mesh_edge_trees.shape[0]:
        if mesh_edge_trees[lo].edge_start == edge_start:
            return lo
    return -1


@wp.func
def mesh_edge_set_coverage(set_lower: wp.vec3, set_upper: wp.vec3, query_lower: wp.vec3, query_upper: wp.vec3) -> float:
    """Share of an edge set's box (:attr:`MeshEdgeTree.lower`, ``upper``) that a texture-SDF pair's query box overlaps.

    Both boxes are in unscaled mesh coordinates (:func:`mesh_edge_tree_query_bounds`), and
    the share is the product of the per-axis overlap fractions (a flat axis counts fully
    when it overlaps). A pair against a set with a tree queries the tree below one edge
    per cluster, whose visits then stay under the cluster tests of the walk; otherwise
    it walks the clusters that pass the SDF box gate, or every edge when the query box
    covers the whole set (a nut on a bolt), where the gate would keep nearly every
    cluster. Sets without a tree skip the coverage and walk their clusters: at their
    size it costs more per pair than it saves.
    """
    covered = float(1.0)
    for axis in range(3):
        span = set_upper[axis] - set_lower[axis]
        overlap = wp.min(query_upper[axis], set_upper[axis]) - wp.max(query_lower[axis], set_lower[axis])
        if overlap <= 0.0:
            covered = 0.0
        elif overlap < span:
            covered *= overlap / span
    return covered


@wp.func
def mesh_edge_set_coverage_bound(
    set_size: wp.vec3, sdf_size: wp.vec3, inv_sdf_scale: wp.vec3, mesh_scale: wp.vec3
) -> float:
    """Pose-free estimate of :func:`mesh_edge_set_coverage` for the load balancer.

    The SDF box (unscaled size ``sdf_size``), whatever its pose, fits in a cube as wide as
    its scaled diagonal; this is the share of the set's scaled box (unscaled size
    ``set_size``) such a cube can overlap.
    """
    reach = wp.length(wp.cw_div(sdf_size, inv_sdf_scale))
    covered = float(1.0)
    for axis in range(3):
        span = set_size[axis] * wp.abs(mesh_scale[axis])
        if span > reach:
            covered *= reach / span
    return covered


@wp.func
def mesh_edge_tree_pays(coverage: float) -> bool:
    """Whether a pair covering ``coverage`` of a set with a tree (:func:`mesh_edge_set_coverage`) queries the tree."""
    return coverage * float(MESH_EDGE_CLUSTER_SIZE) < 1.0


@wp.func
def mesh_edge_tree_query_bounds(
    sdf_lower: wp.vec3,
    sdf_upper: wp.vec3,
    threshold: float,
    inv_sdf_scale: wp.vec3,
    X_mesh_to_sdf: wp.transform,
    mesh_scale: wp.vec3,
    edge_radius_scale: float,
    max_radius: float,
) -> tuple[wp.vec3, wp.vec3]:
    """Bound, in unscaled mesh coordinates, every edge that can pass the texture-SDF cull.

    The cull accepts an edge only when its sphere, with center ``c`` and radius at most
    ``edge_radius_scale * r`` in unscaled SDF coordinates, comes within ``threshold`` of
    the SDF box. The map from unscaled mesh to unscaled SDF coordinates is
    ``edge_radius_scale``-Lipschitz and its inverse ``k``-Lipschitz, so the unscaled
    center lies within ``k * edge_radius_scale * r`` of the mapped back box grown by
    ``threshold``. Its leaf box ``c +- r`` therefore overlaps the returned box, which
    grows that box by ``(k * edge_radius_scale - 1) * max_radius`` (zero for uniform
    scales) and by a rounding margin.
    """
    center = 0.5 * (sdf_lower + sdf_upper)
    half = 0.5 * (sdf_upper - sdf_lower) + wp.vec3(threshold)
    # Unscaled to scaled SDF coordinates.
    center = wp.cw_div(center, inv_sdf_scale)
    half = wp.cw_div(half, wp.vec3(wp.abs(inv_sdf_scale[0]), wp.abs(inv_sdf_scale[1]), wp.abs(inv_sdf_scale[2])))
    # SDF frame to scaled mesh frame.
    X_sdf_to_mesh = wp.transform_inverse(X_mesh_to_sdf)
    center = wp.transform_point(X_sdf_to_mesh, center)
    rot = wp.quat_to_matrix(wp.transform_get_rotation(X_sdf_to_mesh))
    half = wp.vec3(
        wp.abs(rot[0, 0]) * half[0] + wp.abs(rot[0, 1]) * half[1] + wp.abs(rot[0, 2]) * half[2],
        wp.abs(rot[1, 0]) * half[0] + wp.abs(rot[1, 1]) * half[1] + wp.abs(rot[1, 2]) * half[2],
        wp.abs(rot[2, 0]) * half[0] + wp.abs(rot[2, 1]) * half[1] + wp.abs(rot[2, 2]) * half[2],
    )
    # Scaled to unscaled mesh coordinates.
    inv_mesh_scale, _min_mesh_scale = safe_sdf_scale_inverse(mesh_scale)
    abs_inv_mesh_scale = wp.vec3(wp.abs(inv_mesh_scale[0]), wp.abs(inv_mesh_scale[1]), wp.abs(inv_mesh_scale[2]))
    center = wp.cw_mul(center, inv_mesh_scale)
    half = wp.cw_mul(half, abs_inv_mesh_scale)
    inverse_lipschitz = wp.max(
        wp.max(1.0 / wp.abs(inv_sdf_scale[0]), 1.0 / wp.abs(inv_sdf_scale[1])), 1.0 / wp.abs(inv_sdf_scale[2])
    ) * wp.max(wp.max(abs_inv_mesh_scale[0], abs_inv_mesh_scale[1]), abs_inv_mesh_scale[2])
    grow = wp.max(inverse_lipschitz * edge_radius_scale - 1.0, 0.0) * max_radius
    # The cull and this bound round differently; a relative margin keeps the bound conservative.
    grow += 1.0e-4 * (wp.max(wp.max(wp.abs(center[0]), wp.abs(center[1])), wp.abs(center[2])) + wp.max(half))
    half = half + wp.vec3(grow)
    return center - half, center + half


@wp.func
def start_mesh_edge_tree_query(
    mesh_edge_trees: wp.array[MeshEdgeTree],
    edge_range: wp.vec2i,
    sdf_lower: wp.vec3,
    sdf_upper: wp.vec3,
    threshold: float,
    inv_sdf_scale: wp.vec3,
    X_mesh_to_sdf: wp.transform,
    mesh_scale: wp.vec3,
    edge_radius_scale: float,
) -> tuple[int, int, ImplicitBvhAabbQuery]:
    """Choose how a texture-SDF pair finds the set's edges near the SDF box, and start its tree query.

    Returns ``(tree_idx, cluster_set, query)``: the index of the set's entry as
    ``tree_idx`` when the pair queries its tree, else as ``cluster_set`` when it walks
    the clusters; ``-1`` otherwise. See :func:`mesh_edge_set_coverage`.
    """
    query = ImplicitBvhAabbQuery()
    query.node = 0
    query.item = -1
    tree_idx = int(-1)
    cluster_set = int(-1)
    # A set the plain walk covers in one pass gains nothing from its clusters.
    if edge_range[1] > MESH_SDF_BLOCK_DIM:
        cluster_set = find_mesh_edge_tree(mesh_edge_trees, edge_range[0])
    # Only sets with a tree pay for the coverage; the others walk their clusters.
    if cluster_set >= 0 and mesh_edge_trees[wp.max(cluster_set, 0)].tree.item_count > 0:
        # Field reads, not a copy of the whole entry, keep this setup cheap.
        set_lower = mesh_edge_trees[cluster_set].lower
        set_upper = mesh_edge_trees[cluster_set].upper
        lower, upper = mesh_edge_tree_query_bounds(
            sdf_lower,
            sdf_upper,
            threshold,
            inv_sdf_scale,
            X_mesh_to_sdf,
            mesh_scale,
            edge_radius_scale,
            mesh_edge_trees[cluster_set].max_radius,
        )
        coverage = mesh_edge_set_coverage(set_lower, set_upper, lower, upper)
        if mesh_edge_tree_pays(coverage):
            tree_idx = cluster_set
            cluster_set = -1
            query.lower = lower
            query.upper = upper
            query.node = 1
        elif coverage >= 1.0:
            cluster_set = -1
    return tree_idx, cluster_set, query


@wp.func
def mesh_edge_cluster_near_sdf_box(
    bounds: wp.vec4,
    mesh_scale: wp.vec3,
    X_mesh_to_sdf: wp.transform,
    inv_sdf_scale: wp.vec3,
    edge_radius_scale: float,
    sdf_lower: wp.vec3,
    sdf_upper: wp.vec3,
    threshold: float,
) -> bool:
    """Return whether any edge of a cluster can pass the texture-SDF box gate of the edge cull.

    The gate rejects an edge whose sphere, mapped to unscaled SDF coordinates, stays farther
    than ``threshold`` from the SDF box. The map is ``edge_radius_scale``-Lipschitz, so the
    mapped cluster sphere (center mapped, radius scaled) contains every mapped edge sphere,
    and the distance to the box is 1-Lipschitz: when the cluster sphere stays farther than
    ``threshold`` from the box, so does every edge sphere. A relative margin covers the
    different rounding of the two computations.
    """
    center_local = wp.cw_mul(wp.vec3(bounds[0], bounds[1], bounds[2]), mesh_scale)
    center = wp.cw_mul(wp.transform_point(X_mesh_to_sdf, center_local), inv_sdf_scale)
    radius = bounds[3] * edge_radius_scale
    clamped = wp.min(wp.max(center, sdf_lower), sdf_upper)
    magnitude = wp.max(wp.max(wp.abs(center[0]), wp.abs(center[1])), wp.abs(center[2])) + radius
    reach = radius + threshold + 1.0e-4 * magnitude
    return wp.length_sq(center - clamped) <= reach * reach


@wp.func
def clustered_mesh_edge(
    cluster_items: wp.array[wp.int32],
    edge_start: int,
    num_edges: int,
    scratch: wp.array[wp.int32],
    scratch_row: int,
    virtual_edge: int,
    valid: bool,
) -> tuple[int, bool]:
    """Map virtual edge ``i`` of the compacted clusters to its set-relative edge index."""
    edge_idx = virtual_edge
    if valid:
        cluster = scratch[scratch_row + (virtual_edge >> MESH_EDGE_CLUSTER_SHIFT)]
        position = (cluster << MESH_EDGE_CLUSTER_SHIFT) + (virtual_edge & wp.static(MESH_EDGE_CLUSTER_SIZE - 1))
        valid = position < num_edges
        if valid:
            edge_idx = cluster_items[edge_start + position]
    return edge_idx, valid


@wp.func
def scale_sdf_result_to_world(
    distance: float,
    gradient: wp.vec3,
    sdf_scale: wp.vec3,
    inv_sdf_scale: wp.vec3,
    min_sdf_scale: float,
) -> tuple[float, wp.vec3]:
    """
    Convert SDF distance and gradient from unscaled space to scaled space.

    Args:
        distance: Signed distance in unscaled SDF local space
        gradient: Gradient direction in unscaled SDF local space
        sdf_scale: The SDF shape's scale vector
        inv_sdf_scale: Precomputed 1.0 / sdf_scale
        min_sdf_scale: Precomputed min(sdf_scale) for distance scaling

    Returns:
        Tuple of (scaled_distance, scaled_gradient)
    """
    # Use min scale for conservative distance (won't miss contacts)
    scaled_distance = distance * min_sdf_scale

    # Apply inverse scale here; callers normalize after rotating the gradient
    # into world space, so normalizing before the rigid rotation is redundant.
    scaled_grad = wp.cw_mul(gradient, inv_sdf_scale)

    return scaled_distance, scaled_grad


@wp.func
def _mesh_edge_is_boundary(mesh_id: wp.handle, a: wp.vec3, b: wp.vec3) -> bool:
    """Identify uncovered edge intervals, including split seams and duplicate indices."""
    padding = 1.0e-6 * wp.max(wp.max(wp.length(a), wp.length(b)), wp.length(b - a))
    mesh = wp.mesh_get(mesh_id)
    # Keep ordinary shared edges and isolated boundaries on the local-query
    # path. A fully covered split seam must also have neighbors at its midpoint.
    midpoint = 0.5 * (a + b)
    query = wp.mesh_query_aabb(mesh_id, midpoint - wp.vec3(padding), midpoint + wp.vec3(padding))
    candidates = int(0)
    matching = int(0)
    face = int(0)
    while wp.mesh_query_aabb_next(query, face):
        candidates += 1
        has_a = False
        has_b = False
        for corner in range(3):
            vertex = mesh.points[mesh.indices[3 * face + corner]]
            has_a = has_a or wp.length_sq(vertex - a) == 0.0
            has_b = has_b or wp.length_sq(vertex - b) == 0.0
        if has_a and has_b:
            matching += 1
            if matching > 1:
                return False
    if candidates <= 1:
        return True

    lower = wp.min(a, b) - wp.vec3(padding)
    upper = wp.max(a, b) + wp.vec3(padding)
    origin = wp.vec3d(a)
    direction = wp.vec3d(b) - origin
    length_sq = wp.length_sq(direction)
    if length_sq == wp.float64(0.0):
        return True

    # Sweep interval endpoints without allocating a variable-sized edge list.
    # Require two incident faces everywhere, so overlapping partial edges
    # cannot conceal an uncovered gap. Padding only broadens the BVH query.
    position = wp.float64(0.0)
    while position < wp.float64(1.0):
        next_position = wp.float64(1.0)
        count = int(0)
        query = wp.mesh_query_aabb(mesh_id, lower, upper)
        face = int(0)
        while wp.mesh_query_aabb_next(query, face):
            covers_position = False
            for corner in range(3):
                p = wp.vec3d(mesh.points[mesh.indices[3 * face + corner]]) - origin
                q = wp.vec3d(mesh.points[mesh.indices[3 * face + (corner + 1) % 3]]) - origin
                # Exact collinearity in double precision avoids float32 cross
                # product roundoff without welding distinct nearby vertices.
                if wp.length_sq(wp.cross(p, direction)) == wp.float64(0.0) and wp.length_sq(
                    wp.cross(q, direction)
                ) == wp.float64(0.0):
                    t_p = wp.dot(p, direction) / length_sq
                    t_q = wp.dot(q, direction) / length_sq
                    start = wp.max(wp.float64(0.0), wp.min(t_p, t_q))
                    end = wp.min(wp.float64(1.0), wp.max(t_p, t_q))
                    if end > start:
                        covers_position = covers_position or (start <= position and end > position)
                        if start > position:
                            next_position = wp.min(next_position, start)
                        if end > position:
                            next_position = wp.min(next_position, end)
            if covers_position:
                count += 1
        if count < 2:
            return True
        position = next_position
    return False


@wp.kernel(enable_backward=False)
def _mesh_edge_boundary_kernel(mesh_id: wp.handle, edges: wp.array[wp.vec2i], boundary: wp.array[wp.int32]):
    i = wp.tid()
    mesh = wp.mesh_get(mesh_id)
    edge = edges[i]
    boundary[i] = wp.where(_mesh_edge_is_boundary(mesh_id, mesh.points[edge[0]], mesh.points[edge[1]]), 1, 0)


def compute_mesh_boundary_flags(mesh: wp.Mesh) -> np.ndarray:
    """Mark the open-boundary edges and vertices of each mesh face.

    Bit ``i`` marks the edge opposite face vertex ``i``, and bit ``3 + i``
    marks vertex ``i``. An edge is open unless two faces cover it everywhere,
    including seams split at T-junctions. A vertex is open when it touches an
    open edge. Vertices match by exact position, so seams with duplicated
    vertex indices stay shared without welding nearby geometry.

    Args:
        mesh: Finalized Warp mesh whose BVH resolves split seams.

    Returns:
        Per-face boundary bits, shape [face_count], uint8.
    """
    faces = mesh.indices.numpy().reshape(-1, 3)
    if len(faces) == 0:
        return np.zeros(0, dtype=np.uint8)
    # Adding zero folds -0 into +0, matching the kernels' exact position test.
    points = np.ascontiguousarray(mesh.points.numpy() + np.float32(0.0))
    _, position_id = np.unique(points.view(np.dtype((np.void, points.strides[0]))).ravel(), return_inverse=True)
    position_count = int(position_id.max()) + 1
    corners = position_id.reshape(-1)[faces].astype(np.int64)
    opposite = np.array([[1, 2], [0, 2], [0, 1]])
    slot_edges = np.sort(corners[:, opposite], axis=2).reshape(-1, 2)
    _, first_slot, slot_edge = np.unique(
        slot_edges[:, 0] * position_count + slot_edges[:, 1], return_index=True, return_inverse=True
    )
    edges = slot_edges[first_slot]
    # Edges shared by two faces are closed. The rest, including degenerate
    # edges, take the coverage sweep that also resolves split seams.
    slot_face = np.repeat(np.arange(len(faces), dtype=np.int64), 3)
    edge_faces = np.unique(slot_edge * len(faces) + slot_face) // len(faces)
    face_count = np.bincount(edge_faces, minlength=len(edges))
    candidates = np.flatnonzero((face_count < 2) | (edges[:, 0] == edges[:, 1]))
    open_edge = np.zeros(len(edges), dtype=bool)
    if len(candidates) > 0:
        slot = first_slot[candidates]
        candidate_edges = faces[(slot // 3)[:, None], opposite[slot % 3]]
        boundary = wp.zeros(len(candidates), dtype=wp.int32, device=mesh.device)
        wp.launch(
            _mesh_edge_boundary_kernel,
            dim=len(candidates),
            inputs=[mesh.id, wp.array(candidate_edges, dtype=wp.vec2i, device=mesh.device)],
            outputs=[boundary],
            device=mesh.device,
        )
        open_edge[candidates] = boundary.numpy() != 0
    open_vertex = np.zeros(position_count, dtype=bool)
    open_vertex[edges[open_edge].reshape(-1)] = True
    flags = open_edge[slot_edge].reshape(-1, 3) @ np.array([1, 2, 4]) + open_vertex[corners] @ np.array([8, 16, 32])
    return flags.astype(np.uint8)


@wp.func
def _boundary_feature_bit(u: float, v: float, w: float) -> int:
    """Return the open-boundary mask bit for the barycentric feature."""
    if u <= 1.0e-6 and v <= 1.0e-6:
        return 32
    if u <= 1.0e-6 and w <= 1.0e-6:
        return 16
    if v <= 1.0e-6 and w <= 1.0e-6:
        return 8
    if u <= 1.0e-6:
        return 1
    if v <= 1.0e-6:
        return 2
    if w <= 1.0e-6:
        return 4
    return 0


@wp.func
def _query_mesh_sdf(
    mesh_id: wp.handle,
    point: wp.vec3,
    max_dist: float,
    sign_method: int,
    boundary_flags: wp.array[wp.uint8],
    boundary_start: int,
):
    """Keep pseudo-normal signs at shared features without extending open boundaries."""
    query = mesh_query_point_sign(mesh_id, point, max_dist, sign_method)
    if query.result and sign_method == MeshSignMethod.NORMAL and query.sign < 0.0 and boundary_start >= 0:
        u = query.u
        v = query.v
        feature = _boundary_feature_bit(u, v, 1.0 - u - v)
        if (int(boundary_flags[boundary_start + query.face]) & feature) != 0:
            mesh = wp.mesh_get(mesh_id)
            a = mesh.points[mesh.indices[query.face * 3]]
            b = mesh.points[mesh.indices[query.face * 3 + 1]]
            c = mesh.points[mesh.indices[query.face * 3 + 2]]
            normal = wp.normalize(wp.cross(b - a, c - a))
            delta = point - wp.mesh_eval_position(mesh_id, query.face, u, v)
            # Beyond an open boundary, the query lies outside the face prism.
            tangent = delta - wp.dot(delta, normal) * normal
            if wp.length_sq(tangent) > 1.0e-12 * wp.length_sq(delta):
                query.sign = 1.0
    return query


@wp.func
def sample_sdf_using_mesh(
    mesh_id: wp.handle,
    world_pos: wp.vec3,
    max_dist: float,
    sign_method: int,
    boundary_flags: wp.array[wp.uint8],
    boundary_start: int,
) -> float:
    """
    Sample signed distance to mesh surface using mesh query.

    Uses a mesh sign query to find the closest point on the mesh and compute
    the signed distance. This is compatible with the return type of
    sample_sdf_extrapolated.

    Args:
        mesh_id: The mesh ID (from wp.Mesh.id)
        world_pos: Query position in mesh local coordinates
        max_dist: Maximum distance to search for closest point
        sign_method: Method used to determine the mesh query sign.
        boundary_flags: Packed per-face open-boundary bits from
            :func:`compute_mesh_boundary_flags`.
        boundary_start: Offset of this mesh's faces in ``boundary_flags``,
            or -1 to keep pseudo-normal signs at open boundaries.

    Returns:
        The signed distance value (negative inside, positive outside)
    """
    res = _query_mesh_sdf(mesh_id, world_pos, max_dist, sign_method, boundary_flags, boundary_start)

    if res.result:
        closest = wp.mesh_eval_position(mesh_id, res.face, res.u, res.v)
        return wp.length(world_pos - closest) * res.sign

    return max_dist


@wp.func
def sample_mesh_sdf_for_culling(
    mesh_id: wp.handle,
    point: wp.vec3,
    max_dist: float,
    sign_method: int,
    boundary_flags: wp.array[wp.uint8],
    boundary_start: int,
    shape_scale: wp.vec3,
    aabb_lower: wp.vec3,
    aabb_upper: wp.vec3,
) -> float:
    """Keep a bounded closest-point miss from hiding deep interior edges.

    A failed bounded query establishes unsigned distance only. Inside the
    shape-local bounds, retry before interpreting that miss as exterior.
    Outside those bounds the usual bounded cull remains unchanged.
    """
    distance = sample_sdf_using_mesh(mesh_id, point, max_dist, sign_method, boundary_flags, boundary_start)
    local_point = wp.cw_mul(point, shape_scale)
    if distance == max_dist and wp.min(local_point - aabb_lower) >= 0.0 and wp.min(aabb_upper - local_point) >= 0.0:
        distance = sample_sdf_using_mesh(
            mesh_id, point, _MESH_QUERY_MAX_DIST, sign_method, boundary_flags, boundary_start
        )
    return distance


@wp.func
def sample_sdf_grad_using_mesh(
    mesh_id: wp.handle,
    world_pos: wp.vec3,
    max_dist: float,
    sign_method: int,
    boundary_flags: wp.array[wp.uint8],
    boundary_start: int,
) -> tuple[float, wp.vec3]:
    """
    Sample signed distance and gradient to mesh surface using mesh query.

    Uses a mesh sign query to find the closest point on the mesh and compute
    both the signed distance and the gradient direction. This is compatible
    with the return type of sample_sdf_grad_extrapolated.

    The gradient points in the direction of increasing distance (away from the surface
    when outside, toward the surface when inside).

    Args:
        mesh_id: The mesh ID (from wp.Mesh.id)
        world_pos: Query position in mesh local coordinates
        max_dist: Maximum distance to search for closest point
        sign_method: Method used to determine the mesh query sign.
        boundary_flags: Packed per-face open-boundary bits from
            :func:`compute_mesh_boundary_flags`.
        boundary_start: Offset of this mesh's faces in ``boundary_flags``,
            or -1 to keep pseudo-normal signs at open boundaries.

    Returns:
        Tuple of (distance, gradient) where:
        - distance: Signed distance value (negative inside, positive outside)
        - gradient: Normalized direction of increasing distance
    """
    gradient = wp.vec3(0.0, 0.0, 0.0)

    res = _query_mesh_sdf(mesh_id, world_pos, max_dist, sign_method, boundary_flags, boundary_start)

    if res.result:
        closest = wp.mesh_eval_position(mesh_id, res.face, res.u, res.v)
        diff = world_pos - closest
        dist = wp.length(diff)

        if dist > 0.0:
            # Gradient points from surface toward query point, scaled by sign
            # When outside (sign > 0): gradient points away from surface (correct for SDF)
            # When inside (sign < 0): gradient points toward surface (correct for SDF)
            gradient = (diff / dist) * res.sign
        else:
            # Point is exactly on surface - use face normal
            mesh = wp.mesh_get(mesh_id)
            i0 = mesh.indices[res.face * 3 + 0]
            i1 = mesh.indices[res.face * 3 + 1]
            i2 = mesh.indices[res.face * 3 + 2]
            v0 = mesh.points[i0]
            v1 = mesh.points[i1]
            v2 = mesh.points[i2]
            face_normal = wp.normalize(wp.cross(v1 - v0, v2 - v0))
            gradient = face_normal * res.sign

        return dist * res.sign, gradient

    # No hit found - return max distance with arbitrary gradient
    return max_dist, wp.vec3(0.0, 0.0, 1.0)


@wp.func
def _scaled_feature_normal(
    mesh_id: wp.handle, witness: wp.vec3, scale: wp.vec3, extent: wp.vec3, tolerance: float
) -> wp.vec3:
    """Sum angle-weighted incident normals at an edge or vertex in the baked metric."""
    mesh = wp.mesh_get(mesh_id)
    query = wp.mesh_query_aabb(mesh_id, witness - extent, witness + extent)
    total = wp.vec3()
    face = int(0)
    while wp.mesh_query_aabb_next(query, face):
        a = wp.cw_mul(mesh.points[mesh.indices[3 * face]] - witness, scale)
        b = wp.cw_mul(mesh.points[mesh.indices[3 * face + 1]] - witness, scale)
        c = wp.cw_mul(mesh.points[mesh.indices[3 * face + 2]] - witness, scale)
        normal = wp.cross(b - a, c - a)
        area = wp.length(normal)
        if area == 0.0:
            continue
        closest, bary, _ = triangle_closest_point(a, b, c, wp.vec3())
        if wp.length_sq(closest) > tolerance * tolerance:
            continue
        feature = _boundary_feature_bit(bary[0], bary[1], bary[2])
        angle = float(wp.pi)
        if feature == 8:
            angle = wp.atan2(area, wp.dot(b - a, c - a))
        elif feature == 16:
            angle = wp.atan2(area, wp.dot(c - b, a - b))
        elif feature == 32:
            angle = wp.atan2(area, wp.dot(a - c, b - c))
        elif feature == 0:
            angle = 2.0 * wp.pi
        total += angle * (normal / area)
    return total


@wp.func
def _scaled_texture_witness(
    mesh_id: wp.handle,
    point_local: wp.vec3,
    scale: wp.vec3,
    inv_scale: wp.vec3,
    radius: float,
    sign_method: int,
    boundary_flags: wp.array[wp.uint8],
    boundary_start: int,
) -> wp.vec3:
    """Find the nearest triangle in the metric of a nonuniformly scaled baked texture."""
    extent = radius * wp.abs(inv_scale)
    query = wp.mesh_query_aabb(mesh_id, point_local - extent, point_local + extent)
    mesh = wp.mesh_get(mesh_id)
    best_sq = radius * radius
    best_face = int(-1)
    best_feature = int(0)
    best_normal = wp.vec3()
    offset = wp.vec3()
    face = int(0)
    while wp.mesh_query_aabb_next(query, face):
        a = wp.cw_mul(mesh.points[mesh.indices[3 * face]] - point_local, scale)
        b = wp.cw_mul(mesh.points[mesh.indices[3 * face + 1]] - point_local, scale)
        c = wp.cw_mul(mesh.points[mesh.indices[3 * face + 2]] - point_local, scale)
        normal = wp.cross(b - a, c - a)
        if wp.length_sq(normal) == 0.0:
            continue
        candidate, bary, _ = triangle_closest_point(a, b, c, wp.vec3())
        candidate_sq = wp.length_sq(candidate)
        if candidate_sq < best_sq or (candidate_sq == best_sq and (best_face < 0 or face < best_face)):
            best_sq = candidate_sq
            best_face = face
            offset = candidate
            best_normal = normal
            best_feature = _boundary_feature_bit(bary[0], bary[1], bary[2])
    if best_face >= 0 and sign_method == MeshSignMethod.NORMAL:
        if best_feature != 0:
            if boundary_start >= 0 and (int(boundary_flags[boundary_start + best_face]) & best_feature) != 0:
                unit_normal = wp.normalize(best_normal)
                tangent = offset - wp.dot(offset, unit_normal) * unit_normal
                if wp.length_sq(tangent) > 1.0e-12 * best_sq:
                    return wp.vec3()
            tolerance = 1.0e-6 * wp.sqrt(best_sq)
            witness = point_local + wp.cw_mul(offset, inv_scale)
            best_normal = _scaled_feature_normal(mesh_id, witness, scale, tolerance * wp.abs(inv_scale), tolerance)
        orientation = wp.sign(scale[0]) * wp.sign(scale[1]) * wp.sign(scale[2])
        if wp.dot(offset, best_normal) * orientation <= 0.0:
            return wp.vec3()
    return offset


@wp.func
def _recover_flat_texture_contact(
    mesh_id: wp.handle,
    texture: TextureSDFData,
    point_unscaled: wp.vec3,
    mesh_scale: wp.vec3,
    texture_distance: float,
    sign_method: int,
    boundary_flags: wp.array[wp.uint8],
    boundary_start: int,
) -> wp.vec3:
    """Find a surface witness when an interior texture sample has no usable normal."""
    if not mesh_id:
        return wp.vec3()

    # A coarse interior cell can underestimate depth by much more than a
    # fine voxel. Bound the witness by the grid actually used at the sample.
    tolerance = _texture_sdf_cell_radius(texture, point_unscaled)
    inv_scale, _ = safe_sdf_scale_inverse(mesh_scale)
    point_local = point_unscaled
    inv_sdf_scale = inv_scale
    max_scale = float(1.0)
    if texture.scale_baked:
        point_local = wp.cw_mul(point_unscaled, inv_scale)
        inv_sdf_scale = wp.vec3(1.0)
        max_scale = wp.max(wp.abs(inv_scale))
    # Warp excludes witnesses exactly at max_dist. Widen only the search,
    # keeping the texture agreement test below inclusive at its original bound.
    search_radius = (tolerance - texture_distance) * _SDF_QUERY_RADIUS_SLACK
    query_radius = search_radius * max_scale
    hit = _query_mesh_sdf(mesh_id, point_local, query_radius, sign_method, boundary_flags, boundary_start)
    scale_abs = wp.abs(mesh_scale)
    scaled_metric = texture.scale_baked and wp.min(scale_abs) != wp.max(scale_abs)
    if hit.result and (hit.sign < 0.0 or (scaled_metric and sign_method == MeshSignMethod.NORMAL)):
        surface = wp.mesh_eval_position(mesh_id, hit.face, hit.u, hit.v)
        offset = wp.cw_mul(surface - point_local, mesh_scale)
        if scaled_metric:
            offset = _scaled_texture_witness(
                mesh_id, point_local, mesh_scale, inv_scale, search_radius, sign_method, boundary_flags, boundary_start
            )
        texture_length = wp.length(wp.cw_mul(offset, inv_sdf_scale))
        # A texture can approximate the mesh, so keep its result when the
        # exact witness disagrees with its distance in the texture's metric.
        if texture_length > 0.0 and wp.abs(texture_length + texture_distance) <= tolerance:
            return offset

    return wp.vec3()


@wp.func
def get_edge_from_mesh(
    mesh_id: wp.handle,
    mesh_edge_indices: wp.array[wp.vec2i],
    edge_range: wp.vec2i,
    mesh_scale: wp.vec3,
    X_mesh_ws: wp.transform,
    edge_idx: int,
) -> tuple[wp.vec3, wp.vec3]:
    """Extract an edge from a mesh and transform it to world space.

    Reads the edge vertex pair from the packed ``mesh_edge_indices`` array
    using the per-shape ``edge_range`` offset, and returns both endpoints
    in world space after applying scale and transform.

    Args:
        mesh_id: The mesh ID (use wp.mesh_get to retrieve the mesh object)
        mesh_edge_indices: Packed array of all mesh edge vertex pairs.
        edge_range: ``(start, count)`` slice for this shape into ``mesh_edge_indices``.
        mesh_scale: Scale to apply to mesh vertices (component-wise)
        X_mesh_ws: Mesh world-space transform (position and rotation)
        edge_idx: Edge index within this shape (0-based)

    Returns:
        Tuple of (v0_world, v1_world) - the two edge endpoints in world space.
    """
    mesh = wp.mesh_get(mesh_id)
    edge = mesh_edge_indices[edge_range[0] + edge_idx]

    idx0 = edge[0]
    idx1 = edge[1]

    v0_local = wp.cw_mul(mesh.points[idx0], mesh_scale)
    v1_local = wp.cw_mul(mesh.points[idx1], mesh_scale)

    v0_world = wp.transform_point(X_mesh_ws, v0_local)
    v1_world = wp.transform_point(X_mesh_ws, v1_local)

    return v0_world, v1_world


@wp.func
def get_mesh_edge_precomputed(
    mesh_edge_centers: wp.array[wp.vec4],
    mesh_edge_halves: wp.array[wp.vec4],
    edge_range: wp.vec2i,
    mesh_scale: wp.vec3,
    X_mesh_ws: wp.transform,
    edge_idx: int,
) -> tuple[wp.vec3, wp.vec3, int]:
    """Extract an edge and endpoint ownership from precomputed unscaled data.

    A zero ownership code preserves legacy packed arrays by allowing both
    endpoints. Builder-generated codes use bits zero and one for the first and
    second endpoint, respectively, plus bit two to mark the encoding explicit.
    """
    packed_center = mesh_edge_centers[edge_range[0] + edge_idx]
    center_local = wp.cw_mul(wp.vec3(packed_center[0], packed_center[1], packed_center[2]), mesh_scale)
    center = wp.transform_point(X_mesh_ws, center_local)
    packed_half = mesh_edge_halves[edge_range[0] + edge_idx]
    half_local = wp.cw_mul(wp.vec3(packed_half[0], packed_half[1], packed_half[2]), mesh_scale)
    half = wp.transform_vector(X_mesh_ws, half_local)
    return center - half, center + half, int(packed_half[3])


def _create_mesh_edge_accessor_func(use_precomputed_edge_data: bool):
    """Create a mesh-edge accessor with its storage path compiled in."""

    @wp.func
    def get_edge_from_mesh_func(
        mesh_id: wp.handle,
        mesh_edge_indices: wp.array[wp.vec2i],
        mesh_edge_centers: wp.array[wp.vec4],
        mesh_edge_halves: wp.array[wp.vec4],
        edge_range: wp.vec2i,
        mesh_scale: wp.vec3,
        X_mesh_ws: wp.transform,
        edge_idx: int,
    ) -> tuple[wp.vec3, wp.vec3, int]:
        if wp.static(use_precomputed_edge_data):
            return get_mesh_edge_precomputed(
                mesh_edge_centers, mesh_edge_halves, edge_range, mesh_scale, X_mesh_ws, edge_idx
            )
        v0, v1 = get_edge_from_mesh(mesh_id, mesh_edge_indices, edge_range, mesh_scale, X_mesh_ws, edge_idx)
        return v0, v1, 0

    return get_edge_from_mesh_func


@wp.func
def get_edge_from_heightfield(
    hfd: HeightfieldData,
    elevation_data: wp.array[wp.float32],
    X_ws: wp.transform,
    edge_idx: int,
) -> tuple[wp.vec3, wp.vec3]:
    """Extract an edge from a heightfield by linear edge index.

    Heightfield edges are enumerated in three groups:

    - Horizontal edges: ``nrow * (ncol - 1)`` edges along rows.
    - Vertical edges: ``(nrow - 1) * ncol`` edges along columns.
    - Diagonal edges: ``(nrow - 1) * (ncol - 1)`` edges across cells.

    ``hfd`` already carries the per-instance scale baked into ``hx``, ``hy``,
    ``min_z``, and ``max_z`` by the builder, so the returned vertices do not
    need a further scale multiplication.

    Args:
        hfd: Heightfield descriptor (extents are scale-baked).
        elevation_data: Flat elevation array.
        X_ws: World-space transform.
        edge_idx: Linear edge index (0-based).

    Returns:
        Tuple of (v0_world, v1_world) - the two edge endpoints in world space.
    """
    nrow = hfd.nrow
    ncol = hfd.ncol

    dx = 2.0 * hfd.hx / wp.float32(ncol - 1)
    dy = 2.0 * hfd.hy / wp.float32(nrow - 1)
    z_range = hfd.max_z - hfd.min_z
    base = hfd.data_offset

    num_h = nrow * (ncol - 1)
    num_v = (nrow - 1) * ncol

    r0 = int(0)
    c0 = int(0)
    r1 = int(0)
    c1 = int(0)

    if edge_idx < num_h:
        # Horizontal edge
        r0 = edge_idx // (ncol - 1)
        c0 = edge_idx - r0 * (ncol - 1)
        r1 = r0
        c1 = c0 + 1
    elif edge_idx < num_h + num_v:
        # Vertical edge
        local = edge_idx - num_h
        r0 = local // ncol
        c0 = local - r0 * ncol
        r1 = r0 + 1
        c1 = c0
    else:
        # Diagonal edge
        local = edge_idx - num_h - num_v
        r0 = local // (ncol - 1)
        c0 = local - r0 * (ncol - 1)
        r1 = r0 + 1
        c1 = c0 + 1

    x0 = -hfd.hx + wp.float32(c0) * dx
    y0 = -hfd.hy + wp.float32(r0) * dy
    h0 = elevation_data[base + r0 * ncol + c0]
    p0 = wp.vec3(x0, y0, hfd.min_z + h0 * z_range)

    x1 = -hfd.hx + wp.float32(c1) * dx
    y1 = -hfd.hy + wp.float32(r1) * dy
    h1 = elevation_data[base + r1 * ncol + c1]
    p1 = wp.vec3(x1, y1, hfd.min_z + h1 * z_range)

    v0_world = wp.transform_point(X_ws, p0)
    v1_world = wp.transform_point(X_ws, p1)

    return v0_world, v1_world


@wp.func
def get_edge_bounding_sphere(v0: wp.vec3, v1: wp.vec3) -> tuple[wp.vec3, float]:
    """Compute the bounding sphere for an edge (midpoint and half-length).

    Args:
        v0: First edge endpoint.
        v1: Second edge endpoint.

    Returns:
        Tuple of (midpoint, half_length).
    """
    midpoint = (v0 + v1) * 0.5
    half_length = wp.length(v1 - v0) * 0.5
    return midpoint, half_length


def _create_get_mesh_edge_bounding_sphere_func(use_precomputed_edge_data: bool):
    """Create a mesh-edge bounding-sphere accessor with its storage path compiled in."""

    @wp.func
    def get_mesh_edge_bounding_sphere_func(
        mesh_id: wp.handle,
        mesh_edge_indices: wp.array[wp.vec2i],
        mesh_edge_centers: wp.array[wp.vec4],
        edge_range: wp.vec2i,
        mesh_scale: wp.vec3,
        X_mesh_ws: wp.transform,
        inv_sdf_scale: wp.vec3,
        radius_scale: float,
        edge_idx: int,
    ) -> tuple[wp.vec3, float]:
        if wp.static(use_precomputed_edge_data):
            center_radius = mesh_edge_centers[edge_range[0] + edge_idx]
            center_local = wp.cw_mul(wp.vec3(center_radius[0], center_radius[1], center_radius[2]), mesh_scale)
            center_scaled = wp.transform_point(X_mesh_ws, center_local)
            center = wp.cw_mul(center_scaled, inv_sdf_scale)
            return center, center_radius[3] * radius_scale

        v0, v1 = get_edge_from_mesh(mesh_id, mesh_edge_indices, edge_range, mesh_scale, X_mesh_ws, edge_idx)
        center, radius = get_edge_bounding_sphere(wp.cw_mul(v0, inv_sdf_scale), wp.cw_mul(v1, inv_sdf_scale))
        return center, radius

    return get_mesh_edge_bounding_sphere_func


@wp.func
def get_edge_count(shape_type: int, edge_range: wp.vec2i, hfd: HeightfieldData) -> int:
    """Return the number of edges for a mesh or heightfield shape."""
    if shape_type == GeoType.HFIELD:
        if hfd.nrow <= 1 or hfd.ncol <= 1:
            return 0
        return hfd.nrow * (hfd.ncol - 1) + (hfd.nrow - 1) * hfd.ncol + (hfd.nrow - 1) * (hfd.ncol - 1)
    return edge_range[1]


def _create_sdf_contact_funcs(
    enable_heightfields: bool,
    use_texture_sdf_only: bool,
    sample_sdf: Any,
    sample_pair: Any,
    *,
    return_parameter: bool = False,
):
    """Generate SDF contact functions with heightfield branches eliminated at compile time.

    When ``enable_heightfields`` is False, ``wp.static`` strips all heightfield code
    paths from the generated functions, reducing register pressure and instruction
    cache footprint — especially in the bounded edge-minimization loop of
    ``do_edge_sdf_collision``.

    Args:
        enable_heightfields: When False, all heightfield code paths are compiled out.
        return_parameter: Return the edge parameter of the minimum as a fourth value.

    Returns:
        The ``do_edge_sdf_collision`` function, returning ``(distance, point, endpoint)``,
        or ``(distance, point, endpoint, edge_parameter)`` with ``return_parameter``.
    """

    @wp.func
    def _sample_sdf_at_t(
        texture_sdf: TextureSDFData,
        sdf_mesh_id: wp.handle,
        v0: wp.vec3,
        edge_dir: wp.vec3,
        tt: float,
        use_bvh_for_sdf: bool,
        sdf_mesh_query_type: int,
        mesh_boundary_flags: wp.array[wp.uint8],
        sdf_boundary_start: int,
        sdf_is_heightfield: bool,
        hfd_sdf: HeightfieldData,
        elevation_data: wp.array[wp.float32],
    ) -> float:
        """Sample SDF at the point ``v0 + tt * edge_dir``."""
        pp = v0 + edge_dir * tt
        if wp.static(enable_heightfields):
            if sdf_is_heightfield:
                return sample_sdf_heightfield(hfd_sdf, elevation_data, pp)
            elif wp.static(use_texture_sdf_only):
                return wp.static(sample_sdf)(texture_sdf, pp)
            elif use_bvh_for_sdf:
                return sample_sdf_using_mesh(
                    sdf_mesh_id, pp, _MESH_QUERY_MAX_DIST, sdf_mesh_query_type, mesh_boundary_flags, sdf_boundary_start
                )
            else:
                return wp.static(sample_sdf)(texture_sdf, pp)
        else:
            if wp.static(use_texture_sdf_only):
                return wp.static(sample_sdf)(texture_sdf, pp)
            elif use_bvh_for_sdf:
                return sample_sdf_using_mesh(
                    sdf_mesh_id, pp, _MESH_QUERY_MAX_DIST, sdf_mesh_query_type, mesh_boundary_flags, sdf_boundary_start
                )
            else:
                return wp.static(sample_sdf)(texture_sdf, pp)

    @wp.func
    def do_edge_sdf_collision_func(
        texture_sdf: TextureSDFData,
        sdf_mesh_id: wp.handle,
        v0: wp.vec3,
        v1: wp.vec3,
        midpoint_sdf: float,
        use_bvh_for_sdf: bool,
        sdf_mesh_query_type: int,
        mesh_boundary_flags: wp.array[wp.uint8],
        sdf_boundary_start: int,
        sdf_is_heightfield: bool,
        hfd_sdf: HeightfieldData,
        elevation_data: wp.array[wp.float32],
        precision_target: float,
        owned_endpoints: int,
    ) -> tuple[float, wp.vec3, int, float]:
        """Find the deepest point on an edge relative to an SDF volume.

        Minimizes the SDF value along the edge parameterized as
        ``p(t) = v0 + t * edge_dir`` for t in [0, 1]. The initial midpoint
        SDF value is provided by the caller (cached from culling). Heightfield-free
        texture searches issue the first symmetric pair together, use the three values
        to tighten the bracket, and spend the remaining three-query budget with
        Brent's method. Other SDF backends use five adaptive Brent queries.
        Both paths therefore use at most five interior queries beyond the
        cached midpoint.

        ``precision_target`` is the unscaled SDF space precision the caller
        cares about. Brent's tolerance floor is set
        to ``precision_target / edge_length / 2`` in parametric space so
        edges much shorter than the target precision exit Brent in 0
        queries (the midpoint is already accurate enough).

        After the interior search, evaluates both endpoints. Nonconvex SDFs
        can have multiple wells along an edge, so a local Brent bracket
        cannot exclude either endpoint from containing a deeper minimum.

        The endpoint result is zero for an interior winner, one for ``v0``,
        and two for ``v1`` so duplicate corner contacts can honor edge ownership.
        An endpoint the edge owns (bit zero of ``owned_endpoints`` for ``v0``, bit
        one for ``v1``) takes over a tie: it replaces a winner at least
        ``EDGE_ENDPOINT_TIE_MIN_T`` of the edge away when its value lies within
        ``EDGE_ENDPOINT_TIE_SLOPE`` times the edge length of the winner's. On an
        edge lying flat on the SDF every point ties, and the search would otherwise
        settle on an interior point, so no edge would report the corner.

        Returns:
            Tuple of (distance, contact_point, endpoint, edge parameter of the point).
        """
        golden = 0.3819660112501051  # (3 - sqrt(5)) / 2
        edge_dir = v1 - v0
        edge_length_sq = wp.length_sq(edge_dir)
        inv_edge_length = float(1.0e12)
        if edge_length_sq > 0.0:
            inv_edge_length = _sdf_rsqrt_rn(edge_length_sq)

        # Parametric tolerance floor: skip Brent for edges where the
        # midpoint already meets ``precision_target``. Zero-length edges
        # trivially meet any positive precision.
        tol_floor = 0.5 * precision_target * inv_edge_length

        # Initialize Brent's method at the midpoint (SDF value from culling)
        a = float(0.0)
        b = float(1.0)
        x = float(0.5)
        w = float(0.5)
        v_brent = float(0.5)
        fx = midpoint_sdf
        fw = fx
        fv = fx
        d_step = float(0.0)
        e_step = float(0.0)

        if wp.static(use_texture_sdf_only and not enable_heightfields) and tol_floor < 0.25:
            offset = 0.5 * golden
            left = 0.5 - offset
            right = 0.5 + offset
            pair_values = wp.static(sample_pair)(
                texture_sdf,
                v0 + edge_dir * left,
                v0 + edge_dir * right,
            )
            f_left = pair_values[0]
            f_right = pair_values[1]

            if f_left < fx and f_left <= f_right:
                b = 0.5
                x = left
                fx = f_left
                w = 0.5
                fw = midpoint_sdf
                v_brent = right
                fv = f_right
            elif f_right < fx:
                a = 0.5
                x = right
                fx = f_right
                w = 0.5
                fw = midpoint_sdf
                v_brent = left
                fv = f_left
            else:
                a = left
                b = right
                w = left
                fw = f_left
                v_brent = right
                fv = f_right
        for _iter in range(wp.static(3 if use_texture_sdf_only and not enable_heightfields else 5)):
            m = 0.5 * (a + b)
            tol = wp.max(1.0e-2 * wp.abs(x) + 1.0e-8, tol_floor)
            tol2 = 2.0 * tol

            if wp.abs(x - m) <= tol2 - 0.5 * (b - a):
                break

            # Try inverse parabolic interpolation
            use_parabolic = False
            p_num = float(0.0)
            q_denom = float(0.0)
            trial = float(0.0)

            if wp.abs(e_step) > tol:
                r = (x - w) * (fx - fv)
                q_denom = (x - v_brent) * (fx - fw)
                p_num = (x - v_brent) * q_denom - (x - w) * r
                q_denom = 2.0 * (q_denom - r)
                if q_denom > 0.0:
                    p_num = -p_num
                else:
                    q_denom = -q_denom

                # Check if parabolic step is acceptable
                if wp.abs(p_num) < 0.5 * wp.abs(q_denom * e_step):
                    trial = p_num / q_denom
                    u_trial = x + trial
                    if u_trial - a >= tol2 and b - u_trial >= tol2:
                        use_parabolic = True

            if use_parabolic:
                e_step = d_step
                d_step = trial
            else:
                # Golden section step
                if x >= m:
                    e_step = a - x
                else:
                    e_step = b - x
                d_step = golden * e_step

            # Evaluate new point
            if wp.abs(d_step) >= tol:
                u = x + d_step
            else:
                if d_step > 0.0:
                    u = x + tol
                else:
                    u = x - tol

            fu = _sample_sdf_at_t(
                texture_sdf,
                sdf_mesh_id,
                v0,
                edge_dir,
                u,
                use_bvh_for_sdf,
                sdf_mesh_query_type,
                mesh_boundary_flags,
                sdf_boundary_start,
                sdf_is_heightfield,
                hfd_sdf,
                elevation_data,
            )

            # Update bracket
            if fu <= fx:
                if u < x:
                    b = x
                else:
                    a = x
                v_brent = w
                fv = fw
                w = x
                fw = fx
                x = u
                fx = fu
            else:
                if u < x:
                    a = u
                else:
                    b = u
                if fu <= fw or w == x:
                    v_brent = w
                    fv = fw
                    w = u
                    fw = fu
                elif fu <= fv or v_brent == x or v_brent == w:
                    v_brent = u
                    fv = fu

        # Brent's bracket only describes the local interior search. Always
        # retain endpoint coverage, including for nonconvex distance fields.
        best_endpoint = int(0)
        best_t = x
        best_f = fx
        endpoint_values = wp.vec2(0.0)
        if wp.static(use_texture_sdf_only and not enable_heightfields):
            endpoint_values = wp.static(sample_pair)(texture_sdf, v0, v1)
        else:
            endpoint_values[0] = _sample_sdf_at_t(
                texture_sdf,
                sdf_mesh_id,
                v0,
                edge_dir,
                0.0,
                use_bvh_for_sdf,
                sdf_mesh_query_type,
                mesh_boundary_flags,
                sdf_boundary_start,
                sdf_is_heightfield,
                hfd_sdf,
                elevation_data,
            )
            endpoint_values[1] = _sample_sdf_at_t(
                texture_sdf,
                sdf_mesh_id,
                v0,
                edge_dir,
                1.0,
                use_bvh_for_sdf,
                sdf_mesh_query_type,
                mesh_boundary_flags,
                sdf_boundary_start,
                sdf_is_heightfield,
                hfd_sdf,
                elevation_data,
            )
        if endpoint_values[0] < best_f:
            best_t = 0.0
            best_f = endpoint_values[0]
            best_endpoint = 1
        if endpoint_values[1] < best_f:
            best_t = 1.0
            best_f = endpoint_values[1]
            best_endpoint = 2
        # An owned endpoint away from the winner takes over a tie (see above).
        tie_value = best_f + wp.static(EDGE_ENDPOINT_TIE_SLOPE) * edge_length_sq * inv_edge_length
        if (owned_endpoints & 1) != 0 and best_t >= wp.static(EDGE_ENDPOINT_TIE_MIN_T):
            if endpoint_values[0] <= tie_value:
                best_t = 0.0
                best_f = endpoint_values[0]
                best_endpoint = 1
        elif (owned_endpoints & 2) != 0 and best_t <= wp.static(1.0 - EDGE_ENDPOINT_TIE_MIN_T):
            if endpoint_values[1] <= tie_value:
                best_t = 1.0
                best_f = endpoint_values[1]
                best_endpoint = 2

        p = v0 + edge_dir * best_t

        return best_f, p, best_endpoint, best_t

    if return_parameter:
        return do_edge_sdf_collision_func

    @wp.func
    def do_edge_sdf_collision_point_func(
        texture_sdf: TextureSDFData,
        sdf_mesh_id: wp.handle,
        v0: wp.vec3,
        v1: wp.vec3,
        midpoint_sdf: float,
        use_bvh_for_sdf: bool,
        sdf_mesh_query_type: int,
        mesh_boundary_flags: wp.array[wp.uint8],
        sdf_boundary_start: int,
        sdf_is_heightfield: bool,
        hfd_sdf: HeightfieldData,
        elevation_data: wp.array[wp.float32],
        precision_target: float,
        owned_endpoints: int,
    ) -> tuple[float, wp.vec3, int]:
        best_f, p, best_endpoint, _best_t = do_edge_sdf_collision_func(
            texture_sdf,
            sdf_mesh_id,
            v0,
            v1,
            midpoint_sdf,
            use_bvh_for_sdf,
            sdf_mesh_query_type,
            mesh_boundary_flags,
            sdf_boundary_start,
            sdf_is_heightfield,
            hfd_sdf,
            elevation_data,
            precision_target,
            owned_endpoints,
        )
        return best_f, p, best_endpoint

    return do_edge_sdf_collision_point_func


@wp.kernel(enable_backward=False)
def compute_mesh_mesh_edge_counts(
    shape_pairs_mesh_mesh: wp.array[wp.vec2i],
    shape_pairs_mesh_mesh_count: wp.array[int],
    shape_data: wp.array[wp.vec4],
    shape_edge_range: wp.array[wp.vec2i],
    shape_heightfield_index: wp.array[wp.int32],
    heightfield_data: wp.array[HeightfieldData],
    shape_sdf_index: wp.array[wp.int32],
    texture_sdf_table: wp.array[TextureSDFData],
    mesh_edge_trees: wp.array[MeshEdgeTree],
    edge_modes: wp.array[wp.int32],
    min_edges_per_block: int,
    minimum_edges_per_block: wp.array[wp.int32],
    edge_counts: wp.array[wp.int32],
    total_edge_count: wp.array[wp.int32],
    total_num_threads: int,
):
    """Compute per-pair edge counts for mesh-mesh (or heightfield-mesh) pairs.

    Sums the edge counts of both shapes in each pair — each shape may be
    a triangle mesh or a heightfield. Threads stride over the active pair
    prefix and accumulate its total edge count. An edge set with a
    :class:`MeshEdgeTree` facing a texture SDF small enough for its tree
    (:func:`mesh_edge_set_coverage_bound`) only visits the edges near that SDF,
    so it counts as one block's worth of edges at most.

    With ``edge_modes`` from :func:`mark_mesh_mesh_edge_modes` (empty to skip), a pair
    without a marked mode gets no work: a zero budget per block, which
    :func:`compute_block_counts_from_weights` turns into no block.
    """
    pair_count = wp.min(shape_pairs_mesh_mesh_count[0], shape_pairs_mesh_mesh.shape[0])
    for i in range(wp.tid(), pair_count, total_num_threads):
        if edge_modes.shape[0] > 0:
            if edge_modes[2 * i] == 0 and edge_modes[2 * i + 1] == 0:
                minimum_edges_per_block[i] = 0
                edge_counts[i] = 0
                continue
        pair_encoded = shape_pairs_mesh_mesh[i]
        has_hfield = (pair_encoded[0] & SHAPE_PAIR_HFIELD_BIT) != 0
        pair = wp.vec2i(pair_encoded[0] & SHAPE_PAIR_INDEX_MASK, pair_encoded[1])
        pair_edges = int(0)
        minimum_edges = min_edges_per_block
        for mode in range(2):
            is_hfield = has_hfield and mode == 0
            shape_idx = pair[mode]
            if is_hfield:
                hfd = heightfield_data[shape_heightfield_index[shape_idx]]
                pair_edges += get_edge_count(GeoType.HFIELD, wp.vec2i(-1, 0), hfd)
            else:
                edge_range = shape_edge_range[shape_idx]
                edge_count = edge_range[1]
                other_sdf = shape_sdf_index[pair[1 - mode]]
                if not has_hfield and other_sdf >= 0 and other_sdf < texture_sdf_table.shape[0]:
                    texture_sdf = texture_sdf_table[other_sdf]
                    if texture_sdf.coarse_texture.width > 0:
                        edge_set = find_mesh_edge_tree(mesh_edge_trees, edge_range[0])
                        if edge_set >= 0 and mesh_edge_trees[wp.max(edge_set, 0)].tree.item_count > 0:
                            sdf_scale = wp.vec3(1.0, 1.0, 1.0)
                            if not texture_sdf.scale_baked:
                                other_data = shape_data[pair[1 - mode]]
                                sdf_scale = wp.vec3(other_data[0], other_data[1], other_data[2])
                            inv_sdf_scale, _min_sdf_scale = safe_sdf_scale_inverse(sdf_scale)
                            data = shape_data[shape_idx]
                            coverage = mesh_edge_set_coverage_bound(
                                mesh_edge_trees[edge_set].upper - mesh_edge_trees[edge_set].lower,
                                texture_sdf.sdf_box_upper - texture_sdf.sdf_box_lower,
                                inv_sdf_scale,
                                wp.vec3(data[0], data[1], data[2]),
                            )
                            if mesh_edge_tree_pays(coverage):
                                edge_count = wp.min(edge_count, MESH_SDF_BLOCK_DIM)
                pair_edges += edge_count
                if not has_hfield:
                    sdf_index = shape_sdf_index[shape_idx]
                    if sdf_index < 0 or sdf_index >= texture_sdf_table.shape[0]:
                        minimum_edges = wp.int32(64)
                    elif texture_sdf_table[sdf_index].coarse_texture.width == 0:
                        minimum_edges = wp.int32(64)
        # BVH edge searches are expensive enough to benefit from finer work
        # assignment. Texture and heightfield pairs use the launch's block size.
        minimum_edges_per_block[i] = minimum_edges
        edge_counts[i] = wp.int32(pair_edges)
        wp.atomic_add(total_edge_count, 0, pair_edges)


@wp.func
def mesh_edge_may_pass_texture_cull(
    mesh_edge_centers: wp.array[wp.vec4],
    cluster_items: wp.array[wp.int32],
    edge_start: int,
    position: int,
    num_edges: int,
    mesh_scale: wp.vec3,
    X_mesh_to_sdf: wp.transform,
    inv_sdf_scale: wp.vec3,
    edge_radius_scale: float,
    threshold: float,
    texture_sdf: TextureSDFData,
) -> bool:
    """Return whether the edge at clustered ``position`` may pass the texture-SDF edge cull.

    The test is the cull of the mesh-SDF contact kernels on a precomputed edge sphere, with
    the acceptance radius widened by a relative margin that covers their different rounding.
    A position at or past ``num_edges`` passes nothing.
    """
    if position >= num_edges:
        return False
    center_radius = mesh_edge_centers[edge_start + cluster_items[edge_start + position]]
    center_local = wp.cw_mul(wp.vec3(center_radius[0], center_radius[1], center_radius[2]), mesh_scale)
    center = wp.cw_mul(wp.transform_point(X_mesh_to_sdf, center_local), inv_sdf_scale)
    radius = center_radius[3] * edge_radius_scale + threshold
    radius += 1.0e-4 * (wp.max(wp.max(wp.abs(center[0]), wp.abs(center[1])), wp.abs(center[2])) + radius)
    clamped = wp.min(wp.max(center, texture_sdf.sdf_box_lower), texture_sdf.sdf_box_upper)
    aabb_dist_sq = wp.length_sq(center - clamped)
    if aabb_dist_sq > radius * radius:
        return False
    diff_mag = float(0.0)
    if aabb_dist_sq > 0.0:
        diff_mag = wp.sqrt(aabb_dist_sq)
    return _texture_sample_sdf_hw_clamped(texture_sdf, clamped, diff_mag) <= radius


MESH_EDGE_CLUSTER_MAX_SDF_CELLS = 8
"""Most coarse SDF cells :func:`mesh_edge_cluster_above_texture_sdf` reads for one cluster."""


@wp.func
def mesh_edge_cluster_above_texture_sdf(
    bounds: wp.vec4,
    extents: wp.vec4,
    mesh_scale: wp.vec3,
    X_mesh_to_sdf: wp.transform,
    inv_sdf_scale: wp.vec3,
    abs_mesh_to_sdf: wp.mat33,
    edge_radius_scale: float,
    threshold: float,
    texture_sdf: TextureSDFData,
    cell_min: wp.array3d[float],
) -> bool:
    """Return whether no edge of a cluster can pass :func:`mesh_edge_may_pass_texture_cull`.

    That cull samples the SDF at an edge center clamped to the SDF box. The cluster's box
    around its edge centers, mapped to unscaled SDF coordinates (``abs_mesh_to_sdf`` holds
    the absolute values of the linear part of the map), bounds the mapped edge centers, so
    the coarse cells under its clamped box hold every sample point, and ``cell_min``
    (:attr:`TextureSDFCellBounds.cell_min` of the SDF) bounds every sample there from below. When that bound
    exceeds the largest acceptance radius of the cluster's edges, no edge passes. Returns
    ``False`` without the bounds or when the box covers more than
    :data:`MESH_EDGE_CLUSTER_MAX_SDF_CELLS` cells. Relative margins cover the different
    rounding of the two computations.
    """
    if cell_min.shape[0] == 0:
        return False
    center_local = wp.cw_mul(wp.vec3(bounds[0], bounds[1], bounds[2]), mesh_scale)
    center = wp.cw_mul(wp.transform_point(X_mesh_to_sdf, center_local), inv_sdf_scale)
    half = abs_mesh_to_sdf * wp.vec3(extents[0], extents[1], extents[2])
    magnitude = wp.max(wp.max(wp.abs(center[0]), wp.abs(center[1])), wp.abs(center[2])) + wp.max(
        wp.max(half[0], half[1]), half[2]
    )
    half += wp.vec3(1.0e-4 * magnitude)
    lower = wp.min(wp.max(center - half, texture_sdf.sdf_box_lower), texture_sdf.sdf_box_upper)
    upper = wp.min(wp.max(center + half, texture_sdf.sdf_box_lower), texture_sdf.sdf_box_upper)
    first = _locate_cell_coords(texture_sdf, wp.cw_mul(lower - texture_sdf.sdf_box_lower, texture_sdf.inv_sdf_dx))
    last = _locate_cell_coords(texture_sdf, wp.cw_mul(upper - texture_sdf.sdf_box_lower, texture_sdf.inv_sdf_dx))
    count_x = last.x_base - first.x_base + 1
    count_y = last.y_base - first.y_base + 1
    if count_x * count_y * (last.z_base - first.z_base + 1) > MESH_EDGE_CLUSTER_MAX_SDF_CELLS:
        return False
    reach = extents[3] * edge_radius_scale + threshold
    reach += 1.0e-4 * (magnitude + reach)
    for z in range(first.z_base, last.z_base + 1):
        for y in range(first.y_base, last.y_base + 1):
            for x in range(first.x_base, last.x_base + 1):
                if cell_min[x, y, z] <= reach:
                    return False
    return True


MESH_MODE_CULL_BLOCK_DIM = 32
"""Threads per block of :func:`mark_mesh_mesh_edge_modes`: one warp per (pair, mode)."""


@wp.kernel(enable_backward=False)
def mark_mesh_mesh_edge_modes(
    shape_pairs_mesh_mesh: wp.array[wp.vec2i],
    shape_pairs_mesh_mesh_count: wp.array[int],
    shape_data: wp.array[wp.vec4],
    shape_transform: wp.array[wp.transform],
    shape_source: wp.array[wp.uint64],
    shape_gap: wp.array[float],
    shape_base_gap: wp.array[float],
    pair_extension_cap: float,
    texture_sdf_table: wp.array[TextureSDFData],
    texture_sdf_cell_bounds: wp.array[TextureSDFCellBounds],
    mesh_edge_cluster_extents: wp.array[wp.vec4],
    shape_sdf_index: wp.array[wp.int32],
    mesh_edge_centers: wp.array[wp.vec4],
    shape_edge_range: wp.array[wp.vec2i],
    mesh_edge_trees: wp.array[MeshEdgeTree],
    edge_modes: wp.array[wp.int32],
    edge_mode_lists: wp.array[wp.vec2i],
    edge_mode_clusters: wp.array[wp.int32],
    edge_mode_cluster_count: wp.array[wp.int32],
    min_pair_count: int,
    total_num_blocks: int,
):
    """Mark the (pair, mode) combinations of mesh-mesh pairs whose edge search may accept an edge.

    ``edge_modes[2 * pair + mode]`` becomes 0 when the edge search of ``mode`` (the edges of
    shape ``pair[mode]`` against the SDF of the other shape) provably accepts no edge,
    and 1 otherwise. The global-reduce mesh-SDF kernel skips the unmarked modes and the
    load balancer gives a pair without any marked mode no block, so a pair of meshes whose
    boxes overlap but whose surfaces stay apart costs one warp here instead of a block's
    setup, cluster pass and edge cull there.

    Only the cluster walk over precomputed edges against a texture SDF is tested; every
    other search (edge tree, full walk, heightfields, mesh BVH SDFs) stays marked. A warp
    runs the same cluster gate and edge cull as the contact kernel, with the edge cull
    widened by a relative margin that covers their different rounding. A cluster the
    SDF's coarse-cell bounds in ``texture_sdf_cell_bounds``, given its box from
    ``mesh_edge_cluster_extents`` (either empty to skip), put out of reach
    (:func:`mesh_edge_cluster_above_texture_sdf`) tests no edge. Contacts are therefore unchanged.

    Without ``edge_mode_lists`` a warp stops at the first accepted edge. With them it
    walks on and appends the clusters holding an accepted edge to ``edge_mode_clusters``
    as one run, whose ``(start, count)`` goes to ``edge_mode_lists[2 * pair + mode]``;
    the contact kernel then walks only those clusters and skips its cluster gate. A mode
    with more listed clusters than a contact block walks at once, or with no room left
    in the shared list, gets a count of -1 and walks every cluster.

    The test only pays when the contact kernel's blocks each take more than one pair in
    turn; with at most ``min_pair_count`` pairs (its block count) they run side by side,
    so every mode stays marked without a test.
    """
    block_id, lane = wp.tid()
    pair_count = wp.min(shape_pairs_mesh_mesh_count[0], shape_pairs_mesh_mesh.shape[0])
    if pair_count <= min_pair_count:
        if lane == 0:
            for task in range(block_id, 2 * pair_count, total_num_blocks):
                edge_modes[task] = 1
                if edge_mode_lists.shape[0] > 0:
                    edge_mode_lists[task] = wp.vec2i(0, -1)
        return
    survivors = wp.tile_zeros(shape=MESH_MODE_CULL_BLOCK_DIM, dtype=int, storage="shared")
    hits = wp.tile_zeros(shape=MESH_SDF_BLOCK_DIM, dtype=int, storage="shared")
    list_start = wp.tile_zeros(shape=1, dtype=int, storage="shared")
    for task in range(block_id, 2 * pair_count, total_num_blocks):
        hit_count = int(0)
        listed = bool(False)
        pair_idx = task >> 1
        mode = task & 1
        pair_encoded = shape_pairs_mesh_mesh[pair_idx]
        marked = int(1)
        if (pair_encoded[0] & SHAPE_PAIR_HFIELD_BIT) == 0:
            shape_a = pair_encoded[0]
            shape_b = pair_encoded[1]
            tri_shape = shape_a if mode == 0 else shape_b
            sdf_shape = shape_b if mode == 0 else shape_a
            sdf_idx = shape_sdf_index[sdf_shape]
            cluster_set = int(-1)
            num_edges = int(0)
            if shape_source[tri_shape] != wp.uint64(0) and sdf_idx >= 0 and sdf_idx < texture_sdf_table.shape[0]:
                if texture_sdf_table[sdf_idx].coarse_texture.width > 0:
                    edge_range_tri = shape_edge_range[tri_shape]
                    num_edges = edge_range_tri[1]
                    if num_edges > MESH_SDF_BLOCK_DIM:
                        cluster_set = find_mesh_edge_tree(mesh_edge_trees, edge_range_tri[0])
            if cluster_set >= 0:
                texture_sdf = texture_sdf_table[sdf_idx]
                scale_data_tri = shape_data[tri_shape]
                scale_data_sdf = shape_data[sdf_shape]
                mesh_scale_tri = wp.vec3(scale_data_tri[0], scale_data_tri[1], scale_data_tri[2])
                sdf_scale = wp.vec3(scale_data_sdf[0], scale_data_sdf[1], scale_data_sdf[2])
                if texture_sdf.scale_baked:
                    sdf_scale = wp.vec3(1.0, 1.0, 1.0)
                X_mesh_to_sdf = wp.transform_multiply(
                    wp.transform_inverse(shape_transform[sdf_shape]), shape_transform[tri_shape]
                )
                inv_sdf_scale, min_sdf_scale = safe_sdf_scale_inverse(sdf_scale)
                edge_radius_scale = wp.max(
                    wp.max(wp.abs(inv_sdf_scale[0]), wp.abs(inv_sdf_scale[1])), wp.abs(inv_sdf_scale[2])
                ) * wp.max(wp.max(wp.abs(mesh_scale_tri[0]), wp.abs(mesh_scale_tri[1])), wp.abs(mesh_scale_tri[2]))
                pair_gap = speculative_pair_search_gap(
                    shape_gap[shape_a],
                    shape_gap[shape_b],
                    shape_base_gap[shape_a],
                    shape_base_gap[shape_b],
                    pair_extension_cap,
                )
                contact_threshold = mesh_search_envelope(pair_gap, scale_data_tri[3] + scale_data_sdf[3])
                threshold_unscaled = contact_threshold / min_sdf_scale
                sdf_lower = texture_sdf.sdf_box_lower
                sdf_upper = texture_sdf.sdf_box_upper
                tree_idx, cluster_set, _query = start_mesh_edge_tree_query(
                    mesh_edge_trees,
                    edge_range_tri,
                    sdf_lower,
                    sdf_upper,
                    threshold_unscaled,
                    inv_sdf_scale,
                    X_mesh_to_sdf,
                    mesh_scale_tri,
                    edge_radius_scale,
                )
                if tree_idx < 0 and cluster_set >= 0:
                    marked = int(0)
                    cluster_items = mesh_edge_trees[cluster_set].cluster_items
                    cluster_bounds = mesh_edge_trees[cluster_set].cluster_bounds
                    edge_start = edge_range_tri[0]
                    # Absolute linear part of the mesh-to-SDF map, for the clusters' boxes.
                    rotation = wp.quat_to_matrix(wp.transform_get_rotation(X_mesh_to_sdf))
                    abs_mesh_to_sdf = wp.mat33()
                    for row in range(3):
                        for col in range(3):
                            abs_mesh_to_sdf[row, col] = (
                                wp.abs(inv_sdf_scale[row]) * wp.abs(rotation[row, col]) * wp.abs(mesh_scale_tri[col])
                            )
                    num_clusters = (num_edges + wp.static(MESH_EDGE_CLUSTER_SIZE - 1)) >> MESH_EDGE_CLUSTER_SHIFT
                    cluster_window = int(0)
                    # Without a list the first accepted edge settles the mode; with one the
                    # walk goes on to list every cluster holding an accepted edge, until
                    # the list would overflow the contact block's cluster count.
                    listed = edge_mode_lists.shape[0] > 0
                    while cluster_window < num_clusters and (
                        marked == 0 or (listed and hit_count <= wp.static(MESH_SDF_BLOCK_DIM))
                    ):
                        cluster = cluster_window + lane
                        survives = False
                        if cluster < num_clusters:
                            bounds = cluster_bounds[edge_start + (cluster << MESH_EDGE_CLUSTER_SHIFT)]
                            survives = mesh_edge_cluster_near_sdf_box(
                                bounds,
                                mesh_scale_tri,
                                X_mesh_to_sdf,
                                inv_sdf_scale,
                                edge_radius_scale,
                                sdf_lower,
                                sdf_upper,
                                threshold_unscaled,
                            )
                            if (
                                survives
                                and sdf_idx < texture_sdf_cell_bounds.shape[0]
                                and mesh_edge_cluster_extents.shape[0] > 0
                            ):
                                survives = not mesh_edge_cluster_above_texture_sdf(
                                    bounds,
                                    mesh_edge_cluster_extents[edge_start + (cluster << MESH_EDGE_CLUSTER_SHIFT)],
                                    mesh_scale_tri,
                                    X_mesh_to_sdf,
                                    inv_sdf_scale,
                                    abs_mesh_to_sdf,
                                    edge_radius_scale,
                                    threshold_unscaled,
                                    texture_sdf,
                                    texture_sdf_cell_bounds[sdf_idx].cell_min,
                                )
                        flags = wp.tile(wp.where(survives, 1, 0))
                        slot = wp.tile_extract(wp.tile_scan_exclusive(flags), lane)
                        survivor_count = wp.tile_extract(wp.tile_sum(flags), 0)
                        wp.tile_scatter_masked(survivors, slot, cluster, survives)
                        s = int(0)
                        while s < survivor_count:
                            # Lane ``i`` tests edge ``i`` of two survivors at a time (32 edges per
                            # cluster), so their dependent loads overlap.
                            position = (wp.tile_extract(survivors, s) << MESH_EDGE_CLUSTER_SHIFT) + lane
                            position_next = num_edges
                            if s + 1 < survivor_count:
                                position_next = (wp.tile_extract(survivors, s + 1) << MESH_EDGE_CLUSTER_SHIFT) + lane
                            accept_first = mesh_edge_may_pass_texture_cull(
                                mesh_edge_centers,
                                cluster_items,
                                edge_start,
                                position,
                                num_edges,
                                mesh_scale_tri,
                                X_mesh_to_sdf,
                                inv_sdf_scale,
                                edge_radius_scale,
                                threshold_unscaled,
                                texture_sdf,
                            )
                            accept_next = mesh_edge_may_pass_texture_cull(
                                mesh_edge_centers,
                                cluster_items,
                                edge_start,
                                position_next,
                                num_edges,
                                mesh_scale_tri,
                                X_mesh_to_sdf,
                                inv_sdf_scale,
                                edge_radius_scale,
                                threshold_unscaled,
                                texture_sdf,
                            )
                            hit_first = wp.tile_extract(wp.tile_max(wp.tile(wp.where(accept_first, 1, 0))), 0)
                            hit_next = wp.tile_extract(wp.tile_max(wp.tile(wp.where(accept_next, 1, 0))), 0)
                            if hit_first > 0:
                                marked = int(1)
                                wp.tile_scatter_masked(
                                    hits,
                                    wp.min(hit_count, wp.static(MESH_SDF_BLOCK_DIM - 1)),
                                    wp.tile_extract(survivors, s),
                                    lane == 0,
                                )
                                hit_count += 1
                            if hit_next > 0:
                                marked = int(1)
                                wp.tile_scatter_masked(
                                    hits,
                                    wp.min(hit_count, wp.static(MESH_SDF_BLOCK_DIM - 1)),
                                    wp.tile_extract(survivors, s + 1),
                                    lane == 0,
                                )
                                hit_count += 1
                            s += 2
                        cluster_window += MESH_MODE_CULL_BLOCK_DIM
        # The clusters holding an accepted edge, in one contiguous run of the shared list.
        listing = wp.vec2i(0, -1)
        if listed and hit_count > 0 and hit_count <= wp.static(MESH_SDF_BLOCK_DIM):
            start = int(0)
            if lane == 0:
                start = wp.atomic_add(edge_mode_cluster_count, 0, hit_count)
            wp.tile_scatter_masked(list_start, 0, start, lane == 0)
            start = wp.tile_extract(list_start, 0)
            if start + hit_count <= edge_mode_clusters.shape[0]:
                listing = wp.vec2i(start, hit_count)
                for j in range(lane, hit_count, wp.static(MESH_MODE_CULL_BLOCK_DIM)):
                    edge_mode_clusters[start + j] = wp.tile_extract(hits, j)
        if lane == 0:
            edge_modes[task] = marked
            if edge_mode_lists.shape[0] > 0:
                edge_mode_lists[task] = listing


@wp.kernel(enable_backward=False)
def compute_block_counts_from_weights(
    total_weight_arr: wp.array[wp.int32],
    weights: wp.array[wp.int32],
    minimum_edges_per_block: wp.array[wp.int32],
    pair_count_arr: wp.array[int],
    max_pairs: int,
    target_blocks: int,
    block_counts: wp.array[wp.int32],
    total_num_threads: int,
):
    """Convert per-pair weights to block counts using adaptive load balancing.

    Reads the scalar total weight to compute the adaptive
    ``weight_per_block`` threshold, then assigns each active pair a block
    count proportional to its weight. A pair with a zero minimum budget per
    block gets no block.
    """
    pair_count = wp.min(pair_count_arr[0], max_pairs)
    for i in range(wp.tid(), pair_count, total_num_threads):
        total_weight = total_weight_arr[0]
        weight_per_block = int(total_weight)
        if target_blocks > 0 and total_weight > 0:
            weight_per_block = wp.max(minimum_edges_per_block[i], total_weight // target_blocks)

        w = int(weights[i])
        if minimum_edges_per_block[i] <= 0:
            blocks = 0
        elif weight_per_block > 0:
            blocks = wp.max(1, (w + weight_per_block - 1) // weight_per_block)
        else:
            blocks = 1
        block_counts[i] = wp.int32(blocks)


@wp.kernel(enable_backward=False)
def store_block_offsets_total(
    pair_count_arr: wp.array[int],
    max_pairs: int,
    total: wp.array[int],
    block_offsets: wp.array[wp.int32],
):
    """Store the block total after the active pairs' offsets, where the contact kernels look it up."""
    block_offsets[wp.max(wp.min(pair_count_arr[0], max_pairs), 0)] = wp.int32(total[0])


def scan_block_counts(
    pair_count_arr: wp.array[int],
    block_counts: wp.array[wp.int32],
    block_offsets: wp.array[wp.int32],
    scan_scratch: wp.array[wp.int64],
    scan_total: wp.array[int],
    device: str | None = None,
    record_tape: bool = True,
) -> None:
    """Exclusively scan the active pairs' block counts into ``block_offsets``, total included.

    The scan allocates nothing, so it can run inside any CUDA graph capture, including the
    conditional bodies of a collision schedule.
    """
    max_pairs = block_counts.shape[0] - 1
    scan_with_total(
        block_counts[:max_pairs], block_offsets[:max_pairs], pair_count_arr, scan_total, scratch=scan_scratch
    )
    wp.launch(
        store_block_offsets_total,
        dim=1,
        inputs=[pair_count_arr, max_pairs, scan_total],
        outputs=[block_offsets],
        device=device,
        record_tape=record_tape,
    )


def compute_mesh_mesh_block_offsets_scan(
    shape_pairs_mesh_mesh: wp.array[wp.vec2i],
    shape_pairs_mesh_mesh_count: wp.array[int],
    shape_data: wp.array[wp.vec4],
    shape_edge_range: wp.array[wp.vec2i],
    shape_heightfield_index: wp.array[wp.int32],
    heightfield_data: wp.array[HeightfieldData],
    shape_sdf_index: wp.array[wp.int32],
    texture_sdf_table: wp.array[TextureSDFData],
    mesh_edge_trees: wp.array[MeshEdgeTree],
    edge_modes: wp.array[wp.int32],
    target_blocks: int,
    block_offsets: wp.array[wp.int32],
    block_counts: wp.array[wp.int32],
    total_edge_count: wp.array[wp.int32],
    total_num_threads: int,
    scan_scratch: wp.array[wp.int64],
    scan_total: wp.array[int],
    device: str | None = None,
    record_tape: bool = True,
    min_edges_per_block: int = 2 * MESH_SDF_BLOCK_DIM,
) -> None:
    """Compute mesh-mesh block offsets using parallel kernels and an allocation-free scan.

    Runs a three-stage parallel pipeline: per-pair edge counts and scalar
    accumulation, adaptive block counts, then an exclusive scan into
    ``block_offsets`` (see :func:`scan_block_counts`). Pairs without a marked
    mode in ``edge_modes`` (see :func:`mark_mesh_mesh_edge_modes`; empty marks
    every mode) get no block.
    """
    n = block_counts.shape[0]
    launch_threads = min(n, total_num_threads)
    # Step 1: compute per-pair edge counts in parallel
    wp.launch(
        kernel=compute_mesh_mesh_edge_counts,
        dim=launch_threads,
        inputs=[
            shape_pairs_mesh_mesh,
            shape_pairs_mesh_mesh_count,
            shape_data,
            shape_edge_range,
            shape_heightfield_index,
            heightfield_data,
            shape_sdf_index,
            texture_sdf_table,
            mesh_edge_trees,
            edge_modes,
            min_edges_per_block,
            block_offsets,  # temporary per-pair work budgets until the final scan
            block_counts,  # reuse as temp storage for edge counts
            total_edge_count,
            launch_threads,
        ],
        device=device,
        record_tape=record_tape,
    )
    # Step 2: compute per-pair block counts using the scalar total.
    wp.launch(
        kernel=compute_block_counts_from_weights,
        dim=launch_threads,
        inputs=[
            total_edge_count,
            block_counts,  # still holds per-pair edge counts, including heightfield edges
            block_offsets,  # per-pair minimum edges per block from the first stage
            shape_pairs_mesh_mesh_count,
            shape_pairs_mesh_mesh.shape[0],
            target_blocks,
            block_counts,  # each pair's block count replaces its edge count
            launch_threads,
        ],
        device=device,
        record_tape=record_tape,
    )
    # Step 3: exclusive scan of block counts → block_offsets
    scan_block_counts(
        shape_pairs_mesh_mesh_count, block_counts, block_offsets, scan_scratch, scan_total, device, record_tape
    )


@wp.func
def _mesh_to_sdf_transform(mesh_pose: wp.transform, sdf_pose: wp.transform) -> wp.transform:
    """Compose the local transform without rotating large world offsets separately."""
    sdf_rotation = wp.transform_get_rotation(sdf_pose)
    delta = wp.transform_get_translation(mesh_pose) - wp.transform_get_translation(sdf_pose)
    rotation = wp.quat_inverse(sdf_rotation) * wp.transform_get_rotation(mesh_pose)
    return wp.transform(wp.quat_rotate_inv(sdf_rotation, delta), rotation)


@wp.func
def _mesh_bounds_overlap(
    pose_a: wp.transform,
    pose_b: wp.transform,
    lower_a: wp.vec3,
    upper_a: wp.vec3,
    lower_b: wp.vec3,
    upper_b: wp.vec3,
    clearance: float,
) -> bool:
    relative = _mesh_to_sdf_transform(pose_a, pose_b)
    center_a = wp.transform_point(relative, 0.5 * (lower_a + upper_a))
    center_b = 0.5 * (lower_b + upper_b)
    centered_a = wp.transform(center_a - center_b, wp.transform_get_rotation(relative))

    # Include local offsets in the roundoff bound before the centers cancel.
    size_a = wp.max(wp.max(wp.abs(lower_a), wp.abs(upper_a)))
    size_b = wp.max(wp.max(wp.abs(lower_b), wp.abs(upper_b)))
    magnitude = wp.max(size_a + size_b, wp.max(wp.abs(wp.transform_get_translation(relative))))
    padding = wp.max(clearance, 0.0) + 2.0e-6 * wp.max(magnitude, 1.0)
    return sat_box_intersection(
        centered_a,
        0.5 * (upper_a - lower_a) + wp.vec3(padding),
        wp.transform_identity(),
        0.5 * (upper_b - lower_b),
    )


@wp.func
def _mesh_sweep_may_contact(
    probe_pose: wp.transform,
    target_pose: wp.transform,
    probe_lower: wp.vec3,
    probe_upper: wp.vec3,
    target_lower: wp.vec3,
    target_upper: wp.vec3,
    displacement: wp.vec3,
    clearance: float,
    target_mesh: wp.handle,
) -> bool:
    """Check a translating unit-scale mesh bound against a closed unit-scale target."""
    relative = _mesh_to_sdf_transform(probe_pose, target_pose)
    center = wp.transform_point(relative, 0.5 * (probe_lower + probe_upper))
    half = 0.5 * (probe_upper - probe_lower)
    extent = (
        wp.abs(wp.transform_vector(relative, wp.vec3(half[0], 0.0, 0.0)))
        + wp.abs(wp.transform_vector(relative, wp.vec3(0.0, half[1], 0.0)))
        + wp.abs(wp.transform_vector(relative, wp.vec3(0.0, 0.0, half[2])))
    )
    local_displacement = wp.quat_rotate_inv(wp.transform_get_rotation(target_pose), displacement)
    # Bound roundoff before a local vertex offset cancels the relative origin.
    probe_size = wp.max(wp.max(wp.abs(probe_lower), wp.abs(probe_upper)))
    target_size = wp.max(wp.max(wp.abs(target_lower), wp.abs(target_upper)))
    origin = wp.transform_get_translation(relative)
    magnitude = wp.max(target_size, wp.max(wp.abs(origin) + wp.abs(local_displacement)) + 2.0 * probe_size)
    padding = wp.max(clearance, 0.0) + 2.0e-6 * wp.max(magnitude, 1.0)
    lower = center - extent
    upper = center + extent
    if check_aabb_overlap(lower, upper, padding, target_lower, target_upper, 0.0):
        # A box that starts inside the solid need not cross a triangle.
        return True
    if not check_aabb_sweep(lower, upper, target_lower, target_upper, padding, local_displacement):
        return False
    box_lower = wp.min(lower, lower + local_displacement) - wp.vec3(padding)
    box_upper = wp.max(upper, upper + local_displacement) + wp.vec3(padding)
    query = wp.mesh_query_aabb(target_mesh, box_lower, box_upper)
    face = int(0)
    return wp.mesh_query_aabb_next(query, face)


@lru_cache
def _create_contact_geometry_func(
    enable_heightfields: bool, use_texture_sdf_only: bool, use_identity_sdf_scale: bool, flat_pass: bool | None
):
    @wp.func
    def contact_geometry(
        dist_unscaled: float,
        point_unscaled: wp.vec3,
        texture_sdf: TextureSDFData,
        use_bvh_for_sdf: bool,
        sdf_is_hfield: bool,
        hfd_sdf: HeightfieldData,
        heightfield_elevations: wp.array[float],
        mesh_id_sdf: wp.handle,
        mesh_scale_sdf: wp.vec3,
        sdf_mesh_query_type: int,
        mesh_boundary_flags: wp.array[wp.uint8],
        sdf_boundary_start: int,
        sdf_scale: wp.vec3,
        inv_sdf_scale: wp.vec3,
        min_sdf_scale: float,
        X_sdf_ws: wp.transform,
    ) -> tuple[float, wp.vec3, wp.vec3, bool]:
        """Resolve the surface witnesses once the edge search accepts a candidate."""
        if wp.static(enable_heightfields) and sdf_is_hfield:
            dist_unscaled, direction_unscaled = sample_sdf_grad_heightfield(
                hfd_sdf, heightfield_elevations, point_unscaled
            )
        elif wp.static(not use_texture_sdf_only) and use_bvh_for_sdf:
            dist_unscaled, direction_unscaled = sample_sdf_grad_using_mesh(
                mesh_id_sdf,
                point_unscaled,
                _MESH_QUERY_MAX_DIST,
                sdf_mesh_query_type,
                mesh_boundary_flags,
                sdf_boundary_start,
            )
        else:
            # The search's hardware-filtered samples carry 8-bit interpolation weights,
            # which step the depth by 1/256 of a cell (over a millimetre in a coarse
            # cell). The accepted contact takes its depth from the float32 trilinear
            # interpolant, so a resting contact's depth follows the pose instead of
            # stepping between those levels.
            dist_unscaled = texture_sample_sdf(texture_sdf, point_unscaled)
            direction_unscaled = wp.vec3(0.0)
            far_hit = False
            if (
                dist_unscaled > 0.0
                and mesh_id_sdf != wp.uint64(0)
                and texture_sdf_is_far_field(texture_sdf, point_unscaled)
            ):
                # Outside the narrow band, which gap and speculative contacts can reach,
                # the coarse background grid is off by millimetres and tens of degrees,
                # so the witness comes from the mesh itself. The point is outside, and
                # the coarse value errs by less than a coarse cell diagonal, which
                # bounds the closest-point search.
                coarse_diagonal = 2.0 * texture_sdf.voxel_radius * texture_sdf.subgrid_size_f
                query = wp.mesh_query_point_no_sign(mesh_id_sdf, point_unscaled, dist_unscaled + coarse_diagonal)
                if query.result:
                    delta = point_unscaled - wp.mesh_eval_position(mesh_id_sdf, query.face, query.u, query.v)
                    far_dist = wp.length(delta)
                    if far_dist > 0.0:
                        far_hit = True
                        dist_unscaled = far_dist
                        direction_unscaled = delta / far_dist
            if not far_hit:
                direction_unscaled = texture_sample_sdf_grad_only_hw(texture_sdf, point_unscaled)
        if wp.static(use_identity_sdf_scale):
            dist = dist_unscaled
            direction = direction_unscaled
            point = point_unscaled
        else:
            dist, direction = scale_sdf_result_to_world(
                dist_unscaled, direction_unscaled, sdf_scale, inv_sdf_scale, min_sdf_scale
            )
            point = wp.cw_mul(point_unscaled, sdf_scale)
        flat = not sdf_is_hfield and not use_bvh_for_sdf and dist < 0.0 and wp.length_sq(direction_unscaled) < 1.0e-6
        if wp.static(flat_pass is not False) and flat:
            witness = _recover_flat_texture_contact(
                mesh_id_sdf,
                texture_sdf,
                point_unscaled,
                mesh_scale_sdf,
                dist_unscaled,
                sdf_mesh_query_type,
                mesh_boundary_flags,
                sdf_boundary_start,
            )
            if wp.length_sq(witness) > 0.0:
                direction = witness
                dist = -wp.length(witness)
        point_world = wp.transform_point(X_sdf_ws, point)

        direction_world = wp.transform_vector(X_sdf_ws, direction)
        direction_len_sq = wp.length_sq(direction_world)
        if direction_len_sq > 0.0:
            direction_world = direction_world * _sdf_rsqrt_rn(direction_len_sq)
        else:
            fallback_dir = point_world - wp.transform_get_translation(X_sdf_ws)
            fallback_len_sq = wp.length_sq(fallback_dir)
            if fallback_len_sq > 0.0:
                direction_world = fallback_dir * _sdf_rsqrt_rn(fallback_len_sq)
            else:
                direction_world = wp.vec3(0.0, 1.0, 0.0)

        return dist, point_world, direction_world, flat

    return contact_geometry


@lru_cache
def create_narrow_phase_process_mesh_mesh_contacts_kernel(
    writer_func: Any,
    enable_heightfields: bool = True,
    reduce_contacts: bool = False,
    speculative: bool = False,
    use_precomputed_edge_data: bool = False,
    use_texture_sdf_only: bool = False,
    use_identity_sdf_scale: bool = False,
    flat_pass: bool | None = None,
    use_edge_mode_lists: bool = False,
):
    """Create a mesh-mesh (or heightfield-mesh) SDF contact kernel.

    The edges of each shape in a pair are tested against the other shape's
    SDF, in two passes with the roles swapped.

    Args:
        writer_func: Contact writer function called for each generated contact.
        enable_heightfields: When False, heightfield code paths are compiled out.
        reduce_contacts: If True, return the variant that feeds the global
            contact reducer.
        speculative: Enable speculative contact admission.
        use_precomputed_edge_data: Read mesh edges from precomputed unscaled
            edge data instead of the mesh vertex and index buffers.
        use_texture_sdf_only: Use textures for the edge search when every mesh
            SDF has a texture representation. Flat interior samples can still
            use the mesh to recover their contact normal.
        use_identity_sdf_scale: Compile out SDF scale conversions; requires
            ``use_texture_sdf_only``.
        flat_pass: With split GPU reduction, process ordinary samples (False) or
            revisit blocks containing flat samples (True). None processes both together.
        use_edge_mode_lists: Compile in the cluster lists of
            :func:`mark_mesh_mesh_edge_modes`: a listed cluster-walk mode walks only
            the clusters listed for it. Without them the lists are ignored, so a
            pipeline that never launches that pass keeps its plain cluster walk.

    Returns:
        The mesh-SDF contact kernel, or its global-reduction variant when
        ``reduce_contacts`` is True.

    Raises:
        ValueError: If ``use_identity_sdf_scale`` is set without
            ``use_texture_sdf_only``.
    """
    if use_identity_sdf_scale and not use_texture_sdf_only:
        raise ValueError("identity SDF scale specialization requires texture-only SDFs")
    do_edge_sdf_collision = _create_sdf_contact_funcs(
        enable_heightfields, use_texture_sdf_only, texture_sample_sdf_hw, _texture_sample_sdf_hw_pair
    )
    sample_clamped = _texture_sample_sdf_hw_clamped
    # Differentiate the query cell directly. A finite-difference stencil can
    # cross adjacent cells and tilt a planar face normal near a mesh edge.
    get_mesh_edge_specialized = _create_mesh_edge_accessor_func(use_precomputed_edge_data)
    get_mesh_edge_bounding_sphere_specialized = _create_get_mesh_edge_bounding_sphere_func(use_precomputed_edge_data)

    contact_geometry = _create_contact_geometry_func(
        enable_heightfields, use_texture_sdf_only, use_identity_sdf_scale, flat_pass
    )

    # Derive a stable module name from the factory arguments so that
    # identical configurations share the compiled CUDA kernel.  This is
    # critical for deterministic contact generation: two CollisionPipeline
    # instances with the same writer_func must execute the exact same
    # compiled code, otherwise FMA-fusion or register-allocation
    # differences between independent JIT compilations can produce subtly
    # different floating-point results, breaking bit-exact reproducibility.
    _module = (
        f"sdf_contact_{writer_func.__name__}_{enable_heightfields}_{reduce_contacts}_"
        f"{speculative}_{use_precomputed_edge_data}_{use_texture_sdf_only}_{use_identity_sdf_scale}_"
        f"{flat_pass}"
    )

    wp.set_module_options(WARP_DETERMINISM_OFF, module=_module)

    @wp.kernel(enable_backward=False, module=_module)
    def mesh_sdf_collision_kernel(
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        texture_sdf_table: wp.array[TextureSDFData],
        shape_sdf_index: wp.array[wp.int32],
        shape_mesh_properties: wp.array[wp.int32],
        mesh_boundary_flags: wp.array[wp.uint8],
        shape_mesh_boundary_start: wp.array[wp.int32],
        shape_gap: wp.array[float],
        shape_base_gap: wp.array[float],
        shape_linear_velocity: wp.array[wp.vec3],
        shape_angular_velocity: wp.array[wp.vec3],
        collision_update_dt: float,
        max_speculative_extension: float,
        _shape_collision_aabb_lower: wp.array[wp.vec3],
        _shape_collision_aabb_upper: wp.array[wp.vec3],
        _shape_voxel_resolution: wp.array[wp.vec3i],
        shape_pairs_mesh_mesh: wp.array[wp.vec2i],
        shape_pairs_mesh_mesh_count: wp.array[int],
        recovery: MeshRecoveryData,
        shape_heightfield_index: wp.array[wp.int32],
        heightfield_data: wp.array[HeightfieldData],
        heightfield_elevations: wp.array[wp.float32],
        mesh_edge_indices: wp.array[wp.vec2i],
        mesh_edge_centers: wp.array[wp.vec4],
        mesh_edge_halves: wp.array[wp.vec4],
        shape_edge_range: wp.array[wp.vec2i],
        mesh_edge_trees: wp.array[MeshEdgeTree],
        edge_cluster_scratch: wp.array[wp.int32],
        writer_data: Any,
        total_num_blocks: int,
    ):
        """Process mesh-mesh and mesh-heightfield collisions using SDF-based detection."""
        block_id, t = wp.tid()

        pair_count = wp.min(shape_pairs_mesh_mesh_count[0], shape_pairs_mesh_mesh.shape[0])

        edge_stack = wp.tile_stack(capacity=STACK_CAPACITY, dtype=EdgeCullResult)
        # ``progress[0]`` is the next edge index the upcoming cooperative
        # culling pass should start from (a high-water mark, not a count):
        # each thread ``t`` evaluates ``progress[0] + t`` and the counter
        # advances by ``wp.block_dim()`` per pass.
        progress = wp.tile_zeros(shape=1, dtype=int, storage="shared")

        # Strided loop over pairs
        for pair_idx in range(block_id, pair_count, total_num_blocks):
            pair_encoded = shape_pairs_mesh_mesh[pair_idx]
            if pair_was_recovered(recovery, pair_encoded):
                continue
            shape_a = pair_encoded[0]
            shape_b = pair_encoded[1]
            if wp.static(enable_heightfields):
                has_hfield = (shape_a & SHAPE_PAIR_HFIELD_BIT) != 0
                shape_a = shape_a & SHAPE_PAIR_INDEX_MASK
            else:
                has_hfield = False

            base_gap_sum = shape_base_gap[shape_a] + shape_base_gap[shape_b]
            if wp.static(speculative):
                gap_sum = speculative_pair_search_gap(
                    shape_gap[shape_a],
                    shape_gap[shape_b],
                    shape_base_gap[shape_a],
                    shape_base_gap[shape_b],
                    max_speculative_extension,
                )
            else:
                gap_sum = shape_gap[shape_a] + shape_gap[shape_b]

            for mode in range(2):
                tri_shape = shape_a if mode == 0 else shape_b
                sdf_shape = shape_b if mode == 0 else shape_a

                if wp.static(enable_heightfields):
                    tri_is_hfield = has_hfield and mode == 0
                    sdf_is_hfield = has_hfield and mode == 1
                else:
                    tri_is_hfield = False
                    sdf_is_hfield = False
                tri_type = GeoType.HFIELD if tri_is_hfield else GeoType.MESH

                mesh_id_tri = shape_source[tri_shape]
                mesh_id_sdf = shape_source[sdf_shape]

                # Edge carriers need a mesh source unless they are heightfields.
                if not tri_is_hfield and not mesh_id_tri:
                    continue

                hfd_tri = HeightfieldData()
                hfd_sdf = HeightfieldData()
                if wp.static(enable_heightfields):
                    if tri_is_hfield:
                        hfd_tri = heightfield_data[shape_heightfield_index[tri_shape]]
                    if sdf_is_hfield:
                        hfd_sdf = heightfield_data[shape_heightfield_index[sdf_shape]]
                sdf_mesh_query_type = resolve_mesh_sign_method(shape_mesh_properties[sdf_shape])
                sdf_boundary_start = shape_mesh_boundary_start[sdf_shape]

                # SDF availability: heightfields always use on-the-fly evaluation
                use_bvh_for_sdf = False
                if not sdf_is_hfield:
                    sdf_idx = shape_sdf_index[sdf_shape]
                    if wp.static(not use_texture_sdf_only):
                        use_bvh_for_sdf = sdf_idx < 0 or sdf_idx >= texture_sdf_table.shape[0]
                        if not use_bvh_for_sdf:
                            use_bvh_for_sdf = texture_sdf_table[sdf_idx].coarse_texture.width == 0
                        if use_bvh_for_sdf and not mesh_id_sdf:
                            continue

                scale_data_tri = shape_data[tri_shape]
                scale_data_sdf = shape_data[sdf_shape]
                mesh_scale_tri = wp.vec3(scale_data_tri[0], scale_data_tri[1], scale_data_tri[2])
                mesh_scale_sdf = wp.vec3(scale_data_sdf[0], scale_data_sdf[1], scale_data_sdf[2])

                X_tri_ws = shape_transform[tri_shape]
                X_sdf_ws = shape_transform[sdf_shape]

                # Determine sdf_scale for the SDF query.
                # Heightfields always use scale=identity, since SDF is directly sampled
                # from elevation grid. For texture SDF, override to identity when scale
                # is already baked. For BVH fallback, use the shape scale.
                texture_sdf = TextureSDFData()
                if sdf_is_hfield:
                    sdf_scale = wp.vec3(1.0, 1.0, 1.0)
                else:
                    if not use_bvh_for_sdf:
                        texture_sdf = texture_sdf_table[sdf_idx]
                    if wp.static(use_identity_sdf_scale):
                        sdf_scale = wp.vec3(1.0, 1.0, 1.0)
                    else:
                        sdf_scale = mesh_scale_sdf
                        if not use_bvh_for_sdf and texture_sdf.scale_baked:
                            sdf_scale = wp.vec3(1.0, 1.0, 1.0)

                X_mesh_to_sdf = _mesh_to_sdf_transform(X_tri_ws, X_sdf_ws)

                triangle_mesh_margin = scale_data_tri[3]
                sdf_mesh_margin = scale_data_sdf[3]

                if wp.static(use_identity_sdf_scale):
                    inv_sdf_scale = wp.vec3(1.0, 1.0, 1.0)
                    min_sdf_scale = float(1.0)
                    edge_radius_scale = float(1.0)
                else:
                    inv_sdf_scale, min_sdf_scale = safe_sdf_scale_inverse(sdf_scale)
                    edge_radius_scale = wp.max(
                        wp.max(wp.abs(inv_sdf_scale[0]), wp.abs(inv_sdf_scale[1])), wp.abs(inv_sdf_scale[2])
                    )

                # Precomputed edge radii are unscaled; max|scale| keeps their bounding spheres conservative.
                edge_radius_scale *= wp.max(
                    wp.max(wp.abs(mesh_scale_tri[0]), wp.abs(mesh_scale_tri[1])), wp.abs(mesh_scale_tri[2])
                )
                margin_sum = triangle_mesh_margin + sdf_mesh_margin
                contact_threshold = mesh_search_envelope(gap_sum, margin_sum)
                contact_threshold_unscaled = contact_threshold / min_sdf_scale
                use_texture_sdf_for_search = False
                texture_voxel_radius = float(0.0)
                if wp.static(enable_heightfields):
                    if not sdf_is_hfield and not use_bvh_for_sdf:
                        use_texture_sdf_for_search = True
                        texture_voxel_radius = texture_sdf.voxel_radius
                elif not use_bvh_for_sdf:
                    use_texture_sdf_for_search = True
                    texture_voxel_radius = texture_sdf.voxel_radius
                search_precision_unscaled = mesh_sdf_contact_search_precision(
                    margin_sum,
                    min_sdf_scale,
                    texture_voxel_radius,
                    use_texture_sdf_for_search,
                )

                edge_range_tri = shape_edge_range[tri_shape]
                num_edges = get_edge_count(tri_type, edge_range_tri, hfd_tri)

                # Required barrier before the reset: a warp still evaluating the
                # previous pass's exit test would otherwise read the new value,
                # re-enter that loop, and spin, because only thread 0 advances
                # ``progress``.
                wp.tile_stack_clear(edge_stack)
                wp.tile_scatter_masked(progress, 0, 0, t == 0)

                sdf_is_heightfield = sdf_is_hfield
                sdf_aabb_lower = texture_sdf.sdf_box_lower
                sdf_aabb_upper = texture_sdf.sdf_box_upper

                # Against a texture SDF, a large edge set the SDF box covers little of
                # visits only the edges its tree reports near the box (a superset of
                # the edges the cull below accepts) instead of walking all of them.
                edge_tree_idx = int(-1)
                cluster_set = int(-1)
                edge_query = ImplicitBvhAabbQuery()
                if not tri_is_hfield and not sdf_is_hfield and not use_bvh_for_sdf:
                    edge_tree_idx, cluster_set, edge_query = start_mesh_edge_tree_query(
                        mesh_edge_trees,
                        edge_range_tri,
                        sdf_aabb_lower,
                        sdf_aabb_upper,
                        contact_threshold_unscaled,
                        inv_sdf_scale,
                        X_mesh_to_sdf,
                        mesh_scale_tri,
                        edge_radius_scale,
                    )

                # Other edge sets the SDF box covers little of walk only the edges of
                # their clusters whose bounding spheres pass the SDF box gate of the
                # cull below (a superset of the edges it accepts); the rest walk all
                # edges (see ``mesh_edge_set_coverage``).
                cluster_items = mesh_edge_trees[wp.max(cluster_set, 0)].cluster_items
                cluster_bounds = mesh_edge_trees[wp.max(cluster_set, 0)].cluster_bounds
                cluster_window = int(0)
                cluster_stop = int(0)
                edge_end = num_edges
                if cluster_set >= 0:
                    cluster_stop = (num_edges + wp.static(MESH_EDGE_CLUSTER_SIZE - 1)) >> MESH_EDGE_CLUSTER_SHIFT
                    edge_end = int(0)

                # Tree-backed edge sets: expand the query's overlapping nodes breadth-first
                # until the frontier would outgrow the block, then lane ``l`` walks frontier
                # subtree ``l`` alone. The walks visit every hit of the query once and
                # run side by side, instead of every lane stepping through all hits in turn.
                walk_root = int(0)
                if edge_tree_idx >= 0:
                    edge_tree = mesh_edge_trees[edge_tree_idx].tree
                    frontier_row = block_id * wp.block_dim()
                    if t == 0:
                        edge_cluster_scratch[frontier_row] = 1
                    frontier_count = wp.where(edge_query.node > 0, 1, 0)
                    # Barrier: the root entry is visible.
                    wp.tile_stack_clear(edge_stack)
                    expanding = bool(True)
                    while expanding and frontier_count > 0 and 2 * frontier_count <= wp.block_dim():
                        node = int(0)
                        if t < frontier_count:
                            node = edge_cluster_scratch[frontier_row + t]
                        internal = node > 0 and node < edge_tree.leaf_base
                        # Leaves stay; internal nodes give way to their overlapping children.
                        first = node
                        keep_first = node > 0 and not internal
                        keep_second = bool(False)
                        if internal:
                            first = 2 * node
                            keep_first = implicit_bvh_node_overlaps(
                                edge_tree, first, edge_query.lower, edge_query.upper
                            )
                            keep_second = implicit_bvh_node_overlaps(
                                edge_tree, first + 1, edge_query.lower, edge_query.upper
                            )
                        expanding = wp.tile_extract(wp.tile_max(wp.tile(wp.where(internal, 1, 0))), 0) > 0
                        # Entries keep lane order, so every block of the pair builds the same
                        # frontier and the blocks split it exactly.
                        kept = wp.tile(wp.where(keep_first, 1, 0) + wp.where(keep_second, 1, 0))
                        offsets = wp.tile_scan_exclusive(kept)
                        offset = wp.tile_extract(offsets, t)
                        frontier_count = wp.tile_extract(wp.tile_sum(kept), 0)
                        # Barrier: every lane has read its node before the row is rewritten.
                        wp.tile_stack_clear(edge_stack)
                        if keep_first:
                            edge_cluster_scratch[frontier_row + offset] = first
                            offset += 1
                        if keep_second:
                            edge_cluster_scratch[frontier_row + offset] = first + 1
                        # Barrier: the new row is visible before the next round reads it.
                        wp.tile_stack_clear(edge_stack)
                    walk_entry = t
                    if walk_entry < frontier_count:
                        walk_root = edge_cluster_scratch[frontier_row + walk_entry]
                    edge_query.node = walk_root
                    # Barrier: the scratch row is read before any later reuse.
                    wp.tile_stack_clear(edge_stack)

                # Cooperative edge-culling + processing. Each outer
                # iteration (a) fills the tile stack with up to
                # ``block_dim`` accepted edges via cooperative pushes,
                # (b) fully drains the stack, processing every accepted
                # edge through ``do_edge_sdf_collision``, and
                # (c) clears the stack (already empty), a uniformly-called
                # block barrier before the exit test. Thread 0 alone
                # writes ``progress`` and every warp reads it, so each
                # write must follow a barrier after the last reads: the
                # push before each advance, and the clear before the reset
                # at the start of each pass. Draining is essential: a single
                # ``tile_stack_pop`` only removes ``block_dim`` items, so
                # if the inner push loop overshot (the push gate caps
                # pre-push count at ``block_dim - 1`` but the cooperative
                # push itself adds up to ``block_dim`` more) the
                # remainder must be popped before we advance the progress
                # counter — otherwise those edges would be silently
                # dropped by the trailing ``tile_stack_clear``.
                # This block is duplicated in
                # ``mesh_sdf_collision_global_reduce_kernel`` (different
                # edge range and contact writer) — keep the two in sync.
                while wp.tile_extract(progress, 0) < edge_end or cluster_window < cluster_stop:
                    capacity = wp.block_dim()
                    if wp.tile_extract(progress, 0) >= edge_end:
                        # The stack is empty here. Gather the next window's clusters
                        # that pass the SDF box gate into this block's scratch row;
                        # survivor ``i // MESH_EDGE_CLUSTER_SIZE`` then backs virtual
                        # edge ``i``. Keep in sync with the global-reduce twin.
                        cluster = cluster_window + t
                        survives = False
                        if cluster < cluster_stop:
                            survives = mesh_edge_cluster_near_sdf_box(
                                cluster_bounds[edge_range_tri[0] + (cluster << MESH_EDGE_CLUSTER_SHIFT)],
                                mesh_scale_tri,
                                X_mesh_to_sdf,
                                inv_sdf_scale,
                                edge_radius_scale,
                                sdf_aabb_lower,
                                sdf_aabb_upper,
                                contact_threshold_unscaled,
                            )
                        cluster_entry = EdgeCullResult()
                        cluster_entry.edge_idx = cluster
                        slot = wp.tile_stack_push(edge_stack, cluster_entry, survives)
                        if slot >= 0:
                            edge_cluster_scratch[block_id * capacity + slot] = cluster
                        edge_end = wp.tile_stack_count(edge_stack) << MESH_EDGE_CLUSTER_SHIFT
                        cluster_window += capacity
                        # Barrier: the scratch row is visible and every lane has read
                        # the old progress before it is reset.
                        wp.tile_stack_clear(edge_stack)
                        wp.tile_scatter_masked(progress, 0, 0, t == 0)
                    while wp.tile_extract(progress, 0) < edge_end and wp.tile_stack_count(edge_stack) < capacity:
                        base_edge_idx = wp.tile_extract(progress, 0)
                        edge_idx = base_edge_idx + t
                        next_progress = base_edge_idx + capacity
                        if edge_tree_idx >= 0:
                            edge_idx = num_edges
                            if edge_query.node != 0:
                                edge_query = implicit_bvh_query_aabb_next_in_subtree(
                                    mesh_edge_trees[edge_tree_idx].tree, edge_query, walk_root
                                )
                                if edge_query.item >= 0:
                                    edge_idx = edge_query.item
                            walking = wp.tile_max(wp.tile(wp.where(edge_query.node != 0, 1, 0)))
                            next_progress = wp.where(wp.tile_extract(walking, 0) > 0, base_edge_idx, num_edges)
                        edge_valid = edge_idx < edge_end
                        if cluster_set >= 0:
                            edge_idx, edge_valid = clustered_mesh_edge(
                                cluster_items,
                                edge_range_tri[0],
                                num_edges,
                                edge_cluster_scratch,
                                block_id * capacity,
                                edge_idx,
                                edge_valid,
                            )
                        add_edge = False
                        midpoint_sdf = float(0.0)

                        if edge_valid:
                            if wp.static(enable_heightfields):
                                if tri_type == GeoType.HFIELD:
                                    v0_scaled, v1_scaled = get_edge_from_heightfield(
                                        hfd_tri, heightfield_elevations, X_mesh_to_sdf, edge_idx
                                    )
                                    v0_cull = wp.cw_mul(v0_scaled, inv_sdf_scale)
                                    v1_cull = wp.cw_mul(v1_scaled, inv_sdf_scale)
                                    bsphere_center, bsphere_radius = get_edge_bounding_sphere(v0_cull, v1_cull)
                                else:
                                    bsphere_center, bsphere_radius = get_mesh_edge_bounding_sphere_specialized(
                                        mesh_id_tri,
                                        mesh_edge_indices,
                                        mesh_edge_centers,
                                        edge_range_tri,
                                        mesh_scale_tri,
                                        X_mesh_to_sdf,
                                        inv_sdf_scale,
                                        edge_radius_scale,
                                        edge_idx,
                                    )
                            else:
                                bsphere_center, bsphere_radius = get_mesh_edge_bounding_sphere_specialized(
                                    mesh_id_tri,
                                    mesh_edge_indices,
                                    mesh_edge_centers,
                                    edge_range_tri,
                                    mesh_scale_tri,
                                    X_mesh_to_sdf,
                                    inv_sdf_scale,
                                    edge_radius_scale,
                                    edge_idx,
                                )

                            threshold = bsphere_radius + contact_threshold_unscaled

                            if wp.static(enable_heightfields) and sdf_is_heightfield:
                                midpoint_sdf = sample_sdf_heightfield(hfd_sdf, heightfield_elevations, bsphere_center)
                                add_edge = midpoint_sdf <= threshold
                            elif wp.static(not use_texture_sdf_only) and use_bvh_for_sdf:
                                midpoint_sdf = sample_mesh_sdf_for_culling(
                                    mesh_id_sdf,
                                    bsphere_center,
                                    _SDF_QUERY_RADIUS_SLACK * threshold,
                                    sdf_mesh_query_type,
                                    mesh_boundary_flags,
                                    sdf_boundary_start,
                                    mesh_scale_sdf,
                                    _shape_collision_aabb_lower[sdf_shape],
                                    _shape_collision_aabb_upper[sdf_shape],
                                )
                                add_edge = midpoint_sdf <= threshold
                            else:
                                culling_radius = threshold
                                clamped = wp.min(wp.max(bsphere_center, sdf_aabb_lower), sdf_aabb_upper)
                                aabb_dist_sq = wp.length_sq(bsphere_center - clamped)
                                if aabb_dist_sq > culling_radius * culling_radius:
                                    add_edge = False
                                else:
                                    diff_mag = float(0.0)
                                    if aabb_dist_sq > 0.0:
                                        diff_mag = wp.sqrt(aabb_dist_sq)
                                    midpoint_sdf = wp.static(sample_clamped)(texture_sdf, clamped, diff_mag)
                                    add_edge = midpoint_sdf <= culling_radius

                        cull_result = EdgeCullResult()
                        cull_result.edge_idx = edge_idx
                        cull_result.midpoint_sdf = midpoint_sdf
                        wp.tile_stack_push(edge_stack, cull_result, add_edge)
                        wp.tile_scatter_masked(progress, 0, next_progress, t == 0)

                    # Drain the stack completely. ``tile_stack_pop`` only
                    # removes up to ``block_dim`` items per call, so we
                    # loop until empty — a single pop followed by
                    # ``tile_stack_clear`` would silently discard any
                    # accepted edges that overflowed the prior push. The
                    # trailing ``tile_stack_clear`` (after this drain) then
                    # acts only as a barrier; see the comment block above
                    # the outer ``while``.
                    while wp.tile_stack_count(edge_stack) > 0:
                        popped, edge_slot = wp.tile_stack_pop(edge_stack)
                        my_edge_idx = popped.edge_idx
                        cached_sdf_val = popped.midpoint_sdf
                        has_edge = edge_slot >= 0

                        if has_edge:
                            corner_ownership = int(0)
                            if wp.static(enable_heightfields):
                                if tri_type == GeoType.HFIELD:
                                    v0s, v1s = get_edge_from_heightfield(
                                        hfd_tri,
                                        heightfield_elevations,
                                        X_mesh_to_sdf,
                                        my_edge_idx,
                                    )
                                else:
                                    v0s, v1s, corner_ownership = get_mesh_edge_specialized(
                                        mesh_id_tri,
                                        mesh_edge_indices,
                                        mesh_edge_centers,
                                        mesh_edge_halves,
                                        edge_range_tri,
                                        mesh_scale_tri,
                                        X_mesh_to_sdf,
                                        my_edge_idx,
                                    )
                            else:
                                v0s, v1s, corner_ownership = get_mesh_edge_specialized(
                                    mesh_id_tri,
                                    mesh_edge_indices,
                                    mesh_edge_centers,
                                    mesh_edge_halves,
                                    edge_range_tri,
                                    mesh_scale_tri,
                                    X_mesh_to_sdf,
                                    my_edge_idx,
                                )
                            v0 = wp.cw_mul(v0s, inv_sdf_scale)
                            v1 = wp.cw_mul(v1s, inv_sdf_scale)

                            dist_unscaled, point_unscaled, best_endpoint = do_edge_sdf_collision(
                                texture_sdf,
                                mesh_id_sdf,
                                v0,
                                v1,
                                cached_sdf_val,
                                use_bvh_for_sdf,
                                sdf_mesh_query_type,
                                mesh_boundary_flags,
                                sdf_boundary_start,
                                sdf_is_hfield,
                                hfd_sdf,
                                heightfield_elevations,
                                search_precision_unscaled,
                                corner_ownership,
                            )

                            # Gap may widen the edge cull enough to find
                            # SDF minima that the inner contact shell would
                            # not have considered. Those rows are useful as
                            # separated detections, but an alleged inner
                            # contact must still pass the inner cull implied
                            # by a 1-Lipschitz signed distance field.
                            dist_approx = dist_unscaled * min_sdf_scale
                            bsphere_center_inner, bsphere_radius_inner = get_edge_bounding_sphere(v0, v1)
                            inner_cull_consistent = mesh_sdf_contact_passes_inner_cull_consistency(
                                dist_approx,
                                margin_sum,
                                cached_sdf_val,
                                bsphere_center_inner,
                                bsphere_radius_inner,
                                sdf_aabb_lower,
                                sdf_aabb_upper,
                                min_sdf_scale,
                                use_texture_sdf_for_search,
                            )
                            owns_endpoint = (
                                best_endpoint == 0 or corner_ownership == 0 or (corner_ownership & best_endpoint) != 0
                            )
                            if dist_approx <= contact_threshold and inner_cull_consistent and owns_endpoint:
                                dist, point_world, direction_world, _flat = contact_geometry(
                                    dist_unscaled,
                                    point_unscaled,
                                    texture_sdf,
                                    use_bvh_for_sdf,
                                    sdf_is_hfield,
                                    hfd_sdf,
                                    heightfield_elevations,
                                    mesh_id_sdf,
                                    mesh_scale_sdf,
                                    sdf_mesh_query_type,
                                    mesh_boundary_flags,
                                    sdf_boundary_start,
                                    sdf_scale,
                                    inv_sdf_scale,
                                    min_sdf_scale,
                                    X_sdf_ws,
                                )
                                contact_normal = -direction_world if mode == 0 else direction_world
                                triangle_mesh_margin = shape_data[shape_a][3]
                                sdf_mesh_margin = shape_data[shape_b][3]

                                contact_data = ContactData()
                                contact_data.contact_point_center = point_world - 0.5 * dist * direction_world
                                contact_data.contact_normal_a_to_b = contact_normal
                                contact_data.contact_distance = dist
                                contact_data.radius_eff_a = 0.0
                                contact_data.radius_eff_b = 0.0
                                contact_data.margin_a = triangle_mesh_margin
                                contact_data.margin_b = sdf_mesh_margin
                                contact_data.shape_a = shape_a
                                contact_data.shape_b = shape_b
                                if wp.static(speculative):
                                    contact_data.gap_sum = base_gap_sum
                                else:
                                    contact_data.gap_sum = gap_sum
                                contact_data.sort_sub_key = (my_edge_idx << 2) | (mode << 1)

                                writer_func(contact_data, writer_data, -1)

                    # Cooperative reset before the next outer iteration.
                    # The drain loop above already left the stack empty,
                    # so this serves as a uniformly-called barrier that
                    # pairs with the inner push loop and matches the
                    # original ``push -> pop -> clear`` pattern that
                    # empirically avoided a deadlock in deterministic
                    # mesh-mesh scenes (see
                    # ``example_basic_shapes6_determinism``). The reset of
                    # ``progress`` relies on the barrier before it.
                    wp.tile_stack_clear(edge_stack)

    # Return early if contact reduction is disabled
    if not reduce_contacts:
        return mesh_sdf_collision_kernel

    # =========================================================================
    # Global reduction variant: uses hashtable instead of shared-memory reduction.
    # Same block_offsets load balancing and shared-memory triangle selection,
    # but contacts are written directly to global buffer + hashtable.
    # =========================================================================

    # The tiled launch provides exactly ``total_num_blocks`` blocks and the
    # kernel strides those blocks over all active combinations itself.
    wp.set_module_options(WARP_DETERMINISM_OFF, module=_module)

    @wp.kernel(enable_backward=False, launch_bounds=(MESH_SDF_BLOCK_DIM, 4), grid_stride=False, module=_module)
    def mesh_sdf_collision_global_reduce_kernel(
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        texture_sdf_table: wp.array[TextureSDFData],
        shape_sdf_index: wp.array[wp.int32],
        shape_mesh_properties: wp.array[wp.int32],
        mesh_boundary_flags: wp.array[wp.uint8],
        shape_mesh_boundary_start: wp.array[wp.int32],
        shape_gap: wp.array[float],
        shape_base_gap: wp.array[float],
        shape_linear_velocity: wp.array[wp.vec3],
        shape_angular_velocity: wp.array[wp.vec3],
        collision_update_dt: float,
        max_speculative_extension: float,
        shape_collision_aabb_lower: wp.array[wp.vec3],
        shape_collision_aabb_upper: wp.array[wp.vec3],
        shape_voxel_resolution: wp.array[wp.vec3i],
        shape_pairs_mesh_mesh: wp.array[wp.vec2i],
        shape_pairs_mesh_mesh_count: wp.array[int],
        recovery: MeshRecoveryData,
        shape_heightfield_index: wp.array[wp.int32],
        heightfield_data: wp.array[HeightfieldData],
        heightfield_elevations: wp.array[wp.float32],
        mesh_edge_indices: wp.array[wp.vec2i],
        mesh_edge_centers: wp.array[wp.vec4],
        mesh_edge_halves: wp.array[wp.vec4],
        shape_edge_range: wp.array[wp.vec2i],
        mesh_edge_trees: wp.array[MeshEdgeTree],
        edge_modes: wp.array[wp.int32],
        edge_mode_lists: wp.array[wp.vec2i],
        edge_mode_clusters: wp.array[wp.int32],
        edge_cluster_scratch: wp.array[wp.int32],
        block_offsets: wp.array[wp.int32],
        flat_blocks: wp.array[int],
        flat_edges: wp.array[wp.vec3i],
        reducer_data: GlobalContactReducerData,
        total_num_blocks: int,
    ):
        """Process mesh-mesh collisions with global hashtable contact reduction.

        Same load balancing and triangle selection as the thread-block reduce kernel,
        but contacts are written directly to the global buffer and registered in the
        hashtable inline, matching thread-block reduction contact quality:

        - Midpoint-centered position for spatial extreme projection
        - Fixed beta threshold (0.0001 m)
        - Tri-shape AABB for voxel computation (alternates per mode)
        """
        block_id, t = wp.tid()
        # Flat samples: the ordinary pass lists them per block as (combo, mode, edge), and
        # the flat pass revisits only the listed edges; a block whose list overflows
        # replays all of its edges.
        flat_count = int(0)
        if wp.static(flat_pass is True):
            flat_count = flat_blocks[block_id]
            if flat_count == 0:
                return
        elif wp.static(flat_pass is False):
            # The first cooperative edge-stack clear synchronizes the block
            # before any lane can mark it for replay.
            if t == 0:
                flat_blocks[block_id] = 0
        flat_capacity = flat_edges.shape[0] // total_num_blocks
        flat_list_mode = flat_count > 0 and flat_count <= flat_capacity
        pair_count = wp.min(shape_pairs_mesh_mesh_count[0], shape_pairs_mesh_mesh.shape[0])
        total_combos = block_offsets[pair_count]

        edge_stack = wp.tile_stack(capacity=STACK_CAPACITY, dtype=EdgeCullResult)
        # ``progress[0]`` is the next edge index the upcoming cooperative
        # culling pass should start from (a high-water mark, not a count):
        # each thread ``t`` evaluates ``progress[0] + t`` and the counter
        # advances by ``wp.block_dim()`` per pass.
        progress = wp.tile_zeros(shape=1, dtype=int, storage="shared")

        for combo_idx in range(block_id, total_combos, total_num_blocks):
            lo = int(0)
            hi = int(pair_count)
            while lo < hi:
                mid = (lo + hi) // 2
                if block_offsets[mid + 1] <= combo_idx:
                    lo = mid + 1
                else:
                    hi = mid
            pair_idx = int(lo)
            pair_encoded = shape_pairs_mesh_mesh[pair_idx]
            if pair_was_recovered(recovery, pair_encoded):
                continue
            pair_block_start = block_offsets[pair_idx]
            block_in_pair = combo_idx - pair_block_start
            blocks_for_pair = block_offsets[pair_idx + 1] - pair_block_start
            shape_a = pair_encoded[0]
            shape_b = pair_encoded[1]
            if wp.static(enable_heightfields):
                has_hfield = (shape_a & SHAPE_PAIR_HFIELD_BIT) != 0
                shape_a = shape_a & SHAPE_PAIR_INDEX_MASK
            else:
                has_hfield = False

            base_gap_sum = shape_base_gap[shape_a] + shape_base_gap[shape_b]
            if wp.static(speculative):
                gap_sum = speculative_pair_search_gap(
                    shape_gap[shape_a],
                    shape_gap[shape_b],
                    shape_base_gap[shape_a],
                    shape_base_gap[shape_b],
                    max_speculative_extension,
                )
            else:
                gap_sum = shape_gap[shape_a] + shape_gap[shape_b]

            for mode in range(2):
                # A mode whose edge search provably accepts nothing (see
                # ``mark_mesh_mesh_edge_modes``) is skipped by the whole block.
                if edge_modes.shape[0] > 0:
                    if edge_modes[2 * pair_idx + mode] == 0:
                        continue
                tri_shape = shape_a if mode == 0 else shape_b
                sdf_shape = shape_b if mode == 0 else shape_a

                if wp.static(enable_heightfields):
                    tri_is_hfield = has_hfield and mode == 0
                    sdf_is_hfield = has_hfield and mode == 1
                else:
                    tri_is_hfield = False
                    sdf_is_hfield = False
                tri_type = GeoType.HFIELD if tri_is_hfield else GeoType.MESH

                mesh_id_tri = shape_source[tri_shape]
                mesh_id_sdf = shape_source[sdf_shape]

                if not tri_is_hfield and not mesh_id_tri:
                    continue

                hfd_tri = HeightfieldData()
                hfd_sdf = HeightfieldData()
                if wp.static(enable_heightfields):
                    if tri_is_hfield:
                        hfd_tri = heightfield_data[shape_heightfield_index[tri_shape]]
                    if sdf_is_hfield:
                        hfd_sdf = heightfield_data[shape_heightfield_index[sdf_shape]]
                sdf_mesh_query_type = resolve_mesh_sign_method(shape_mesh_properties[sdf_shape])
                sdf_boundary_start = shape_mesh_boundary_start[sdf_shape]

                use_bvh_for_sdf = False
                if not sdf_is_hfield:
                    sdf_idx = shape_sdf_index[sdf_shape]
                    if wp.static(not use_texture_sdf_only):
                        use_bvh_for_sdf = sdf_idx < 0 or sdf_idx >= texture_sdf_table.shape[0]
                        if not use_bvh_for_sdf:
                            use_bvh_for_sdf = texture_sdf_table[sdf_idx].coarse_texture.width == 0
                        if use_bvh_for_sdf and not mesh_id_sdf:
                            continue

                scale_data_tri = shape_data[tri_shape]
                scale_data_sdf = shape_data[sdf_shape]
                mesh_scale_tri = wp.vec3(scale_data_tri[0], scale_data_tri[1], scale_data_tri[2])
                mesh_scale_sdf = wp.vec3(scale_data_sdf[0], scale_data_sdf[1], scale_data_sdf[2])

                # Keep the search transforms distinct from the accepted-contact
                # export transforms below so they do not stay live across the
                # edge search and increase register spills.
                X_tri_ws_search = shape_transform[tri_shape]
                X_sdf_ws_search = shape_transform[sdf_shape]

                texture_sdf = TextureSDFData()
                if sdf_is_hfield:
                    sdf_scale = wp.vec3(1.0, 1.0, 1.0)
                else:
                    if not use_bvh_for_sdf:
                        texture_sdf = texture_sdf_table[sdf_idx]
                    if wp.static(use_identity_sdf_scale):
                        sdf_scale = wp.vec3(1.0, 1.0, 1.0)
                    else:
                        sdf_scale = mesh_scale_sdf
                        if not use_bvh_for_sdf and texture_sdf.scale_baked:
                            sdf_scale = wp.vec3(1.0, 1.0, 1.0)

                X_mesh_to_sdf = _mesh_to_sdf_transform(X_tri_ws_search, X_sdf_ws_search)

                triangle_mesh_margin = scale_data_tri[3]
                sdf_mesh_margin = scale_data_sdf[3]

                if wp.static(use_identity_sdf_scale):
                    inv_sdf_scale = wp.vec3(1.0, 1.0, 1.0)
                    min_sdf_scale = float(1.0)
                    edge_radius_scale = float(1.0)
                else:
                    inv_sdf_scale, min_sdf_scale = safe_sdf_scale_inverse(sdf_scale)
                    edge_radius_scale = wp.max(
                        wp.max(wp.abs(inv_sdf_scale[0]), wp.abs(inv_sdf_scale[1])), wp.abs(inv_sdf_scale[2])
                    )

                # Precomputed edge radii are unscaled; max|scale| keeps their bounding spheres conservative.
                edge_radius_scale *= wp.max(
                    wp.max(wp.abs(mesh_scale_tri[0]), wp.abs(mesh_scale_tri[1])), wp.abs(mesh_scale_tri[2])
                )
                margin_sum = triangle_mesh_margin + sdf_mesh_margin
                contact_threshold = mesh_search_envelope(gap_sum, margin_sum)
                contact_threshold_unscaled = contact_threshold / min_sdf_scale
                use_texture_sdf_for_search = False
                texture_voxel_radius = float(0.0)
                if wp.static(enable_heightfields):
                    if not sdf_is_hfield and not use_bvh_for_sdf:
                        use_texture_sdf_for_search = True
                        texture_voxel_radius = texture_sdf.voxel_radius
                elif not use_bvh_for_sdf:
                    use_texture_sdf_for_search = True
                    texture_voxel_radius = texture_sdf.voxel_radius
                search_precision_unscaled = mesh_sdf_contact_search_precision(
                    margin_sum,
                    min_sdf_scale,
                    texture_voxel_radius,
                    use_texture_sdf_for_search,
                )

                edge_range_tri = shape_edge_range[tri_shape]
                num_edges = get_edge_count(tri_type, edge_range_tri, hfd_tri)
                sdf_aabb_lower = texture_sdf.sdf_box_lower
                sdf_aabb_upper = texture_sdf.sdf_box_upper

                # Tree-backed edge sets: see ``mesh_sdf_collision_kernel``. The pair's
                # blocks split the subtrees of the query frontier (below).
                edge_tree_idx = int(-1)
                cluster_set = int(-1)
                edge_query = ImplicitBvhAabbQuery()
                if not tri_is_hfield and not sdf_is_hfield and not use_bvh_for_sdf:
                    edge_tree_idx, cluster_set, edge_query = start_mesh_edge_tree_query(
                        mesh_edge_trees,
                        edge_range_tri,
                        sdf_aabb_lower,
                        sdf_aabb_upper,
                        contact_threshold_unscaled,
                        inv_sdf_scale,
                        X_mesh_to_sdf,
                        mesh_scale_tri,
                        edge_radius_scale,
                    )
                # Or walk the clusters near the SDF box, or every edge; see
                # ``mesh_sdf_collision_kernel``. The pair's blocks split the clusters.
                cluster_items = mesh_edge_trees[wp.max(cluster_set, 0)].cluster_items
                cluster_bounds = mesh_edge_trees[wp.max(cluster_set, 0)].cluster_bounds
                cluster_window = int(0)
                cluster_stop = int(0)
                list_offset = int(-1)
                if edge_tree_idx >= 0:
                    edge_start = int(0)
                    edge_end = num_edges
                elif cluster_set >= 0:
                    num_clusters = (num_edges + wp.static(MESH_EDGE_CLUSTER_SIZE - 1)) >> MESH_EDGE_CLUSTER_SHIFT
                    # A listed mode walks only the clusters the mode pass found holding an
                    # accepted edge; they passed the same cluster gate there.
                    if wp.static(use_edge_mode_lists):
                        if edge_mode_lists.shape[0] > 0:
                            cluster_list = edge_mode_lists[2 * pair_idx + mode]
                            if cluster_list[1] >= 0:
                                list_offset = cluster_list[0]
                                num_clusters = cluster_list[1]
                    cluster_chunk = (num_clusters + blocks_for_pair - 1) // blocks_for_pair
                    cluster_window = block_in_pair * cluster_chunk
                    cluster_stop = wp.min(cluster_window + cluster_chunk, num_clusters)
                    edge_start = int(0)
                    edge_end = int(0)
                else:
                    chunk_size = (num_edges + blocks_for_pair - 1) // blocks_for_pair
                    edge_start = block_in_pair * chunk_size
                    edge_end = wp.min(edge_start + chunk_size, num_edges)
                if flat_list_mode:
                    # Walk this block's flat list; entries of other combos and modes are skipped.
                    edge_tree_idx = -1
                    cluster_set = -1
                    cluster_stop = 0
                    edge_start = 0
                    edge_end = flat_count

                # Barrier before the reset; see ``mesh_sdf_collision_kernel``.
                wp.tile_stack_clear(edge_stack)
                wp.tile_scatter_masked(progress, 0, edge_start, t == 0)

                # Tree-backed edge sets: expand the query's overlapping nodes breadth-first
                # until the frontier would outgrow the block; the pair's blocks take turns
                # over its entries, and each lane walks the subtree of one entry alone. The
                # walks visit every hit of the query once and run side by side, instead of
                # every lane stepping through all hits in turn.
                walk_root = int(0)
                if edge_tree_idx >= 0:
                    edge_tree = mesh_edge_trees[edge_tree_idx].tree
                    frontier_row = block_id * wp.block_dim()
                    if t == 0:
                        edge_cluster_scratch[frontier_row] = 1
                    frontier_count = wp.where(edge_query.node > 0, 1, 0)
                    # Barrier: the root entry is visible.
                    wp.tile_stack_clear(edge_stack)
                    expanding = bool(True)
                    while expanding and frontier_count > 0 and 2 * frontier_count <= wp.block_dim():
                        node = int(0)
                        if t < frontier_count:
                            node = edge_cluster_scratch[frontier_row + t]
                        internal = node > 0 and node < edge_tree.leaf_base
                        # Leaves stay; internal nodes give way to their overlapping children.
                        first = node
                        keep_first = node > 0 and not internal
                        keep_second = bool(False)
                        if internal:
                            first = 2 * node
                            keep_first = implicit_bvh_node_overlaps(
                                edge_tree, first, edge_query.lower, edge_query.upper
                            )
                            keep_second = implicit_bvh_node_overlaps(
                                edge_tree, first + 1, edge_query.lower, edge_query.upper
                            )
                        expanding = wp.tile_extract(wp.tile_max(wp.tile(wp.where(internal, 1, 0))), 0) > 0
                        # Entries keep lane order, so every block of the pair builds the same
                        # frontier and the blocks split it exactly.
                        kept = wp.tile(wp.where(keep_first, 1, 0) + wp.where(keep_second, 1, 0))
                        offsets = wp.tile_scan_exclusive(kept)
                        offset = wp.tile_extract(offsets, t)
                        frontier_count = wp.tile_extract(wp.tile_sum(kept), 0)
                        # Barrier: every lane has read its node before the row is rewritten.
                        wp.tile_stack_clear(edge_stack)
                        if keep_first:
                            edge_cluster_scratch[frontier_row + offset] = first
                            offset += 1
                        if keep_second:
                            edge_cluster_scratch[frontier_row + offset] = first + 1
                        # Barrier: the new row is visible before the next round reads it.
                        wp.tile_stack_clear(edge_stack)
                    walk_entry = t * blocks_for_pair + block_in_pair
                    if walk_entry < frontier_count:
                        walk_root = edge_cluster_scratch[frontier_row + walk_entry]
                    edge_query.node = walk_root
                    # Barrier: the scratch row is read before any later reuse.
                    wp.tile_stack_clear(edge_stack)

                sdf_is_heightfield = sdf_is_hfield

                # Cooperative edge-culling + processing. See the matching
                # loop in ``mesh_sdf_collision_kernel`` for the invariant
                # discussion; the drain-until-empty pop is essential so
                # that edges overflowing the prior push are not silently
                # dropped. Keep this block in sync with its twin.
                while wp.tile_extract(progress, 0) < edge_end or cluster_window < cluster_stop:
                    capacity = wp.block_dim()
                    if wp.tile_extract(progress, 0) >= edge_end:
                        # The stack is empty here. Gather the next window's clusters
                        # that pass the SDF box gate into this block's scratch row;
                        # survivor ``i // MESH_EDGE_CLUSTER_SIZE`` then backs virtual
                        # edge ``i``.
                        cluster = cluster_window + t
                        survives = False
                        listed_cluster = bool(False)
                        if wp.static(use_edge_mode_lists):
                            listed_cluster = list_offset >= 0
                        if cluster < cluster_stop and listed_cluster:
                            cluster = edge_mode_clusters[list_offset + cluster]
                            survives = True
                        elif cluster < cluster_stop:
                            survives = mesh_edge_cluster_near_sdf_box(
                                cluster_bounds[edge_range_tri[0] + (cluster << MESH_EDGE_CLUSTER_SHIFT)],
                                mesh_scale_tri,
                                X_mesh_to_sdf,
                                inv_sdf_scale,
                                edge_radius_scale,
                                sdf_aabb_lower,
                                sdf_aabb_upper,
                                contact_threshold_unscaled,
                            )
                        cluster_entry = EdgeCullResult()
                        cluster_entry.edge_idx = cluster
                        slot = wp.tile_stack_push(edge_stack, cluster_entry, survives)
                        if slot >= 0:
                            edge_cluster_scratch[block_id * capacity + slot] = cluster
                        edge_end = wp.tile_stack_count(edge_stack) << MESH_EDGE_CLUSTER_SHIFT
                        cluster_window += capacity
                        # Barrier: the scratch row is visible and every lane has read
                        # the old progress before it is reset.
                        wp.tile_stack_clear(edge_stack)
                        wp.tile_scatter_masked(progress, 0, 0, t == 0)
                    while wp.tile_extract(progress, 0) < edge_end and wp.tile_stack_count(edge_stack) < capacity:
                        base_edge_idx = wp.tile_extract(progress, 0)
                        edge_idx = base_edge_idx + t
                        next_progress = base_edge_idx + capacity
                        if edge_tree_idx >= 0:
                            edge_idx = edge_end
                            if edge_query.node != 0:
                                edge_query = implicit_bvh_query_aabb_next_in_subtree(
                                    mesh_edge_trees[edge_tree_idx].tree, edge_query, walk_root
                                )
                                if edge_query.item >= 0:
                                    edge_idx = edge_query.item
                            walking = wp.tile_max(wp.tile(wp.where(edge_query.node != 0, 1, 0)))
                            next_progress = wp.where(wp.tile_extract(walking, 0) > 0, base_edge_idx, edge_end)
                        edge_valid = edge_idx < edge_end
                        if cluster_set >= 0:
                            edge_idx, edge_valid = clustered_mesh_edge(
                                cluster_items,
                                edge_range_tri[0],
                                num_edges,
                                edge_cluster_scratch,
                                block_id * capacity,
                                edge_idx,
                                edge_valid,
                            )
                        if flat_list_mode and edge_valid:
                            entry = flat_edges[block_id * flat_capacity + edge_idx]
                            edge_valid = entry[0] == combo_idx and entry[1] == mode
                            edge_idx = entry[2]
                        add_edge = False
                        midpoint_sdf = float(0.0)

                        if edge_valid:
                            if wp.static(enable_heightfields):
                                if tri_type == GeoType.HFIELD:
                                    v0_scaled, v1_scaled = get_edge_from_heightfield(
                                        hfd_tri, heightfield_elevations, X_mesh_to_sdf, edge_idx
                                    )
                                    v0_cull = wp.cw_mul(v0_scaled, inv_sdf_scale)
                                    v1_cull = wp.cw_mul(v1_scaled, inv_sdf_scale)
                                    bsphere_center, bsphere_radius = get_edge_bounding_sphere(v0_cull, v1_cull)
                                else:
                                    bsphere_center, bsphere_radius = get_mesh_edge_bounding_sphere_specialized(
                                        mesh_id_tri,
                                        mesh_edge_indices,
                                        mesh_edge_centers,
                                        edge_range_tri,
                                        mesh_scale_tri,
                                        X_mesh_to_sdf,
                                        inv_sdf_scale,
                                        edge_radius_scale,
                                        edge_idx,
                                    )
                            else:
                                bsphere_center, bsphere_radius = get_mesh_edge_bounding_sphere_specialized(
                                    mesh_id_tri,
                                    mesh_edge_indices,
                                    mesh_edge_centers,
                                    edge_range_tri,
                                    mesh_scale_tri,
                                    X_mesh_to_sdf,
                                    inv_sdf_scale,
                                    edge_radius_scale,
                                    edge_idx,
                                )

                            threshold = bsphere_radius + contact_threshold_unscaled

                            if wp.static(enable_heightfields) and sdf_is_heightfield:
                                midpoint_sdf = sample_sdf_heightfield(hfd_sdf, heightfield_elevations, bsphere_center)
                                add_edge = midpoint_sdf <= threshold
                            elif wp.static(not use_texture_sdf_only) and use_bvh_for_sdf:
                                midpoint_sdf = sample_mesh_sdf_for_culling(
                                    mesh_id_sdf,
                                    bsphere_center,
                                    _SDF_QUERY_RADIUS_SLACK * threshold,
                                    sdf_mesh_query_type,
                                    mesh_boundary_flags,
                                    sdf_boundary_start,
                                    mesh_scale_sdf,
                                    shape_collision_aabb_lower[sdf_shape],
                                    shape_collision_aabb_upper[sdf_shape],
                                )
                                add_edge = midpoint_sdf <= threshold
                            else:
                                culling_radius = threshold
                                clamped = wp.min(wp.max(bsphere_center, sdf_aabb_lower), sdf_aabb_upper)
                                aabb_dist_sq = wp.length_sq(bsphere_center - clamped)
                                if aabb_dist_sq > culling_radius * culling_radius:
                                    add_edge = False
                                else:
                                    diff_mag = float(0.0)
                                    if aabb_dist_sq > 0.0:
                                        diff_mag = wp.sqrt(aabb_dist_sq)
                                    midpoint_sdf = wp.static(sample_clamped)(texture_sdf, clamped, diff_mag)
                                    add_edge = midpoint_sdf <= culling_radius

                        cull_result = EdgeCullResult()
                        cull_result.edge_idx = edge_idx
                        cull_result.midpoint_sdf = midpoint_sdf
                        wp.tile_stack_push(edge_stack, cull_result, add_edge)
                        wp.tile_scatter_masked(progress, 0, next_progress, t == 0)

                    # Drain the stack completely — see the matching loop
                    # in ``mesh_sdf_collision_kernel`` for why a single
                    # pop would silently drop overflowed accepted edges.
                    # The trailing ``tile_stack_clear`` then acts only as
                    # a barrier (see that same comment block).
                    while wp.tile_stack_count(edge_stack) > 0:
                        popped, edge_slot = wp.tile_stack_pop(edge_stack)
                        my_edge_idx = popped.edge_idx
                        cached_sdf_val = popped.midpoint_sdf
                        has_edge = edge_slot >= 0

                        if has_edge:
                            corner_ownership = int(0)
                            if wp.static(enable_heightfields):
                                if tri_type == GeoType.HFIELD:
                                    v0s, v1s = get_edge_from_heightfield(
                                        hfd_tri,
                                        heightfield_elevations,
                                        X_mesh_to_sdf,
                                        my_edge_idx,
                                    )
                                else:
                                    v0s, v1s, corner_ownership = get_mesh_edge_specialized(
                                        mesh_id_tri,
                                        mesh_edge_indices,
                                        mesh_edge_centers,
                                        mesh_edge_halves,
                                        edge_range_tri,
                                        mesh_scale_tri,
                                        X_mesh_to_sdf,
                                        my_edge_idx,
                                    )
                            else:
                                v0s, v1s, corner_ownership = get_mesh_edge_specialized(
                                    mesh_id_tri,
                                    mesh_edge_indices,
                                    mesh_edge_centers,
                                    mesh_edge_halves,
                                    edge_range_tri,
                                    mesh_scale_tri,
                                    X_mesh_to_sdf,
                                    my_edge_idx,
                                )
                            v0 = wp.cw_mul(v0s, inv_sdf_scale)
                            v1 = wp.cw_mul(v1s, inv_sdf_scale)

                            dist_unscaled, point_unscaled, best_endpoint = do_edge_sdf_collision(
                                texture_sdf,
                                mesh_id_sdf,
                                v0,
                                v1,
                                cached_sdf_val,
                                use_bvh_for_sdf,
                                sdf_mesh_query_type,
                                mesh_boundary_flags,
                                sdf_boundary_start,
                                sdf_is_hfield,
                                hfd_sdf,
                                heightfield_elevations,
                                search_precision_unscaled,
                                corner_ownership,
                            )

                            # Gap may widen the edge cull enough to find
                            # SDF minima that the inner contact shell would
                            # not have considered. Those rows are useful as
                            # separated detections, but an alleged inner
                            # contact must still pass the inner cull implied
                            # by a 1-Lipschitz signed distance field.
                            dist_approx = dist_unscaled * min_sdf_scale
                            bsphere_center_inner, bsphere_radius_inner = get_edge_bounding_sphere(v0, v1)
                            inner_cull_consistent = mesh_sdf_contact_passes_inner_cull_consistency(
                                dist_approx,
                                margin_sum,
                                cached_sdf_val,
                                bsphere_center_inner,
                                bsphere_radius_inner,
                                sdf_aabb_lower,
                                sdf_aabb_upper,
                                min_sdf_scale,
                                use_texture_sdf_for_search,
                            )
                            owns_endpoint = (
                                best_endpoint == 0 or corner_ownership == 0 or (corner_ownership & best_endpoint) != 0
                            )
                            if dist_approx <= contact_threshold and inner_cull_consistent and owns_endpoint:
                                X_tri_ws = shape_transform[tri_shape]
                                X_sdf_ws = shape_transform[sdf_shape]
                                dist, point_world, direction_world, flat = contact_geometry(
                                    dist_unscaled,
                                    point_unscaled,
                                    texture_sdf,
                                    use_bvh_for_sdf,
                                    sdf_is_hfield,
                                    hfd_sdf,
                                    heightfield_elevations,
                                    mesh_id_sdf,
                                    mesh_scale_sdf,
                                    sdf_mesh_query_type,
                                    mesh_boundary_flags,
                                    sdf_boundary_start,
                                    sdf_scale,
                                    inv_sdf_scale,
                                    min_sdf_scale,
                                    X_sdf_ws,
                                )
                                if wp.static(flat_pass is False) and flat:
                                    flat_slot = wp.atomic_add(flat_blocks, block_id, 1)
                                    if flat_slot < flat_capacity:
                                        flat_edges[block_id * flat_capacity + flat_slot] = wp.vec3i(
                                            combo_idx, mode, my_edge_idx
                                        )
                                if wp.static(flat_pass is None) or flat == wp.static(flat_pass is True):
                                    contact_normal = -direction_world if mode == 0 else direction_world
                                    contact_center = point_world - 0.5 * dist * direction_world
                                    # Both directions share the pair's voxel slots, so both
                                    # index them in one frame and grid: the smaller shape's.
                                    voxel_shape = pair_voxel_shape(
                                        shape_a, shape_b, shape_collision_aabb_lower, shape_collision_aabb_upper
                                    )
                                    X_voxel_ws = shape_transform[voxel_shape]
                                    position_local_voxel = wp.quat_rotate_inv(
                                        wp.transform_get_rotation(X_voxel_ws),
                                        point_world - wp.transform_get_translation(X_voxel_ws),
                                    )
                                    midpoint = (
                                        wp.transform_get_translation(X_tri_ws) + wp.transform_get_translation(X_sdf_ws)
                                    ) * 0.5
                                    inner_spatial_depth = margin_sum
                                    if use_texture_sdf_for_search:
                                        inner_spatial_depth += wp.min(
                                            texture_voxel_radius * min_sdf_scale, base_gap_sum
                                        )
                                    regular_gap = gap_sum
                                    spatial_priority_depth = inner_spatial_depth
                                    if wp.static(speculative):
                                        # Keep velocity-expanded search candidates out of the regular
                                        # normal bins and favor penetrating points in the spatial slots.
                                        regular_gap = base_gap_sum
                                        spatial_priority_depth = margin_sum
                                    contact_id = _export_and_reduce_contact_centered_two_spatial_depths(
                                        shape_a,
                                        shape_b,
                                        contact_center,
                                        contact_normal,
                                        dist,
                                        (my_edge_idx << 2) | (mode << 1),
                                        contact_center - midpoint,
                                        spatial_priority_depth,
                                        inner_spatial_depth,
                                        dist - margin_sum <= regular_gap,
                                        position_local_voxel,
                                        shape_collision_aabb_lower[voxel_shape],
                                        shape_collision_aabb_upper[voxel_shape],
                                        shape_voxel_resolution[voxel_shape],
                                        reducer_data,
                                    )
                                    if wp.static(speculative):
                                        if dist >= inner_spatial_depth:
                                            export_and_reduce_predictive_contact(
                                                shape_a,
                                                shape_b,
                                                contact_center,
                                                contact_normal,
                                                dist,
                                                margin_sum,
                                                0.0,
                                                0.0,
                                                (my_edge_idx << 2) | (mode << 1),
                                                shape_transform,
                                                shape_linear_velocity,
                                                shape_angular_velocity,
                                                collision_update_dt,
                                                max_speculative_extension,
                                                contact_id,
                                                reducer_data,
                                            )

                    # Cooperative reset before the next outer iteration —
                    # see the matching ``tile_stack_clear`` call in
                    # ``mesh_sdf_collision_kernel``.
                    wp.tile_stack_clear(edge_stack)

    return mesh_sdf_collision_global_reduce_kernel


# Mesh-SDF waves: a cull kernel lists surviving edges in a fixed-size list and a
# search kernel takes one per thread; a device loop repeats both until done.
# Each cull warp reserves exactly a chunk's survivors and stops at the first
# chunk that does not fit, recording its reservation in ``fill_limit``.
# Reservations only grow, so every slot below ``fill_limit`` is written.

# Edges per lane per chunk, sampled together to hide latency.
MESH_SDF_WAVE_LANE_EDGES = 8
MESH_SDF_WAVE_CHUNK_EDGES = 32 * MESH_SDF_WAVE_LANE_EDGES
_wave_lane_veci = wp.types.vector(length=MESH_SDF_WAVE_LANE_EDGES, dtype=wp.int32)
_wave_lane_vecf = wp.types.vector(length=MESH_SDF_WAVE_LANE_EDGES, dtype=wp.float32)


@wp.struct
class MeshSdfWaveData:
    chunk_offsets: wp.array[wp.int32]
    # Next chunk of each cull warp.
    resume: wp.array[wp.int32]
    # (mesh-mesh pair, edge << 1 | direction)
    edge: wp.array[wp.vec2i]
    midpoint_sdf: wp.array[float]
    capacity: int
    count: wp.array[wp.int32]
    fill_limit: wp.array[wp.int32]
    active: wp.array[wp.int32]
    # Slots of accepted edges; their search minimum (distance, edge parameter) is stored in place.
    hits: wp.array[wp.int32]
    hit_count: wp.array[wp.int32]
    hit_t: wp.array[float]
    # Slots of flat contacts, replayed with mesh-based recovery.
    flat: wp.array[wp.int32]
    flat_count: wp.array[wp.int32]
    flat_capacity: int


@wp.struct
class _WavePairSetup:
    shape_a: int
    shape_b: int
    tri_shape: int
    sdf_shape: int
    mesh_id_tri: wp.uint64
    mesh_id_sdf: wp.uint64
    texture_sdf: TextureSDFData
    mesh_scale_tri: wp.vec3
    mesh_scale_sdf: wp.vec3
    sdf_scale: wp.vec3
    X_mesh_to_sdf: wp.transform
    inv_sdf_scale: wp.vec3
    min_sdf_scale: float
    edge_radius_scale: float
    margin_sum: float
    gap_sum: float
    base_gap_sum: float
    contact_threshold: float


@wp.func
def _wave_find_pair(chunk_offsets: wp.array[wp.int32], pair_count: int, chunk: int) -> int:
    lo = int(0)
    hi = int(pair_count)
    while lo < hi:
        mid = (lo + hi) // 2
        if chunk_offsets[mid + 1] <= chunk:
            lo = mid + 1
        else:
            hi = mid
    return lo


@lru_cache
def _create_wave_pair_setup(use_identity_sdf_scale: bool):
    @wp.func
    def wave_pair_setup(
        pair: wp.vec2i,
        mode: int,
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        texture_sdf_table: wp.array[TextureSDFData],
        shape_sdf_index: wp.array[wp.int32],
        shape_gap: wp.array[float],
        shape_base_gap: wp.array[float],
    ) -> _WavePairSetup:
        # Must match the fused kernel's texture-SDF setup for identical contacts.
        s = _WavePairSetup()
        s.shape_a = pair[0]
        s.shape_b = pair[1]
        s.tri_shape = s.shape_a if mode == 0 else s.shape_b
        s.sdf_shape = s.shape_b if mode == 0 else s.shape_a
        s.mesh_id_tri = shape_source[s.tri_shape]
        s.mesh_id_sdf = shape_source[s.sdf_shape]
        s.texture_sdf = texture_sdf_table[shape_sdf_index[s.sdf_shape]]
        scale_data_tri = shape_data[s.tri_shape]
        scale_data_sdf = shape_data[s.sdf_shape]
        s.mesh_scale_tri = wp.vec3(scale_data_tri[0], scale_data_tri[1], scale_data_tri[2])
        s.mesh_scale_sdf = wp.vec3(scale_data_sdf[0], scale_data_sdf[1], scale_data_sdf[2])
        if wp.static(use_identity_sdf_scale):
            s.sdf_scale = wp.vec3(1.0, 1.0, 1.0)
        else:
            s.sdf_scale = s.mesh_scale_sdf
            if s.texture_sdf.scale_baked:
                s.sdf_scale = wp.vec3(1.0, 1.0, 1.0)
        s.X_mesh_to_sdf = _mesh_to_sdf_transform(shape_transform[s.tri_shape], shape_transform[s.sdf_shape])
        if wp.static(use_identity_sdf_scale):
            s.inv_sdf_scale = wp.vec3(1.0, 1.0, 1.0)
            s.min_sdf_scale = 1.0
            edge_radius_scale = float(1.0)
        else:
            inv_sdf_scale, min_sdf_scale = safe_sdf_scale_inverse(s.sdf_scale)
            s.inv_sdf_scale = inv_sdf_scale
            s.min_sdf_scale = min_sdf_scale
            edge_radius_scale = wp.max(
                wp.max(wp.abs(inv_sdf_scale[0]), wp.abs(inv_sdf_scale[1])), wp.abs(inv_sdf_scale[2])
            )
        m = s.mesh_scale_tri
        s.edge_radius_scale = edge_radius_scale * wp.max(wp.max(wp.abs(m[0]), wp.abs(m[1])), wp.abs(m[2]))
        s.margin_sum = scale_data_tri[3] + scale_data_sdf[3]
        s.gap_sum = shape_gap[s.shape_a] + shape_gap[s.shape_b]
        s.base_gap_sum = shape_base_gap[s.shape_a] + shape_base_gap[s.shape_b]
        s.contact_threshold = mesh_search_envelope(s.gap_sum, s.margin_sum)
        return s

    return wave_pair_setup


@lru_cache
def create_mesh_sdf_wave_cull_kernel(use_precomputed_edge_data: bool, use_identity_sdf_scale: bool):
    pair_setup = _create_wave_pair_setup(use_identity_sdf_scale)
    get_edge_sphere = _create_get_mesh_edge_bounding_sphere_func(use_precomputed_edge_data)
    module = f"sdf_contact_wave_cull_{use_precomputed_edge_data}_{use_identity_sdf_scale}"
    wp.set_module_options(WARP_DETERMINISM_OFF, module=module)

    @wp.kernel(enable_backward=False, module=module)
    def mesh_sdf_wave_cull_kernel(
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        texture_sdf_table: wp.array[TextureSDFData],
        shape_sdf_index: wp.array[wp.int32],
        shape_gap: wp.array[float],
        shape_base_gap: wp.array[float],
        shape_pairs_mesh_mesh: wp.array[wp.vec2i],
        shape_pairs_mesh_mesh_count: wp.array[int],
        mesh_edge_indices: wp.array[wp.vec2i],
        mesh_edge_centers: wp.array[wp.vec4],
        shape_edge_range: wp.array[wp.vec2i],
        wave: MeshSdfWaveData,
    ):
        warp, lane = wp.tid()
        n_warps = wave.resume.shape[0]
        pair_count = wp.min(shape_pairs_mesh_mesh_count[0], shape_pairs_mesh_mesh.shape[0])
        total_chunks = wave.chunk_offsets[pair_count]
        per_warp = (total_chunks + n_warps - 1) // n_warps
        chunk = wave.resume[warp]
        chunk_end = wp.min((warp + 1) * per_warp, total_chunks)
        if chunk >= chunk_end:
            return
        pair_idx = _wave_find_pair(wave.chunk_offsets, pair_count, chunk)
        base_tile = wp.tile_zeros(shape=1, dtype=int, storage="shared")
        while chunk < chunk_end:
            while wave.chunk_offsets[pair_idx + 1] <= chunk:
                pair_idx += 1
            pair = shape_pairs_mesh_mesh[pair_idx]
            local = chunk - wave.chunk_offsets[pair_idx]
            chunks_a = (shape_edge_range[pair[0]][1] + wp.static(MESH_SDF_WAVE_CHUNK_EDGES - 1)) // wp.static(
                MESH_SDF_WAVE_CHUNK_EDGES
            )
            mode = int(0)
            if local >= chunks_a:
                mode = 1
                local -= chunks_a
            setup = pair_setup(
                pair,
                mode,
                shape_data,
                shape_transform,
                shape_source,
                texture_sdf_table,
                shape_sdf_index,
                shape_gap,
                shape_base_gap,
            )
            edge_range = shape_edge_range[setup.tri_shape]
            threshold = setup.contact_threshold / setup.min_sdf_scale
            box_lower = setup.texture_sdf.sdf_box_lower
            box_upper = setup.texture_sdf.sdf_box_upper
            passed = _wave_lane_veci()
            midpoints = _wave_lane_vecf()
            n_lane = int(0)
            for e in range(wp.static(MESH_SDF_WAVE_LANE_EDGES)):
                edge_idx = local * wp.static(MESH_SDF_WAVE_CHUNK_EDGES) + lane + 32 * e
                if setup.mesh_id_tri != wp.uint64(0) and edge_idx < edge_range[1]:
                    center, radius = get_edge_sphere(
                        setup.mesh_id_tri,
                        mesh_edge_indices,
                        mesh_edge_centers,
                        edge_range,
                        setup.mesh_scale_tri,
                        setup.X_mesh_to_sdf,
                        setup.inv_sdf_scale,
                        setup.edge_radius_scale,
                        edge_idx,
                    )
                    culling_radius = radius + threshold
                    clamped = wp.min(wp.max(center, box_lower), box_upper)
                    aabb_dist_sq = wp.length_sq(center - clamped)
                    if aabb_dist_sq <= culling_radius * culling_radius:
                        diff_mag = float(0.0)
                        if aabb_dist_sq > 0.0:
                            diff_mag = wp.sqrt(aabb_dist_sq)
                        midpoint_sdf = _texture_sample_sdf_hw_clamped(setup.texture_sdf, clamped, diff_mag)
                        if midpoint_sdf <= culling_radius:
                            passed[e] = 1
                            midpoints[e] = midpoint_sdf
                            n_lane += 1
            counts = wp.tile(n_lane)
            offsets = wp.tile_scan_exclusive(counts)
            n = wp.tile_sum(counts)[0]
            base = int(0)
            if lane == 0:
                base = wp.atomic_add(wave.count, 0, n)
                if base + n > wave.capacity:
                    wp.atomic_min(wave.fill_limit, 0, base)
            wp.tile_scatter_masked(base_tile, 0, base, lane == 0)
            base = wp.tile_extract(base_tile, 0)
            if base + n > wave.capacity:
                break
            slot = base + wp.untile(offsets)
            for e in range(wp.static(MESH_SDF_WAVE_LANE_EDGES)):
                if passed[e] != 0:
                    edge_idx = local * wp.static(MESH_SDF_WAVE_CHUNK_EDGES) + lane + 32 * e
                    wave.edge[slot] = wp.vec2i(pair_idx, (edge_idx << 1) | mode)
                    wave.midpoint_sdf[slot] = midpoints[e]
                    slot += 1
            chunk += 1
        if lane == 0:
            wave.resume[warp] = chunk

    return mesh_sdf_wave_cull_kernel


@lru_cache
def _create_wave_search_func(use_precomputed_edge_data: bool, use_identity_sdf_scale: bool):
    pair_setup = _create_wave_pair_setup(use_identity_sdf_scale)
    get_mesh_edge = _create_mesh_edge_accessor_func(use_precomputed_edge_data)
    do_edge_sdf_collision = _create_sdf_contact_funcs(
        False, True, texture_sample_sdf_hw, _texture_sample_sdf_hw_pair, return_parameter=True
    )

    @wp.func
    def search_listed_edge(
        entry: wp.vec2i,
        midpoint_sdf: float,
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        texture_sdf_table: wp.array[TextureSDFData],
        shape_sdf_index: wp.array[wp.int32],
        shape_mesh_properties: wp.array[wp.int32],
        mesh_boundary_flags: wp.array[wp.uint8],
        shape_mesh_boundary_start: wp.array[wp.int32],
        shape_gap: wp.array[float],
        shape_base_gap: wp.array[float],
        shape_pairs_mesh_mesh: wp.array[wp.vec2i],
        heightfield_elevations: wp.array[wp.float32],
        mesh_edge_indices: wp.array[wp.vec2i],
        mesh_edge_centers: wp.array[wp.vec4],
        mesh_edge_halves: wp.array[wp.vec4],
        shape_edge_range: wp.array[wp.vec2i],
    ) -> tuple[bool, float, float]:
        """Return whether the edge holds a contact, its edge parameter and its unscaled distance."""
        s = pair_setup(
            shape_pairs_mesh_mesh[entry[0]],
            entry[1] & 1,
            shape_data,
            shape_transform,
            shape_source,
            texture_sdf_table,
            shape_sdf_index,
            shape_gap,
            shape_base_gap,
        )
        v0s, v1s, corner_ownership = get_mesh_edge(
            s.mesh_id_tri,
            mesh_edge_indices,
            mesh_edge_centers,
            mesh_edge_halves,
            shape_edge_range[s.tri_shape],
            s.mesh_scale_tri,
            s.X_mesh_to_sdf,
            entry[1] >> 1,
        )
        v0 = wp.cw_mul(v0s, s.inv_sdf_scale)
        v1 = wp.cw_mul(v1s, s.inv_sdf_scale)
        dist_unscaled, _point, best_endpoint, best_t = do_edge_sdf_collision(
            s.texture_sdf,
            s.mesh_id_sdf,
            v0,
            v1,
            midpoint_sdf,
            False,
            resolve_mesh_sign_method(shape_mesh_properties[s.sdf_shape]),
            mesh_boundary_flags,
            shape_mesh_boundary_start[s.sdf_shape],
            False,
            HeightfieldData(),
            heightfield_elevations,
            mesh_sdf_contact_search_precision(s.margin_sum, s.min_sdf_scale, s.texture_sdf.voxel_radius, True),
            corner_ownership,
        )
        dist_approx = dist_unscaled * s.min_sdf_scale
        inner_center, inner_radius = get_edge_bounding_sphere(v0, v1)
        inner_cull_consistent = mesh_sdf_contact_passes_inner_cull_consistency(
            dist_approx,
            s.margin_sum,
            midpoint_sdf,
            inner_center,
            inner_radius,
            s.texture_sdf.sdf_box_lower,
            s.texture_sdf.sdf_box_upper,
            s.min_sdf_scale,
            True,
        )
        owns_endpoint = best_endpoint == 0 or corner_ownership == 0 or (corner_ownership & best_endpoint) != 0
        accepted = dist_approx <= s.contact_threshold and inner_cull_consistent and owns_endpoint
        return accepted, best_t, dist_unscaled

    return search_listed_edge


@lru_cache
def _create_wave_contact_func(
    speculative: bool,
    use_precomputed_edge_data: bool,
    use_identity_sdf_scale: bool,
    deterministic_reduction: bool,
    flat_pass: bool,
):
    pair_setup = _create_wave_pair_setup(use_identity_sdf_scale)
    get_mesh_edge = _create_mesh_edge_accessor_func(use_precomputed_edge_data)
    contact_geometry = _create_contact_geometry_func(False, True, use_identity_sdf_scale, flat_pass)

    @wp.func
    def reduce_listed_contact(
        entry: wp.vec2i,
        edge_t: float,
        dist_unscaled: float,
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        texture_sdf_table: wp.array[TextureSDFData],
        shape_sdf_index: wp.array[wp.int32],
        shape_mesh_properties: wp.array[wp.int32],
        mesh_boundary_flags: wp.array[wp.uint8],
        shape_mesh_boundary_start: wp.array[wp.int32],
        shape_gap: wp.array[float],
        shape_base_gap: wp.array[float],
        shape_linear_velocity: wp.array[wp.vec3],
        shape_angular_velocity: wp.array[wp.vec3],
        collision_update_dt: float,
        max_speculative_extension: float,
        shape_collision_aabb_lower: wp.array[wp.vec3],
        shape_collision_aabb_upper: wp.array[wp.vec3],
        shape_voxel_resolution: wp.array[wp.vec3i],
        shape_pairs_mesh_mesh: wp.array[wp.vec2i],
        heightfield_elevations: wp.array[wp.float32],
        mesh_edge_indices: wp.array[wp.vec2i],
        mesh_edge_centers: wp.array[wp.vec4],
        mesh_edge_halves: wp.array[wp.vec4],
        shape_edge_range: wp.array[wp.vec2i],
        reducer_data: GlobalContactReducerData,
    ) -> bool:
        """Reduce the contact of an accepted edge; True for a flat contact left to the flat pass."""
        mode = entry[1] & 1
        edge_idx = entry[1] >> 1
        s = pair_setup(
            shape_pairs_mesh_mesh[entry[0]],
            mode,
            shape_data,
            shape_transform,
            shape_source,
            texture_sdf_table,
            shape_sdf_index,
            shape_gap,
            shape_base_gap,
        )
        v0s, v1s, _corner_ownership = get_mesh_edge(
            s.mesh_id_tri,
            mesh_edge_indices,
            mesh_edge_centers,
            mesh_edge_halves,
            shape_edge_range[s.tri_shape],
            s.mesh_scale_tri,
            s.X_mesh_to_sdf,
            edge_idx,
        )
        v0 = wp.cw_mul(v0s, s.inv_sdf_scale)
        v1 = wp.cw_mul(v1s, s.inv_sdf_scale)
        # Same expression as the search, so the point is bit-identical.
        edge_dir = v1 - v0
        point_unscaled = v0 + edge_dir * edge_t
        X_tri_ws = shape_transform[s.tri_shape]
        X_sdf_ws = shape_transform[s.sdf_shape]
        dist, point_world, direction_world, flat = contact_geometry(
            dist_unscaled,
            point_unscaled,
            s.texture_sdf,
            False,
            False,
            HeightfieldData(),
            heightfield_elevations,
            s.mesh_id_sdf,
            s.mesh_scale_sdf,
            resolve_mesh_sign_method(shape_mesh_properties[s.sdf_shape]),
            mesh_boundary_flags,
            shape_mesh_boundary_start[s.sdf_shape],
            s.sdf_scale,
            s.inv_sdf_scale,
            s.min_sdf_scale,
            X_sdf_ws,
        )
        if flat != wp.static(flat_pass):
            return flat
        contact_normal = -direction_world if mode == 0 else direction_world
        contact_center = point_world - 0.5 * dist * direction_world
        voxel_shape = pair_voxel_shape(s.shape_a, s.shape_b, shape_collision_aabb_lower, shape_collision_aabb_upper)
        X_voxel_ws = shape_transform[voxel_shape]
        position_local_voxel = wp.quat_rotate_inv(
            wp.transform_get_rotation(X_voxel_ws), point_world - wp.transform_get_translation(X_voxel_ws)
        )
        midpoint = (wp.transform_get_translation(X_tri_ws) + wp.transform_get_translation(X_sdf_ws)) * 0.5
        inner_spatial_depth = s.margin_sum
        inner_spatial_depth += wp.min(s.texture_sdf.voxel_radius * s.min_sdf_scale, s.base_gap_sum)
        regular_gap = s.gap_sum
        if wp.static(speculative):
            regular_gap = s.base_gap_sum
        fingerprint = (edge_idx << 2) | (mode << 1)
        contact_id = _export_and_reduce_contact_centered_two_spatial_depths(
            s.shape_a,
            s.shape_b,
            contact_center,
            contact_normal,
            dist,
            fingerprint,
            contact_center - midpoint,
            s.margin_sum if wp.static(speculative) else inner_spatial_depth,
            inner_spatial_depth,
            dist - s.margin_sum <= regular_gap,
            position_local_voxel,
            shape_collision_aabb_lower[voxel_shape],
            shape_collision_aabb_upper[voxel_shape],
            shape_voxel_resolution[voxel_shape],
            reducer_data,
        )
        if wp.static(speculative):
            if dist >= inner_spatial_depth:
                export_and_reduce_predictive_contact(
                    s.shape_a,
                    s.shape_b,
                    contact_center,
                    contact_normal,
                    dist,
                    s.margin_sum,
                    0.0,
                    0.0,
                    fingerprint,
                    shape_transform,
                    shape_linear_velocity,
                    shape_angular_velocity,
                    collision_update_dt,
                    max_speculative_extension,
                    contact_id,
                    reducer_data,
                )
        return False

    return reduce_listed_contact


@wp.func
def _wave_defer_flat(wave: MeshSdfWaveData, slot: int, entry: wp.vec2i, edge_t: float, dist_unscaled: float):
    wave.hit_t[slot] = edge_t
    wave.midpoint_sdf[slot] = dist_unscaled
    # Marked in place too, so that a scan finds all of them once the list overflows.
    wave.edge[slot] = wp.vec2i(entry[0], -entry[1] - 1)
    f = wp.atomic_add(wave.flat_count, 0, 1)
    if f < wave.flat_capacity:
        wave.flat[f] = slot


@lru_cache
def create_mesh_sdf_wave_search_kernel(
    speculative: bool,
    use_precomputed_edge_data: bool,
    use_identity_sdf_scale: bool,
    deterministic_reduction: bool,
    split_contacts: bool,
):
    """Search listed edges, and reduce their contacts unless ``split_contacts`` lists them for the contact kernel.

    Splitting keeps each kernel small enough to avoid register spills and instruction-cache misses on GPUs that
    have them; where neither occurs, one kernel overlaps the search with the reduction.
    """
    search = _create_wave_search_func(use_precomputed_edge_data, use_identity_sdf_scale)
    reduce_contact = _create_wave_contact_func(
        speculative, use_precomputed_edge_data, use_identity_sdf_scale, deterministic_reduction, False
    )
    module = (
        f"sdf_contact_wave_search_{speculative}_{use_precomputed_edge_data}_{use_identity_sdf_scale}_"
        f"{deterministic_reduction}_{split_contacts}"
    )
    wp.set_module_options(WARP_DETERMINISM_OFF, module=module)

    @wp.kernel(enable_backward=False, launch_bounds=(128, 4), module=module)
    def mesh_sdf_wave_search_kernel(
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        texture_sdf_table: wp.array[TextureSDFData],
        shape_sdf_index: wp.array[wp.int32],
        shape_mesh_properties: wp.array[wp.int32],
        mesh_boundary_flags: wp.array[wp.uint8],
        shape_mesh_boundary_start: wp.array[wp.int32],
        shape_gap: wp.array[float],
        shape_base_gap: wp.array[float],
        shape_linear_velocity: wp.array[wp.vec3],
        shape_angular_velocity: wp.array[wp.vec3],
        collision_update_dt: float,
        max_speculative_extension: float,
        shape_collision_aabb_lower: wp.array[wp.vec3],
        shape_collision_aabb_upper: wp.array[wp.vec3],
        shape_voxel_resolution: wp.array[wp.vec3i],
        shape_pairs_mesh_mesh: wp.array[wp.vec2i],
        heightfield_elevations: wp.array[wp.float32],
        mesh_edge_indices: wp.array[wp.vec2i],
        mesh_edge_centers: wp.array[wp.vec4],
        mesh_edge_halves: wp.array[wp.vec4],
        shape_edge_range: wp.array[wp.vec2i],
        wave: MeshSdfWaveData,
        reducer_data: GlobalContactReducerData,
        total_num_threads: int,
    ):
        tid = wp.tid()
        n = wp.min(wp.min(wave.count[0], wave.fill_limit[0]), wave.capacity)
        for slot in range(tid, n, total_num_threads):
            entry = wave.edge[slot]
            accepted, edge_t, dist_unscaled = search(
                entry,
                wave.midpoint_sdf[slot],
                shape_data,
                shape_transform,
                shape_source,
                texture_sdf_table,
                shape_sdf_index,
                shape_mesh_properties,
                mesh_boundary_flags,
                shape_mesh_boundary_start,
                shape_gap,
                shape_base_gap,
                shape_pairs_mesh_mesh,
                heightfield_elevations,
                mesh_edge_indices,
                mesh_edge_centers,
                mesh_edge_halves,
                shape_edge_range,
            )
            if accepted:
                if wp.static(split_contacts):
                    wave.hit_t[slot] = edge_t
                    wave.midpoint_sdf[slot] = dist_unscaled
                    wave.hits[wp.atomic_add(wave.hit_count, 0, 1)] = slot
                elif reduce_contact(
                    entry,
                    edge_t,
                    dist_unscaled,
                    shape_data,
                    shape_transform,
                    shape_source,
                    texture_sdf_table,
                    shape_sdf_index,
                    shape_mesh_properties,
                    mesh_boundary_flags,
                    shape_mesh_boundary_start,
                    shape_gap,
                    shape_base_gap,
                    shape_linear_velocity,
                    shape_angular_velocity,
                    collision_update_dt,
                    max_speculative_extension,
                    shape_collision_aabb_lower,
                    shape_collision_aabb_upper,
                    shape_voxel_resolution,
                    shape_pairs_mesh_mesh,
                    heightfield_elevations,
                    mesh_edge_indices,
                    mesh_edge_centers,
                    mesh_edge_halves,
                    shape_edge_range,
                    reducer_data,
                ):
                    _wave_defer_flat(wave, slot, entry, edge_t, dist_unscaled)

    return mesh_sdf_wave_search_kernel


@lru_cache
def create_mesh_sdf_wave_contact_kernel(
    speculative: bool,
    use_precomputed_edge_data: bool,
    use_identity_sdf_scale: bool,
    deterministic_reduction: bool,
    flat_pass: bool,
):
    """Reduce the contacts of listed hits; the ``flat_pass`` variant replays flat ones with mesh-based recovery."""
    reduce_contact = _create_wave_contact_func(
        speculative, use_precomputed_edge_data, use_identity_sdf_scale, deterministic_reduction, flat_pass
    )
    module = (
        f"sdf_contact_wave_contact_{speculative}_{use_precomputed_edge_data}_{use_identity_sdf_scale}_"
        f"{deterministic_reduction}_{flat_pass}"
    )
    wp.set_module_options(WARP_DETERMINISM_OFF, module=module)

    @wp.kernel(enable_backward=False, module=module)
    def mesh_sdf_wave_contact_kernel(
        shape_data: wp.array[wp.vec4],
        shape_transform: wp.array[wp.transform],
        shape_source: wp.array[wp.handle],
        texture_sdf_table: wp.array[TextureSDFData],
        shape_sdf_index: wp.array[wp.int32],
        shape_mesh_properties: wp.array[wp.int32],
        mesh_boundary_flags: wp.array[wp.uint8],
        shape_mesh_boundary_start: wp.array[wp.int32],
        shape_gap: wp.array[float],
        shape_base_gap: wp.array[float],
        shape_linear_velocity: wp.array[wp.vec3],
        shape_angular_velocity: wp.array[wp.vec3],
        collision_update_dt: float,
        max_speculative_extension: float,
        shape_collision_aabb_lower: wp.array[wp.vec3],
        shape_collision_aabb_upper: wp.array[wp.vec3],
        shape_voxel_resolution: wp.array[wp.vec3i],
        shape_pairs_mesh_mesh: wp.array[wp.vec2i],
        heightfield_elevations: wp.array[wp.float32],
        mesh_edge_indices: wp.array[wp.vec2i],
        mesh_edge_centers: wp.array[wp.vec4],
        mesh_edge_halves: wp.array[wp.vec4],
        shape_edge_range: wp.array[wp.vec2i],
        wave: MeshSdfWaveData,
        reducer_data: GlobalContactReducerData,
        total_num_threads: int,
    ):
        tid = wp.tid()
        if wp.static(flat_pass):
            n = wave.flat_count[0]
            scan_marks = n > wave.flat_capacity
            if scan_marks:
                n = wp.min(wp.min(wave.count[0], wave.fill_limit[0]), wave.capacity)
        else:
            n = wave.hit_count[0]
        for k in range(tid, n, total_num_threads):
            if wp.static(flat_pass):
                slot = k
                if scan_marks:
                    if wave.edge[k][1] >= 0:
                        continue
                else:
                    slot = wave.flat[k]
            else:
                slot = wave.hits[k]
            entry = wave.edge[slot]
            if entry[1] < 0:
                entry = wp.vec2i(entry[0], -entry[1] - 1)
            if reduce_contact(
                entry,
                wave.hit_t[slot],
                wave.midpoint_sdf[slot],
                shape_data,
                shape_transform,
                shape_source,
                texture_sdf_table,
                shape_sdf_index,
                shape_mesh_properties,
                mesh_boundary_flags,
                shape_mesh_boundary_start,
                shape_gap,
                shape_base_gap,
                shape_linear_velocity,
                shape_angular_velocity,
                collision_update_dt,
                max_speculative_extension,
                shape_collision_aabb_lower,
                shape_collision_aabb_upper,
                shape_voxel_resolution,
                shape_pairs_mesh_mesh,
                heightfield_elevations,
                mesh_edge_indices,
                mesh_edge_centers,
                mesh_edge_halves,
                shape_edge_range,
                reducer_data,
            ):
                _wave_defer_flat(wave, slot, entry, wave.hit_t[slot], wave.midpoint_sdf[slot])

    return mesh_sdf_wave_contact_kernel


@wp.kernel(enable_backward=False)
def mesh_sdf_wave_chunk_counts(
    shape_pairs_mesh_mesh: wp.array[wp.vec2i],
    shape_pairs_mesh_mesh_count: wp.array[int],
    shape_edge_range: wp.array[wp.vec2i],
    recovery: MeshRecoveryData,
    counts: wp.array[wp.int32],
):
    i = wp.tid()
    pair_count = wp.min(shape_pairs_mesh_mesh_count[0], shape_pairs_mesh_mesh.shape[0])
    n = int(0)
    if i < pair_count:
        pair = shape_pairs_mesh_mesh[i]
        if not pair_was_recovered(recovery, pair):
            c = MESH_SDF_WAVE_CHUNK_EDGES
            n = (shape_edge_range[pair[0]][1] + c - 1) // c + (shape_edge_range[pair[1]][1] + c - 1) // c
    counts[i] = n


@wp.kernel(enable_backward=False)
def mesh_sdf_wave_start(
    shape_pairs_mesh_mesh: wp.array[wp.vec2i],
    shape_pairs_mesh_mesh_count: wp.array[int],
    wave: MeshSdfWaveData,
):
    w = wp.tid()
    n_warps = wave.resume.shape[0]
    pair_count = wp.min(shape_pairs_mesh_mesh_count[0], shape_pairs_mesh_mesh.shape[0])
    total_chunks = wave.chunk_offsets[pair_count]
    per_warp = (total_chunks + n_warps - 1) // n_warps
    wave.resume[w] = wp.min(w * per_warp, total_chunks)
    if w == 0:
        wave.count[0] = 0
        wave.hit_count[0] = 0
        wave.flat_count[0] = 0
        wave.fill_limit[0] = wave.capacity + 1
        wave.active[0] = wp.where(total_chunks > 0, 1, 0)


@wp.kernel(enable_backward=False)
def mesh_sdf_wave_advance(wave: MeshSdfWaveData):
    wave.active[0] = wp.where(wave.fill_limit[0] <= wave.capacity, 1, 0)
    wave.count[0] = 0
    wave.hit_count[0] = 0
    wave.flat_count[0] = 0
    wave.fill_limit[0] = wave.capacity + 1


def _compute_mesh_edge_flags(
    vertices: np.ndarray, indices: np.ndarray, mesh: wp.Mesh | None, *, compute_seams: bool
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Share the exact edge grouping between boundary and coplanar seam detection.

    Closed meshes omit the boundary sweep by passing no Warp mesh.
    """
    faces = indices.reshape(-1, 3)
    masks = np.zeros(len(faces), dtype=np.int32) if compute_seams else None
    if len(faces) == 0:
        return np.zeros(0, dtype=np.uint8), masks
    # Adding zero folds -0 into +0, matching the kernels' exact position test.
    points = np.ascontiguousarray(vertices + np.float32(0.0))
    _, position_id = np.unique(points.view(np.dtype((np.void, points.strides[0]))).ravel(), return_inverse=True)
    position_count = int(position_id.max()) + 1
    corners = position_id.reshape(-1)[faces].astype(np.int64)
    # Slot i is the directed edge opposite vertex i.
    opposite = np.array([[1, 2], [2, 0], [0, 1]])
    start = corners[:, opposite[:, 0]].ravel()
    end = corners[:, opposite[:, 1]].ravel()
    keys = np.minimum(start, end) * position_count + np.maximum(start, end)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    starts = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(order)])
    first_slot = order[starts]

    if compute_seams:
        pairs = starts[counts == 2]
        first, second = order[pairs], order[pairs + 1]
        a, b = first // 3, second // 3
        v = points.astype(np.float64)
        origin = v[faces[:, 0]]
        ab = v[faces[:, 1]] - origin
        ac = v[faces[:, 2]] - origin
        normals = np.cross(ab, ac)
        offset = v[indices.ravel()[second]] - origin[a]
        # Baked rotations round each vertex to float32. Bound cancellation
        # componentwise so nonuniform scaling multiplies both sides by the
        # same absolute determinant, even for a very shallow crease.
        volume = np.einsum("ij,ij->i", normals[a], offset)
        extent = np.maximum(np.abs(ab), np.abs(ac))
        bound = np.einsum("ij,ij->i", np.abs(normals[a]), np.maximum(extent[a], np.abs(offset)))
        flat = (
            (start[first] == end[second])
            & (np.einsum("ij,ij->i", normals[a], normals[b]) > 0.0)
            & (np.abs(volume) <= 8.0 * np.finfo(np.float32).eps * bound)
        )
        for slots in (first[flat], second[flat]):
            # Seam bits index the edge starting at each vertex.
            np.bitwise_or.at(masks, slots // 3, 1 << ((slots + 1) % 3))
    if mesh is None:
        return None, masks

    slot_edge = np.empty_like(order)
    slot_edge[order] = np.repeat(np.arange(len(starts)), counts)
    edges = np.column_stack((start[first_slot], end[first_slot]))
    # Slots of the same degenerate triangle are consecutive in a stable sort.
    # Count each face once even when two of its edges coincide.
    face_count = counts
    if np.any(start == end):
        sorted_faces = order // 3
        unique_face = np.r_[True, sorted_faces[1:] != sorted_faces[:-1]]
        unique_face[starts] = True
        face_count = np.add.reduceat(unique_face, starts)
    candidates = np.flatnonzero((face_count < 2) | (edges[:, 0] == edges[:, 1]))
    open_edge = np.zeros(len(edges), dtype=bool)
    if len(candidates) > 0:
        slot = first_slot[candidates]
        candidate_edges = faces[(slot // 3)[:, None], opposite[slot % 3]]
        boundary = wp.zeros(len(candidates), dtype=wp.int32, device=mesh.device)
        wp.launch(
            _mesh_edge_boundary_kernel,
            dim=len(candidates),
            inputs=[mesh.id, wp.array(candidate_edges, dtype=wp.vec2i, device=mesh.device)],
            outputs=[boundary],
            device=mesh.device,
        )
        open_edge[candidates] = boundary.numpy() != 0
    open_vertex = np.zeros(position_count, dtype=bool)
    open_vertex[edges[open_edge].reshape(-1)] = True
    flags = open_edge[slot_edge].reshape(-1, 3) @ np.array([1, 2, 4]) + open_vertex[corners] @ np.array([8, 16, 32])
    return flags.astype(np.uint8), masks
