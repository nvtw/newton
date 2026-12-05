# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Normalize Newton soft contacts for the PhoenX PGS contact solver."""

from __future__ import annotations

import warp as wp

from newton._src.geometry.kernels import triangle_closest_point_barycentric
from newton._src.geometry.types import GeoType
from newton._src.sim.enums import ShapeFrictionMode
from newton._src.solvers.phoenx.constraints.constraint_contact import (
    ContactColumnContainer,
    contact_pair_friction_mode,
    contact_set_friction,
    contact_set_friction_dynamic,
)
from newton._src.solvers.phoenx.constraints.contact_container import (
    ContactContainer,
    cc_set_side0_bary,
    cc_set_side1_bary,
)
from newton._src.solvers.phoenx.contact_endpoints import (
    SHAPE_ENDPOINT_KIND_CLOTH_TRIANGLE,
    SHAPE_ENDPOINT_KIND_RIGID,
    ShapeEndpoint,
)


@wp.kernel(enable_backward=False)
def override_soft_contact_column_friction_kernel(
    pair_source_idx: wp.array[wp.int32],
    pair_shape_a: wp.array[wp.int32],
    pair_shape_b: wp.array[wp.int32],
    num_contact_columns: wp.array[wp.int32],
    rigid_shape_count: wp.int32,
    soft_friction: wp.float32,
    contact_columns: ContactColumnContainer,
):
    """Apply Newton's absolute soft-contact friction to deformable columns.

    A deformable endpoint counts as ``ShapeFrictionMode.NONE``, so a column against a
    frictionless rigid shape stays frictionless.
    """

    column = wp.tid()
    if column >= num_contact_columns[0]:
        return
    pair = pair_source_idx[column]
    shape_a = pair_shape_a[pair]
    shape_b = pair_shape_b[pair]
    if shape_a >= rigid_shape_count or shape_b >= rigid_shape_count:
        friction = soft_friction
        if contact_pair_friction_mode(contact_columns, shape_a, shape_b) == int(ShapeFrictionMode.NONE):
            friction = wp.float32(0.0)
        contact_set_friction(contact_columns, column, friction)
        contact_set_friction_dynamic(contact_columns, column, friction)


@wp.kernel(enable_backward=False)
def pack_rigid_contact_prefix_kernel(
    source_count: wp.array[wp.int32],
    source_point0: wp.array[wp.vec3f],
    source_point1: wp.array[wp.vec3f],
    source_normal: wp.array[wp.vec3f],
    source_shape0: wp.array[wp.int32],
    source_shape1: wp.array[wp.int32],
    source_match: wp.array[wp.int32],
    source_margin0: wp.array[wp.float32],
    source_margin1: wp.array[wp.float32],
    same_records: wp.int32,
    destination_point0: wp.array[wp.vec3f],
    destination_point1: wp.array[wp.vec3f],
    destination_normal: wp.array[wp.vec3f],
    destination_shape0: wp.array[wp.int32],
    destination_shape1: wp.array[wp.int32],
    destination_match: wp.array[wp.int32],
    destination_margin0: wp.array[wp.float32],
    destination_margin1: wp.array[wp.float32],
):
    k = wp.tid()
    count = wp.min(source_count[0], source_point0.shape[0])
    if k >= count:
        return
    destination_point0[k] = source_point0[k]
    destination_point1[k] = source_point1[k]
    destination_normal[k] = source_normal[k]
    destination_shape0[k] = source_shape0[k]
    destination_shape1[k] = source_shape1[k]
    # A substep refresh repacks the same records: each matches itself.
    if same_records != wp.int32(0):
        destination_match[k] = k
    else:
        destination_match[k] = source_match[k]
    destination_margin0[k] = source_margin0[k]
    destination_margin1[k] = source_margin1[k]


_ORDER_INVALID = wp.constant(wp.uint64(0xFFFFFFFFFFFFFFFF))
_ORDER_QUANTUM = wp.constant(wp.float32(1048576.0))  # 2^20 per metre, about 1 um
_ORDER_COORD_MASK = wp.constant(wp.int64(0x1FFFFF))


#: Content-sort passes of soft records, least significant first.
SOFT_ORDER_WITNESS = 0
SOFT_ORDER_FEATURE_LOW = 1
SOFT_ORDER_FEATURE_HIGH = 2
SOFT_ORDER_FEATURE = 3


@wp.kernel(enable_backward=False)
def soft_contact_order_keys_kernel(
    count: wp.array[wp.int32],
    soft_indices: wp.array[wp.vec3i],
    soft_shape: wp.array[wp.int32],
    soft_body_pos: wp.array[wp.vec3f],
    sort_pass: wp.int32,
    first_pass: wp.int32,
    particle_bits: wp.int32,
    keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
):
    """Key one stable pass of the content sort of soft records.

    ``SOFT_ORDER_FEATURE`` packs the shape and the soft feature's particles in
    one key. When they do not fit in 64 bits, ``FEATURE_LOW`` (last two
    particles) and ``FEATURE_HIGH`` (shape, first particle) sort them in two
    passes. ``WITNESS`` orders records of one feature pair by their rigid
    witness; only meshes and heightfields emit several of those. Equal keys
    then mean equal records.
    """
    j = wp.tid()
    record = j
    if first_pass == 0:
        record = order[j]
    order[j] = record
    if record >= wp.min(count[0], soft_indices.shape[0]):
        keys[j] = _ORDER_INVALID
        return
    indices = soft_indices[record]
    bits = wp.uint64(particle_bits)
    p0 = wp.uint64(indices[0] + 1)
    p1 = wp.uint64(indices[1] + 1)
    p2 = wp.uint64(indices[2] + 1)
    shape = wp.uint64(soft_shape[record])
    if sort_pass == SOFT_ORDER_WITNESS:
        p = soft_body_pos[record] * _ORDER_QUANTUM
        qx = wp.int64(wp.floor(p[0])) & _ORDER_COORD_MASK
        qy = wp.int64(wp.floor(p[1])) & _ORDER_COORD_MASK
        qz = wp.int64(wp.floor(p[2])) & _ORDER_COORD_MASK
        keys[j] = wp.uint64(qx | (qy << wp.int64(21)) | (qz << wp.int64(42)))
    elif sort_pass == SOFT_ORDER_FEATURE_LOW:
        keys[j] = (p1 << bits) | p2
    elif sort_pass == SOFT_ORDER_FEATURE_HIGH:
        keys[j] = (shape << bits) | p0
    else:
        keys[j] = (((shape << bits) | p0) << (wp.uint64(2) * bits)) | (p1 << bits) | p2


@wp.kernel(enable_backward=False)
def pack_soft_contact_suffix_kernel(
    rigid_count: wp.array[wp.int32],
    soft_count: wp.array[wp.int32],
    soft_indices: wp.array[wp.vec3i],
    soft_barycentric: wp.array[wp.vec3f],
    soft_shape: wp.array[wp.int32],
    soft_body_pos: wp.array[wp.vec3f],
    soft_normal: wp.array[wp.vec3f],
    particle_position: wp.array[wp.vec3f],
    particle_radius: wp.array[wp.float32],
    shape_margin: wp.array[wp.float32],
    shape_count: wp.int32,
    num_bodies: wp.int32,
    destination_capacity: wp.int32,
    same_records: wp.int32,
    order: wp.array[wp.int32],
    destination_count: wp.array[wp.int32],
    destination_point0: wp.array[wp.vec3f],
    destination_point1: wp.array[wp.vec3f],
    destination_normal: wp.array[wp.vec3f],
    destination_shape0: wp.array[wp.int32],
    destination_shape1: wp.array[wp.int32],
    destination_match: wp.array[wp.int32],
    destination_margin0: wp.array[wp.float32],
    destination_margin1: wp.array[wp.float32],
    destination_stiffness: wp.array[wp.float32],
    destination_damping: wp.array[wp.float32],
    destination_friction: wp.array[wp.float32],
    destination_endpoints: wp.array[ShapeEndpoint],
    destination_shape_body: wp.array[wp.int32],
    destination_shape_type: wp.array[wp.int32],
    destination_bary0: wp.array[wp.vec3f],
    destination_bary1: wp.array[wp.vec3f],
):
    j = wp.tid()
    nr = wp.min(rigid_count[0], destination_capacity)
    ns = wp.min(soft_count[0], soft_indices.shape[0])
    if j == 0:
        destination_count[0] = wp.min(destination_capacity, nr + ns)
    k = nr + j
    if j >= ns or k >= destination_capacity:
        return

    # Records arrive in atomic order; ``order`` lists them sorted by content.
    record = order[j]
    indices = soft_indices[record]
    bary = soft_barycentric[record]
    p0 = indices[0]
    p1 = indices[1]
    p2 = indices[2]
    if p0 < 0:
        return
    if p1 < 0:
        p1 = p0
    if p2 < 0:
        p2 = p0

    soft_point = bary[0] * particle_position[p0]
    radius = particle_radius[p0]
    if indices[1] >= 0:
        soft_point = soft_point + bary[1] * particle_position[indices[1]]
        radius = wp.max(radius, particle_radius[indices[1]])
    if indices[2] >= 0:
        soft_point = soft_point + bary[2] * particle_position[indices[2]]
        radius = wp.max(radius, particle_radius[indices[2]])

    shape = soft_shape[record]
    pseudo_shape = shape_count + j
    destination_point0[k] = soft_body_pos[record]
    destination_point1[k] = soft_point
    destination_normal[k] = soft_normal[record]
    destination_shape0[k] = shape
    destination_shape1[k] = pseudo_shape
    destination_match[k] = wp.int32(-1)
    if same_records != wp.int32(0):
        destination_match[k] = k
    destination_margin0[k] = shape_margin[shape]
    destination_margin1[k] = radius
    destination_stiffness[k] = wp.float32(0.0)
    destination_damping[k] = wp.float32(0.0)
    destination_friction[k] = wp.float32(1.0)
    destination_bary0[k] = wp.vec3f(0.0)
    destination_bary1[k] = bary

    endpoint = ShapeEndpoint()
    endpoint.kind = wp.int32(SHAPE_ENDPOINT_KIND_CLOTH_TRIANGLE)
    endpoint.nodes = wp.vec4i(num_bodies + p0, num_bodies + p1, num_bodies + p2, wp.int32(-1))
    destination_endpoints[pseudo_shape] = endpoint
    destination_shape_body[pseudo_shape] = num_bodies + p0
    destination_shape_type[pseudo_shape] = wp.int32(GeoType.TRIANGLE)


@wp.func
def _self_vertex_triangle_record(
    collision_pairs: wp.array[wp.int32],
    slot: wp.int32,
    tri_indices: wp.array2d[wp.int32],
    particle_position: wp.array[wp.vec3f],
    band: wp.float32,
):
    """Vertex-triangle self-contact of one detector slot: whether it is in the band,
    the vertex, the closest point, the normal and its barycentrics."""
    vertex = collision_pairs[2 * slot]
    triangle = collision_pairs[2 * slot + 1]
    x = wp.vec3f(0.0)
    q = wp.vec3f(0.0)
    normal = wp.vec3f(0.0, 1.0, 0.0)
    bary = wp.vec3f(0.0)
    keep = False
    if vertex >= 0 and triangle >= 0:
        a = particle_position[tri_indices[triangle, 0]]
        b = particle_position[tri_indices[triangle, 1]]
        c = particle_position[tri_indices[triangle, 2]]
        x = particle_position[vertex]
        bary = triangle_closest_point_barycentric(a, b, c, x)
        q = bary[0] * a + bary[1] * b + bary[2] * c
        delta = q - x
        distance = wp.length(delta)
        keep = distance <= band
        if distance > wp.float32(1.0e-8):
            normal = delta / distance
        else:
            face_normal = wp.cross(b - a, c - a)
            face_length = wp.length(face_normal)
            if face_length > wp.float32(1.0e-8):
                normal = face_normal / face_length
    return keep, vertex, triangle, x, q, normal, bary


@wp.kernel(enable_backward=False)
def keep_self_contacts_kernel(
    vertex_pairs: wp.array[wp.int32],
    tri_indices: wp.array2d[wp.int32],
    edge_pairs: wp.array[wp.int32],
    edge_indices: wp.array2d[wp.int32],
    particle_position: wp.array[wp.vec3f],
    band: wp.float32,
    parallel_epsilon: wp.float32,
    vertex_slots: wp.int32,
    keep: wp.array[wp.int32],
):
    """Flag the detector slots that become rows: vertex-triangle slots first, then edge-edge."""
    slot = wp.tid()
    in_band = False
    if slot < vertex_slots:
        in_band, _v, _t, _x, _q, _n, _b = _self_vertex_triangle_record(
            vertex_pairs, slot, tri_indices, particle_position, band
        )
    else:
        in_band, _e0, _e1, _p, _q2, _u, _w, _n2 = _self_edge_edge_record(
            edge_pairs, slot - vertex_slots, edge_indices, particle_position, band, parallel_epsilon
        )
    keep[slot] = wp.where(in_band, wp.int32(1), wp.int32(0))


@wp.kernel(enable_backward=False)
def advance_contact_count_kernel(
    keep: wp.array[wp.int32],
    keep_offsets: wp.array[wp.int32],
    slot_count: wp.int32,
    destination_count: wp.array[wp.int32],
):
    """Add the scanned number of kept slots once their rows are written."""
    destination_count[0] = destination_count[0] + keep_offsets[slot_count - 1] + keep[slot_count - 1]


@wp.kernel(enable_backward=False)
def pack_self_vertex_triangle_kernel(
    collision_pairs: wp.array[wp.int32],
    tri_indices: wp.array2d[wp.int32],
    particle_position: wp.array[wp.vec3f],
    keep_offsets: wp.array[wp.int32],
    offset_base: wp.int32,
    contact_margin: wp.float32,
    contact_gap: wp.float32,
    shape_base: wp.int32,
    num_bodies: wp.int32,
    destination_capacity: wp.int32,
    destination_count: wp.array[wp.int32],
    destination_point0: wp.array[wp.vec3f],
    destination_point1: wp.array[wp.vec3f],
    destination_normal: wp.array[wp.vec3f],
    destination_shape0: wp.array[wp.int32],
    destination_shape1: wp.array[wp.int32],
    destination_match: wp.array[wp.int32],
    destination_margin0: wp.array[wp.float32],
    destination_margin1: wp.array[wp.float32],
    destination_stiffness: wp.array[wp.float32],
    destination_damping: wp.array[wp.float32],
    destination_friction: wp.array[wp.float32],
    destination_endpoints: wp.array[ShapeEndpoint],
    destination_shape_body: wp.array[wp.int32],
    destination_shape_type: wp.array[wp.int32],
    destination_bary0: wp.array[wp.vec3f],
    destination_bary1: wp.array[wp.vec3f],
):
    slot = wp.tid()
    keep, vertex, triangle, x, q, normal, bary = _self_vertex_triangle_record(
        collision_pairs, slot, tri_indices, particle_position, contact_margin + contact_gap
    )
    if not keep:
        return
    ta = tri_indices[triangle, 0]
    tb = tri_indices[triangle, 1]
    tc = tri_indices[triangle, 2]
    # Rows follow detector slot order, so packing does not depend on thread timing.
    k = destination_count[0] + keep_offsets[offset_base + slot]
    if k >= destination_capacity:
        return
    shape0 = shape_base + 2 * k
    shape1 = shape0 + 1
    destination_point0[k] = x
    destination_point1[k] = q
    destination_normal[k] = normal
    destination_shape0[k] = shape0
    destination_shape1[k] = shape1
    destination_match[k] = wp.int32(-1)
    destination_margin0[k] = wp.float32(0.0)
    destination_margin1[k] = contact_margin
    destination_stiffness[k] = wp.float32(0.0)
    destination_damping[k] = wp.float32(0.0)
    destination_friction[k] = wp.float32(1.0)
    destination_bary0[k] = wp.vec3f(1.0, 0.0, 0.0)
    destination_bary1[k] = bary

    ep0 = ShapeEndpoint()
    ep0.kind = wp.int32(SHAPE_ENDPOINT_KIND_CLOTH_TRIANGLE)
    node0 = num_bodies + vertex
    ep0.nodes = wp.vec4i(node0, node0, node0, wp.int32(-1))
    ep1 = ShapeEndpoint()
    ep1.kind = wp.int32(SHAPE_ENDPOINT_KIND_CLOTH_TRIANGLE)
    ep1.nodes = wp.vec4i(num_bodies + ta, num_bodies + tb, num_bodies + tc, wp.int32(-1))
    destination_endpoints[shape0] = ep0
    destination_endpoints[shape1] = ep1
    destination_shape_body[shape0] = node0
    destination_shape_body[shape1] = num_bodies + ta
    destination_shape_type[shape0] = wp.int32(GeoType.TRIANGLE)
    destination_shape_type[shape1] = wp.int32(GeoType.TRIANGLE)


@wp.func
def _self_edge_edge_record(
    collision_pairs: wp.array[wp.int32],
    slot: wp.int32,
    edge_indices: wp.array2d[wp.int32],
    particle_position: wp.array[wp.vec3f],
    band: wp.float32,
    parallel_epsilon: wp.float32,
):
    """Edge-edge self-contact of one detector slot: whether it is in the band,
    the closest points, their edge parameters and the normal."""
    edge0 = collision_pairs[2 * slot]
    edge1 = collision_pairs[2 * slot + 1]
    p = wp.vec3f(0.0)
    q = wp.vec3f(0.0)
    u = wp.float32(0.0)
    v = wp.float32(0.0)
    normal = wp.vec3f(0.0)
    keep = False
    if edge0 >= 0 and edge1 >= 0 and edge0 < edge1:
        a0 = particle_position[edge_indices[edge0, 2]]
        a1 = particle_position[edge_indices[edge0, 3]]
        b0 = particle_position[edge_indices[edge1, 2]]
        b1 = particle_position[edge_indices[edge1, 3]]
        st = wp.closest_point_edge_edge(a0, a1, b0, b1, parallel_epsilon)
        u = st[0]
        v = st[1]
        p = a0 + u * (a1 - a0)
        q = b0 + v * (b1 - b0)
        delta = q - p
        distance = wp.length(delta)
        keep = distance <= band and distance > wp.float32(1.0e-8)
        if keep:
            normal = delta / distance
    return keep, edge0, edge1, p, q, u, v, normal


@wp.kernel(enable_backward=False)
def pack_self_edge_edge_kernel(
    collision_pairs: wp.array[wp.int32],
    edge_indices: wp.array2d[wp.int32],
    particle_position: wp.array[wp.vec3f],
    keep_offsets: wp.array[wp.int32],
    offset_base: wp.int32,
    contact_margin: wp.float32,
    contact_gap: wp.float32,
    parallel_epsilon: wp.float32,
    shape_base: wp.int32,
    num_bodies: wp.int32,
    destination_capacity: wp.int32,
    destination_count: wp.array[wp.int32],
    destination_point0: wp.array[wp.vec3f],
    destination_point1: wp.array[wp.vec3f],
    destination_normal: wp.array[wp.vec3f],
    destination_shape0: wp.array[wp.int32],
    destination_shape1: wp.array[wp.int32],
    destination_match: wp.array[wp.int32],
    destination_margin0: wp.array[wp.float32],
    destination_margin1: wp.array[wp.float32],
    destination_stiffness: wp.array[wp.float32],
    destination_damping: wp.array[wp.float32],
    destination_friction: wp.array[wp.float32],
    destination_endpoints: wp.array[ShapeEndpoint],
    destination_shape_body: wp.array[wp.int32],
    destination_shape_type: wp.array[wp.int32],
    destination_bary0: wp.array[wp.vec3f],
    destination_bary1: wp.array[wp.vec3f],
):
    slot = wp.tid()
    keep, edge0, edge1, p, q, u, v, normal = _self_edge_edge_record(
        collision_pairs, slot, edge_indices, particle_position, contact_margin + contact_gap, parallel_epsilon
    )
    if not keep:
        return
    a0i = edge_indices[edge0, 2]
    a1i = edge_indices[edge0, 3]
    b0i = edge_indices[edge1, 2]
    b1i = edge_indices[edge1, 3]
    # Rows follow detector slot order, so packing does not depend on thread timing.
    k = destination_count[0] + keep_offsets[offset_base + slot]
    if k >= destination_capacity:
        return
    shape0 = shape_base + 2 * k
    shape1 = shape0 + 1
    destination_point0[k] = p
    destination_point1[k] = q
    destination_normal[k] = normal
    destination_shape0[k] = shape0
    destination_shape1[k] = shape1
    destination_match[k] = wp.int32(-1)
    destination_margin0[k] = wp.float32(0.0)
    destination_margin1[k] = contact_margin
    destination_stiffness[k] = wp.float32(0.0)
    destination_damping[k] = wp.float32(0.0)
    destination_friction[k] = wp.float32(1.0)
    destination_bary0[k] = wp.vec3f(1.0 - u, u, 0.0)
    destination_bary1[k] = wp.vec3f(1.0 - v, v, 0.0)

    ep0 = ShapeEndpoint()
    ep0.kind = wp.int32(SHAPE_ENDPOINT_KIND_CLOTH_TRIANGLE)
    ep0.nodes = wp.vec4i(num_bodies + a0i, num_bodies + a1i, num_bodies + a0i, wp.int32(-1))
    ep1 = ShapeEndpoint()
    ep1.kind = wp.int32(SHAPE_ENDPOINT_KIND_CLOTH_TRIANGLE)
    ep1.nodes = wp.vec4i(num_bodies + b0i, num_bodies + b1i, num_bodies + b0i, wp.int32(-1))
    destination_endpoints[shape0] = ep0
    destination_endpoints[shape1] = ep1
    destination_shape_body[shape0] = num_bodies + a0i
    destination_shape_body[shape1] = num_bodies + b0i
    destination_shape_type[shape0] = wp.int32(GeoType.TRIANGLE)
    destination_shape_type[shape1] = wp.int32(GeoType.TRIANGLE)


@wp.kernel(enable_backward=False)
def overwrite_contact_barycentric_kernel(
    contact_count: wp.array[wp.int32],
    contact_shape0: wp.array[wp.int32],
    contact_shape1: wp.array[wp.int32],
    endpoints: wp.array[ShapeEndpoint],
    bary0: wp.array[wp.vec3f],
    bary1: wp.array[wp.vec3f],
    capacity: wp.int32,
    contact_container: ContactContainer,
):
    k = wp.tid()
    count = wp.min(contact_count[0], capacity)
    if k >= count:
        return
    endpoint0 = endpoints[contact_shape0[k]]
    endpoint1 = endpoints[contact_shape1[k]]
    if endpoint0.kind != wp.int32(SHAPE_ENDPOINT_KIND_RIGID):
        cc_set_side0_bary(contact_container, k, bary0[k])
    if endpoint1.kind != wp.int32(SHAPE_ENDPOINT_KIND_RIGID):
        cc_set_side1_bary(contact_container, k, bary1[k])
