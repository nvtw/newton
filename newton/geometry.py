# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from ._src.geometry import (
    BroadPhaseAllPairs,
    BroadPhaseExplicit,
    BroadPhaseSAP,
    TriMeshCollisionInfo,
    collide_box_box,
    collide_capsule_box,
    collide_capsule_capsule,
    collide_plane_box,
    collide_plane_capsule,
    collide_plane_cylinder,
    collide_plane_ellipsoid,
    collide_plane_sphere,
    collide_sphere_box,
    collide_sphere_capsule,
    collide_sphere_cylinder,
    collide_sphere_sphere,
)
from ._src.geometry.broad_phase_implicit_tree import BroadPhaseImplicitTree
from ._src.geometry.deformable_visual import DeformableVisualMesh, DeformableVisuals
from ._src.geometry.implicit_bvh import (
    ImplicitBvh,
    ImplicitBvhData,
    implicit_bvh_make_query_pairs,
    implicit_bvh_make_query_point,
    implicit_bvh_make_query_ray,
    implicit_bvh_make_query_ray_foreach,
    implicit_bvh_query_aabb,
    implicit_bvh_query_aabb_next,
    implicit_bvh_query_point,
    implicit_bvh_query_ray,
)
from ._src.geometry.implicit_bvh_mesh import (
    ImplicitBvhMesh,
    ImplicitBvhMeshData,
    implicit_bvh_mesh_query_point,
    implicit_bvh_mesh_query_ray,
)
from ._src.geometry.inertia import compute_inertia_shape, transform_inertia
from ._src.geometry.kernels import sdf_box, sdf_capsule, sdf_cone, sdf_cylinder, sdf_mesh, sdf_plane, sdf_sphere
from ._src.geometry.materials import MaterialPairProperties
from ._src.geometry.narrow_phase import NarrowPhase
from ._src.geometry.particle_surface import ParticleSurface, extract_particle_surface
from ._src.geometry.penetration_free import PenetrationFreeConfig
from ._src.geometry.sdf_cached_sampling import SDFCachedSampling
from ._src.geometry.sdf_hydroelastic import HydroelasticSDF
from ._src.geometry.sdf_utils import compute_offset_mesh, create_empty_sdf_data

__all__ = [
    "BroadPhaseAllPairs",
    "BroadPhaseExplicit",
    "BroadPhaseImplicitTree",
    "BroadPhaseSAP",
    "DeformableVisualMesh",
    "DeformableVisuals",
    "HydroelasticSDF",
    "ImplicitBvh",
    "ImplicitBvhData",
    "ImplicitBvhMesh",
    "ImplicitBvhMeshData",
    "MaterialPairProperties",
    "NarrowPhase",
    "ParticleSurface",
    "PenetrationFreeConfig",
    "SDFCachedSampling",
    "TriMeshCollisionInfo",
    "collide_box_box",
    "collide_capsule_box",
    "collide_capsule_capsule",
    "collide_plane_box",
    "collide_plane_capsule",
    "collide_plane_cylinder",
    "collide_plane_ellipsoid",
    "collide_plane_sphere",
    "collide_sphere_box",
    "collide_sphere_capsule",
    "collide_sphere_cylinder",
    "collide_sphere_sphere",
    "compute_inertia_shape",
    "compute_offset_mesh",
    "create_empty_sdf_data",
    "extract_particle_surface",
    "implicit_bvh_make_query_pairs",
    "implicit_bvh_make_query_point",
    "implicit_bvh_make_query_ray",
    "implicit_bvh_make_query_ray_foreach",
    "implicit_bvh_mesh_query_point",
    "implicit_bvh_mesh_query_ray",
    "implicit_bvh_query_aabb",
    "implicit_bvh_query_aabb_next",
    "implicit_bvh_query_point",
    "implicit_bvh_query_ray",
    "sdf_box",
    "sdf_capsule",
    "sdf_cone",
    "sdf_cylinder",
    "sdf_mesh",
    "sdf_plane",
    "sdf_sphere",
    "transform_inertia",
]
