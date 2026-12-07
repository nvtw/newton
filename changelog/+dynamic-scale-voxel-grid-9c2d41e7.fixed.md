Fix ``CollisionPipeline(dynamic_shape_scale=True)`` reducing mesh and
heightfield contacts on the voxel grid of the construction-time scale.
After a rescale, the grid now follows the updated
``Model.shape_collision_aabb_lower``/``upper``, so contacts match a rebuilt model.
