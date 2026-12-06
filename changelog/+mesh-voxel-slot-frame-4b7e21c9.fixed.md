Fix mesh-mesh SDF contact reduction indexing a pair's shared voxel depth
slots in each search direction's own shape frame, which aliased unrelated
regions of the two meshes into one slot. Both directions now use the
smaller shape's frame and voxel grid.
