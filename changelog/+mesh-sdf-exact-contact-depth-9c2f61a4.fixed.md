Fix mesh contacts against texture SDFs reporting depths that step in
1/256 of an interpolation cell (over a millimetre in coarse cells), which
kept bodies resting on SDF meshes jittering. The edge search still uses
hardware-filtered samples, but each accepted contact now takes its depth
from the exact float32 trilinear interpolant.
