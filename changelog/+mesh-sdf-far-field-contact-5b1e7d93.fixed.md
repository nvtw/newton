Fix mesh contacts against texture SDFs reporting gaps off by millimetres
and normals off by tens of degrees when the contact point lies outside the
SDF's narrow band or bounds, which gap and speculative contacts often
reach. Such contacts now take their gap and normal from the mesh itself.
