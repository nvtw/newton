Fix quantized (``uint16`` and ``uint8``) texture SDFs saturating values
more than a subgrid radius beyond the narrow band, which made the
distance stop growing there and bent the gradient by tens of degrees.
Cached SDFs are rebuilt once because the cache format version changes.
