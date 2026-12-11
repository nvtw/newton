Allow automatic `max_triangle_pairs` sizing with deterministic mesh contact
ordering or contact matching to exceed 4,194,303 slots, up to 16,777,215.
Larger buffers use more memory, can retain more contacts, and can select
different winners when nearby scores quantize to the same value.
