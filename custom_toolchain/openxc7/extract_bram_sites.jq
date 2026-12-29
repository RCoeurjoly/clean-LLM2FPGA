# Frame verification needs only the physical site of each block RAM.
{brams: map_values(select(.type | startswith("RAMB")) | .site)}
