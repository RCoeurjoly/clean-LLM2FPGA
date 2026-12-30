"""Generate memory initialization files and SV declarations from Calyx YXI."""

import json
import struct
import sys
from pathlib import Path


def generate(output, interface, memories, weights=None):
    ports = {m["name"]: m for m in interface["memories"]}
    if interface["toplevel"] != "main" or ports.keys() != memories.keys():
        raise ValueError("Calyx interface and memory list disagree")
    if len(ports) != len(interface["memories"]):
        raise ValueError("duplicate memory in Calyx interface")
    constants = {n: m["data"] for n, m in memories.items() if m["data"] is not None}
    if weights is not None:
        if weights.keys() != {f"mem_{i}" for i in (2, 3, *range(6, 25))}:
            raise ValueError("expected vocabulary, positions and 19 decoder banks")
        if not weights.keys() <= memories.keys() - constants.keys():
            raise ValueError("weights require uninitialized Calyx banks")
    data = constants | (weights or {})
    images = output / "images"
    images.mkdir()
    banks, config = [], []
    for name, memory in memories.items():
        port = ports[name]
        width, size = memory["width"], memory["size"]
        (addr,) = port["idx_sizes"]
        if (
            port["memory_type"] != "Sequential"
            or port["dimensions"] != 1
            or (port["data_width"], port["total_size"]) != (width, size)
        ):
            raise ValueError(f"invalid interface for {name}")
        path = images / f"{name}.hex"
        if name not in data:
            path.write_text("0\n" * size)
        else:
            words = data[name]
            if len(words) != size:
                raise ValueError(f"wrong image size for {name}")
            if words and isinstance(words[0], float):
                if width != 32:
                    raise ValueError(f"expected a float32 bank for {name}")
                words = memoryview(struct.pack(f"={size}f", *words)).cast("I")
            mask = (1 << width) - 1
            with path.open("w") as stream:
                stream.writelines(f"{word & mask:x}\n" for word in words)

        if name in ("mem_0", "mem_1"):
            prefix = "TOKEN" if name == "mem_0" else "LOGIT"
            fields = {"BITS": width, "ADDR": addr, "COUNT": size, "IMAGE": f'"{path}"'}
            config.extend(f"`define {prefix}_{k} {v}" for k, v in fields.items())
        else:
            banks.append(f'`BANK({name}, {width}, {size}, {addr}, "{path}")')

    (output / "constants.json").write_text(json.dumps(list(constants)))
    (output / "config.svh").write_text("\n".join(config) + "\n")
    (output / "banks.svh").write_text("\n".join(banks) + "\n")


if __name__ == "__main__":
    output, *inputs = map(Path, sys.argv[1:])
    generate(output, *(json.loads(path.read_bytes()) for path in inputs))
