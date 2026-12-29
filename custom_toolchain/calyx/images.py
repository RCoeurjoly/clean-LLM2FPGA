"""Generate memory initialization files and SV declarations from Calyx YXI."""

import json
import struct
import sys
from pathlib import Path


def generate(output, interface, memories, weights):
    ports = {m["name"]: m for m in interface["memories"]}
    if interface["toplevel"] != "main" or ports.keys() != memories.keys():
        raise ValueError("Calyx interface and memory list disagree")
    if weights and set(weights) != {f"mem_{i}" for i in (2, 3, *range(6, 25))}:
        raise ValueError("expected vocabulary, positions and 19 decoder banks")
    images = output / "images"
    images.mkdir()
    constants = []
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
        data = memory["data"]
        if data is not None:
            constants.append(name)
        elif name in weights:
            data = weights[name]
            if isinstance(data[0], float):
                if width != 32:
                    raise ValueError(f"expected a float32 bank for {name}")
                data = [int.from_bytes(struct.pack("<f", x), "little") for x in data]
        path = images / f"{name}.hex"
        if data is None:
            path.write_text("0\n" * size)
        else:
            if len(data) != size:
                raise ValueError(f"wrong image size for {name}")
            mask = (1 << width) - 1
            with path.open("w") as stream:
                stream.writelines(f"{word & mask:x}\n" for word in data)

        if name in ("mem_0", "mem_1"):
            prefix = "TOKEN" if name == "mem_0" else "LOGIT"
            for field, value in [
                ("BITS", width),
                ("ADDR", addr),
                ("COUNT", size),
                ("IMAGE", f'"{path}"'),
            ]:
                config.append(f"`define {prefix}_{field} {value}")
        else:
            banks.append(f'`BANK({name}, {width}, {size}, {addr}, "{path}")')

    (output / "constants.json").write_text(json.dumps(constants))
    (output / "config.svh").write_text("\n".join(config) + "\n")
    (output / "banks.svh").write_text("\n".join(banks) + "\n")


if __name__ == "__main__":
    output, interface, memories, *weights = map(Path, sys.argv[1:])
    generate(
        output,
        json.loads(interface.read_bytes()),
        json.loads(memories.read_bytes()),
        json.loads(weights[0].read_bytes()) if weights else {},
    )
