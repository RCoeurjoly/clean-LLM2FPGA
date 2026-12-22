"""Report compiled Calyx allocations independently of implementation success."""

import json
from pathlib import Path
import sys

from tools.board_fit import LIMITS


def memory_shapes(interface):
    return {
        bank["name"]: (bank["data_width"], bank["total_size"], bank["idx_sizes"][0])
        for bank in interface["memories"]
    }


def report(config, memories):
    width = config["hidden_size"]
    layers = config["num_layers"]
    cache = 32 * width * layers
    expected = [
        (32, 2),
        (32, 1),
        (36, config["vocab_size"] * (width // 4)),
        (32, 32 * width),
        (32, cache),
        (32, cache),
    ]
    for i, shape in enumerate(expected):
        if memories[f"mem_{i}"][:2] != shape:
            raise ValueError(f"mem_{i} does not match checkpoint shape {shape}")
    bits = {name: w * size for name, (w, size, _) in memories.items()}
    # External memory order follows the signature of the MLIR step function.
    allocation = {
        "host": bits["mem_0"] + bits["mem_1"],
        "vocabulary": bits["mem_2"],
        "positions": bits["mem_3"],
        "kv_cache": bits["mem_4"] + bits["mem_5"],
        "decoder_parameters": sum(bits[f"mem_{i}"] for i in range(6, 25)),
    }
    total = sum(bits.values())
    allocation["scratch"] = total - sum(allocation.values())
    return {
        "hidden_size": width,
        "num_heads": config["num_heads"],
        "num_layers": layers,
        "memories": len(memories),
        "allocation_bits": allocation,
        "total_bits": total,
        "total_mib": round(total / (8 * 2**20), 3),
        "device_bram_bits": LIMITS["bram18"] * 18 * 1024,
    }


if __name__ == "__main__":
    config, interface = map(Path, sys.argv[1:])
    result = report(
        json.loads(config.read_text()), memory_shapes(json.loads(interface.read_text()))
    )
    print(json.dumps(result, indent=2))
