"""Report compiled Calyx allocations independently of implementation success."""

import json
import sys
from pathlib import Path


def memory_shapes(interface):
    return {
        bank["name"]: (bank["data_width"], bank["total_size"], bank["idx_sizes"][0])
        for bank in interface["memories"]
    }


def report(config, memories):
    width, layers = config["hidden_size"], config["num_layers"]
    positions = 32 * width
    cache = (32, positions * layers)

    def bits(i, expected=None):
        w, size, _ = memories[f"mem_{i}"]
        if expected is not None and (w, size) != expected:
            raise ValueError(f"mem_{i} does not match checkpoint shape {expected}")
        return w * size

    # External memory order follows the signature of the MLIR step function.
    allocation = {
        "host": bits(0, (32, 2)) + bits(1, (32, 1)),
        "vocabulary": bits(2, (36, config["vocab_size"] * (width // 4))),
        "positions": bits(3, (32, positions)),
        "kv_cache": bits(4, cache) + bits(5, cache),
        "decoder_parameters": sum(bits(i) for i in range(6, 25)),
    }
    total = sum(w * size for w, size, _ in memories.values())
    allocation["scratch"] = total - sum(allocation.values())
    return {
        "hidden_size": width,
        "num_heads": config["num_heads"],
        "num_layers": layers,
        "memories": len(memories),
        "allocation_bits": allocation,
        "total_bits": total,
        "total_mib": round(total / (8 * 2**20), 3),
    }


if __name__ == "__main__":
    config, interface = (json.loads(Path(p).read_bytes()) for p in sys.argv[1:])
    print(json.dumps(report(config, memory_shapes(interface)), indent=2))
