"""Initialize the compiler's external memories with the banked checkpoint."""

import json
from pathlib import Path
import sys

import torch

from tools.bind_memories import bind


def vocabulary(codes, scales):
    """Pack four INT8 codes and one scale nibble per 36-bit BRAM word."""
    if (
        codes.dtype != torch.int8
        or codes.ndim != 2
        or codes.shape[1] < 32
        or codes.shape[1] % 4
    ):
        raise ValueError("expected rows of at least eight packed INT8 words")
    if scales.dtype != torch.float32 or tuple(scales.shape) != (len(codes), 1):
        raise ValueError("expected one FP32 scale per vocabulary row")
    words = codes.contiguous().view(torch.int32).long() & 0xFFFFFFFF
    bits = scales.contiguous().view(torch.int32)
    nibbles = (bits >> torch.arange(28, -1, -4)) & 15
    words[:, -8:] |= nibbles << 32
    return words.flatten().tolist()


def initialize(images, params):
    codes, scales, positions, banks = params
    if len(codes) != 50257 or positions.shape != (32, codes.shape[1]):
        raise ValueError("incompatible TinyStories geometry")
    if len(banks) != 19 or any(len(bank) != len(banks[0]) for bank in banks):
        raise ValueError("expected 19 parameters per decoder layer")
    images["mem_2"]["data"] = vocabulary(codes, scales)
    images["mem_3"]["data"] = positions.flatten().tolist()
    # Memories 4 and 5 are the persistent key and value caches.
    for i, bank in enumerate(banks, 6):
        image = images[f"mem_{i}"]
        if bank.element_size() * 8 != image["format"]["width"]:
            raise ValueError(f"unexpected width for parameter bank {i}")
        image["data"] = bank.flatten().tolist()


if __name__ == "__main__":
    program, memories, params, out = map(Path, sys.argv[1:])
    images = json.loads(memories.read_text())
    initialize(images, torch.load(params))
    bind(program.read_text(), images, out, interface=((32, 2, 1), (32, 1, 1)))
