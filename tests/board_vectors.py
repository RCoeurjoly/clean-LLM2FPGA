"""Fixed 1M inputs and PyTorch references shared by offline and FPGA tests."""

import json
import os
from pathlib import Path

import torch
from transformers import StaticCache

from custom_toolchain.pytorch.export_board_model import load_board_model
from custom_toolchain.pytorch.quantize import load_model, token_windows
from custom_toolchain.pytorch.quantize_torchao import quantize


def cases():
    # Freeze the 32 *inputs* from the original "Once" board run. Feeding
    # predictions back would change the history after position 18.
    calibration = Path(os.environ["CALIBRATION"])
    # GPT-2 token IDs for "Once upon a time, ... she found a big".
    prompt = [
        7454,
        2402,
        257,
        640,
        11,
        612,
        373,
        257,
        1310,
        2576,
        3706,
        20037,
        13,
        1375,
        6151,
        284,
        711,
        2354,
        290,
        7301,
        262,
        995,
        1088,
        607,
        13,
        1881,
        1110,
        11,
        673,
        1043,
        257,
        1263,
    ]
    return {
        "once": torch.tensor(prompt),
        "edges": torch.tensor([50256, 0]),
        **{f"calibration-{i}": w[0] for i, w in enumerate(token_windows(calibration))},
    }


def replay(model, tokens):
    """Run the full PyTorch model with a fresh Hugging Face cache."""
    cache = StaticCache(config=model.config, max_cache_len=32)
    for t in tokens:
        result = model(t.reshape(1, 1), past_key_values=cache, use_cache=True)
        yield result.logits[0, 0], cache.layers


def decode(board, params, tokens):
    """Exercise the standalone export, including initially invalid cache rows."""
    layer = torch.export.load(board / "model.pt2").module()
    codes, scales, positions, banks = params
    keys = torch.full((len(banks[0]), 32, codes.size(1)), float("nan"))
    values = torch.full_like(keys, float("nan"))
    for i, t in enumerate(tokens):
        hidden, row = positions[i], codes[t]
        mask = torch.arange(32, dtype=torch.int32) - i
        for n in range(len(keys)):
            args = (
                hidden,
                row,
                scales[t],
                mask,
                keys[n],
                values[n],
                *(b[n] for b in banks),
            )
            result = layer(*args)
            yield i, n, args, result
            hidden, keys[n, i], values[n, i], _, _ = result
            row = torch.zeros_like(row)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        snapshot = os.environ["MODEL_SNAPSHOT"]
        models = {
            "tied": load_board_model(snapshot),
            "torchao": quantize(load_model(snapshot)).model,
            "fp32": load_model(snapshot).model,
        }
        results = {}
        for name, ids in cases().items():
            results[name] = {"input": ids.tolist()}
            for key, model in models.items():
                results[name][key] = [
                    row.argmax().item() for row, _ in replay(model, ids)
                ]
        print(json.dumps(results))
