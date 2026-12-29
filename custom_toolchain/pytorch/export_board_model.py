"""Export one reusable, incremental TinyStories decoder block."""

import json
from pathlib import Path
import sys

import torch
from torchao.quantization.quantize_.common import _choose_quant_func_and_quantize_tensor
from torchao.utils import unwrap_tensor_subclass

from custom_toolchain.pytorch.quantize import load_model
from custom_toolchain.pytorch.quantize_torchao import export_model, quantize

CONTEXT = 32


@torch.no_grad()
def load_board_model(snapshot):
    """Quantize the linears and tie the input embedding to the INT8 head."""
    model = quantize(load_model(snapshot)).model
    head = model.lm_head.weight
    model.transformer.wte.weight.copy_(head.qdata * head.scale)
    return model


def export_weights(path, head, positions, banks):
    """Export the PyTorch tensors in board port order for Calyx's data converter."""
    # Four INT8 codes per word. Store a nibble of the corresponding scale
    # in the high bits of each of the last eight 36-bit words of a row.
    words = head.qdata.contiguous().view(torch.int32).long() & 0xFFFFFFFF
    bits = head.scale.contiguous().view(torch.int32)
    words[:, -8:] |= ((bits >> torch.arange(28, -1, -4)) & 15) << 32
    # The first two ports are the host interface. Ports 4 and 5 are caches.
    with path.open("w") as stream:
        json.dump(
            {
                f"mem_{i}": tensor.flatten().tolist()
                for i, tensor in [(2, words), (3, positions), *enumerate(banks, 6)]
            },
            stream,
            allow_nan=False,
            separators=(",", ":"),
        )


class Projection(torch.nn.Module):
    """TorchAO's INT8 row dot product with four signed lanes per memory read."""

    def forward(self, codes, act_scale, weights, scale):
        def lane(x, k):
            return (x >> (8 * k)).to(torch.int8).to(torch.int32)

        dot = sum(lane(weights, k) * lane(codes, k) for k in range(4))
        total = dot.sum(dtype=torch.int32).reshape(1)
        return total.float() * act_scale * scale


class Cache:
    """Present a fixed-size cache to GPT-Neo and capture only the new rows."""

    def __init__(self, mask, keys, values):
        self.mask = mask[:, None]
        self.keys = keys
        self.values = values

    def update(self, key, value, layer, kwargs):
        width = self.keys.shape[1]
        self.key = key.reshape(width)
        self.value = value.reshape(width)

        def append(past, new):
            # Future cache entries can be uninitialized, including NaNs.
            rows = torch.where(self.mask < 0, past, new)
            return rows.reshape(1, CONTEXT, key.shape[1], key.shape[-1]).transpose(1, 2)

        return append(self.keys, self.key), append(self.values, self.value)


class Decoder(torch.nn.Module):
    def __init__(self, model, names):
        super().__init__()
        self.names = names
        self.block = model.transformer.h[0]
        self.norm = model.transformer.ln_f
        self.activation = model.lm_head.weight.act_quant_kwargs
        attention = self.block.attn.attention
        attention.bias = attention.bias[:, :, :CONTEXT, :CONTEXT].clone()

    def forward(self, hidden, codes, scale, mask, keys, values, *weights):
        # On layer zero hidden is the position embedding. Subsequent layers
        # take the previous output and supply zero codes.
        width = hidden.shape[0]
        x = (hidden + codes * scale).reshape(1, 1, width)
        cache = Cache(mask, keys, values)
        bias = torch.where(mask > 0, torch.finfo(x.dtype).min, 0.0)
        y, _ = torch.func.functional_call(
            self.block,
            dict(zip(self.names, weights)),
            (x,),
            dict(layer_past=cache, attention_mask=bias.reshape(1, 1, 1, CONTEXT)),
        )
        q = _choose_quant_func_and_quantize_tensor(self.norm(y), self.activation)
        return (
            y.reshape(width),
            cache.key,
            cache.value,
            q.qdata.reshape(width),
            q.scale.reshape(1),
        )


def export_decoder(model):
    config = model.config
    width = config.hidden_size
    if (
        not config.tie_word_embeddings
        or config.vocab_size != 50257
        or config.num_heads != 16
        or width < 32
        or width % config.num_heads
    ):
        raise ValueError("expected a tied TinyStories GPT-Neo checkpoint")
    blocks = unwrap_tensor_subclass(model.transformer.h)
    # Local and global attention have the same causal mask in this window.
    if not blocks or len(blocks) != config.num_layers or config.window_size < CONTEXT:
        raise ValueError("expected decoder layers covering the full context")
    states = [block.state_dict() for block in blocks]
    names = list(states[0])
    banks = [torch.stack([state[name] for state in states]) for name in names]
    decoder = Decoder(model, names).eval()
    args = (
        torch.zeros(width),
        torch.zeros(width, dtype=torch.int8),
        torch.ones(1),
        torch.arange(CONTEXT, dtype=torch.int32),
        torch.zeros(CONTEXT, width),
        torch.zeros(CONTEXT, width),
        *(bank[0] for bank in banks),
    )
    return export_model(decoder, *args), banks


if __name__ == "__main__":
    snapshot, output = map(Path, sys.argv[1:])
    torch.set_num_threads(1)
    with torch.no_grad():
        model = load_board_model(snapshot)
        head = model.lm_head.weight
        words = model.config.hidden_size // 4
        positions = model.transformer.wpe.weight[:CONTEXT].clone()
        program, banks = export_decoder(model)
        torch.export.save(program, output / "model.pt2")
        projection = export_model(
            Projection().eval(),
            torch.zeros(words, dtype=torch.int32),
            torch.ones(1),
            torch.ones(words, dtype=torch.int32),
            torch.ones(1),
        )
        torch.export.save(projection, output / "projection.pt2")
        torch.save((head.qdata, head.scale, positions, banks), output / "params.pt")
        export_weights(output / "weights.json", head, positions, banks)
