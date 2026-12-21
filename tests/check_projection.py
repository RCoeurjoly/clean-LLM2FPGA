"""Verify every hardware logit using the last layer's captured output."""

import sys

import torch
from transformers import StaticCache

from model.quantize import load_model
from model.quantize_torchao import quantize


@torch.no_grad()
def verify(params, scores, snapshot, steps):
    weights, scales, _, _ = torch.load(params)
    model = quantize(load_model(snapshot)).model
    model.transformer.wte.weight.copy_(weights * scales)
    weights = weights.int()
    count = matches = 0
    error = 0.0
    worst_similarity = 1.0
    with open(scores) as stream:
        for line in stream:
            scale, codes = line.split()
            codes = torch.tensor(list(bytes.fromhex(codes)[::-1]), dtype=torch.uint8)
            scale = torch.tensor(int(scale, 16), dtype=torch.int32).view(torch.float32)
            dots = weights @ codes.view(torch.int8).int()
            expected = dots.float() * scale * scales[:, 0]
            actual = torch.tensor([int(next(stream), 16) for _ in range(len(weights))])
            torch.testing.assert_close(
                actual.int(), expected.view(torch.int32), rtol=0, atol=0
            )
            winner = int(next(stream))
            if not torch.isfinite(expected).all() or winner != expected.argmax().item():
                raise ValueError(f"wrong winning token at step {count}")
            # Independently compare the decoder, including any divergence
            # introduced by the compiler's floating-point reductions.
            if count % 32 == 0:
                token = 7454
                cache = StaticCache(config=model.config, max_cache_len=32)
            reference = model(
                torch.tensor([[token]]), past_key_values=cache, use_cache=True
            ).logits[0, 0]
            matches += int(winner == reference.argmax().item())
            error += (expected - reference).abs().mean().item()
            worst_similarity = min(
                worst_similarity,
                torch.cosine_similarity(expected, reference, dim=0).item(),
            )
            token = winner
            count += 1
    if count != int(steps):
        raise ValueError(f"incomplete trace with {count} predictions")
    print(f"Verified {count * len(weights)} logits and {count} argmax results")
    print(
        f"End to end against tied PyTorch on the same tokens, {matches}/{count} matching predictions, "
        f"mean absolute logit error {error / count:.6f}, minimum cosine similarity {worst_similarity:.6f}"
    )


if __name__ == "__main__":
    verify(*sys.argv[1:])
