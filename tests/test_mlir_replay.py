"""Execute the compiler stages against the deployed PyTorch model."""

from itertools import chain
import json
import os
from pathlib import Path
import unittest

import numpy as np
import torch
from torch_mlir import ir
from torch_mlir.dialects import arith, func, memref, scf

from board_vectors import cases, decode, replay
from mlir_runner import compile_mlir
from custom_toolchain.pytorch.export_board_model import load_board_model


def sweep():
    """Stress cache reset and cover every possible first token."""
    for token in (0, 50256, 257, 7454):
        yield f"repeat-{token}", torch.full((32,), token)
    yield "alternating", torch.tensor([0, 50256] * 16)
    rng = torch.Generator().manual_seed(20261221)
    for i, window in enumerate(torch.randint(50257, (64, 32), generator=rng)):
        yield f"random-{i}", window
    for token in range(50257):
        yield f"first-{token}", torch.tensor([token])


def observe_logits(module):
    """Capture each logit from a test copy of the actual Calyx input."""
    (main,) = (op for op in module.body.operations if isinstance(op, func.FuncOp))
    # Follow the winner store. Inlining can expose other three-result loops.
    (winner,) = (
        op
        for op in main.entry_block.operations
        if isinstance(op, memref.StoreOp) and op.memref == main.arguments[1]
    )
    loop = winner.value.owner.opview
    if (
        not isinstance(loop, scf.WhileOp)
        or len(loop.results) != 3
        or winner.value != loop.results[2]
    ):
        raise ValueError("expected the winner from the index, score and token loop")
    scan = loop.after.blocks[0]
    (compare,) = (op for op in scan.operations if isinstance(op, arith.CmpFOp))
    if (
        compare.predicate.value != arith.CmpFPredicate.OGT
        or compare.rhs != scan.arguments[1]
    ):
        raise ValueError("expected a strict comparison against the best logit")
    scores = main.entry_block.add_argument(
        ir.MemRefType.get([50257], ir.F32Type.get()), ir.Location.unknown()
    )
    main.function_type = ir.TypeAttr.get(
        ir.FunctionType.get([arg.type for arg in main.arguments], [])
    )
    with ir.InsertionPoint(compare):
        memref.store(compare.lhs, scores, [scan.arguments[0]])
    module.operation.verify()


def bits(actual, expected, context):
    # Include the sign of zero. NaNs must never reach an observed output.
    if actual.is_floating_point():
        if not torch.isfinite(actual).all():
            raise AssertionError(f"{context}: nonfinite result")
        actual, expected = actual.view(torch.int32), expected.view(torch.int32)
    torch.testing.assert_close(
        actual, expected, rtol=0, atol=0, msg=lambda m: f"{context}\n{m}"
    )


class ExactBoardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.board = Path(os.environ["BOARD_MODEL"])
        cls.params = torch.load(cls.board / "params.pt")
        cls.windows = cases()
        cls.reference = (
            json.loads(Path(os.environ["BOARD_REFERENCE"]).read_text())
            if "BOARD_REFERENCE" in os.environ
            else {}
        )

    def test_fixed_inputs_cover_both_previous_mismatches(self):
        self.assertEqual(len(self.windows), 8)
        self.assertEqual(sum(map(len, self.windows.values())), 226)
        once = self.windows["once"]
        self.assertEqual(len(once), 32)
        self.assertEqual(once[[17, 28]].tolist(), [2354, 673])
        self.assertEqual(self.windows["edges"].tolist(), [50256, 0])
        if self.reference:
            self.assertEqual(self.windows.keys(), self.reference.keys())

    @torch.no_grad()
    def test_lowered_block_matches_export_bit_for_bit(self):
        block = compile_mlir(Path(os.environ["BOARD_LOOPS"]).read_text())
        names = ("hidden", "key", "value", "codes", "scale")
        for i, n, args, expected in decode(
            self.board, self.params, self.windows["once"]
        ):
            result = [torch.empty_like(v) for v in expected]
            block(*args, *result)
            for name, actual, wanted in zip(names, result, expected, strict=True):
                bits(
                    actual,
                    wanted,
                    f"loops, position {i}, token {self.windows['once'][i]}, block {n}, {name}",
                )

    def check_images(self, images, model):
        def read(name):
            with (images / f"{name}.hex").open("rb") as stream:
                return torch.from_numpy(
                    np.fromiter((int(s, 16) for s in stream), dtype=np.int64)
                )

        constants = json.loads((images.parent / "constants.json").read_text())
        bias, weight, mask = constants
        norm = model.transformer.ln_f
        for name, value in [(bias, norm.bias), (weight, norm.weight)]:
            bits(read(name).int().view(torch.float32), value, f"final norm {name}")
        causal = model.transformer.h[0].attn.attention.bias[..., :32, :32]
        bits(read(mask), causal.long().flatten(), "causal mask")
        for path in images.glob("*.hex"):
            i = int(path.stem.removeprefix("mem_"))
            if i in (0, 1, 4, 5) or (i >= 25 and path.stem not in constants):
                self.assertFalse(
                    read(path.stem).any(),
                    f"expected zero initialization of {path.stem}",
                )
        return read("mem_2")

    @torch.no_grad()
    def test_scheduled_model_matches_pytorch(self):
        with ir.Context(), ir.Location.unknown():
            module = ir.Module.parse(Path(os.environ["BOARD_FLAT"]).read_text())
            observe_logits(module)
            step = compile_mlir(str(module))
        model = load_board_model(os.environ["MODEL_SNAPSHOT"])
        codes, _, embeddings, banks = self.params
        rows, width = codes.shape

        # The numerical check can run before Calyx, even for designs too
        # large to place. Deployment also replays the converted RTL image.
        if "BOARD_IMAGES" in os.environ:
            vocab = self.check_images(Path(os.environ["BOARD_IMAGES"]), model)
        else:
            vocab = torch.tensor(
                json.loads((self.board / "weights.json").read_bytes())["mem_2"]
            )
        # LLVM stores i36 values in 64-bit slots.
        vocab = vocab.reshape(rows, width // 4)
        keys = torch.full((len(banks[0]), len(embeddings), width), float("nan"))
        values = torch.full_like(keys, float("nan"))
        buffers = (vocab, embeddings, keys, values, *banks)
        # Reuse the compiled cache across contexts, including stale nonzero rows.
        positions = logits = 0
        extended = "BOARD_SWEEP" in os.environ
        for w, tokens in chain(self.windows.items(), sweep() if extended else ()):
            if w in self.reference:
                self.assertEqual(tokens.tolist(), self.reference[w]["input"])
            for i, (expected, layers) in enumerate(replay(model, tokens)):
                t = tokens[i]
                context = f"flat, window {w}, position {i}, token {t}"
                request = torch.tensor([t, i], dtype=torch.int32)
                winner = torch.full((1,), -1, dtype=torch.int32)
                scores = torch.full_like(expected, float("nan"))
                step(request, winner, *buffers, scores)
                bits(scores, expected, f"{context}, logits")
                self.assertEqual(winner.item(), expected.argmax().item(), context)
                if w in self.reference:
                    self.assertEqual(
                        winner.item(), self.reference[w]["tied"][i], context
                    )
                for n, layer in enumerate(layers):
                    for actual, ref in [(keys, layer.keys), (values, layer.values)]:
                        bits(
                            actual[n, i],
                            ref[0, :, i].reshape(width),
                            f"{context}, cache {n}",
                        )
                positions += 1
                logits += scores.numel()
        self.assertEqual(positions, 226 + (69 * 32 + 50257 if extended else 0))
        self.assertEqual(logits, positions * rows)
        print(
            f"Bit-exact logits {logits:,}, cache updates and winners at {positions} positions"
        )

    @unittest.skipUnless("BOARD_SWEEP" in os.environ, "extended board sweep")
    def test_all_finite_kernel_inputs(self):
        run = compile_mlir(Path(os.environ["BOARD_SWEEP"]).read_text())
        n = 1 << 20
        t, e = torch.empty(n), torch.empty(n)
        for start in range(0, 0x7F800000, n):
            x = torch.arange(start, start + n, dtype=torch.int32).view(torch.float32)
            exp = (-x).exp()
            for signed in (x, -x):
                run(signed, t, e)
                bits(t, signed.tanh(), f"tanh block {start:#x}")
                bits(e, exp, f"exp block {start:#x}")


if __name__ == "__main__":
    unittest.main()
