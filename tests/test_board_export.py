from itertools import islice
import os
from pathlib import Path
import unittest

import torch

from board_vectors import decode, replay
from custom_toolchain.pytorch.quantize import load_model, token_windows
from custom_toolchain.pytorch.quantize_torchao import quantize


class BoardTests(unittest.TestCase):
    @torch.no_grad()
    def test_incremental_decoder_and_embedding_against_the_checkpoint(self):
        model = quantize(load_model(os.environ["MODEL_SNAPSHOT"])).model
        board = Path(os.environ["BOARD_MODEL"])
        params = torch.load(board / "params.pt")
        codes, scales, _, _ = params
        torch.testing.assert_close(codes, model.lm_head.weight.qdata, atol=0, rtol=0)
        torch.testing.assert_close(scales, model.lm_head.weight.scale, atol=0, rtol=0)
        windows = token_windows(Path(os.environ["CALIBRATION"]))

        def logits(inputs):
            return torch.stack([row for w in inputs for row, _ in replay(model, w[0])])

        baseline = logits(windows)
        model.transformer.wte.weight.copy_(codes * scales)
        tied = logits(windows)
        self.assertTrue(torch.isfinite(tied).all())
        matches = (tied.argmax(1) == baseline.argmax(1)).sum().item()
        error = (tied - baseline).abs().mean().item()
        print(
            f"Tied embedding, {matches}/{len(tied)} matching predictions, mean absolute logit error {error:.6f}"
        )

        # Match the entire vocabulary at every position, including the two
        # extreme token IDs and deliberately uninitialized cache entries.
        tokens = windows[-1]
        tokens[0, 0] = 50256
        tokens[0, -1] = 0
        expected = logits([tokens])
        projection = torch.export.load(board / "projection.pt2").module()
        project = torch.vmap(projection, in_dims=(None, None, 0, 0), chunk_size=4096)
        weights = codes.contiguous().view(torch.int32)
        checked = 0
        for i, n, _, outputs in decode(board, params, tokens[0]):
            if n + 1 != model.config.num_layers:
                continue
            q, scale = outputs[-2:]
            actual = project(q.contiguous().view(torch.int32), scale, weights, scales)[
                :, 0
            ]
            torch.testing.assert_close(actual, expected[i], rtol=0, atol=0)
            checked += 1
        self.assertEqual(checked, len(expected))

    def test_rtl_memory_images_match_the_selected_checkpoint(self):
        board = Path(os.environ["BOARD_MODEL"])
        images = Path(os.environ["BOARD_IMAGES"])
        codes, scales, positions, banks = torch.load(board / "params.pt")

        # Decode the actual synthesis inputs independently of the packer.
        # Read in chunks so the widest checkpoint stays inexpensive to check.
        def read(stream, count):
            return torch.tensor(
                [int(line, 16) for line in islice(stream, count)], dtype=torch.int64
            )

        with (images / "mem_2.hex").open("rb") as stream:
            for start in range(0, len(codes), 1024):
                rows = codes[start : start + 1024]
                words = read(stream, rows.numel() // 4).reshape(len(rows), -1)
                torch.testing.assert_close(words.int().view(torch.int8), rows)
                self.assertFalse((words[:, :-8] >> 32).any())
                self.assertFalse((words[:, -8:] >> 36).any())
                bits = ((words[:, -8:] >> 32) << torch.arange(28, -1, -4)).sum(dim=1)
                expected = scales[start : start + len(rows), 0].view(torch.int32)
                torch.testing.assert_close(bits.int(), expected)
            self.assertEqual(stream.read(1), b"")

        for i, tensor in [(3, positions), *enumerate(banks, 6)]:
            with self.subTest(memory=i), (images / f"mem_{i}.hex").open("rb") as stream:
                dtype = torch.int32 if tensor.dtype == torch.float32 else torch.uint8
                values = tensor.contiguous().view(dtype).flatten()
                for chunk in values.split(262144):
                    actual = read(stream, len(chunk))
                    torch.testing.assert_close(actual, chunk.long() & 0xFFFFFFFF)
                self.assertEqual(stream.read(1), b"")


if __name__ == "__main__":
    unittest.main()
