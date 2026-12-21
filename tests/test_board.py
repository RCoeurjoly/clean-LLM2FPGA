from itertools import islice
import json
import os
from pathlib import Path
import unittest

import torch
from transformers import StaticCache

from model.quantize import load_model, token_windows
from model.quantize_torchao import quantize
from tools.bind_memories import memory_shapes
from tools.board_fit import check_bram_sites, check_placement, resources
from tools.board_memory import report


class BoardTests(unittest.TestCase):
    def test_memory_report_checks_the_compiled_model(self):
        config = json.loads(
            (Path(os.environ["MODEL_SNAPSHOT"]) / "config.json").read_text()
        )
        memories = memory_shapes(Path(os.environ["BOARD_FUTIL"]).read_text())
        details = report(config, memories)
        bits = details["allocation_bits"]
        width = config["hidden_size"]
        self.assertEqual(bits["vocabulary"], 36 * config["vocab_size"] * width // 4)
        self.assertEqual(bits["kv_cache"], 2 * config["num_layers"] * 32 * width * 32)
        self.assertGreater(bits["scratch"], 0)
        for key in ("num_layers", "hidden_size"):
            with self.assertRaises(ValueError):
                report(config | {key: config[key] * 2}, memories)

    def test_check_packed_sites_after_placement(self):
        used = {"bram18": 5, "dsp": 1}
        packed = {
            "RAMB36E1_RAMB36E1": 2,
            "RAMB18E1_RAMB18E1": 1,
            "DSP48E1_DSP48E1": 1,
            "SLICE_LUTX": 5,
            "SLICE_FFX": 3,
        }
        placement = {"packed": packed, "lut_sites": 4, "slices": 2}
        self.assertEqual(
            check_placement(placement, used), {"lut": 4, "ff": 3, "slices": 2}
        )
        for invalid in (
            placement | {"slices": 74651},
            placement | {"lut_sites": 6},
            placement | {"packed": packed | {"RAMB18E1_RAMB18E1": 0}},
            placement | {"packed": packed | {"DSP48E1_DSP48E1": 0}},
        ):
            with self.assertRaises(ValueError):
                check_placement(invalid, used)

    def test_check_distinct_bram_halves_in_the_route(self):
        lo = "BRAM_L_X6Y0.RAMB18_Y0.IN_USE\n"
        hi = "BRAM_L_X6Y0.RAMB18_Y1.IN_USE\n"
        other = "BRAM_R_X17Y0.RAMB18_Y1.IN_USE\n"
        self.assertEqual(
            check_bram_sites([lo, hi, other, "CLBLL_X1Y1.A.IN_USE\n"], 3), 2
        )
        with self.assertRaises(ValueError):
            check_bram_sites([lo, hi, lo], 3)

    @torch.no_grad()
    def test_incremental_decoder_and_embedding_against_the_checkpoint(self):
        model = quantize(load_model(os.environ["MODEL_SNAPSHOT"])).model
        board = Path(os.environ["BOARD_MODEL"])
        codes, scales, positions, banks = torch.load(board / "params.pt")
        torch.testing.assert_close(codes, model.lm_head.weight.qdata, atol=0, rtol=0)
        torch.testing.assert_close(scales, model.lm_head.weight.scale, atol=0, rtol=0)
        windows = token_windows(Path(os.environ["CALIBRATION"]))

        def replay(tokens):
            cache = StaticCache(config=model.config, max_cache_len=32)
            return torch.stack(
                [
                    model(
                        token.reshape(1, 1), past_key_values=cache, use_cache=True
                    ).logits[0, 0]
                    for token in tokens[0]
                ]
            )

        baseline = torch.cat([replay(tokens) for tokens in windows])
        model.transformer.wte.weight.copy_(codes * scales)
        tied = torch.cat([replay(tokens) for tokens in windows])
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
        expected = replay(tokens)
        layer = torch.export.load(board / "model.pt2").module()
        projection = torch.export.load(board / "projection.pt2").module()
        project = torch.vmap(projection, in_dims=(None, None, 0, 0), chunk_size=4096)
        weights = codes.contiguous().view(torch.int32)
        layers = model.config.num_layers
        keys = torch.full((layers, 32, model.config.hidden_size), float("nan"))
        values = torch.full_like(keys, float("nan"))
        for i, token in enumerate(tokens[0]):
            hidden = positions[i]
            row = codes[token]
            mask = torch.arange(32, dtype=torch.int32) - i
            for n in range(layers):
                hidden, key, value, q, scale = layer(
                    hidden,
                    row,
                    scales[token],
                    mask,
                    keys[n],
                    values[n],
                    *(bank[n] for bank in banks),
                )
                keys[n, i], values[n, i] = key, value
                row = torch.zeros_like(row)
            actual = project(q.contiguous().view(torch.int32), scale, weights, scales)[
                :, 0
            ]
            torch.testing.assert_close(actual, expected[i], rtol=0, atol=0)

    def test_fit_counts_shared_bram_sites_and_memory_luts(self):
        cells = {"RAMB36E1": 954, "RAMB18E1": 2, "LUT6": 7, "RAM64M": 3}
        used = resources(cells)
        self.assertEqual(used["bram18"], 1910)
        self.assertEqual(used["lut"], 19)
        self.assertEqual(used["memory_lut"], 12)
        for extra in ({"RAMB18E1": 3}, {"DSP48E1": 1921}, {"$mem_v2": 1}):
            with self.assertRaises(ValueError):
                resources(cells | extra)

        for cell in ("RAM32X1S", "RAM64X1S", "RAM128X1S", "RAM256X1S"):
            with self.subTest(cell=cell), self.assertRaisesRegex(ValueError, cell):
                resources({cell: 1})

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
