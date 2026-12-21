from itertools import islice
import os
from pathlib import Path
import unittest

import torch
from transformers import StaticCache

from model.quantize import load_model, token_windows
from model.quantize_torchao import quantize


class BoardTests(unittest.TestCase):
    def test_memory_report_checks_checkpoint_against_lowered_shapes(self):
        from tools.board_memory import report

        config = {
            "num_layers": 4,
            "hidden_size": 768,
            "num_heads": 16,
            "vocab_size": 50257,
        }
        memories = {
            "mem_0": (32, 2, 1),
            "mem_1": (32, 1, 1),
            "mem_2": (36, 50257 * 192, 24),
            "mem_3": (32, 32 * 768, 15),
            "mem_4": (32, 4 * 32 * 768, 17),
            "mem_5": (32, 4 * 32 * 768, 17),
        }
        for i in range(6, 25):
            memories[f"mem_{i}"] = (32, 4 * 768, 12)
        memories["mem_25"] = (8, 768, 10)
        details = report(config, memories)
        self.assertEqual(details["allocation_bits"]["vocabulary"], 36 * 50257 * 192)
        self.assertEqual(details["allocation_bits"]["kv_cache"], 2 * 4 * 32 * 768 * 32)
        self.assertEqual(details["allocation_bits"]["scratch"], 8 * 768)
        self.assertGreater(details["total_bits"], details["device_bram_bits"])
        for key, value in (("num_layers", 8), ("hidden_size", 512)):
            with self.assertRaises(ValueError):
                report(config | {key: value}, memories)

    def test_vocabulary_layout_scales_with_hidden_width(self):
        from tools.bind_board import vocabulary

        for width in (64, 128, 256, 512, 768, 1024):
            with self.subTest(width=width):
                codes = torch.arange(2 * width).reshape(2, width).to(torch.int8)
                scales = torch.tensor([[0.003125], [0.125]], dtype=torch.float32)
                words = torch.tensor(vocabulary(codes, scales)).reshape(2, width // 4)
                self.assertTrue(torch.equal(words.int().view(torch.int8), codes))
                self.assertFalse((words[:, :-8] >> 32).any())
                bits = ((words[:, -8:] >> 32) << torch.arange(28, -1, -4)).sum(dim=1)
                self.assertTrue(
                    torch.equal(bits.int().view(torch.float32), scales[:, 0])
                )

    def test_cache_uses_the_exported_head_dimension(self):
        from model.board import Cache

        for width in (128, 256, 512, 768, 1024):
            with self.subTest(width=width):
                history = torch.arange(32 * width).float().reshape(32, width)
                current = -torch.ones(1, 16, 1, width // 16)
                cache = Cache(torch.arange(32, dtype=torch.int32) - 7, history, history)
                keys, values = cache.update(current, current, 0, {})
                self.assertEqual(keys.shape, (1, 16, 32, width // 16))
                self.assertEqual(values.shape, keys.shape)
                self.assertEqual(cache.key.shape, (width,))
                rows = keys.transpose(1, 2).reshape(32, width)
                self.assertTrue(torch.equal(rows[:7], history[:7]))
                self.assertTrue((rows[7:] == -1).all())

    def test_check_packed_sites_after_placement(self):
        from tools.board_fit import check_placement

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
        from tools.board_fit import check_bram_sites

        lo = "BRAM_L_X6Y0.RAMB18_Y0.IN_USE\n"
        hi = "BRAM_L_X6Y0.RAMB18_Y1.IN_USE\n"
        other = "BRAM_R_X17Y0.RAMB18_Y1.IN_USE\n"
        self.assertEqual(
            check_bram_sites([lo, hi, other, "CLBLL_X1Y1.A.IN_USE\n"], 3), 2
        )
        with self.assertRaises(ValueError):
            check_bram_sites([lo, hi, lo], 3)

    @torch.no_grad()
    def test_tied_embedding_against_the_checkpoint(self):
        model = quantize(load_model(os.environ["MODEL_SNAPSHOT"])).model
        codes, scales, *_ = torch.load(Path(os.environ["BOARD_MODEL"]) / "params.pt")
        torch.testing.assert_close(codes, model.lm_head.weight.qdata, atol=0, rtol=0)
        torch.testing.assert_close(scales, model.lm_head.weight.scale, atol=0, rtol=0)
        windows = token_windows(Path(os.environ["CALIBRATION"]))

        def replay():
            logits = []
            for tokens in windows:
                cache = StaticCache(config=model.config, max_cache_len=32)
                for token in tokens[0]:
                    output = model(
                        token.view(1, 1), past_key_values=cache, use_cache=True
                    )
                    logits.append(output.logits[0, 0])
            return torch.stack(logits)

        baseline = replay()
        model.transformer.wte.weight.copy_(codes * scales)
        board = replay()
        self.assertTrue(torch.isfinite(board).all())
        matches = (board.argmax(1) == baseline.argmax(1)).sum().item()
        error = (board - baseline).abs().mean().item()
        print(
            f"Tied embedding, {matches}/{len(board)} matching predictions, mean absolute logit error {error:.6f}"
        )

    def test_fit_counts_shared_bram_sites_and_memory_luts(self):
        from tools.board_fit import resources

        cells = {"RAMB36E1": 954, "RAMB18E1": 2, "LUT6": 7, "RAM64M": 3}
        used = resources(cells)
        self.assertEqual(used["bram18"], 1910)
        self.assertEqual(used["lut"], 19)
        self.assertEqual(used["memory_lut"], 12)
        for extra in ({"RAMB18E1": 3}, {"DSP48E1": 1921}, {"$mem_v2": 1}):
            with self.assertRaises(ValueError):
                resources(cells | extra)

    def test_fit_rejects_lutrams_unsupported_by_the_xc7_packer(self):
        from tools.board_fit import resources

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

    @torch.no_grad()
    def test_one_exported_block_reproduces_all_layers_and_causal_history(self):
        # A stale cache row, incorrect layer selection, or using the input
        # embedding scale for the output head changes the resulting logits.
        model = quantize(load_model(os.environ["MODEL_SNAPSHOT"])).model
        tokens = token_windows(Path(os.environ["CALIBRATION"]))[-1]
        tokens[0, 0] = 50256
        tokens[0, -1] = 0
        head = model.lm_head.weight
        # Compare single-token inference with the same attention geometry.
        # Batched attention has a different floating-point reduction order.
        model.transformer.wte.weight.copy_(head.qdata * head.scale)
        cache = StaticCache(config=model.config, max_cache_len=32)
        expected = [
            model(token.reshape(1, 1), past_key_values=cache, use_cache=True).logits[
                0, 0
            ]
            for token in tokens[0]
        ]
        board = Path(os.environ["BOARD_MODEL"])
        codes, scales, positions, banks = torch.load(board / "params.pt")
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


if __name__ == "__main__":
    unittest.main()
