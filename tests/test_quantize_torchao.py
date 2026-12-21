import os
from pathlib import Path
import unittest

import torch
from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

from model.quantize import load_model, token_windows
from model.quantize_torchao import export_model, quantize
from test_quantize import check_export


class TorchAOQuantizationTests(unittest.TestCase):
    @torch.no_grad()
    def test_linear_export_handles_dynamic_token_ranges(self):
        torch.manual_seed(23)
        model = quantize(torch.nn.Sequential(torch.nn.Linear(64, 16)).eval())
        values = torch.randn(1, 4, 64)
        values[:, 0] = 0
        values[:, 1] *= 1e-8
        values[:, 2] *= 1000
        expected = model(values)
        program = export_model(model, values)
        torch.testing.assert_close(program.module()(values), expected, rtol=0, atol=0)
        self.assertTrue(
            any(
                node.target == torch.ops.aten.mm.default
                and node.meta["val"].dtype == torch.int32
                for node in program.graph.nodes
            )
        )
        self.assertIn(torch.int8, {v.dtype for v in program.state_dict.values()})

    @torch.no_grad()
    def test_checkpoint_matches_torchao_version_two(self):
        tokens = token_windows(Path(os.environ["CALIBRATION"]))[-1]
        model = load_model(os.environ["MODEL_SNAPSHOT"])
        quantize_(model, Int8DynamicActivationInt8WeightConfig(version=2))
        check_export(model, tokens)


if __name__ == "__main__":
    unittest.main()
