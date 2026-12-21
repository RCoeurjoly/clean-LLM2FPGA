import os
from pathlib import Path
import unittest

import torch

from model.import_torch import freeze_buffers
from model.quantize import load_model, quantize, token_windows


def check_export(model, tokens):
    """Test the actual archive consumed by the MLIR importer."""
    expected = model(tokens)
    exported = torch.export.load(os.environ["QUANTIZED_MODEL"])
    torch.testing.assert_close(exported.module()(tokens), expected, rtol=0, atol=0)
    frozen = freeze_buffers(exported).module()(tokens)
    torch.testing.assert_close(frozen, expected, rtol=0, atol=0)
    assert torch.isfinite(expected).all()


class QuantizationTests(unittest.TestCase):
    @torch.no_grad()
    def test_exported_inference_is_exact(self):
        windows = token_windows(Path(os.environ["CALIBRATION"]))
        model = quantize(load_model(os.environ["MODEL_SNAPSHOT"]), windows[:-1])
        check_export(model, windows[-1])


if __name__ == "__main__":
    unittest.main()
