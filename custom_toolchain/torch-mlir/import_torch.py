import sys
from pathlib import Path

import torch
import torch.ao.quantization.fx._decomposed as quantized
from torch._decomp import get_decompositions
from torch._inductor.decomposition import choose_qparams_tensor
from torch_mlir import fx, ir
from torch_mlir.dialects.torch import vtensor_literal
from torch_mlir.extras import fx_importer as importer
from torch_mlir.extras.fx_decomp_util import DEFAULT_DECOMPOSITIONS


class DenseLiterals(fx.FxImporterHooks):
    # Copy the bits into MLIR once, avoiding resource materialization and
    # the stale Python identities of temporary masks in torch-mlir#4929.
    def resolve_literal(self, _gni, x, _info):
        if isinstance(x, torch.Tensor) and x.dtype in importer.TORCH_DTYPE_TO_NPY_TYPE:
            value = x.clone(memory_format=torch.contiguous_format)
            raw = value.reshape(-1).view(torch.uint8).numpy(force=True)
            ty = importer.create_mlir_tensor_type(x)
            return vtensor_literal(ir.DenseElementsAttr.get(raw, type=ty))


def choose_qparams(values, qmin, qmax, eps, dtype):
    assert values.dtype in (torch.float32, torch.float16, torch.bfloat16)
    assert dtype in quantized._DTYPE_TO_QVALUE_BOUNDS
    quantized.validate_qmin_qmax(qmin, qmax)
    low, high = torch.aminmax(values)
    # Integer extraction avoids unsupported symbolic Boolean conversions in the importer.
    valid = (low <= high).to(torch.int64).item()
    torch.ops.aten._assert_scalar.default(valid == 1, "invalid quantization range")
    # Inductor uses the observed extrema. PyTorch's affine range includes zero.
    bounds = torch.stack([low, high, torch.zeros_like(low)])
    return choose_qparams_tensor(bounds, qmin, qmax, eps, dtype)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        program = torch.export.load(sys.argv[1])
        aten = torch.ops.aten
        # The expanded core table would decompose LayerNorm and softmax
        # before the exact reductions in lower.py can match them.
        table = get_decompositions([*DEFAULT_DECOMPOSITIONS, aten.t, aten.triu])
        q = torch.ops.quantized_decomposed
        table[q.choose_qparams.tensor] = choose_qparams
        table[q.choose_qparams_per_token.default] = quantized.choose_qparams_per_token
        table[q.quantize_per_token.default] = quantized.quantize_per_token
        table[q.dequantize_per_token.default] = quantized.dequantize_per_token
        # Torch-MLIR guards reciprocal against zero. PyTorch uses IEEE division.
        table[aten.reciprocal.default] = lambda x: torch.ones_like(x) / x
        module = fx.export_and_import(
            program, decomposition_table=table, hooks=DenseLiterals()
        )
        module.operation.verify()
        Path(sys.argv[2]).write_text(str(module))
