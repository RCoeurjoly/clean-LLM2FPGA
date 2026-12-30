"""Export the quantization scheme used by ~/TorchLean/compile_tinystories.py.

Linear layers use TorchAO's version-2 INT8 weights per output channel and
symmetric dynamic INT8 activations per token. Other layers stay floating point.
"""

import sys
from pathlib import Path

import torch
from torch._inductor.decomposition import decompositions
from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_
from torchao.utils import unwrap_tensor_subclass

from custom_toolchain.pytorch.quantize import load_model, token_windows


def quantize(model):
    quantize_(model, Int8DynamicActivationInt8WeightConfig(version=2))
    return model


def export_model(model, *args):
    unwrap_tensor_subclass(model).requires_grad_(False)
    # PyTorch 2.9's archive loader reconstructs Parameters with requires_grad=True.
    # Store integer weights as buffers so they can be loaded without gradients.
    for owner in model.modules():
        for name, value in list(owner.named_parameters(recurse=False)):
            if not value.is_floating_point() and not value.is_complex():
                delattr(owner, name)
                owner.register_buffer(name, value.detach())
    program = torch.export.export(model, args)
    # Keep TorchAO's quantization rules and leave INT8 matmul to Torch-MLIR.
    ao = torch.ops.torchao
    ops = ao.choose_qparams_affine.default, ao.quantize_affine.default
    return program.run_decompositions({op: decompositions[op] for op in ops})


if __name__ == "__main__":
    torch.set_num_threads(1)
    snapshot, calibration, output = sys.argv[1:]
    with torch.no_grad():
        tokens = token_windows(Path(calibration))[0]
        model = quantize(load_model(snapshot))
        torch.export.save(export_model(model, tokens), output)
