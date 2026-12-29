# Compile a PyTorch export to RTL

The flake exposes `lib.x86_64-linux.compile`. Pass it a file produced by
`torch.export.save`. The compiler takes its input and result types from
the exported program. It needs no model configuration, calibration data
or board interface.

For example, save this program as `model.pt2` from Python.

```python
import torch

class Projection(torch.nn.Module):
    def forward(self, x, matrix):
        return x @ matrix

inputs = (torch.randn(3, 5), torch.randn(5, 2))
torch.export.save(torch.export.export(Projection(), inputs), "model.pt2")
```

From a consuming flake with this repository as input `llm2fpga`, select
the desired output in Nix. The archive must be available to Nix, for
example as an input file or the output of an export derivation.

```nix
let
  stages = llm2fpga.lib.x86_64-linux.compile ./model.pt2;
in
stages.core-rtl
```

The output directory contains `core.sv`. Select `stages.interface` for the
YXI memory ports, or `stages.calyx` for `model.futil` and the initial memory
contents in `memories.json`. The enclosing application supplies the memory
implementation and host protocol.

## Repository layout

The [TinyStories pipeline](../pipeline/default.nix) connects three phases.

| Phase | Responsibility |
| --- | --- |
| [PyTorch](../pipeline/pytorch/) | Select a checkpoint, calibrate, quantize and export the model. |
| [MLIR](../pipeline/mlir/) | Import the export, run the lowering passes and emit the core RTL and memory interface. |
| [RTL](../pipeline/rtl/) | Assemble the design, synthesize it with Yosys, and run placement, routing and bitstream generation. |

Keep stage dependencies, tool invocations and pass selection in `pipeline/`.
The [PyTorch exporters](../custom_toolchain/pytorch/),
[TinyStories token step emitter](../custom_toolchain/torch-mlir/emit_token_step.py),
[Calyx emitter and memory wrappers](../custom_toolchain/calyx/),
[YPCB top and constraints](../custom_toolchain/ypcb/) and
[OpenXC7 helpers](../custom_toolchain/openxc7/) live in `custom_toolchain/`.
The [compiler checks](../tests/checks.nix) and
[bitstream verification](../tests/bitstream.nix) consume stage outputs.

## Passes and boundaries

[The pipeline](../pipeline/mlir/default.nix) applies the following stages to each
export. Each stage is a separate Nix output.

| Stage | Transformation |
| --- | --- |
| `torch-ir` | Import the exported program using Torch-MLIR. |
| `linalg` | Lower ATen operations to Linalg, tensor, SCF and scalar math. |
| `loops` | Bufferize, turn results into output parameters and lower Linalg to loops. |
| `arithmetic` | Legalize math and arithmetic for Calyx. For the board profile, generate the token step in MLIR and inline the decoder and projection. |
| `flat` | Hoist loop scratch buffers, simplify indexing and flatten memory accesses. |
| `calyx`, `futil`, `core-rtl` | Build the Calyx program with calyx-py and emit SystemVerilog. |

The [Torch passes](../custom_toolchain/torch-mlir/passes/lower.py)
preserve eligible reductions as typed calls across Torch type conversion.
They build the [SCF loops](../custom_toolchain/torch-mlir/passes/reductions.py)
from the operand shapes, axes, epsilon and optional affine parameters.
This preserves the FP32 evaluation order of the pinned PyTorch AVX2
kernels for static LayerNorm and last-axis softmax with default dtype.
Other forms go through Torch-MLIR decomposition. The FP32 tanh rewrite
applies to each scalar operation. The nonpositive exponential is used
only after subtracting the row maximum in softmax.

For static FP32 batch matrix products the pass preserves separate
multiply and add below the ATen threshold of 400 products per matrix
and uses a fused update at or above that threshold. This models the
tested CPU path. Other BLAS kernels and reduction orders can round
differently. The compiler currently targets static tensor shapes and
the operations handled by Torch-MLIR and the
[Calyx emitter](../custom_toolchain/calyx/mlir_to_calyx.py). A successful build alone gives no guarantee of bitwise
agreement for a new program.

The arithmetic regression check runs the same MLIR-to-Calyx lowering
and Verilog backend as the board, then simulates a small kernel.

```sh
nix build --no-link .#checks.x86_64-linux.calyx-arithmetic
```

The [TinyStories application](../pipeline/default.nix) supplies the
quantized exports and optional incremental caller. Its
[board checks](board-fit.md#what-verification-covers) exercise the
application's cache, packed vocabulary and host interface separately.
