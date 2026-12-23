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
YXI memory ports, or `stages.calyx` for `model.mlir` and the initial memory
contents in `memories.json`. The enclosing application supplies the memory
implementation and host protocol.

## Passes and boundaries

[The pipeline](../nix/pipeline.nix) applies the following stages to each
export. Each stage is a separate Nix output.

| Stage | Transformation |
| --- | --- |
| `torch-ir` | Import the exported program using Torch-MLIR. |
| `linalg` | Lower ATen operations to Linalg, tensor, SCF and scalar math. |
| `loops` | Bufferize, turn results into output parameters and lower Linalg to loops. |
| `arithmetic` | Legalize math and arithmetic for Calyx. If the application provides multiple exports and a caller, link and inline the functions here. |
| `flat` | Hoist loop scratch buffers, simplify indexing and flatten memory accesses. |
| `calyx`, `futil`, `core-rtl` | Lower control and data paths to Calyx, translate the program and emit SystemVerilog. |

The [Torch passes](../source/toolchain/compiler/passes/torch/lower.py)
preserve eligible reductions as typed calls across Torch type conversion.
They build the [SCF loops](../source/toolchain/compiler/passes/torch/reductions.py)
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
the operators supported by the pinned Torch-MLIR, CIRCT and Calyx
backends. A successful build alone gives no guarantee of bitwise
agreement for a new program.

[The standalone checks](../tests/test_pipeline.py) compare flattened
MLIR with PyTorch and build RTL for unrelated exports. The row reduction
case runs with and without elementwise fusion to test loop-carried
values under both optimization settings. Run them with

```sh
nix build --no-link .#checks.x86_64-linux.pipeline-{matmul,batched,rows,rows-unfused,axes}
```

The [TinyStories application](../nix/tinystories-pipeline.nix) prepares
the checkpoints, quantization and optional incremental caller. Its
[board checks](board-fit.md#what-verification-covers) exercise the
application's cache, packed vocabulary and host interface separately.
