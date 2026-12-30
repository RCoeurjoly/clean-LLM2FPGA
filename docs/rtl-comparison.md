# TinyStories RTL comparison (2026-12-22)

This page records a historical full-sequence experiment. The flake
has [retired](notes.org) the `direct-*` and `torchao-*` packages,
including intermediate stages. The commands below are historical.
The [incremental board build](board-fit.md) continues to use TorchAO.

The original `direct-*` packages used the XNNPACK PT2E input in
`custom_toolchain/pytorch/quantize.py`. The `torchao-*` packages used the model and scheme
from `~/TorchLean/compile_tinystories.py`:

- `roneneldan/TinyStories-1M`, using the existing pinned model snapshot.
- `quantize_(model, Int8DynamicActivationInt8WeightConfig(version=2))`.
- Symmetric dynamic per-token INT8 activations, per-output-channel INT8 weights,
  and INT32 accumulation in Linear layers, including the language-model head.
- Floating-point embeddings, normalization and attention.

Both compiler inputs use batch 1 and sequence length 32, the same model weights,
and the same lowering stages. The TorchLean verification wrapper and tokenizer
are unnecessary for this compiler input. TorchAO 0.15.0 is pinned separately
because the compiler's PyTorch 2.9.1 environment includes TorchAO 0.14.1, which
does not support `version=2`. The external TorchLean environment is not changed.

`custom_toolchain/pytorch/quantize_torchao.py` unwraps quantized tensor subclasses, stores integer
weights as buffers for PyTorch archive compatibility, expands TorchAO's own
quantization implementations, and expands INT8 matrix multiplication into
signed INT32 ATen matrix multiplication. It preserves TorchAO's rounding, clamp,
scaling order and integer accumulation. The existing importer needs no changes.
Torch-MLIR expands memory copies before MLIR lowers Linalg to loops.
Folding the memory aliases at this point also handles the final logits reshape.

Build the second RTL and the comparison bundle without replacing existing links:

```sh
nix build .#torchao-rtl --out-link result-torchao-rtl
nix build .#rtl-comparison --out-link result-rtl-comparison
```

The bundle contains `baseline/` and `torchao/`, each with `core.sv`, `model.sv`,
`memory.sv`, `interface.json` and its own `images/`. It includes unified diffs
for the three RTL files and `summary.json` with file sizes, SHA-256 hashes
and memory allocation counts from Calyx YXI. The Cider data converter writes
the hexadecimal images. Keep each RTL with its matching memory images because
`model.sv` embeds their absolute store paths. The size of an RTL file does
not predict its synthesized area or timing.

Intermediate stages are exposed as `torchao-quantized`, `torchao-torch-ir`,
`torchao-linalg`, `torchao-loops`, `torchao-arithmetic`, `torchao-flat`, `torchao-calyx`,
`torchao-futil`, `torchao-interface`, `torchao-core-rtl`, `torchao-rtlil`, `torchao-prepared`,
`torchao-dsp`, `torchao-ram` and `torchao-netlist`.

Run the export checks with:

```sh
nix build .#checks.x86_64-linux.torchao-quantization --no-link
```

The tests check version-2 quantization scope, signed integer accumulation,
dynamic activation ranges including zero and very small inputs, and exact
eager/export/reload/importer-freeze agreement for TinyStories. These tests
establish export fidelity. The incremental 1M board flow has a separate
[numerical contract](board-fit.md#1m-correctness-contract).

## Full-sequence 1M regression (2026-12-22)

Both profiles compiled with the unmodified Calyx backend. The RTL uses
separate controllers for repeated loops. YXI reported the same allocation
counts and widths as before. Comparing every Cider `.hex` file with the
earlier build found no changes.

| Structural metric | XNNPACK | TorchAO v2 |
| --- | ---: | ---: |
| Source bytes in the three RTL files | 66,018,884 | 59,124,509 |
| Allocated memory bits | 1,055,456,064 | 878,598,784 |
| Memory instances | 891 | 634 |
| Hexadecimal words compared | 66,597,346 | 60,078,162 |
| Cells after flattening in Yosys | 1,278,349 | 1,065,541 |
| Memory cells after flattening | 891 | 634 |
| Uncompressed RTLIL bytes | 4,437,124,943 | 3,782,020,459 |
| RTLIL elapsed time on the shared workstation | 2 h 59 min 16 s | 32 min 14 s |
| Peak resident memory (KiB) | 22,963,908 | 21,800,560 |

These runs used the [RTLIL recipe](../pipeline/rtl/synthesis.nix) with
`stat -json` after hierarchy elaboration and after flattening. The
multiset of memory sizes at elaboration matched the YXI description
for each design. Both finished with zero processes, only Yosys cells
and zero problems reported by `check -assert`. Yosys attributed 7,740
seconds of CPU time to reading Verilog for XNNPACK and 1,134 seconds
for TorchAO. The cell counts describe generic RTLIL before XC7 mapping.

These are full-sequence builds with separate input embeddings. The
[board results](board-fit.md#corrected-1m-results) use the incremental
decoder with a single tied vocabulary. Only that profile has been
checked for bitwise agreement with its quantized PyTorch model.

### Cost of the state selection

The incremental 1M controller uses a chain of 1,196 conditional
assignments for its next state. For that expression alone, Yosys 0.71's
Verilog frontend took 37.79 seconds of user CPU time. Its Slang frontend
took 0.22 seconds. For this test each guard was an independent input.
Yosys SAT proved that the two circuits select the same state for every
combination of inputs.

On the whole incremental `model_top`, parsing accounts for only part
of the cost. The following runs used the same three SystemVerilog files,
then elaborated the hierarchy, lowered processes, collected memories,
flattened the design, ran `opt_clean` and `check -assert`, and wrote RTLIL.
The times and peak memory are Yosys measurements on the same machine.

| Frontend | User CPU (s) | System CPU (s) | Peak memory (MB) |
| --- | ---: | ---: | ---: |
| `read_verilog -sv` | 65.86 | 2.15 | 1,213 |
| `read_slang --keep-hierarchy` | 49.41 | 7.43 | 3,212 |
| `read_slang` | 51.09 | 8.80 | 4,398 |

All three runs passed the structural check. The initial data and port
parameters of all 87 model memories agreed across frontends. Slang
also inferred 96 two-bit acknowledgement buffers as memories after
cleanup. The released board flow keeps `read_verilog -sv` for synthesis
and uses Slang for the separate Calyx assertions. The memory figures
matter for the larger full-sequence builds.

## Earlier comparison (2026-11-11)

Both RTL derivations and the comparison bundle built successfully. The original
input, Torch IR, RTL and default/netlist derivation and output paths were checked
before and after the change and remained identical. All flake checks passed,
and the generated TorchAO RTL passed the pinned Yosys SystemVerilog parser and
`hierarchy -check -top model_top` check with all memory images loaded.

| Structural metric | Original XNNPACK | TorchAO v2 |
| --- | ---: | ---: |
| RTL source bytes (all three `.sv` files) | 42,489,524 | 36,978,031 |
| Allocated memory bits | 1,055,456,064 | 878,598,784 |
| Memory instances | 891 | 634 |

The generated TorchAO RTL source is 12.97% smaller and allocates 16.76% fewer
memory bits. The common `memory.sv` implementation is identical. The bundle's
`summary.json` contains the complete file hashes and memory widths. These figures
describe this compiler's generated structure; synthesis area and timing were not
measured.
