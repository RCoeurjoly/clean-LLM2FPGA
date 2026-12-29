# What would make us trust the wrong bitstream?

Review of `trim` at `2fb6eed7` on 2026-12-29, for the YPCB XC7K480T.

**The named 1M image passes frame verification but fails a reproducible
rebuild. Plain `nix build` failed during lowering at the reviewed revision.**
The original review was offline. The [844 recorded hardware predictions](board-fit.md#corrected-1m-hardware-run)
belong to an older image.

The first fix should be to require evidence that the FPGA accepted each
request. I reproduced a perfect verification score with a missing
acknowledgement. Two smaller compiler probes also exposed a discarded
assertion and a wrong signed conversion. All three escaped the flake checks.

**Follow-up to finding 1.** Both clients now require a busy acknowledgement
for every launch. The [hardware retest](board-fit.md#user1-restart-test)
reproduced the false pass and confirmed the fix. The reviewed image
matched the tied INT8 model on all 226 fixed inputs. In a separate replay,
omitting one acknowledgement at a time stopped verification at the affected
row in all 226 trials. Flipping the first winner still scored 225/226.

## What the compiler must preserve

Freeze the numerical contract before selecting optimizations. For the board,
use [the tied INT8 PyTorch model](../custom_toolchain/pytorch/export_board_model.py#L17-L23) before
export, with one thread, AVX2 and a fresh 32-position `StaticCache` per
history. Compare identical input IDs at identical positions, even after a
mismatch. The board must return exactly the same winning token on **every**
transaction. Offline, also compare all FP32 logit bits and new key/value rows.
Two different logits can select the same token.

The embedding choice matters. The [reference generator](../tests/board_vectors.py#L94-L110)
also runs ordinary TorchAO with floating-point input embeddings. Only **209 of
226** winners in the reviewed reference agree between that model and the tied
one. Changing the reference to recover a pass would change the experiment.
Measure quantization quality against the original model separately.

| Boundary | What changes | How a mistake can escape |
| --- | --- | --- |
| [Checkpoint → PyTorch exports](../custom_toolchain/pytorch/export_board_model.py) | Quantize, share the vocabulary, export a reusable decoder and projection, pack parameters. | A change shared by the exporter and the reference can change both answers together. Compare with the pinned checkpoint and record the quantization settings. |
| [Torch-MLIR → loops](../custom_toolchain/torch-mlir/passes/lower.py) | Choose reduction order, fusion and buffer layouts. | A different rounding order can leave the winner unchanged. Compare the block outputs bitwise. |
| [Decoder and projection → token step](../custom_toolchain/torch-mlir/emit_token_step.py) | Bind banks, update caches, scan vocabulary and select the first maximum. | Same-shaped banks can be swapped. Check addresses, every logit and cache writes across context changes. |
| [Calyx → RTL](../custom_toolchain/calyx/mlir_to_calyx.py) | Choose widths, share arithmetic units and schedule memory transactions. | The LLVM replay stops before these decisions. Exercise the generated design and wrapper together. |
| [Yosys → OpenXC7 → FPGA](../pipeline/rtl/board.nix) | Map, place, route and assemble the image. | Correct frames can implement the wrong function. Associate the exact image with the observed hardware transcript. |

Review first what can **silently change a result and still pass**. For each
change, name the first independent observer downstream and one wrong value
that should make it fail. Try that fault in a test copy. Give ordinary tool
invocations a lighter review unless a flag changes semantics, disables a
check or conceals a warning. Keep build success, fit, numerical agreement
and hardware execution as separate results.

## Findings in priority order

### 1. The host can report success without a fresh prediction

[The wrapper](../custom_toolchain/ypcb/ypcb.sv#L124-L149) latches a busy response for
an accepted command. [The client](../tests/infer.py#L24-L43) accepts
an immediate idle response with a plausible length and token. After a
restart, the previous length can already be one.

I reproduced this with `list(predictions(lambda _: 0xa1010962, [50256], 1))`.
The client returned 2402 instead of 628. A synthetic replay with the first
busy acknowledgement missing and all expected IDs supplied still scored
226/226 in [the verifier](../tests/verify_board.py#L14-L35).
As a control, I restored the acknowledgement and flipped one bit of the
first winner. The score fell to 225/226.

Require the accepted, busy response before completion. Reject stuck,
rejected or missing acknowledgements. Cover a lost restart immediately
after a one-token history, including when both predictions are identical.
Keep the input, position, acknowledgement, final status and returned ID
for every transaction.

### 2. Passing checks leave a gap between MLIR and the device

[The exact test](../tests/test_mlir_replay.py#L138-L193) JIT-compiles the
input to Calyx on the CPU. The 1M test also reads the packed vocabulary
from the RTL image. [Other checks](../tests/checks.nix#L106-L155) simulate
a small arithmetic kernel and prove selected memory-port properties.
None of the registered checks sends a request through the full `ypcb`
design. For example, a wrong [result slice](../custom_toolchain/ypcb/ypcb.sv#L146)
could survive all of them. The FPGA exposes only the winner.

For this review I drove USER1 in a temporary Verilator simulation using
the current board wrapper and synthesis memory images. The first run sent
50256 then 0 in one context. A separate run started with 7454.

| Input ID | Position | Busy acknowledgement | Final status | RTL and tied PyTorch winner |
| ---: | ---: | --- | --- | ---: |
| 50256 | 0 | `a1800000` | `a1010274` | 628 |
| 0 | 1 | `a1810274` | `a10213b5` | 5045 |
| 7454 | 0 | `a1800000` | `a1010962` | 2402 |

The traces agreed byte for byte on all 150,771 logit bit patterns and
3,072 key/value writes, including addresses. Verilator 5.054 rejected a
duplicate `sqrtOpOut` declaration in HardFloat, so I elaborated and
flattened the generated core with Yosys first. The simulation used two-state
logic, ideal clocks and models of the vendor scan and clock primitives.
It does not cover physical timing, unknown states or all input histories.

Keep a separate regression using the synthesis images and the complete
wrapper. Deliberately flip a returned bit and a cache word in test copies
to demonstrate detection. The final acceptance test should run on the
physical board with the reviewed image. Record the bitstream and reference
hashes, verify the part and loading result, then require zero mismatches,
timeouts or missing replies for all 226 positions. The current
`board-verify --all` compares the right field, `tied`, but needs the
freshness check above. Its default covers just 34 positions.

### 3. Two general compiler bugs survive the model tests

| Reproducer | Observed behavior | Recommended change |
| --- | --- | --- |
| Load a runtime integer, assert `x > 1`, then store 1. | [PrepareArithmetic.cpp](../custom_toolchain/calyx/passes/PrepareArithmetic.cpp#L126-L138) lowers failure to an empty infinite loop. The pinned `mlir-opt --canonicalize` removes the loop **and the condition**, leaving an unconditional store. | Prove the condition before removing it. Reject unresolved assertions at compile time until there is an observable failure path. Test both outcomes. |
| Load `0xff` as i8, apply `arith.index_cast` to index and then to i32, and store it. | The LLVM runner returned `0xffffffff`. Icarus on the emitted kernel returned `0x000000ff`. [The emitter](../custom_toolchain/calyx/mlir_to_calyx.py#L115-L127) chooses zero padding for a widening signed index cast. | Sign-extend widening `index_cast`, keep unsigned casts distinct and test negative inputs against LLVM. |

The 1M decoder loop IR contains 42 assertions on quantization divisors.
The direct profile also checks input indices. I found no violation of
these preconditions in the valid board inputs tested. All five board
programs use only i32 ↔ index casts in flat MLIR, explaining why their
tests miss the widening case.

### 4. The default package selected a broken profile

At the reviewed revision, [flake.nix](../flake.nix#L148-L151) set
`default = direct.stages.netlist`.
`nix build --offline --no-link -L` reached the [Calyx emitter](../custom_toolchain/calyx/mlir_to_calyx.py#L210)
and failed on `%262 = arith.extf %261 : f32 to f64`. The named board build
uses a different quantizer and schedule. A successful flake check did
not catch this failure.

**Follow-up to finding 4.** Plain `nix build` now selects the same derivation
as `tinystories-1M-board-bitstream`. The lowering issue remains in `direct-netlist`.

Decide whether the full-sequence comparison still warrants a supported
public package. If it does, give it its own build check. Avoid silently
narrowing FP64 operations.
I stopped a separate `torchao-core-rtl` probe as Calyx memory use grew
past 9 GB. That profile reached Calyx emission. Its RTL build is unverified.

### 5. The bitstream build depends on tests

At the reviewed revision [the packaging step](../pipeline/rtl/board.nix) required board,
exact, arithmetic and port checks, copied a test reference and ran the
frame verifier. The direct derivation inputs confirm these dependencies.
Changing a test can invalidate packaging even when the circuit is unchanged.

Make the dependency direction one-way. Build the image and retain the
assembly and placement data needed to inspect it. Have separate checks
consume those artifacts. Move the frame comparison and reference generation
there. Keep malformed input errors and tool failures fatal during compilation.
Apply the same separation to the [Calyx example loop](../custom_toolchain/calyx/default.nix#L19-L24)
if tool packaging must also be test-free. Keep release acceptance conditional
on the independent results. The
[pack-only fit report](../pipeline/rtl/board.nix#L22-L25) is a sibling of
placement, so its resource assertion cannot gate the bitstream.

**Follow-up.** Assembly now retains `model.frm.gz`. The separate
[`board-verified` target](../tests/bitstream.nix) consumes the image,
pack report and test results. Editing the frame verifier and reference
vectors in a temporary copy changed verification derivations for all five
sizes and left every bitstream derivation unchanged.

### 6. The same route produces different bitstream files

`nix build --offline --no-link --rebuild -L .#tinystories-1M-board-bitstream`
reran final assembly from the cached route. All reported frame, memory and
clock checks passed again. Nix rejected the output as nondeterministic.
The rebuilt file's SHA-256 began `633f91cc`. The reference hash stayed
the same. Nix kept the original store output, while the daemon log now
reports the rebuild. Check the actual file before associating a log with
a hardware run.

I isolated a cause in [the final writer invocation](../pipeline/rtl/board.nix#L61-L62).
The pinned Project X-Ray source calls `absl::Now()` in
`lib/include/prjxray/xilinx/bitstream_writer.h` at line 224. I decoded the
stored image and ran the writer twice on identical frames one second
apart with `SOURCE_DATE_EPOCH=1`. The two files differed only in the time
field. All 18,735,004 bytes after the header matched the stored image in
both runs. Nix discarded the failed rebuild, so this controlled experiment
cannot exclude additional differences in that particular file.

Prefer a writer that honors a fixed build epoch. Keep the whole-file hash
for deployment and also record the parsed configuration payload hash to
distinguish metadata changes. Avoid editing the generated bitstream as text.

## What the original 1M build log establishes

I reviewed the daemon log for `xb5yg4pilgl9bphbpvm97h5x6fmqhl3j-tinystories-board-bitstream.drv`,
the stage logs and the reports in the matching output. Both checksums
verified. The older hardware run has the **same reference hash** but a
different bitstream hash beginning `c37bf40f`. Comparing reference files
alone cannot identify the image loaded on a board.

| File | SHA-256 |
| --- | --- |
| `tinystories.bit` | `70818977575a20beef08be1c3a80ac913f0dc1d5990f42be048f3bd9f39d9931` |
| Configuration payload | `66f4af6c3f9e924148f629cf8a989fca97a1149734b6e4453843263dc1446092` |
| `reference.json` | `3c467ae10d23422a3e049ce884d88d8536c833e161ae949a48d956a9997b1b9f` |

| Stage | Evidence and remaining risk |
| --- | --- |
| Assembly | No errors in the ten-line log. The 18,735,106-byte image decoded to 45,892 assembled and 444 additional zero frames. Data, parity and modes matched for 966 placed BRAM cells. The checks also covered 1,210,128 ROM words, USER1 and the MMCM ratio. This is a file decode, independent of physical execution. |
| Placement and routing | 928 of 955 BRAM tiles occupied. Routing reached zero overuse and zero architecture violations. Estimated accelerator frequency was 15.50 MHz against 10 MHz. Both `drck` and `update` fell back to 10 MHz because the [XDC](../custom_toolchain/ypcb/ypcb.xdc) omits them. Specify the actual JTAG clock assumptions and check the multi-bit command and reply crossings separately. |
| Yosys | Range warnings set out-of-bounds HardFloat bits to undefined. I saw none when elaborating the used core parameters with `read_verilog -defer`. The flattened core passed `check -assert`. Compare the used parameterizations before classifying a warning as harmless. ABC reported equivalent networks within its mapping step. |
| Calyx | All 113 loops warned about unstable conditions without combinational groups. Each compared a register output with a constant. [Synthesis flags](../pipeline/mlir/default.nix#L54-L63) suppress runtime checks for conflicting assignments. Re-emitting with verification enabled produced 344 `$onehot0` checks. Generating them does not run them. Exercise them separately, especially when changing sharing or control. |

## How specific is the compiler to 1M?

I found no 1M-only arithmetic path or lookup of expected predictions in
the current compiler. Model size selects checkpoint data and public
aliases. [The two fixed predictions](../flake.nix#L172-L177) are regression
expectations in a check. They should stay outside the compiler.

The board application **is specific to a GPT-Neo interface**. It assumes
16 heads, 50,257 tokens, a 32-position context, a 30-argument decoder and
19 parameter banks. These assumptions are spread across the
[export](../custom_toolchain/pytorch/export_board_model.py#L112-L140),
[token step emitter](../custom_toolchain/torch-mlir/emit_token_step.py#L51-L69),
[image writer](../custom_toolchain/calyx/emit_memory_files.py#L9-L18) and
[frame checker](../tests/verify_frames.py#L239-L266). Derive the
bank layout once from named tensors and the exported signature. Keep an
independent test that swaps two same-shaped banks and checks for a mismatch.

I reran the fixed suite with the pinned Python environments and stored
artifacts. The 1M, 3M, 8M, 28M and 33M flat MLIR programs each matched
11,358,082 FP32 logits, new cache rows and 226 winners. I also generated
two fresh two-layer GPT-Neo checkpoints with seed 20261229 and hidden
widths 192 and 208. The attention products have 384 and 416 terms per
matrix, on either side of the [fusion threshold](../custom_toolchain/torch-mlir/passes/lower.py#L121-L147).
Both matched on the same suite. This exercises different weights, widths
and layer counts within one architecture. Only the 1M board implementation
was reviewed for fit.

I also replayed 12 new 32-token histories per pinned checkpoint. I used
`torch.randint(50257, (12, 32), generator=torch.Generator().manual_seed(20261229))`
and reused the MLIR cache storage across histories. Each checkpoint
matched 384 winners, all new cache rows and 19,298,688 logit bit patterns.
These are finite samples. The exhaustive first-token and math sweeps were
outside this run.

## What to remove, extract or upstream

The goal is a small compiler whose local changes each have a reason to
exist. For every custom lowering or RTL primitive, keep the smallest
failing example against the pinned upstream tool, the matching test and
the condition for deleting it. Recheck that example when updating the pin.

1. **Keep the board top as the only handwritten production RTL.** Even
   counting [ypcb.sv](../custom_toolchain/ypcb/ypcb.sv) as the entire exception,
   197 code lines remain in [model_top](../custom_toolchain/calyx/model_top.sv) (54),
   [model_memory](../custom_toolchain/calyx/model_memory.sv) (24),
   [FMA](../custom_toolchain/calyx/primitives/float_fma.sv) (50) and
   [divide/sqrt](../custom_toolchain/calyx/primitives/float_div_sqrt.sv) (69).
   Calyx imports the latter two as external implementations. Moving their
   text into another file would leave the same hardware to audit. Upstream
   the missing primitives and test initialization, latency and back-to-back
   operations before retiring the local versions. I tried the pinned
   Calyx `primitives/float/divSqrtFN.sv` with the project's Yosys 0.71.
   The frontend rejected the reset assignment at line 106 with
   `unexpected TOK_DEFAULT`. That primitive also delays `go` by 32 cycles
   to signal completion. The local wrapper waits for HardFloat's `outValid`.
2. **Keep rewrites structural.** I found no `sed` or source/IR search and
   replace in the tracked build. [Shape matching](../custom_toolchain/torch-mlir/passes/lower.py#L41-L47)
   parses a printed type and can silently miss a match after a printer
   change. Prefer type accessors or test this boundary explicitly.
   [emit_memory_files.py](../custom_toolchain/calyx/emit_memory_files.py#L48-L62) generates SV macros from
   metadata. [The frame verifier](../tests/verify_frames.py#L168-L174)
   replaces `x` with `0` in netlist data. Under a literal ban on substitution,
   decode these bits explicitly and fail on unknowns in live weights.
3. **Keep Nix responsible for dependencies and commands.** Extract the
   [inline Yosys proof generator](../tests/checks.nix#L124-L155) first,
   followed by the [synthesis commands](../pipeline/rtl/synthesis.nix#L34-L85).
   Use ordinary files for stable Yosys commands and pass store paths,
   source lists and flags as arguments to a small driver. Use Yosys script
   loading and structured input for dynamic port names. Count and lint the
   extracted code. Moving it alone does not reduce total complexity.
4. **Remove confirmed unused code.** The two kernel `symbol` fields
   in [pipeline/default.nix](../pipeline/default.nix#L32-L44) are never read.
   [emit_token_step.py](../custom_toolchain/torch-mlir/emit_token_step.py#L169-L177) supplies both names itself.
   Its `build(module, ...)` argument is also unused. The empty `let` and
   obsolete patch comment in [formatter.nix](../tests/formatter.nix#L1-L5)
   can go. `graph-circt` is an exported tool, unused by this compiler.
   Confirm external consumers before deleting a public output.

### Measuring the review burden

On the reviewed revision, cloc 2.12 reported **3,931** lines with the
project's Markdown exclusion. That includes Org and license text and misses
MLIR, Futil and XDC. With those corrected the baseline is **3,923** lines
across 50 files. Count MLIR and Futil using C++ comment syntax and XDC
using Tcl syntax. Keep tests visible as a separate subtotal so deleting
regressions cannot count as a production simplification.

| Area | Code lines |
| --- | ---: |
| `custom_toolchain/` | 1,298 |
| `pipeline/` | 1,611 |
| `flake.nix` | 178 |
| **Outside tests** | **3,087** |
| `tests/` | 836 |

These are directory counts. The 275 lines of frame verification and 50
lines of board verification still live under `pipeline/`. Report both the
total and the changed files when extracting scripts or moving checks.

deadnix 1.3.2 and Vulture 2.16 at 80% confidence found no issues. A lower
threshold flagged PyTorch callbacks and writes to builder properties.
Ruff identified the unused `module` argument in the token step emitter
and two callback parameters required by the cache interface. Add deadnix
and high-confidence Python checks to the separate check suite. Review
public outputs and unused attribute keys manually. Formatting alone does
not enforce this policy.

## Repeating the checks

Run these at the reviewed revision on x86-64 Linux. The explicit output
link keeps the board result separate from the default build. The last
command reproduces the default failure.

```sh
nix eval --raw .#default.drvPath
nix eval --raw .#tinystories-1M-board-bitstream.drvPath
nix build .#tinystories-1M-board-bitstream --out-link result-review
nix log .#tinystories-1M-board-bitstream
nix log .#board-core-rtl
nix log .#board-rtlil
(cd result-review && sha256sum --check SHA256SUMS)
nix flake check -L
nix shell --inputs-from . nixpkgs#deadnix -c deadnix --fail .
nix shell --inputs-from . nixpkgs#python3Packages.vulture -c \
  vulture pipeline custom_toolchain tests --min-confidence 80
nix develop -c cloc --fmt=1 --vcs=git --exclude-lang=Markdown
nix develop -c cloc --vcs=git --exclude-dir=docs --exclude-lang=Markdown,Text \
  --force-lang=C++,mlir --force-lang=C++,futil --force-lang=Tcl/Tk,xdc
nix build --no-link -L
```

The flake check reused cached outputs. I reran the board export and image
tests, frame tests and numerical replays directly. The extra shape, input
and RTL experiments were review probes and are outside the flake checks.
