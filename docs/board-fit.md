# TinyStories on the YPCB XC7K480T

The board profile produces a batch-one, incremental inference engine for
the YPCB-00338-1P1 with an XC7K480T-FFG1156-2. One request consumes a GPT-2
token ID, updates the attention cache and returns the highest-scoring token
over all 50,257 rows. The host tokenizes the prompt and can feed the result
back. All decoder layers, the weights, the key/value cache and the
vocabulary search reside on the FPGA. The context holds 32 input tokens.

The [1M image tested on 2026-12-30](#nixpkgs-torch-mlir-hardware-run) matched **1,250/1,250**
tied INT8 PyTorch predictions on the FPGA. The [offline checks](#what-verification-covers)
also compare logits and cache contents.

The [review notes](MAINTAINABILITY.md#1m-numerical-correctness-and-compiler-simplification)
identify the local compiler changes, the upstream alternatives tested and
the [source counts](MAINTAINABILITY.md#measuring-the-review-size).

For the standalone compiler, see [Compile a PyTorch export to RTL](compiler.md).
Placement, timing and hardware measurements apply only to the recorded builds.

**Current build status.** All five board models reach [Yosys](../pipeline/rtl/synthesis.nix).
The pipeline uses `ypcb.sv` alongside the generated model RTL and continues
through logic and I/O mapping. [Board implementation](../pipeline/rtl/board.nix)
passes that netlist and the XDC constraints to nextpnr. Its native
utilization, timing and placement reports replace the old Python hooks.
Nix caches the placed design so routing can be repeated independently.
The [`board-verified` target](../tests/bitstream.nix) checks the routed clock
against 10 MHz and decodes the bitstream to verify the memory images and
clock configuration.

The 2026-12-30 build uses Nixpkgs Torch-MLIR and one static placement
with nextpnr's default seed. The XC7K480T lacks measured clock delays
for the optional BRAM regrouping pass. Removing the forced second pass
and heap density override let router2 finish in 33 iterations with zero
overused wires and zero architecture violations. The estimate for
`accelerator_clk` is 15.08 MHz. The target remains 10 MHz.

The design uses 37,399 LUT sites, 10,335 flip-flop sites and 925 of
955 BRAM tiles. Decoding the image verified all 46,336 frames and all
966 RAM cells. The [December 29 run](#user1-restart-test) used a
different image with a second placement, 928 tiles and a 15.50 MHz estimate.

The default package is `tinystories-1M-board-bitstream`. Build it with

```sh
nix build
```

The image is `result/tinystories.bit`. After a lock file change, compare
`readlink -f result` with `nix eval --raw .#default.outPath` before using
the linked image or its logs. The default build runs assembly independently
of tests. Before programming, [build the verified bundle](#build-and-check).
To run the numerical replay without synthesis, use
`nix build .#tinystories-1M-board-numerics`. The replay uses
the [six fixed GPT-2 calibration windows](../pipeline/pytorch/calibration.json), the
original 32-token prompt and two boundary IDs. Only the interactive host
needs the tokenizer, pinned from `openai-community/gpt2`.

## 1M correctness contract

The reference is [`load_board_model`](../custom_toolchain/pytorch/export_board_model.py), before export
or lowering. It loads the pinned checkpoint and applies TorchAO 0.15.0's
`Int8DynamicActivationInt8WeightConfig(version=2)`. Each linear layer uses
symmetric per-token INT8 activations, per-output-channel INT8 weights and
an INT32 dot product. The input embedding uses the same INT8 codes and
FP32 scales as the output head. This keeps the checkpoint's tied vocabulary
in a single table. A separate 50,257 × 64 FP32 input table would require
12.27 MiB, more than all the device BRAM.

The target is **bit-for-bit** agreement on the same input IDs and context.
The numerical reference uses single-threaded PyTorch 2.9.1 on x86-64 with
`ATEN_CPU_CAPABILITY=avx2` and a 32-position Hugging Face `StaticCache`.
The original TorchAO model with FP32 input embeddings and the original FP32
checkpoint are comparisons. Only the tied quantized model determines success.
The FPGA interface exposes the winning ID. Simulation can also observe the
logits and intermediate values.

The cache size is part of this contract. A separate PyTorch check held
the tied weights and input histories fixed for the 226 replay positions
and 32 greedy positions. Switching to a growing `DynamicCache` changed
12 winners. Evaluating each entire sequence at once changed 19.
On the third input of `Once`, the first decoder layer supplied identical
scores to softmax in the two incremental runs. Head 7 (zero-based)
returned `0x3de573fe` for the first probability with a 32-element row
and `0x3de57400` with a three-element row. Padding only softmax's input
to 32 with masked values in the growing-cache run restored all
12,966,306 reference logit bit patterns. Use the specified single-token
invocation when reproducing the check.

Use the 32 recorded inputs starting with `Once`, IDs 50,256 and 0 in a
fresh context, and six 32-token calibration windows. In a fixed replay,
each input comes from [the test fixture](../tests/board_vectors.py), even
after a wrong prediction. A greedy run feeds back its own output and can
therefore follow a different history.

| One-based position in the recorded history | Input ID | Earlier FPGA | Corrected FPGA | Tied INT8 | Original TorchAO | FP32 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 2354 | 290 | **287** | 287 | 290 | 287 |
| 29 | 673 | 1043 | **2497** | 2497 | 1043 | 1043 |

The original lowering already differed in 43 of 64 hidden values at the
first block on the first input. Matching just the first four winners would
have missed the problem. The [MLIR reductions](../custom_toolchain/torch-mlir/passes/reductions.py)
follow ATen's [eight-lane moments](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cpu/moments_utils.h),
[layer normalization](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cpu/layer_norm_kernel.cpp)
and [softmax](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cpu/SoftMaxKernel.cpp)
in their FP32 operation order. [Exponential and hyperbolic tangent](../custom_toolchain/torch-mlir/passes/sleef.mlir)
implement the relevant scalar lanes of the pinned [SLEEF kernels](https://github.com/shibatch/sleef/blob/5a1d179df9cf652951b59010a2d2075372d67f68/src/libm/sleefsimdsp.c)
for attention and GELU. The same passes handle all exports. They select
rewrites from operation types, tensor shapes and attributes. Changing
PyTorch or its CPU dispatch path requires rechecking the numerical contract.

### Which changes affected the predictions?

I replayed all 16 combinations of the old and corrected arithmetic in
MLIR, before Calyx. The old and new builds had byte-identical
`params.pt` files and identical values in all 21 parameter banks.
Restoring all four old operations reproduced the earlier compiler's
logits and new key/value rows bit for bit on all 226 fixed inputs.
With all four changes enabled, the MLIR matched the build used on the
board byte for byte.

| Arithmetic in the MLIR replay | Matching IDs out of 226 | Different logits out of 11,358,082 | ID at 18 | ID at 29 |
| --- | ---: | ---: | ---: | ---: |
| Earlier compiler | 205 | 11,358,065 | 290 | 1043 |
| Restore only the old LayerNorm | 212 | 11,358,072 | 290 | 1043 |
| Restore only the old softmax reduction and normalization | 212 | 10,674,064 | 290 | 2497 |
| Restore only the old exponential | 217 | 5,776,044 | 290 | 2497 |
| Restore only the old hyperbolic tangent | 211 | 11,207,291 | 290 | 2497 |
| **Corrected compiler** | **226** | **0** | **287** | **2497** |

Only the combination of all four changes selected ID 287 at position
18. Its score relative to ID 290 went from −0.11019 to +0.13378.
At position 29, changing LayerNorm alone was sufficient to select ID
2497. Several other combinations also selected it. Small changes in
FP32 results can cross INT8 rounding thresholds. For example, on the
first input, the earlier compiler already changed one of the 64
activation codes at the output of the third block.

### Why specialize the math functions?

The choice of arithmetic matters even with identical weights. In a separate
CPU experiment, each row below used the same 1,048,576 FP32 inputs. The
counts are values with a different bit pattern from PyTorch AVX2. The
sample combined a seeded normal distribution with a grid from −110 to
110, signed zeros, subnormals and saturation boundaries.

| Lowering | `tanh(x)` | `exp(-abs(x))` |
| --- | ---: | ---: |
| MLIR math operations lowered to LLVM | 115,576 | 98,423 |
| MLIR `math-expand-ops` for tanh | 496,424 | 98,423 |
| Existing Calyx preparation using MLIR polynomials | 599,188 | 14,038 |
| Same preparation with `math-uplift-to-fma` | 599,188 | 14,038 |
| SLEEF operation order in MLIR | 0 | 0 |

An exhaustive CPU check also ran the prepared MLIR kernels through LLVM.
For each 20-bit block of magnitudes from `0x00000000` to `0x7f7fffff`,
it interpreted the bits as FP32, tested tanh with both signs and tested
exp with the negative sign. All 4,278,190,080 finite tanh inputs and
2,139,095,040 nonpositive exp inputs matched PyTorch AVX2 bit for bit.
This result concerns those two scalar kernels. The RTL arithmetic regression
uses a smaller set of boundary values in Icarus.

## Choose a checkpoint

The [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories)
is the training corpus. The build downloads just the selected pretrained
model's configuration and weights, with [pinned revisions and snapshot hashes](../pipeline/pytorch/tinystories.nix).
The following are separate targets. Use the spelling and capitalization shown.

```sh
nix build .#tinystories-1M-board-bitstream
nix build .#tinystories-3M-board-bitstream
nix build .#tinystories-8M-board-bitstream
nix build .#tinystories-28M-board-bitstream
nix build .#tinystories-33M-board-bitstream
```

Each target uses the same PyTorch → MLIR → Calyx → Yosys → OpenXC7
pipeline, on-chip storage and device limits. Only 1M fits this board.
Build the `-fit` target for a pack-only utilization report, even for
oversized designs. Placement still requires a design that fits.
These Calyx allocations precede packing. All five models use 16 attention heads.

| Checkpoint | Layers | Width | Vocabulary (MiB) | Total (MiB) | Total / device BRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1M](https://huggingface.co/roneneldan/TinyStories-1M/blob/main/config.json) | 8 | 64 | 3.451 | 4.014 | 0.96× |
| [3M](https://huggingface.co/roneneldan/TinyStories-3M/blob/main/config.json) | 8 | 128 | 6.902 | 8.771 | 2.09× |
| [8M](https://huggingface.co/roneneldan/TinyStories-8M/blob/main/config.json) | 8 | 256 | 13.803 | 20.535 | 4.89× |
| [28M](https://huggingface.co/roneneldan/TinyStories-28M/blob/main/config.json) | 8 | 512 | 27.607 | 53.063 | 12.64× |
| [33M](https://huggingface.co/roneneldan/TinyStories-33M/blob/main/config.json) | 4 | 768 | 41.410 | 69.618 | 16.59× |

For comparison without placement or RTL simulation, build the five JSON
reports together, or pick a single size and stage.

```sh
nix build .#tinystories-board-memory -o result-tinystories-memory
cat result-tinystories-memory/3M.json
nix build .#tinystories-3M-board-memory
nix build .#tinystories-3M-board-rtl
nix build -L .#tinystories-3M-board-check
nix build -L --no-link .#tinystories-{1M,3M,8M,28M,33M}-board-numerics
```

The memory report breaks down vocabulary, positional embeddings, decoder
parameters, key/value cache, scratch space and host buffers. The export check
compares the exported decoder and row projection against the corresponding
tied PyTorch model. It also reads the memory images that Yosys will load
and checks every vocabulary code, scale, position embedding and decoder
parameter against the selected export. For all five sizes the logits matched
exactly at every position of a 32-token input, including IDs 50,256 and 0. All
`tinystories-<size>-board-*` targets use that size's
weights and geometry. The short `board-*` names retain the 1M defaults.

On a 32 GiB workstation, use `--max-jobs 1` to synthesize the larger
sizes in sequence. Mapping 33M logic needed 24,633 MB in Yosys.
The `-fit` target packs without placement and keeps the netlist available.

```sh
nix build .#tinystories-3M-board-fit -o result-3M-fit
jq .utilization result-3M-fit
```

The 2026-12-30 nextpnr reports include the board interface. Every
RAMB36E1 occupies two of the 1,910 available 18 Kib units.

| Checkpoint | RAMB36E1 | RAMB18E1 | 18 Kib units | LUT sites | Flip-flop sites |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1M | 882 | 84 | 1,848 | 37,399 | 10,335 |
| 3M | 1,994 | 27 | 4,015 | 41,502 | 10,390 |
| 8M | 4,658 | 78 | 9,394 | 50,077 | 10,144 |
| 28M | 12,073 | 70 | 24,216 | 73,070 | 10,421 |
| 33M | 15,820 | 106 | 31,746 | 86,741 | 10,641 |

The export check also measures the effect of replacing the input embedding
with the dequantized INT8 head. On six 32-token calibration windows, the
two PyTorch models saw identical histories. These numbers measure the
embedding change separately from hardware arithmetic.

| Checkpoint | Greedy IDs matching original TorchAO | Mean absolute logit difference |
| --- | ---: | ---: |
| 1M | 177 / 192 | 0.182524 |
| 3M | 179 / 192 | 0.116604 |
| 8M | 187 / 192 | 0.099938 |
| 28M | 184 / 192 | 0.105198 |
| 33M | 177 / 192 | 0.116823 |

## Corrected 1M results

The fixed-input replay exercises all 32 positions in seven contexts and
two positions in an eighth. The table counts matching winners on the
same histories. The FPGA and scheduled MLIR both matched the quantized
board model. The last two columns show how often the other two PyTorch
models agreed with those winners.

| Input set | FPGA vs tied INT8 | MLIR vs tied INT8 | Original TorchAO vs tied INT8 | FP32 vs tied INT8 |
| --- | ---: | ---: | ---: | ---: |
| Recorded `Once` inputs | 32 / 32 | 32 / 32 | 30 / 32 | 31 / 32 |
| ID boundaries | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |
| Calibration | 192 / 192 | 192 / 192 | 177 / 192 | 174 / 192 |
| **Total** | **226 / 226** | **226 / 226** | **209 / 226** | **207 / 226** |

### Fit after the arithmetic correction

The corrected design routed for `xc7k480tffg1156-2` with 28 BRAM tiles
free and one spare half on a partially used tile. Both implementations
use 887 RAMB36E1 and 79 RAMB18E1 cells. The number of RAM32M cells
increased from 253 to 269. The figures below count physical sites after
placement and routing.

| Resource | Earlier 1M | Corrected 1M | Change | Capacity | Used now |
| --- | ---: | ---: | ---: | ---: | ---: |
| BRAM tiles with an occupied half | 927 | 927 | 0 | 955 | 97.1% |
| 18 Kib BRAM halves | 1,853 | 1,853 | 0 | 1,910 | 97.0% |
| Physical LUTs | 41,167 | 43,241 | +2,074 | 298,600 | 14.5% |
| Flip-flops | 5,650 | 4,642 | −1,008 | 597,200 | 0.8% |
| Slices | 13,901 | 14,740 | +839 | 74,650 | 19.7% |
| DSP48E1 | 0 | 0 | 0 | 1,920 | 0% |

The earlier image was labeled `xc7k480tffg1156-1`. The two parts use
the same package and placement database. The table gives tool-reported
times and peak memory from the builds above and a separate rebuild of
the corrected Yosys stages. Other jobs ran concurrently, so the timings
measure these runs and cannot isolate the cost of any one change.

| Metric | Earlier 1M | Corrected 1M | Repeat of corrected mapping |
| --- | ---: | ---: | ---: |
| Yosys RAM mapping (s) | 711.65 | 2,188.89 | 2,157.33 |
| Yosys RAM mapping peak (MB) | 2,220.29 | 2,342.63 | 2,334.22 |
| Yosys logic mapping (s) | 452.45 | 1,189.92 | 1,130.59 |
| Yosys logic mapping peak (MB) | 2,833.43 | 2,981.73 | 2,974.49 |
| Router2 (s) | 602.77 | 1,047.03 | — |
| Router1 (s) | 6.51 | 12.59 | — |
| Inference clock estimate (MHz) | 19.61 | 17.90 | — |

ABC reported equivalent networks. Router2 ended after 12 iterations
with zero overused wires and zero architecture violations. Router1
confirmed route legality.

The post-route estimate for `accelerator_clk` was 17.90 MHz against a
10 MHz constraint. The pinned nextpnr database identifies the device
and package. Its timing model omits some hard-block paths, including BRAM
timing arcs. The estimate does not establish a speed-grade-specific
limit for the physical board.

Two assemblies from the same route, before and after requiring the
Calyx assignment proofs, produced identical outputs. The 18,735,106-byte
bitstream header names `xc7k480tffg1156-2`. These SHA-256 values identify
the corrected build.

| File | SHA-256 |
| --- | --- |
| `tinystories.bit` | `c37bf40f20de5fdf4476fc02cfcbed3db04b8bded15c20b82568698b95a62db5` |
| `reference.json` | `3c467ae10d23422a3e049ce884d88d8536c833e161ae949a48d956a9997b1b9f` |

OpenXC7 `bitread` recovered 45,892 assembled frames and 444 additional
zero-filled frames. The checks below verified all 966 BRAMs, including
1,210,128 logical ROM words in 925 physical memories.

## USER1 restart test

On 2026-12-29, the JTAG-HS3 detected one XC7K480T, IDCODE `0x23751093`.
Both checksums for the [reviewed image](risk-review.md#what-the-original-1m-build-log-establishes)
passed. Loading `70818977…` into SRAM at 6 MHz returned
`isc_done 1 isc_ena 0 init 1 done 1`. OpenOCD confirmed the IDCODE at 1 MHz.

After one input of 7454, the next restart with 7454 can legitimately
return the same winner, 2402. To simulate a lost restart, the host sent
only polls. The old verifier reported a match in 1 ms. The fixed client
rejected the idle word `0xa1010962`. Two genuine restarts each produced
`0xa1810962` followed by `0xa1010962` and passed in about 4.3 seconds.
The [offline regression](../tests/test_infer.py) replays both sequences.

For the full replay, rebuilding `board-reference` produced a byte-identical
PyTorch reference. `board-verify --all` matched all **226 winning IDs**
across eight histories. All 226 acknowledgement and completion pairs
agreed with the raw OpenOCD replies. Request times averaged 4.287 seconds.
The TSV including timings has SHA-256
`70541fd3a09bd5e45a7adfa488ce4810dc4886b8b856deed37e2fc68544cf474`.
Separately, `board-infer "Once" -n 4` generated `Once upon a time,`.

## Nixpkgs Torch-MLIR hardware run

On 2026-12-30 the JTAG-HS3 detected one XC7K480T, IDCODE `0x23751093`.
After checking both SHA-256 values, we loaded the default 1M image
into volatile SRAM at 6 MHz. The loader reported `isc_done 1 isc_ena 0 init 1 done 1`.

| File | SHA-256 |
|---|---|
| `tinystories.bit` | `8d436b1055cd6717f0433b84a224694650461cc76c191fb5ea330beb3b5011a9` |
| `reference.json` | `3c467ae10d23422a3e049ce884d88d8536c833e161ae949a48d956a9997b1b9f` |

After changing netlist compression for all sizes, the rebuilt 1M file
had SHA-256 `b938247886084e4b8d49dac7846125811f74d345520f7daf6b07d72ea4fda6dd`.
Only four digits in the header time changed. The 18,735,004 configuration
bytes matched the loaded image exactly.

With OpenOCD at 1 MHz, `board-verify --all` matched **226/226** tied
INT8 winners. All 226 busy and completion pairs matched the raw replies.
Requests averaged 3.717 seconds including polling. Feeding the FPGA's
own predictions back from `Once` matched another 32/32 in 119.023 seconds.
The remaining 992 predictions covered repeated, alternating and seeded
inputs, both ends of all 197 vocabulary pages, 32 close decisions and
342 cache checks. Changing only the first ID in a full context changed
the last winner from 290 to 364. Restarting with the original history
returned 290 again. All 1,250 requests averaged 3.726 seconds.

## Corrected 1M hardware run

On 2026-12-22, a Digilent JTAG-HS3 detected one XC7K480T on the YPCB
with IDCODE `0x23751093` and a six-bit instruction register. Both file
checksums above passed before loading the image into volatile SRAM at
6 MHz. The loader reported `isc_done 1 isc_ena 0 init 1 done 1`.
OpenOCD 0.12.0 then confirmed the IDCODE at 1 MHz. The accelerator ran
at 10 MHz. No flash programming was involved.

The table counts predictions that agreed with the tied INT8 reference
on the inputs actually sent to the board. The earlier compiler column
comes from replaying its saved MLIR. The FPGA column records physical
USER1 replies from the corrected bitstream. The two recovery predictions
in the protocol test are excluded.

| Input set | Earlier MLIR | Corrected MLIR | FPGA | Original TorchAO | FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed replay | 205 / 226 | 226 / 226 | 226 / 226 | 209 / 226 | 207 / 226 |
| Greedy generation | 30 / 32 | 32 / 32 | 32 / 32 | 30 / 32 | 30 / 32 |
| Five stress histories and vocabulary page boundaries | 522 / 554 | 554 / 554 | 554 / 554 | 520 / 554 | 526 / 554 |
| Closest first-token decisions | 16 / 32 | 32 / 32 | 32 / 32 | 16 / 32 | 17 / 32 |
| **Total** | **773 / 844** | **844 / 844** | **844 / 844** | **775 / 844** | **780 / 844** |

These are checks of numerical agreement on selected histories. Some
inputs occur more than once. The counts do not measure text quality.
The FPGA returned the winning ID, status and length. In the separate
MLIR replay, every logit and all 6,752 sets of block outputs matched
the reference bit patterns, including hidden values, keys, values,
activation codes and scales.

The [verification client](../tests/verify_board.py) replayed all 226
fixed inputs in 1,228.65 seconds. Individual requests took 5.416 to
5.469 seconds, averaging 5.435 seconds with JTAG polling. An independent
check compared the changes in the raw OpenOCD replies with the expected
busy bits, lengths and winning IDs. The last status was `0xa1200ebc`
(32 consumed inputs, ID 3,772). The captured TSV has SHA-256
`e696b717d79bc021937ae7474ce7d7f82771fe0ff287e637467338df6d13efb7`.
The timing column varies on replay.

For the [greedy demo](#using-an-already-configured-fpga), the only
initial input was `Once` (ID 7,454). The host fed the FPGA's predictions
back as the next inputs. All **32 of 32** predictions matched the
independently generated tied INT8 continuation. The sum of the reported
request times was 174.008 seconds, about 0.184 predictions per second.
Original TorchAO and FP32 each matched 30 of these 32 predictions when
given the same input IDs as the board.

> Once upon a time, there was a little girl named Lily. She loved to play
> outside in the garden. One day, she saw a big, shiny object on

The context was full after the last request. The final status
`0xa120013f` contained ID 319. A 33rd request and invalid token IDs
50,257 and 65,535 produced `0xa160013f`, preserving the last ID and
length. At the start of a new `Once` request, a concurrent restart
with ID 50,256 was ignored. The result was `0xa1010962` (ID 2,402).
An invalid ID at length 1 produced `0xa1410962`. Continuing with the
valid ID 2,402 then returned `0xa1020101` (length 2, ID 257).

The same client then tested five 32-position histories and both ends
of each of the 197 vocabulary pages. The final test used the 32
first-token inputs with the smallest gaps between PyTorch's highest
two logits. Input 43,472 was the closest. The tied model scored ID 13
at 10.65162659 and ID 621 at 10.65159512. The FPGA returned 13.
Original TorchAO and FP32 both returned 621.

The 844 measured request times summed to 4,587.424 seconds, averaging
5.435 seconds with JTAG polling. An offline audit checked each busy
and completion transition in the raw transcript. OpenOCD exited after
the final status `0xa1010229` (length 1, ID 553).

## Earlier 1M hardware run

These measurements belong to the previous bitstream, before the arithmetic
correction. The full bitstream routed with OpenXC7 and ran on the YPCB. The first
hardware test started with `Once` and returned ` upon`, ` a`, ` time` and
`,` in 24.09 seconds, including host polling. That is about 6.02 seconds
per prediction at the 10 MHz inference clock. All four IDs agreed with
the PyTorch reference. The host supplied token IDs over JTAG with no
external weight storage or host-side logit calculation.

The packaged client then ran a full 32-position context in 193.08 seconds
(0.166 predictions/s). The final comma is where the context limit was
reached.

> Once upon a time, there was a little girl named Lily. She loved to play
> outside and explore the world around her. One day, she found a big,

On the same input IDs at each step, the FPGA matched 32/32 greedy
predictions from the original TorchAO model, 31/32 from pretrained FP32
and 30/32 from the tied PyTorch reference. At positions 18 and 29 the
tied reference ranked the FPGA's choice second. This single prompt does
not establish general equivalence. After the last prediction USER1
returned `0xa120000b`. Both an extra position and out-of-range token
50,257 gave `0xa160000b`, leaving the result intact. Starting a new
context with `Once` produced `0xa1010962` (length 1, ID 2402) again.

The earlier post-route estimate for `accelerator_clk` was 19.61 MHz.
The hardware measurements apply to the configured 10 MHz clock only.

The tested 18,735,106-byte file has SHA-256
`b8e8a9b17a323dcedafd26c7d25162ded30ed961438716989d0d240c159cc48b`.
The file header uses a fixed date to make repeat builds comparable.

## Build and check

From the repository root on x86-64 Linux, run

```sh
nix flake check
nix build -L .#board-verified --out-link result-board
(cd result-board && sha256sum -c SHA256SUMS)
cat result-board/{fit.json,verification.log}
```

These commands run offline with respect to the FPGA. They never program a
device. Nix may download dependencies on a fresh machine.

The earlier implementation passed Nix's byte-for-byte rebuild check for
the following 17 outputs. The RTL packaging step reuses the generated core.

```sh
nix build --rebuild --no-link \
  .#board-{quantized,torch-ir,linalg,loops,arithmetic,flat,calyx,futil} \
  .#board-{interface,rtl,ram,netlist,memory,fit,reference,check,exact}
```

Two fresh invocations of Calyx changed Morty's timestamp and the order
of helper modules. All 92 preprocessed module bodies matched the verified
build in both runs. Yosys generated different internal names during
flattening. With the memories, JTAG primitive and clock generator exposed
at their ports, Yosys proved all 97,196 equivalence points for each pair.
This tests the logic after elaboration. A fresh toolchain run can produce
a different file hash, so use the hashes above to identify the tested
image.

| Target | What it establishes |
| --- | --- |
| `board-quantized` | Exported PyTorch decoder and projection, weights and board parameters |
| `board-reference` | Fixed 1M histories with tied INT8, original TorchAO and FP32 expected IDs |
| `board-check` | Decoder, projection and parameter images checked against the checkpoint |
| `board-flat` | Scheduled MLIR with one-dimensional memory accesses, ready for Calyx |
| `board-numerics` | Executable block and flattened model checked against PyTorch using the packed export |
| `board-exact` | Same numerical checks using the converted vocabulary image, plus constant and zero-initialization checks |
| `board-ports` | Yosys SAT proofs of the memory controls |
| `board-sweep` | Extended CPU check of the math kernels, all first-token IDs and 69 additional full contexts |
| `board-interface` | Calyx YXI description of the external memory ports |
| `board-rtl` | Calyx-generated kernel, external memory bindings and matching initialization images |
| `board-ram` | Yosys block and distributed RAM mapping checkpoint |
| `board-netlist` | Xilinx cell mapping, structural checks and compressed JSON netlist |
| [`openxc7-chipdb`](../pipeline/rtl/openxc7.nix) | One nextpnr database for the `xc7k480t` die, shared by every model size through `xc7k480tffg1156.bin` |
| `board-fit` | Pre-placement resource counts and limits |
| `board-place` | Packed and placed nextpnr design and placement log |
| `board-route` | Routing, post-route timing, block RAM locations and compressed FASM |
| `board-bitstream` | `tinystories.bit`, SHA-256, assembly log, compressed frames, resource, placement and timing reports |
| `board-verified` | The same image after fit, timing, numerical, RTL and decoded frame checks, with `verification.log`, `reference.json` and checksums for both image and reference |

The [historical RTL comparison](rtl-comparison.md) counts 878,598,784
allocated bits for the standalone TorchAO implementation. The
XC7K480T has 955 blocks of 36 Kib each, or 35,205,120 bits. An allocation
alone cannot predict packing losses or routing feasibility. Device limits
come from AMD's [7 Series selection guide](https://www.amd.com/content/dam/xilinx/support/documents/selection-guides/7-series-product-selection-guide.pdf#page=4)
and [UG474](https://docs.amd.com/r/en-US/ug474_7Series_CLB/7-Series-FPGA-CLB-Resources?contentId=tirdSQuWvngmLJiyt9ARvw).

The 1M board profile has 78 logical memories totaling 4.014 MiB.

| Allocation | Bits |
| --- | ---: |
| Shared embedding and projection | 28,948,032 |
| Parameters for all eight decoder layers | 3,457,024 |
| Key and value caches | 1,048,576 |
| Scratch buffers and internal constants | 153,216 |
| Position embeddings | 65,536 |
| Host input and output | 96 |
| **Total** | **33,672,480** |

## How the compiler reduces storage

1. [The PyTorch export](../custom_toolchain/pytorch/export_board_model.py) uses the pinned Hugging Face model
   and the same TorchAO version-2 INT8 linears. It exports a single GPT-Neo
   block and a four-lane projection. Each layer has its own parameters. The
   32-position causal mask is equivalent for this model's local and global
   attention in this window. A fresh request at position zero makes older
   cache rows invisible, including any uninitialized values.
2. [Torch-MLIR and MLIR](../pipeline/mlir/default.nix) lower both exports. A
   [Linalg rewrite](../custom_toolchain/torch-mlir/passes/lower.py) materializes each
   quantized activation once so weight casts can fuse into dot products.
   Torch-MLIR expands buffer copies into Linalg operations before MLIR
   generates loops and folds memory views.
   [The MLIR entry point](../custom_toolchain/torch-mlir/emit_token_step.py) iterates over the layers,
   addresses the parameter banks, writes one new cache row per layer and
   scans the projection rows with a running argmax. Ties keep the lowest ID.
   No sequence-by-vocabulary logit buffer is needed.
3. [Weight export](../custom_toolchain/pytorch/export_board_model.py) shares the language-model head's
   INT8 table with the input embedding. Each token uses one 36-bit word per
   four hidden dimensions (sixteen words for 1M).
   The low 32 bits of each hold four signed bytes. The last eight words also
   carry four bits each of the FP32 row scale, most significant nibble first.
   The scale stays exact. The input embedding changes from FP32 to the
   dequantized INT8 row, so predictions can differ from the original profile.
4. MLIR flattens memory accesses and proves which index divisions can use
   unsigned arithmetic. The [Calyx emitter](../custom_toolchain/calyx/mlir_to_calyx.py)
   translates typed operations and loops using Calyx's Python builder. The
   sequential controller shares arithmetic units of the same kind and width.
   [The memory generator](../custom_toolchain/calyx/emit_memory_files.py) checks the YXI interface
   and emits hexadecimal images and headers for the [memory wrapper](../custom_toolchain/calyx/model_top.sv).
   [The board top](../custom_toolchain/ypcb/ypcb.sv) supplies clocking, reset, JTAG and the host
   handshake. It leaves one idle clock after the position write so the write
   acknowledgement clears before the first Calyx read.
5. [Yosys and OpenXC7](../pipeline/rtl/board.nix) implement the top using the
   [YPCB pin assignments](../custom_toolchain/ypcb/ypcb.xdc). The oscillator on AA28 is 50 MHz.
   The MMCM drives a 10 MHz inference clock. The three LEDs on P30, M30 and
   N30 indicate clock lock, busy and a nonempty context respectively.
   The recorded build used a patched router. The upstream
   [FASM writer](https://github.com/openXC7/nextpnr/blob/12b4fb47e13de471fe434ef957baebbf2c090545/himbaechel/uarch/xilinx/fasm.cc#L2744-L2762)
   now emits the RAMB36 mode bit required for 9-bit reads in addition
   to the two half-block widths.
   Yosys maps arithmetic to LUTs and can use distributed RAM for shallow
   scratchpads. Nextpnr places both full and half block RAMs. Its JSON
   report supplies resource utilization and clock estimates. The frame
   verifier uses the recorded physical site of every block RAM.

## What verification covers

Every checkpoint has a [numerical replay](../tests/test_mlir_replay.py).
The `board-numerics` target uses the packed vocabulary in `weights.json`
and runs independently of RTL generation, device fit and placement.
The `board-exact` target reads the converted 36-bit vocabulary image and
checks the other constant and zero-initialized images. The `board-verified`
bundle requires this second replay, the export check and the RTL proofs.

Both replays run the bufferized decoder
and the flattened input to Calyx through MLIR's LLVM execution engine. They compare
hidden values, keys, values, activation codes and scales with the exported
block. For the flattened step, a test-only store captures every logit before
argmax. For each of the five checkpoints, the numerical replay matched all
11,358,082 FP32 bit patterns, new cache rows and winners over 226 positions.
This includes the sign of zero. The test reuses stale cache storage across
windows. Failure messages identify the stage, input position and token.

Run `nix build -L .#board-sweep --no-link` for broader coverage. It repeats
the fixed tests, adds four constant contexts, one alternating context and
64 seeded random contexts, then checks each of the 50,257 IDs at position
zero. It also checks the prepared [math kernels](../tests/cases/board-math.mlir)
over the finite FP32 domains described above. The flake checks and
the verified bundle require the fixed suite, the Icarus arithmetic tests
and the memory port proofs.

The extended run on the previously deployed 1M design matched 2,648,091,587 FP32
logits at 52,691 positions, including all new cache rows and winners.
The suite took 4,668 seconds. Exhausting the first-token IDs still
leaves most multi-token histories untested.

An additional replay used the first and last valid token of every
4,096-word vocabulary page. Each ID spans 16 words. This tests 394
inputs over 197 pages, ending at ID 50,256 on the partly filled final
page. Five 32-position contexts covered repeated 0, repeated 50,256,
alternation between those IDs, and the two seeded random windows with
the smallest top-two score gaps (indices 59 and 33). All 27,842,378
logits and 4,432 layer cache updates matched PyTorch at these 554
positions. The last five contexts also occur in the extended run.
Ranking the 50,257 possible first tokens by the gap between the two
highest reference scores selected another 32 tests. They matched all
1,608,224 logits and all 256 layer updates.

The [Yosys SAT check](../tests/checks.nix) proves the kernel never writes
the request, the 21 parameter banks, the final LayerNorm or the mask.
Every access to the result bank is a write. All 87 memory clocks and
resets match the wrapper's signals,
and every memory enable drops when `go` is low. All 16 one-word memories
receive address zero on every enabled access. Calyx can leave a data
port undefined while idle, so the address check uses the enable signal.

The `calyx-arithmetic` check lowers a [small MLIR program](../tests/arithmetic.mlir)
with the board backend. It simulates the resulting circuit in Icarus after
Yosys elaboration. The test checks a fused multiply-add whose result would
round to zero if split, square root, division, a loop-carried sum and signed
conversions. The earlier guard proofs and board runs below apply to the
previously deployed design.

On the previously deployed design, duplicating a live guard in the
first assertion produced a
counterexample. Removing just the check blocks and comparing the
preprocessed modules confirmed that all 92 bodies matched the synthesis
build, ignoring Verilator lint directives.

With the Calyx checks enabled at runtime, Verilator simulated three
requests through the USER1 interface. IDs 50,256 and 0 returned 628 and
5,045. A fresh request for `Once` (ID 7,454) reset the position while
retaining the old cache storage. It returned 2,402. All three steps
matched the reference at every decoder layer, cache update and logit.
The simulation supplied the shift clock and the locked inference clock.
It cannot establish timing across the physical clock domains.

A longer Verilator replay used the RTL sent to synthesis. We stopped it
after **178 completed predictions** in nine histories, including 156
fixed inputs and 22 greedy steps. All 8,945,746 logit bit patterns,
1,424 layer results, new cache entries, predicted IDs and status words
matched. The recorded `Once` replay reached position 22, including
the corrected ID 287 at position 18. Position 29 passed on the physical
FPGA and in MLIR. The RTL replay did not reach it. Separate copies of
the expected data with one flipped bit in the hidden state, key, value,
INT8 code or scale each triggered a mismatch in the intended bank.

Icarus also ran the complete `model_top` in four-state simulation on
ID 7,454. At clock 15,734,105 it had matched 512 values each for the
hidden state, keys, values and INT8 codes, all 512 key/value cache
updates, eight scales and the first 1,024 logits. The test used case
inequality to catch unknown address or data bits on those writes.
It stopped after the 1,024th logit, before the final prediction.

For the USER1 controller, Yosys exposed the model, clock and BSCANE2
ports as independent inputs and outputs. Temporal induction with
`clk2fflogic` proved 34 assertions covering reset, serial capture,
command transfer, rejection, the memory handshake and status updates.
Six separate mutations produced counterexamples, including accepting ID
50,257 and advancing to the run state one clock early. The proof allows
arbitrary digital clock edges. It makes no claim about metastability or
how soon the accelerator finishes a request.

Icarus simulated the same startup sequence on the complete RTL and the
Yosys XC7 netlist using [Xilinx's UNISIM models](https://github.com/Xilinx/XilinxUnisimLibrary/tree/1c8e05fd1e9a79ceb8b996a0996674122eed086f/verilog/src).
With a 50 MHz input, 100 clock periods after lock took 10 µs. At 1 MHz
TCK the two simulations agreed on the IDCODE and all seven USER1 scans.
They rejected 50,257, started a fresh context with 7,454 and ignored
an attempt to replace it with 257 while busy. This test stopped during
the first prediction.

OpenOCD 0.12.0 also drove the RTL simulation through its
`remote_bitbang` adapter on a private Unix socket. It discovered the
simulated TAP as `0x03751093` and reproduced all eight scan results.
The testbench starts the TAP in Run-Test/Idle so the OpenOCD reset
creates an edge on UNISIM's IDCODE latch.

Starting a fresh context with IDs 7,454, 50,256 and 0, Icarus also
compared the first 12,000 kernel clocks for each input. The RTL and XC7
netlist traces matched on both state machines, all 87 memory completion
signals and the selected register and memory values. A separate check
against the images covered the two request words, 64 position values,
16 packed vocabulary words, 64 codes and the embedding scale. These
traces cover startup and the beginning of the first decoder block.

Additional offline experiments used the 1M board RTL. The following
checks were separate from the flake checks.

| Scope | Experiment and result |
| --- | --- |
| Embedding and projection reads | For valid rows and columns, Yosys SAT proved both address paths equal `16 × row + column`. Both can address word 804,111. The checks also covered the 32 code bits and the four scale bits per read. |
| Mapped BRAM ports | After Yosys RAM mapping, 31 banks used 966 block RAMs. For every valid address, SAT checked the address pins, read selection, write lanes, enables and acknowledgement against the logical port. All six wiring mutations produced counterexamples, including a swap on the last vocabulary page. |
| INT8 dot product | Icarus checked all 65,536 signed byte products through the emitted Calyx multiplier. SAT checked lane selection, sign extension, product capture and addition to the accumulator in the projection states. |
| Conversion to FP32 | SAT proved the generated 32-bit integer conversion against normalization with round-to-nearest, ties-to-even for signed and unsigned inputs. Changing the reference to round ties upwards produced a counterexample. |
| Winner | SAT checked HardFloat's FP32 ordering, including signed zeros, infinities and unordered operands, and its two-cycle completion signal. Separate checks covered the comparison inputs, result register, row increment and the updates of the best score and ID. A strict comparison retains the earlier ID on a tie. |

A separate Yosys SAT check counted vocabulary reads and logit stores
in the generated controller. It kept the 22 registers needed for the
induction and allowed arbitrary values at the other register outputs.
It assumed a valid input ID, the memory wrapper's one-cycle acknowledgement
and a continuous `go` during execution. The check covered reset, idle
and the next active clock for any state satisfying the invariant.

The embedding loop reads the 16 words of the requested row in order.
Every enabled vocabulary address is below 804,112. A result write
requires all 804,112 projection reads in order and 50,257 logit writes,
one after each row. SAT also found examples at the last address on
both paths. In six separate test copies, Yosys `mutate` inverted one
bit in the address, input token, row counter, column counter, row test
or logit write enable. Each change broke the proof. The counts apply
when the kernel produces a result. The proof does not bound the time
to completion.

For the key/value cache, a second induction check retained 101
sequential cells, including the shared unsigned divider. It assumed
a position from 0 to 31, the one-clock memory handshake and correct
readback from the mask and temporary vector memories. The old cache
contents were arbitrary. Yosys proved that each layer fills both
64-element vectors before use. For each of the 2,048 elements of
each attention input, the controller selects stored data only for
rows before the current position. It selects the new vector for all
other rows and applies the negative FP32 limit as the bias for future
rows. A completed request writes all 512 key/value pairs in order,
at the requested position. SAT found examples at address 16,383 in
both caches. All 12 single-bit changes to the address, mask, divider,
data and write controls produced counterexamples.

Verilator also ran the generated arithmetic primitives against
[Berkeley TestFloat 3e](https://github.com/ucb-bar/berkeley-testfloat-3/tree/a9c849f1b0eb0264b626d9686ffae167d996e3be)
using [SoftFloat](https://github.com/ucb-bar/berkeley-softfloat-3/tree/a0c6494cdc11865811dec815d5c0049fba9d82a8).
The test used seed 1 and level 2 for FP32 add, subtract, multiply, divide,
square root, signed INT32 conversions and FP64 to FP32 conversion. Fused
multiply-add used level 1. All 32,252,707 numeric results matched bit for
bit. Another 3,921,811 results matched the expected quiet NaN class. The
test excluded 2,710 invalid integer conversions. It did not compare
exception flags or NaN payloads. The model tests reject nonfinite logits.
The same vectors also passed after Yosys synthesized the arithmetic
test module for XC7. The RTL and the mapped arithmetic produced
identical counts for all nine operations.

For INT8 activations, all seven conversion sites in the flattened
model used the same 17 scalar operations. Compiling a single instance
of the original rounding, clamp and cast with the same passes reproduced
those operations. CIRCT and Calyx emitted a standalone RTL component.
Yosys SAT checked it against an integer calculation using the sign,
exponent and significand. For every finite FP32 input held stable after
reset, the component completed after 33 active clocks and returned
the nearest integer with ties to even, saturated to [−128, 127].
Changing the expected result for 2.5 from 2 to 3 gave a counterexample.
This proof starts with the scaled FP32 value. Model replay also exercises
the scale calculation and scheduling in the full decoder.

Yosys also checked the completion signals of all 13 arithmetic
configurations with arbitrary operand bits. Starting from reset, the
test held each request until acknowledgement and repeated it after an
idle clock. Eleven configurations acknowledged within two clocks, FP32
division and square root within 27, and integer quotient and remainder
within 34. Reducing each bound by one produced a counterexample. These
are bounds for the individual operators under this handshake.

The BRAM checks use symbolic RAM outputs and the documented data and
parity pin order. They check the surrounding logic. The frame check below
checks the actual stored bits. These local proofs do not establish that
every possible input history executes the intended sequence of states.

For the logic between RAM mapping and ABC9, Yosys exposed the 4,642
registers and the memory and device ports. With arbitrary current
register values, `equiv_simple -undef` proved all 59,737 comparison
points. This checks defined values while permitting the mapper to
choose a value for an undefined source bit.

Forcing those undefined bits to zero in a separate two-state ABC
comparison produced a difference on vocabulary page 197. A page
holds 4,096 words and the last allocated page is 196. ABC proved all
139,030 outputs equivalent over pages 0 through 196, including the
unused tail of that last page. The address proof above checks why
no legal read can request page 197.

ABC also compared the logic immediately before ABC9 mapping with the
final Yosys netlist. Both networks used the same 92,174 inputs, including
arbitrary register and RAM outputs. ABC proved all 139,030 outputs
equivalent, including the next values of the 4,642 registers and the
inputs to the RAMs. Register types and initial values were checked
separately. Reversing the busy LED in a test copy made ABC identify
`led[1]` as the differing output.

The board unit tests compare the exported computation against an incremental
PyTorch model using the same tied INT8 input embeddings and all 32 positions.
The host tests replay the USER1 handshake and predicted token IDs recorded
on the board, including delayed replies. They also check prompt handling,
bounds, wrong device IDs and rejection of invalid responses.

Reproduce the 1M calibration comparison with
`nix build -L .#tinystories-1M-board-check --no-link` or read the cached
output with `nix log .#tinystories-1M-board-check`.

The [frame checker](../tests/verify_frames.py) compares the configuration
words assembled from FASM with the output of OpenXC7 `bitread`. It allows
only zero-filled extra frames. Using the placement recorded by nextpnr and
the device database, it checks data, parity, active widths and clocking
for every mapped block RAM. It also reconstructs the BRAM payload of all
21 parameter banks and the causal mask from the Cider images. This includes
every bit of the 804,112 vocabulary words across 788 RAMB36s. Yosys implements
73 constant parameter columns and seven zero mask columns outside BRAM.
The checker verifies those 62,976 logical bits against the constant nets
and flip-flop data inputs in the mapped netlist. It also
checks the USER1 enable and MMCM dividers in the decoded frames.
Changing one position-embedding bit, one constant column or a mask bit in
separate test copies made the checker reject each copy.

Project X-Ray's `bit2fasm` also disassembled the configuration outside
the BRAM data frames. Reassembling the disassembly with `fasm2frames`
in sparse mode reproduced all 34,048 frames in this range. The 7,298
frames omitted by sparse assembly contained only zeros in the bitstream.
All 814,824 programmable interconnect selections
in the `INT_L` and `INT_R` tiles matched the route. The remaining 63,963
entries in those tiles are fixed or default connections in the device
database. No default destination had a second active selection.
Across the whole design, the additional decoded settings were 45,603
zero-valued defaults and 94 I/O bank `STEPDOWN` settings. The assembler
applies this setting to the whole bank. The decoded sites matched all
100 I/O sites in banks 14 and 15 in the package pin table.

A second nextpnr run with `--write` reproduced the FASM and BRAM placement
byte for byte. The routed netlist preserved all 63,822 signals with
consumers. Checking the 194,062 physical LUT input wires after pin
permutation recovered all 48,236 logic functions, including both halves
of shared LUTs. The same check covered the 2,152 RAMD32 cells and the
initialization, reset, clock and enable settings of all 4,642 registers.
On the 72-bit simple dual-port RAM in bank 73 the packer ties two
unused address pins high. UNISIM gave identical reads and writes at
all 256 addresses with either tie. Inverting the active read address
instead made the check fail.

Reloading the saved placement and routes into nextpnr reproduced all
1,685,470 FASM settings after sorting and excluding comments. A separate
check followed 1,928,242 routing switches across 1,992,065 wires. Each of
the 63,823 routed trees had one root at its driver, with no disconnected
segments or cycles. All 434,250 receiver pins connected to the expected
tree. The check used Project X-Ray's physical CLB wires for LUT inputs
because nextpnr permuted 165,731 of these connections after routing.

All 43,241 programmed LUT truth tables matched the decoded bitstream
at their routed sites. All 255,359 other tables contained zeros, including
the spare LUT the router used as a ground source at `SLICE_X128Y187`.
Yosys SAT checked both 64-entry final LayerNorm tables and their resets
in the mapped netlist. Each of the 50 distinct LUT6 functions used for
these constants also appeared at a distinct routed site, allowing for
permutation of the six inputs. Another 42 SAT checks covered the enables
and resets of the registered constant columns. These checks cover stored
bits and local wiring. They do not prove every routed connection. The
separate hardware test exercises the physical JTAG interface, clock and
inference datapath.

## Load the YPCB over JTAG

The following commands use the Digilent JTAG-HS3 and the tools pinned by
this flake. Verify `SHA256SUMS` from the same build. Check the detected model
before programming.

```sh
(cd result-board && sha256sum -c SHA256SUMS)
nix run .#openfpgaloader -- -c digilent_hs3 --freq 1000000 --detect
```

The test chain had one XC7K480T, IDCODE `0x23751093`, IR length 6. The top
nibble is the silicon revision. The following load **replaces the running
FPGA design in volatile SRAM**. It leaves flash unchanged. Check that the
loader reports `done 1`.

```sh
nix run .#openfpgaloader -- -c digilent_hs3 --freq 6000000 \
  --write-sram result-board/tinystories.bit
```

## Using an already configured FPGA

With the 1M design loaded and the JTAG-HS3 connected, run the full
comparison against the tied INT8 PyTorch reference from the same revision.

```sh
nix run .#board-verify -- --all
```

Both `board-verify` and `board-infer` reuse an OpenOCD Tcl server on
`127.0.0.1:6666` if available. If the connection is refused, they start
the pinned OpenOCD over a private pipe and stop it on exit. Both clients
check the IDCODE, select USER1 and send token IDs. Neither programs the
FPGA or writes flash. Run one client at a time.

The default checks 34 positions. `--all` includes six calibration windows
for 226 positions in about 16 minutes. To compare the reference files
and save a transcript, use the commands below.
The TSV records all three references, elapsed time and the raw USER1
acknowledgement (`ack`) and completion (`status`) words. A mismatch or
protocol error results in a nonzero exit status.

```sh
nix build .#board-reference -o result-reference
cmp result-reference result-board/reference.json
nix run .#board-verify -- --all > board-run.tsv
```

For greedy text generation, use the inference client.

```sh
nix run .#board-infer -- "Once" -n 4
nix run .#board-infer -- "Once" -n 32 --trace
```

The expected smoke-test text is `Once upon a time,`, IDs
`7454 2402 257 640 11`. Each prompt token consumes a position and yields a
prediction. The last prediction does not consume another position unless it
is fed back. For a prompt of length P, request at most 33 − P output tokens.
Each invocation starts a new context and prints the text when generation
finishes. Add `--trace` to print each input ID, predicted ID and elapsed
time to standard error as it completes. Times include JTAG polling.

### Optional external OpenOCD server

Use `--port 6666` (or another local port) to require an existing
[OpenOCD Tcl server](https://openocd.org/doc/html/Tcl-Scripting-API.html)
and disable automatic startup. For a different adapter, select its
interface configuration and keep the `xc7.tap` name. To manage the HS3
server manually, run this in another terminal and stop it with Ctrl+C.

```sh
nix run .#openocd -- -f interface/ftdi/digilent_jtag_hs3.cfg \
  -c 'transport select jtag' -c 'adapter speed 1000' -c 'bindto 127.0.0.1' \
  -c 'gdb_port disabled' -c 'telnet_port disabled' -c 'tcl_port 6666' \
  -f cpld/xilinx-xc7.cfg -c init
```

### USER1 protocol

USER1 is instruction `0x02` in the six-bit IR, per [AMD UG470](https://docs.amd.com/api/khub/documents/FOs3lXmlcWxBhTIFxVKyGA/content#page=161).
Use [32-bit DR scans](https://openocd.org/doc/html/JTAG-Commands.html) LSB
first and allow at least six inference clocks between UPDATE and the next
CAPTURE. Each scan returns the previous request's status. The first zero
poll after every launch must show busy set, rejection clear and the
previous length and prediction unchanged, even on restart. A matching
idle word alone could belong to the last request. Poll with zero while
the acknowledgement repeats. Require an idle, accepted result with the
new length and a valid token ID within 60 seconds.

| Field | Command | Status |
| --- | --- | --- |
| 31–24 | Zero | `0xA1` |
| 23 | Zero | Busy |
| 22 | Zero | Rejected token or context overflow |
| 21–16 | Bit 16 launches inference. Bit 17 starts a new context | Number of consumed tokens, 0 to 32 |
| 15–0 | Token ID | Last completed prediction |
