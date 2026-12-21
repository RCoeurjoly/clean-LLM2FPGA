# TinyStories on the YPCB XC7K480T

The board profile produces a batch-one, incremental inference engine for
the YPCB-00338-1P1 with an XC7K480T-FFG1156-1. One request consumes a GPT-2
token ID, updates the attention cache and returns the highest-scoring token
over all 50,257 rows. The host tokenizes the prompt and can feed the result
back. All decoder layers, the weights, the key/value cache and the
vocabulary search reside on the FPGA. The context holds 32 input tokens.

## Choose a checkpoint

The [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories)
is the training corpus. The build downloads just the selected pretrained
model's configuration and weights, with [pinned revisions and file hashes](../nix/tinystories.nix).
The following are separate targets. Use the spelling and capitalization shown.

```sh
nix build .#tinystories-1M-board-bitstream
nix build .#tinystories-3M-board-bitstream
nix build .#tinystories-8M-board-bitstream
nix build .#tinystories-28M-board-bitstream
nix build .#tinystories-33M-board-bitstream
nix build .#tinystories-1Layer-21M-board-bitstream
```

Each target uses the same PyTorch → MLIR → Calyx → Yosys → OpenXC7
pipeline, on-chip storage and device limits. Only 1M fits this board.
A failed fit stops the bitstream build. The table shows logical memory
allocations from the generated Calyx programs, before synthesis and packing.
All six models use 16 attention heads.

| Checkpoint | Layers | Width | Vocabulary (MiB) | Total (MiB) | Total / device BRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1M](https://huggingface.co/roneneldan/TinyStories-1M/blob/main/config.json) | 8 | 64 | 3.451 | 4.026 | 0.96× |
| [3M](https://huggingface.co/roneneldan/TinyStories-3M/blob/main/config.json) | 8 | 128 | 6.902 | 8.799 | 2.10× |
| [8M](https://huggingface.co/roneneldan/TinyStories-8M/blob/main/config.json) | 8 | 256 | 13.803 | 20.595 | 4.91× |
| [28M](https://huggingface.co/roneneldan/TinyStories-28M/blob/main/config.json) | 8 | 512 | 27.607 | 53.189 | 12.67× |
| [33M](https://huggingface.co/roneneldan/TinyStories-33M/blob/main/config.json) | 4 | 768 | 41.410 | 69.807 | 16.63× |
| [1Layer-21M](https://huggingface.co/roneneldan/TinyStories-1Layer-21M/blob/main/config.json) | 1 | 1,024 | 55.214 | 68.102 | 16.23× |

For comparison without placement or RTL simulation, build the six JSON
reports together, or pick a single size and stage.

```sh
nix build .#tinystories-board-memory -o result-tinystories-memory
cat result-tinystories-memory/3M.json
nix build .#tinystories-3M-board-memory
nix build .#tinystories-3M-board-rtl
nix build -L .#tinystories-3M-board-check
```

The memory report breaks down vocabulary, positional embeddings, decoder
parameters, key/value cache, scratch space and host buffers. The CPU check
compares the exported decoder and row projection against the corresponding
tied PyTorch model. It also reads the memory images that Yosys will load
and checks every vocabulary code, scale, position embedding and decoder
parameter against the selected export. For all six sizes the logits matched
exactly at every position of a 32-token input, including IDs 50,256 and 0. All
`tinystories-<size>-board-*` targets use that size's
weights and geometry. The short `board-*` names retain the 1M defaults.

For actual mapped resource counts, build the netlist for the desired size.
This can take hours for the largest models. On a 32 GiB workstation run
one large synthesis at a time. Use `--max-jobs 1` when requesting multiple
sizes in one Nix command. The fit check runs after this stage, so the
netlist and its statistics remain available for oversized designs.
For example, Yosys reported a peak of 26,205 MB during logic mapping for
33M, with additional memory needed by ABC.

```sh
nix build .#tinystories-3M-board-netlist -o result-3M-netlist
cat result-3M-netlist/stat.json
```

Yosys counts before placement include the board interface. The LUT estimate
includes four LUTs per RAM32M. The BRAM budget is 1,910 units of 18 Kib each.

| Checkpoint | RAMB36E1 | RAMB18E1 | 18 Kib units | Estimated LUTs | Flip-flops |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1M | 887 | 79 | 1,853 | 47,312 | 5,650 |
| 3M | 2,008 | 36 | 4,052 | 48,810 | 4,930 |
| 8M | 4,679 | 67 | 9,425 | 57,941 | 5,032 |
| 28M | 12,110 | 61 | 24,281 | 79,019 | 4,958 |
| 33M | 15,870 | 102 | 31,842 | 92,742 | 5,055 |

The CPU check also measures the effect of replacing the input embedding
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
| 1Layer-21M | 185 / 192 | 0.098282 |

## Measured 1M result

The full bitstream routed with OpenXC7 and ran on the YPCB. The first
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

| Resource | Placed | XC7K480T capacity | Used |
| --- | ---: | ---: | ---: |
| BRAM tiles containing at least one used half | 927 | 955 | 97.1% |
| 18 Kib BRAM halves | 1,853 | 1,910 | 97.0% |
| Physical LUTs | 41,167 | 298,600 | 13.8% |
| Flip-flops | 5,650 | 597,200 | 0.9% |
| Slices | 13,901 | 74,650 | 18.6% |
| DSP48E1 | 0 | 1,920 | 0% |

The implementation uses 887 RAMB36E1, 79 RAMB18E1 and 253 RAM32M cells.
There are 28 completely free BRAM tiles and one spare half on a partially
used tile. Router2 ended with zero overused wires and zero architecture
violations. Router1 confirmed route legality. The post-route estimate for
`accelerator_clk` was 19.61 MHz against a 10 MHz constraint. The pinned
router's timing model omits some hard-block paths, including BRAM timing
arcs. The hardware measurements apply to the configured 10 MHz clock only.

The tested 18,735,106-byte file has SHA-256
`b8e8a9b17a323dcedafd26c7d25162ded30ed961438716989d0d240c159cc48b`.
The file header uses a fixed date to make repeat builds comparable.

## Build and check

From the repository root on x86-64 Linux, run

```sh
nix flake check
nix build -L .#board-bitstream --out-link result-board
(cd result-board && sha256sum -c SHA256SUMS)
cat result-board/{fit.json,verification.log}
```

These commands run offline with respect to the FPGA. They never program a
device. Nix may download dependencies on a fresh machine. The bitstream
build runs independently of the two optional Verilator targets. Each
simulated token requires a full vocabulary search and the full context
can take several hours.

| Target | What it establishes |
| --- | --- |
| `board-rtl` | Calyx-generated kernel, external memory bindings and matching initialization images |
| `board-simulation` | Optional four predictions through USER1 and checks of all scores |
| `board-window` | Optional full context, overflow rejection, restart and a repeat of the first token |
| `board-ram` | Yosys block and distributed RAM mapping checkpoint |
| `board-netlist` | Xilinx cell mapping, structural checks and compressed JSON netlist |
| `board-fit` | Pre-placement resource counts and limits |
| `board-route` | OpenXC7 placement, routing, timing log and compressed FASM |
| `board-bitstream` | `tinystories.bit`, SHA-256, resource, placement, timing and readback reports |

The `direct-*` and `torchao-*` profiles continue to return full logit tensors.
The default package remains `direct-netlist`. Their [RTL comparison](rtl-comparison.md)
counts 878,598,784 allocated bits for the TorchAO implementation. The
XC7K480T has 955 blocks of 36 Kib each, or 35,205,120 bits. An allocation
alone cannot predict packing losses or routing feasibility. Device limits
come from AMD's [7 Series selection guide](https://www.amd.com/content/dam/xilinx/support/documents/selection-guides/7-series-product-selection-guide.pdf#page=4)
and [UG474](https://docs.amd.com/r/en-US/ug474_7Series_CLB/7-Series-FPGA-CLB-Resources?contentId=tirdSQuWvngmLJiyt9ARvw).

The board profile has 93 logical memories. Their sizes in
`board-futil/model.futil` sum to 4.026 MiB.

| Allocation | Bits |
| --- | ---: |
| Shared embedding and projection | 28,948,032 |
| Parameters for all eight decoder layers | 3,457,024 |
| Key and value caches | 1,048,576 |
| Scratch buffers | 256,256 |
| Position embeddings | 65,536 |
| Host input and output | 96 |
| **Total** | **33,775,520** |

## How the compiler reduces storage

1. [The PyTorch export](../model/board.py) uses the pinned Hugging Face model
   and the same TorchAO version-2 INT8 linears. It exports a single GPT-Neo
   block and a four-lane projection. Each layer has its own parameters. The
   32-position causal mask is equivalent for this model's local and global
   attention in this window. A fresh request at position zero makes older
   cache rows invisible, including any uninitialized values.
2. [Torch-MLIR and MLIR](../nix/pipeline.nix) lower both exports. A
   [Linalg transformation](../tools/cache_activations.py) materializes each
   quantized activation once so weight casts can fuse into dot products.
   [The MLIR schedule](../tools/compose_board.py) iterates over the layers,
   addresses the parameter banks, writes one new cache row per layer and
   scans the projection rows with a running argmax. Ties keep the lowest ID.
   No sequence-by-vocabulary logit buffer is needed.
3. [Memory binding](../tools/bind_board.py) shares the language-model head's
   INT8 table with the input embedding. Each token uses one 36-bit word per
   four hidden dimensions (sixteen words for 1M).
   The low 32 bits of each hold four signed bytes. The last eight words also
   carry four bits each of the FP32 row scale, most significant nibble first.
   The scale stays exact. The input embedding changes from FP32 to the
   dequantized INT8 row, so predictions can differ from the original profile.
4. CIRCT lowers the loops to Calyx. Calyx shares registered floating-point
   units and emits the computation and control RTL. [The board top](../rtl/ypcb.sv)
   supplies clocking, reset, JTAG and the host handshake. It leaves one idle
   clock after the position write so the write acknowledgement clears before
   the first Calyx read. This is the only new handwritten SystemVerilog.
5. [Yosys and OpenXC7](../nix/board.nix) implement the top using the
   [YPCB pin assignments](../rtl/ypcb.xdc). The oscillator on AA28 is 50 MHz.
   The MMCM drives a 10 MHz inference clock. The three LEDs on P30, M30 and
   N30 indicate clock lock, busy and a nonempty context respectively.
   The [pinned router](../nix/openxc7.nix) uses this repository's earlier
   Kintex toolchain fixes. In particular RAMB36 reads of width nine need
   the odd-width mode feature in addition to the two half-block widths.
   Yosys maps arithmetic to LUTs and offers the 32-deep distributed RAM
   option for shallow scratchpads. This leaves space for the key/value
   cache and avoids unsupported single-port LUTRAM primitives.
   Each RAMB36 needs both halves of a tile. The pre-placement script pairs
   RAMB18 cells in the eight central columns and leaves the full blocks
   to nextpnr. The post-route script records each memory's physical site.

The `used` section of `fit.json` counts primitives after Yosys mapping.
In particular, `bram18` counts two units per RAMB36 and one per RAMB18.
The `placed` section counts physical LUTs, flip-flops and slices after
routing. A LUT driving both O5 and O6 consumes one physical LUT site.
The flow checks each enabled BRAM half in the routed FASM and records the
number of distinct occupied tiles.

## What verification covers

The board unit tests compare the exported computation against an incremental
PyTorch model using the same tied INT8 input embeddings and all 32 positions.
The [Verilator driver](../tests/board.cpp) supplies the scan signals at the
boundary of BSCANE2. It also checks invalid tokens, requests while busy and
the host memory handoff. The simulation substitutes the generated clock and
lock signal for the physical oscillator and MMCM.

[The score checker](../tests/check_projection.py) recomputes every logit from
the final decoder activation captured in RTL and verifies every FP32 bit and
the winner. It separately compares the end-to-end predictions with PyTorch
on identical token histories. The compiler's floating-point reductions can
change the decoder activation, so those two comparisons answer different
questions.

In the four-token standalone kernel run, all 201,028 projection scores
and four argmax results passed the bitwise check. The tied PyTorch model
chose the same four tokens with a mean absolute logit difference of
0.129311 and minimum logit cosine similarity of 0.999666. The separate
USER1 test reached the first two predictions before it was stopped.

Reproduce the 1M calibration comparison with
`nix build -L .#tinystories-1M-board-check --no-link` or read the cached
output with `nix log .#tinystories-1M-board-check`.

The [frame checker](../tools/verify_frames.py) compares the configuration
words assembled from FASM with the output of OpenXC7 `bitread`. It allows
only zero-filled extra frames. Using the placement recorded by nextpnr and
the device database, it checks data, parity, active widths and clocking
for every mapped block RAM. It independently compares all 804,112
vocabulary words against their assigned sites and 9-bit lanes in 788
decoded RAMB36 images and checks the USER1 enable and MMCM dividers.
The tested file passed all 45,892 assembled frames and 444 additional
zero-filled frames. The separate hardware test exercises the actual JTAG
interface, clock and inference datapath.

## Load the YPCB over JTAG

The following commands use the Digilent JTAG-HS3 and the tools pinned by
this flake. Verify the checksum above for the tested file or use the
corresponding `SHA256SUMS` from your own build. Check the detected model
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

Start the local OpenOCD server in a separate terminal and stop it with
Ctrl+C when finished.

```sh
nix run .#openocd -- -f interface/ftdi/digilent_jtag_hs3.cfg \
  -c 'transport select jtag' -c 'adapter speed 1000' -c 'bindto 127.0.0.1' \
  -c 'gdb_port disabled' -c 'telnet_port disabled' -c 'tcl_port 6666' \
  -f cpld/xilinx-xc7.cfg -c init
```

## Using an already configured FPGA

Use the board's correct adapter configuration and OpenOCD's
`cpld/xilinx-xc7.cfg` with the default `xc7.tap` name. The client expects a
local [OpenOCD Tcl server](https://openocd.org/doc/html/Tcl-Scripting-API.html)
on port 6666. It checks the IDCODE, selects USER1 and sends token IDs.
It never loads a bitstream or writes flash.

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
Use `--port` to match a nondefault OpenOCD Tcl port.

USER1 is instruction `0x02` in the six-bit IR, per [AMD UG470](https://docs.amd.com/api/khub/documents/FOs3lXmlcWxBhTIFxVKyGA/content#page=161).
Use [32-bit DR scans](https://openocd.org/doc/html/JTAG-Commands.html) LSB
first and allow at least six inference clocks between UPDATE and the next
CAPTURE. Each scan returns the previous request's status. Poll with zero
until busy clears, then check rejection and the updated context length.

| Field | Command | Status |
| --- | --- | --- |
| 31–24 | Zero | `0xA1` |
| 23 | Zero | Busy |
| 22 | Zero | Rejected token or context overflow |
| 21–16 | Bit 16 launches inference. Bit 17 starts a new context | Number of consumed tokens, 0 to 32 |
| 15–0 | Token ID | Last completed prediction |
