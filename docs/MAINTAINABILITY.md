# Maintainability audit

For the current 1M design, start with the [compiler changes and remaining
exceptions](#1m-numerical-correctness-and-compiler-simplification), the
[cloc comparison](#measuring-the-review-size) and the [board correctness
contract](board-fit.md#1m-correctness-contract).

Audit conducted on 2026-12-21 against repository baseline [`3e3b2edd`](https://github.com/RCoeurjoly/clean-LLM2FPGA/commit/3e3b2eddb593cccf7f7c9a93a0e363c168268791), before adding this document.

The goal is to reduce locally maintained code by using upstream projects, packages, passes and compiler primitives wherever they satisfy the requirements of the TinyStories PyTorch-to-Xilinx-netlist pipeline. The priority is to reduce the number of downstream compiler modifications while preserving numerical correctness, synthesis behavior and the ability to compile the full model.

The implementation follow-up and verification results are recorded in [section 11](#11-implementation-follow-up). Sections 1–10 describe the audited baseline.

## 1. Baseline and maintenance ranking

For a working tree with local builds, run `cloc --fmt=1 --vcs=git` to count
tracked files or `cloc --fmt=1 --exclude-dir=build .` to include untracked
sources outside the build directory. Add `--exclude-lang=Markdown` for
code-only comparisons. A plain directory scan includes generated RTL,
memory images and simulation logs even when Git ignores them.

The audit reproduced `cloc --fmt=1 .` with cloc 2.08.

| Rank | Language | Files | Blank | Comment | Code | Maintenance load | Reason |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | diff | 59 | 163 | 1,155 | 1,742 | Very high | Changes to seven upstream projects, many in compiler internals |
| 2 | Rust | 5 | 17 | 16 | 290 | High | Custom Calyx compiler algorithms and allocator management |
| 3 | C++ | 4 | 6 | 2 | 227 | High | MLIR lowering passes with numerical correctness requirements |
| 4 | Nix | 37 | 23 | 19 | 906 | High | Toolchain packaging, pinned revisions and LLVM ABI compatibility |
| 5 | Verilog-SystemVerilog | 5 | 2 | 1 | 137 | Medium-high | Floating-point primitives and hardware handshakes |
| 6 | Python | 11 | 100 | 49 | 667 | Medium | Mostly tests, PyTorch integration and model-specific glue |
| 7 | CMake | 1 | 0 | 0 | 21 | Low | Building the custom compiler executables |
| 8 | Markdown | 2 | 22 | 0 | 73 | Very low | Documentation |
| | **Total** | **124** | **333** | **1,242** | **4,063** | | |

The ranking considers expected upgrade effort, dependence on upstream implementation details, numerical and synthesis correctness, and the cost of validating changes. The patch inventory accounts for 43% of counted source code. Calyx and CIRCT account for 87% of the patch LOC and also require the local Rust and C++ compiler support.

The 59 patch files contain 3,060 physical lines, including 1,219 additions and 345 deletions in the patched sources. The cloc patch counts include changed lines and patch metadata. All subsequent LOC figures use the cloc code column unless stated otherwise.

## 2. Patch inventory and upstream status

All 59 patch files under [`source/toolchain/nix/patches`](https://github.com/RCoeurjoly/clean-LLM2FPGA/tree/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/nix/patches) are referenced by the build. Some implement optional features that the selected pipeline never enables.

| Project | Patches | Code LOC | Share of patch LOC | Maintenance load |
|---|---:|---:|---:|---|
| Calyx | 26 | 848 | 48.7% | Very high |
| CIRCT | 18 | 668 | 38.3% | Very high |
| Yosys | 9 | 178 | 10.2% | Medium-high |
| Torch-MLIR | 2 | 16 | 0.9% | Medium |
| HardFloat | 1 | 12 | 0.7% | Medium-high |
| VAST | 2 | 11 | 0.6% | Medium |
| Icarus Verilog | 1 | 9 | 0.5% | Low |
| **Total** | **59** | **1,742** | **100%** | |

The audit inspected upstream source at the revisions listed in section 10. An absent change means the corresponding implementation examined at that revision still exhibits the original behavior or lacks the local feature. Open PRs and third-party forks beyond the cited evidence require further research. A removal candidate requires validation in the selected build and consideration of any supported standalone tool use.

### 2.1. Calyx (26 patches, 848 LOC)

The pinned Calyx source is from May 2025. The patches modify its parser, compiler passes, intermediate representation, primitives and Verilog backend. Most of the scalability changes remain local at the inspected upstream revision. The two principal build entry points are [`graph-calyx-backend.nix`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/nix/graph-calyx-backend.nix) and [`core-rtl.nix`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/nix/direct/core-rtl.nix).

| Patch file | LOC | Purpose and maintenance assessment |
|---|---:|---|
| `graph-calyx-bounded-parser.patch` | 168 | Parse and release PEG tokens incrementally. Upstream retains the original parser. High-priority scalability contribution. |
| `graph-calyx-balanced-merged-guards.patch` | 31 | Balance merged guard expressions to bound expression depth. Upstream still combines guards incrementally. |
| `graph-calyx-bounded-priority.patch` | 43 | Split long priority assignment cascades while preserving four-state ternary semantics. Local backend optimization. |
| `graph-calyx-intern-guards.patch` | 53 | Share structurally identical guard nodes. Upstream retains the original `GuardPool` representation. |
| `graph-calyx-bounded-disjoint-checks.patch` | 92 | Bound emitted guard-disjointness expressions. For the selected synthesis flow, investigate upstream `--disable-verify` as a replacement. |
| `graph-calyx-synthesis-check-dependencies.patch` | 6 | Suppress the verification expressions and their dependencies during synthesis. Upstream `--disable-verify` can provide the required suppression. |
| `graph-calyx-inferred-fsm-state-decode.patch` | 21 | Emit combinational state decodes in place of large case assignment tables. Upstream retains the original emission. |
| `graph-calyx-deterministic-fsm-emission.patch` | 9 | Sort FSM assignment destinations for reproducible output. Upstream still iterates through a hash map. |
| `graph-calyx-live-control-ranges.patch` | 19 | Integrate the local `LiveControlSet` representation into liveness analysis. |
| `graph-calyx-packed-conflicts.patch` | 16 | Integrate the local packed conflict graph into resource sharing. Upstream still uses petgraph's matrix graph. |
| `graph-calyx-unit-bound-conflicts.patch` | 18 | Skip conflict graph construction for cell classes where sharing is disabled by a bound of one. Upstream still constructs the graph. |
| `graph-calyx-type-graph-lifetime.patch` | 70 | Color and release conflict graphs one cell type at a time. Upstream retains the graphs across types in the original implementation. |
| `graph-calyx-signed-divider-sharing.patch` | 8 | Mark signed division primitives as shareable with stable results. Requires validation of sharing semantics. Upstream lacks these attributes on the signed divider. |
| `graph-calyx-invoke-port-summary.patch` | 60 | Cache reference-port usage for completed callees during invoke compilation. Upstream performs repeated scans. |
| `graph-calyx-invoke-cleanup-schedule.patch` | 4 | Run dead-group removal immediately after invoke compilation. Investigate expressing the ordering through upstream pass configuration. |
| `graph-calyx-component-cleanup.patch` | 27 | Optional dead-cell removal after each component rewrite. Disabled by default and unused in the selected pipeline. |
| `graph-calyx-simplify-cleanup.patch` | 32 | Optional cleanup after control simplification. Disabled by default and unused in the selected pipeline. |
| `graph-calyx-promotion-cleanup.patch` | 23 | Optional cleanup after static promotion. Disabled by default and unused in the selected pipeline. |
| `graph-calyx-memory-stats.patch` | 32 | Memory statistics during cell sharing. Diagnostic instrumentation. |
| `graph-calyx-simplify-memory-stats.patch` | 9 | Memory statistics during control simplification. Diagnostic instrumentation. |
| `graph-calyx-invoke-memory-stats.patch` | 10 | Memory statistics during invoke lowering. Diagnostic instrumentation. |
| `graph-calyx-invoke-timing.patch` | 22 | Timing of invoke lowering and memory snapshots. Diagnostic instrumentation. |
| `graph-calyx-invoke-debug-snapshots.patch` | 19 | Restrict expensive allocator snapshots to debug logging. Depends on the other instrumentation patches. |
| `graph-calyx-pass-memory-boundaries.patch` | 6 | Memory stats and reclamation at pass boundaries. Profile the effect of retiring explicit reclamation. |
| `graph-calyx-phase-logging.patch` | 44 | Compiler phase and pass logging. Diagnostic instrumentation. |
| `graph-calyx-static-promotion-diagnostics.patch` | 6 | Memory statistics during static promotion. Diagnostic instrumentation. |
| **Total** | **848** | |

The resource-sharing changes (131 patch LOC), parser (168 LOC), and guard/FSM generation changes (255 LOC) are the most substantial implementation obligations. They address genuine scalability problems. [`docs/rtl-comparison.md`](rtl-comparison.md) records generated RTL sizes of approximately 37–42 MB for the two TinyStories pipelines. Measure full-model compilation time and peak resident memory when testing upstream replacements.

The 82 LOC of optional cleanup patches and 148 LOC of diagnostic instrumentation are initial removal candidates. Changes to instrumentation may require rebasing later patches that build upon it. Allocator reclamation may affect peak RSS and should be measured separately from logging.

Use the native Calyx `--disable-verify` switch in the synthesis build and applicable synthesis-mode test invocations to evaluate retiring the two disjoint-check patches (98 LOC). The pinned executable exposes this switch. The general-purpose Verilog backend may still need bounded verification expressions when verification is enabled on large designs.

Upstream references — [compiler options](https://github.com/calyxir/calyx/blob/e1bca4bf6779ccc98b5099f9a2284ca3b0bef637/docs/compiler.md), [parser](https://github.com/calyxir/calyx/blob/e1bca4bf6779ccc98b5099f9a2284ca3b0bef637/calyx/frontend/src/parser.rs), [Verilog backend](https://github.com/calyxir/calyx/blob/e1bca4bf6779ccc98b5099f9a2284ca3b0bef637/calyx/backend/src/verilog.rs), [cell sharing](https://github.com/calyxir/calyx/blob/e1bca4bf6779ccc98b5099f9a2284ca3b0bef637/calyx/opt/src/passes/cell_share.rs), [weight graph](https://github.com/calyxir/calyx/blob/e1bca4bf6779ccc98b5099f9a2284ca3b0bef637/calyx/utils/src/weight_graph.rs), [pass schedule](https://github.com/calyxir/calyx/blob/e1bca4bf6779ccc98b5099f9a2284ca3b0bef637/calyx/opt/src/default_passes.rs).

### 2.2. CIRCT (18 patches, 668 LOC)

The patched verifier is built into CIRCT itself. The remaining changes are applied to copies of upstream `SCFToCalyx.cpp`, `FlattenMemRefs.cpp` and `CalyxEmitter.cpp` compiled into locally maintained executables. See [`selected-toolchain.nix`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/nix/selected-toolchain.nix) and [`graph-calyx-passes.nix`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/nix/graph-calyx-passes.nix).

| Patch file | LOC | Purpose and maintenance assessment |
|---|---:|---|
| `graph-calyx-cached-comb-inlining.patch` | 112 | Cache control symbol uses to avoid repeated scans while inlining combinational groups. Upstream still uses its original lowering pattern. |
| `graph-calyx-cached-group-elimination.patch` | 79 | Reuse a control-use index when deleting unused groups. Upstream retains the original elimination pattern. |
| `graph-calyx-indexed-memory-ports.patch` | 77 | Index memory input ports to avoid repeated searches in an already constructed component. Upstream retains the original rewrite. |
| `graph-calyx-control-symbol-verification.patch` | 31 | Verify control symbol references through `SymbolTableCollection`. Upstream still performs individual lookups. |
| `graph-calyx-group-use-verification.patch` | 20 | Index group uses during verification and avoid repeated traversal. Upstream retains the original query. |
| `graph-calyx-typed-block-names.patch` | 19 | Derive block ordinals directly from typed IR without constructing assembly printing state. Upstream retains the original naming approach. |
| `calyx-float-format-conversion.patch` | 114 | Lower F32/F64 conversions and fused multiply-add to registered floating-point primitives. Current upstream SCF-to-Calyx lowering lacks these operations. |
| `calyx-exact-float-constants.patch` | 17 | Serialize floating constants through exact integer bit patterns. Upstream still converts to decimal text. |
| `calyx-float-cast-handshake.patch` | 3 | Write a destination register when the floating-point primitive reports completion. Upstream still asserts the write enable directly. |
| `graph-calyx-group-extern-files.patch` | 24 | Group external primitive declarations sharing a source file. Upstream emits declarations individually. |
| `graph-calyx-port-interval-export.patch` | 5 | Export the Calyx `interval` port attribute, used by the local floating-point primitives. |
| `graph-calyx-typed-invoke-bindings.patch` | 77 | Derive invoke port bindings from typed SSA operands and port directions. Upstream relies on assembly spelling metadata. |
| `graph-calyx-unsigned-index-casts.patch` | 43 | Support `arith.index_castui` with unsigned widening and truncation. Upstream SCF-to-Calyx still lacks this operation. |
| `graph-calyx-control-flow-dependency.patch` | 6 | Register the control-flow dialect needed by patterns that create branches. The upstream pass still omits this dependency. |
| `calyx-read-memory-ports.patch` | 5 | Drive write data to zero on memory reads. The upstream lowering still lacks this assignment. |
| `graph-memref-row-major-flatten.patch` | 17 | Fix incorrect linear addresses for rank-three and higher memory accesses. Confirmed upstream correctness bug. |
| `graph-calyx-input-origin.patch` | 7 | Propagate custom input-origin and runtime-port metadata. No producer of these attributes exists in the selected repository pipeline. |
| `graph-calyx-reference-primitive-export.patch` | 12 | Support the custom `llm2fpga.ref` attribute on primitives. No producer exists in the selected repository pipeline. |
| **Total** | **668** | |

The six analysis and traversal optimizations account for 338 LOC and are strong upstream contribution candidates. The custom floating-point and export changes require careful numerical and scheduling verification. The two repository-specific metadata patches (19 LOC) are candidates for removal.

#### Verified row-major flattening bug

A small test of `memref.load` on a `memref<2x3x4xi32>` at indices `[1, 2, 3]` produced the following results using locally installed tools.

| Tool | Flattened index | Result |
|---|---:|---|
| Unpatched CIRCT 1.144.0, `5dc62fe` | 59 | Incorrect |
| Local patched CIRCT driver | 23 | Correct |
| Upstream MLIR `--flatten-memref` | 23 | Correct |

The following input reproduces the issue.

```mlir
module {
  func.func @main(%m: memref<2x3x4xi32>) -> i32 {
    %i = arith.constant 1 : index
    %j = arith.constant 2 : index
    %k = arith.constant 3 : index
    %v = memref.load %m[%i, %j, %k] : memref<2x3x4xi32>
    return %v : i32
  }
}
```

Run `circt-opt rank3.mlir --flatten-memref --canonicalize` and `llm2fpga-calyx-opt rank3.mlir --flatten-memref --canonicalize` to compare indices. The upstream implementation multiplies the prefix by an entire suffix of dimensions on each iteration. Correct row-major indexing uses the recurrence `((1 * 3) + 2) * 4 + 3 = 23`.

MLIR's own `--flatten-memref` computes the correct index but retains the multidimensional function argument and introduces a `memref.reinterpret_cast`. CIRCT's implementation also rewrites function signatures and globals, as required by the current Calyx lowering. A focused upstream fix to CIRCT is the preferred approach.

Upstream references — [SCF-to-Calyx conversion](https://github.com/llvm/circt/blob/1d6ae5f4ca5b00897f57744531df2636a42f5795/lib/Conversion/SCFToCalyx/SCFToCalyx.cpp), [conversion pass definitions](https://github.com/llvm/circt/blob/1d6ae5f4ca5b00897f57744531df2636a42f5795/include/circt/Conversion/Passes.td), [Calyx operations](https://github.com/llvm/circt/blob/1d6ae5f4ca5b00897f57744531df2636a42f5795/lib/Dialect/Calyx/CalyxOps.cpp), [Calyx emitter](https://github.com/llvm/circt/blob/1d6ae5f4ca5b00897f57744531df2636a42f5795/lib/Dialect/Calyx/Export/CalyxEmitter.cpp), [CIRCT FlattenMemRefs](https://github.com/llvm/circt/blob/1d6ae5f4ca5b00897f57744531df2636a42f5795/lib/Transforms/FlattenMemRefs.cpp), [MLIR passes](https://mlir.llvm.org/docs/Passes/).

### 2.3. Yosys (9 patches, 178 LOC)

Yosys provides the clearest immediate opportunities for adopting upstream fixes. See [`graph-yosys.nix`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/nix/graph-yosys.nix).

| Patch file | LOC | Upstream status and assessment |
|---|---:|---|
| `graph-yosys-sdp72-upper-parity.patch` | 3 | **Fixed upstream.** George Haworth's PR [#5833](https://github.com/YosysHQ/yosys/pull/5833) merged 2026-04-25. The inspected upstream source and local Yosys 0.71 package contain the correct BRAM parity mapping. |
| `graph-yosys-keyed-mux-grouping.patch` | 16 | **Equivalent optimization upstream.** PR [#5809](https://github.com/YosysHQ/yosys/pull/5809) merged 2026-04-24. The upstream `opt_reduce` implementation groups selector bits by input data. |
| `graph-yosys-connection-helpers.patch` | 49 | Registers the custom `opt_connection_helpers` pass. The selected pipeline never calls it. Remove if standalone support is unnecessary. |
| `graph-yosys-whole-wire-aliases.patch` | 47 | Registers the custom `opt_whole_wire_aliases` pass. The selected pipeline never calls it. |
| `graph-yosys-bounded-gzip.patch` | 22 | Bounded gzip output buffer. Upstream retains the original buffering implementation. The selected pipeline writes uncompressed `.il` and `.json` files. |
| `graph-yosys-fsm-cached-bits.patch` | 17 | Cache FSM control bits to avoid repeated extraction. Upstream still performs repeated extraction. The pipeline sets `fsm_encoding` to `none`, so check whether FSM optimization is ever used before retaining this patch. |
| `graph-yosys-deminout-no-inout.patch` | 11 | Skip connection analysis when no selected inout ports exist. Upstream retains the original analysis. |
| `graph-yosys-consteval-lazy-mux.patch` | 8 | Extract only candidate mux branches during constant evaluation. Upstream still eagerly extracts them. |
| `graph-yosys-proc-prune-empty.patch` | 5 | Skip alias analysis for modules with no processes. Upstream still constructs the worker. |
| **Total** | **178** | |

Upgrading Yosys and removing the two unused passes and gzip patch would address approximately 140 LOC (137 LOC in these five patches). The FSM optimization offers another potential 17 LOC reduction. Test full synthesis and memory mapping before retiring these patches.

Upstream references — [BRAM mapping fix](https://github.com/YosysHQ/yosys/commit/aba5b279c6ea3c7ef0867f43d2f7d8dc23d9f440), [mux grouping optimization](https://github.com/YosysHQ/yosys/commit/4abaca273ebe7d581100954031ed2c7443c74fd7), [current Yosys source](https://github.com/YosysHQ/yosys/tree/1194de86857d1cc252109dea6d127008751036b4).

### 2.4. Other upstream projects (6 patches, 48 LOC)

| Project | Patch file | LOC | Upstream status and assessment |
|---|---|---:|---|
| Icarus Verilog | `graph-iverilog-vpi-top-word.patch` | 9 | **Fixed upstream.** PR [#1412](https://github.com/steveicarus/iverilog/pull/1412) merged 2026-09-04. Pin a revision containing the fix. |
| Torch-MLIR | `graph-torch-shared-mlir.patch` | 10 | Shared MLIR linking for the locally split SDK. Upstream retains the original linking configuration. |
| Torch-MLIR | `graph-torch-tablegen-path.patch` | 6 | Explicitly locate `mlir-tblgen` outside the SDK's CMake package. Local packaging workaround. |
| VAST | `graph-vast-concat-line-breaks.patch` | 4 | Permit line breaks in long Verilog concatenations. Upstream retains the original pretty-printer. |
| VAST | `graph-vast-preserve-binary-tree.patch` | 7 | Preserve expression tree depth when serializing equal-precedence expressions. Upstream retains the original precedence logic. |
| HardFloat | `calyx-float-division-handshake.patch` | 12 | Correct rounding and state initialization for special cases in division and square root. Upstream adoption has not been confirmed. |
| | **Total** | **48** | |

Calyx currently depends on VAST 0.3.3. Our recipe directly modifies the vendored crate and refreshes its Cargo file checksum. Upstreaming these two small serializer changes would eliminate that packaging workaround.

The local Icarus Verilog 13.0 executable still fails [`inline-bit-counts.sv`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/compiler/tests/verilog/inline-bit-counts.sv) at the inline complement count. Locally installed patched 12.0 builds pass. The merged upstream fix is present in the inspected current source. Use a release or revision containing the fix, and run the existing simulator regression before removing the backport. The relevant merge commit is [`5ab23063`](https://github.com/steveicarus/iverilog/commit/5ab23063fe15bae91f8453e5f50a35cb03ea3206).

Upstream references — [Torch-MLIR CMake configuration](https://github.com/llvm/torch-mlir/blob/b594cac295e100119e55f83d4e6ced320b256ff9/CMakeLists.txt), [Torch-MLIR executable linking](https://github.com/llvm/torch-mlir/blob/b594cac295e100119e55f83d4e6ced320b256ff9/tools/torch-mlir-opt/CMakeLists.txt), [VAST serializer](https://github.com/vegaluisjose/vast/blob/315d17bb9c8d3d623d83341452b58491c0fe1441/src/subset/pretty_print.rs), [HardFloat](https://www.jhauser.us/arithmetic/HardFloat.html).

## 3. Rust (290 LOC)

| File | Code LOC | Maintenance load and purpose |
|---|---:|---|
| [`PackedConflictGraph.rs`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/compiler/native/calyx/PackedConflictGraph.rs) | 84 | High. Packed triangular conflict matrix with traversal compatible with Calyx's petgraph-based coloring code. |
| [`LiveControlSet.rs`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/compiler/native/calyx/LiveControlSet.rs) | 41 | High. Sorted disjoint ranges compress live control identifiers and implement exact intersection. |
| [`CompilerMemory.rs`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/compiler/native/calyx/CompilerMemory.rs) | 54 | Medium. GNU/Linux allocator statistics and reclamation through direct glibc calls. |
| [`PackedConflictGraphTests.rs`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/compiler/native/calyx/PackedConflictGraphTests.rs) | 74 | Low. Regression coverage for the custom graph representation. |
| [`LiveControlSetTests.rs`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/compiler/native/calyx/LiveControlSetTests.rs) | 37 | Low. Regression coverage for insertion and intersection of control ranges. |
| **Total** | **290** | |

The 179 production Rust LOC are copied into Calyx at build time. Their correctness and maintained compatibility depend on internal compiler behavior. Upstreaming the two data-structure improvements would also remove their integration patches. Evaluate whether external profiling and ordinary upstream compiler logging can replace `CompilerMemory.rs` and associated diagnostic instrumentation. Explicit allocator reclamation needs a separate peak RSS comparison.

Keep the 111 LOC of regression tests while these algorithms remain in use. They make it possible to validate replacement implementations.

## 4. C++ (227 LOC)

| File | Code LOC | Maintenance load and purpose |
|---|---:|---|
| [`PrepareArithmetic.cpp`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/compiler/passes/calyx/PrepareArithmetic.cpp) | 148 | High. Arithmetic and memory legalization rules with exact numerical and hardware behavior requirements. |
| [`PrepareMath.cpp`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/compiler/passes/calyx/PrepareMath.cpp) | 38 | Medium. Selects upstream polynomial approximation and expansion patterns, with a custom floor rewrite. |
| [`Driver.cpp`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/compiler/passes/calyx/Driver.cpp) | 33 | Low individually. Registers local and patched passes in a custom `mlir-opt`-style executable. |
| [`Translate.cpp`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/compiler/passes/calyx/Translate.cpp) | 8 | Low individually. Registers the patched Calyx exporter. |
| **Total** | **227** | |

### Opportunities to reuse upstream MLIR passes

| Local functionality | Upstream alternative and qualification |
|---|---|
| `rsqrt`, `fpowi`, `ceil` expansion | `--math-expand-ops` supports these operations and selective expansion through its `ops` option. |
| Rounding to nearest even | Upstream math expansion supports `roundeven`. Check the generated operations, F32/F64 support and numerical results against the Calyx arithmetic tests. |
| Floating-point minimum and maximum | `--arith-expand` contains comparison/select expansions. The local implementation also explicitly handles signed-zero ties, which our regression tests require. Verify this behavior before switching. |
| Constant floating-point truncation | `arith.truncf` implements constant folding. Investigate canonicalization against the local float-conversion tests and rounding restrictions. |
| Memory copies | MLIR's bufferization transform API can emit `linalg.copy`, which `--convert-linalg-to-loops` can lower. Investigate configuring copy generation at bufferization, including copies created by buffer-results-to-out-params. |
| Polynomial approximations for exponential and tanh | `PrepareMath` already uses upstream `populateMathPolynomialApproximationPatterns`. The pinned production `mlir-opt` exposes `--math-expand-ops`, while the polynomial approximation API is available as a library pattern. |
| Floating-point absolute value | CIRCT already lowers `math.absf`. Verify F64 behavior and exact bit masks against the local implementation before relying on it. |

The remaining preparation rules cover resource-attribute materialization, negation, `copysign`, Boolean-to-float casts and assertion behavior. They must be preserved through verified equivalent lowering. In particular, expanding FMA into ordinary multiply and add would change fused rounding semantics.

`PrepareMath.cpp` already delegates substantially to upstream code. `PrepareArithmetic.cpp` offers more scope for consolidation. Once the local passes and modified exporter can be replaced by upstream functionality, standard `circt-opt` and `circt-translate` become viable entry points and the driver wrappers can be retired.

Upstream references — [MLIR passes](https://mlir.llvm.org/docs/Passes/), [arithmetic expansions](https://github.com/llvm/llvm-project/blob/6791ab2914564f600a32bdcb2e2195e772907cc1/mlir/lib/Dialect/Arith/Transforms/ExpandOps.cpp), [arithmetic folding](https://github.com/llvm/llvm-project/blob/6791ab2914564f600a32bdcb2e2195e772907cc1/mlir/lib/Dialect/Arith/IR/ArithOps.cpp), [polynomial approximations](https://github.com/llvm/llvm-project/blob/6791ab2914564f600a32bdcb2e2195e772907cc1/mlir/lib/Dialect/Math/Transforms/PolynomialApproximation.cpp), [bufferization transform API](https://mlir.llvm.org/python-bindings/autoapi/mlir/dialects/transform/structured/index.html).

## 5. Nix (906 LOC)

| Area | Files | Code LOC |
|---|---:|---:|
| Custom toolchain packaging | 10 | 428 |
| Pipeline stages and checks | 25 | 361 |
| Flake and RTL comparison | 2 | 117 |
| **Total** | **37** | **906** |

The custom packaging introduces considerable upgrade friction. The build has separate LLVM/MLIR SDKs for Torch-MLIR and CIRCT, a custom Torch-MLIR build, Calyx packaging, a nanobind bootstrap, patched compiler builds and a modified vendored Cargo dependency.

| Custom packaging file | Code LOC | Opportunity |
|---|---:|---|
| [`graph-calyx-backend.nix`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/nix/graph-calyx-backend.nix) | 83 | Retire compiler patches and copied Rust modules as upstream accepts them. |
| [`calyx.nix`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/nix/calyx.nix) | 74 | Reduce Cargo configuration workarounds and investigate reusable upstream packaging. |
| [`selected-toolchain.nix`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/nix/selected-toolchain.nix) | 56 | Consolidate package selection and SDK wiring where upstream packages support it. |
| [`graph-torch-mlir.nix`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/nix/graph-torch-mlir.nix) | 45 | Investigate reusable upstream Torch-MLIR builds and simplify SDK configuration. |
| [`graph-toolchain.nix`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/nix/graph-toolchain.nix) | 43 | Align the LLVM/MLIR SDK with the chosen Torch-MLIR revision. |
| [`graph-calyx-passes.nix`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/nix/graph-calyx-passes.nix) | 38 | Use standard CIRCT tools after upstream adoption of the necessary passes and fixes. |
| [`graph-nanobind.nix`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/nix/graph-nanobind.nix) | 33 | Evaluate the maintained Nixpkgs nanobind package. |
| [`graph-yosys.nix`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/nix/graph-yosys.nix) | 22 | Adopt a recent Nixpkgs Yosys and retire unnecessary overrides. |
| [`hardfloat.nix`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/nix/hardfloat.nix) | 20 | Small packaging obligation for the upstream primitive implementation. |
| [`graph-four-state-verifier.nix`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/nix/graph-four-state-verifier.nix) | 14 | Use an upstream Icarus revision containing PR #1412 and retain the regression check. |
| **Total** | **428** | |

The inspected Nixpkgs revision provides the following maintained packages.

| Package | Version | Relevance |
|---|---|---|
| CIRCT | 1.164.0 | Includes `out`, `lib`, `dev` and an LLVM SDK with CMake configuration. Evaluate replacing the external `circt-nix` dependency. [Package](https://github.com/NixOS/nixpkgs/blob/ffd1e2423caa3b4a926a938f26885c6b3dab002f/pkgs/by-name/ci/circt/package.nix) |
| Yosys | 0.72 | Candidate upgrade with upstream fixes to parity and mux optimization. [Package](https://github.com/NixOS/nixpkgs/blob/ffd1e2423caa3b4a926a938f26885c6b3dab002f/pkgs/by-name/yo/yosys/package.nix) |
| Icarus Verilog | 13.0 | The locally available 13.0 build fails the regression. Select a revision containing the merged fix. [Package](https://github.com/NixOS/nixpkgs/blob/ffd1e2423caa3b4a926a938f26885c6b3dab002f/pkgs/by-name/iv/iverilog/package.nix) |
| TorchAO | 0.18.0 | Evaluate replacing the local version-0.15.0 wheel recipe. [Package](https://github.com/NixOS/nixpkgs/blob/ffd1e2423caa3b4a926a938f26885c6b3dab002f/pkgs/development/python-modules/torchao/default.nix) |
| Nanobind | 2.13.0 | Evaluate replacing the custom bootstrap. [Package](https://github.com/NixOS/nixpkgs/blob/ffd1e2423caa3b4a926a938f26885c6b3dab002f/pkgs/development/python-modules/nanobind/default.nix) |

The pinned Torch-MLIR and CIRCT builds require different LLVM revisions. Confirm compatible versions before combining SDKs. Most Nix pipeline stages are short invocations of standard upstream tools, and TorchAO already reuses the direct pipeline. These stages are comparatively inexpensive to maintain.

## 6. Verilog-SystemVerilog (137 LOC)

| File | Code LOC | Maintenance load |
|---|---:|---|
| [`float_cast.sv`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/rtl/primitives/float_cast.sv) | 28 | Medium-high. HardFloat format conversion and registered Calyx handshake. |
| [`float_fma.sv`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/rtl/primitives/float_fma.sv) | 29 | Medium-high. HardFloat fused multiply-add with registered Calyx results. |
| [`float_div_sqrt.sv`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/rtl/primitives/float_div_sqrt.sv) | 46 | High. HardFloat multicycle division/square-root handshake and state. |
| [`model_memory.sv`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/rtl/model_memory.sv) | 18 | Medium. Synchronous model memory, initialization and inferred block RAM. |
| [`inline-bit-counts.sv`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/compiler/tests/verilog/inline-bit-counts.sv) | 16 | Low. Simulator regression test. |
| **Total** | **137** | |

The floating-point wrappers already use the upstream Berkeley HardFloat numerical implementation. The local code adapts format conversion, transaction timing and `go`/`done` semantics. The division wrapper is the greatest risk because it manages a multicycle transaction. Ideally, Calyx would provide maintained upstream primitives with the required semantics.

The model-memory implementation is small application-specific RTL. Calyx's existing sequential memory primitives and external-memory interfaces are worth considering if they can satisfy its initialization, host access and synthesis requirements.

## 7. Python (667 LOC)

| Area | Files | Code LOC |
|---|---:|---:|
| Tests and test helpers | 6 | 424 |
| Model import and quantization | 3 | 111 |
| Memory binding | 1 | 56 |
| LOC counting utility | 1 | 76 |
| **Total** | **11** | **667** |

| File | Code LOC | Maintenance assessment |
|---|---:|---|
| [`model/import_torch.py`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/model/import_torch.py) | 40 | Compatibility workarounds for quantization decompositions and buffer freezing. |
| [`model/quantize.py`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/model/quantize.py) | 37 | Model loading, token calibration and XNNPACK PT2E quantization using upstream APIs. |
| [`model/quantize_torchao.py`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/model/quantize_torchao.py) | 34 | TorchAO version-2 INT8 configuration and export compatibility, including integer matrix multiplication decomposition. |
| [`tools/bind_memories.py`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/tools/bind_memories.py) | 56 | Model-specific external-memory binding, initialization image generation and runtime token/logit interface. Depends on fixed memory dimensions and Calyx text output. |
| [`tools/count_lines.py`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/tools/count_lines.py) | 76 | Optional measurement utility at the audited revision. |
| [`tests/test_calyx_arithmetic.py`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/tests/test_calyx_arithmetic.py) | 162 | Numerical and hardware arithmetic regression coverage. |
| [`tests/test_qparams.py`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/tests/test_qparams.py) | 89 | Equivalence of quantization parameter computations and lowerings. |
| [`tests/test_quantize_torchao.py`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/tests/test_quantize_torchao.py) | 81 | TorchAO quantization and export fidelity. |
| [`tests/test_model_memory.py`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/tests/test_model_memory.py) | 44 | Memory initialization, runtime access and synthesis checks. |
| [`tests/test_quantize.py`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/tests/test_quantize.py) | 26 | Direct quantization/export equivalence. |
| [`tests/extract_operation.py`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/tests/extract_operation.py) | 22 | Test helper for extracting and evaluating individual exported operations. |
| **Total** | **667** | |

The largest immediate upstream opportunity in Python is `freeze_buffers()`. The pinned Torch-MLIR importer lifts buffers only in a conditional branch that is bypassed with modern exported programs. The current upstream importer explicitly lifts buffers through `named_buffers()`. PR [#4658](https://github.com/llvm/torch-mlir/pull/4658) addressed buffer lifting, and the subsequent non-persistent-buffer issue [#4744](https://github.com/llvm/torch-mlir/issues/4744) is relevant when choosing a revision. Verify that integer quantized weights and non-persistent model buffers become constants and that only the intended runtime inputs remain.

Current TorchAO provides the version-2 INT8 configuration and maintained PT2E APIs. Investigate the current upstream support for quantization parameter decompositions, `aten._int_mm`, serialization of integer parameters, and quantized tensor-subclass export before removing the associated workarounds. The existing tests compare export results exactly and should be retained for that migration.

Upstream references — [Torch-MLIR FX importer](https://github.com/llvm/torch-mlir/blob/b594cac295e100119e55f83d4e6ced320b256ff9/python/torch_mlir/extras/fx_importer.py), [TorchAO quantization API](https://github.com/pytorch/ao/blob/3e2683f61744f8de603b58414ce5ef837eb593d9/torchao/quantization/quant_api.py), [TorchAO PT2E API](https://github.com/pytorch/ao/blob/3e2683f61744f8de603b58414ce5ef837eb593d9/torchao/quantization/pt2e/quantize_pt2e.py), [PyTorch quantization decompositions](https://github.com/pytorch/pytorch/blob/b42b51a1b38ef2e68d0a444e69f1476b9339e108/torch/ao/quantization/fx/_decomposed.py).

## 8. CMake and Markdown (94 LOC)

The 21 LOC of [`CMakeLists.txt`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/source/toolchain/compiler/passes/calyx/CMakeLists.txt) build and link the two locally maintained compiler executables. Most of this file becomes unnecessary when the functionality can be accessed through standard upstream tools.

The 73 baseline Markdown LOC describe the RTL comparison and its implementation plan. They carry very little maintenance burden.

## 9. Recommended reduction priorities

| Priority | Action | Gross candidate LOC reduction |
|---:|---|---:|
| 1 | Remove the two unused Yosys passes (96), three unused Calyx optional cleanup features (82) and two unused CIRCT metadata features (19). | 197 |
| 2 | Evaluate upstream Calyx `--disable-verify` for the synthesis flow and retire the two disjoint-check patches where possible. | 98 |
| 3 | Upgrade Yosys and Icarus to revisions containing the three confirmed upstream fixes or equivalent optimizations. | 28 |
| 4 | Retire the eight Calyx diagnostic instrumentation patches and `CompilerMemory.rs` if external profiling and measured memory behavior permit. | Up to 202 |
| | **Subtotal** | **525** |
| 5 | Evaluate the Yosys gzip and FSM optimizations against actual use, migrate the toolchain to maintained Nixpkgs packages, and remove Torch-MLIR/TorchAO compatibility workarounds. | Potentially hundreds |
| 6 | Upstream Calyx scalability improvements and CIRCT lowering fixes. | Largest long-term reduction |

The first four items identify approximately 13% of baseline code as potential savings. These estimates count existing files or patches before accounting for replacement glue, modifications to dependent patches or test adjustments. The 22 LOC gzip patch and 17 LOC FSM patch are additional candidates outside the subtotal.

For upstream contribution priority, start with small, isolated correctness fixes (CIRCT row-major memory flattening, dependent dialects, exact floating-point constants and handshake correctness), then generic scalability improvements supported by reduced reproducers. The resource-sharing algorithms, parser and Verilog backend will yield the largest reduction in long-term compiler maintenance.

### Verification when adopting upstream changes

- Run the existing flake checks, including quantization, qparams, memory, Calyx arithmetic, sharing and simulator regression tests.
- Build the direct and TorchAO pipelines through emitted RTL and the selected Xilinx netlist target. Compare numerical behavior, initialized memories and hardware interfaces.
- Measure compiler wall-clock time and peak RSS on the full model to evaluate retirement of scalability patches and allocator reclamation.
- Check generated RTL and synthesized artifacts for required handshake, floating-point, BRAM mapping and control behavior. The documented RTL byte counts and memory allocations alone do not measure numerical equivalence, synthesis area or timing.

## 10. Evidence and limits of the audit

The baseline uses the pinned revisions in [`flake.lock`](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/3e3b2eddb593cccf7f7c9a93a0e363c168268791/flake.lock) and fixed source revisions in the toolchain recipes. The following upstream revisions were inspected during the audit.

| Project | Inspected upstream revision |
|---|---|
| Calyx | [`e1bca4bf6779`](https://github.com/calyxir/calyx/tree/e1bca4bf6779ccc98b5099f9a2284ca3b0bef637) |
| CIRCT | [`1d6ae5f4ca5b`](https://github.com/llvm/circt/tree/1d6ae5f4ca5b00897f57744531df2636a42f5795) |
| Yosys | [`1194de86857d`](https://github.com/YosysHQ/yosys/tree/1194de86857d1cc252109dea6d127008751036b4) |
| Torch-MLIR | [`b594cac295e1`](https://github.com/llvm/torch-mlir/tree/b594cac295e100119e55f83d4e6ced320b256ff9) |
| Icarus Verilog | [`eb2f75a2a2dc`](https://github.com/steveicarus/iverilog/tree/eb2f75a2a2dc3ef110a323b0e32b08f162b05eae) |
| VAST | [`315d17bb9c8d`](https://github.com/vegaluisjose/vast/tree/315d17bb9c8d3d623d83341452b58491c0fe1441) |
| LLVM/MLIR | [`6791ab291456`](https://github.com/llvm/llvm-project/tree/6791ab2914564f600a32bdcb2e2195e772907cc1) |
| PyTorch | [`b42b51a1b38e`](https://github.com/pytorch/pytorch/tree/b42b51a1b38ef2e68d0a444e69f1476b9339e108) |
| TorchAO | [`3e2683f61744`](https://github.com/pytorch/ao/tree/3e2683f61744f8de603b58414ce5ef837eb593d9) |
| Nixpkgs | [`ffd1e2423caa`](https://github.com/NixOS/nixpkgs/tree/ffd1e2423caa3b4a926a938f26885c6b3dab002f) |

### Verified findings

- The original cloc totals and every patch's target project, LOC and build reference.
- Current upstream source implementations for the patched files, except the separately distributed HardFloat archive.
- Merged PRs for the Yosys BRAM parity fix, Yosys mux grouping and Icarus VPI result-buffer fix.
- Current upstream Torch-MLIR buffer-lifting logic versus the installed pinned importer.
- Correct parity mapping in locally installed Yosys 0.71.
- Failure of the inline-bit-counts regression with locally installed Icarus 13.0 and success with patched 12.0.
- The rank-three memory-index reproducer in unpatched CIRCT, the local CIRCT driver and MLIR's flattening pass.
- Presence of Calyx `--disable-verify` and MLIR `--math-expand-ops` in the installed executables.

Full-model builds with proposed patch removals and candidate dependency upgrades remain to be verified. The removal candidates and LOC savings are estimates. This document records the audit of the original compiler patches and build recipes.

## 11. Implementation follow-up

The first reduction changes the selected compiler configuration while retaining the original LLVM, CIRCT, Calyx, and model input pins. It removes unused compiler extensions, replaces synthesized guard-check suppression with Calyx's native option, and uses maintained synthesis tools.

| Area | Baseline code LOC | After reduction | Removed |
|---|---:|---:|---:|
| Patches | 1,742 | 1,182 | 560 |
| Nix | 906 | 878 | 28 |
| Rust | 290 | 236 | 54 |
| Other languages | 1,125 | 1,125 | 0 |
| **Total** | **4,063** | **3,421** | **642** |

Counts exclude the audit document itself. Patch count decreased from 59 to 34.

- Removed Calyx's optional component, simplification and promotion cleanup options and its custom memory profiling infrastructure. Preserved the early liveness retirement and per-type conflict-graph release in `graph-calyx-type-graph-lifetime.patch`, plus the bound-one conflict optimization and cached invoke-port summaries.
- Removed the two bounded verification-expression/synthesis-check patches. The selected synthesis-mode Calyx commands now use upstream `--disable-verify`, with the original verification behavior for ordinary non-synthesis invocations supplied by upstream Calyx.
- Removed the two CIRCT metadata patches whose attributes have no producers in the selected pipeline. The retained patch stack applies to the original source revision.
- Selected unmodified Yosys 0.71 from Nixpkgs `nixos-26.11` at `ddb397fda8b255035d717e1d2b9170f57a8edfc7`, eliminating all nine Yosys patches and the custom packaging wrapper. The independent synthesis input allows these tools to be upgraded separately from the LLVM SDKs.
- Selected Icarus Verilog's upstream revision `5ab23063fe15bae91f8453e5f50a35cb03ea3206` (14.0 development, containing PR #1412). The upstream regression target is now `check-installed`. The local simulator regression remains in the flake checks.

The follow-up leaves the original audit as a historical inventory. Further upstream work includes the remaining Calyx scalability patches and CIRCT correctness and lowering patches.

### Follow-up verification

- Rebuilt both compiler executables from the reduced patch stack and passed the five Calyx resource-sharing tests.
- Built both full RTL outputs and passed all seven flake checks, including four TorchAO quantization tests, eleven arithmetic tests, the model-memory test and the Icarus bit-count regression.
- Ran Icarus's upstream installed regression suite. The Perl VVP suite reported 3,018 passed and zero failed (two unimplemented and three expected failures), the Python suite reported 635 run and zero failed, and the VPI suite reported 76 passed and zero failed.
- Confirmed the CIRCT rank-three flattening reproducer still emits index 23 after the two metadata-patch removals.
- Compared the new TorchAO core with the previous build. All 92 Verilog module bodies match when compared by module name, and all 634 memory images match byte for byte. The wrapper and memory RTL match after normalizing the output paths. The original full-model Yosys validation input is therefore equivalent to the rebuilt TorchAO design, with module ordering, generation timestamp and output paths accounting for textual differences.

| Full RTL output | RTL bytes | Memory instances | Allocated bits |
|---|---:|---:|---:|
| Direct | 42,489,524 | 891 | 1,055,456,064 |
| TorchAO | 36,978,031 | 634 | 878,598,784 |

Both rows reproduce the historical figures in [`rtl-comparison.md`](rtl-comparison.md). The older direct RTL output for the exact audited revision was unavailable for a per-module byte comparison.

Unmodified Yosys 0.71 completed the full TorchAO RTLIL stage, reporting zero structural problems. Its wall time was 5 minutes 10.55 seconds with a peak RSS of 19,587,088 KiB (approximately 18.7 GiB). The approximately 3 GiB temporary RTLIL output was used for the subsequent synthesis validation and removed after loading it to conserve disk space.

The full TorchAO synthesis trial using unmodified Yosys 0.71 subsequently completed preparation and DSP/coarse synthesis with zero structural problems and mapped all 634 memories through `memory_libmap`. The trial was stopped during BRAM technology-template expansion because the thousands of distinct initialized RAM configurations made the remaining run substantially longer than the completed regression and RTL builds. Final Xilinx primitive expansion and JSON netlist emission remain unverified. The small model-memory regression completed its Xilinx synthesis and JSON export successfully.

The final `nix flake check --offline --no-write-lock-file` completed successfully against the working tree, and every remaining patch file has a corresponding Nix build reference.

### Second reduction

- Both variants now share the [Nix pipeline](../pipeline/mlir/default.nix) and [synthesis stages](../pipeline/rtl/synthesis.nix). The 38 package names and seven checks remain available. Excluding Markdown, `cloc --fmt=1 .` dropped from 3,348 to 2,512 lines.
- Calyx now uses upstream parsing, conflict graph lifetimes and cleanup scheduling. The invoke pass scans the callee once per invocation. Both TinyStories builds matched all 188 RTL module bodies and 1,525 memory images from `1efefa59`. Larger designs may need more memory. All seven checks passed, and a small DSP and block RAM design passed through JSON export. Full-model synthesis was not repeated.

- The three CIRCT scalability patches for combinational inlining, unused-group elimination and memory-port lookup now modify the original upstream lowering utilities. Their combined cloc code count decreased from 268 to 62. The driver compiles the corresponding upstream utility and helper sources alongside SCF-to-Calyx, so the existing recursive inliner, group deletion rule and memory-width legalization are reused. Both control-use caches retain conservative handling of unknown symbol uses, and the memory index is populated by the existing memory registration method.
- The [official Torch-MLIR wheel release](https://github.com/llvm/torch-mlir-release/releases/download/dev-wheels/torch_mlir-20260401.769-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl) provides the Python bindings, execution engine and optimizer. The pinned wheel's SHA-256 is `90727daab3268a4dd5acae3a22323d74a045da69c33d8495bc1bff8bc34efede`. Nix's standard Python wheel builder and automatic ELF patching package it. This removes the custom LLVM/MLIR and nanobind builds, plus the two Torch-MLIR build patches. The remaining `mlir-opt` invocations use CIRCT's March SDK. The `graph-torch-mlir-sdk` flake output resolves to that SDK.
- Both complete model variants produce byte-identical loop IR and arithmetic IR with the new wheel and SDK. Their Calyx and Futil files match after normalizing primitive paths. Both qparams tests and all eleven arithmetic tests pass.
- The buffer-freezing workaround remains applicable to the April wheel. Upstream [PR #4658](https://github.com/llvm/torch-mlir/pull/4658) corrected the frozen-buffer import on August 3, 2026. A later compatible wheel could retire that Python workaround.

### 1M numerical correctness and compiler simplification

The [board report](board-fit.md) describes the quantization contract,
observed numerical errors and coverage. The reference is computed before
export. It is independent of the MLIR implementation.

- Use the pinned Calyx compiler, YXI and Cider from one upstream checkout.
  The four local Rust files and the Calyx and VAST compiler patches are gone.
  MLIR's `arith-unsigned-when-equivalent` makes nonnegative index division
  eligible for Calyx's standard unsigned divider sharing. Full-sequence
  profiles use Calyx's `@new_fsm` on repeated loops.
- [The 1M port check](../tests/checks.nix) also runs Calyx with its native
  verification enabled. Yosys SAT proved all 229 assignment checks.
  The largest check has 1,202 guards. Slang expands
  this into a tree of wide adders. Yosys `submod` isolates the logic and
  `wreduce` narrows the counts. The proof then fits within 2 GiB and
  detects a deliberately duplicated guard. This avoids patching Calyx's
  verification backend.
- [CIRCT's parameterized primitive declarations](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/fecf0bb8175c6aa9b1caba6eb784cf0d4068c2cd/source/toolchain/rtl/primitives/float.mlir)
  replace four fixed-width Verilog wrappers and the patch that combined
  multiple external declarations per file. Yosys proved equivalence for
  both FMA widths and both conversion directions, including `done`.
- Removing the CIRCT indexes for comb inlining, group elimination and memory
  ports preserved the Calyx IR, memory JSON and Futil byte for byte on all
  three 1M profiles. The three comparisons took 27 min 33 s on a loaded
  workstation. The full-sequence profiles compile more slowly.
- The pinned CIRCT library builds unmodified with 1,164 passing tests,
  six expected failures and 39 unsupported tests. The driver links its
  Calyx transforms directly. Loading the CF dialect through the MLIR
  registry lets SCF conversion create `cf.br` even if the input has no
  CF operations. This removes a patch to the pass registration.
  In a separate comparison, removing both Calyx verification patches
  from the linked library preserved the IR, memory JSON and Futil byte
  for byte on the 1M board, TorchAO and direct inputs. That experiment
  kept the earlier exporter fixed. The production commands use normal
  MLIR verification.
- Use upstream `circt-translate --export-calyx`. When lowering SCF,
  [preserve floating-point literals as HW constants](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/fecf0bb8175c6aa9b1caba6eb784cf0d4068c2cd/source/toolchain/nix/patches/calyx-exact-float-constants.patch).
  Comparing the previous and current Futil after substituting integer
  literals for the old constant cells verified all 171 uses of 30 literals
  in 1M. Both versions use the same memory images. This removes the
  modified exporter, its executable and a separate C++ constant folder.
- Torch-MLIR's `refback-munge-memref-copy` now runs on the bufferized Linalg
  module. MLIR lowers its identity maps with `convert-linalg-to-loops`.
  This removed the C++ copy expansion and the separate TorchAO reshape
  cleanup. The 26 copies in the board decoder, 501 in the direct model
  and 244 in the full TorchAO model produced the same normalized arithmetic
  as the earlier `linalg.copy` implementation. The pass needs Linalg loaded.
  Running it later, after lowering all Linalg ops, crashed the pinned tool
  on a single `memref.copy`.
- Upstream MLIR's `flatten-memref` computes row-major addresses but retains
  ranked parameters and `memref.reinterpret_cast`. CIRCT rejects those
  casts. Its own unpatched flattener computes offset 59 for element
  `[1,2,3]` of a `[2,3,4]` buffer. The remaining
  [row-major correction](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/fecf0bb8175c6aa9b1caba6eb784cf0d4068c2cd/source/toolchain/nix/patches/graph-memref-row-major-flatten.patch)
  yields 23. The 1M numerical check includes the resulting addresses.
- The [Torch passes](../custom_toolchain/torch-mlir/passes) implement
  reduction order, SLEEF arithmetic and FP32 batch matrix contraction.
  The [application caller](https://github.com/RCoeurjoly/clean-LLM2FPGA/blob/fecf0bb8175c6aa9b1caba6eb784cf0d4068c2cd/source/board/step.mlir) defines the schedule
  and parameter packing. Every export uses the same math passes. Each
  checkpoint's replay runs the flat memory accesses passed to Calyx.

#### Why some changes to the compiler remain

| Experiment on the pinned tools | Result |
| --- | --- |
| Run CIRCT's SCF-to-Calyx directly on the FMA, FP32 extension and FP64 truncation fixtures | CIRCT cannot lower these operations. The driver uses parameterized HardFloat primitives and rejects unsupported rounding modes. |
| Pass floating-point literals directly to the stock Calyx emitter | The decimal output rounded the GELU coefficient to `0.797885`. YXI rejected the emitted `-inf` literal. Passing HW constants instead preserves the bits. |
| Lower scalar FP32 and FP64 `math.absf`, `math.copysign`, `arith.negf` and `math.roundeven` directly | CIRCT emitted an invalid cross-region assignment for absolute value and rejected the remaining operations. |
| Run MLIR `arith-expand` on minimum and maximum before the signed-zero handling | Icarus returned positive zero for `min(-0, +0)` and negative zero for `max(+0, -0)`. |
| Use MLIR `math-expand-ops` for ties-to-even rounding | FP32 passed the sample. FP64 still contained `math.round`, which the Calyx lowering rejects. |
| Remove the zero driving `write_data` on reads | Calyx rejected all 181 affected board reads under the sequential memory's `@write_together` contract. |
| Restore unconditional integer/float result register writes | For `exp(-0.5)`, Icarus returned `0x3f9b4598` instead of `0x3f1b4598`. Waiting for `done` fixed this and the tanh regression. |
| Use the unmodified HardFloat 1 divider | Icarus rejected a duplicate `sqrtOpOut` declaration. After Yosys lowering, reciprocal square root of zero gave unknown bits instead of positive infinity. |

#### Measuring the review size

The [project's command](plan/ideas.org) with cloc 2.08 counted **4,377**
lines on December 22, including 34 in the plan and 20 in the SLEEF license.
The same options counted 4,953 at `f47e80ab` before the plan notes and
4,986 at `c78cd5ce` with the original notes. Both revisions had the same
compiler and tests. The old Python counter also measured line widths and raw
text. No build or test used its JSON.

```sh
nix develop
cloc --fmt=1 --vcs=git --exclude-lang=Markdown
cloc --fmt=1 --git f47e80ab --exclude-lang=Markdown
```

The default count misses **615 lines of MLIR** and ten of XDC. For the
review below, exclude prose and use the C++ and Tcl/Tk comment rules to
count those files. The C++ row in this command includes MLIR. Use
`--by-file` for the individual sources.

```sh
cloc --fmt=1 --exclude-dir=plan,docs,maintainability --exclude-lang=Markdown,Text \
  --force-lang=C++,mlir --force-lang=Tcl/Tk,xdc --git f47e80ab
cloc --fmt=1 --exclude-dir=plan,docs,maintainability --exclude-lang=Markdown,Text \
  --force-lang=C++,mlir --force-lang=Tcl/Tk,xdc --vcs=git
git diff --stat f47e80ab
```

The comparison uses the tree before the 1M work. To separate C++ and
MLIR, repeat without the two `--force-lang` arguments, then with
`--include-ext=mlir --force-lang=C++,mlir`. Add `tests` to
`--exclude-dir` to reproduce the last row. The total includes tests and
all six patches. The patch row uses cloc's diff rules.

| Code lines | `f47e80ab` | With the 1M changes | Change |
| --- | ---: | ---: | ---: |
| Python in model and tools | 1,092 | 819 | −273 |
| Python in tests | 855 | 1,208 | +353 |
| Nix | 1,328 | 1,503 | +175 |
| MLIR, including test inputs | 88 | 615 | +527 |
| SystemVerilog | 380 | 389 | +9 |
| C++ | 259 | 217 | −42 |
| Rust | 302 | 0 | −302 |
| Patches | 684 | 146 | −538 |
| CMake | 53 | 41 | −12 |
| XDC | 10 | 10 | 0 |
| **Total** | **5,051** | **4,948** | **−103** |
| **Outside `tests/`** | **4,096** | **3,625** | **−471** |
