{
  description = "PyTorch-to-RTL compiler and TinyStories XC7K480T examples";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/master";
    # Keep PyTorch 2.9 and Transformers 4 together for the exported decoder.
    nixpkgs-llvm21.url = "github:NixOS/nixpkgs/nixos-unstable";
    nixpkgs-circt.url = "github:NixOS/nixpkgs/master";
    gpt2-tokenizer = {
      url = "file+https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json";
      flake = false;
    };
    torch-mlir-wheel = {
      url = "file+https://github.com/llvm/torch-mlir-release/releases/download/dev-wheels/torch_mlir-20260401.769-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      flake = false;
    };
    # Synthesis tools and the Hugging Face fetcher use a newer release than the LLVM SDKs.
    nixpkgs-synthesis.url = "github:NixOS/nixpkgs/nixos-26.11";
    flake-utils.url = "github:numtide/flake-utils";
    openxc7 = {
      url = "github:openXC7/toolchain-nix";
      inputs.flake-utils.follows = "flake-utils";
    };
    # The packaging flake selects the matching CIRCT and LLVM sources.
    circt-nix = {
      url = "git+https://github.com/dtzSiFive/circt-nix?ref=main";
      inputs.nixpkgs.follows = "nixpkgs-circt";
    };
  };

  outputs =
    inputs@{ flake-utils, ... }:
    flake-utils.lib.eachSystem [ "x86_64-linux" ] (
      system:
      let
        pkgs = import inputs.nixpkgs { inherit system; };
        pkgsLlvm21 = import inputs.nixpkgs-llvm21 {
          inherit system;
          # TODO(roland): why do we need to allow Unfree? does that conflict with NLnet guidelines?
          config.allowUnfreePredicate = pkg: pkgs.lib.getName pkg == "torch";
        };
        snapshots = import ./pipeline/pytorch/tinystories.nix {
          pkgs = inputs.nixpkgs-synthesis.legacyPackages.${system};
        };
        synthesisPkgs = import inputs.nixpkgs-synthesis { inherit system; };
        circtPackages = inputs.circt-nix.packages.${system};
        hardfloat = pkgs.callPackage ./custom_toolchain/hardfloat { };
        calyx = pkgs.callPackage ./custom_toolchain/calyx { inherit hardfloat; };
        tools = {
          inherit (pkgs) openocd;
          graph-torch-mlir = pkgsLlvm21.callPackage ./custom_toolchain/torch-mlir {
            wheel = inputs.torch-mlir-wheel;
            python = pkgsLlvm21.python311;
          };
          graph-torch-mlir-sdk = circtPackages.mlir;
          graph-circt = circtPackages.circt.override { enableSlang = false; };
          graph-calyx-opt =
            inputs.nixpkgs-circt.legacyPackages.${system}.callPackage ./custom_toolchain/calyx/passes.nix
              {
                inherit (circtPackages) mlir libllvm;
              };
          inherit calyx hardfloat;
          graph-calyx-backend = calyx;
          graph-yosys = synthesisPkgs.yosys;
          graph-four-state-verifier = synthesisPkgs.iverilog;
        };
        compileWith =
          {
            # TODO(roland): what does compact mean in this context?
            compact ? true,
          }:
          file:
          (import ./pipeline/mlir {
            inherit tools compact;
            pkgs = pkgsLlvm21;
            kernels.model = { inherit file; };
          }).stages;
        compile = compileWith { };
        model-snapshot = snapshots."1M";
        pipeline =
          profile: snapshot:
          import ./pipeline {
            inherit
              tools
              profile
              snapshot
              ;
            pkgs = pkgsLlvm21;
          };
        direct = pipeline "direct" model-snapshot;
        torchao = pipeline "torchao" model-snapshot;
        target = rec {
          family = "kintex7";
          die = "xc7k480t";
          device = "${die}ffg1156";
          part = "${device}-2";
        };
        openxc7 = import ./custom_toolchain/openxc7 {
          inherit target;
          pkgs = inputs.openxc7.inputs.nixpkgs.legacyPackages.${system};
          tools = inputs.openxc7.packages.${system};
        };
        tokenizer = inputs.gpt2-tokenizer;
        boards = builtins.mapAttrs (
          _: snapshot:
          let
            compiler = pipeline "board" snapshot;
            implementation = import ./pipeline/rtl/board.nix {
              inherit pkgs openxc7 target;
              inherit (compiler.stages) netlist;
            };
            checks = import ./tests/checks.nix (
              compiler
              // {
                inherit tools snapshot;
                inherit (pkgs) jq;
                pkgs = pkgsLlvm21;
              }
            );
          in
          {
            inherit checks;
            stages =
              compiler.stages
              // implementation
              // {
                check = checks.board;
                inherit (checks) numerics exact;
                verified = import ./tests/bitstream.nix {
                  inherit
                    pkgs
                    openxc7
                    target
                    checks
                    ;
                  inherit (compiler.stages) rtl netlist;
                  inherit (implementation) fit bitstream;
                };
              };
          }
        ) snapshots;
        stagePackages =
          prefix: stages:
          pkgs.lib.mapAttrs' (name: value: pkgs.lib.nameValuePair "${prefix}-${name}" value) stages;
      in
      {
        lib = { inherit compile; };
        formatter = import ./tests/formatter.nix { inherit pkgs; };
        devShells.default = pkgs.mkShellNoCC {
          packages = [
            pkgs.cloc
            pkgs.deadnix
            synthesisPkgs.python314Packages.vulture
          ];
        };
        packages =
          tools
          // openxc7
          // pkgs.lib.mapAttrs' (
            size: value: pkgs.lib.nameValuePair "tinystories-${size}-snapshot" value
          ) snapshots
          // stagePackages "direct" direct.stages
          // stagePackages "torchao" torchao.stages
          // stagePackages "board" boards."1M".stages
          // pkgs.lib.concatMapAttrs (
            size: board: stagePackages "tinystories-${size}-board" board.stages
          ) boards
          # boards? we have only one board target.
          // {
            inherit model-snapshot;
            default = boards."1M".stages.bitstream;
            tinystories-board-memory = pkgs.linkFarm "tinystories-board-memory" (
              pkgs.lib.mapAttrsToList (size: board: {
                name = "${size}.json";
                path = board.stages.memory;
              }) boards
            );
            inherit (pkgs) openfpgaloader;
            board-ports = boards."1M".checks.ports;
            board-sweep = boards."1M".checks.exact.overrideAttrs {
              name = "tinystories-1m-board-sweep";
              BOARD_SWEEP = boards."1M".checks.finite;
            };
            board-reference = boards."1M".checks.reference;
            board-verify = boards."1M".checks.verify;
            board-infer = pkgs.writeShellScriptBin "board-infer" ''
              export BOARD_TOKENIZER=${tokenizer} BOARD_OPENOCD=${tools.openocd}/bin/openocd
              exec ${
                pkgsLlvm21.python311.withPackages (ps: [ ps.tokenizers ])
              }/bin/python ${./tests/infer.py} "$@"
            '';
          };
        checks = {
          # The prompt at positions 17 and 28 exposed earlier rounding errors.
          board-history = pkgs.runCommand "tinystories-1m-history" { } ''
            ${pkgs.jq}/bin/jq -e '.once.tied | [.[17], .[28]] == [287, 2497]' \
              ${boards."1M".checks.reference} > "$out"
          '';
          inherit (boards."1M".checks)
            board
            board-host
            frames
            calyx-arithmetic
            ;
          board-exact = boards."1M".checks.exact;
          board-ports = boards."1M".checks.ports;
        }
        // pkgs.lib.mapAttrs' (
          size: board: pkgs.lib.nameValuePair "board-numerics-${size}" board.checks.numerics
        ) boards;
      }
    );
}
