{
  description = "TinyStories quantized PyTorch-to-Xilinx netlists and XC7K480T bitstreams";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/master";
    nixpkgs-llvm21.url = "github:NixOS/nixpkgs/nixos-unstable";
    # Synthesis tools can track a newer release independently of the LLVM SDKs.
    nixpkgs-synthesis.url = "github:NixOS/nixpkgs/nixos-26.11";
    flake-utils.url = "github:numtide/flake-utils";
    openxc7 = {
      url = "github:RCoeurjoly/toolchain-nix/aebe5a3cf24ddd84818fb9a96daa96b8b76c796b";
      inputs.flake-utils.follows = "flake-utils";
    };
    # Just the Kintex router fixes from the last board toolchain.
    kintex-patches = {
      url = "github:RCoeurjoly/clean-LLM2FPGA/01194deda5e2fe6b4c3a05038531bff6900c6bac";
      flake = false;
    };
    # The packaging flake selects the matching CIRCT and LLVM sources.
    graph-circt-nix = {
      url = "git+https://github.com/dtzSiFive/circt-nix?ref=main";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    calyx-src = {
      url = "github:calyxir/calyx";
      flake = false;
    };
    kev-gpt-src = {
      url = "github:RCoeurjoly/kev-gpt";
      flake = false;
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
          config.allowUnfreePredicate = pkg: pkgs.lib.getName pkg == "torch";
        };
        snapshots = import ./nix/tinystories.nix { inherit pkgs; };
        tools = import ./nix/selected-toolchain.nix {
          inherit
            inputs
            system
            pkgs
            pkgsLlvm21
            ;
          snapshot = snapshots."1M";
        };
        pipeline =
          profile: snapshot:
          import ./nix/pipeline.nix {
            inherit
              inputs
              tools
              profile
              snapshot
              ;
            inherit (pkgs) jq;
            pkgs = pkgsLlvm21;
          };
        direct = pipeline "direct" tools.model-snapshot;
        torchao = pipeline "torchao" tools.model-snapshot;
        openxc7 = import ./nix/openxc7.nix { inherit inputs pkgs system; };
        tokenizer = "${inputs.kev-gpt-src}/model_packages/tinystories-1m/tokenizer.json";
        boards = builtins.mapAttrs (
          size: snapshot:
          let
            compiler = pipeline "board" snapshot;
            implementation = import ./nix/board.nix {
              inherit pkgs tools openxc7;
              inherit (compiler.stages) rtl;
              validation = if size == "1M" then compiler.checks else null;
            };
          in
          {
            inherit (compiler) checks;
            stages = compiler.stages // implementation // { check = compiler.checks.board; };
          }
        ) (snapshots // { "1M" = tools.model-snapshot; });
        stagePackages =
          prefix: stages:
          pkgs.lib.mapAttrs' (name: value: pkgs.lib.nameValuePair "${prefix}-${name}" value) stages;
      in
      {
        formatter = import ./nix/formatter.nix { inherit pkgs; };
        devShells.default = pkgs.mkShellNoCC {
          packages = [ pkgs.cloc ];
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
          // {
            default = direct.stages.netlist;
            tinystories-board-memory = pkgs.linkFarm "tinystories-board-memory" (
              pkgs.lib.mapAttrsToList (size: board: {
                name = "${size}.json";
                path = board.stages.memory;
              }) boards
            );
            inherit (pkgs) openfpgaloader openocd;
            board-exact = boards."1M".checks.exact;
            board-ports = boards."1M".checks.ports;
            board-sweep = boards."1M".checks.exact.overrideAttrs {
              name = "tinystories-1m-board-sweep";
              BOARD_SWEEP = boards."1M".checks.finite;
            };
            board-reference = boards."1M".checks.reference;
            board-verify = boards."1M".checks.verify;
            board-infer = pkgs.writeShellScriptBin "board-infer" ''
              export BOARD_TOKENIZER=${tokenizer}
              exec ${
                pkgsLlvm21.python311.withPackages (ps: [ ps.tokenizers ])
              }/bin/python ${./tools/infer.py} "$@"
            '';
            rtl-comparison = import ./nix/rtl-comparison.nix {
              inherit pkgs;
              baseline = direct.stages.rtl;
              candidate = torchao.stages.rtl;
            };
          };
        checks = {
          direct-quantization = direct.checks.quantization;
          torchao-quantization = torchao.checks.quantization;
          inherit (boards."1M".checks) board frames calyx-arithmetic;
          board-exact = boards."1M".checks.exact;
          board-ports = boards."1M".checks.ports;
          board-infer = boards."1M".checks.infer tokenizer;
          inherit (direct.checks) qparams model-memory;
          simulator = tools.graph-four-state-verifier.tests;
        };
      }
    );
}
