{
  description = "PyTorch-to-RTL compiler and TinyStories XC7K480T examples";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/master";
    nixpkgs-llvm21.url = "github:NixOS/nixpkgs/nixos-unstable";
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
      inputs.nixpkgs.follows = "nixpkgs";
    };
    calyx-src = {
      url = "github:calyxir/calyx";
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
          # TODO(roland): why do we need to allow Unfree? does that conflict with NLnet guidelines?
          config.allowUnfreePredicate = pkg: pkgs.lib.getName pkg == "torch";
        };
        snapshots = import ./nix/tinystories.nix {
          pkgs = inputs.nixpkgs-synthesis.legacyPackages.${system};
        };
        tools = import ./nix/selected-toolchain.nix {
          inherit
            inputs
            system
            pkgs
            pkgsLlvm21
            ;
        };
        compileWith =
          {
            # TODO(roland): what does compact mean in this context?
            compact ? true,
          }:
          file:
          (import ./nix/pipeline.nix {
            inherit tools compact;
            pkgs = pkgsLlvm21;
            kernels.model = { inherit file; };
          }).stages;
        compile = compileWith { };
        model-snapshot = snapshots."1M";
        pipeline =
          profile: snapshot:
          import ./nix/tinystories-pipeline.nix {
            inherit
              inputs
              tools
              profile
              snapshot
              ;
            inherit (pkgs) jq;
            pkgs = pkgsLlvm21;
          };
        direct = pipeline "direct" model-snapshot;
        torchao = pipeline "torchao" model-snapshot;
        openxc7 = {
          openxc7-nextpnr = inputs.openxc7.packages.${system}.nextpnr;
          # TODO(roland): I would like to be able to only build my target FPGA device, and not the whole kintex7 family.
          # something like: openxc7-chipdb = inputs.openxc7.packages.${system}.nextpnr-xilinx-chipdb.kintex7.xc7k480tffg1156-2;
          openxc7-chipdb = inputs.openxc7.packages.${system}.nextpnr-xilinx-chipdb.kintex7;
          openxc7-prjxray = import ./nix/prjxray.nix { inherit pkgs; };
        };
        # TODO(roland): see above, we should reconsider another route to get the tokenizer
        tokenizer = "${inputs.kev-gpt-src}/model_packages/tinystories-1m/tokenizer.json";
        boards = builtins.mapAttrs (
          _: snapshot:
          let
            compiler = pipeline "board" snapshot;
            implementation = import ./nix/board.nix {
              inherit pkgs tools openxc7;
              inherit (compiler.stages) rtl;
              validation = compiler.checks;
            };
          in
          {
            inherit (compiler) checks;
            stages =
              compiler.stages
              // implementation
              // {
                check = compiler.checks.board;
                inherit (compiler.checks) numerics exact;
              };
          }
        ) snapshots;
        stagePackages =
          prefix: stages:
          pkgs.lib.mapAttrs' (name: value: pkgs.lib.nameValuePair "${prefix}-${name}" value) stages;
      in
      {
        lib = { inherit compile; };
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
            # boards? we have only one board target.
          // {
            inherit model-snapshot;
            default = direct.stages.netlist;
            tinystories-board-memory = pkgs.linkFarm "tinystories-board-memory" (
              pkgs.lib.mapAttrsToList (size: board: {
                name = "${size}.json";
                path = board.stages.memory;
              }) boards
            );
            inherit (pkgs) openfpgaloader openocd;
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
          pipeline-axes = direct.checks.pipeline compile "axes";
          pipeline-rows = direct.checks.pipeline compile "rows";
          pipeline-rows-unfused = direct.checks.pipeline (compileWith { compact = false; }) "rows";
          pipeline-batched = direct.checks.pipeline compile "batched";
          pipeline-matmul = direct.checks.pipeline compile "matmul";
          # Keep the independent golden predictions for the historical 1M failures.
          # TODO(roland): i dont understand what this jq command do
          board-history = pkgs.runCommand "tinystories-1m-history" { } ''
            ${pkgs.jq}/bin/jq -e '.once.tied | [.[17], .[28]] == [287, 2497]' \
              ${boards."1M".checks.reference} > "$out"
          '';
          direct-quantization = direct.checks.quantization;
          torchao-quantization = torchao.checks.quantization;
          inherit (boards."1M".checks) board frames calyx-arithmetic;
          board-exact = boards."1M".checks.exact;
          board-ports = boards."1M".checks.ports;
          board-infer = boards."1M".checks.infer tokenizer;
          inherit (direct.checks) qparams model-memory;
          simulator = tools.graph-four-state-verifier.tests;
        }
        // pkgs.lib.mapAttrs' (
          size: board: pkgs.lib.nameValuePair "board-numerics-${size}" board.checks.numerics
        ) boards;
      }
    );
}
