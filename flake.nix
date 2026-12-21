{
  description = "TinyStories-1M quantized PyTorch-to-Xilinx-netlist build";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/master";
    nixpkgs-llvm21.url = "github:NixOS/nixpkgs/nixos-unstable";
    # Synthesis tools can track a newer release independently of the LLVM SDKs.
    nixpkgs-synthesis.url = "github:NixOS/nixpkgs/nixos-26.11";
    flake-utils.url = "github:numtide/flake-utils";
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
        tools = import ./nix/selected-toolchain.nix {
          inherit
            inputs
            system
            pkgs
            pkgsLlvm21
            ;
        };
        pipeline =
          torchao:
          import ./nix/pipeline.nix {
            inherit inputs tools torchao;
            pkgs = pkgsLlvm21;
          };
        direct = pipeline false;
        torchao = pipeline true;
        stagePackages =
          prefix: pipeline:
          pkgs.lib.mapAttrs' (name: value: pkgs.lib.nameValuePair "${prefix}-${name}" value) pipeline.stages;
      in
      {
        formatter = import ./nix/formatter.nix {
          inherit pkgs;
          inherit (pkgsLlvm21) rustfmt;
        };
        devShells.default = pkgs.mkShellNoCC {
          packages = [ pkgs.cloc ];
        };
        packages =
          tools
          // stagePackages "direct" direct
          // stagePackages "torchao" torchao
          // {
            default = direct.stages.netlist;
            rtl-comparison = import ./nix/rtl-comparison.nix {
              inherit pkgs;
              baseline = direct.stages.rtl;
              candidate = torchao.stages.rtl;
            };
          };
        checks = {
          direct-quantization = direct.checks.quantization;
          torchao-quantization = torchao.checks.quantization;
          inherit (direct.checks) qparams model-memory calyx-arithmetic;
          calyx-sharing = tools.graph-calyx-backend.tests;
          simulator = tools.graph-four-state-verifier.tests;
        };
      }
    );
}
