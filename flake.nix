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

  outputs = inputs@{ flake-utils, ... }:
    flake-utils.lib.eachSystem [ "x86_64-linux" ] (system:
      let
        pkgs = import inputs.nixpkgs { inherit system; };
        tools = import ./nix/selected-toolchain.nix { inherit inputs system; };
        direct = import ./nix/direct { inherit inputs system tools; };
        torchao = import ./nix/torchao { inherit inputs system tools; };
      in {
        devShells.default = pkgs.mkShellNoCC {
          packages = [ pkgs.cloc ];
        };
        packages = tools // {
          default = direct.stages.netlist;
          direct-quantized = direct.stages.quantized;
          direct-torch-ir = direct.stages.torch-ir;
          direct-linalg = direct.stages.linalg;
          direct-loops = direct.stages.loops;
          direct-arithmetic = direct.stages.arithmetic;
          direct-calyx = direct.stages.calyx;
          direct-futil = direct.stages.futil;
          direct-core-rtl = direct.stages.core-rtl;
          direct-rtl = direct.stages.rtl;
          direct-rtlil = direct.stages.rtlil;
          direct-prepared = direct.stages.prepared;
          direct-dsp = direct.stages.dsp;
          direct-ram = direct.stages.ram;
          direct-netlist = direct.stages.netlist;
          torchao-quantized = torchao.stages.quantized;
          torchao-torch-ir = torchao.stages.torch-ir;
          torchao-linalg = torchao.stages.linalg;
          torchao-loops = torchao.stages.loops;
          torchao-arithmetic = torchao.stages.arithmetic;
          torchao-calyx = torchao.stages.calyx;
          torchao-futil = torchao.stages.futil;
          torchao-core-rtl = torchao.stages.core-rtl;
          torchao-rtl = torchao.stages.rtl;
          torchao-rtlil = torchao.stages.rtlil;
          torchao-prepared = torchao.stages.prepared;
          torchao-dsp = torchao.stages.dsp;
          torchao-ram = torchao.stages.ram;
          torchao-netlist = torchao.stages.netlist;
          rtl-comparison = import ./nix/rtl-comparison.nix {
            inherit inputs system;
            baseline = direct.stages.rtl;
            candidate = torchao.stages.rtl;
          };
        };
        checks.direct-quantization = direct.check;
        checks.torchao-quantization = torchao.check;
        checks.qparams = direct.qparamsCheck;
        checks.model-memory = direct.memoryCheck;
        checks.calyx-arithmetic = direct.arithmeticCheck;
        checks.calyx-sharing = tools.graph-calyx-backend.tests;
        checks.simulator = tools.graph-four-state-verifier.tests;
      });
}
