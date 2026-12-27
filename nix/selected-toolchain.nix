{
  inputs,
  system,
  pkgs,
  pkgsLlvm21,
}:
let
  synthesisPkgs = import inputs.nixpkgs-synthesis { inherit system; };
  recipes = ../source/toolchain/nix;
  circtPackages = inputs.circt-nix.packages.${system};
  circt = circtPackages.circt.override { enableSlang = false; };
  calyx = pkgs.callPackage (recipes + /calyx.nix) { };
  calyxDriver = pkgs.callPackage (recipes + /graph-calyx-passes.nix) {
    inherit circt;
    circtSource = circt.src;
    inherit (circtPackages) mlir libllvm;
  };
in
{
  graph-torch-mlir = pkgsLlvm21.callPackage (recipes + /graph-torch-mlir.nix) {
    python = pkgsLlvm21.python311;
  };
  graph-torch-mlir-sdk = circtPackages.mlir;
  graph-circt = circt;
  graph-calyx-opt = calyxDriver;
  inherit calyx;
  graph-calyx-backend = calyx;
  graph-yosys = synthesisPkgs.yosys;
  graph-four-state-verifier = synthesisPkgs.callPackage (
    recipes + /graph-four-state-verifier.nix
  ) { };
}
