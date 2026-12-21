{
  inputs,
  system,
  pkgs,
  pkgsLlvm21,
  snapshots,
}:
let
  synthesisPkgs = import inputs.nixpkgs-synthesis { inherit system; };
  recipes = ../source/toolchain/nix;
  circtPackages = inputs.graph-circt-nix.packages.${system};
  circt = (circtPackages.circt.override { enableSlang = false; }).overrideAttrs (old: {
    patches = (old.patches or [ ]) ++ [
      ../source/toolchain/nix/patches/graph-calyx-control-symbol-verification.patch
      ../source/toolchain/nix/patches/graph-calyx-group-use-verification.patch
    ];
  });
  hardfloat = pkgsLlvm21.callPackage (recipes + /hardfloat.nix) { };
  calyx = pkgsLlvm21.callPackage (recipes + /calyx.nix) {
    calyxSrc = inputs.calyx-src;
    inherit hardfloat;
  };
  calyxDriver = pkgs.callPackage (recipes + /graph-calyx-passes.nix) {
    inherit circt;
    circtSource = circt.src;
    inherit (circtPackages) mlir libllvm;
  };
  snapshot = snapshots."1M";
in
{
  graph-torch-mlir = pkgsLlvm21.callPackage (recipes + /graph-torch-mlir.nix) {
    python = pkgsLlvm21.python311;
  };
  graph-torch-mlir-sdk = circtPackages.mlir;
  graph-circt = circt;
  graph-calyx-opt = calyxDriver;
  graph-calyx-backend = pkgsLlvm21.callPackage (recipes + /graph-calyx-backend.nix) {
    inherit calyx;
  };
  graph-yosys = synthesisPkgs.yosys;
  graph-four-state-verifier = synthesisPkgs.callPackage (
    recipes + /graph-four-state-verifier.nix
  ) { };
  model-snapshot = pkgs.runCommand "graph-core-model-snapshot" { } ''
    mkdir -p "$out"
    cp ${snapshot}/config.json "$out/config.json"
    cp ${snapshot}/pytorch_model.bin "$out/pytorch_model.bin"
  '';
}
