{
  inputs,
  system,
  pkgs,
  pkgsLlvm21,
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
  fetchModelFile =
    file: hash:
    pkgs.fetchurl {
      url = "https://huggingface.co/roneneldan/TinyStories-1M/resolve/ac533fb8b4f69c71894bf96badfe11e6294d9fcf/${file}";
      inherit hash;
    };
  snapshot = pkgs.linkFarm "tinystories-1m-hf-snapshot" [
    {
      name = "config.json";
      path = fetchModelFile "config.json" "sha256-/3TDDV67WrHaDy6kea33GXxQS0K1UiqFjDNKuR7UlYw=";
    }
    {
      name = "pytorch_model.bin";
      path = fetchModelFile "pytorch_model.bin" "sha256-B/lgnqiCuBY/87I9QOK4LLcV1AljG+sVyEsWTzh32uc=";
    }
  ];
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
