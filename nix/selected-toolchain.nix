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
  hardfloat = pkgs.callPackage (recipes + /hardfloat.nix) { };
  calyx = pkgs.calyx.overrideAttrs (old: {
    nativeBuildInputs = old.nativeBuildInputs ++ [ pkgs.makeWrapper ];
    postInstall = (old.postInstall or "") + ''
      # Calyx's installer omits float constants and integer conversions.
      cp --parents primitives/float.futil primitives/float/{fpToInt,intToFp}.{futil,sv} \
        "$CALYX_PRIMITIVES_DIR/"
      ln -s ${hardfloat} "$CALYX_PRIMITIVES_DIR/primitives/float/HardFloat-1"

      # The Verilog backend looks up HardFloat at runtime.
      wrapProgram "$out/bin/calyx" \
        --set-default CALYX_PRIMITIVES_DIR "$CALYX_PRIMITIVES_DIR"
    '';

    doInstallCheck = true;
    postInstallCheck = (old.postInstallCheck or "") + ''
      for example in tests/correctness/hardfloat/*.futil; do
        env -u CALYX_PRIMITIVES_DIR "$out/bin/calyx" "$example" -p external --synthesis -b verilog > /dev/null
      done
    '';
  });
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
  inherit calyx hardfloat;
  graph-calyx-backend = calyx;
  graph-yosys = synthesisPkgs.yosys;
  graph-four-state-verifier = synthesisPkgs.callPackage (
    recipes + /graph-four-state-verifier.nix
  ) { };
}
