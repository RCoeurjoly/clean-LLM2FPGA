{
  rustPlatform,
  makeWrapper,
  calyxSrc,
  hardfloat,
}:

rustPlatform.buildRustPackage {
  pname = "calyx";
  version = "0.7.1";
  src = calyxSrc;
  nativeBuildInputs = [ makeWrapper ];
  cargoBuildFlags = [
    "-p"
    "calyx"
    "-p"
    "yxi"
    "-p"
    "cider-data-converter"
  ];
  cargoLock = {
    lockFile = "${calyxSrc}/Cargo.lock";
    outputHashes = {
      "dap-0.4.1-alpha1" = "sha256-oJHeY9Hm8DMC1T9flRyjf6EmBcJc3tuvcPlZXtHTGqs=";
    };
  };

  CALYX_PRIMITIVES_DIR = "${placeholder "out"}/share/calyx";

  doCheck = false;

  postInstall = ''
    mkdir -p "$out/share/calyx"
    cp -r primitives "$out/share/calyx/"
    mkdir -p "$out/share/calyx/primitives/float/HardFloat-1"
    cp -r ${hardfloat}/. \
      "$out/share/calyx/primitives/float/HardFloat-1/"
    wrapProgram "$out/bin/calyx" \
      --set CALYX_PRIMITIVES_DIR "$out/share/calyx"
    test -x "$out/bin/calyx"
    test -f "$out/share/calyx/primitives/float/addFN.futil"
    test -f "$out/share/calyx/primitives/float/fpToInt.futil"
    test -f "$out/share/calyx/primitives/float/HardFloat-1/source/HardFloat_consts.vi"
  '';
}
