{
  inputs,
  pkgs,
  system,
}:
let
  xc7 = inputs.openxc7.packages.${system};
  # Generate the chip database with the original exporter. Route with the
  # matching backports including the RAMB36 width fix.
  url = "https://github.com/RCoeurjoly/nextpnr-xilinx";
  rev = "32e8b798520d90e1130afe95908f04cf52125cf6";
  hash = "sha256-qKIxVFH1okPM1w2WFR0xgDisjRSw65qHGQpQa5eakgA=";
  exporter = xc7.nextpnr-xilinx.overrideAttrs (_: {
    src =
      (builtins.fetchTree {
        type = "git";
        inherit url rev;
        submodules = true;
        narHash = hash;
      }).outPath;
    patches = [ ];
  });
  patch =
    name:
    builtins.path {
      inherit name;
      path = inputs.kintex-patches + "/source/toolchain/patches/nextpnr-xilinx/${name}";
    };
in
{
  openxc7-prjxray = import ./prjxray.nix { inherit pkgs; };
  openxc7-chipdb = xc7.nextpnr-xilinx-chipdb.kintex7.override {
    chipdbFootprints = [ "xc7k480tffg1156" ];
    nextpnr-xilinx = exporter;
  };
  openxc7-nextpnr = xc7.nextpnr-xilinx.overrideAttrs (_: {
    pname = "nextpnr-xilinx-kintex-bram-mode-fix";
    src = pkgs.fetchgit {
      name = "source";
      inherit url rev hash;
      fetchSubmodules = true;
    };
    patches = map patch [
      "0038-allow-kintex-heap-geometry-diagnostic-overrides.patch"
      "0040-import-emitted-wire-to-wire-pip-names.patch"
      "0041-preserve-unique-pip-identity-in-checkpoints.patch"
      "0042-normalize-evidenced-legacy-slice-clock-selectors.patch"
      "0043-recover-canonical-int-pip-aliases-from-original-fasm.patch"
      "0044-ignore-functionally-unused-postroute-lut-input-arcs.patch"
      "0045-emit-ramb36-odd-width-mode-features.patch"
    ];
    postPatch = ''
      substituteInPlace common/placer1.cc \
        --replace-fail 'timing_analysis(ctx);' \
        'timing_analysis(ctx, true, true, true, false);'
    '';
  });
}
