{
  pkgs,
  openxc7,
  target,
  netlist,
}:
let
  inherit (target) device part;
  nextpnr = openxc7.openxc7-nextpnr;
  prjxray = openxc7.openxc7-prjxray;
  chipdb = "${openxc7.openxc7-chipdb}/${device}.bin";
  db = "${nextpnr}/share/nextpnr/external/prjxray-db/${target.family}";
  pnr = ''
    OMP_NUM_THREADS=1 ${nextpnr}/bin/nextpnr-himbaechel \
      --device ${part} --chipdb ${chipdb} --json model.json \
      --freq 10 --seed 15 --no-tmdriv'';
  pack = ''
    gzip -dc ${netlist}/model.json.gz > model.json
    ${pnr} -o xdc=${../../custom_toolchain/ypcb/ypcb.xdc}'';
in
rec {
  # Packing alone gives a resource report without waiting for placement.
  fit = pkgs.runCommand "tinystories-board-fit.json" { } ''
    ${pack} --pack-only --report "$out"
  '';
  # Cache nextpnr's native placed design independently of routing.
  place = pkgs.runCommand "tinystories-board-place" { } ''
    set -o pipefail
    mkdir "$out"
    # Start with a global placement, then group RAMs by read multiplexer
    # and spread the surrounding logic to leave room for routing.
    ${pack} --placer static -o bram-place=force --placer-heap-beta 0.35 \
      --no-route --write placed.json 2>&1 | tee "$out/nextpnr.log"
    gzip -nc placed.json > "$out/placed.json.gz"
  '';
  route = pkgs.runCommand "tinystories-board-route" { } ''
    set -o pipefail
    mkdir "$out"
    gzip -dc ${place}/placed.json.gz > model.json
    cp ${place}/nextpnr.log "$out/nextpnr.log"
    chmod u+w "$out/nextpnr.log"
    ${pnr} --no-pack --no-place --report "$out/fit.json" -o placement=cells.json \
      -o fasm=route.fasm 2>&1 | tee -a "$out/nextpnr.log"
    test -s route.fasm
    ${pkgs.jq}/bin/jq -f ${../../custom_toolchain/openxc7/extract_bram_sites.jq} \
      cells.json > "$out/placement.json"
    gzip -nc route.fasm > "$out/route.fasm.gz"
  '';
  bitstream =
    pkgs.runCommand "tinystories-board-bitstream"
      {
        nativeBuildInputs = [ prjxray ];
      }
      ''
        set -o pipefail
        mkdir "$out"
        cp ${route}/{fit.json,nextpnr.log,placement.json} "$out/"
        gzip -dc ${route}/route.fasm.gz > route.fasm
        ${openxc7.openxc7-fasm2frames}/bin/fasm2frames --db-root ${db} --part ${part} \
          route.fasm model.frm 2>&1 | tee "$out/assembly.log"
        xc7frames2bit --part_name ${part} --part_file ${db}/${part}/part.yaml \
          --frm_file model.frm --output_file "$out/tinystories.bit"
        gzip -nc model.frm > "$out/model.frm.gz"
        cd "$out"
        sha256sum tinystories.bit > SHA256SUMS
      '';
}
