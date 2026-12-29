{
  pkgs,
  openxc7,
  target,
  rtl,
  netlist,
  validation,
}:
let
  inherit (target) device part;
  nextpnr = openxc7.openxc7-nextpnr;
  prjxray = openxc7.openxc7-prjxray;
  fasm = openxc7.openxc7-fasm;
  # Run fasm2frames with the same Python as OpenXC7's compiled FASM parser.
  python = fasm.pythonModule.withPackages (ps: [
    fasm
    ps.pyyaml
    ps.intervaltree
    ps.simplejson
    ps.cython
    ps.setuptools
  ]);
  chipdb = "${openxc7.openxc7-chipdb}/${device}.bin";
  db = "${nextpnr}/share/nextpnr/external/prjxray-db/${target.family}";
  jq = "${pkgs.jq}/bin/jq";
  pnr = ''
    OMP_NUM_THREADS=1 ${nextpnr}/bin/nextpnr-himbaechel \
      --device ${part} --chipdb ${chipdb} --json model.json \
      --freq 10 --seed 15 --no-tmdriv'';
  pack = ''
    gzip -dc ${netlist}/model.json.gz > model.json
    ${pnr} -o xdc=${./ypcb.xdc}'';
in
rec {
  # Packing alone gives a resource report without waiting for placement.
  fit = pkgs.runCommand "tinystories-board-fit.json" { } ''
    ${pack} --pack-only --report "$out"
    ${jq} -e 'all(.utilization[]; .used <= .available)' "$out"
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
    ${jq} -e '
      any(.fmax | to_entries[]; (.key | contains("accelerator_clk")) and .value.achieved >= 10)
    ' "$out/fit.json"
    # Frame verification needs only the physical site of each block RAM.
    ${jq} '{brams: map_values(select(.type | startswith("RAMB")) | .site)}' \
      cells.json > "$out/placement.json"
    gzip -nc route.fasm > "$out/route.fasm.gz"
  '';
  bitstream =
    pkgs.runCommand "tinystories-board-bitstream"
      {
        nativeBuildInputs = [ prjxray ];
        PYTHONPATH = "${prjxray}/usr/share/python3";
      }
      ''
        set -o pipefail
        mkdir "$out"
        # Every deployable image must pass the same numerical and RTL checks.
        test -e ${validation.board}
        test -e ${validation.exact}
        test -e ${validation.calyx-arithmetic}
        test -e ${validation.ports}
        cp ${validation.reference} "$out/reference.json"
        cp ${route}/{fit.json,nextpnr.log,placement.json} "$out/"
        gzip -dc ${route}/route.fasm.gz > route.fasm
        ${python}/bin/python ${prjxray}/bin/fasm2frames --db-root ${db} --part ${part} \
          route.fasm model.frm 2>&1 | tee "$out/assembly.log"
        if grep -E 'invalid (frame|word) address|missing-feature lines suppressed' "$out/assembly.log"; then
          exit 1
        fi
        xc7frames2bit --part_name ${part} --part_file ${db}/${part}/part.yaml \
          --frm_file model.frm --output_file "$out/tinystories.bit"
        bitread --part_file ${db}/${part}/part.yaml -o decoded "$out/tinystories.bit"
        ${pkgs.python3}/bin/python ${../../tests/verify_frames.py} model.frm decoded \
          ${db} ${rtl} ${netlist}/model.json.gz "$out/placement.json" \
          | tee "$out/verification.log"
        cd "$out"
        sha256sum tinystories.bit reference.json | tee SHA256SUMS
      '';
}
