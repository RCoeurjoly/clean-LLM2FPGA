{
  pkgs,
  openxc7,
  target,
  checks,
  rtl,
  netlist,
  fit,
  bitstream,
}:
let
  db = "${openxc7.openxc7-nextpnr}/share/nextpnr/external/prjxray-db/${target.family}";
in
pkgs.runCommand "tinystories-board-verified"
  {
    nativeBuildInputs = [
      pkgs.jq.bin
      pkgs.python3
      openxc7.openxc7-prjxray
    ];
  }
  ''
    set -o pipefail
    test -e ${checks.board}
    test -e ${checks.exact}
    test -e ${checks.calyx-arithmetic}
    test -e ${checks.ports}
    jq -e 'all(.utilization[]; .used <= .available)' ${fit}
    jq -e '
      any(.fmax | to_entries[]; (.key | contains("accelerator_clk")) and .value.achieved >= 10)
    ' ${bitstream}/fit.json

    mkdir "$out"
    gzip -dc ${bitstream}/model.frm.gz > model.frm
    bitread --part_file ${db}/${target.part}/part.yaml -o decoded ${bitstream}/tinystories.bit
    python3 ${./verify_frames.py} model.frm decoded \
      ${db} ${rtl} ${netlist}/model.json.gz ${bitstream}/placement.json \
      | tee "$out/verification.log"

    cd "$out"
    ln -s ${bitstream}/{tinystories.bit,fit.json,nextpnr.log,placement.json,assembly.log} .
    ln -s ${checks.reference} reference.json
    sha256sum tinystories.bit reference.json > SHA256SUMS
  ''
