{
  pkgs,
  tools,
  openxc7,
  rtl,
  python,
  pythonModel,
  quantized,
}:
let
  part = "xc7k480tffg1156-1";
  nextpnr = openxc7.openxc7-nextpnr;
  chipdb = "${openxc7.openxc7-chipdb}/xc7k480tffg1156.bin";
  db = "${nextpnr}/share/nextpnr/external/prjxray-db/kintex7";
  sources = "${rtl}/core.sv ${rtl}/model.sv ${rtl}/memory.sv ${../rtl/ypcb.sv}";
  # Keep the arithmetic in LUTs. This avoids unmodelled DSP paths and
  # reduces routing pressure around the densely occupied BRAM columns.
  synth = "synth_xilinx -family xc7 -top ypcb -nowidelut -nodsp -nocarry";
  # RAMB36 and RAMB18 share physical tiles. If the placer scatters the
  # half blocks, there may be too few empty tiles for the full blocks.
  # Pair the halves in the eight central BRAM columns of the XC7K480T.
  pairBrams = pkgs.writeText "pair-brams.py" ''
    halves = sorted((name, cell) for name, cell in ctx.cells
                    if cell.type == "RAMB18E1_RAMB18E1")
    rows = (len(halves) + 15) // 16
    for i, (name, cell) in enumerate(halves):
        column, row = divmod(i // 2, rows)
        # Leave alternate rows available to the automatic placer.
        y = 2 * (40 - rows + 2 * row) + i % 2
        cell.setAttr("BEL", f"RAMB18_X{2 + column}Y{y}/RAMB18E1")
  '';
  # Capture the actual assignment of each Yosys block RAM for independent
  # verification from the bitstream, without serializing the routing graph.
  placement = pkgs.writeText "placement.py" ''
    from collections import Counter
    import json

    packed = Counter()
    brams = {}
    luts, slices = set(), set()
    for name, cell in ctx.cells:
        packed[cell.type] += 1
        if cell.type.startswith("RAMB"):
            brams[name] = cell.bel.split("/")[0]
        if cell.bel and cell.bel.startswith("SLICE_"):
            site, bel = cell.bel.split("/")
            slices.add(site)
            if cell.type == "SLICE_LUTX":
                luts.add((site, bel[0]))
    with open("placement.json", "w") as stream:
        json.dump({"brams": brams, "packed": packed, "lut_sites": len(luts),
                   "slices": len(slices)}, stream, indent=2, sort_keys=True)
  '';
  simulator =
    pkgs.runCommandCC "tinystories-board-simulator"
      {
        nativeBuildInputs = [ pkgs.verilator ];
      }
      ''
        verilator --cc --exe --build -j "$NIX_BUILD_CORES" -Wno-fatal \
          --top-module ypcb --output-split 18000 --output-split-cfuncs 2000 \
          ${../tests/board.vlt} ${sources} ${../tests/board.cpp}
        cp obj_dir/Vypcb "$out"
      '';
  simulate =
    name: flags: steps:
    let
      trace = pkgs.runCommand "tinystories-board-${name}-trace" { } ''
        set -o pipefail
        mkdir "$out"
        ${simulator} ${flags} | tee "$out/tokens.log"
        gzip -nc scores.txt > "$out/scores.txt.gz"
      '';
    in
    pkgs.runCommand "tinystories-board-${name}" { } ''
      set -o pipefail
      export HOME="$TMPDIR" OMP_NUM_THREADS=1 PYTHONPATH=${pythonModel}
      cat ${trace}/tokens.log > "$out"
      gzip -dc ${trace}/scores.txt.gz > scores.txt
      ${python}/bin/python ${../tests/check_projection.py} ${quantized}/params.pt \
        scores.txt ${tools.model-snapshot} ${steps} | tee -a "$out"
    '';
in
rec {
  simulation = simulate "simulation" "" "4";
  window = simulate "window" "window" "33";
  # Cache the initialized BRAM mapping independently of logic mapping.
  ram = pkgs.runCommand "tinystories-board-ram" { } ''
    # Keep the 5-bit address option (RAM32M). The pinned OpenXC7 packer
    # cannot handle the larger single-port distributed RAM primitives.
    sed '/option "ABITS" [678] {/,/^[[:space:]]*}/d' \
      ${tools.graph-yosys}/share/yosys/xilinx/lutrams_xc5v.txt > lutram.txt
    cat > map.ys <<'EOF'
      read_verilog -sv ${sources}
      ${synth} -run begin:prepare
      proc
      memory_collect
      opt_dff *model_memory
      select *
      flatten -noscopeinfo
      opt_clean
      check -assert
      # Let the mapper use LUT RAM for shallow scratchpads.
      setattr -unset ram_style t:$mem_v2 r:SIZE<512 %i
      setattr -set fsm_encoding "none" w:*
      select *
      ${synth} -run prepare:coarse
      memory_dff
      techmap -map +/cmp2lut.v -map +/cmp2lcu.v -D LUT_WIDTH=6
      alumacc
      opt
      memory -nomap
      wreduce
      opt_clean
      check -assert
      memory_libmap -logic-cost-rom 0.015625 -lib lutram.txt -lib +/xilinx/brams_xc4v.txt -D HAS_SIZE_36 -D HAS_CASCADE -D HAS_MIXWIDTH_SDP
      techmap -map +/xilinx/lutrams_xc5v_map.v
      techmap -map +/xilinx/brams_xc6v_map.v
      opt_clean
      check -assert
      tee -o stat.json stat -json -tech xilinx
      write_rtlil model.il.gz
    EOF
    ${tools.graph-yosys}/bin/yosys -Q -s map.ys
    mkdir "$out"
    mv model.il.gz stat.json "$out/"
  '';
  netlist = pkgs.runCommand "tinystories-board-netlist" { } ''
    cat > map.ys <<'EOF'
      read_rtlil ${ram}/model.il.gz
      # RTLIL preserves the cells but cannot specialize their Verilog
      # parameters. Recover the library definitions for ABC9.
      read_verilog -lib -overwrite -specify +/xilinx/cells_sim.v
      read_verilog -lib -overwrite +/xilinx/cells_xtra.v
      scratchpad -set abc9.script "+&dch,-f,-r;&if,{W},{D},-v"
      ${synth} -run map_ffram:
      check -assert
      scc -expect 0
      tee -o stat.json stat -json -tech xilinx
      blackbox =A:whitebox
      opt_clean -purge
      setattr -unset src -unset hdlname -unset fsm_encoding
      write_json model.json.gz
    EOF
    ${tools.graph-yosys}/bin/yosys -Q -s map.ys
    mkdir "$out"
    mv model.json.gz stat.json "$out/"
    cp ${../rtl/ypcb.xdc} "$out/ypcb.xdc"
  '';
  fit = pkgs.runCommand "tinystories-board-fit.json" { } ''
    ${pkgs.python3}/bin/python ${../tools/board_fit.py} ${netlist}/stat.json > "$out"
    cat "$out"
  '';
  route = pkgs.runCommand "tinystories-board-route" { } ''
    set -o pipefail
    mkdir "$out"
    cat ${fit}
    gzip -dc ${netlist}/model.json.gz > model.json
    OMP_NUM_THREADS=1 ${nextpnr}/bin/nextpnr-xilinx \
      --chipdb ${chipdb} --json model.json --xdc ${netlist}/ypcb.xdc \
      --freq 10 --seed 15 --no-tmdriv --pre-place ${pairBrams} --post-route ${placement} \
      --fasm route.fasm 2>&1 | tee "$out/nextpnr.log"
    test -s route.fasm
    mv placement.json "$out/"
    grep "Max frequency for clock .*accelerator_clk" "$out/nextpnr.log" | tail -1 | grep 'PASS at 10.00 MHz'
    ${pkgs.python3}/bin/python ${../tools/board_fit.py} ${netlist}/stat.json \
      route.fasm "$out/placement.json" > "$out/fit.json"
    gzip -nc route.fasm > "$out/route.fasm.gz"
  '';
  bitstream =
    pkgs.runCommand "tinystories-board-bitstream"
      {
        nativeBuildInputs = [ openxc7.openxc7-prjxray ];
      }
      ''
        set -o pipefail
        mkdir "$out"
        cp ${route}/{fit.json,nextpnr.log,placement.json} "$out/"
        # Require a conflict-free router2 result and the final router1 check.
        # Only the clock report after routing is a post-route estimate.
        grep 'overused=0 overuse=0 archfail=0' "$out/nextpnr.log"
        sed -n '/Routing complete\./,$p' "$out/nextpnr.log" \
          | grep "Max frequency for clock .*accelerator_clk.*PASS at 10.00 MHz"
        gzip -dc ${route}/route.fasm.gz > route.fasm
        fasm2frames --db-root ${db} --part ${part} route.fasm model.frm 2>&1 | tee "$out/assembly.log"
        if grep -E 'invalid (frame|word) address|missing-feature lines suppressed' "$out/assembly.log"; then
          exit 1
        fi
        xc7frames2bit --part_name ${part} --part_file ${db}/${part}/part.yaml \
          --frm_file model.frm --output_file "$out/tinystories.bit"
        bitread --part_file ${db}/${part}/part.yaml -o decoded "$out/tinystories.bit"
        ${pkgs.python3}/bin/python ${../tools/verify_frames.py} model.frm decoded \
          ${db} ${rtl}/images/mem_2.hex ${netlist}/model.json.gz "$out/placement.json" \
          | tee "$out/verification.log"
        cd "$out"
        sha256sum tinystories.bit | tee SHA256SUMS
      '';
}
