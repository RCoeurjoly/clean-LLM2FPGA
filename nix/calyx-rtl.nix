{
  pkgs,
  jq,
  io,
  interface,
  variant,
  core,
  memories,
  weights ? null,
}:
let
  board = weights != null;
  tokens = if board then "[32, 2, 1]" else "[64, 32, 5]";
  logits = if board then "[32, 1, 1]" else "[32, 1608224, 21]";
in
pkgs.runCommand "tinystories-${variant}rtl"
  {
    nativeBuildInputs = [
      io
      jq.bin
    ];
  }
  (
    ''
      mkdir "$out"
      ln -s ${interface} "$out/interface.json"
      ln -s ${core}/core.sv "$out/core.sv"
      cp ${../rtl/model_memory.sv} "$out/memory.sv"

      # YXI describes the actual external ports of the Calyx program.
      jq -e '
        def shape: [.data_width, .total_size, .idx_sizes[0]];
        .toplevel == "main" and
        all(.memories[]; .dimensions == 1 and .memory_type == "Sequential") and
        (INDEX(.memories[]; .name) |
          (.mem_0 | shape) == ${tokens} and (.mem_1 | shape) == ${logits})
      ' ${interface} > /dev/null
      jq -er --arg images "$out/images" '
        .memories[] | select(.name != "mem_0" and .name != "mem_1") |
        "`BANK(\(.name), \(.data_width), \(.total_size), \(.idx_sizes[0]), \"\($images)/\(.name).hex\")"
      ' ${interface} > banks.svh
      jq -er --arg images "$out/images" '
        INDEX(.memories[]; .name) |
        "`define TOKEN_BITS \(.mem_0.data_width)",
        "`define TOKEN_COUNT \(.mem_0.total_size)",
        "`define TOKEN_ADDR \(.mem_0.idx_sizes[0])",
        "`define TOKEN_IMAGE \"\($images)/mem_0.hex\"",
        "`define LOGIT_COUNT \(.mem_1.total_size)",
        "`define LOGIT_ADDR \(.mem_1.idx_sizes[0])",
        "`define LOGIT_IMAGE \"\($images)/mem_1.hex\""
      ' ${interface} > "$out/model.sv"
      sed '/`include "banks.svh"/{
        r banks.svh
        d
      }' ${../rtl/model_top.sv} >> "$out/model.sv"
      data=${memories}
    ''
    + pkgs.lib.optionalString board ''
      # Before loading parameters the only nonzero images are the two
      # final normalization tensors and the mask. Their port IDs depend on
      # scratch allocation, so record the actual names for deployment checks.
      jq -e '[to_entries[] | select(any(.value.data[]; . != 0)) | .key]
        | sort_by(ltrimstr("mem_") | tonumber)
        | if length == 3 then . else error("expected three constant images") end' \
        "$data" > "$out/constants.json"
      # Preserve CIRCT's types, static constants, zeroed caches and scratch.
      jq -c --slurpfile weights ${weights} '
        if ($weights[0] | keys) != ([2, 3, range(6; 25)] | map("mem_\(.)") | sort)
        then error("expected vocabulary, positions and 19 decoder banks") else . end |
        reduce ($weights[0] | to_entries[]) as $p (.;
          if (.[$p.key].data | length) != ($p.value | length)
          then error("wrong size for " + $p.key)
          else .[$p.key].data = $p.value end)
      ' "$data" > board.data
      data=board.data
    ''
    + ''
      jq -e --slurpfile ports ${interface} '
        map_values([.format.width, (.data | length)]) ==
          ($ports[0].memories | map({key: .name, value: [.data_width, .total_size]}) | from_entries)
      ' "$data" > /dev/null
      # Only the .hex images are synthesis inputs. Cider also produces a
      # binary header whose map entries can appear in arbitrary order.
      cider-data-converter --to dat -e hex "$data" -o images
      mkdir "$out/images"
      mv images/*.hex "$out/images/"
      # Check the converter output against YXI, including one-word memories.
      jq -r '.memories[] | [.name, .total_size] | @tsv' ${interface} > sizes
      while read -r name size; do
        test "$(wc -l < "$out/images/$name.hex")" = "$size"
      done < sizes
    ''
  )
