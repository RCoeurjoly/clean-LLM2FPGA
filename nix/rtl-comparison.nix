{
  pkgs,
  baseline,
  candidate,
}:
pkgs.runCommand "tinystories-rtl-comparison"
  {
    nativeBuildInputs = [
      pkgs.jq.bin
      pkgs.diffutils
    ];
  }
  ''
    mkdir "$out"
    ln -s ${baseline} "$out/baseline"
    ln -s ${candidate} "$out/torchao"
    cd "$out"
    for file in core.sv model.sv memory.sv; do
      status=0
      diff -u --label "baseline/$file" --label "torchao/$file" \
        "baseline/$file" "torchao/$file" > "$file.diff" || status=$?
      test "$status" -le 1
    done
    set -o pipefail
    for name in baseline torchao; do
      (
        cd "$name"
        stat -L --printf='%n\t%s\n' *.sv interface.json images/* > "$TMPDIR/sizes"
        sha256sum *.sv interface.json images/* | cut -d' ' -f1 > "$TMPDIR/hashes"
        paste "$TMPDIR"/{sizes,hashes} | jq -Rn --arg name "$name" --arg path "$(pwd -P)" --slurpfile yxi interface.json '
          def bytes(ext): [to_entries[] | select(.key | endswith(ext)) | .value.bytes] | add;
          [inputs | split("\t") | {key: .[0], value: {bytes: (.[1]|tonumber), sha256: .[2]}}]
          | from_entries as $files | $yxi[0].memories |
          {($name): {path: $path, files: $files,
            rtl_bytes: ($files | bytes(".sv")), image_bytes: ($files | bytes(".hex")),
            memory_count: length, memory_bits: (map(.data_width * .total_size) | add),
            memories_by_width: (group_by(.data_width) | map({key: (.[0].data_width | tostring), value: length}) | from_entries)}}
        '
      )
    done | jq -s add > summary.json
  ''
