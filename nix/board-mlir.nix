{
  jq,
  mlir,
  torchMlir,
  snapshot,
}:
let
  opt = "${mlir}/bin/mlir-opt";
  torch = "${torchMlir}/bin/torch-mlir-opt";
  transform =
    name:
    "--transform-preload-library=transform-library-paths=${../source/board/transforms.mlir} --transform-interpreter=entry-point=${name}";
in
{
  # Run the pinned Torch backend passes with the two reductions kept as
  # calls. Verify the Linalg contract after MLIR has inlined their bodies.
  lower1M = input: ''
    set -o pipefail
    ${torch} ${input} --mlir-print-op-generic \
      --torchdynamo-export-to-torch-backend-pipeline="backend-legal-ops=aten.layer_norm,aten.softmax.int" \
      -o torch.mlir
    sed '1r ${../source/board/torch.mlir}' torch.mlir \
      | ${opt} --allow-unregistered-dialect ${transform "reductions"} \
          --mlir-print-op-generic -o calls.mlir
    ${torch} calls.mlir --pass-pipeline='builtin.module(
      func.func(torch-decompose-complex-ops,canonicalize,torch-recompose-complex-ops,
        canonicalize,torch-restructure-non-constant-axes,torch-fuse-quantized-ops,
        convert-torch-to-tmtensor,canonicalize,convert-torch-to-linalg,canonicalize,
        convert-torch-to-scf,convert-torch-to-arith,convert-torch-to-tensor),
      convert-torch-conversion-to-mlprogram,
      func.func(memref-expand,canonicalize,resolve-shaped-type-result-dims,cse),
      torch-func-backend-type-conversion,
      func.func(canonicalize,torch-finalizing-backend-type-conversion,canonicalize))' \
      -o linalg.mlir
    sed -e '/^module {/r ${../source/board/reductions.mlir}' \
        -e '/^module {/r ${../source/board/sleef.mlir}' \
        -e '/^  func.func private @\(layer_norm\|softmax\)(/d' linalg.mlir \
      | ${opt} ${transform "gelu"} --inline --canonicalize --cse -o "$out/model.mlir"
    ${opt} "$out/model.mlir" --mlir-print-op-generic \
      | ${torch} --allow-unregistered-dialect --torch-verify-linalg-on-tensors-backend-contract -o /dev/null
  '';

  cache = ''
    ${opt} "$out/model.mlir" ${transform "activations"} -o cached.mlir
    mv cached.mlir "$out/model.mlir"
  '';

  schedule = ''
    read -r width layers < <(${jq}/bin/jq -r '[.hidden_size, .num_layers] | @tsv' ${snapshot}/config.json)
    test "$layers" -gt 0
    test "$width" -ge 32
    test $((width % 4)) -eq 0
    # Link the two standalone functions and a typed caller. The MLIR inliner
    # and alias folding pass implement direct addressing of parameter banks.
    {
      sed -e '/^module {/d; /^}$/d; s/func.func @main(/func.func private @decoder(/' "$out/model.mlir"
      sed -e '/^module {/d; /^}$/d; s/func.func @main(/func.func private @projection(/' "$out/projection.mlir"
      sed -e "s/@W@/$width/g;s/@F@/$((4 * width))/g;s/@N@/$((width / 4))/g;s/@L@/$layers/g" \
        ${../source/board/step.mlir}
    } > step.mlir
    ${opt} step.mlir --pass-pipeline='builtin.module(inline,func.func(affine-loop-unroll{unroll-full-threshold=4}))' \
      -o inlined.mlir
    ${opt} inlined.mlir --canonicalize --fold-memref-alias-ops --lower-affine \
      --canonicalize --cse --buffer-loop-hoisting --loop-invariant-code-motion \
      --canonicalize --cse -o "$out/model.mlir"
  '';
}
