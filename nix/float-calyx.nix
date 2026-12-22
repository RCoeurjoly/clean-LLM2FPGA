{
  runCommand,
  makeWrapper,
  patch,
  calyx,
}:
runCommand "calyx-float-primitives"
  {
    nativeBuildInputs = [
      makeWrapper
      patch
    ];
  }
  ''
    mkdir -p "$out/share" "$out/bin"
    cp -r ${calyx}/share/calyx "$out/share/calyx"
    float="$out/share/calyx/primitives/float"
    chmod -R u+w "$float"
    cp ${../source/toolchain/rtl/primitives/float_div_sqrt.sv} "$float/divSqrtFN.sv"
    cp ${../source/toolchain/rtl/primitives/float_cast.sv} "$float/float_cast.sv"
    cp ${../source/toolchain/rtl/primitives/float_fma.sv} "$float/float_fma.sv"
    sed "s|@FLOAT@|$float|g" ${../source/toolchain/rtl/primitives/float.mlir} > "$float/declarations.mlir"
    # Normalize HardFloat's CRLF before applying the LF patch.
    sed -i 's/\r$//' "$float/HardFloat-1/source/divSqrtRecFN_small.v"
    patch -d "$out/share/calyx" -p1 < ${../source/toolchain/nix/patches/calyx-float-division-handshake.patch}
    makeWrapper ${calyx}/bin/.calyx-wrapped "$out/bin/calyx" \
      --set CALYX_PRIMITIVES_DIR "$out/share/calyx"
  ''
