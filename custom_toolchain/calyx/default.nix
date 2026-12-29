{
  calyx,
  hardfloat,
  makeWrapper,
}:
calyx.overrideAttrs (old: {
  nativeBuildInputs = old.nativeBuildInputs ++ [ makeWrapper ];
  postInstall = (old.postInstall or "") + ''
    # Calyx's installer omits float constants and integer conversions.
    cp --parents primitives/float.futil primitives/float/{fpToInt,intToFp}.{futil,sv} \
      "$CALYX_PRIMITIVES_DIR/"
    ln -s ${hardfloat} "$CALYX_PRIMITIVES_DIR/primitives/float/HardFloat-1"

    # The Verilog backend looks up HardFloat at runtime.
    wrapProgram "$out/bin/calyx" \
      --set-default CALYX_PRIMITIVES_DIR "$CALYX_PRIMITIVES_DIR"
  '';

  doInstallCheck = true;
  postInstallCheck = (old.postInstallCheck or "") + ''
    for example in tests/correctness/hardfloat/*.futil; do
      env -u CALYX_PRIMITIVES_DIR "$out/bin/calyx" "$example" -p external --synthesis -b verilog > /dev/null
    done
  '';
})
