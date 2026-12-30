{
  lib,
  fetchzip,
}:

fetchzip (finalAttrs: {
  pname = "hardfloat";
  version = "1";

  url = "https://www.jhauser.us/arithmetic/HardFloat-${finalAttrs.version}.zip";
  hash = "sha256-VfVR9DVuelVEOd3Wy+orZx1fHPjep6l8iIBSUA3Oix8=";

  meta = {
    description = "Berkeley HardFloat floating-point arithmetic modules for Verilog";
    homepage = "https://www.jhauser.us/arithmetic/HardFloat.html";
    license = lib.licenses.bsd3;
    platforms = lib.platforms.all;
  };
})
