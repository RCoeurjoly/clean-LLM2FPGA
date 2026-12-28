{
  lib,
  stdenvNoCC,
  fetchurl,
  unzip,
}:

stdenvNoCC.mkDerivation (finalAttrs: {
  pname = "hardfloat";
  version = "1";

  src = fetchurl {
    url = "https://www.jhauser.us/arithmetic/HardFloat-${finalAttrs.version}.zip";
    hash = "sha256-azdXyfv6IjDGorhGBeOTcstYnddQDpecTwuOzIoDsUs=";
  };

  nativeBuildInputs = [ unzip ];

  installPhase = ''
    runHook preInstall
    mkdir -p "$out"
    cp -r source COPYING.txt "$out/"
    runHook postInstall
  '';

  meta = {
    description = "Berkeley HardFloat floating-point arithmetic modules for Verilog";
    homepage = "https://www.jhauser.us/arithmetic/HardFloat.html";
    license = lib.licenses.bsd3;
    platforms = lib.platforms.all;
  };
})
