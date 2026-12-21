{ pkgs }:
let
  # OpenXC7 revisions used for the Kintex-7 device database.
  fasm = pkgs.fetchFromGitHub {
    owner = "openXC7";
    repo = "fasm";
    rev = "2f57ccb1727a120e8cacbb95c578f3c71bdcc95a";
    hash = "sha256-ZytcNJvXs+GUSIrf4dtYl+Hc5kEQmeJP+3BQOmQImIw=";
  };
  python = pkgs.python3.withPackages (
    ps: with ps; [
      intervaltree
      pyjson5
      pyyaml
      simplejson
      progressbar2
      textx
    ]
  );
in
pkgs.stdenv.mkDerivation {
  pname = "openxc7-prjxray";
  version = "1cd6ae3";
  src = pkgs.fetchFromGitHub {
    owner = "openXC7";
    repo = "prjxray";
    rev = "1cd6ae3e6afff798201259e17aa605afe97b86d6";
    hash = "sha256-pVHdv8AIx8gC+RBdmIEBetkDzw3/5OfsDO/KaXEA8SE=";
  };
  nativeBuildInputs = [
    pkgs.cmake
    pkgs.makeWrapper
  ];
  buildInputs = [
    pkgs.abseil-cpp
    pkgs.gflags
    pkgs.yaml-cpp
  ];
  # Use packaged libraries instead of downloading submodules during the build.
  postPatch = ''
    # Keep the .bit header deterministic across identical builds.
    substituteInPlace lib/include/prjxray/xilinx/bitstream_writer.h \
      --replace-fail 'absl::Now()' 'absl::UnixEpoch()'
    cat > CMakeLists.txt <<'EOF'
    cmake_minimum_required(VERSION 3.16)
    project(prjxray CXX)
    set(CMAKE_CXX_STANDARD 17)
    find_package(absl CONFIG REQUIRED)
    find_package(gflags CONFIG REQUIRED)
    find_package(yaml-cpp CONFIG REQUIRED)
    add_subdirectory(lib)
    add_subdirectory(tools)
    EOF
  '';
  buildFlags = [
    "xc7frames2bit"
    "bitread"
  ];
  installPhase = ''
    mkdir -p "$out/bin" "$out/lib"
    cp tools/{xc7frames2bit,bitread} "$out/bin/"
    # nextpnr emits one feature per line. Parse batches to bound the textX
    # syntax tree when all 3.2 million embedding bytes are initialized.
    cp -R ${fasm}/fasm "$out/lib/"
    chmod u+w "$out/lib/fasm/parser" "$out/lib/fasm/parser/textx.py"
    substituteInPlace "$out/lib/fasm/parser/textx.py" \
      --replace-fail 'return fasm_model_to_tuple(get_fasm_metamodel().model_from_file(filename))' \
      'from itertools import islice
        with open(filename) as lines:
            while batch := list(islice(lines, 4096)):
                yield from parse_fasm_string("".join(batch))'
    makeWrapper ${python}/bin/python "$out/bin/fasm2frames" \
      --add-flags "$src/utils/fasm2frames.py" \
      --prefix PYTHONPATH : "$out/lib:$src"
  '';
}
