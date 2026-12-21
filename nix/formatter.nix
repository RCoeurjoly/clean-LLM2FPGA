{ pkgs, rustfmt }:
let
  # Recompute unified diff headers without formatting the source inside hunks.
  formatDiff = pkgs.writeShellApplication {
    name = "format-diff";
    runtimeInputs = with pkgs; [
      coreutils
      diffutils
      gitMinimal
      patchutils
    ];
    text = ''
      for file in "$@"; do
        tmp=$(mktemp -- "$file.XXXXXX")
        trap 'rm -f -- "$tmp"' EXIT
        recountdiff < "$file" > "$tmp"
        if ! cmp -s -- "$file" "$tmp"; then
          # A mail signature can look like a deletion. Preserve valid patches
          # if recounting changes the files or line counts Git would apply.
          after=$(git apply --numstat < "$tmp")
          if ! before=$(git apply --numstat < "$file" 2>/dev/null) || [[ $before == "$after" ]]; then
            chmod --reference="$file" "$tmp"
            mv -- "$tmp" "$file"
          fi
        fi
        rm -f -- "$tmp"
      done
    '';
  };
in
pkgs.nixfmt-tree.override {
  settings.formatter = {
    diff = {
      command = pkgs.lib.getExe formatDiff;
      includes = [
        "*.patch"
        "*.diff"
      ];
    };
    ruff = {
      command = pkgs.lib.getExe pkgs.ruff;
      options = [
        "format"
        "--no-cache"
      ];
      includes = [ "*.py" ];
    };
    rustfmt = {
      command = pkgs.lib.getExe rustfmt;
      options = [ "--edition=2024" ];
      includes = [ "*.rs" ];
    };
    clang-format = {
      command = pkgs.lib.getExe' pkgs.clang-tools "clang-format";
      options = [ "-i" ];
      includes = [
        "*.cpp"
        "*.cc"
        "*.cxx"
        "*.h"
        "*.hpp"
        "*.hh"
        "*.hxx"
      ];
    };
    verible = {
      command = pkgs.lib.getExe' pkgs.verible "verible-verilog-format";
      options = [
        "--inplace"
        "--failsafe_success=false"
      ];
      includes = [
        "*.sv"
        "*.svh"
        "*.v"
        "*.vh"
      ];
    };
    gersemi = {
      command = pkgs.lib.getExe pkgs.gersemi;
      options = [ "--in-place" ];
      includes = [
        "CMakeLists.txt"
        "**/CMakeLists.txt"
        "*.cmake"
      ];
    };
  };
}
