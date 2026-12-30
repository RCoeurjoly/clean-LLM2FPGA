{ pkgs }:
pkgs.nixfmt-tree.override {
  settings.formatter = {
    ruff = {
      command = pkgs.lib.getExe pkgs.ruff;
      options = [
        "format"
        "--no-cache"
      ];
      includes = [ "*.py" ];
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
  };
}
