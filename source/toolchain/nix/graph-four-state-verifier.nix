{
  runCommand,
  iverilog,
  fetchFromGitHub,
}:

# Use the upstream revision containing https://github.com/steveicarus/iverilog/pull/1412.
# Replace this source override when a release includes the fix.
let
  package = iverilog.overrideAttrs (old: {
    version = "14.0-unstable-2026-09-04";
    src = fetchFromGitHub {
      owner = "steveicarus";
      repo = "iverilog";
      rev = "5ab23063fe15bae91f8453e5f50a35cb03ea3206";
      hash = "sha256-NatAZ54atycfM0iJlITTaVs5WjomAIcW1UJCutcb6A8=";
    };
    # Icarus 14 moved its regression suite into an upstream Make target.
    installCheckPhase = null;
    installCheckTarget = "check-installed";
    passthru = (old.passthru or { }) // {
      tests = runCommand "llm2fpga-four-state-verifier-tests" { } ''
        "${package}/bin/iverilog" -g2012 -s tb -o inline-counts.vvp \
          ${../compiler/tests/verilog/inline-bit-counts.sv}
        "${package}/bin/vvp" inline-counts.vvp
        touch "$out"
      '';
    };
  });
in
package
