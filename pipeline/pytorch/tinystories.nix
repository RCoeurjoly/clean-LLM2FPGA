{ pkgs }:
let
  snapshot =
    size:
    { rev, hash }:
    pkgs.fetchFromHuggingFace {
      name = "tinystories-${pkgs.lib.toLower size}-hf-snapshot";
      repoId = "roneneldan/TinyStories-${size}";
      inherit rev hash;
      backend = "lfs";
      nonConeMode = true;
      sparseCheckout = [
        "/config.json"
        "/pytorch_model.bin"
      ];
    };
in
builtins.mapAttrs snapshot {
  "1M" = {
    rev = "ac533fb8b4f69c71894bf96badfe11e6294d9fcf";
    hash = "sha256-mQu1aAuBltaWP03i5upg6dUREv1aTru2WSwuxyrOy/A=";
  };
  "3M" = {
    rev = "cfaf26ec85ecdfc1bd7c2638104cce55cb67f894";
    hash = "sha256-TPM2VS5m73Df6KLWR3YmMWqSwwMm52DSzGu9X8c3vhc=";
  };
  "8M" = {
    rev = "8612e3b15c66ffa94eaa6ee0de5c96edd2d630af";
    hash = "sha256-0rB0/K2+KDoRVf9ZhZglJYl7wKbVamLQQdYXcwwFfU8=";
  };
  "28M" = {
    rev = "52dabea9997faf578489d619249616926e54ed18";
    hash = "sha256-N5pvrEIw5YoprrwzD5xbNSJAkmDii0KkbLFgiiqYcZc=";
  };
  "33M" = {
    rev = "2ad0a164221b7c4d21cac7c46aec74f6f98dbfc8";
    hash = "sha256-fQvi+/CADvy1loW3PNCYIhNZxYrjVk/MuYW+9Jct65I=";
  };
}
