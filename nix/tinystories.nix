{ pkgs }:
let
  # Pin checkpoint files independently. Building one size does not fetch
  # the other weights or the training dataset.
  snapshot =
    size:
    {
      rev,
      config,
      weights,
    }:
    let
      file = name: hash: {
        inherit name;
        path = pkgs.fetchurl {
          url = "https://huggingface.co/roneneldan/TinyStories-${size}/resolve/${rev}/${name}";
          inherit hash;
        };
      };
    in
    pkgs.linkFarm "tinystories-${pkgs.lib.toLower size}-hf-snapshot" [
      (file "config.json" config)
      (file "pytorch_model.bin" weights)
    ];
in
builtins.mapAttrs snapshot {
  "1M" = {
    rev = "ac533fb8b4f69c71894bf96badfe11e6294d9fcf";
    config = "sha256-/3TDDV67WrHaDy6kea33GXxQS0K1UiqFjDNKuR7UlYw=";
    weights = "sha256-B/lgnqiCuBY/87I9QOK4LLcV1AljG+sVyEsWTzh32uc=";
  };
  "3M" = {
    rev = "cfaf26ec85ecdfc1bd7c2638104cce55cb67f894";
    config = "sha256-hGl4a/W3iQVkNIRbBrj05B4totrpQF/ehSFVcf9QY/4=";
    weights = "sha256-Dk+TqGQHo/aFUg5ISBojbHteOk+OT8jR5Y86dI2Xo3w=";
  };
  "8M" = {
    rev = "8612e3b15c66ffa94eaa6ee0de5c96edd2d630af";
    config = "sha256-X/FrA760RmveUgRpqBWi1DnhaJZlXRFRw7RGhrOHpC0=";
    weights = "sha256-IsNVv6vrwfbIYbP116gB6Wx/baSvS7D3eACWq4LqZxY=";
  };
  "28M" = {
    rev = "52dabea9997faf578489d619249616926e54ed18";
    config = "sha256-o1pFt1oIeoWbqFNpp3IaIpgTgQxsgFlkH+dT57U67tE=";
    weights = "sha256-jd0mD1G0OXRMjMeFtVFjJ9S/MuMcy/qQCb+t8SVX/PU=";
  };
  "33M" = {
    rev = "2ad0a164221b7c4d21cac7c46aec74f6f98dbfc8";
    config = "sha256-yC8lFxsMrt5hykLHKCCVU/iqGcF8AsG0+bjTx3rwvpQ=";
    weights = "sha256-QTFtO60893ZsvDZEOnHF7wUyGhxPoUhV31N5mMba0wI=";
  };
  "1Layer-21M" = {
    rev = "0d983335d1447a805aa0f4c0c440e257a0a87f44";
    config = "sha256-N9CjjNNWL+MoaTWcheb9k3Sph/RsnrryRAvNkdeOI/8=";
    weights = "sha256-5K/o8S9wWumB5DgYZcz+6aOVCFT4hQ+uKXf+n4SuOlc=";
  };
}
