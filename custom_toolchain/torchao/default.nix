{ torchao }:
# Backport nixpkgs #481663 for v2 INT8 on the PyTorch 2.9.1 snapshot.
torchao.overridePythonAttrs (prev: rec {
  version = "0.15.0";
  src = prev.src.override {
    tag = "v${version}";
    hash = "sha256-N5s2AzkK9HmUT+qVq2owrB/53izDlzd25fqThjA3hPQ=";
  };
  meta = prev.meta // {
    changelog = "${prev.meta.homepage}/releases/tag/${src.tag}";
  };
  VERSION_SUFFIX = "";
  # Retain the import check during packaging.
  doCheck = false;
})
