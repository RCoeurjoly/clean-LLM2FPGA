{
  buildPythonPackage,
  fetchPypi,
  torch,
}:
# Torch 2.9's nixpkgs snapshot has TorchAO 0.14, which lacks the v2 INT8 config.
buildPythonPackage rec {
  pname = "torchao";
  version = "0.15.0";
  format = "wheel";
  dontBuild = true;
  src = fetchPypi {
    inherit pname version format;
    dist = "py3";
    python = "py3";
    hash = "sha256-PzgSZ2BI74oqDp1JLRLYlxunp+uxb1SqVvaQQU4TDSw=";
  };
  dependencies = [ torch ];
  pythonImportsCheck = [ "torchao" ];
}
