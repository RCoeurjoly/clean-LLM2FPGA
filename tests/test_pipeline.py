"""Compile ordinary exported programs without a checkpoint or a board wrapper."""

import sys
from pathlib import Path

import torch
from torch.nn.functional import layer_norm


class Rows(torch.nn.Module):
    def forward(self, x, weight, bias, y):
        a = layer_norm(x, (x.size(-1),), weight, bias, eps=0.003)
        b = layer_norm(y, (y.size(-1),))
        return a, b, a.tanh().softmax(-1), b.softmax(1).tanh()


class Batched(torch.nn.Module):
    def forward(self, a, b, x, y):
        return torch.bmm(a, b), torch.bmm(x, y)


class Axes(torch.nn.Module):
    def forward(self, x, *, bias):
        return layer_norm(x, (3, 4), bias=bias), x.softmax(0)


class Matmul(torch.nn.Module):
    def forward(self, x, y):
        return (x @ y,)


def example(name):
    torch.manual_seed(51)
    if name == "rows":
        return Rows(), (
            torch.randn(2, 3, 267),
            torch.randn(267),
            torch.randn(267),
            torch.randn(4, 7),
        )
    if name == "batched":
        return Batched(), (
            torch.randn(3, 1, 19),
            torch.randn(3, 19, 21),
            torch.randn(3, 1, 20),
            torch.randn(3, 20, 20),
        )
    if name == "axes":
        return Axes(), (torch.randn(2, 3, 4), torch.randn(3, 4))
    if name == "matmul":
        return Matmul(), (torch.randn(3, 5), torch.randn(5, 2))
    raise ValueError(name)


if __name__ == "__main__":
    torch.set_num_threads(1)
    name, path = sys.argv[1:]
    model, inputs = example(name)
    args, kwargs = (inputs[:1], {"bias": inputs[1]}) if name == "axes" else (inputs, {})
    if path.endswith(".pt2"):
        torch.export.save(torch.export.export(model, args, kwargs), path)
    else:
        from mlir_runner import compile_mlir

        run = compile_mlir(Path(path).read_text())
        expected = model(*args, **kwargs)
        original = [t.clone() for t in inputs]
        outputs = [torch.full_like(x, float("nan")) for x in expected]
        run(*(t.flatten() for t in (*inputs, *outputs)))
        torch.testing.assert_close(list(inputs), original, rtol=0, atol=0)
        for i, (actual, wanted) in enumerate(zip(outputs, expected, strict=True)):
            if name in ("rows", "batched") or (name == "axes" and i == 0):
                torch.testing.assert_close(
                    actual.view(torch.int32),
                    wanted.view(torch.int32),
                    rtol=0,
                    atol=0,
                    msg=lambda m: f"output {i}: {m}",
                )
            else:
                torch.testing.assert_close(actual, wanted)
