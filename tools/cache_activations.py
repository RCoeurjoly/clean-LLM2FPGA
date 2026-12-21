"""Quantize each activation vector once, before Linalg fuses the weight casts."""

from pathlib import Path
import sys

from torch_mlir import ir
from torch_mlir.dialects import bufferization


def cache_activations(module):
    count = 0
    for func in module.body.operations:
        width = ir.RankedTensorType(func.entry_block.arguments[0].type).shape[0]
        for op in list(func.regions[0].blocks[0].operations):
            if op.operation.name != "linalg.matmul":
                continue
            cast = op.operands[0].owner
            if cast.name != "linalg.generic":
                raise ValueError("expected an activation cast before matmul")
            activation = cast.operands[0]
            tensor = ir.RankedTensorType(activation.type)
            if (
                tensor.shape not in ([1, width], [1, 4 * width])
                or str(tensor.element_type) != "i8"
            ):
                raise ValueError(f"unexpected activation {tensor}")
            # Prevent fusion of the divide/round operations into every MAC.
            with ir.InsertionPoint(cast):
                buffer = bufferization.AllocTensorOp(
                    activation.type, [], copy=activation
                )
            cast.operands[0] = buffer.result
            count += 1
    if count != 6:
        raise ValueError(f"expected six decoder projections, got {count}")
    module.operation.verify()


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source.read_text())
        cache_activations(module)
        output.write_text(str(module))
