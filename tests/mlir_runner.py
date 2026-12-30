"""Expose logits in a test copy of the scheduled model before native compilation."""

import sys
from pathlib import Path

from torch_mlir import ir
from torch_mlir.dialects import arith, func, memref, scf


def observe_logits(module):
    (main,) = ir.get_ops_of_type(module, func.FuncOp)
    # Follow the winner store. Inlining can expose other three-result loops.
    (winner,) = (
        op
        for op in main.entry_block.operations
        if isinstance(op, memref.StoreOp) and op.memref == main.arguments[1]
    )
    loop = winner.value.owner.opview
    if (
        not isinstance(loop, scf.WhileOp)
        or len(loop.results) != 3
        or winner.value != loop.results[2]
    ):
        raise ValueError("expected the winner from the index, score and token loop")
    scan = loop.after.blocks[0]
    (compare,) = (op for op in scan.operations if isinstance(op, arith.CmpFOp))
    if (
        compare.predicate.value != arith.CmpFPredicate.OGT
        or compare.rhs != scan.arguments[1]
    ):
        raise ValueError("expected a strict comparison against the best logit")
    scores = main.entry_block.add_argument(
        ir.MemRefType.get([50257], ir.F32Type.get()), ir.Location.unknown()
    )
    main.function_type = ir.TypeAttr.get(
        ir.FunctionType.get([arg.type for arg in main.arguments], [])
    )
    with ir.InsertionPoint(compare):
        memref.store(compare.lhs, scores, [scan.arguments[0]])
    module.operation.verify()


if __name__ == "__main__":
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(Path(sys.argv[1]).read_bytes())
        observe_logits(module)
        module.operation.print(print_generic_op_form=True)
