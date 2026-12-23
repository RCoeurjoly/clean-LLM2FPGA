"""Lower Torch IR to Linalg, preserving ATen reductions across type conversion."""

import argparse
from functools import partial
from pathlib import Path
import re

from torch_mlir import ir
from torch_mlir.dialects import arith, bufferization, func, linalg, math, torch
from torch_mlir.passmanager import PassManager

from reductions import layer_norm, softmax


def passes(module, pipeline):
    PassManager.parse(f"builtin.module({pipeline})").run(module.operation)


def operations(module, *names):
    matches = []

    def collect(op):
        if op.name in names:
            matches.append(op.opview)
        return ir.WalkResult.ADVANCE

    module.operation.walk(collect, ir.WalkOrder.POST_ORDER)
    return matches


def producer(value):
    return value.owner.opview if isinstance(value, ir.OpResult) else None


def constant_int(value):
    op = producer(value)
    if isinstance(op, torch.ConstantIntOp):
        return op.value.value


def fp32_shape(value):
    # The pinned Torch bindings expose !torch.vtensor as an opaque ir.Type.
    match = re.fullmatch(
        r"!torch.vtensor<\[([1-9]\d*(?:,[1-9]\d*)*)\],f32>", str(value.type)
    )
    if match:
        return tuple(map(int, match[1].split(",")))


def match_reduction(op):
    x = op.operands[0]
    shape = fp32_shape(x)
    if not shape or op.result.type != x.type:
        return
    if isinstance(op, torch.AtenSoftmaxIntOp):
        if constant_int(op.dim) in (-1, len(shape) - 1) and isinstance(
            producer(op.dtype), torch.ConstantNoneOp
        ):
            return softmax, [x]
        return

    dims = producer(op.normalized_shape)
    if not isinstance(dims, torch.PrimListConstructOp):
        return
    normalized = tuple(map(constant_int, dims.operands))
    if not normalized or normalized != shape[-len(normalized) :]:
        return
    params = [op.weight, op.bias]
    affine = [not isinstance(producer(p), torch.ConstantNoneOp) for p in params]
    tensors = [p for p, present in zip(params, affine) if present]
    if all(fp32_shape(p) == normalized for p in tensors):
        return partial(layer_norm, normalized=normalized, affine=affine), [
            x,
            op.eps,
            *tensors,
        ]


def preserve_reductions(module):
    """Keep only matched reductions as typed calls until tensor types are legal."""
    symbols = ir.SymbolTable(module.operation)
    bodies = {}
    for op in operations(
        module,
        torch.AtenLayerNormOp.OPERATION_NAME,
        torch.AtenSoftmaxIntOp.OPERATION_NAME,
    ):
        match = match_reduction(op)
        if not match:
            continue
        emit, args = match
        signature = ([v.type for v in args], [op.result.type])
        with ir.InsertionPoint(module.body):
            decl = func.FuncOp("reduction", signature, visibility="private")
            name = symbols.insert(decl).value
        bodies[name] = emit
        with ir.InsertionPoint(op):
            op.result.replace_all_uses_with(func.CallOp(decl, args).result)
        op.erase()
    return bodies


def expand_functions(module, bodies):
    # Fill in the converted signatures, then let MLIR inline and remove helpers.
    library = ir.Module.parse(Path(__file__).with_name("sleef.mlir").read_text())
    with ir.InsertionPoint(module.body):
        for helper in library.body.operations:
            helper.operation.clone()
    for fn in module.body.operations:
        if isinstance(fn, func.FuncOp) and fn.name.value in bodies:
            with ir.InsertionPoint(fn.add_entry_block()):
                func.ReturnOp([bodies[fn.name.value](*fn.arguments)])
    for op in operations(module, math.TanhOp.OPERATION_NAME):
        if op.result.type == ir.F32Type.get():
            with ir.InsertionPoint(op):
                call = func.CallOp([op.result.type], "tanh_f32", list(op.operands))
                op.result.replace_all_uses_with(call.result)
            op.erase()


def contract_bmm(module):
    # ATen/native/LinearAlgebra.cpp selects the scalar bmm kernel for
    # M*N*K < 400. Preserve its separate roundings. Model the FP32 GEMM
    # path with a fused update, without contracting unrelated arithmetic.
    for op in operations(module, "linalg.batch_matmul"):
        types = [v.type for v in op.operands]
        if not all(
            t.has_static_shape and t.element_type == ir.F32Type.get() for t in types
        ):
            continue
        _, m, n = op.result.type.shape
        k = types[0].shape[-1]
        if m * n * k < 400:
            continue
        with ir.InsertionPoint(op):
            generic = linalg.GenericOp(
                [op.result.type],
                list(op.inputs),
                list(op.outputs),
                op.indexing_maps,
                [linalg.IteratorType.parallel] * 3 + [linalg.IteratorType.reduction],
            )
            block = generic.regions[0].blocks.append(*(t.element_type for t in types))
            with ir.InsertionPoint(block):
                linalg.YieldOp([math.fma(*block.arguments)])
        op.result.replace_all_uses_with(generic.result)
        op.erase()


def materialize_inputs(module):
    """Keep elementwise fusion from repeating quantization per matmul column."""
    for product in operations(module, "linalg.matmul"):
        cast = producer(product.operands[0])
        if (
            cast is None
            or cast.operation.name != "linalg.generic"
            or len(cast.operands) != 2
        ):
            continue
        source = cast.operands[0]
        if (
            not source.type.has_static_shape
            or source.type.element_type != ir.IntegerType.get_signless(8)
        ):
            continue
        body = list(cast.regions[0].blocks[0].operations)
        if len(body) != 2 or not isinstance(body[0], arith.ExtSIOp):
            continue
        with ir.InsertionPoint(cast):
            dest = bufferization.alloc_tensor(source.type, [])
            cast.operands[0] = bufferization.materialize_in_destination(
                source.type, source, dest
            )


def lower(module):
    passes(
        module,
        "torchdynamo-export-to-torch-backend-pipeline{backend-legal-ops=aten.layer_norm,aten.softmax.int}",
    )
    bodies = preserve_reductions(module)
    # Pinned Torch backend pipeline with verification deferred until the
    # calls have bodies. Unmatched operations use ordinary decomposition.
    passes(
        module,
        """
        func.func(torch-decompose-complex-ops,canonicalize,torch-recompose-complex-ops,
          canonicalize,torch-restructure-non-constant-axes,torch-fuse-quantized-ops,
          convert-torch-to-tmtensor,canonicalize,convert-torch-to-linalg,canonicalize,
          convert-torch-to-scf,convert-torch-to-arith,convert-torch-to-tensor),
        convert-torch-conversion-to-mlprogram,
        func.func(memref-expand,canonicalize,resolve-shaped-type-result-dims,cse),
        torch-func-backend-type-conversion,
        func.func(canonicalize,torch-finalizing-backend-type-conversion,canonicalize)
    """,
    )
    expand_functions(module, bodies)
    passes(
        module,
        "inline,canonicalize,cse,symbol-dce,torch-verify-linalg-on-tensors-backend-contract",
    )
    contract_bmm(module)
    module.operation.verify()


def bufferize(module, *, fuse, strided):
    if fuse:
        materialize_inputs(module)
        passes(
            module,
            "func.func(linalg-generalize-named-ops,linalg-fuse-elementwise-ops,canonicalize,cse)",
        )
    # An exported tensor is an input port. Bufferization must not reuse it
    # as scratch storage just because the SSA value has reached its last use.
    for fn in operations(module, "func.func"):
        fn.arg_attrs = ir.ArrayAttr.get(
            [
                ir.DictAttr.get({"bufferization.writable": ir.BoolAttr.get(False)})
                for _ in fn.arguments
            ]
        )
    layout = "fully-dynamic-layout-map" if strided else "identity-layout-map"
    # Expand copies while the module still contains Linalg. Keeping these
    # passes in one MLIR context also keeps the math dialect registered.
    passes(
        module,
        f"""
        empty-tensor-to-alloc-tensor,
        one-shot-bufferize{{bufferize-function-boundaries function-boundary-type-conversion={layout}}},
        buffer-results-to-out-params{{modify-public-functions hoist-static-allocs}},
        convert-bufferization-to-memref,
        func.func(refback-munge-memref-copy,convert-linalg-to-loops,
          fold-memref-alias-ops,lower-affine,canonicalize,cse,math-expand-ops{{ops=fpowi}})
    """,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("linalg", "loops"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fuse", action="store_true")
    parser.add_argument("--strided", action="store_true")
    args = parser.parse_args()
    with ir.Context() as context, ir.Location.unknown():
        torch.register_dialect(context)
        module = ir.Module.parse(args.input.read_bytes())
        if args.stage == "linalg":
            lower(module)
        else:
            bufferize(module, fuse=args.fuse, strided=args.strided)
        with args.output.open("w") as stream:
            module.operation.print(file=stream)
