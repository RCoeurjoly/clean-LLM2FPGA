"""Lower Torch IR to Linalg, preserving ATen's FP32 reduction order."""

import argparse
import re
from pathlib import Path

from reductions import layer_norm, softmax
from torch_mlir import ir
from torch_mlir.dialects import bufferization, func, linalg, math, torch
from torch_mlir.extras.types import f32, i8
from torch_mlir.passmanager import PassManager


def passes(module, pipeline):
    PassManager.parse(f"builtin.module({pipeline})").run(module.operation)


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


def builtin(value):
    if shape := fp32_shape(value):
        ty = ir.RankedTensorType.get(shape, f32())
        return ir.Operation.create("torch_c.to_builtin_tensor", [ty], [value]).result


def emit_reduction(op):
    x = op.operands[0]
    shape = fp32_shape(x)
    if not shape or op.result.type != x.type:
        return
    if isinstance(op, torch.AtenSoftmaxIntOp):
        # c10::ScalarType::Float is 6. Leave dynamic dtype operands untouched.
        implicit = isinstance(producer(op.dtype), torch.ConstantNoneOp)
        fp32 = implicit or constant_int(op.dtype) == 6
        if fp32 and constant_int(op.dim) in (-1, len(shape) - 1):
            return softmax(builtin(x))
        return

    dims = producer(op.normalized_shape)
    if not isinstance(dims, torch.PrimListConstructOp):
        return
    normalized = tuple(map(constant_int, dims.operands))
    if not normalized or normalized != shape[-len(normalized) :]:
        return
    for p in (op.weight, op.bias):
        if (
            not isinstance(producer(p), torch.ConstantNoneOp)
            and fp32_shape(p) != normalized
        ):
            return
    # Keep bias and scale declarations in their existing memory-bank order.
    bias, weight = builtin(op.bias), builtin(op.weight)
    eps = ir.Operation.create("torch_c.to_f64", [ir.F64Type.get()], [op.eps]).result
    return layer_norm(builtin(x), eps, normalized, weight, bias)


def preserve_reductions(module):
    """Keep conversions local to matched ops. Other Torch ops decompose as usual."""
    norms = ir.get_ops_of_type(module, torch.AtenLayerNormOp)
    for op in norms + ir.get_ops_of_type(module, torch.AtenSoftmaxIntOp):
        with ir.InsertionPoint(op):
            result = emit_reduction(op)
            if result is None:
                continue
            out = ir.Operation.create(
                "torch_c.from_builtin_tensor", [op.result.type], [result]
            )
            op.result.replace_all_uses_with(out.result)
        op.erase()


def inline_sleef(module, library):
    for helper in library.body.operations:
        module.body.append(helper.operation.clone())
    passes(module, "inline,symbol-dce")


def contract_bmm(module):
    # ATen/native/LinearAlgebra.cpp selects the scalar bmm kernel for
    # M*N*K < 400. Preserve its separate roundings. Model the FP32 GEMM
    # path with a fused update, without contracting unrelated arithmetic.
    for op in ir.get_ops_of_type(module, linalg.BatchMatmulOp):
        types = [v.type for v in op.operands]
        if not all(t.has_static_shape and t.element_type == f32() for t in types):
            continue
        _, m, n = op.result.type.shape
        k = types[0].shape[-1]
        if m * n * k < 400:
            continue
        with ir.InsertionPoint(op):
            result = linalg.generic(
                op.inputs,
                op.outputs,
                op.indexing_maps,
                [linalg.IteratorType.parallel] * 3 + [linalg.IteratorType.reduction],
            )(math.fma)
        op.result.replace_all_uses_with(result)
        op.erase()


def lower(module):
    passes(
        module,
        "torchdynamo-export-to-torch-backend-pipeline{backend-legal-ops=aten.layer_norm,aten.softmax.int},"
        "torch-func-backend-type-conversion",
    )
    preserve_reductions(module)
    library = ir.Module.parse(Path(__file__).with_name("sleef.mlir").read_bytes())
    inline_sleef(module, library)
    passes(
        module,
        "func.func(torch-decompose-complex-ops,canonicalize,torch-recompose-complex-ops,canonicalize),"
        "torch-backend-to-linalg-on-tensors-backend-pipeline",
    )
    for op in ir.get_ops_of_type(module, math.TanhOp):
        if op.result.type == f32():
            call = func.call([f32()], "tanh_f32", op.operands, ip=ir.InsertionPoint(op))
            op.result.replace_all_uses_with(call)
            op.erase()
    inline_sleef(module, library)
    passes(module, "canonicalize,cse,torch-verify-linalg-on-tensors-backend-contract")
    contract_bmm(module)
    module.operation.verify()


def bufferize(module, *, fuse, strided):
    if fuse:
        # Keep fusion from repeating quantization per matmul column.
        for op in ir.get_ops_of_type(module, linalg.MatmulOp):
            x = op.operands[0]
            if x.type.has_static_shape and x.type.element_type == i8():
                with ir.InsertionPoint(op):
                    op.operands[0] = bufferization.alloc_tensor(x.type, [], copy=x)
        passes(
            module,
            "func.func(linalg-fold-unit-extent-dims{use-rank-reducing-slices},"
            "linalg-generalize-named-ops,linalg-fuse-elementwise-ops,canonicalize,cse)",
        )
    # An exported tensor is an input port. Bufferization must not reuse it
    # as scratch storage just because the SSA value has reached its last use.
    readonly = ir.DictAttr.get({"bufferization.writable": ir.BoolAttr.get(False)})
    for fn in ir.get_ops_of_type(module, func.FuncOp):
        fn.arg_attrs = ir.ArrayAttr.get([readonly] * len(fn.arguments))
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
          fold-memref-alias-ops,lower-affine,canonicalize,cse,math-expand-ops{{ops=fpowi}},
          promote-buffers-to-stack{{max-alloc-size-in-bytes=4}},mem2reg,canonicalize,cse)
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
            module.operation.print(
                file=stream, print_generic_op_form=args.stage == "loops"
            )
