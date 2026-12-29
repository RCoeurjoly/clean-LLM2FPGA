"""Emit MLIR for one TinyStories token step, including KV cache updates and argmax."""

import json
import sys
from pathlib import Path

from torch_mlir import ir
from torch_mlir.dialects import arith, func, memref, scf


def index(value):
    return arith.constant(ir.IndexType.get(), value)


def counted(n, init, body):
    loop = scf.ForOp(index(0), index(n), index(1), init)
    with ir.InsertionPoint(loop.body):
        scf.yield_(body(*loop.body.arguments) or [])
    return loop.results


def kernel(module, path, symbol):
    source = ir.Module.parse(path.read_bytes())
    main = ir.SymbolTable(source.operation)["main"]
    main.attributes["sym_name"] = ir.StringAttr.get(symbol)
    main.attributes["sym_visibility"] = ir.StringAttr.get("private")
    with ir.InsertionPoint(module.body):
        for op in list(source.body.operations):
            op.operation.clone()
    return ir.SymbolTable(module.operation)[symbol].opview


def layer_view(bank, layer, target):
    """Drop the leading layer dimension, retaining the physical strides."""
    shape = list(target.shape)
    strides, _ = bank.type.get_strides_and_offset()
    layout = ir.StridedLayoutAttr.get(
        ir.ShapedType.get_dynamic_stride_or_offset(), strides[1:]
    )
    view_type = ir.MemRefType.get(shape, target.element_type, layout)
    view = memref.subview(
        bank,
        [layer] + [0] * len(shape),
        [1] + shape,
        [1] * (len(shape) + 1),
        result_type=view_type,
    )
    return memref.cast(target, view)


def build(module, decoder, projection, config):
    width, layers, rows = (
        config[k] for k in ("hidden_size", "num_layers", "vocab_size")
    )
    n = width // 4
    i8, i32, i36 = map(ir.IntegerType.get_signless, (8, 32, 36))
    f32 = ir.F32Type.get()
    buf = ir.MemRefType.get
    args = list(decoder.type.inputs)
    if len(args) != 30 or width < 32 or width % 4 or layers < 1:
        raise ValueError("unexpected decoder signature or checkpoint dimensions")
    context = args[3].shape[0]
    ports = [
        buf([2], i32),
        buf([1], i32),
        buf([rows, n], i36),
        buf([context, width], f32),
    ]
    ports += [buf([layers, *p.shape], p.element_type) for p in args[4:-5]]

    @func.FuncOp.from_py_func(*ports, name="main")
    def step(request, winner, vocab, positions, *banks):
        def scratch(t):
            return memref.alloc(buf(t.shape, t.element_type), [], [])

        hidden, codes, scale, mask = map(scratch, args[:4])
        output, key, value, q, act = map(scratch, args[-5:])
        words, packed, score = map(
            scratch, [projection.type.inputs[i] for i in (0, 2, 4)]
        )
        zero = index(0)
        init = arith.constant(i32, 0)
        token = arith.index_cast(ir.IndexType.get(), memref.load(request, [zero]))
        pos = memref.load(request, [index(1)])
        position = arith.index_cast(ir.IndexType.get(), pos)

        def read_row(row):
            # Each 36-bit word holds four INT8 codes and a scale nibble.
            def word(i, prev):
                data = memref.load(vocab, [row, i])
                memref.store(arith.trunci(i32, data), words, [i])
                high = arith.shrui(data, arith.constant(i36, 32))
                return [
                    arith.ori(
                        arith.shli(prev, arith.constant(i32, 4)),
                        arith.trunci(i32, high),
                    )
                ]

            (bits,) = counted(n, [init], word)
            memref.store(arith.bitcast(f32, bits), scale, [zero])

        def init_mask(i):
            memref.store(arith.subi(arith.index_cast(i32, i), pos), mask, [i])

        def init_hidden(i):
            memref.store(memref.load(positions, [position, i]), hidden, [i])

        def lanes(i):
            base = arith.muli(index(4), i)
            for k in range(4):
                yield arith.addi(base, index(k)), arith.constant(i32, 8 * k)

        def unpack(i):
            data = memref.load(words, [i])
            for col, shift in lanes(i):
                memref.store(arith.trunci(i8, arith.shrui(data, shift)), codes, [col])

        def layer(l):
            inputs = [
                memref.cast(t, v)
                for t, v in zip(args[:4], [hidden, codes, scale, mask])
            ]
            inputs.extend(
                layer_view(bank, l, t)
                for bank, t in zip(banks, args[4:-5], strict=True)
            )
            inputs.extend(
                memref.cast(t, v)
                for t, v in zip(args[-5:], [output, key, value, q, act])
            )
            func.CallOp(decoder, inputs)

            def update(i):
                memref.store(memref.load(output, [i]), hidden, [i])
                memref.store(arith.constant(i8, 0), codes, [i])
                for cache, new in zip(banks[:2], [key, value]):
                    memref.store(memref.load(new, [i]), cache, [l, position, i])

            counted(width, [], update)

        def pack(i):
            data = init
            for col, shift in lanes(i):
                byte = arith.extui(i32, memref.load(q, [col]))
                data = arith.ori(data, arith.shli(byte, shift))
            memref.store(data, packed, [i])

        def scan(row, best, previous):
            read_row(row)
            func.CallOp(projection, [packed, act, words, scale, score])
            logit = memref.load(score, [zero])
            wins = arith.cmpf(arith.CmpFPredicate.OGT, logit, best)
            return [
                arith.select(wins, logit, best),
                arith.select(wins, arith.index_cast(i32, row), previous),
            ]

        counted(context, [], init_mask)
        counted(width, [], init_hidden)
        read_row(token)
        counted(n, [], unpack)
        counted(layers, [], layer)
        counted(n, [], pack)
        _, best = counted(rows, [arith.constant(f32, float("-inf")), init], scan)
        memref.store(best, winner, [zero])


if __name__ == "__main__":
    config, model, head, output = map(Path, sys.argv[1:])
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        decoder = kernel(module, model, "decoder")
        projection = kernel(module, head, "projection")
        with ir.InsertionPoint(module.body):
            build(module, decoder, projection, json.loads(config.read_bytes()))
        module.operation.verify()
        output.write_text(str(module))
