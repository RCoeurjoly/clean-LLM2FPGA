"""Emit MLIR for one TinyStories token step, including KV cache updates and argmax."""

import json
import sys
from pathlib import Path

from torch_mlir import ir
from torch_mlir.dialects import arith, func, memref, scf

index = arith.ConstantOp.create_index


def kernel(module, path, symbol):
    source = ir.Module.parseFile(str(path))
    main = ir.SymbolTable(source.operation)["main"].opview
    main.sym_name = ir.StringAttr.get(symbol)
    main.sym_visibility = ir.StringAttr.get("private")
    for op in list(source.body.operations):
        module.body.append(op)
    return main


def decoder_operand(t, buf, layer):
    if buf.type.rank == t.rank:
        return memref.cast(t, buf)
    # Drop the layer dimension. SSA unit strides match the fully dynamic
    # decoder layout and fold back to static strides once the call inlines.
    return memref.subview(
        buf,
        [layer] + [0] * t.rank,
        [1, *t.shape],
        [index(1)] * buf.type.rank,
        result_type=t,
    )


def build(decoder, projection, config):
    width = config["hidden_size"]
    layers = config["num_layers"]
    rows = config["vocab_size"]
    n = width // 4
    i8, i32, i36 = map(ir.IntegerType.get_signless, (8, 32, 36))
    f32 = ir.F32Type.get()
    buf = ir.MemRefType.get
    args = decoder.type.inputs
    if len(args) != 30 or width < 32 or width % 4 or layers < 1:
        raise ValueError("unexpected decoder signature or checkpoint dimensions")
    context = args[3].shape[0]

    @func.func(
        buf([2], i32),
        buf([1], i32),
        buf([rows, n], i36),
        buf([context, width], f32),
        *(buf([layers, *p.shape], p.element_type) for p in args[4:-5]),
    )
    def main(request, winner, vocab, positions, *banks):
        def scratch(t):
            return memref.alloc(buf(t.shape, t.element_type), [], [])

        inputs = list(map(scratch, args[:4]))
        outputs = list(map(scratch, args[-5:]))
        hidden, codes, scale, mask = inputs
        output, key, value, q, act = outputs
        words, packed, score = map(scratch, projection.type.inputs[::2])
        zero = index(0)
        init = arith.constant(i32, 0)
        token = arith.index_cast(ir.IndexType.get(), memref.load(request, [zero]))
        pos = memref.load(request, [index(1)])
        position = arith.index_cast(ir.IndexType.get(), pos)

        def read_row(row):
            # Each 36-bit word holds four INT8 codes and a scale nibble.
            for i, prev, bits in scf.for_(n, iter_args=[init]):
                data = memref.load(vocab, [row, i])
                memref.store(arith.trunci(i32, data), words, [i])
                high = arith.shrui(data, arith.constant(i36, 32))
                shifted = arith.shli(prev, arith.constant(i32, 4))
                scf.yield_([arith.ori(shifted, arith.trunci(i32, high))])
            memref.store(arith.bitcast(f32, bits), scale, [zero])

        def lanes(i):
            base = arith.muli(index(4), i)
            for k in range(4):
                yield arith.addi(base, index(k)), arith.constant(i32, 8 * k)

        for i in scf.for_(context):
            memref.store(arith.subi(arith.index_cast(i32, i), pos), mask, [i])
            scf.yield_([])

        for i in scf.for_(width):
            memref.store(memref.load(positions, [position, i]), hidden, [i])
            scf.yield_([])

        read_row(token)
        for i in scf.for_(n):
            data = memref.load(words, [i])
            for col, shift in lanes(i):
                memref.store(arith.trunci(i8, arith.shrui(data, shift)), codes, [col])
            scf.yield_([])

        for layer in scf.for_(layers):
            pairs = zip(args, [*inputs, *banks, *outputs], strict=True)
            func.CallOp(decoder, [decoder_operand(t, b, layer) for t, b in pairs])
            for i in scf.for_(width):
                memref.store(memref.load(output, [i]), hidden, [i])
                memref.store(arith.constant(i8, 0), codes, [i])
                for cache, new in zip(banks[:2], [key, value]):
                    memref.store(memref.load(new, [i]), cache, [layer, position, i])
                scf.yield_([])
            scf.yield_([])

        for i in scf.for_(n):
            data = init
            for col, shift in lanes(i):
                byte = arith.extui(i32, memref.load(q, [col]))
                data = arith.ori(data, arith.shli(byte, shift))
            memref.store(data, packed, [i])
            scf.yield_([])

        start = [arith.constant(f32, float("-inf")), init]
        for row, (best, previous), (_, best_id) in scf.for_(rows, iter_args=start):
            read_row(row)
            func.CallOp(projection, [packed, act, words, scale, score])
            logit = memref.load(score, [zero])
            wins = arith.cmpf(arith.CmpFPredicate.OGT, logit, best)
            next_best = arith.select(wins, logit, best)
            next_id = arith.select(wins, arith.index_cast(i32, row), previous)
            scf.yield_([next_best, next_id])
        memref.store(best_id, winner, [zero])


if __name__ == "__main__":
    config, model, head, output = map(Path, sys.argv[1:])
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        decoder = kernel(module, model, "decoder")
        projection = kernel(module, head, "projection")
        with ir.InsertionPoint(module.body):
            build(decoder, projection, json.loads(config.read_bytes()))
        module.operation.verify()
        output.write_text(module.operation.get_asm(print_generic_op_form=True))
