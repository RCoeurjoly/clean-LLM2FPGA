"""Schedule the exported block and row projection for one token in MLIR."""

from contextlib import contextmanager
import json
from pathlib import Path
import sys

from torch_mlir import ir
from torch_mlir.dialects import arith, func, memref, scf
from torch_mlir.dialects.memref import load, store


def integer(bits):
    return ir.IntegerType.get_signless(bits)


def number(value, bits=32):
    return arith.constant(integer(bits), value)


def index(value):
    return arith.constant(ir.IndexType.get(), value)


def buffer(size, element):
    return memref.alloc(ir.MemRefType.get([size], element), [], [])


@contextmanager
def loop(size):
    op = scf.ForOp(index(0), index(size), index(1))
    with ir.InsertionPoint(op.body):
        yield op.induction_variable
        scf.YieldOp([])


def inline(kernel, args, layer=None):
    """Make bank selection part of each load, without copying a layer."""
    for arg, value in zip(kernel.entry_block.arguments, args, strict=True):
        if arg.type == value.type:
            arg.replace_all_uses_with(value)
            continue
        if layer is None or value.type != bank(arg, ir.MemRefType(value.type).shape[0]):
            raise ValueError(f"unexpected operand {arg.type} for {value.type}")
        for use in list(arg.uses):
            op = use.owner
            if op.name != "memref.load":
                raise ValueError("expected read-only layer parameters")
            with ir.InsertionPoint(op):
                result = load(value, [layer, *list(op.operands)[1:]])
                op.result.replace_all_uses_with(result)
            op.erase()
    for op in list(kernel.entry_block.operations)[:-1]:
        op.operation.detach_from_parent()
        ir.InsertionPoint.current.insert(op)
    kernel.erase()


def bank(arg, layers):
    t = ir.MemRefType(arg.type)
    return ir.MemRefType.get([layers, *t.shape], t.element_type)


def compose(module, projection, config):
    decoder = list(module.body.operations)[-1]
    decoder.attributes["sym_name"] = ir.StringAttr.get("decoder")
    inputs = decoder.entry_block.arguments
    width, layers = config["hidden_size"], config["num_layers"]
    row_words = width // 4
    if ir.MemRefType(inputs[0].type).shape != [width] or width % 4 or layers < 1:
        raise ValueError("decoder does not match the checkpoint geometry")
    i32, f32 = integer(32), ir.F32Type.get()
    interface = [
        ir.MemRefType.get([2], i32),  # token, position
        ir.MemRefType.get([1], i32),  # greedy successor
        ir.MemRefType.get([50257, row_words], integer(36)),
        ir.MemRefType.get([32, width], f32),
        *(bank(arg, layers) for arg in inputs[4:25]),
    ]
    with ir.InsertionPoint(module.body):
        main = func.FuncOp("main", (interface, []))
    body = main.add_entry_block()
    request, prediction, vocab, positions, keys, values, *weights = body.arguments
    with ir.InsertionPoint(body):
        zero = index(0)
        token = arith.index_cast(ir.IndexType.get(), load(request, [zero]))
        pos = load(request, [index(1)])
        position = arith.index_cast(ir.IndexType.get(), pos)
        hidden, codes, scale, mask, *outputs = [
            memref.alloc(arg.type, [], []) for arg in [*inputs[:4], *inputs[25:]]
        ]
        next_hidden, key, value, q, act_scale = outputs
        with loop(32) as i:
            store(arith.subi(arith.index_cast(i32, i), pos), mask, [i])
        with loop(width) as i:
            store(load(positions, [position, i]), hidden, [i])

        # A word holds four signed bytes. The last eight high nibbles give
        # the scale in most-significant first order.
        scale_bits = buffer(1, i32)
        words = buffer(row_words, i32)

        def read_row(row):
            store(number(0), scale_bits, [zero])
            with loop(row_words) as j:
                w = load(vocab, [row, j])
                store(arith.trunci(i32, w), words, [j])
                nibble = arith.trunci(i32, arith.shrui(w, number(32, 36)))
                prev = arith.shli(load(scale_bits, [zero]), number(4))
                store(arith.ori(prev, nibble), scale_bits, [zero])
            store(arith.bitcast(f32, load(scale_bits, [zero])), scale, [zero])

        read_row(token)
        with loop(row_words) as j:
            word = load(words, [j])
            for lane in range(4):
                i = arith.addi(arith.muli(j, index(4)), index(lane))
                byte = arith.shrui(word, number(8 * lane))
                store(arith.trunci(integer(8), byte), codes, [i])
        with loop(layers) as layer:
            inline(
                decoder,
                [hidden, codes, scale, mask, keys, values, *weights, *outputs],
                layer,
            )
            with loop(width) as i:
                store(load(next_hidden, [i]), hidden, [i])
                store(number(0, 8), codes, [i])
                store(load(key, [i]), keys, [layer, position, i])
                store(load(value, [i]), values, [layer, position, i])

        packed = buffer(row_words, i32)
        with loop(row_words) as j:
            word = number(0)
            for lane in range(4):
                i = arith.addi(arith.muli(j, index(4)), index(lane))
                byte = arith.extui(i32, load(q, [i]))
                word = arith.ori(word, arith.shli(byte, number(8 * lane)))
            store(word, packed, [j])
        score, best = buffer(1, f32), buffer(1, f32)
        store(arith.constant(f32, float("-inf")), best, [zero])
        store(number(0), prediction, [zero])
        with loop(50257) as row:
            read_row(row)
            inline(projection, [packed, act_scale, words, scale, score])
            x, y = load(score, [zero]), load(best, [zero])
            wins = arith.cmpf(arith.CmpFPredicate.OGT, x, y)
            store(arith.select(wins, x, y), best, [zero])
            winner = arith.select(
                wins, arith.index_cast(i32, row), load(prediction, [zero])
            )
            store(winner, prediction, [zero])
        func.ReturnOp([])
    module.operation.verify()


if __name__ == "__main__":
    block, head, config, output = map(Path, sys.argv[1:])
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(block.read_text())
        projection = ir.Module.parse(head.read_text())
        compose(
            module, list(projection.body.operations)[0], json.loads(config.read_text())
        )
        output.write_text(str(module))
