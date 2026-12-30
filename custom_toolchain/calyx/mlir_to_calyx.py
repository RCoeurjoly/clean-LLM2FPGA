"""Lower static, single-entry MLIR loops using the Calyx Python builder.

Combinational expressions stay wired to their SSA inputs. Memory accesses and
multi-cycle operations latch their results before control advances. The sole
sequential control thread can reuse one unit of each kind and width.
"""

import json
import math
import struct
import sys
from functools import cache
from pathlib import Path

from calyx import builder as cb
from calyx.py_ast import CompInst
from torch_mlir import ir
from torch_mlir.dialects import arith, func, memref, scf


def width(t):
    return 32 if isinstance(t, ir.IndexType) else t.width


def bits(value, size):
    if isinstance(value, float):
        return int.from_bytes(struct.pack({32: "<f", 64: "<d"}[size], value), "little")
    return value % (1 << size)


class Lower:
    def __init__(self, module, primitives):
        self.program = cb.Builder(emit_sourceloc=False)
        self.program.import_("primitives/binary_operators.futil")
        for unit in ("addFN", "mulFN", "compareFN", "intToFp", "fpToInt"):
            self.program.import_(f"primitives/float/{unit}.futil")
        self.program.import_(str(primitives / "math.futil"))
        self.main = self.program.component("main")
        self.values = {}
        self.shared = cache(self.cell)
        self.images = {}
        self.symbols = ir.SymbolTable(module.operation)
        (entry,) = (op for op in module.body.operations if isinstance(op, func.FuncOp))
        for arg in entry.arguments:
            self.memory(arg)
        control, ret = self.block(entry.entry_block)
        assert isinstance(ret, func.ReturnOp) and not ret.operands
        self.main.control += control

    def memory(self, value, init=None):
        size = math.prod(value.type.shape)
        w = width(value.type.element_type)
        name = f"mem_{len(self.images)}"
        addr = max(1, (size - 1).bit_length())
        bank = self.main.seq_mem_d1(name, w, size, addr, is_external=True)
        self.values[value] = bank, addr, w
        self.images[name] = {
            "size": size,
            "width": w,
            "data": None if init is None else [bits(x, w) for x in init],
        }

    def cell(self, name, params):
        return self.main.cell(
            self.main.generate_name(name), CompInst("std_" + name, list(params))
        )

    def comb(self, name, params, **ports):
        unit = self.cell(name, params)
        with self.main.continuous:
            for port, value in ports.items():
                unit[port] = value
        return unit.out

    def resize(self, value, src, dest, signed=False):
        if src == dest:
            return value
        kind = "slice" if src > dest else ("signext" if signed else "pad")
        return self.comb(kind, [src, dest], **{"in": value})

    def group(self):
        return self.main.group(self.main.generate_name("step"))

    def access(self, op):
        bank, addr, w = self.values[op.memref]
        address = 0
        if op.indices:
            (index,) = op.indices
            address = self.resize(self.values[index], width(index.type), addr)
        step = self.main.generate_name("step")
        if isinstance(op, memref.StoreOp):
            return self.main.mem_store_d1(bank, address, self.values[op.value], step)
        # A direct done-to-enable wire lets Calyx schedule reads statically.
        reg = self.main.reg(w)
        with self.main.group(step) as group:
            bank.addr0 = address
            bank.content_en = cb.HI
            bank.write_en = cb.LO
            bank.write_data = cb.const(w, 0)
            reg.in_ = bank.read_data
            reg.write_en = bank.done
            group.done = reg.done
        self.values[op.result] = reg.out
        return group

    def arithmetic(self, op, control):
        name = op.operation.name
        mode = getattr(op, "roundingmode", None)
        if mode is not None and mode.value != arith.RoundingMode.to_nearest_even:
            raise ValueError(f"unsupported rounding mode: {op}")
        args = [self.values[x] for x in op.operands]
        out = width(op.result.type)
        if name == "arith.constant":
            return cb.const(out, bits(op.literal_value, out))
        src = width(op.operands[0].type)
        if name == "arith.truncf" and isinstance(op.in_.owner.opview, arith.ConstantOp):
            return cb.const(out, bits(op.in_.owner.opview.literal_value, out))
        if name in ("arith.extsi", "arith.index_cast"):
            return self.resize(args[0], src, out, signed=True)
        if name in ("arith.extui", "arith.trunci", "arith.bitcast"):
            return self.resize(args[0], src, out)
        if name == "arith.select":
            return self.comb("mux", [out], cond=args[0], tru=args[1], fal=args[2])
        binary = {
            "arith.addi": "add",
            "arith.subi": "sub",
            "arith.andi": "and",
            "arith.ori": "or",
            "arith.xori": "xor",
            "arith.shli": "lsh",
            "arith.shrsi": "srsh",
            "arith.shrui": "rsh",
        }
        if name == "arith.cmpi":
            pred = arith.CmpIPredicate(op.predicate.value).name.lower()
            binary[name] = "neq" if pred == "ne" else pred.removeprefix("u")
        if name in binary:
            return self.comb(binary[name], [src], left=args[0], right=args[1])

        def run(unit_name, params, ports, result="out"):
            unit = self.shared(unit_name, tuple(params))
            reg = self.main.reg(out)
            data = unit[result] if isinstance(result, str) else result(unit)
            with self.group() as group:
                for port, value in ports.items():
                    unit[port] = value
                unit.go = ~unit.done @ cb.HI
                reg.in_ = data
                reg.write_en = unit.done
                group.done = reg.done
            control.append(group)
            return reg.out

        if name == "math.fma" and out in (32, 64):
            return run(
                "float_fma", [out], {"in0": args[0], "in1": args[1], "in2": args[2]}
            )
        right = args[1] if len(args) > 1 else cb.const(src, 0)
        pair = {"left": args[0], "right": right}
        if name == "arith.muli":
            return run("mult_pipe", [src], pair)
        if name in ("arith.divui", "arith.remui"):
            port = "out_quotient" if name == "arith.divui" else "out_remainder"
            return run("div_pipe", [src], pair, port)
        precision = out if name == "arith.sitofp" else src
        if precision != 32:
            raise ValueError(f"unsupported precision: {op}")
        fp = [8, 24, 32]
        if name == "arith.sitofp":
            return run("intToFp", [src, *fp], {"in": args[0], "signedIn": cb.HI})
        if name == "arith.fptosi":
            return run("fpToInt", [*fp, out], {"in": args[0], "signedOut": cb.HI})
        if name == "arith.cmpf":
            pred = arith.CmpFPredicate(op.predicate.value).name

            def comparison(unit):
                if pred in ("ULT", "UGT"):
                    return self.comb(
                        "or", [1], left=unit[pred[1:].lower()], right=unit.unordered
                    )
                return unit[
                    {"OEQ": "eq", "OLT": "lt", "OGT": "gt", "UNO": "unordered"}[pred]
                ]

            return run("compareFN", fp, dict(pair, signaling=cb.LO), comparison)
        inputs = dict(pair, control=cb.HI, roundingMode=cb.const(3, 0))
        if name in ("arith.addf", "arith.subf"):
            inputs["subOp"] = cb.HI if name == "arith.subf" else cb.LO
            return run("addFN", fp, inputs)
        if name == "arith.mulf":
            return run("mulFN", fp, inputs)
        if name in ("arith.divf", "math.sqrt"):
            inputs["sqrtOp"] = cb.HI if name == "math.sqrt" else cb.LO
            return run("divSqrtFN", fp, inputs)
        raise ValueError(f"unsupported operation: {op}")

    def loop(self, op, control):
        # The scf-for-to-while pass forwards each iteration's register tuple
        # unchanged through scf.condition. Latch all yields on one clock edge.
        before, after = op.before.blocks[0], op.after.blocks[0]
        regs = [self.main.reg(width(v.type)) for v in op.operands]

        def latch(values):
            with self.group() as group:
                for reg, value in zip(regs, values, strict=True):
                    reg.in_ = self.values[value]
                    reg.write_en = cb.HI
                group.done = regs[0].done
            return group

        control.append(latch(op.operands))
        for arguments in (before.arguments, after.arguments, op.results):
            for value, reg in zip(arguments, regs, strict=True):
                self.values[value] = reg.out
        prefix, cond = self.block(before)
        if prefix or list(cond.args) != list(before.arguments):
            raise ValueError(
                "expected a combinational loop bound with unchanged arguments"
            )
        body, end = self.block(after)
        body.append(latch(end.operands))
        control.append(cb.while_(self.values[cond.condition], body))

    def block(self, block):
        control = []
        for op in block.operations:
            if isinstance(op, (func.ReturnOp, scf.YieldOp, scf.ConditionOp)):
                return control, op
            if isinstance(op, scf.WhileOp):
                self.loop(op, control)
            elif isinstance(op, (memref.AllocOp, memref.AllocaOp)):
                self.memory(op.result)
            elif isinstance(op, memref.GetGlobalOp):
                self.memory(op.result, self.symbols[op.name.value].initial_value)
            elif isinstance(op, memref.ReinterpretCastOp):
                if (
                    list(op.static_offsets) != [0]
                    or list(op.static_strides) != [1]
                    or math.prod(op.source.type.shape)
                    != math.prod(op.result.type.shape)
                ):
                    raise ValueError(f"non-contiguous memory view: {op}")
                self.values[op.result] = self.values[op.source]
            elif isinstance(op, (memref.LoadOp, memref.StoreOp)):
                control.append(self.access(op))
            elif len(op.results) == 1:
                self.values[op.result] = self.arithmetic(op, control)
            else:
                raise ValueError(f"unsupported operation: {op}")
        raise ValueError("missing terminator")


if __name__ == "__main__":
    model, primitives, output = map(Path, sys.argv[1:])
    with ir.Context():
        lowered = Lower(ir.Module.parse(model.read_bytes()), primitives)
        (output / "model.futil").write_text(lowered.program.program.doc())
        (output / "memories.json").write_text(json.dumps(lowered.images))
