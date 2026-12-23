from contextlib import chdir
import json
import math
import os
from pathlib import Path
import subprocess
import struct
import tempfile
import unittest


def case(name):
    return (Path(__file__).parent / "cases" / f"{name}.mlir").read_text()


def float_bits(x):
    return int.from_bytes(struct.pack("<f", x), "little")


def float_pairs(values, operation, input_width=32, output_width=32):
    formats = {32: struct.Struct("<f"), 64: struct.Struct("<d")}
    source, target = formats[input_width], formats[output_width]
    pairs = []
    for value in values:
        encoded = source.pack(value)
        # Evaluate the reference on exactly the value the hardware receives.
        expected = target.pack(operation(source.unpack(encoded)[0]))
        pairs.append(
            (int.from_bytes(encoded, "little"), int.from_bytes(expected, "little"))
        )
    return pairs


class ArithmeticTests(unittest.TestCase):
    def run_tool(self, *command, source=None, error=None):
        result = subprocess.run(
            command, input=source, capture_output=True, text=True, timeout=60
        )
        if error is not None:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def check(self, source, pairs, input_width, output_width, ulps=0, synthesize=False):
        widths = input_width if isinstance(input_width, tuple) else (input_width,)
        with tempfile.TemporaryDirectory() as temporary, chdir(temporary):
            source = self.run_tool(
                os.environ["CALYX_OPT"],
                "--prepare-calyx-math",
                "--prepare-calyx-arithmetic",
                source=source,
            )
            source = self.run_tool(
                os.environ["MLIR_OPT"],
                "--arith-expand",
                source=source,
            )
            library = Path(os.environ["CALYX_LIBRARY"])
            declarations = (library / "primitives/float/declarations.mlir").read_text()
            lowered = self.run_tool(
                os.environ["CALYX_OPT"],
                "--lower-scf-to-calyx=top-level-function=main write-json=memory",
                "--symbol-dce",
                source=source.replace("module {", "module {\n" + declarations, 1),
            )
            program = self.run_tool(
                os.environ["CALYX_TRANSLATE"], "--export-calyx", source=lowered
            )
            Path("main.futil").write_text(program)
            self.run_tool(
                os.environ["CALYX"],
                "main.futil",
                "-b",
                "verilog",
                "-l",
                os.environ["CALYX_LIBRARY"],
                "--synthesis",
                "--disable-verify",
                "-x",
                "cell-share:bounds=1,-1,-1",
                "-o",
                "main.sv",
            )
            rtl = "main.sv"
            if synthesize:
                self.run_tool(
                    os.environ["YOSYS"],
                    "-Q",
                    "-T",
                    "-p",
                    "read_verilog -sv main.sv; hierarchy -check -top main; proc; "
                    "flatten; opt_clean; check -assert; write_verilog -noattr lowered.sv",
                )
                rtl = "lowered.sv"
            initialize = []
            if Path("memory.json").exists():
                for name, memory in json.loads(Path("memory.json").read_text()).items():
                    width = memory["format"]["width"]
                    for index, value in enumerate(memory["data"]):
                        bits = float_bits(value)
                        initialize.append(f"dut.{name}.mem[{index}]={width}'h{bits:x};")
            calls = []
            for value, expected in pairs:
                limit = ulps
                if output_width == 32 and expected & 0x7F800000 == 0x7F800000:
                    limit = 0
                values = value if isinstance(value, tuple) else (value,)
                assign = "".join(
                    f"in{i}={width}'h{v:x};"
                    for i, (v, width) in enumerate(zip(values, widths, strict=True))
                )
                calls.append(f"""{assign}go=1;cycles=0;
                  while(done!==1 && cycles<1000) begin @(negedge clk);cycles=cycles+1;end
                  if(done!==1 || (^out0===1'bx) || (out0>{output_width}'h{expected:x} ?
                    out0-{output_width}'h{expected:x} :
                    {output_width}'h{expected:x}-out0)>{limit})
                    $fatal(1,"input=%h output=%h expected={expected:x}",in0,out0);
                  go=0;repeat(4)@(negedge clk);""")
            Path("tb.sv").write_text(f"""module tb;
              reg clk=0,reset=1,go=0;
              {"".join(f"reg[{w - 1}:0]in{i}=0;" for i, w in enumerate(widths))}
              wire done;wire[{output_width - 1}:0]out0;integer cycles;
              main dut(.*);always #5 clk=~clk;
              initial begin {"".join(initialize)}repeat(3)@(negedge clk);reset=0;
                {"".join(calls)}
                $display("PASS arithmetic {len(pairs)}");$finish;end endmodule""")
            self.run_tool(
                os.environ["IVERILOG"], "-g2012", "-s", "tb", "-o", "sim", "tb.sv", rtl
            )
            print(self.run_tool(os.environ["VVP"], "sim").strip())

    def test_model_boolean_to_float(self):
        self.check(case("boolean-to-float"), [(0, 0), (1, 0x3F800000)] * 2, 1, 32)

    def test_model_minimum_and_maximum(self):
        neg_zero, nan, inf = 0x80000000, 0x7FC00000, 0x7F800000
        one, neg_one = 0x3F800000, 0xBF800000
        # Keep each input pair together with its bit-exact min and max.
        cases = [
            ((0, neg_zero), neg_zero, 0),
            ((neg_zero, 0), neg_zero, 0),
            ((one, neg_one), neg_one, one),
            ((neg_one, one), neg_one, one),
            ((inf, one), one, inf),
            ((nan, one), nan, nan),
            ((one, nan), nan, nan),
        ]
        for index, name in enumerate(("minimum", "maximum"), start=1):
            with self.subTest(name=name):
                pairs = [(row[0], row[index]) for row in cases]
                self.check(case(name), pairs, (32, 32), 32)

    def test_model_float_format_conversions(self):
        values = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            1.0000000596046448,
            1.0000001788139343,
            1e-40,
            1e-30,
            3.4028234663852886e38,
            float("inf"),
            -float("inf"),
        ]
        for name, src, dst in [("extend", 32, 64), ("truncate", 64, 32)]:
            with self.subTest(name=name):
                pairs = float_pairs(values, float, src, dst)
                self.check(case(f"{name}-float"), pairs, src, dst)

    def test_checkpoint_value_reaches_rtl(self):
        for name in ("resource-weight", "resource-copy"):
            with self.subTest(name=name):
                source = case(name)
                if name == "resource-copy":
                    # The isolated fixture needs Linalg loaded explicitly.
                    source = self.run_tool(
                        os.environ["TORCH_OPT"],
                        "--convert-torch-to-linalg",
                        "--refback-munge-memref-copy",
                        source=source,
                    )
                    source = self.run_tool(
                        os.environ["MLIR_OPT"],
                        "--convert-linalg-to-loops",
                        "--lower-affine",
                        source=source,
                    )
                self.check(source, [(0, 0x3F8CD1EC)], 1, 32)

    def test_model_rounding_to_nearest_even(self):
        # Adding 0.5 first would incorrectly round the FP32 neighbor below 0.5.
        magnitudes = (0.0, 0.1, 0.5 - 2**-25, 0.5, 1.5, 2.5, 3.7, 1e20, math.inf)
        values = [signed for x in magnitudes for signed in (x, -x)]

        def round_even(value):
            return math.copysign(round(value), value) if math.isfinite(value) else value

        for width in (32, 64):
            with self.subTest(width=width):
                pairs = float_pairs(values, round_even, width, width)
                self.check(case(f"round{width}"), pairs, width, width)

    def test_model_reciprocal_sqrt(self):
        values = [0.0, 1.0, 4.0, 0.25, 1e-10, 1e10, float("inf")]
        pairs = float_pairs(values, lambda x: 1 / math.sqrt(x) if x else float("inf"))
        self.check(case("reciprocal-sqrt"), pairs, 32, 32, ulps=2, synthesize=True)

    def test_model_exp_and_tanh(self):
        positive = [0.0, 1e-8, 0.1, 2.0, 10.0, 20.0, 80.0]
        values = [-x for x in reversed(positive)] + positive
        for name, function in [("exp", math.exp), ("tanh", math.tanh)]:
            pairs = float_pairs(values, function)
            if name == "exp":
                pairs += [(0xC2C80000, 0), (0xFF800000, 0), (0x7F800000, 0x7F800000)]
            with self.subTest(name=name):
                self.check(case(name), pairs, 32, 32, ulps=4)

    def test_board_exp_and_tanh_match_aten_bits(self):
        import torch

        # Use full AVX2 vectors, including saturation, signed zeros and the
        # subnormal tail of the nonpositive softmax exponential.
        magnitudes = torch.tensor(
            [
                0.0,
                1e-40,
                1e-8,
                0.1,
                0.5,
                1.0,
                2.0,
                8.664339742,
                8.665,
                20.0,
                80.0,
                88.0,
                100.0,
                104.0,
                105.0,
                torch.finfo(torch.float32).max,
            ]
        )
        signed = torch.cat((-magnitudes, magnitudes))
        library = Path(os.environ["SLEEF_MLIR"]).read_text()
        for name, inputs, outputs in [
            ("exp_nonpositive", -magnitudes, torch.exp(-magnitudes)),
            ("tanh_f32", signed, torch.tanh(signed)),
        ]:
            with self.subTest(name=name):
                source = self.run_tool(
                    os.environ["MLIR_OPT"],
                    "--inline",
                    "--canonicalize",
                    "--cse",
                    source=library
                    + f"""
                    func.func @main(%x: f32) -> f32 {{
                      %y = func.call @{name}(%x) : (f32) -> f32
                      return %y : f32
                    }}""",
                )
                pairs = [
                    (float_bits(x), float_bits(y))
                    for x, y in zip(inputs, outputs, strict=True)
                ]
                self.check(source, pairs, 32, 32)

    def test_polynomial_fma_is_fused(self):
        a, b, c = 1 + 2**-23, 1 - 2**-23, -1.0
        cases = [
            ((a, b, c), -(2**-46)),
            ((2.0, 3.0, -1.0), 5.0),
            ((0.0, 2.0, -0.0), 0.0),
        ]
        pairs = [
            (tuple(map(float_bits, args)), float_bits(value)) for args, value in cases
        ]
        self.check(case("fma"), pairs, (32, 32, 32), 32)

    def test_backend_rejects_unsupported_rounding(self):
        lower = "--lower-scf-to-calyx=top-level-function=main"
        self.run_tool(
            os.environ["CALYX_OPT"],
            lower,
            source=case("truncate-float").replace(
                "%arg0 : f64 to f32", "%arg0 upward : f64 to f32"
            ),
            error="unsupported floating-point rounding mode",
        )
        self.run_tool(
            os.environ["CALYX_OPT"],
            lower + " write-json=memory",
            source=case("round64").replace("math.roundeven", "math.round"),
            error="Unhandled operation",
        )

    def test_missing_primitive_is_a_diagnostic(self):
        self.run_tool(
            os.environ["CALYX_OPT"],
            "--lower-scf-to-calyx=top-level-function=main",
            source=case("fma"),
            error="expected public hw.module.extern @std_float_fma",
        )


if __name__ == "__main__":
    unittest.main()
