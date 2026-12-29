// Extract with: split-file repro.mlir cases

//--- offsets.mlir
// circt-opt --flatten-memref --canonicalize
// The first word of the second plane is word 4. Offset 8 wraps to 0 in RTL.
func.func @main(%m: memref<2x2x2xi32>) -> i32 {
  %z = arith.constant 0 : index
  %o = arith.constant 1 : index
  %v = memref.load %m[%o, %z, %z] : memref<2x2x2xi32>
  return %v : i32
}

//--- signed.mlir
// circt-opt --lower-scf-to-calyx
// The widening cast needs std_signext. With std_pad, -1 becomes 255.
func.func @main(%x: i8) -> i32 {
  %i = arith.index_cast %x : i8 to index
  %v = arith.index_cast %i : index to i32
  return %v : i32
}

//--- fma.mlir
// circt-opt --lower-scf-to-calyx=write-json=mem
// Unsupported FMA must fail even without memories. For future FMA support,
// (1 + 2^-23) * (1 - 2^-23) - 1 must give -2^-46 in one rounding.
func.func @main(%x: f32, %y: f32, %z: f32) -> f32 {
  %v = math.fma %x, %y, %z : f32
  return %v : f32
}

//--- infinity.mlir
// circt-opt --lower-scf-to-calyx | circt-translate --export-calyx
// The Calyx parser rejects -inf. The FP32 bits are 0xff800000.
func.func @main() -> f32 {
  %x = arith.constant 0xFF800000 : f32
  return %x : f32
}

//--- truncf.mlir
// circt-opt --lower-scf-to-calyx
// Round the inexact constant to FP32 (0x3727c5ac).
func.func @main() -> f32 {
  %c = arith.constant 1.0e-5 : f64
  %x = arith.truncf %c : f64 to f32
  return %x : f32
}

//--- view.mlir
// circt-opt --flatten-memref --canonicalize
// The flat argument already represents the entire view.
func.func @main(%m: memref<2x3xi32>, %i: index) -> i32 {
  %v = memref.reinterpret_cast %m to offset: [0], sizes: [6], strides: [1]
      : memref<2x3xi32> to memref<6xi32, strided<[1]>>
  %x = memref.load %v[%i] : memref<6xi32, strided<[1]>>
  return %x : i32
}
