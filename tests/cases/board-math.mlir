// One block of 2^20 consecutive FP32 bit patterns.
func.func @main(%x: memref<1048576xf32>, %t: memref<1048576xf32>, %e: memref<1048576xf32>) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %end = arith.constant 1048576 : index
  scf.for %i = %zero to %end step %one {
    %v = memref.load %x[%i] : memref<1048576xf32>
    %a = func.call @tanh_f32(%v) : (f32) -> f32
    %m = math.absf %v : f32
    %n = arith.negf %m : f32
    %b = func.call @exp_nonpositive(%n) : (f32) -> f32
    memref.store %a, %t[%i] : memref<1048576xf32>
    memref.store %b, %e[%i] : memref<1048576xf32>
  }
  return
}
