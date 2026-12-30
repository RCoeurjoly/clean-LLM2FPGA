// Adapted from SLEEF's sleefsimdsp.c and df.h at 5a1d179df9cf652951b59010a2d2075372d67f68.
// Copyright Naoki Shibata and contributors 2010 - 2024.
// Distributed under the Boost Software License, Version 1.0 (see LICENSE).
// The pinned PyTorch AVX2 kernels use expf_u10 and tanhf_u10. These scalar
// lanes only need the finite input ranges of attention and GELU.

func.func private @pow2(%q: i32) -> f32 {
  %bias = arith.constant 127 : i32
  %shift = arith.constant 23 : i32
  %biased = arith.addi %q, %bias : i32
  %bits = arith.shli %biased, %shift : i32
  %value = arith.bitcast %bits : i32 to f32
  return %value : f32
}

func.func private @exp_nonpositive(%input: f32) -> f32 {
  %one = arith.constant 1.0 : f32
  %limit = arith.constant -104.0 : f32
  %log2e = arith.constant 1.4426950408889634 : f32
  %hi = arith.constant -0.693145751953125 : f32
  %lo = arith.constant -1.428606765330187045e-06 : f32
  // Clamp before integer conversion. exp(-104) already rounds to +0.
  %underflow = arith.cmpf olt, %input, %limit : f32
  %x = arith.select %underflow, %limit, %input : f32
  %scaled = arith.mulf %x, %log2e : f32
  %q = math.roundeven %scaled : f32
  %r = math.fma %q, %hi, %x : f32
  %s = math.fma %q, %lo, %r : f32
  %c0 = arith.constant 0.000198527617612853646278381 : f32
  %c1 = arith.constant 0.00139304355252534151077271 : f32
  %c2 = arith.constant 0.00833336077630519866943359 : f32
  %c3 = arith.constant 0.0416664853692054748535156 : f32
  %c4 = arith.constant 0.166666671633720397949219 : f32
  %c5 = arith.constant 0.5 : f32
  %u1 = math.fma %c0, %s, %c1 : f32
  %u2 = math.fma %u1, %s, %c2 : f32
  %u3 = math.fma %u2, %s, %c3 : f32
  %u4 = math.fma %u3, %s, %c4 : f32
  %u5 = math.fma %u4, %s, %c5 : f32
  %square = arith.mulf %s, %s : f32
  %inc = math.fma %square, %u5, %s : f32
  %base = arith.addf %one, %inc : f32
  // For -150 <= k <= 0, both factors and the first product are normal.
  %offset = arith.constant 64 : i32
  %scale = arith.constant 0x1F800000 : f32  // 2^-64
  %k = arith.fptosi %q : f32 to i32
  %b = arith.addi %k, %offset : i32
  %factor = func.call @pow2(%b) : (i32) -> f32
  %partial = arith.mulf %base, %scale : f32
  %result = arith.mulf %partial, %factor : f32
  return %result : f32
}

// Each pair represents a leading float and the rounding error carried into
// the next operation. The order of these additions is significant.
func.func private @fast_sum(%x: f32, %xl: f32, %y: f32, %yl: f32) -> (f32, f32) {
  %s = arith.addf %x, %y : f32
  %d = arith.subf %x, %s : f32
  %err = arith.addf %d, %y : f32
  %low = arith.addf %err, %xl : f32
  %tail = arith.addf %low, %yl : f32
  return %s, %tail : f32, f32
}

func.func private @product(%x: f32, %xl: f32, %y: f32, %yl: f32) -> (f32, f32) {
  %p = arith.mulf %x, %y : f32
  %neg = arith.negf %p : f32
  %err = math.fma %x, %y, %neg : f32
  %low = math.fma %xl, %y, %err : f32
  %tail = math.fma %x, %yl, %low : f32
  return %p, %tail : f32, f32
}

func.func private @inverse(%x: f32, %xl: f32) -> (f32, f32) {
  %one = arith.constant 1.0 : f32
  %inv = arith.divf %one, %x : f32
  %neg = arith.negf %inv : f32
  %r = math.fma %x, %neg, %one : f32
  %residual = math.fma %xl, %neg, %r : f32
  return %inv, %residual : f32, f32
}

func.func private @tanh_f32(%input: f32) -> f32 {
  // Adding -0 preserves either sign of zero, so MLIR can fold it away.
  %zero = arith.constant -0.0 : f32
  %one = arith.constant 1.0 : f32
  %limit = arith.constant 8.664339742 : f32
  %log2e = arith.constant 1.4426950408889634 : f32
  %hi = arith.constant -0.693145751953125 : f32
  %lo = arith.constant -1.428606765330187045e-06 : f32
  %mag = math.absf %input : f32
  %sat = arith.cmpf ogt, %mag, %limit : f32
  %x = arith.select %sat, %zero, %mag : f32
  %scaled = arith.mulf %x, %log2e : f32
  %q = math.roundeven %scaled : f32
  // q is 0..12. q * hi and its cancellation with x are exact.
  %r = math.fma %q, %hi, %x : f32
  %b = arith.mulf %q, %lo : f32
  // Even when |r| < |b|, r is a multiple of the coarser input ULP.
  %s, %sl = func.call @fast_sum(%r, %zero, %b, %zero) : (f32, f32, f32, f32) -> (f32, f32)
  %c0 = arith.constant 0.1980960224e-3 : f32
  %c1 = arith.constant 0.1394256484e-2 : f32
  %c2 = arith.constant 0.8333456703e-2 : f32
  %c3 = arith.constant 0.4166637361e-1 : f32
  %c4 = arith.constant 0.166666659414234244790680580464 : f32
  %c5 = arith.constant 0.5 : f32
  %u1 = math.fma %c0, %s, %c1 : f32
  %u2 = math.fma %u1, %s, %c2 : f32
  %u = math.fma %u2, %s, %c3 : f32
  // |s| < 0.347 keeps the larger addend first in each fast_sum.
  %t0, %l0 = func.call @product(%s, %sl, %u, %zero) : (f32, f32, f32, f32) -> (f32, f32)
  %t1, %l1 = func.call @fast_sum(%c4, %zero, %t0, %l0) : (f32, f32, f32, f32) -> (f32, f32)
  %t2, %l2 = func.call @product(%s, %sl, %t1, %l1) : (f32, f32, f32, f32) -> (f32, f32)
  %t3, %l3 = func.call @fast_sum(%c5, %zero, %t2, %l2) : (f32, f32, f32, f32) -> (f32, f32)
  %sq = arith.mulf %s, %s : f32
  %nsq = arith.negf %sq : f32
  %err = math.fma %s, %s, %nsq : f32
  %twice = arith.addf %s, %s : f32
  %tail = math.fma %twice, %sl, %err : f32
  %t4, %l4 = func.call @product(%sq, %tail, %t3, %l3) : (f32, f32, f32, f32) -> (f32, f32)
  %tails = arith.addf %sl, %l4 : f32
  %t5, %l5 = func.call @fast_sum(%s, %zero, %t4, %tails) : (f32, f32, f32, f32) -> (f32, f32)
  %t, %tl = func.call @fast_sum(%one, %zero, %t5, %l5) : (f32, f32, f32, f32) -> (f32, f32)
  %k = arith.fptosi %q : f32 to i32
  %scale = func.call @pow2(%k) : (i32) -> f32
  %d = arith.mulf %t, %scale : f32
  %dl = arith.mulf %tl, %scale : f32
  // (exp(x) - exp(-x)) / (exp(x) + exp(-x)), retaining the division residual.
  %e, %res = func.call @inverse(%d, %dl) : (f32, f32) -> (f32, f32)
  %el = arith.mulf %e, %res : f32
  %ne = arith.negf %e : f32
  %nel = arith.negf %el : f32
  %num, %nl = func.call @fast_sum(%d, %dl, %ne, %nel) : (f32, f32, f32, f32) -> (f32, f32)
  %den, %low = func.call @fast_sum(%d, %dl, %e, %el) : (f32, f32, f32, f32) -> (f32, f32)
  %inv, %v = func.call @inverse(%den, %low) : (f32, f32) -> (f32, f32)
  %ratio = arith.mulf %num, %inv : f32
  %neg = arith.negf %ratio : f32
  %rounding = math.fma %inv, %num, %neg : f32
  %partial = math.fma %nl, %inv, %rounding : f32
  %delta = math.fma %ratio, %v, %partial : f32
  %y = arith.addf %ratio, %delta : f32
  %bounded = arith.select %sat, %one, %y : f32
  %result = math.copysign %bounded, %input : f32
  return %result : f32
}
