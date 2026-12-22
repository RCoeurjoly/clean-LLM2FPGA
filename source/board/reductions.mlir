// FP32 accumulation order of ATen's AVX2 kernels, specialized to TinyStories-1M.
// See aten/src/ATen/native/cpu/{moments_utils.h,layer_norm_kernel.cpp,SoftMaxKernel.cpp}.
// Keep the two Welford updates fused. A one-ulp difference can change an INT8 code.
func.func private @layer_norm(%x: tensor<1x1x64xf32>, %weight: tensor<64xf32>,
    %bias: tensor<64xf32>, %epsilon: f64) -> tensor<1x1x64xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %width = arith.constant 64.0 : f32
  %mean, %m2 = scf.for %lane = %c0 to %c8 step %c1
      iter_args(%m = %zero, %v = %zero) -> (f32, f32) {
    %avg, %var = scf.for %j = %c0 to %c8 step %c1
        iter_args(%a = %zero, %s = %zero) -> (f32, f32) {
      %col = affine.apply affine_map<(d0,d1) -> (d0 * 8 + d1)>(%j, %lane)
      %sample = tensor.extract %x[%c0, %c0, %col] : tensor<1x1x64xf32>
      %n = arith.addi %j, %c1 : index
      %i = arith.index_cast %n : index to i32
      %count = arith.sitofp %i : i32 to f32
      %step = arith.divf %one, %count : f32
      %delta = arith.subf %sample, %a : f32
      %next = math.fma %delta, %step, %a : f32
      %residual = arith.subf %sample, %next : f32
      %sum = math.fma %delta, %residual, %s : f32
      scf.yield %next, %sum : f32, f32
    }
    %k = arith.addi %lane, %c1 : index
    %idx = arith.index_cast %k : index to i32
    %lanes = arith.sitofp %idx : i32 to f32
    %fraction = arith.divf %one, %lanes : f32
    %diff = arith.subf %avg, %m : f32
    %combined = math.fma %diff, %fraction, %m : f32
    %sq = arith.mulf %diff, %diff : f32
    %correction = arith.mulf %sq, %fraction : f32
    %previous = arith.muli %lane, %c8 : index
    %samples = arith.index_cast %previous : index to i32
    %size = arith.sitofp %samples : i32 to f32
    %adjusted = math.fma %correction, %size, %var : f32
    %total = arith.addf %v, %adjusted : f32
    scf.yield %combined, %total : f32, f32
  }
  %eps = arith.truncf %epsilon : f64 to f32
  %variance = arith.divf %m2, %width : f32
  %regularized = arith.addf %variance, %eps : f32
  %std = math.sqrt %regularized : f32
  %scale = arith.divf %one, %std : f32
  %result = scf.for %col = %c0 to %c64 step %c1 iter_args(%data = %x)
      -> tensor<1x1x64xf32> {
    %sample = tensor.extract %data[%c0, %c0, %col] : tensor<1x1x64xf32>
    %weight_i = tensor.extract %weight[%col] : tensor<64xf32>
    %bias_i = tensor.extract %bias[%col] : tensor<64xf32>
    %centered = arith.subf %sample, %mean : f32
    %normal = arith.mulf %centered, %scale : f32
    %value = math.fma %normal, %weight_i, %bias_i : f32
    %next = tensor.insert %value into %data[%c0, %c0, %col] : tensor<1x1x64xf32>
    scf.yield %next : tensor<1x1x64xf32>
  }
  return %result : tensor<1x1x64xf32>
}

func.func private @softmax(%x: tensor<1x16x1x32xf32>) -> tensor<1x16x1x32xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %one = arith.constant 1.0 : f32
  %inf = arith.constant 0xFF800000 : f32
  %result = scf.for %h = %c0 to %c16 step %c1 iter_args(%input = %x)
      -> tensor<1x16x1x32xf32> {
    %max = scf.for %i = %c0 to %c32 step %c1 iter_args(%acc = %inf) -> f32 {
      %v = tensor.extract %input[%c0, %h, %c0, %i] : tensor<1x16x1x32xf32>
      %m = arith.maximumf %acc, %v : f32
      scf.yield %m : f32
    }
    %exp = scf.for %i = %c0 to %c32 step %c1 iter_args(%data = %input)
        -> tensor<1x16x1x32xf32> {
      %v = tensor.extract %data[%c0, %h, %c0, %i] : tensor<1x16x1x32xf32>
      %shift = arith.subf %v, %max : f32
      %e = func.call @exp_nonpositive(%shift) : (f32) -> f32
      %next = tensor.insert %e into %data[%c0, %h, %c0, %i] : tensor<1x16x1x32xf32>
      scf.yield %next : tensor<1x16x1x32xf32>
    }
    // Reduce four eight-lane vectors, then add halves at distances 4, 2 and 1.
    %empty = tensor.empty() : tensor<8xf32>
    %lanes = scf.for %i = %c0 to %c8 step %c1 iter_args(%s = %empty) -> tensor<8xf32> {
      %initial = tensor.extract %exp[%c0, %h, %c0, %i] : tensor<1x16x1x32xf32>
      %lane = scf.for %j = %c8 to %c32 step %c8 iter_args(%a = %initial) -> f32 {
        %col = arith.addi %j, %i : index
        %e = tensor.extract %exp[%c0, %h, %c0, %col] : tensor<1x16x1x32xf32>
        %v = arith.addf %a, %e : f32
        scf.yield %v : f32
      }
      %updated = tensor.insert %lane into %s[%i] : tensor<8xf32>
      scf.yield %updated : tensor<8xf32>
    }
    %four = func.call @add_halves(%lanes, %c4) : (tensor<8xf32>, index) -> tensor<8xf32>
    %two = func.call @add_halves(%four, %c2) : (tensor<8xf32>, index) -> tensor<8xf32>
    %a = tensor.extract %two[%c0] : tensor<8xf32>
    %b = tensor.extract %two[%c1] : tensor<8xf32>
    %total = arith.addf %a, %b : f32
    %inverse = arith.divf %one, %total : f32
    %row = scf.for %i = %c0 to %c32 step %c1 iter_args(%data = %exp)
        -> tensor<1x16x1x32xf32> {
      %e = tensor.extract %data[%c0, %h, %c0, %i] : tensor<1x16x1x32xf32>
      %p = arith.mulf %e, %inverse : f32
      %next = tensor.insert %p into %data[%c0, %h, %c0, %i] : tensor<1x16x1x32xf32>
      scf.yield %next : tensor<1x16x1x32xf32>
    }
    scf.yield %row : tensor<1x16x1x32xf32>
  }
  return %result : tensor<1x16x1x32xf32>
}

func.func private @add_halves(%values: tensor<8xf32>, %half: index) -> tensor<8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %i = %c0 to %half step %c1 iter_args(%v = %values) -> tensor<8xf32> {
    %j = arith.addi %i, %half : index
    %a = tensor.extract %v[%i] : tensor<8xf32>
    %b = tensor.extract %v[%j] : tensor<8xf32>
    %sum = arith.addf %a, %b : f32
    %updated = tensor.insert %sum into %v[%i] : tensor<8xf32>
    scf.yield %updated : tensor<8xf32>
  }
  return %result : tensor<8xf32>
}
