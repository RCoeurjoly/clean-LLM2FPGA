// One incremental GPT-Neo step. The decoder and row projection are the
// separately compiled PyTorch exports. W, F, L and N are replaced with the
// hidden width, feed-forward width, layer count and packed words per row.
!words = memref<@N@xi32>
!scale = memref<1xf32>
!hidden = memref<@W@xf32>
!codes = memref<@W@xi8>
!vocab = memref<50257x@N@xi36>
!cache = memref<@L@x32x@W@xf32>
!vectors = memref<@L@x@W@xf32>
!matrices = memref<@L@x@W@x@W@xi8>
!scales = memref<@L@x@W@x1xf32>

// One-shot bufferization gives decoder operands strided layouts. Inlining
// followed by fold-memref-alias-ops folds each bank index into the loads.
!vec = memref<@W@xf32, strided<[?], offset: ?>>
!code = memref<@W@xi8, strided<[?], offset: ?>>
!scalar = memref<1xf32, strided<[?], offset: ?>>
!mask = memref<32xi32, strided<[?], offset: ?>>
!kv = memref<32x@W@xf32, strided<[?, ?], offset: ?>>
!matrix = memref<@W@x@W@xi8, strided<[?, ?], offset: ?>>
!params = memref<@W@x1xf32, strided<[?, ?], offset: ?>>
!bias = memref<@F@xf32, strided<[?], offset: ?>>
!up = memref<@F@x@W@xi8, strided<[?, ?], offset: ?>>
!upScale = memref<@F@x1xf32, strided<[?, ?], offset: ?>>
!down = memref<@W@x@F@xi8, strided<[?, ?], offset: ?>>

func.func private @vector_at(%bank: !vectors, %l: index) -> !vec {
  %s = memref.subview %bank[%l, 0][1, @W@][1, 1] : !vectors to memref<@W@xf32, strided<[1], offset: ?>>
  %v = memref.cast %s : memref<@W@xf32, strided<[1], offset: ?>> to !vec
  return %v : !vec
}

func.func private @matrix_at(%bank: !matrices, %l: index) -> !matrix {
  %s = memref.subview %bank[%l, 0, 0][1, @W@, @W@][1, 1, 1] : !matrices to memref<@W@x@W@xi8, strided<[@W@, 1], offset: ?>>
  %v = memref.cast %s : memref<@W@x@W@xi8, strided<[@W@, 1], offset: ?>> to !matrix
  return %v : !matrix
}

func.func private @scales_at(%bank: !scales, %l: index) -> !params {
  %s = memref.subview %bank[%l, 0, 0][1, @W@, 1][1, 1, 1] : !scales to memref<@W@x1xf32, strided<[1, 1], offset: ?>>
  %v = memref.cast %s : memref<@W@x1xf32, strided<[1, 1], offset: ?>> to !params
  return %v : !params
}

func.func private @cache_at(%bank: !cache, %l: index) -> !kv {
  %s = memref.subview %bank[%l, 0, 0][1, 32, @W@][1, 1, 1] : !cache to memref<32x@W@xf32, strided<[@W@, 1], offset: ?>>
  %v = memref.cast %s : memref<32x@W@xf32, strided<[@W@, 1], offset: ?>> to !kv
  return %v : !kv
}

// Each 36-bit word holds four INT8 codes. The last eight high nibbles
// contain the row's FP32 scale in most-significant first order.
func.func private @read_row(%v: !vocab, %row: index, %words: !words, %scale: !scale) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %n = arith.constant @N@ : index
  %top = arith.constant 32 : i36
  %four = arith.constant 4 : i32
  %init = arith.constant 0 : i32
  %bits = scf.for %i = %zero to %n step %one iter_args(%prev = %init) -> i32 {
    %word = memref.load %v[%row, %i] : !vocab
    %data = arith.trunci %word : i36 to i32
    memref.store %data, %words[%i] : !words
    %high = arith.shrui %word, %top : i36
    %nibble = arith.trunci %high : i36 to i32
    %shift = arith.shli %prev, %four : i32
    %next = arith.ori %shift, %nibble : i32
    scf.yield %next : i32
  }
  %value = arith.bitcast %bits : i32 to f32
  memref.store %value, %scale[%zero] : !scale
  return
}

func.func @main(%request: memref<2xi32>, %winner: memref<1xi32>,
    %vocab: !vocab, %positions: memref<32x@W@xf32>, %keys: !cache, %values: !cache,
    %norm1w: !vectors, %norm1b: !vectors,
    %kw: !matrices, %ks: !scales, %vw: !matrices, %vs: !scales, %qw: !matrices, %qs: !scales,
    %ob: !vectors, %ow: !matrices, %os: !scales, %norm2w: !vectors, %norm2b: !vectors,
    %ub: memref<@L@x@F@xf32>, %uw: memref<@L@x@F@x@W@xi8>, %us: memref<@L@x@F@x1xf32>,
    %db: !vectors, %dw: memref<@L@x@W@x@F@xi8>, %ds: !scales) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %context = arith.constant 32 : index
  %width = arith.constant @W@ : index
  %n = arith.constant @N@ : index
  %layers = arith.constant @L@ : index
  %rows = arith.constant 50257 : index
  %initial = arith.constant 0 : i32
  %empty = arith.constant 0 : i8
  %min = arith.constant 0xFF800000 : f32
  %id = memref.load %request[%zero] : memref<2xi32>
  %pos = memref.load %request[%one] : memref<2xi32>
  %token = arith.index_cast %id : i32 to index
  %position = arith.index_cast %pos : i32 to index
  %hidden = memref.alloc() : !hidden
  %codes = memref.alloc() : !codes
  %scale = memref.alloc() : !scale
  %mask = memref.alloc() : memref<32xi32>
  %next = memref.alloc() : !hidden
  %key = memref.alloc() : !hidden
  %value = memref.alloc() : !hidden
  %q = memref.alloc() : !codes
  %act = memref.alloc() : !scale
  %words = memref.alloc() : !words
  scf.for %i = %zero to %context step %one {
    %t = arith.index_cast %i : index to i32
    %offset = arith.subi %t, %pos : i32
    memref.store %offset, %mask[%i] : memref<32xi32>
  }
  scf.for %i = %zero to %width step %one {
    %p = memref.load %positions[%position, %i] : memref<32x@W@xf32>
    memref.store %p, %hidden[%i] : !hidden
  }
  func.call @read_row(%vocab, %token, %words, %scale) : (!vocab, index, !words, !scale) -> ()
  scf.for %i = %zero to %n step %one {
    %word = memref.load %words[%i] : !words
    affine.for %lane = 0 to 4 {
      %col = affine.apply affine_map<(d0,d1) -> (4 * d0 + d1)>(%i, %lane)
      %offset = affine.apply affine_map<(d0) -> (8 * d0)>(%lane)
      %shift = arith.index_cast %offset : index to i32
      %rest = arith.shrui %word, %shift : i32
      %byte = arith.trunci %rest : i32 to i8
      memref.store %byte, %codes[%col] : !codes
    }
  }

  %h = memref.cast %hidden : !hidden to !vec
  %c = memref.cast %codes : !codes to !code
  %s = memref.cast %scale : !scale to !scalar
  %m = memref.cast %mask : memref<32xi32> to !mask
  %y = memref.cast %next : !hidden to !vec
  %k = memref.cast %key : !hidden to !vec
  %v = memref.cast %value : !hidden to !vec
  %a = memref.cast %q : !codes to !code
  %r = memref.cast %act : !scale to !scalar
  scf.for %l = %zero to %layers step %one {
    %keys_l = func.call @cache_at(%keys, %l) : (!cache, index) -> !kv
    %values_l = func.call @cache_at(%values, %l) : (!cache, index) -> !kv
    %n1w = func.call @vector_at(%norm1w, %l) : (!vectors, index) -> !vec
    %n1b = func.call @vector_at(%norm1b, %l) : (!vectors, index) -> !vec
    %wk = func.call @matrix_at(%kw, %l) : (!matrices, index) -> !matrix
    %sk = func.call @scales_at(%ks, %l) : (!scales, index) -> !params
    %wv = func.call @matrix_at(%vw, %l) : (!matrices, index) -> !matrix
    %sv = func.call @scales_at(%vs, %l) : (!scales, index) -> !params
    %wq = func.call @matrix_at(%qw, %l) : (!matrices, index) -> !matrix
    %sq = func.call @scales_at(%qs, %l) : (!scales, index) -> !params
    %bo = func.call @vector_at(%ob, %l) : (!vectors, index) -> !vec
    %wo = func.call @matrix_at(%ow, %l) : (!matrices, index) -> !matrix
    %so = func.call @scales_at(%os, %l) : (!scales, index) -> !params
    %n2w = func.call @vector_at(%norm2w, %l) : (!vectors, index) -> !vec
    %n2b = func.call @vector_at(%norm2b, %l) : (!vectors, index) -> !vec
    %b1 = memref.subview %ub[%l, 0][1, @F@][1, 1] : memref<@L@x@F@xf32> to memref<@F@xf32, strided<[1], offset: ?>>
    %bu = memref.cast %b1 : memref<@F@xf32, strided<[1], offset: ?>> to !bias
    %u1 = memref.subview %uw[%l, 0, 0][1, @F@, @W@][1, 1, 1] : memref<@L@x@F@x@W@xi8> to memref<@F@x@W@xi8, strided<[@W@, 1], offset: ?>>
    %wu = memref.cast %u1 : memref<@F@x@W@xi8, strided<[@W@, 1], offset: ?>> to !up
    %s1 = memref.subview %us[%l, 0, 0][1, @F@, 1][1, 1, 1] : memref<@L@x@F@x1xf32> to memref<@F@x1xf32, strided<[1, 1], offset: ?>>
    %su = memref.cast %s1 : memref<@F@x1xf32, strided<[1, 1], offset: ?>> to !upScale
    %bd = func.call @vector_at(%db, %l) : (!vectors, index) -> !vec
    %d1 = memref.subview %dw[%l, 0, 0][1, @W@, @F@][1, 1, 1] : memref<@L@x@W@x@F@xi8> to memref<@W@x@F@xi8, strided<[@F@, 1], offset: ?>>
    %wd = memref.cast %d1 : memref<@W@x@F@xi8, strided<[@F@, 1], offset: ?>> to !down
    %sd = func.call @scales_at(%ds, %l) : (!scales, index) -> !params

    func.call @decoder(%h, %c, %s, %m, %keys_l, %values_l, %n1w, %n1b,
        %wk, %sk, %wv, %sv, %wq, %sq, %bo, %wo, %so, %n2w, %n2b,
        %bu, %wu, %su, %bd, %wd, %sd, %y, %k, %v, %a, %r)
        : (!vec, !code, !scalar, !mask, !kv, !kv, !vec, !vec,
           !matrix, !params, !matrix, !params, !matrix, !params, !vec, !matrix,
           !params, !vec, !vec, !bias, !up, !upScale, !vec, !down, !params,
           !vec, !vec, !vec, !code, !scalar) -> ()
    scf.for %i = %zero to %width step %one {
      %out = memref.load %next[%i] : !hidden
      %newKey = memref.load %key[%i] : !hidden
      %newValue = memref.load %value[%i] : !hidden
      memref.store %out, %hidden[%i] : !hidden
      memref.store %empty, %codes[%i] : !codes
      memref.store %newKey, %keys[%l, %position, %i] : !cache
      memref.store %newValue, %values[%l, %position, %i] : !cache
    }
  }

  %packed = memref.alloc() : !words
  scf.for %i = %zero to %n step %one {
    %word = affine.for %lane = 0 to 4 iter_args(%prev = %initial) -> i32 {
      %col = affine.apply affine_map<(d0,d1) -> (4 * d0 + d1)>(%i, %lane)
      %byte = memref.load %q[%col] : !codes
      %positive = arith.extui %byte : i8 to i32
      %offset = affine.apply affine_map<(d0) -> (8 * d0)>(%lane)
      %shift = arith.index_cast %offset : index to i32
      %bits = arith.shli %positive, %shift : i32
      %combined = arith.ori %prev, %bits : i32
      affine.yield %combined : i32
    }
    memref.store %word, %packed[%i] : !words
  }
  %score = memref.alloc() : !scale
  // Strict comparison retains the first index on ties, like torch.argmax.
  %best, %idOut = scf.for %row = %zero to %rows step %one
      iter_args(%max = %min, %index = %initial) -> (f32, i32) {
    func.call @read_row(%vocab, %row, %words, %scale) : (!vocab, index, !words, !scale) -> ()
    func.call @projection(%packed, %act, %words, %scale, %score) : (!words, !scale, !words, !scale, !scale) -> ()
    %logit = memref.load %score[%zero] : !scale
    %wins = arith.cmpf ogt, %logit, %max : f32
    %newMax = arith.select %wins, %logit, %max : f32
    %candidate = arith.index_cast %row : index to i32
    %newIndex = arith.select %wins, %candidate, %index : i32
    scf.yield %newMax, %newIndex : f32, i32
  }
  memref.store %idOut, %winner[%zero] : memref<1xi32>
  return
}
