"""Build scalar tensor/SCF reductions in ATen's FP32 AVX2 evaluation order."""

from functools import reduce
from math import prod

from torch_mlir.dialects import arith, func, math, scf, tensor
from torch_mlir.dialects.affine import AffineDelinearizeIndexOp as Delinearize
from torch_mlir.extras.types import f32, i32

LANES = 8
CHUNK = 16  # vectors per Welford accumulator in ATen/native/cpu/moments_utils.h
index = arith.ConstantOp.create_index


def fp(n):
    return arith.constant(f32(), float(n))


def as_float(i):
    return arith.sitofp(f32(), arith.index_cast(i32(), i))


def rows(x, shape, body, prefix=()):
    if not shape:
        return body(x, prefix)
    if shape[0] == 1:
        return rows(x, shape[1:], body, (*prefix, index(0)))
    for i, data, result in scf.for_(shape[0], iter_args=[x]):
        scf.yield_([rows(data, shape[1:], body, (*prefix, i))])
    return result


def merge(mean, m2, other, other_m2, previous, fraction):
    delta = arith.subf(other, mean)
    combined = math.fma(delta, fraction, mean)
    correction = arith.mulf(arith.mulf(delta, delta), fraction)
    adjusted = math.fma(correction, previous, other_m2)
    return combined, arith.addf(m2, adjusted)


def merge_chunks(left, right):
    n, mean, m2 = left
    k, other, other_m2 = right
    fraction = fp(k / (n + k) if n + k else 0)
    return (n + k, *merge(mean, m2, other, other_m2, fp(n), fraction))


def moments(width, read):
    vectors, tail = divmod(width, LANES)
    zero, one = fp(0), fp(1)

    def accumulate(start, size, lane=None):
        for j, (mean, m2), result in scf.for_(size, iter_args=[zero, zero]):
            if lane is None:
                col = arith.addi(j, index(start * LANES))
            else:
                offset = arith.muli(arith.addi(index(start), j), index(LANES))
                col = arith.addi(offset, lane)
            sample = read(col)
            count = as_float(arith.addi(j, index(1)))
            delta = arith.subf(sample, mean)
            if lane is None:
                avg = arith.addf(mean, arith.divf(delta, count))
                var = arith.addf(m2, arith.mulf(delta, arith.subf(sample, avg)))
            else:
                avg = math.fma(delta, arith.divf(one, count), mean)
                var = math.fma(delta, arith.subf(sample, avg), m2)
            scf.yield_([avg, var])
        return result

    # ATen reduces the trailing scalars first, then merges one lane at a time.
    initial = accumulate(vectors, tail) if tail else [zero, zero]
    chunks = (vectors + CHUNK - 1) // CHUNK
    for i, (mean, m2), result in scf.for_(LANES, iter_args=initial):
        # Merging into an empty group still evaluates delta² * 0, which
        # produces a NaN on overflow. Keep the CPU kernel's exact merge tree.
        empty = (0, zero, zero)
        stack = [empty] * max(1, (chunks - 1).bit_length())
        for n, start in enumerate(range(0, vectors, CHUNK), 1):
            size = min(CHUNK, vectors - start)
            stack[0] = merge_chunks(stack[0], (size, *accumulate(start, size, i)))
            for j in range(1, len(stack)):
                if n % (1 << j):
                    break
                stack[j] = merge_chunks(stack[j], stack[j - 1])
                stack[j - 1] = empty
        _, avg, var = reduce(merge_chunks, stack)
        previous = arith.addi(arith.muli(i, index(vectors)), index(tail))
        total = arith.addi(previous, index(vectors))
        fraction = arith.divf(fp(vectors), as_float(total))
        scf.yield_(merge(mean, m2, avg, var, as_float(previous), fraction))
    return result


def layer_norm(x, epsilon, normalized, weight, bias):
    width = prod(normalized)

    def indices(col):
        return Delinearize([col.type] * len(normalized), col, [], normalized).results

    def normalize(row, prefix):
        def read(col):
            return tensor.extract(row, (*prefix, *indices(col)))

        mean, m2 = moments(width, read)
        variance = arith.divf(m2, fp(width))
        eps = arith.truncf(f32(), epsilon)
        scale = arith.divf(fp(1), math.sqrt(arith.addf(variance, eps)))

        for col, data, result in scf.for_(width, iter_args=[row]):
            suffix = indices(col)
            at = (*prefix, *suffix)
            # Without a weight the scale participates in the final FMA.
            lhs, rhs = arith.subf(tensor.extract(data, at), mean), scale
            if weight is not None:
                lhs, rhs = arith.mulf(lhs, scale), tensor.extract(weight, suffix)
            # ATen adds +0 even without a bias, turning a -0 product into +0.
            offset = tensor.extract(bias, suffix) if bias is not None else fp(0)
            value = math.fma(lhs, rhs, offset)
            scf.yield_([tensor.insert(value, data, at)])
        return result

    return rows(x, x.type.shape[: -len(normalized)], normalize)


def sum_exp(width, read):
    # ATen/cpu/vec/functional_base.h uses a serial sum for a short row.
    if width < LANES:
        return reduce(arith.addf, (read(index(i)) for i in range(width)))

    # Carry the AVX2 lanes in registers. Only the active tail lanes change.
    end = width - width % LANES
    initial = [read(index(i)) for i in range(LANES)]
    for offset, data, lanes in scf.for_(LANES, end, LANES, initial):
        block = [read(arith.addi(offset, index(i))) for i in range(LANES)]
        scf.yield_(list(map(arith.addf, data, block)))

    lanes = list(lanes)
    for i in range(width - end):
        lanes[i] = arith.addf(lanes[i], read(index(end + i)))
    for half in (4, 2, 1):
        lanes = [arith.addf(lanes[i], lanes[i + half]) for i in range(half)]
    return lanes[0]


def softmax(x):
    width = x.type.shape[-1]

    def normalize(row, prefix):
        for i, acc, largest in scf.for_(width, iter_args=[fp(float("-inf"))]):
            scf.yield_([arith.maximumf(acc, tensor.extract(row, (*prefix, i)))])

        def apply(data, fn):
            for i, current, result in scf.for_(width, iter_args=[data]):
                at = (*prefix, i)
                value = fn(tensor.extract(current, at))
                scf.yield_([tensor.insert(value, current, at)])
            return result

        def exponent(value):
            return func.call([f32()], "exp_nonpositive", [arith.subf(value, largest)])

        exp = apply(row, exponent)
        total = sum_exp(width, lambda i: tensor.extract(exp, (*prefix, i)))
        inverse = arith.divf(fp(1), total)
        return apply(exp, lambda v: arith.mulf(v, inverse))

    return rows(x, x.type.shape[:-1], normalize)
