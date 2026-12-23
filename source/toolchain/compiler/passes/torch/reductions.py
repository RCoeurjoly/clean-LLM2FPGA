"""Build scalar tensor/SCF reductions in ATen's FP32 AVX2 evaluation order."""

from math import prod

from torch_mlir import ir
from torch_mlir.dialects import arith, func, math, scf, tensor

LANES = 8
CHUNK = 16  # vectors per Welford accumulator in ATen/native/cpu/moments_utils.h


def index(n):
    return arith.constant(ir.IndexType.get(), n)


def fp(n):
    return arith.constant(ir.F32Type.get(), float(n))


def as_float(i):
    return arith.sitofp(
        ir.F32Type.get(), arith.index_cast(ir.IntegerType.get_signless(32), i)
    )


def loop(stop, initial, body, *, start=0, step=1):
    """Emit a counted loop, passing the induction variable and accumulators to body."""
    op = scf.ForOp(index(start), index(stop), index(step), initial)
    with ir.InsertionPoint(op.body):
        scf.yield_(body(*op.body.arguments))
    return op.results


def rows(x, shape, body, prefix=()):
    if not shape:
        return body(x, prefix)
    if shape[0] == 1:
        return rows(x, shape[1:], body, (*prefix, index(0)))

    def visit(i, data):
        return [rows(data, shape[1:], body, (*prefix, i))]

    return loop(shape[0], [x], visit)[0]


def merge(mean, m2, other, other_m2, previous, fraction):
    delta = arith.subf(other, mean)
    combined = math.fma(delta, fraction, mean)
    correction = arith.mulf(arith.mulf(delta, delta), fraction)
    adjusted = math.fma(correction, previous, other_m2)
    return combined, arith.addf(m2, adjusted)


def merge_chunks(left, right):
    if left is None:
        return right
    n, mean, m2 = left
    k, other, other_m2 = right
    return (n + k, *merge(mean, m2, other, other_m2, fp(n), fp(k / (n + k))))


def moments(width, read):
    vectors, tail = divmod(width, LANES)
    zero, one = fp(0), fp(1)

    def update(sample, mean, m2, count, vector):
        delta = arith.subf(sample, mean)
        if vector:
            avg = math.fma(delta, arith.divf(one, count), mean)
        else:
            avg = arith.addf(mean, arith.divf(delta, count))
        residual = arith.subf(sample, avg)
        return avg, (
            math.fma(delta, residual, m2)
            if vector
            else arith.addf(m2, arith.mulf(delta, residual))
        )

    def scalar(i, mean, m2):
        col = arith.addi(i, index(vectors * LANES))
        return update(read(col), mean, m2, as_float(arith.addi(i, index(1))), False)

    # ATen reduces the trailing scalars first, then merges one lane at a time.
    initial = loop(tail, [zero, zero], scalar) if tail else [zero, zero]
    if not vectors:
        return initial

    def lane(i, mean, m2):
        # Build the pairwise cascade at compile time. Only the Welford loops
        # and merges are emitted. No runtime stack or dynamic indexing.
        stack = []
        for start in range(0, vectors, CHUNK):
            size = min(CHUNK, vectors - start)

            def vector(j, avg, var):
                offset = arith.muli(arith.addi(index(start), j), index(LANES))
                sample = read(arith.addi(offset, i))
                return update(sample, avg, var, as_float(arith.addi(j, index(1))), True)

            chunk = (size, *loop(size, [zero, zero], vector))
            level = 0
            while level < len(stack) and stack[level] is not None:
                chunk = merge_chunks(stack[level], chunk)
                stack[level] = None
                level += 1
            if level == len(stack):
                stack.append(None)
            stack[level] = chunk
        total = None
        for part in stack:
            if part is not None:
                total = merge_chunks(total, part)
        _, avg, var = total
        previous = arith.muli(i, index(vectors))
        if tail:
            previous = arith.addi(previous, index(tail))
            fraction = arith.divf(
                fp(vectors), as_float(arith.addi(previous, index(vectors)))
            )
        else:
            fraction = arith.divf(one, as_float(arith.addi(i, index(1))))
        return merge(mean, m2, avg, var, as_float(previous), fraction)

    return loop(LANES, initial, lane)


def layer_norm(x, epsilon, *params, normalized, affine):
    width = prod(normalized)
    values = iter(params)
    weight, bias = (next(values) if present else None for present in affine)

    def indices(col):
        coords = []
        for dim in reversed(normalized[1:]):
            coords.append(arith.remui(col, index(dim)))
            col = arith.divui(col, index(dim))
        return (col, *reversed(coords))

    def normalize(row, prefix):
        def read(col):
            return tensor.extract(row, (*prefix, *indices(col)))

        mean, m2 = moments(width, read)
        variance = arith.divf(m2, fp(width))
        eps = arith.truncf(ir.F32Type.get(), epsilon)
        scale = arith.divf(fp(1), math.sqrt(arith.addf(variance, eps)))

        def apply(col, data):
            suffix = indices(col)
            at = (*prefix, *suffix)
            centered = arith.subf(tensor.extract(data, at), mean)
            # Without a weight the scale participates in the final FMA.
            lhs, rhs = centered, scale
            if weight is not None:
                lhs, rhs = arith.mulf(centered, scale), tensor.extract(weight, suffix)
            value = (
                math.fma(lhs, rhs, tensor.extract(bias, suffix))
                if bias is not None
                else arith.mulf(lhs, rhs)
            )
            return [tensor.insert(value, data, at)]

        return loop(width, [row], apply)[0]

    return rows(x, x.type.shape[: -len(normalized)], normalize)


def sum_exp(width, read):
    # ATen/cpu/vec/functional_base.h uses a serial sum for a short row.
    if width < LANES:
        return loop(
            width, [read(index(0))], lambda i, v: [arith.addf(v, read(i))], start=1
        )[0]

    end = width - width % LANES

    def accumulate(i, data):
        def add(offset, acc):
            return [arith.addf(acc, read(arith.addi(offset, i)))]

        value = loop(end, [read(i)], add, start=LANES, step=LANES)[0]
        return [tensor.insert(value, data, [i])]

    def tail(i, data):
        total = arith.addf(tensor.extract(data, [i]), read(arith.addi(index(end), i)))
        return [tensor.insert(total, data, [i])]

    def halve(i, data):
        a = tensor.extract(data, [i])
        b = tensor.extract(data, [arith.addi(i, index(half))])
        return [tensor.insert(arith.addf(a, b), data, [i])]

    empty = tensor.EmptyOp([LANES], ir.F32Type.get()).result
    lanes = loop(LANES, [empty], accumulate)[0]
    if width % LANES:
        lanes = loop(width % LANES, [lanes], tail)[0]
    for half in (4, 2):
        lanes = loop(half, [lanes], halve)[0]
    return arith.addf(
        tensor.extract(lanes, [index(0)]), tensor.extract(lanes, [index(1)])
    )


def softmax(x):
    width = x.type.shape[-1]

    def normalize(row, prefix):
        def maximum(i, acc):
            return [arith.maximumf(acc, tensor.extract(row, (*prefix, i)))]

        largest = loop(width, [fp(float("-inf"))], maximum)[0]

        def exponent(i, data):
            at = (*prefix, i)
            shifted = arith.subf(tensor.extract(data, at), largest)
            value = func.CallOp([ir.F32Type.get()], "exp_nonpositive", [shifted]).result
            return [tensor.insert(value, data, at)]

        exp = loop(width, [row], exponent)[0]
        total = sum_exp(width, lambda i: tensor.extract(exp, (*prefix, i)))
        inverse = arith.divf(fp(1), total)

        def scale(i, data):
            at = (*prefix, i)
            value = arith.mulf(tensor.extract(data, at), inverse)
            return [tensor.insert(value, data, at)]

        return loop(width, [exp], scale)[0]

    return rows(x, x.type.shape[:-1], normalize)
