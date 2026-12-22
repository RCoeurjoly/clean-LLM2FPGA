// The pinned torch-mlir-opt understands the Torch operations. Use generic IR
// at the two tool boundaries so mlir-opt can run the Transform interpreter.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @reductions(%root: !transform.any_op {transform.readonly}) {
    %norms = transform.structured.match ops{["torch.aten.layer_norm"]} in %root
      : (!transform.any_op) -> !transform.any_op
    transform.foreach %norms : !transform.any_op {
    ^bb0(%op: !transform.any_op):
      // The tensor signature fixes the normalized dimension. Pass epsilon
      // through unchanged along with input, weight and bias.
      %args = transform.get_operand %op[0, 2, 3, 4] : (!transform.any_op) -> !transform.any_value
      %out = transform.get_result %op[0] : (!transform.any_op) -> !transform.any_value
      %call = transform.func.cast_and_call @layer_norm(%args) -> %out before %op
        : (!transform.any_op, !transform.any_value, !transform.any_value) -> !transform.any_op
      transform.yield
    }
    %softmax = transform.structured.match ops{["torch.aten.softmax.int"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %x = transform.get_operand %softmax[0] : (!transform.any_op) -> !transform.any_value
    %y = transform.get_result %softmax[0] : (!transform.any_op) -> !transform.any_value
    %call = transform.func.cast_and_call @softmax(%x) -> %y before %softmax
      : (!transform.any_op, !transform.any_value, !transform.any_value) -> !transform.any_op
    transform.yield
  }

  transform.named_sequence @gelu(%root: !transform.any_op {transform.readonly}) {
    %op = transform.structured.match ops{["math.tanh"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %x = transform.get_operand %op[0] : (!transform.any_op) -> !transform.any_value
    %y = transform.get_result %op[0] : (!transform.any_op) -> !transform.any_value
    %call = transform.func.cast_and_call @tanh_f32(%x) -> %y before %op
      : (!transform.any_op, !transform.any_value, !transform.any_value) -> !transform.any_op
    transform.yield
  }

  // Materialize the INT8 vector before widening. Otherwise elementwise fusion
  // can recompute its quantization once per output column of the matmul.
  transform.named_sequence @activations(%root: !transform.any_op {transform.readonly}) {
    %products = transform.structured.match ops{["linalg.matmul"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %casts = transform.get_producer_of_operand %products[0]
      : (!transform.any_op) -> !transform.op<"linalg.generic">
    %vectors = transform.get_operand %casts[0]
      : (!transform.op<"linalg.generic">) -> !transform.any_value
    %cached = transform.structured.promote_tensor %vectors : !transform.any_value
    transform.yield
  }
}
