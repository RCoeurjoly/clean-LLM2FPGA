module std_divSqrtFN #(
    parameter expWidth = 8,
    sigWidth = 24,
    numWidth = 32
) (
    input clk,
    reset,
    go,
    control,
    sqrtOp,
    input [numWidth-1:0] left,
    right,
    input [2:0] roundingMode,
    output logic [numWidth-1:0] out,
    output logic [4:0] exceptionFlags,
    output logic done
);
  wire [numWidth:0] a, b, result;
  wire [numWidth-1:0] ieee;
  wire valid;
  wire [4:0] flags;

  fNToRecFN #(expWidth, sigWidth) recode[1:0] (
      .in ({left, right}),
      .out({a, b})
  );
  // HardFloat 1 accepts input only when idle or returning a result.
  // Block a held go during both the return and the registered done cycle.
  divSqrtRecFN_small #(expWidth, sigWidth) calculate (
      .nReset(~reset),
      .clock(clk),
      .control(control),
      .inReady(),
      .inValid(go && !valid && !done),
      .sqrtOp(sqrtOp),
      .a(a),
      .b(b),
      .roundingMode(roundingMode),
      .outValid(valid),
      .sqrtOpOut(),
      .out(result),
      .exceptionFlags(flags)
  );
  recFNToFN #(expWidth, sigWidth) decode (
      .in (result),
      .out(ieee)
  );
  always_ff @(posedge clk) begin
    if (reset) begin
      done <= 0;
      out <= 0;
      exceptionFlags <= 0;
    end else if (valid) begin
      done <= 1;
      out <= ieee;
      exceptionFlags <= flags;
    end else if (!go) done <= 0;
  end
endmodule
