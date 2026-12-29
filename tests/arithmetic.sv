module test;
  reg clk = 0, reset = 1, go = 0;
  wire done, mem_0_clk, mem_0_reset, mem_0_content_en, mem_0_write_en, mem_0_done;
  wire [1:0] mem_0_addr0;
  wire [31:0] mem_0_read_data, mem_0_write_data;
  main kernel (.*);
  model_memory #(32, 4, 2) bank (
      clk,
      reset,
      mem_0_content_en,
      mem_0_write_en,
      mem_0_addr0,
      mem_0_write_data,
      mem_0_read_data,
      mem_0_done
  );
  always #1 clk = ~clk;
  initial begin
    bank.mem[0] = 32'h3f800001;  // 1 + 2^-23
    bank.mem[1] = 32'h3f7ffffe;  // 1 - 2^-23
    bank.mem[2] = 32'h40800000;  // 4
    repeat (3) @(negedge clk);
    reset = 0;
    go = 1;
    repeat (256) begin
      @(negedge clk);
      if (done) begin
        if (bank.mem[0] !== 32'ha8800000 || bank.mem[1] !== 32'hbf000000 ||
            bank.mem[2] !== 32'hc0600000 || bank.mem[3] !== 32'hc0400000)
          $fatal(
              1,
              "Expected -2^-46, -0.5, -3.5, -3. Got %h %h %h %h",
              bank.mem[0],
              bank.mem[1],
              bank.mem[2],
              bank.mem[3]
          );
        $finish;
      end
    end
    $fatal(1, "Calyx kernel timed out");
  end
endmodule
