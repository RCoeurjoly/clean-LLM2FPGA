`include "config.svh"
// Calyx externalizes one set of ports per sequential memory. The YXI
// interface supplies the dimensions, image paths and instances below.
`define PORTS(name, width, address) \
  wire name``_clk, name``_reset, name``_content_en, name``_write_en, name``_done; \
  wire [address-1:0] name``_addr0; \
  wire [width-1:0] name``_write_data, name``_read_data;

`define BANK(name, width, size, address, image) \
  `PORTS(name, width, address) \
  model_memory #(width, size, address, image) name ( \
      .clk(clk), .reset(reset), .addr0(name``_addr0), .content_en(name``_content_en), \
      .write_en(name``_write_en), .write_data(name``_write_data), \
      .read_data(name``_read_data), .done(name``_done));

module model_top (
    input clk,
    reset,
    go,
    tokens_write,
    logits_read,
    input [`TOKEN_ADDR-1:0] tokens_address,
    input [`TOKEN_BITS-1:0] tokens_data,
    input [`LOGIT_ADDR-1:0] logits_address,
    output [31:0] logits_data,
    output reg logits_valid,
    output done
);
  `PORTS(mem_0, `TOKEN_BITS, `TOKEN_ADDR)
  `PORTS(mem_1, 32, `LOGIT_ADDR)
  `include "banks.svh"

  // The host can access the input and result only while the kernel is idle.
  wire host_write = tokens_write && !go;
  model_memory #(`TOKEN_BITS, `TOKEN_COUNT, `TOKEN_ADDR, `TOKEN_IMAGE) mem_0 (
      .clk(clk),
      .reset(reset),
      .addr0(host_write ? tokens_address : mem_0_addr0),
      .content_en(host_write || mem_0_content_en),
      .write_en(host_write || mem_0_write_en),
      .write_data(host_write ? tokens_data : mem_0_write_data),
      .read_data(mem_0_read_data),
      .done(mem_0_done)
  );
  model_memory #(32, `LOGIT_COUNT, `LOGIT_ADDR, `LOGIT_IMAGE) mem_1 (
      .clk(clk),
      .reset(reset),
      .addr0(go ? mem_1_addr0 : logits_address),
      .content_en(go ? mem_1_content_en : logits_read),
      .write_en(go && mem_1_write_en),
      .write_data(mem_1_write_data),
      .read_data(mem_1_read_data),
      .done(mem_1_done)
  );
  assign logits_data = mem_1_read_data;
  always @(posedge clk) logits_valid <= !reset && !go && logits_read;
  main kernel (.*);
endmodule
`undef BANK
`undef PORTS
