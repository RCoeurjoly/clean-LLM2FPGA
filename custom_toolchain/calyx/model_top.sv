`include "config.svh"
// Calyx externalizes one set of ports per sequential memory. The YXI
// interface supplies the dimensions, images and bank names.
`define MEMORY(name, width, size, address, image, addr, enable, write, data) \
  wire name``_clk, name``_reset, name``_content_en, name``_write_en, name``_done; \
  wire [address-1:0] name``_addr0; \
  wire [width-1:0] name``_write_data, name``_read_data; \
  model_memory #(width, size, address, image) name ( \
      .clk, .reset, .addr0(addr), .content_en(enable), .write_en(write), \
      .write_data(data), .read_data(name``_read_data), .done(name``_done));

`define BANK(name, width, size, address, image) \
  `MEMORY(name, width, size, address, image, name``_addr0, \
          name``_content_en, name``_write_en, name``_write_data)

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
  `include "banks.svh"

  // The host can access the input and result only while the kernel is idle.
  wire host_write = tokens_write && !go;
  `MEMORY(mem_0, `TOKEN_BITS, `TOKEN_COUNT, `TOKEN_ADDR, `TOKEN_IMAGE,
          host_write ? tokens_address : mem_0_addr0, host_write || mem_0_content_en,
          host_write || mem_0_write_en, host_write ? tokens_data : mem_0_write_data)
  `MEMORY(mem_1, 32, `LOGIT_COUNT, `LOGIT_ADDR, `LOGIT_IMAGE, go ? mem_1_addr0 : logits_address,
          go ? mem_1_content_en : logits_read, go && mem_1_write_en, mem_1_write_data)
  assign logits_data = mem_1_read_data;
  always @(posedge clk) logits_valid <= !reset && !go && logits_read;
  main kernel (.*);
endmodule
`undef BANK
`undef MEMORY
