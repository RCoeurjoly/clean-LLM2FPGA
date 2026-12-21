// The only board-specific logic is the clock, USER1 bridge and host access
// to the generated kernel's two request words and one response word.
module ypcb (
`ifdef VERILATOR
    input locked,
    drck,
    capture,
    shift,
    update,
    sel,
    tdi,
    output wire tdo,
`endif
    input clk,
    output wire [2:0] led
);
`ifdef VERILATOR
  wire accelerator_clk = clk;
`else
  wire feedback, feedback_clk, raw_clk, locked;
  (* keep *) wire accelerator_clk;
  // YPCB-00338-1P1 has a 50 MHz oscillator. 50 * 16 / 80 = 10 MHz.
  MMCME2_ADV #(
      .CLKIN1_PERIOD(20.0),
      .DIVCLK_DIVIDE(1),
      .CLKFBOUT_MULT_F(16.0),
      .CLKOUT0_DIVIDE_F(80.0),
      .STARTUP_WAIT("FALSE"),
      .COMPENSATION("ZHOLD")
  ) mmcm (
      .CLKIN1(clk),
      .CLKFBIN(feedback_clk),
      .CLKFBOUT(feedback),
      .CLKOUT0(raw_clk),
      .CLKIN2(1'b0),
      .CLKINSEL(1'b1),
      .DADDR(7'd0),
      .DCLK(1'b0),
      .DEN(1'b0),
      .DI(16'd0),
      .DWE(1'b0),
      .PSCLK(1'b0),
      .PSEN(1'b0),
      .PSINCDEC(1'b0),
      .LOCKED(locked),
      .PWRDWN(1'b0),
      .RST(1'b0)
  );
  BUFG feedback_buf (
      .I(feedback),
      .O(feedback_clk)
  );
  BUFG output_buf (
      .I(raw_clk),
      .O(accelerator_clk)
  );
  wire drck, capture, shift, update, sel, tdi, tdo;
  BSCANE2 #(
      .JTAG_CHAIN(1)
  ) user1 (
      .DRCK(drck),
      .CAPTURE(capture),
      .SHIFT(shift),
      .UPDATE(update),
      .SEL(sel),
      .TDI(tdi),
      .TDO(tdo)
  );
`endif
  (* ASYNC_REG = "TRUE" *) reg [1:0] reset_sync = 3;
  always @(posedge accelerator_clk or negedge locked)
    if (!locked) reset_sync <= 3;
    else reset_sync <= {reset_sync[0], 1'b0};
  wire reset = reset_sync[1];

  // Shift LSB first. CAPTURE returns the previous transaction's reply.
  reg [31:0] outgoing, reply;
  reg [17:0] incoming, command;
  reg [4:0] count;
  reg toggle = 0;
  assign tdo = outgoing[0];
  always @(posedge drck) begin
    if (sel && capture) begin
      outgoing <= reply;
      count <= 0;
    end else if (sel && shift) begin
      outgoing <= {1'b0, outgoing[31:1]};
      // The final shift edge can be gated. Only the low 18 bits carry data.
      if (count < 18) begin
        incoming <= {tdi, incoming[17:1]};
        count <= count + 1'b1;
      end
    end
  end
  // DRCK is gated during UPDATE. The command remains stable until the
  // next scan, including while its toggle crosses the clock boundary.
  always @(posedge update)
    if (sel && count == 18) begin
      command <= incoming;
      toggle  <= !toggle;
    end

  localparam IDLE = 0, TOKEN = 1, POSITION = 2, WAIT_WRITE = 3, RUN = 4, READ = 5;
  reg [2:0] state;
  reg [15:0] token, prediction;
  reg [4:0] position;
  reg [5:0] length;
  reg rejected;
  wire busy = state != IDLE;
  wire launch = command[16] && !busy;
  wire invalid = (command[15:0] >= 50257) || (!command[17] && length == 32);
  wire done, valid;
  wire [31:0] result;
  model_top model (
      .clk(accelerator_clk),
      .reset(reset),
      .go(state == RUN),
      .done(done),
      .tokens_write(state == TOKEN || state == POSITION),
      .tokens_address(state == POSITION),
      .tokens_data(state == TOKEN ? {16'd0, token} : {27'd0, position}),
      .logits_read(state == READ),
      .logits_address(1'b0),
      .logits_data(result),
      .logits_valid(valid)
  );

  (* ASYNC_REG = "TRUE" *) reg [2:0] synced;
  always @(posedge accelerator_clk) begin
    synced <= {synced[1:0], toggle};
    if (reset) begin
      state <= IDLE;
      length <= 0;
      prediction <= 0;
      rejected <= 0;
      reply <= 0;
    end else begin
      if (synced[2] != synced[1]) begin
        reply <= {
          8'ha1, busy || (launch && !invalid), launch ? invalid : rejected, length, prediction
        };
        if (launch) begin
          rejected <= invalid;
          if (!invalid) begin
            token <= command[15:0];
            position <= command[17] ? 0 : length[4:0];
            state <= TOKEN;
          end
        end
      end
      case (state)
        TOKEN: state <= POSITION;
        // Let the host write acknowledgement drop before Calyx issues
        // its first read on this same synchronous memory port.
        POSITION: state <= WAIT_WRITE;
        WAIT_WRITE: state <= RUN;
        RUN: if (done) state <= READ;
        READ:
        if (valid) begin
          prediction <= result[15:0];
          length <= {1'b0, position} + 1'b1;
          state <= IDLE;
        end
        default: ;
      endcase
    end
  end
  assign led = {length != 0, busy, locked};
endmodule
