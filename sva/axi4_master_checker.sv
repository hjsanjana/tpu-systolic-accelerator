// AXI4 protocol assertions for the accelerator's master port (simulation only).
// Rules from the AMBA AXI4 specification (IHI 0022) that a master must obey:
//   - VALID low while ARESETn is low
//   - once VALID is high it stays high, with a stable payload, until READY
//   - INCR bursts of the bus width, address aligned to the beat size
//   - a burst must not cross a 4 KB boundary
//   - WLAST on exactly the last beat of each write burst
//   - this design never sends write data ahead of its address (design rule)
//   - reads outstanding never exceed what the master declared
module axi4_master_checker #(
    parameter int ADDR_W  = 32,
    parameter int DW      = 64,
    parameter int MAX_OUT_RD = 4
) (
    input logic              clk,
    input logic              rst_n,
    input logic              arvalid, arready,
    input logic [ADDR_W-1:0] araddr,
    input logic [7:0]        arlen,
    input logic [2:0]        arsize,
    input logic [1:0]        arburst,
    input logic              rvalid, rready, rlast,
    input logic              awvalid, awready,
    input logic [ADDR_W-1:0] awaddr,
    input logic [7:0]        awlen,
    input logic [2:0]        awsize,
    input logic [1:0]        awburst,
    input logic              wvalid, wready, wlast,
    input logic [DW-1:0]     wdata,
    input logic [DW/8-1:0]   wstrb,
    input logic              bvalid, bready
);
    localparam int BPB = DW / 8;
    localparam logic [2:0] SIZE = 3'($clog2(BPB));

    // ---------------- reset ----------------
    a_reset_valids: assert property (@(posedge clk) !rst_n |-> !arvalid && !awvalid && !wvalid);

    // ---------------- handshake stability ----------------
    a_ar_stable: assert property (@(posedge clk) disable iff (!rst_n)
        arvalid && !arready |=> arvalid && $stable(araddr) && $stable(arlen) && $stable(arsize) && $stable(arburst));
    a_aw_stable: assert property (@(posedge clk) disable iff (!rst_n)
        awvalid && !awready |=> awvalid && $stable(awaddr) && $stable(awlen) && $stable(awsize) && $stable(awburst));
    a_w_stable: assert property (@(posedge clk) disable iff (!rst_n)
        wvalid && !wready |=> wvalid && $stable(wdata) && $stable(wstrb) && $stable(wlast));

    // ---------------- burst legality ----------------
    a_ar_burst: assert property (@(posedge clk) disable iff (!rst_n)
        arvalid |-> arburst == 2'b01 && arsize == SIZE && araddr[$clog2(BPB)-1:0] == '0);
    a_aw_burst: assert property (@(posedge clk) disable iff (!rst_n)
        awvalid |-> awburst == 2'b01 && awsize == SIZE && awaddr[$clog2(BPB)-1:0] == '0);
    a_ar_4k: assert property (@(posedge clk) disable iff (!rst_n)
        arvalid |-> ({1'b0, araddr[11:0]} + (13'(arlen) + 13'd1) * 13'(BPB)) <= 13'd4096);
    a_aw_4k: assert property (@(posedge clk) disable iff (!rst_n)
        awvalid |-> ({1'b0, awaddr[11:0]} + (13'(awlen) + 13'd1) * 13'(BPB)) <= 13'd4096);

    // ---------------- write data vs. write address ----------------
    logic [7:0] aw_len_q [16];
    logic [3:0] aw_wp, aw_rp;
    logic [4:0] aw_pending;          // accepted AW whose W burst is not finished
    logic [7:0] w_beat;
    logic       aw_fire, w_fire, w_done;
    assign aw_fire = awvalid && awready;
    assign w_fire  = wvalid && wready;
    assign w_done  = w_fire && wlast;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            aw_wp <= '0; aw_rp <= '0; aw_pending <= '0; w_beat <= '0;
        end else begin
            if (aw_fire) begin aw_len_q[aw_wp] <= awlen; aw_wp <= aw_wp + 4'd1; end
            if (w_fire) w_beat <= wlast ? 8'd0 : w_beat + 8'd1;
            if (w_done) aw_rp <= aw_rp + 4'd1;
            aw_pending <= aw_pending + 5'(aw_fire) - 5'(w_done);
        end
    end
    a_w_after_aw: assert property (@(posedge clk) disable iff (!rst_n) wvalid |-> aw_pending != 0);
    a_wlast: assert property (@(posedge clk) disable iff (!rst_n)
        w_fire && aw_pending != 0 |-> wlast == (w_beat == aw_len_q[aw_rp]));

    // ---------------- outstanding reads ----------------
    logic [7:0] rd_out;
    always_ff @(posedge clk) begin
        if (!rst_n) rd_out <= '0;
        else rd_out <= rd_out + 8'(arvalid && arready) - 8'(rvalid && rready && rlast);
    end
    a_rd_outstanding: assert property (@(posedge clk) disable iff (!rst_n) rd_out <= 8'(MAX_OUT_RD));

    // ---------------- cover: the interesting cases were seen ----------------
    c_ar_backpressure: cover property (@(posedge clk) disable iff (!rst_n) arvalid && !arready);
    c_w_backpressure:  cover property (@(posedge clk) disable iff (!rst_n) wvalid && !wready);
    c_rd_max_outstanding: cover property (@(posedge clk) disable iff (!rst_n) rd_out == 8'(MAX_OUT_RD));
    c_ar_4k_split:     cover property (@(posedge clk) disable iff (!rst_n)
        arvalid && ({1'b0, araddr[11:0]} + (13'(arlen) + 13'd1) * 13'(BPB)) == 13'd4096);

    // bready is unused by the rules above but kept on the port for completeness
    wire unused = bvalid & bready;
endmodule
