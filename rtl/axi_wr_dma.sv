// Write DMA: writes the accumulator rows of one N-tile to C over AXI4.
//
// Row m of the tile goes to C + m*ldc + nt*chunk, chunk = DIM int32 values
// (4 beats) or DIM int8 values (1 beat) after requantization. The controller
// guarantees C and ldc are chunk-aligned, so no burst crosses 4 KB.
// AW runs ahead of W (up to MAX_OUT bursts awaiting B); W never runs ahead of
// AW. A bad BRESP is recorded and the remaining rows are still written.
module axi_wr_dma #(
    parameter int DIM     = 8,
    parameter int ADDR_W  = 32,
    parameter int M_MAX   = 64,
    parameter int MAX_OUT = 4,
    localparam int DW     = DIM * 8,
    localparam int MW     = $clog2(M_MAX)
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 start,
    input  logic [ADDR_W-1:0]    c_addr,
    input  logic [ADDR_W-1:0]    ldc,
    input  logic [15:0]          m_rows,
    input  logic [15:0]          n_tile,
    input  logic                 out_int8,
    input  logic                 relu,
    input  logic [4:0]           shift,
    output logic                 done,
    output logic                 error,
    // accumulator read port
    output logic [MW-1:0]        acc_row,
    input  logic [DIM*32-1:0]    acc_data,
    // AXI4 AW / W / B
    output logic                 awvalid,
    input  logic                 awready,
    output logic [ADDR_W-1:0]    awaddr,
    output logic [7:0]           awlen,
    output logic [2:0]           awsize,
    output logic [1:0]           awburst,
    output logic                 wvalid,
    input  logic                 wready,
    output logic [DW-1:0]        wdata,
    output logic [DW/8-1:0]      wstrb,
    output logic                 wlast,
    input  logic                 bvalid,
    output logic                 bready,
    input  logic [1:0]           bresp
);
    localparam int BPB = DIM;

    logic        busy, err_q;
    logic [15:0] aw_cnt, w_row, b_cnt;
    logic [1:0]  w_beat;
    logic [ADDR_W-1:0] aw_addr;
    logic [1:0]  last_beat;

    assign last_beat = out_int8 ? 2'd0 : 2'd3;

    // ---------------- AW ----------------
    logic awvalid_int, aw_fire, w_fire, b_fire;
    assign awvalid_int = busy && (aw_cnt < m_rows) && ((aw_cnt - b_cnt) < 16'(MAX_OUT));
    assign awvalid = rst_n && awvalid_int;
    assign awaddr  = aw_addr;
    assign awlen   = {6'd0, last_beat};
    assign awsize  = 3'($clog2(BPB));
    assign awburst = 2'b01;
    assign aw_fire = awvalid && awready;

    // ---------------- W ----------------
    logic [31:0] y32 [DIM];
    logic [7:0]  y8  [DIM];
    for (genvar i = 0; i < DIM; i++) begin : g_q
        requant u_q (.x(acc_data[i*32 +: 32]), .shift(shift), .relu(relu), .y32(y32[i]), .y8(y8[i]));
    end
    logic [DIM*32-1:0] row32;
    logic [DIM*8-1:0]  row8;
    always_comb begin
        for (int i = 0; i < DIM; i++) begin
            row32[i*32 +: 32] = y32[i];
            row8[i*8 +: 8]    = y8[i];
        end
    end

    assign acc_row = MW'(w_row);
    assign wvalid  = rst_n && busy && (w_row < aw_cnt);
    assign wdata   = out_int8 ? row8 : row32[32'(w_beat) * DW +: DW];
    assign wstrb   = '1;
    assign wlast   = (w_beat == last_beat);
    assign w_fire  = wvalid && wready;

    // ---------------- B ----------------
    assign bready = 1'b1;
    assign b_fire = bvalid && bready && busy;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            busy <= 1'b0; err_q <= 1'b0;
            aw_cnt <= '0; w_row <= '0; b_cnt <= '0; w_beat <= '0;
            aw_addr <= '0;
            done <= 1'b0; error <= 1'b0;
        end else begin
            done  <= 1'b0;
            error <= 1'b0;
            if (start && !busy) begin
                busy    <= 1'b1;
                err_q   <= 1'b0;
                aw_cnt  <= '0; w_row <= '0; b_cnt <= '0; w_beat <= '0;
                aw_addr <= c_addr + ADDR_W'(n_tile) * (out_int8 ? ADDR_W'(BPB) : ADDR_W'(4 * BPB));
            end else if (busy) begin
                if (aw_fire) begin
                    aw_cnt  <= aw_cnt + 16'd1;
                    aw_addr <= aw_addr + ldc;
                end
                if (w_fire) begin
                    if (wlast) begin
                        w_beat <= '0;
                        w_row  <= w_row + 16'd1;
                    end else begin
                        w_beat <= w_beat + 2'd1;
                    end
                end
                if (b_fire) begin
                    b_cnt <= b_cnt + 16'd1;
                    if (bresp != 2'b00) err_q <= 1'b1;
                    if (b_cnt + 16'd1 == m_rows) begin
                        busy  <= 1'b0;
                        done  <= 1'b1;
                        error <= err_q || (bresp != 2'b00);
                    end
                end
            end
        end
    end

`ifndef SYNTHESIS
    always_ff @(posedge clk) if (rst_n) begin
        assert (!(bvalid && busy && b_cnt >= w_row)) else $error("axi_wr_dma: B response before its W data");
    end
`endif
endmodule
