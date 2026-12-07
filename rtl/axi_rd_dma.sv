// Read DMA: fetches A (M rows of K bytes) then B (K rows of N bytes) into the
// on-chip buffers over an AXI4 read channel.
//
// * One beat is DIM bytes, so one beat is exactly one systolic-array vector.
// * Rows are split into INCR bursts that never cross a 4 KB boundary.
// * Up to MAX_OUT bursts are in flight; R data returns in order (single ID),
//   so a FIFO of burst descriptors tells each beat where it goes.
// * A bad response (SLVERR/DECERR) is recorded, but every burst already
//   requested is still drained: an AXI master cannot abandon a burst.
module axi_rd_dma #(
    parameter int DIM     = 8,
    parameter int ADDR_W  = 32,
    parameter int M_MAX   = 64,
    parameter int K_MAX   = 256,
    parameter int N_MAX   = 64,
    parameter int MAX_OUT = 4,
    localparam int DW     = DIM * 8,
    localparam int BPB    = DIM,                       // bytes per beat
    localparam int ROW_W  = $clog2(K_MAX > M_MAX ? K_MAX : M_MAX),
    localparam int WORD_W = $clog2((K_MAX > N_MAX ? K_MAX : N_MAX) / DIM)
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              start,
    input  logic [ADDR_W-1:0] a_addr,
    input  logic [ADDR_W-1:0] lda,
    input  logic [ADDR_W-1:0] b_addr,
    input  logic [ADDR_W-1:0] ldb,
    input  logic [15:0]       m_rows,
    input  logic [15:0]       k_dim,
    input  logic [15:0]       n_dim,
    output logic              done,          // one-cycle pulse
    output logic              error,         // valid with done
    // buffer write port
    output logic              buf_we,
    output logic              buf_sel,       // 0: A buffer, 1: B buffer
    output logic [ROW_W-1:0]  buf_row,
    output logic [WORD_W-1:0] buf_word,
    output logic [DW-1:0]     buf_wdata,
    // AXI4 AR / R
    output logic              arvalid,
    input  logic              arready,
    output logic [ADDR_W-1:0] araddr,
    output logic [7:0]        arlen,
    output logic [2:0]        arsize,
    output logic [1:0]        arburst,
    input  logic              rvalid,
    output logic              rready,
    input  logic [DW-1:0]     rdata,
    input  logic [1:0]        rresp,
    input  logic              rlast
);
    // ---------------- burst generator ----------------
    logic              gen_active, gen_phase;     // phase 0: A rows, 1: B rows
    logic [15:0]       gen_row;
    logic [15:0]       gen_off;                   // bytes already requested in this row
    logic [ADDR_W-1:0] row_addr;
    logic [15:0]       row_bytes, rows_in_phase, bytes_left;
    logic [12:0]       to_boundary;
    logic [15:0]       chunk;
    logic [ADDR_W-1:0] cur_addr;

    assign row_bytes     = gen_phase ? n_dim : k_dim;
    assign rows_in_phase = gen_phase ? k_dim : m_rows;
    assign cur_addr      = row_addr + ADDR_W'(gen_off);
    assign bytes_left    = row_bytes - gen_off;
    assign to_boundary   = 13'd4096 - {1'b0, cur_addr[11:0]};
    assign chunk         = (bytes_left < 16'(to_boundary)) ? bytes_left : 16'(to_boundary);

    // ---------------- outstanding-burst FIFO ----------------
    // burst descriptor: {phase, row, word, len}
    localparam int DESC_W = 1 + ROW_W + WORD_W + 8;
    // pointer width at least 1: $clog2(1) = 0 would give a [-1:0] (2-bit) pointer
    localparam int FA    = (MAX_OUT > 1) ? $clog2(MAX_OUT) : 1;
    localparam int DEPTH = 1 << FA;
    logic [DESC_W-1:0] fifo [DEPTH];
    logic [FA-1:0] wp, rp;
    logic [FA:0]   count;
    logic          push, pop;

    logic ar_fire, r_fire, arvalid_int;
    assign arvalid_int = gen_active && (count < (FA+1)'(MAX_OUT));
    // AXI: VALID must be low while ARESETn is low, so gate with reset combinationally
    assign arvalid = rst_n && arvalid_int;
    assign araddr  = cur_addr;
    assign arlen   = 8'((chunk / 16'(BPB)) - 16'd1);
    assign arsize  = 3'($clog2(BPB));
    assign arburst = 2'b01;                       // INCR
    assign ar_fire = arvalid && arready;
    assign push    = ar_fire;

    // ---------------- R handling ----------------
    logic [7:0] beat_cnt;
    logic [DESC_W-1:0] head;
    logic              head_phase;
    logic [ROW_W-1:0]  head_row;
    logic [WORD_W-1:0] head_word;
    logic [7:0]        head_len;
    assign head   = fifo[rp];
    assign {head_phase, head_row, head_word, head_len} = head;
    assign rready = 1'b1;                         // the buffers can always take a beat
    assign r_fire = rvalid && rready && (count != 0);
    assign pop    = r_fire && (beat_cnt == head_len);

    assign buf_we    = r_fire;
    assign buf_sel   = head_phase;
    assign buf_row   = head_row;
    assign buf_word  = head_word + WORD_W'(beat_cnt);
    assign buf_wdata = rdata;

    logic err_q, busy;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            gen_active <= 1'b0;
            gen_phase  <= 1'b0;
            gen_row    <= '0;
            gen_off    <= '0;
            row_addr   <= '0;
            wp <= '0; rp <= '0; count <= '0;
            beat_cnt   <= '0;
            err_q      <= 1'b0;
            busy       <= 1'b0;
            done       <= 1'b0;
            error      <= 1'b0;
        end else begin
            done  <= 1'b0;
            error <= 1'b0;
            if (start && !busy) begin
                gen_active <= 1'b1;
                gen_phase  <= 1'b0;
                gen_row    <= '0;
                gen_off    <= '0;
                row_addr   <= a_addr;
                err_q      <= 1'b0;
                busy       <= 1'b1;
                end else if (ar_fire) begin
                if (gen_off + chunk == row_bytes) begin
                    gen_off <= '0;
                    if (gen_row + 16'd1 == rows_in_phase) begin
                        gen_row <= '0;
                        if (gen_phase == 1'b0) begin
                            gen_phase <= 1'b1;
                            row_addr  <= b_addr;
                        end else begin
                            gen_active <= 1'b0;
                        end
                    end else begin
                        gen_row  <= gen_row + 16'd1;
                        row_addr <= row_addr + (gen_phase ? ldb : lda);
                    end
                end else begin
                    gen_off <= gen_off + chunk;
                end
            end

            if (push) begin
                fifo[wp] <= {gen_phase, ROW_W'(gen_row), WORD_W'(gen_off / 16'(BPB)), arlen};
                wp <= wp + 1'b1;
            end
            if (r_fire) begin
                if (rresp != 2'b00) err_q <= 1'b1;
                if (pop) begin
                    rp       <= rp + 1'b1;
                    beat_cnt <= '0;
                end else begin
                    beat_cnt <= beat_cnt + 8'd1;
                end
            end
            count <= count + (FA+1)'(push) - (FA+1)'(pop);

            if (busy && !gen_active && count == 0 && !start) begin
                busy  <= 1'b0;
                done  <= 1'b1;
                error <= err_q;
            end
        end
    end

`ifndef SYNTHESIS
    // internal consistency checks (Verilator --assert)
    always_ff @(posedge clk) if (rst_n) begin
        assert (!(r_fire && (rlast != (beat_cnt == head_len))))
            else $error("axi_rd_dma: RLAST on beat %0d of a %0d-beat burst", beat_cnt, head_len + 1);
        assert (!(rvalid && count == 0)) else $error("axi_rd_dma: R beat with no burst outstanding");
        assert (count <= (FA+1)'(MAX_OUT)) else $error("axi_rd_dma: descriptor FIFO overflow");
    end
`endif
endmodule
