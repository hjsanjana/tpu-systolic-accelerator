// TPU-style matrix-multiply accelerator: C = A x B
//   A: M x K int8 (row-major, row stride lda bytes)
//   B: K x N int8 (row-major, row stride ldb bytes)
//   C: M x N int32, or int8 after rounding shift + saturation (row stride ldc bytes)
//
//   APB (CSRs) ---> controller ---> read DMA ---AXI4 AR/R---> memory
//                       |              | A buffer (M_MAX x K_MAX bytes)
//                       |              | B buffer (K_MAX x N_MAX bytes)
//                       v              v
//                  DIM x DIM weight-stationary systolic array (int8 x int8 -> int32)
//                       |
//                  accumulators (M_MAX x DIM int32) ---> requant ---> write DMA ---AXI4 AW/W/B--->
//
// Schedule: load A and B; then for each N-tile nt, for each K-tile kt: load the
// DIM x DIM weight tile B[kt][nt] (DIM cycles), stream the M rows of A[:, kt]
// (M cycles), drain the array (2*DIM-1 cycles) while the accumulators add the
// partial products; after the last K-tile, write the tile's M rows of C.
//
// CSR map (32-bit, APB):
//   0x00 CTRL    [0] start (write 1)  [1] relu  [2] int8 output
//   0x04 STATUS  [0] busy  [1] done (W1C)  [2] error (W1C)  [7:4] error code
//                error codes: 1 bad dimensions, 2 misaligned address/stride,
//                3 read response error, 4 write response error
//   0x08 A_ADDR  0x0C B_ADDR  0x10 C_ADDR
//   0x14 M       0x18 K       0x1C N
//   0x20 LDA     0x24 LDB     0x28 LDC
//   0x2C SHIFT   [4:0] requantization shift (int8 output)
//   0x30 PERF_BUSY     0x34 PERF_LOAD     0x38 PERF_COMPUTE  0x3C PERF_STORE
//   0x40 PERF_RD_BEATS 0x44 PERF_WR_BEATS 0x48 PERF_MAC_CYCLES (cycles a vector entered the array)
//   0x4C ID      {"TP", 8'(M_MAX), 8'(DIM)}
module tpu_top #(
    parameter int DIM        = 8,
    parameter int M_MAX      = 64,
    parameter int K_MAX      = 256,
    parameter int N_MAX      = 64,
    parameter int ADDR_W     = 32,
    parameter int MAX_OUT_RD = 4,
    parameter int MAX_OUT_WR = 4,
    localparam int DW        = DIM * 8
) (
    input  logic              clk,
    input  logic              rst_n,
    // APB slave
    input  logic              psel,
    input  logic              penable,
    input  logic              pwrite,
    input  logic [7:0]        paddr,
    input  logic [31:0]       pwdata,
    output logic [31:0]       prdata,
    output logic              pready,
    output logic              pslverr,
    output logic              irq,
    // AXI4 master
    output logic              m_axi_arvalid,
    input  logic              m_axi_arready,
    output logic [ADDR_W-1:0] m_axi_araddr,
    output logic [7:0]        m_axi_arlen,
    output logic [2:0]        m_axi_arsize,
    output logic [1:0]        m_axi_arburst,
    input  logic              m_axi_rvalid,
    output logic              m_axi_rready,
    input  logic [DW-1:0]     m_axi_rdata,
    input  logic [1:0]        m_axi_rresp,
    input  logic              m_axi_rlast,
    output logic              m_axi_awvalid,
    input  logic              m_axi_awready,
    output logic [ADDR_W-1:0] m_axi_awaddr,
    output logic [7:0]        m_axi_awlen,
    output logic [2:0]        m_axi_awsize,
    output logic [1:0]        m_axi_awburst,
    output logic              m_axi_wvalid,
    input  logic              m_axi_wready,
    output logic [DW-1:0]     m_axi_wdata,
    output logic [DW/8-1:0]   m_axi_wstrb,
    output logic              m_axi_wlast,
    input  logic              m_axi_bvalid,
    output logic              m_axi_bready,
    input  logic [1:0]        m_axi_bresp
);
    localparam int KW    = K_MAX / DIM;            // A-buffer words per row
    localparam int NW    = N_MAX / DIM;            // B-buffer words per row
    localparam int MW    = $clog2(M_MAX);
    localparam int L     = 2 * DIM - 1;            // array latency
    localparam int ROW_W = $clog2(K_MAX > M_MAX ? K_MAX : M_MAX);
    localparam int WRD_W = $clog2((K_MAX > N_MAX ? K_MAX : N_MAX) / DIM);
    localparam int LD    = $clog2(DIM);

    // ======================= CSRs =======================
    logic [ADDR_W-1:0] a_addr, b_addr, c_addr, lda, ldb, ldc;
    logic [31:0] m_reg, k_reg, n_reg;
    logic [4:0]  shift;
    logic        relu, out_int8;
    logic        st_done, st_err;
    logic [3:0]  err_code;
    logic [31:0] perf_busy, perf_load, perf_compute, perf_store, perf_mac;
    logic [31:0] rd_beats, wr_beats;
    logic        busy, start_req;

    wire apb_wr = psel && penable && pwrite;
    wire apb_rd = psel && !pwrite;
    logic addr_ok;
    assign addr_ok = (paddr[1:0] == 2'b00) && (paddr <= 8'h4C);
    assign pready  = 1'b1;
    assign pslverr = psel && penable && !addr_ok;
    assign start_req = apb_wr && addr_ok && paddr == 8'h00 && pwdata[0] && !busy;

    always_comb begin
        prdata = '0;
        if (apb_rd) begin
            case (paddr)
                8'h00: prdata = {29'd0, out_int8, relu, 1'b0};
                8'h04: prdata = {24'd0, err_code, 1'b0, st_err, st_done, busy};
                8'h08: prdata = a_addr;
                8'h0C: prdata = b_addr;
                8'h10: prdata = c_addr;
                8'h14: prdata = m_reg;
                8'h18: prdata = k_reg;
                8'h1C: prdata = n_reg;
                8'h20: prdata = lda;
                8'h24: prdata = ldb;
                8'h28: prdata = ldc;
                8'h2C: prdata = {27'd0, shift};
                8'h30: prdata = perf_busy;
                8'h34: prdata = perf_load;
                8'h38: prdata = perf_compute;
                8'h3C: prdata = perf_store;
                8'h40: prdata = rd_beats;
                8'h44: prdata = wr_beats;
                8'h48: prdata = perf_mac;
                8'h4C: prdata = {16'h5450, 8'(M_MAX), 8'(DIM)};
                default: prdata = '0;
            endcase
        end
    end

    // ======================= controller =======================
    typedef enum logic [3:0] {S_IDLE, S_CHECK, S_LOAD, S_WLOAD, S_STREAM, S_DRAIN, S_STORE, S_FINISH} state_t;
    state_t state;
    logic [15:0] nt, kt, num_nt, num_kt;
    logic [15:0] m_cnt;
    logic [LD-1:0] w_cnt;
    logic [$clog2(L)-1:0] d_cnt;
    logic rd_start, rd_done, rd_err, wr_start, wr_done, wr_err;
    logic [3:0] fin_code;

    assign busy   = (state != S_IDLE);
    assign irq    = st_done || st_err;
    assign num_kt = k_reg[15:0] >> LD;
    assign num_nt = n_reg[15:0] >> LD;

    // configuration checks (S_CHECK)
    logic bad_dims, bad_align;
    logic [ADDR_W-1:0] c_chunk;
    assign c_chunk  = out_int8 ? ADDR_W'(DIM) : ADDR_W'(4 * DIM);
    assign bad_dims = (m_reg == 0) || (m_reg > M_MAX) || (k_reg == 0) || (k_reg > K_MAX) ||
                      (n_reg == 0) || (n_reg > N_MAX) || (k_reg[LD-1:0] != 0) || (n_reg[LD-1:0] != 0);
    assign bad_align = (a_addr[LD-1:0] != 0) || (lda[LD-1:0] != 0) || (b_addr[LD-1:0] != 0) ||
                       (ldb[LD-1:0] != 0) || ((c_addr & (c_chunk - 1)) != 0) || ((ldc & (c_chunk - 1)) != 0);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            a_addr <= '0; b_addr <= '0; c_addr <= '0; lda <= '0; ldb <= '0; ldc <= '0;
            m_reg <= '0; k_reg <= '0; n_reg <= '0; shift <= '0; relu <= 1'b0; out_int8 <= 1'b0;
            st_done <= 1'b0; st_err <= 1'b0; err_code <= '0;
            perf_busy <= '0; perf_load <= '0; perf_compute <= '0; perf_store <= '0; perf_mac <= '0;
            rd_beats <= '0; wr_beats <= '0;
            state <= S_IDLE;
            nt <= '0; kt <= '0; m_cnt <= '0; w_cnt <= '0; d_cnt <= '0;
            rd_start <= 1'b0; wr_start <= 1'b0; fin_code <= '0;
        end else begin
            rd_start <= 1'b0;
            wr_start <= 1'b0;

            // ---- APB writes (configuration is ignored while busy) ----
            if (apb_wr && addr_ok) begin
                if (!busy) begin
                    case (paddr)
                        8'h00: begin relu <= pwdata[1]; out_int8 <= pwdata[2]; end
                        8'h08: a_addr <= pwdata;
                        8'h0C: b_addr <= pwdata;
                        8'h10: c_addr <= pwdata;
                        8'h14: m_reg  <= pwdata;
                        8'h18: k_reg  <= pwdata;
                        8'h1C: n_reg  <= pwdata;
                        8'h20: lda    <= pwdata;
                        8'h24: ldb    <= pwdata;
                        8'h28: ldc    <= pwdata;
                        8'h2C: shift  <= pwdata[4:0];
                        default: ;
                    endcase
                end
                if (paddr == 8'h04) begin                 // write-1-to-clear
                    if (pwdata[1]) st_done <= 1'b0;
                    if (pwdata[2]) begin st_err <= 1'b0; err_code <= '0; end
                end
            end

            // ---- perf counters ----
            if (busy) perf_busy <= perf_busy + 32'd1;
            if (state == S_LOAD) perf_load <= perf_load + 32'd1;
            if (state == S_WLOAD || state == S_STREAM || state == S_DRAIN) perf_compute <= perf_compute + 32'd1;
            if (state == S_STORE) perf_store <= perf_store + 32'd1;
            if (state == S_STREAM) perf_mac <= perf_mac + 32'd1;
            if (m_axi_rvalid && m_axi_rready) rd_beats <= rd_beats + 32'd1;
            if (m_axi_wvalid && m_axi_wready) wr_beats <= wr_beats + 32'd1;

            unique case (state)
                S_IDLE: if (start_req) begin
                    st_done <= 1'b0; st_err <= 1'b0; err_code <= '0;
                    perf_busy <= '0; perf_load <= '0; perf_compute <= '0; perf_store <= '0; perf_mac <= '0;
                    rd_beats <= '0; wr_beats <= '0;
                    state <= S_CHECK;
                end
                S_CHECK: begin
                    if (bad_dims) begin
                        fin_code <= 4'd1; state <= S_FINISH;
                    end else if (bad_align) begin
                        fin_code <= 4'd2; state <= S_FINISH;
                    end else begin
                        rd_start <= 1'b1; state <= S_LOAD;
                    end
                end
                S_LOAD: if (rd_done) begin
                    if (rd_err) begin
                        fin_code <= 4'd3; state <= S_FINISH;
                    end else begin
                        nt <= '0; kt <= '0; w_cnt <= '0; state <= S_WLOAD;
                    end
                end
                S_WLOAD: begin
                    w_cnt <= w_cnt + 1'b1;
                    if (w_cnt == LD'(DIM - 1)) begin
                        m_cnt <= '0; state <= S_STREAM;
                    end
                end
                S_STREAM: begin
                    m_cnt <= m_cnt + 16'd1;
                    if (m_cnt + 16'd1 == m_reg[15:0]) begin
                        d_cnt <= '0; state <= S_DRAIN;
                    end
                end
                S_DRAIN: begin
                    d_cnt <= d_cnt + 1'b1;
                    if (d_cnt == ($clog2(L))'(L - 1)) begin
                        if (kt + 16'd1 == num_kt) begin
                            wr_start <= 1'b1; state <= S_STORE;
                        end else begin
                            kt <= kt + 16'd1; w_cnt <= '0; state <= S_WLOAD;
                        end
                    end
                end
                S_STORE: if (wr_done) begin
                    if (wr_err) begin
                        fin_code <= 4'd4; state <= S_FINISH;
                    end else if (nt + 16'd1 == num_nt) begin
                        fin_code <= 4'd0; state <= S_FINISH;
                    end else begin
                        nt <= nt + 16'd1; kt <= '0; w_cnt <= '0; state <= S_WLOAD;
                    end
                end
                S_FINISH: begin
                    st_done  <= 1'b1;
                    st_err   <= (fin_code != 0);
                    err_code <= fin_code;
                    state    <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end

    // ======================= buffers =======================
    logic [DW-1:0] abuf [M_MAX * KW];
    logic [DW-1:0] bbuf [K_MAX * NW];
    logic              rbuf_we, rbuf_sel;
    logic [ROW_W-1:0]  rbuf_row;
    logic [WRD_W-1:0]  rbuf_word;
    logic [DW-1:0]     rbuf_wdata;

    always_ff @(posedge clk) begin
        if (rbuf_we) begin
            if (!rbuf_sel) abuf[{rbuf_row[MW-1:0], rbuf_word[$clog2(KW)-1:0]}] <= rbuf_wdata;
            else           bbuf[{rbuf_row[$clog2(K_MAX)-1:0], rbuf_word[$clog2(NW)-1:0]}] <= rbuf_wdata;
        end
    end

    // ======================= systolic array =======================
    logic              w_load, in_valid, out_valid, mxu_busy;
    logic [LD-1:0]     w_row_idx;
    logic [DW-1:0]     w_row, in_vec;
    logic [MW-1:0]     in_tag, out_tag;
    logic [DIM*32-1:0] out_vec;

    assign w_load    = (state == S_WLOAD);
    assign w_row_idx = w_cnt;
    assign w_row     = bbuf[{($clog2(K_MAX))'(kt * DIM) + ($clog2(K_MAX))'(w_cnt), ($clog2(NW))'(nt)}];
    assign in_valid  = (state == S_STREAM);
    assign in_vec    = abuf[{MW'(m_cnt), ($clog2(KW))'(kt)}];
    assign in_tag    = MW'(m_cnt);

    mxu #(.DIM(DIM), .ACC_W(32), .TAG_W(MW)) u_mxu (
        .clk, .rst_n, .w_load, .w_row_idx, .w_row, .in_valid, .in_vec, .in_tag,
        .out_valid, .out_vec, .out_tag, .busy(mxu_busy)
    );

    // ======================= accumulators =======================
    logic [DIM*32-1:0] acc [M_MAX];
    logic [DIM*32-1:0] acc_sum;
    always_comb begin
        for (int i = 0; i < DIM; i++)
            acc_sum[i*32 +: 32] = (kt == 0) ? out_vec[i*32 +: 32] : acc[out_tag][i*32 +: 32] + out_vec[i*32 +: 32];
    end
    always_ff @(posedge clk) begin
        if (out_valid) acc[out_tag] <= acc_sum;
    end

    // ======================= DMA engines =======================
    axi_rd_dma #(.DIM(DIM), .ADDR_W(ADDR_W), .M_MAX(M_MAX), .K_MAX(K_MAX), .N_MAX(N_MAX), .MAX_OUT(MAX_OUT_RD)) u_rd (
        .clk, .rst_n, .start(rd_start), .a_addr, .lda, .b_addr, .ldb,
        .m_rows(m_reg[15:0]), .k_dim(k_reg[15:0]), .n_dim(n_reg[15:0]),
        .done(rd_done), .error(rd_err),
        .buf_we(rbuf_we), .buf_sel(rbuf_sel), .buf_row(rbuf_row), .buf_word(rbuf_word), .buf_wdata(rbuf_wdata),
        .arvalid(m_axi_arvalid), .arready(m_axi_arready), .araddr(m_axi_araddr), .arlen(m_axi_arlen),
        .arsize(m_axi_arsize), .arburst(m_axi_arburst),
        .rvalid(m_axi_rvalid), .rready(m_axi_rready), .rdata(m_axi_rdata), .rresp(m_axi_rresp), .rlast(m_axi_rlast)
    );

    logic [MW-1:0] acc_rd_row;
    axi_wr_dma #(.DIM(DIM), .ADDR_W(ADDR_W), .M_MAX(M_MAX), .MAX_OUT(MAX_OUT_WR)) u_wr (
        .clk, .rst_n, .start(wr_start), .c_addr, .ldc, .m_rows(m_reg[15:0]), .n_tile(nt),
        .out_int8, .relu, .shift, .done(wr_done), .error(wr_err),
        .acc_row(acc_rd_row), .acc_data(acc[acc_rd_row]),
        .awvalid(m_axi_awvalid), .awready(m_axi_awready), .awaddr(m_axi_awaddr), .awlen(m_axi_awlen),
        .awsize(m_axi_awsize), .awburst(m_axi_awburst),
        .wvalid(m_axi_wvalid), .wready(m_axi_wready), .wdata(m_axi_wdata), .wstrb(m_axi_wstrb), .wlast(m_axi_wlast),
        .bvalid(m_axi_bvalid), .bready(m_axi_bready), .bresp(m_axi_bresp)
    );

`ifndef SYNTHESIS
    always_ff @(posedge clk) if (rst_n) begin
        assert (!(out_valid && 32'(out_tag) >= m_reg)) else $error("tpu: accumulator tag %0d >= M", out_tag);
        assert (!(state == S_WLOAD && mxu_busy)) else $error("tpu: weights changed with data in the array");
        assert (!(state == S_STORE && out_valid)) else $error("tpu: accumulation during write-back");
    end
`endif
endmodule
