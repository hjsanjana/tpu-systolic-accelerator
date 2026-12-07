// Matrix unit: DIM x DIM weight-stationary systolic array with input skew,
// output deskew and a valid/tag pipeline.
//
// Weights: PE(r, c) holds W[r][c]; load one row per cycle with w_load.
// Each cycle one activation vector enters (lane r goes to PE row r); the
// result vector for it (lane c = sum_r a[r] * W[r][c]) leaves L = 2*DIM - 1
// cycles later on out_vec, tagged with the in_tag it came in with.
//
//   in_vec lane r --[r regs skew]--> PE(r,0) -> PE(r,1) -> ... (activations move right)
//                                       |          |
//                                       v          v        (partial sums move down)
//   PE(DIM-1, c) --[DIM-1-c regs deskew]--> out_vec lane c
//
// Weights must not change while a vector is in flight: the controller waits
// for `busy` to clear before loading the next tile.
module mxu #(
    parameter int DIM   = 8,
    parameter int ACC_W = 32,
    parameter int TAG_W = 6
) (
    input  logic                   clk,
    input  logic                   rst_n,
    input  logic                   w_load,
    input  logic [$clog2(DIM)-1:0] w_row_idx,
    input  logic [DIM*8-1:0]       w_row,
    input  logic                   in_valid,
    input  logic [DIM*8-1:0]       in_vec,
    input  logic [TAG_W-1:0]       in_tag,
    output logic                   out_valid,
    output logic [DIM*ACC_W-1:0]   out_vec,
    output logic [TAG_W-1:0]       out_tag,
    output logic                   busy
);
    localparam int L = 2 * DIM - 1;

    // ---------------- input skew: row r is delayed r cycles ----------------
    logic signed [7:0] a_skew [DIM];
    assign a_skew[0] = in_vec[7:0];
    for (genvar r = 1; r < DIM; r++) begin : g_skew
        logic signed [7:0] sr [r];
        always_ff @(posedge clk) begin
            if (!rst_n) begin
                for (int i = 0; i < r; i++) sr[i] <= '0;
            end else begin
                sr[0] <= in_vec[r*8 +: 8];
                for (int i = 1; i < r; i++) sr[i] <= sr[i-1];
            end
        end
        assign a_skew[r] = sr[r-1];
    end

    // ---------------- PE grid ----------------
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [7:0]       a_h [DIM][DIM+1];   // a_h[r][c]: activation into PE(r, c)
    /* verilator lint_on UNUSEDSIGNAL */
    logic signed [ACC_W-1:0] p_v [DIM+1][DIM];   // p_v[r][c]: partial sum into PE(r, c)

    for (genvar r = 0; r < DIM; r++) begin : g_row
        assign a_h[r][0] = a_skew[r];
        for (genvar c = 0; c < DIM; c++) begin : g_col
            pe #(.ACC_W(ACC_W)) u_pe (
                .clk   (clk),
                .rst_n (rst_n),
                .w_load(w_load && (w_row_idx == r[$clog2(DIM)-1:0])),
                .w_in  (w_row[c*8 +: 8]),
                .a_in  (a_h[r][c]),
                .p_in  (p_v[r][c]),
                .a_out (a_h[r][c+1]),
                .p_out (p_v[r+1][c])
            );
        end
    end
    for (genvar c = 0; c < DIM; c++) begin : g_top
        assign p_v[0][c] = '0;
    end

    // ---------------- output deskew: column c is delayed DIM-1-c cycles ----------------
    for (genvar c = 0; c < DIM; c++) begin : g_deskew
        localparam int D = DIM - 1 - c;
        if (D == 0) begin : g_direct
            assign out_vec[c*ACC_W +: ACC_W] = p_v[DIM][c];
        end else begin : g_delay
            logic [ACC_W-1:0] dr [D];
            always_ff @(posedge clk) begin
                if (!rst_n) begin
                    for (int i = 0; i < D; i++) dr[i] <= '0;
                end else begin
                    dr[0] <= p_v[DIM][c];
                    for (int i = 1; i < D; i++) dr[i] <= dr[i-1];
                end
            end
            assign out_vec[c*ACC_W +: ACC_W] = dr[D-1];
        end
    end

    // ---------------- valid / tag pipeline, L stages ----------------
    logic [L-1:0]     vpipe;
    logic [TAG_W-1:0] tpipe [L];
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            vpipe <= '0;
            for (int i = 0; i < L; i++) tpipe[i] <= '0;
        end else begin
            vpipe <= {vpipe[L-2:0], in_valid};
            tpipe[0] <= in_tag;
            for (int i = 1; i < L; i++) tpipe[i] <= tpipe[i-1];
        end
    end
    assign out_valid = vpipe[L-1];
    assign out_tag   = tpipe[L-1];
    assign busy      = |vpipe;

`ifndef SYNTHESIS
    initial assert (DIM >= 2 && (DIM & (DIM - 1)) == 0) else $fatal(1, "DIM must be a power of two >= 2");
`endif
endmodule
