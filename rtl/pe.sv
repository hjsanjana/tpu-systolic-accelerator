// Processing element of the weight-stationary systolic array.
//
// Holds one int8 weight. Each cycle it multiplies the activation arriving
// from the left by that weight, adds the product to the partial sum arriving
// from above, and passes the activation right and the new partial sum down.
module pe #(
    parameter int ACC_W = 32
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    w_load,
    input  logic signed [7:0]       w_in,
    input  logic signed [7:0]       a_in,
    input  logic signed [ACC_W-1:0] p_in,
    output logic signed [7:0]       a_out,
    output logic signed [ACC_W-1:0] p_out
);
    logic signed [7:0]  w;
    logic signed [15:0] prod;

    assign prod = a_in * w;                 // signed 8 x 8 -> 16, -128 * -128 = 16384 fits

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            w     <= '0;
            a_out <= '0;
            p_out <= '0;
        end else begin
            if (w_load) w <= w_in;
            a_out <= a_in;
            p_out <= p_in + {{(ACC_W - 16){prod[15]}}, prod};
        end
    end
endmodule
