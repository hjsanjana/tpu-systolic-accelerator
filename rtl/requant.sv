// Output stage for one lane: optional ReLU, and for int8 output a rounding
// right shift followed by saturation (what a TPU's activation unit does
// before writing back quantized activations).
//
//   int32 out: y = relu ? max(x, 0) : x
//   int8  out: y = sat8(relu ? max(r, 0) : r),  r = (x + 2^(shift-1)) >>> shift  (shift > 0)
//                                                r = x                           (shift = 0)
// Rounding is half-up (towards +inf), computed in 33 bits so it cannot wrap.
module requant (
    input  logic signed [31:0] x,
    input  logic [4:0]         shift,
    input  logic               relu,
    output logic [31:0]        y32,
    output logic [7:0]         y8
);
    logic signed [32:0] xr, sh;

    always_comb begin
        xr = 33'(x);
        if (shift != 0) xr = xr + (33'sd1 <<< (shift - 5'd1));
        sh = xr >>> shift;
        if (relu && sh < 0) sh = '0;
        if (sh > 33'sd127)       y8 = 8'sd127;
        else if (sh < -33'sd128) y8 = 8'h80;
        else                     y8 = sh[7:0];
        y32 = (relu && x < 0) ? 32'd0 : x;
    end
endmodule
