// Simulation top: the accelerator plus the AXI4 protocol checker.
// cocotb drives the APB port and plays the AXI4 memory.
module tb_top #(
    parameter int DIM = 8,
    parameter int MAX_OUT_RD = 4,
    parameter int MAX_OUT_WR = 4
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              psel,
    input  logic              penable,
    input  logic              pwrite,
    input  logic [7:0]        paddr,
    input  logic [31:0]       pwdata,
    output logic [31:0]       prdata,
    output logic              pready,
    output logic              pslverr,
    output logic              irq,
    output logic              m_axi_arvalid,
    input  logic              m_axi_arready,
    output logic [31:0]       m_axi_araddr,
    output logic [7:0]        m_axi_arlen,
    output logic [2:0]        m_axi_arsize,
    output logic [1:0]        m_axi_arburst,
    input  logic              m_axi_rvalid,
    output logic              m_axi_rready,
    input  logic [DIM*8-1:0]  m_axi_rdata,
    input  logic [1:0]        m_axi_rresp,
    input  logic              m_axi_rlast,
    output logic              m_axi_awvalid,
    input  logic              m_axi_awready,
    output logic [31:0]       m_axi_awaddr,
    output logic [7:0]        m_axi_awlen,
    output logic [2:0]        m_axi_awsize,
    output logic [1:0]        m_axi_awburst,
    output logic              m_axi_wvalid,
    input  logic              m_axi_wready,
    output logic [DIM*8-1:0]  m_axi_wdata,
    output logic [DIM-1:0]    m_axi_wstrb,
    output logic              m_axi_wlast,
    input  logic              m_axi_bvalid,
    output logic              m_axi_bready,
    input  logic [1:0]        m_axi_bresp
);
    tpu_top #(.DIM(DIM), .MAX_OUT_RD(MAX_OUT_RD), .MAX_OUT_WR(MAX_OUT_WR)) u_dut (.*);

    axi4_master_checker #(.ADDR_W(32), .DW(DIM * 8), .MAX_OUT_RD(MAX_OUT_RD)) u_axi_chk (
        .clk, .rst_n,
        .arvalid(m_axi_arvalid), .arready(m_axi_arready), .araddr(m_axi_araddr), .arlen(m_axi_arlen),
        .arsize(m_axi_arsize), .arburst(m_axi_arburst),
        .rvalid(m_axi_rvalid), .rready(m_axi_rready), .rlast(m_axi_rlast),
        .awvalid(m_axi_awvalid), .awready(m_axi_awready), .awaddr(m_axi_awaddr), .awlen(m_axi_awlen),
        .awsize(m_axi_awsize), .awburst(m_axi_awburst),
        .wvalid(m_axi_wvalid), .wready(m_axi_wready), .wlast(m_axi_wlast), .wdata(m_axi_wdata),
        .wstrb(m_axi_wstrb), .bvalid(m_axi_bvalid), .bready(m_axi_bready)
    );
endmodule
