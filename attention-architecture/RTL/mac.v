module mac (
    input [3:0]a,b,
    input clk,clear,
    output reg [7:0] q
);
wire [7:0] c;
assign c = a*b;

always @(posedge clk) begin
    if (clear) q <= 0;
    else q <= q + c;
end
endmodule