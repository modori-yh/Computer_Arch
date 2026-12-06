module dot (
    input  [3:0] a, b,     
    input        clk, clear,
    output reg [9:0] q,    
    output reg       done  
);
    reg  [2:0] j;          
    wire [7:0] c = a * b;

    always @(posedge clk) begin
        if (clear) begin
            j <= 0;
            q <= 0;
            done <= 0;
        end else if (j < 4) begin
            q <= q + c;
            j <= j + 1;
            if (j == 3) done <= 1;
        end
    end
endmodule