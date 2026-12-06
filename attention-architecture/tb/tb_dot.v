`timescale 1ns/1ps
module tb_dot;
    reg  [3:0] a, b;
    reg        clk, clear;
    wire [9:0] q;
    wire       done;

    dot dut (.a(a), .b(b), .clk(clk), .clear(clear), .q(q), .done(done));

    initial clk = 0;
    always #5 clk = ~clk;

    initial begin
        $dumpfile("waves/dot.vcd");
        $dumpvars(0, tb_dot);
        a = 0; b = 0; clear = 1;
        @(posedge clk); #1; clear = 0;

        a = 1; b = 5;  @(posedge clk); #1;
        a = 2; b = 6;  @(posedge clk); #1;
        a = 3; b = 7;  @(posedge clk); #1;
        a = 4; b = 8;  @(posedge clk); #1;

        if (q === 70 && done === 1) $display("PASS: dot = %0d, done = %0d", q, done);
        else $display("FAIL: dot = %0d, done = %0d (expected 70, 1)", q, done);
        $finish;
    end
endmodule