`timescale 1ns/1ps
module tb_mac;
    reg  [3:0] a, b;
    reg        clk, clear;
    wire [7:0] q;
    integer    errors;

    mac dut (.a(a), .b(b), .clk(clk), .clear(clear), .q(q));

    initial clk = 0;
    always #5 clk = ~clk;

    // 한 클럭 주고, q가 기대값과 같은지 확인
    task step(input [3:0] ta, input [3:0] tb_, input [7:0] expected);
        begin
            a = ta; b = tb_;
            @(posedge clk); #1;
            if (q === expected)
                $display("PASS: %0d*%0d -> q=%0d", ta, tb_, q);
            else begin
                $display("FAIL: %0d*%0d -> q=%0d (expected %0d)", ta, tb_, q, expected);
                errors = errors + 1;
            end
        end
    endtask

    initial begin
        $dumpfile("waves/mac.vcd");
        $dumpvars(0, tb_mac);
        errors = 0;

        // 초기화
        a = 0; b = 0; clear = 1;
        @(posedge clk); #1;
        clear = 0;
        if (q !== 0) begin $display("FAIL: clear -> q=%0d", q); errors = errors + 1; end

        step(3, 4, 12);      // 0 + 12
        step(2, 5, 22);      // 12 + 10
        step(15, 15, 247);   // 22 + 225
        step(15, 15, 216);   // 247 + 225 = 472 -> 8비트 넘침: 472 - 256 = 216

        // 다시 초기화
        clear = 1;
        @(posedge clk); #1;
        clear = 0;
        if (q !== 0) begin $display("FAIL: clear2 -> q=%0d", q); errors = errors + 1; end

        if (errors == 0) $display("ALL TESTS PASSED");
        else             $display("%0d TEST(S) FAILED", errors);
        $finish;
    end
endmodule