`timescale 1ns/1ps
module tb_attention;
  localparam int N=4, D=4, DK=4;
  logic clk=0, rst_n=0, start=0, done;
  logic signed [15:0] x[N][D], wq[D][DK], wk[D][DK], wv[D][DK], out[N][DK];
  logic [15:0] x_flat[N*D], wq_flat[D*DK], wk_flat[D*DK], wv_flat[D*DK];
  int fd;
  attention #(.N(N),.D(D),.DK(DK)) dut(.clk,.rst_n,.start,.x,.wq,.wk,.wv,.out,.done);
  always #5 clk = ~clk;
  initial begin
    $dumpfile("attention.vcd"); $dumpvars(0, tb_attention);
    $readmemh("data/x.hex", x_flat); $readmemh("data/wq.hex", wq_flat);
    $readmemh("data/wk.hex", wk_flat); $readmemh("data/wv.hex", wv_flat);
    for (int i=0;i<N;i++) for (int j=0;j<D;j++) x[i][j]=x_flat[i*D+j];
    for (int i=0;i<D;i++) for (int j=0;j<DK;j++) begin
      wq[i][j]=wq_flat[i*DK+j]; wk[i][j]=wk_flat[i*DK+j]; wv[i][j]=wv_flat[i*DK+j];
    end
    repeat(2) @(posedge clk); rst_n=1;
    @(posedge clk); start=1; @(posedge clk); start=0;
    wait(done); @(posedge clk);
    fd=$fopen("data/output.txt","w");
    for (int i=0;i<N;i++) begin
      for (int j=0;j<DK;j++) begin
        $write("%f ", $itor(out[i][j])/256.0);
        $fwrite(fd, "%f ", $itor(out[i][j])/256.0);
      end
      $write("\n"); $fwrite(fd,"\n");
    end
    $fclose(fd); $display("DONE - compare data/output.txt with data/expected.txt (tol ~0.02, exp LUT)");
    $finish;
  end
endmodule
