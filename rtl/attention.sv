// Simple scaled dot-product attention, fixed point Q8.8.
// N tokens, D model dim, DK head dim. One start pulse -> done next cycle.
// Parallel (unrolled) datapath for clarity; see README for trade-offs.
module attention #(
  parameter int N = 4,
  parameter int D = 4,
  parameter int DK = 4
)(
  input  logic clk,
  input  logic rst_n,
  input  logic start,
  input  logic signed [15:0] x  [N][D],
  input  logic signed [15:0] wq [D][DK],
  input  logic signed [15:0] wk [D][DK],
  input  logic signed [15:0] wv [D][DK],
  output logic signed [15:0] out [N][DK],
  output logic done
);
  // exp(-t) LUT, t = index/4, value Q0.16, index 0..32 (t up to 8)
  function logic [15:0] exp_neg_lut(input int idx);
    case (idx)
      0: return 16'd65535; 1: return 16'd51039; 2: return 16'd39750;
      3: return 16'd30957; 4: return 16'd24109; 5: return 16'd18776;
      6: return 16'd14623; 7: return 16'd11390; 8: return 16'd8871;
      9: return 16'd6909; 10: return 16'd5380; 11: return 16'd4190;
      12: return 16'd3263; 13: return 16'd2541; 14: return 16'd1979;
      15: return 16'd1541; 16: return 16'd1200; 17: return 16'd935;
      18: return 16'd728; 19: return 16'd567; 20: return 16'd442;
      21: return 16'd344; 22: return 16'd268; 23: return 16'd209;
      24: return 16'd163; 25: return 16'd127; 26: return 16'd99;
      27: return 16'd77; 28: return 16'd60; 29: return 16'd47;
      30: return 16'd36; 31: return 16'd28; default: return 16'd22;
    endcase
  endfunction

  logic signed [15:0] q [N][DK], k [N][DK], v [N][DK];
  logic signed [31:0] score [N][N];      // Q8.8 scaled score in 32b
  logic [15:0] weight [N][N];
  logic signed [31:0] aq, ak, av, acc32, mx, diff;
  logic [31:0] denom;
  logic [15:0] e [N];
  logic signed [47:0] acc48;
  int idx;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      done <= 1'b0;
      for (int i=0;i<N;i++) for (int j=0;j<DK;j++) out[i][j] <= '0;
    end else begin
      done <= 1'b0;
      if (start) begin
        // Q,K,V projections: (Q8.8 * Q8.8) >> 8
        for (int i=0;i<N;i++) for (int j=0;j<DK;j++) begin
 aq=0; ak=0; av=0;
          for (int d=0;d<D;d++) begin
            aq += (32'(x[i][d]) * 32'(wq[d][j])) >>> 8;
            ak += (32'(x[i][d]) * 32'(wk[d][j])) >>> 8;
            av += (32'(x[i][d]) * 32'(wv[d][j])) >>> 8;
          end
          q[i][j] = aq[15:0]; k[i][j] = ak[15:0]; v[i][j] = av[15:0];
        end
        // Scores S = QK^T / sqrt(DK); DK=4 so divide by 2 (shift)
        for (int i=0;i<N;i++) for (int j=0;j<N;j++) begin
 acc32=0;
          for (int d=0;d<DK;d++)
            acc32 += (32'(q[i][d]) * 32'(k[j][d])) >>> 8;
          score[i][j] = acc32 >>> 1; // sqrt(4)=2; general DK: multiply by 1/sqrt(DK)
        end
        // Softmax per row: subtract max, exp LUT, normalize
        for (int i=0;i<N;i++) begin
 mx = score[i][0];
 denom = 0;
          for (int j=1;j<N;j++) if (score[i][j] > mx) mx = score[i][j];
          for (int j=0;j<N;j++) begin
 diff = mx - score[i][j];
 idx = diff >>> 6;
            if (idx > 32) idx = 32;
            e[j] = exp_neg_lut(idx);
            denom += 32'(e[j]);
          end
          for (int j=0;j<N;j++)
            weight[i][j] = (denom==0) ? 16'd0 : 16'((32'(e[j]) << 16) / denom);
        end
        // Output O = softmax(S) V ; weight Q0.16 * V Q8.8 >> 16
        for (int i=0;i<N;i++) for (int j=0;j<DK;j++) begin
 acc48=0;
          for (int t=0;t<N;t++)
            acc48 += (48'(weight[i][t]) * 48'(v[t][j])) >>> 16;
          out[i][j] <= acc48[15:0];
        end
        done <= 1'b1;
      end
    end
  end
endmodule
