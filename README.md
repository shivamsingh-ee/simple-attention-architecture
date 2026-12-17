# Simple Attention Architecture - Shivam Singh (draft for review)

ARCH Lab pre-interview task: scaled dot-product attention in SystemVerilog.
Attention(Q,K,V) = softmax(QK^T / sqrt(dk)) V, with Q=XWq, K=XWk, V=XWv.

## Design choices
- Size: N=4 tokens, D=4, DK=4 (parameterized). Small enough to verify by hand.
- Fixed point Q8.8 everywhere (16-bit). Products accumulate in 32-bit, shifted back.
  Trade-off: 8 fractional bits give ~0.004 resolution; range +-128 avoids overflow
  for unit-scale embeddings. Wider accumulators cost area, narrower risks saturation.
- Scaling: DK=4, sqrt=2, implemented as arithmetic shift. General DK would use a
  constant multiply by 1/sqrt(DK) instead of a divider.
- Softmax approximation: subtract row max (numerical stability), exp(-t) from a
  33-entry LUT at 0.25 steps up to t=8, then divide by row sum. Weights Q0.16.
  Trade-off: LUT is cheap and deterministic; 0.25 step quantizes weights, expected
  output error vs float golden about 0.01-0.02. Finer LUT or interpolation improves
  accuracy at area cost. Division is per-row (N divisions), not per element pair.
- Architecture: parallel/unrolled datapath, one start pulse, done next cycle.
  Trade-off: lowest latency and simplest control, but multiplier count grows as
  O(N*D*DK + N^2*DK). A sequential MAC array would reuse few multipliers over many
  cycles - better area/energy for large N, worse latency. Next step: tiled MAC
  array with Q/K/V buffers in SRAM and pipelined softmax.
- Memory: inputs are register arrays loaded by testbench from hex files; a real
  design would stream tiles from SRAM/DRAM to avoid O(N^2) score storage
  (FlashAttention-style online softmax).

## Files
- rtl/attention.sv - design
- tb/tb_attention.sv - testbench, $readmemh inputs, VCD dump, output file
- data/x.hex wq.hex wk.hex wv.hex - Q8.8 hex inputs, row-major
- data/expected.txt - float golden output
- scripts/golden.py - golden model, regenerates data, checks softmax rows sum to 1

## Run
python3 scripts/golden.py
iverilog -g2012 -o sim rtl/attention.sv tb/tb_attention.sv && vvp sim
Compare data/output.txt with data/expected.txt within ~0.02.
Note: iverilog was not installed on the drafting machine, so RTL simulation still
needs a run before submission; Python golden model was executed and passed.

## Worked example
X row0 = [1, 0.5, -0.5, 0], Wq=I so Q row0 same. Scores row0 after scaling:
[0.6875, 0.1875, 0.25, -0.3125]. Softmax: [0.3817, 0.2315, 0.2464, 0.1404].
Output row0: [0.4347, 0.5455, 0.2415, 0.0247].

## Application process (from archlabs.us/apply, Dec 17 2026)
1. Online form on apply page (fields not visible in text fetch - needs browser).
2. Complete task, public repository with source, testbench, inputs, README.
3. Email Prof. Jayasena, subject includes "I want to join ARCH Lab", confirm form
   submitted, name task, link repository, state start availability.
Do not email until Shivam reviews and repository is public.
