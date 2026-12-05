# attention-architecture

My solution to the **ARCH Lab PhD-applicant Attention task** (<https://archlabs.us/apply/task26ai/>):
a simplified scaled dot-product attention unit in Verilog, with a bit-accurate Python golden model.

```
Q = X·Wq, K = X·Wk, V = X·Wv,  S = Q·Kᵀ / √d_k,  P = softmax(S),  O = P·V
```

## Status
- [x] Python reference model (float + fixed-point): `model/ref_model.py`
- [x] Test vectors: `data/hand/` (2×3, d_k=2), `data/random/` (4×4, d_k=4)
- [ ] RTL (`rtl/`), testbench + Makefile (`tb/`), waveforms (`waves/`), RTL-vs-golden comparison (`model/compare.py`)

## Quick start
```bash
python3 model/ref_model.py                      # hand example, Q8.8
python3 model/ref_model.py --example random --seq 4 --dmodel 4 --dk 4 --seed 1
python3 model/ref_model.py -h                   # all options (bit-width, LUT size, ...)
```

## File format
- `*.txt`: decimal, one matrix row per line, whitespace-separated.
- `*.hex`: two's-complement hex (`DATA_W` bits), one row per line, row-major; load with `$readmemh` into a flat memory.
- `golden_*.hex`: expected fixed-point intermediates (Q, K, V, S, S scaled, P, O) for RTL debug.
- `params.vh`: `SEQ_LEN`, `D_MODEL`, `D_K`, `DATA_W`, `FRAC_W`, `PFRAC_W`, `LUT_BITS`.

## Number format (v1)
Data signed Q8.8 (16 bit); MAC accumulator ≥ 34 bit, round-half-up + saturation on requantize;
softmax = max-subtraction → 2^(x·log2 e) via shift + 16-entry LUT → divide by row sum; probabilities UQ1.8.

See `docs/day1_guide.md` for the design rationale.
