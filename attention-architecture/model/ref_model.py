#!/usr/bin/env python3
"""
Scaled Dot-Product Attention reference model (golden model for RTL).

  Q = X Wq,  K = X Wk,  V = X Wv
  S = Q K^T
  S' = S / sqrt(d_k)
  P = softmax(S')   (row-wise)
  O = P V

Two modes, run together and compared:
  * float : numpy float64, "the truth"
  * fixed : bit-accurate integer model of what the RTL will do
            (signed Q-format, saturation, round-half-up, base-2 exp LUT softmax)

Usage examples (WSL2 Ubuntu):
  python3 model/ref_model.py                         # hand example, Q8.8
  python3 model/ref_model.py --bits 12 --frac 6      # bit-width sweep
  python3 model/ref_model.py --example random --seq 4 --dmodel 4 --dk 4 --seed 1
  python3 model/ref_model.py --lut-bits 2            # coarser softmax LUT

Files written to <outdir>/ (default: data/<example>/):
  X.txt Wq.txt Wk.txt Wv.txt            decimal, one matrix row per line (human readable)
  X.hex Wq.hex Wk.hex Wv.hex            two's-complement hex, one row per line ($readmemh)
  golden_{Q,K,V,S,Sscaled,P,O}.hex      expected intermediates (fixed-point), for RTL debug
  golden_O_float.txt                    float reference output
  params.vh                             `define macros for the RTL/testbench
"""
import argparse
import math
import os

import numpy as np

np.set_printoptions(precision=4, suppress=True, linewidth=120)


# ----------------------------------------------------------------------------
# Input data
# ----------------------------------------------------------------------------
def hand_example():
    """seq_len=2, d_model=3, d_k=2. Small integers so it can be checked by hand."""
    X = np.array([[1, 0, 1],
                  [0, 1, 1]], dtype=float)
    Wq = np.array([[1, 0],
                   [0, 1],
                   [1, 1]], dtype=float)
    Wk = np.array([[1, 1],
                   [0, 1],
                   [1, 0]], dtype=float)
    Wv = np.array([[1, 0],
                   [0, 2],
                   [0, 1]], dtype=float)
    return X, Wq, Wk, Wv


def random_example(seq, dmodel, dk, seed):
    rng = np.random.default_rng(seed)
    # values in [-1, 1) on a 1/16 grid -> exactly representable in Q*.4 and above
    X = np.round(rng.uniform(-1, 1, (seq, dmodel)) * 16) / 16
    Wq = np.round(rng.uniform(-1, 1, (dmodel, dk)) * 16) / 16
    Wk = np.round(rng.uniform(-1, 1, (dmodel, dk)) * 16) / 16
    Wv = np.round(rng.uniform(-1, 1, (dmodel, dk)) * 16) / 16
    return X, Wq, Wk, Wv


# ----------------------------------------------------------------------------
# Float model
# ----------------------------------------------------------------------------
def attention_float(X, Wq, Wk, Wv, verbose=True):
    dk = Wq.shape[1]
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    S = Q @ K.T
    Ss = S / math.sqrt(dk)
    E = np.exp(Ss - Ss.max(axis=1, keepdims=True))  # max-subtraction: numerically safe
    P = E / E.sum(axis=1, keepdims=True)
    O = P @ V
    if verbose:
        print("=" * 60)
        print("FLOAT model")
        print("=" * 60)
        for name, m in [("X", X), ("Wq", Wq), ("Wk", Wk), ("Wv", Wv),
                        ("Q = X Wq", Q), ("K = X Wk", K), ("V = X Wv", V),
                        ("S = Q K^T", S), (f"S / sqrt({dk})", Ss),
                        ("P = softmax(S') (row sums = 1)", P), ("O = P V", O)]:
            print(f"\n{name}  shape={m.shape}\n{m}")
    return dict(Q=Q, K=K, V=V, S=S, Sscaled=Ss, P=P, O=O)


# ----------------------------------------------------------------------------
# Fixed-point helpers (integers carry the value * 2^frac)
# ----------------------------------------------------------------------------
class Sat:
    """Counts saturation events so overflow is visible, not silent."""
    count = 0


def saturate(v, bits):
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    vc = np.clip(v, lo, hi)
    Sat.count += int(np.sum(vc != v))
    return vc


def to_fixed(x, bits, frac):
    return saturate(np.round(np.asarray(x) * (1 << frac)).astype(np.int64), bits)


def to_float(v, frac):
    return np.asarray(v, dtype=float) / (1 << frac)


def rshift_round(v, sh):
    """Arithmetic right shift with round-half-up: (v + 2^(sh-1)) >>> sh."""
    if sh <= 0:
        return v << (-sh)
    return (v + (1 << (sh - 1))) >> sh


def matmul_fixed(A, B, frac_a, frac_b, frac_out, bits_out):
    """Integer MAC. Accumulator has frac_a+frac_b fractional bits, then requantize."""
    acc = A.astype(np.int64) @ B.astype(np.int64)
    return saturate(rshift_round(acc, frac_a + frac_b - frac_out), bits_out), acc


def to_hex_rows(M, bits):
    digits = (bits + 3) // 4
    mask = (1 << bits) - 1
    M = np.atleast_2d(M)
    return "\n".join(" ".join(f"{int(v) & mask:0{digits}x}" for v in row) for row in M) + "\n"


# ----------------------------------------------------------------------------
# Fixed-point model (what the RTL should compute, bit for bit)
# ----------------------------------------------------------------------------
def attention_fixed(X, Wq, Wk, Wv, bits, frac, pfrac, lut_bits, verbose=True):
    seq, dmodel = X.shape
    dk = Wq.shape[1]
    Sat.count = 0
    log = print if verbose else (lambda *a, **k: None)

    log("\n" + "=" * 60)
    log(f"FIXED model: data Q{bits - frac}.{frac} ({bits}b signed), "
        f"prob UQ1.{pfrac}, exp LUT 2^{lut_bits} entries")
    log("=" * 60)

    Xf, Wqf, Wkf, Wvf = (to_fixed(m, bits, frac) for m in (X, Wq, Wk, Wv))
    acc_bits = 2 * bits + math.ceil(math.log2(max(dmodel, dk, seq)))
    log(f"MAC accumulator needs ~{acc_bits} bits (2*{bits} + log2(N)) to never overflow")

    # 1) projections
    Qf, accQ = matmul_fixed(Xf, Wqf, frac, frac, frac, bits)
    Kf, _ = matmul_fixed(Xf, Wkf, frac, frac, frac, bits)
    Vf, _ = matmul_fixed(Xf, Wvf, frac, frac, frac, bits)
    log(f"\nQ raw accumulator (frac={2 * frac}) for row 0: {accQ[0]}")

    # 2) scores
    Sf, _ = matmul_fixed(Qf, Kf.T, frac, frac, frac, bits)

    # 3) scale by 1/sqrt(dk): multiply by a constant (a shift if dk is a power of 4)
    inv_sqrt = 1.0 / math.sqrt(dk)
    c = int(round(inv_sqrt * (1 << frac)))
    Ssf = saturate(rshift_round(Sf * c, frac), bits)
    log(f"1/sqrt({dk}) = {inv_sqrt:.6f} -> constant {c} (= {c / (1 << frac):.6f} in Q.{frac})")

    # 4) softmax, base-2:  e^x = 2^(x*log2e).  x<=0 after max-subtraction.
    #    2^(-u) = 2^(-frac_part) >> int_part ; 2^(-frac_part) comes from a small LUT.
    LOG2E = int(round(math.log2(math.e) * (1 << frac)))
    L = lut_bits
    lut = [int(round(2.0 ** (-i / (1 << L)) * (1 << pfrac))) for i in range(1 << L)]
    log(f"log2(e) constant = {LOG2E}; exp LUT (UQ1.{pfrac}) = {lut}")

    Pf = np.zeros((seq, seq), dtype=np.int64)
    Ef = np.zeros((seq, seq), dtype=np.int64)
    for i in range(seq):
        m = Ssf[i].max()
        for j in range(seq):
            d = Ssf[i, j] - m                       # <= 0, frac bits
            t = rshift_round(d * LOG2E, frac)        # <= 0, = d*log2e
            u = -t                                   # >= 0
            n = u >> frac                            # integer part -> shift amount
            fr = u & ((1 << frac) - 1)               # fractional part
            idx = fr >> (frac - L) if frac >= L else fr << (L - frac)
            Ef[i, j] = lut[idx] >> n if n < 63 else 0
        s = int(Ef[i].sum())                         # >= 1.0 because the max term is 1.0
        # division: p = e / sum  (RTL: one divider or reciprocal + multiply)
        Pf[i] = (Ef[i] * (1 << pfrac) + s // 2) // s

    # 5) output
    Of, _ = matmul_fixed(Pf, Vf, pfrac, frac, frac, bits)

    if verbose:
        for name, v, f in [("Q", Qf, frac), ("K", Kf, frac), ("V", Vf, frac),
                           ("S", Sf, frac), ("S scaled", Ssf, frac),
                           ("exp numerators E", Ef, pfrac), ("P", Pf, pfrac), ("O", Of, frac)]:
            print(f"\n{name}: integer (frac={f})\n{v}\n  -> as real\n{to_float(v, f)}")
        print(f"\nsaturation events: {Sat.count}")

    return dict(X=Xf, Wq=Wqf, Wk=Wkf, Wv=Wvf, Q=Qf, K=Kf, V=Vf, S=Sf,
                Sscaled=Ssf, E=Ef, P=Pf, O=Of, saturations=Sat.count)


# ----------------------------------------------------------------------------
# File output
# ----------------------------------------------------------------------------
def write_files(outdir, X, Wq, Wk, Wv, fl, fx, args):
    os.makedirs(outdir, exist_ok=True)
    w = lambda name, text: open(os.path.join(outdir, name), "w").write(text)
    for name, m in [("X", X), ("Wq", Wq), ("Wk", Wk), ("Wv", Wv)]:
        w(f"{name}.txt", "\n".join(" ".join(f"{v:g}" for v in row) for row in m) + "\n")
        w(f"{name}.hex", to_hex_rows(fx[name], args.bits))
    for name in ["Q", "K", "V", "S", "Sscaled", "O"]:
        w(f"golden_{name}.hex", to_hex_rows(fx[name], args.bits))
    w("golden_P.hex", to_hex_rows(fx["P"], args.pfrac + 2))  # unsigned prob, +sign bit headroom
    w("golden_O_float.txt",
      "\n".join(" ".join(f"{v:.6f}" for v in row) for row in fl["O"]) + "\n")
    seq, dmodel = X.shape
    dk = Wq.shape[1]
    w("params.vh",
      f"// generated by model/ref_model.py -- do not edit\n"
      f"`define SEQ_LEN   {seq}\n`define D_MODEL   {dmodel}\n`define D_K       {dk}\n"
      f"`define DATA_W    {args.bits}\n`define FRAC_W    {args.frac}\n"
      f"`define PFRAC_W   {args.pfrac}\n`define LUT_BITS  {args.lut_bits}\n")
    print(f"\nfiles written to {outdir}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--example", choices=["hand", "random"], default="hand")
    ap.add_argument("--seq", type=int, default=4)
    ap.add_argument("--dmodel", type=int, default=4)
    ap.add_argument("--dk", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bits", type=int, default=16, help="total data bits (signed)")
    ap.add_argument("--frac", type=int, default=8, help="fractional bits of data")
    ap.add_argument("--pfrac", type=int, default=8, help="fractional bits of softmax probs")
    ap.add_argument("--lut-bits", type=int, default=4, help="log2(#entries) of the 2^-f LUT")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.example == "hand":
        X, Wq, Wk, Wv = hand_example()
    else:
        X, Wq, Wk, Wv = random_example(args.seq, args.dmodel, args.dk, args.seed)

    fl = attention_float(X, Wq, Wk, Wv, verbose=not args.quiet)
    fx = attention_fixed(X, Wq, Wk, Wv, args.bits, args.frac, args.pfrac, args.lut_bits,
                         verbose=not args.quiet)

    err_P = np.abs(to_float(fx["P"], args.pfrac) - fl["P"]).max()
    err_O = np.abs(to_float(fx["O"], args.frac) - fl["O"]).max()
    print("\n" + "=" * 60)
    print(f"fixed vs float: max|dP| = {err_P:.5f}, max|dO| = {err_O:.5f}, "
          f"saturations = {fx['saturations']}")
    print("=" * 60)

    here = os.path.dirname(os.path.abspath(__file__))
    outdir = args.outdir or os.path.join(here, "..", "data", args.example)
    write_files(os.path.normpath(outdir), X, Wq, Wk, Wv, fl, fx, args)


if __name__ == "__main__":
    main()
