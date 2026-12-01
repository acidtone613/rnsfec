#!/usr/bin/env python3
"""Why an unprotected single-word fault is catastrophic: it lands on the CRT lift, not on a bit."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rnsfec import TowerCodec, make_spec

N, L = 256, 16
spec = make_spec(N=N, L=L, h=1, r=2)
codec = TowerCodec(spec)
rng = np.random.default_rng(3)
info = np.stack([rng.integers(0, m, N, dtype=np.uint64) for m in spec.info])
Q = spec.Q


def lift(col):
    x = 0
    for i, q in enumerate(spec.info):
        Qi = Q // q
        x += int(col[i]) * Qi * pow(Qi, -1, q)
    return x % Q


rel = []
for _ in range(500):
    j, t, b = int(rng.integers(N)), int(rng.integers(L)), int(rng.integers(0, 30))
    col = info[:, j].copy()
    x0 = lift(col)
    col[t] = (int(col[t]) ^ (1 << b)) % spec.info[t]
    d = abs(lift(col) - x0)
    rel.append(min(d, Q - d) / Q)
rel = np.array(rel)
print(
    f"single bit flip in one {spec.info[0].bit_length()}-bit residue of a {Q.bit_length()}-bit coefficient (500 flips):"
)
print(f"  median |ΔX|/Q = {np.median(rel):.3f}   fraction with |ΔX| > Q/1000 = {(rel > 1e-3).mean():.3f}")
print(f"  (a flipped low bit of a plain integer would change it by ~2^-{Q.bit_length()} relative)")
