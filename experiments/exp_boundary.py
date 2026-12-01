#!/usr/bin/env python3
"""Which FHE-style operations keep the tower code alive?  (measured, not assumed)

For each operation we apply it to ALL towers (info + guard + redundant) exactly as an
unmodified RNS library would, then ask: what fraction of columns is still a codeword?
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rnsfec import Protected, TowerCodec, make_spec
from rnsfec.ntt import intt, ntt

N = 256
spec = make_spec(N=N, L=6, h=1, r=2)
codec = TowerCodec(spec)
rng = np.random.default_rng(0)
mods = spec.moduli
M = np.array(mods, dtype=np.uint64)[:, None]


def rand():
    return Protected.from_info(codec, np.stack([rng.integers(0, m, N, dtype=np.uint64) for m in spec.info]))


a, b = rand(), rand()


def consistent_fraction(towers, bound):
    return 1.0 - float(codec.detect(towers, bound if bound < spec.M else None).mean())


def per_tower(fn, x):
    return np.stack([fn(x[t], mods[t]) for t in range(spec.n)])


print(
    f"N={N}, L={spec.L}, guard={spec.h}, redundant={spec.r}   (fraction of columns still valid codewords)\n"
)
rows = []
rows.append(("add (a+b)", a.add(b)))
rows.append(("sub (a-b)", a.sub(b)))
rows.append(("scalar mult by 12345", a.mul_scalar(12345)))
rows.append(("column permutation (rotation-like)", a.permute(rng.permutation(N))))
for name, p in rows:
    print(f"  PRESERVED   {name:40s} {consistent_fraction(p.towers, p.bound):6.3f}")

had = (a.towers * b.towers) % M
print(f"  BROKEN      {'pointwise product a*b (EWM)':40s} {consistent_fraction(had, spec.M):6.3f}")
fa = per_tower(ntt, a.towers)
print(f"  BROKEN      {'NTT of every tower':40s} {consistent_fraction(fa, spec.M):6.3f}")
ra = per_tower(intt, fa)
print(f"  RESTORED    {'INTT(NTT(a))  (round trip)':40s} {consistent_fraction(ra, spec.M):6.3f}")
poly = per_tower(intt, per_tower(ntt, a.towers) * per_tower(ntt, b.towers) % M)
print(
    f"  BROKEN      {'polynomial product INTT(NTT a * NTT b)':40s} {consistent_fraction(poly, spec.M):6.3f}"
)

# why pointwise product breaks: the extras drift by k*Q mod t, k = floor(XY / Q)
Q = spec.Q


def lift(p, j):
    x = 0
    for i, q in enumerate(spec.info):
        Qi = Q // q
        x += int(p.towers[i, j]) * Qi * pow(Qi, -1, q)
    return x % Q


ok = True
for j in range(8):
    X, Y = lift(a, j), lift(b, j)
    k = (X * Y) // Q
    for t in range(spec.L, spec.n):
        drift = (int(had[t, j]) - (X * Y % Q) % mods[t]) % mods[t]
        ok &= drift == (k * Q) % mods[t]
print(f"\ndrift of redundant/guard towers after a pointwise product == floor(XY/Q)*Q (mod t): {ok}")
print(
    "=> every ciphertext multiplication / NTT-domain product / key switch needs a re-encode;"
    "\n   the codec protects data BETWEEN those operations, not the operations."
)
