#!/usr/bin/env python3
"""Correction vs guaranteed detection: what happens when MORE towers are bad than the decoder corrects.

A bounded-distance decoder that corrects up to e unknown-bad towers is guaranteed to flag
(never miscorrect) any pattern of up to d = r - e bad towers (TowerSpec.capacity).  Beyond d it
may decode to a different valid codeword.  Moduli here are tiny so miscorrection is frequent
enough to measure; at 30-bit towers the same events exist but have probability ~ n / 2^30
per corrupted column for random garbage (they can still be constructed, see tests).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rnsfec import TowerCodec, TowerSpec

SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
RED = {2: (13, 16), 3: (13, 16, 17), 4: (13, 16, 17, 19)}
rng = np.random.default_rng(5)


def run(r):
    spec = TowerSpec(info=(5, 7, 9), guard=(11,), red=RED[r])
    codec = TowerCodec(spec)
    mods = np.array(spec.moduli, dtype=np.uint64)
    print(f"\nr={r}  (n={spec.n}, towers sampled uniformly; {SAMPLES} random patterns per cell)")
    print(
        f"{'corrects e':>10} {'flags d':>8} {'bad towers t':>13}   {'recovered':>9} {'flagged':>8} {'MISCORRECTED':>13}   guarantee"
    )
    for e_req in range(spec.max_errors, -1, -1):
        e, d = spec.capacity(0, e_req)
        for t in range(1, r + 2):
            lifts = rng.integers(0, spec.Q, SAMPLES)
            truth = np.stack([lifts % m for m in spec.moduli]).astype(np.uint64)
            bad = truth.copy()
            towers = np.argsort(rng.random((SAMPLES, spec.n)), axis=1)[:, :t]
            cols = np.arange(SAMPLES)
            for s in range(t):
                tw = towers[:, s]
                delta = 1 + (rng.random(SAMPLES) * (mods[tw].astype(float) - 1)).astype(np.uint64)
                bad[tw, cols] = (truth[tw, cols] + delta) % mods[tw]
            fixed, rep = codec.correct(bad, max_errors=e_req)
            flagged = rep.uncorrectable_mask
            recovered = int((~flagged & (fixed == truth).all(axis=0)).sum())
            miscorrected = int((~flagged & (fixed != truth).any(axis=0)).sum())
            guarantee = "corrected" if t <= e else "flagged" if t <= d else "none"
            if t <= e:
                assert recovered == SAMPLES, "correction guarantee violated"
            elif t <= d:
                assert flagged.all(), "detection guarantee violated"
            print(
                f"{e:>10} {d:>8} {t:>13}   {recovered:>9} {int(flagged.sum()):>8} {miscorrected:>13}   {guarantee}"
            )


for r in (2, 3, 4):
    run(r)
print("\nrows marked corrected/flagged are asserted exact; 'none' rows show what the bound does not promise.")
