#!/usr/bin/env python3
"""Fault tolerance of STORED / TRANSPORTED tower data under realistic fault patterns.

Outcome classes per trial (decoder is never told where faults are unless 'known'):
  RECOVERED  data returned bit-exact          DETECTED  fault flagged, data not repaired
  SILENT     wrong data accepted as good
(0 SILENT in a row is a measurement, not a guarantee, unless the number of bad towers per
column is within the flagged-guarantee printed in each header; see exp_guarantee.py.)
Baselines: none (no check), per-tower checksum (detects, cannot repair), 3x replication
(recovers anything a majority survives; 200% overhead).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rnsfec import TowerCodec, make_spec
from rnsfec.baselines import TowerChecksum
from rnsfec.faults import corrupt_chunk, corrupt_tower, flip_bits

N, L, TRIALS = 1024, 16, int(sys.argv[1]) if len(sys.argv) > 1 else 20
rng = np.random.default_rng(2026)


def rand_info(spec):
    return np.stack([rng.integers(0, m, N, dtype=np.uint64) for m in spec.info])


def classify(codec, truth, bad, erasures=()):
    fixed, rep = codec.correct(bad, erasures=erasures)
    if not rep.ok:
        return "DETECTED"
    return "RECOVERED" if (fixed == truth).all() else "SILENT"


SCEN = [
    ("3-bit burst x1    (single word)", lambda tw, sp: (flip_bits(tw, 1, rng, 32, 3)[0], ())),
    ("3-bit burst x16   (sparse upsets)", lambda tw, sp: (flip_bits(tw, 16, rng, 32, 3)[0], ())),
    ("3-bit burst x128  (dense upsets)", lambda tw, sp: (flip_bits(tw, 128, rng, 32, 3)[0], ())),
    (
        "1 tower garbage   (unknown which)",
        lambda tw, sp: (corrupt_tower(tw, int(rng.integers(sp.n)), rng, sp.moduli), ()),
    ),
    ("1 tower zeroed    (known: erasure)", None),
    (
        "2 towers garbage  (unknown which)",
        lambda tw, sp: (corrupt_tower(corrupt_tower(tw, 0, rng, sp.moduli), 7, rng, sp.moduli), ()),
    ),
    ("2 towers dead     (known: erasures)", None),
    (
        "64-column chunk garbage in one tower",
        lambda tw, sp: (corrupt_chunk(tw, int(rng.integers(sp.n)), 100, 64, rng, sp.moduli), ()),
    ),
]


def run(r):
    spec = make_spec(N=N, L=L, h=1, r=r)
    codec = TowerCodec(spec)
    csum = TowerChecksum(spec.moduli)
    e, d = spec.capacity()
    print(
        f"\n=== L={L} info + 1 guard + r={r} redundant towers  (storage overhead {spec.storage_overhead:.1%}, "
        f"corrects {e} unknown-bad or {spec.r} known-bad towers per column; "
        f"flagging of up to {d} unknown-bad towers is guaranteed)"
    )
    print(f"{'scenario':44s} {'RRNS rec/det/silent':>22s}   {'checksum-only detects':>22s}")
    for name, fn in SCEN:
        tally = {"RECOVERED": 0, "DETECTED": 0, "SILENT": 0}
        cs_det = 0
        for _ in range(TRIALS):
            truth = codec.encode(rand_info(spec))
            sums = csum.protect(truth)
            erasures = ()
            if fn is None:
                dead = [3] if "1 tower" in name else [2, 9]
                bad = truth.copy()
                for t in dead:
                    bad[t] = 0
                erasures = tuple(dead)
            else:
                bad, erasures = fn(truth, spec)
            if (bad == truth).all():
                continue
            tally[classify(codec, truth, bad, erasures)] += 1
            cs_det += bool(csum.bad_towers(bad, sums))
        n = max(1, sum(tally.values()))
        print(
            f"{name:44s} {tally['RECOVERED']:6d}/{tally['DETECTED']:2d}/{tally['SILENT']:2d} of {n:2d}   "
            f"{cs_det:10d}/{n:<2d} (repairs 0)"
        )


for r in (2, 3, 4):
    run(r)
print("\nbaselines: no protection -> every row above is SILENT;  3x replication -> 200% overhead.")
