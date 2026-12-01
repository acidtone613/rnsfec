#!/usr/bin/env python3
"""Indicative costs (numpy, single thread).  Not a claim about optimised C/GPU code."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rnsfec import Protected, TowerCodec, make_spec
from rnsfec.baselines import TowerChecksum

N, L = 4096, 16
rng = np.random.default_rng(1)


def timeit(f, reps=7):
    """Best of `reps` (after a warm-up): robust to scheduler noise on a shared machine."""
    f()
    best = float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t)
    return best


# one shared baseline: a plain modular add of the L info towers (independent of r)
_info_spec = make_spec(N=N, L=L, h=1, r=2)
_tow = np.stack([rng.integers(0, m, N, dtype=np.uint64) for m in _info_spec.info])
_mcol = np.array(_info_spec.info, dtype=np.uint64)[:, None]
BASE = timeit(lambda: (_tow + _tow) % _mcol, reps=15)


def run(r):
    spec = make_spec(N=N, L=L, h=1, r=r)
    codec = TowerCodec(spec)
    info = np.stack([rng.integers(0, m, N, dtype=np.uint64) for m in spec.info])
    code = codec.encode(info)
    p = Protected(codec, code)
    cs = TowerChecksum(spec.moduli)
    sums = cs.protect(code)
    bad = code.copy()
    bad[3, 77] = (bad[3, 77] + np.uint64(1)) % np.uint64(spec.moduli[3])
    many = code.copy()
    cols = rng.choice(N, 1024, replace=False)
    many[rng.integers(spec.n), cols] ^= np.uint64(1 << 5)
    many2 = code.copy()  # 1024 columns, 2 bad towers each (needs r >= 4)
    for j in rng.choice(N, 1024, replace=False):
        for tw in rng.choice(spec.n, 2, replace=False):
            many2[tw, j] = (int(many2[tw, j]) + 1 + int(rng.integers(0, spec.moduli[tw] - 1))) % spec.moduli[
                tw
            ]
    dead = code.copy()
    dead[7] = rng.integers(0, spec.moduli[7], N, dtype=np.uint64)  # whole tower garbage, location unknown

    def cold(f):  # forget candidate-order hints before every call
        return lambda: (codec.reset_hints(), f())

    results = {
        "plain add of two towers sets (L towers)": BASE,
        "protected add (n towers, code kept)": timeit(lambda: p.add(p)),
        "encode (base extension)": timeit(lambda: codec.encode(info)),
        "detect, fast path (bound=M)": timeit(lambda: codec.detect(code)),
        "detect, fast path (bound=Q, as Protected)": timeit(lambda: p.detect()),
        "detect, MRS path": timeit(lambda: codec._mrs_bad(code, spec.M)),
        "checksum, compute sums (protect)": timeit(lambda: cs.protect(code), 50),
        "checksum, verify (bad_towers)": timeit(lambda: cs.bad_towers(code, sums), 50),
        "correct, 1 faulty column (fast decoder)": timeit(cold(lambda: codec.correct(bad)), 5),
        "correct, 1 faulty column (MRS reference)": timeit(lambda: codec._correct_mrs(bad), 3),
        "correct, 1024 cols, one bad tower (fast)": timeit(cold(lambda: codec.correct(many)), 5),
        "correct, 1024 cols, one bad tower (MRS ref)": timeit(lambda: codec._correct_mrs(many), 3),
        "correct, whole tower garbage (fast, cold)": timeit(cold(lambda: codec.correct(dead)), 5),
        "correct, whole tower garbage (fast, warm)": timeit(lambda: codec.correct(dead), 5),
        "correct, whole tower garbage (MRS reference)": timeit(lambda: codec._correct_mrs(dead), 3),
        "correct, strict full scan (MRS reference)": timeit(lambda: codec.correct(bad, strict=True), 3),
    }
    if r >= 4:
        results["correct, 1024 cols x 2 bad towers (fast)"] = timeit(cold(lambda: codec.correct(many2)), 3)
        results["correct, 1024 cols x 2 bad towers (MRS reference)"] = timeit(
            lambda: codec._correct_mrs(many2), 3
        )
    base = BASE
    print(f"\nN={N}, L={L}, guard=1, r={r}   (storage overhead {spec.storage_overhead:.1%})")
    for k, v in results.items():
        print(f"  {k:44s} {v * 1e3:9.3f} ms   {v / base:7.1f}x plain add")
    det, mrs, chk = (
        results["detect, fast path (bound=Q, as Protected)"],
        results["detect, MRS path"],
        results["checksum, verify (bad_towers)"],
    )
    print(
        f"  -> exact detect = {det / chk:.0f}x checksum verify, MRS path = {mrs / det:.1f}x slower than exact detect"
    )
    f, m = (
        results["correct, 1024 cols, one bad tower (fast)"],
        results["correct, 1024 cols, one bad tower (MRS ref)"],
    )
    print(f"  -> correct, 1024 cols, one bad tower: fast decoder {m / f:.1f}x faster than the MRS reference")
    if r >= 4:
        f, m = (
            results["correct, 1024 cols x 2 bad towers (fast)"],
            results["correct, 1024 cols x 2 bad towers (MRS reference)"],
        )
        print(
            f"  -> correct, 1024 cols x 2 bad towers: fast decoder {m / f:.1f}x faster than the MRS reference"
        )
    f, m = (
        results["correct, whole tower garbage (fast, cold)"],
        results["correct, whole tower garbage (fast, warm)"],
    )
    print(f"  -> dead tower of unknown location: warm hints {f / m:.1f}x faster than cold")


for r in (2, 4):
    run(r)
