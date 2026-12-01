#!/usr/bin/env python3
"""Compute faults inside a chain of column-linear ops, repaired ONCE at the end.

Each op (add, scalar multiple) is executed independently on every tower, so a transient
fault in any one tower's arithmetic breaks the code instead of silently corrupting data.
Faults are injected as additive errors into random words of the op output.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rnsfec import Protected, TowerCodec, Uncorrectable, make_spec

N, L, STEPS, TRIALS = 512, 12, 40, int(sys.argv[1]) if len(sys.argv) > 1 else 30
CMAX_STRESS = 1 << 20  # large scalars: lifts outgrow the guard tower and force renormalisation
rng = np.random.default_rng(7)


def trial(r, n_faults, same_column=False, cmax=1000):
    spec = make_spec(N=N, L=L, h=1, r=r)
    codec = TowerCodec(spec)

    def mk():
        return np.stack([rng.integers(0, m, N, dtype=np.uint64) for m in spec.info])

    first = mk()
    shadow = first.copy()
    acc = Protected.from_info(codec, first)
    fault_steps = set(rng.choice(STEPS, size=n_faults, replace=False).tolist())
    used_cols = set()
    normalizations = 0
    col0 = int(rng.integers(N))
    try:
        for step in range(STEPS):
            info, c = mk(), int(rng.integers(1, cmax))
            acc = acc.add(Protected.from_info(codec, info).mul_scalar(c))
            shadow = np.stack(
                [(shadow[i] + info[i] * np.uint64(c)) % np.uint64(spec.info[i]) for i in range(L)]
            )
            if step in fault_steps:  # transient fault in one tower's arithmetic
                if same_column:
                    j = col0
                else:
                    while True:
                        j = int(rng.integers(N))
                        if j not in used_cols:
                            used_cols.add(j)
                            break
                t = int(rng.integers(spec.n))
                acc.towers[t, j] = (
                    acc.towers[t, j] + np.uint64(rng.integers(1, spec.moduli[t]))
                ) % np.uint64(spec.moduli[t])
            if acc.bound * 2048 > spec.M:  # headroom policy: keep 11 bits for the next op
                acc = acc.normalize()
                normalizations += 1  # repairs first; may raise Uncorrectable
        out = acc.normalize()
    except Uncorrectable:
        return "DETECTED", normalizations
    return ("RECOVERED" if (out.info == shadow).all() else "SILENT"), normalizations


def table(title, cmax, cases):
    print(title + "\n")
    print(
        f"{'r':>2} {'faults':>6} {'where':>12}   {'recovered':>9} {'detected':>9} {'silent':>7}   max headroom renormalisations"
    )
    for r in (2, 4):
        for f, same in cases:
            res = [trial(r, f, same, cmax) for _ in range(TRIALS)]
            c = {k: sum(1 for x, _ in res if x == k) for k in ("RECOVERED", "DETECTED", "SILENT")}
            print(
                f"{r:>2} {f:>6} {'same column' if same else 'distinct':>12}   {c['RECOVERED']:>9} {c['DETECTED']:>9} {c['SILENT']:>7}   {max(b for _, b in res)}"
            )


table(
    f"{STEPS}-step chains (acc += c * fresh, c < 1000), N={N}, L={L}; faults hit distinct columns",
    1000,
    ((0, False), (1, False), (5, False), (20, False), (2, True)),
)
print()
table(
    "same, but c < 2^20: lifts outgrow the guard tower, so the chain renormalises (and repairs) mid-way",
    CMAX_STRESS,
    ((0, False), (5, False), (20, False), (2, True)),
)
