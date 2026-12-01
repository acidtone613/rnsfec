"""Baselines the codec is measured against (honestly: they are good at their job)."""

from __future__ import annotations

import numpy as np

from .codec import as_words


class TowerChecksum:
    """Per-tower sum modulo q (the invariant behind ABFT checksum schemes).

    Detects any tower-level corruption with probability ~ 1 - 1/q per tower and is
    itself additively homomorphic.  It locates the bad *tower* but can neither locate
    the bad *word* nor repair anything: recovery needs a second copy or re-execution.
    """

    def __init__(self, moduli):
        self.moduli = [int(m) for m in moduli]

    def protect(self, towers: np.ndarray) -> list[int]:
        """Per-tower sums mod q.  Words must be < 2^32 and N < 2^32 so the uint64 sum cannot wrap
        (`bad_towers` enforces this for you)."""
        sums = as_words(towers).sum(axis=1, dtype=np.uint64)
        return [int(x) % m for x, m in zip(sums, self.moduli, strict=True)]

    def bad_towers(self, towers: np.ndarray, sums: list[int]) -> list[int]:
        """Towers whose sum no longer matches `sums`.

        sum(words) mod q equals sum(words mod q) mod q, so oversized words (what a library would
        reduce on read) need no per-word reduction -- only enough headroom that the uint64 sum cannot
        wrap.  That holds for words < 2^32; anything larger is reduced first.
        """
        t = as_words(towers)
        if t.size and (int(t.max()) >= 1 << 32 or t.shape[1] >= 1 << 32):
            t = t % np.array(self.moduli, dtype=np.uint64)[:, None]
        cur = self.protect(t)
        return [i for i, (a, b) in enumerate(zip(cur, sums, strict=True)) if a != b]


def replication_overhead(copies: int) -> float:
    """Storage overhead of keeping `copies` full copies (majority vote needs >= 3)."""
    return float(copies - 1)
