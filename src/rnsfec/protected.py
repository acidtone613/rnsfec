"""Protected: an (n, N) tower array that keeps its code through column-wise linear ops.

The code is a statement about the integer lift X_j of every column.  Operations that
act on columns independently and *linearly over the integers* keep the statement true
(redundancy follows for free, no decode):

    add, sub, neg, small-integer scalar multiple, column permutation

but the lift grows, so the object tracks an exclusive upper bound `bound` on every
lift and refuses to exceed the code's range M (= Q * guard).  `normalize()` reduces the
lifts back below Q exactly, using the guard tower (Shenoy-Kumaresan style).

NOT preserved (re-encode after, see docs/COVERAGE.md): NTT/INTT (mix columns),
pointwise ciphertext multiplication, basis conversion, rescale, key switching.
"""

from __future__ import annotations

import numpy as np

from .codec import CorrectionReport, TowerCodec, Uncorrectable, as_words
from .mrs import mrs_for


class HeadroomExceeded(ArithmeticError):
    """The operation would push lifts beyond the code's range M."""


class Protected:
    def __init__(self, codec: TowerCodec, towers: np.ndarray, bound: int | None = None):
        self.codec = codec
        self.towers = as_words(towers)
        self.bound = codec.spec.Q if bound is None else int(bound)
        if self.bound < 1:
            raise ValueError("bound must be >= 1")
        if self.bound > codec.spec.M:
            raise HeadroomExceeded("bound exceeds code range M")

    # ---------------------------------------------------------------- construct
    @classmethod
    def from_info(cls, codec: TowerCodec, info: np.ndarray) -> Protected:
        return cls(codec, codec.encode(info), bound=codec.spec.Q)

    @property
    def spec(self):
        return self.codec.spec

    @property
    def info(self) -> np.ndarray:
        return self.towers[: self.spec.L]

    def _new(self, towers, bound):
        if bound > self.spec.M:
            raise HeadroomExceeded(
                f"lift bound would reach {bound.bit_length()} bits; "
                f"code range is {self.spec.M.bit_length()} bits (normalize first)"
            )
        return Protected(self.codec, towers, bound)

    def _same(self, o: Protected):
        if o.codec.spec != self.spec or o.towers.shape != self.towers.shape:
            raise ValueError("incompatible protected objects")

    # --------------------------------------------------------- linear operations
    def add(self, o: Protected) -> Protected:
        self._same(o)
        t = (self.towers + o.towers) % self.codec._mcol
        return self._new(t, self.bound + o.bound - 1)

    def neg(self) -> Protected:
        """lift -> kQ - X with k = ceil((bound-1)/Q) >= 1 (keeps lifts non-negative)."""
        s = self.spec
        k = max(1, -(-(self.bound - 1) // s.Q))
        kq = np.array([(k * s.Q) % m for m in s.moduli], dtype=np.uint64)[:, None]
        m = self.codec._mcol
        return self._new((kq + m - self.towers) % m, k * s.Q + 1)

    def sub(self, o: Protected) -> Protected:
        return self.add(o.neg())

    def mul_scalar(self, c: int) -> Protected:
        if not 0 <= c < 1 << 32:
            raise ValueError("scalar must satisfy 0 <= c < 2^32")
        cm = np.array([c % m for m in self.spec.moduli], dtype=np.uint64)[:, None]
        return self._new(self.towers * cm % self.codec._mcol, (self.bound - 1) * c + 1)

    def permute(self, perm) -> Protected:
        perm = np.asarray(perm)
        N = self.towers.shape[1]
        if (
            perm.shape != (N,)
            or perm.dtype.kind not in "iu"
            or not np.array_equal(np.sort(perm), np.arange(N))
        ):
            raise ValueError(f"perm must be a permutation of range({N})")
        return Protected(self.codec, self.towers[:, perm], self.bound)

    # ------------------------------------------------------------- code services
    def detect(self) -> np.ndarray:
        """Exact: True where a column is not a codeword with lift < self.bound."""
        return self.codec.detect(self.towers, self.bound)

    def repair(
        self, erasures=(), strict: bool = False, max_errors: int | None = None
    ) -> tuple[Protected, CorrectionReport]:
        """Correct up to e unknown-bad towers per column (see TowerCodec.correct).

        `max_errors` caps e to buy guaranteed detection of `rep.detect_guarantee` bad
        towers; raises Uncorrectable if any column cannot be repaired.
        """
        fixed, rep = self.codec.correct(
            self.towers, bound=self.bound, erasures=erasures, strict=strict, max_errors=max_errors
        )
        if not rep.ok:
            raise Uncorrectable(f"{rep.n_uncorrectable} uncorrectable, {rep.n_ambiguous} ambiguous columns")
        return Protected(self.codec, fixed, self.bound), rep

    def normalize(self, repair: bool = True, max_errors: int | None = None) -> Protected:
        """Reduce every lift to [0, Q) exactly; guard and redundant towers re-derived."""
        obj = self.repair(max_errors=max_errors)[0] if repair else self
        s = self.spec
        if s.h == 0 or obj.bound <= s.Q:
            return Protected(self.codec, obj.towers, s.Q)
        mrs = mrs_for(tuple(s.code_info))  # info towers first, then guard
        a = mrs.digits([obj.towers[i] for i in range(s.k)])
        out = obj.towers.copy()
        for t in range(s.L, s.n):  # drop the guard digits (= k*Q part)
            out[t] = mrs.residue(a, self.codec.mods[t], upto=s.L)
        return Protected(self.codec, out, s.Q)
