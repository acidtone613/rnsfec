"""TowerSpec: the public parameters of a tower code.

A protected object is an (n, N) array of residues: n towers (rows) by N columns
(coefficient / slot positions).  Column j is the CRT-image of one integer lift X_j:

    towers 0..L-1        info   the FHE modulus Q = prod(q_i)   (the data)
    towers L..L+h-1      guard  headroom: lets lifts grow past Q (lazy reduction)
    towers L+h..n-1      red    r redundant towers = the error-correcting part

Code-theoretically this is an RRNS code with k = L + h information moduli (legit
lift range M = Q * G) and r redundant moduli.  If every redundant modulus is >=
every info/guard modulus, any k towers determine the lift, the minimum distance is
r + 1, and a column is uniquely decodable with e unknown-bad towers and s known-bad
towers whenever 2e + s <= r.  All moduli must be < 2^32 so that products of two
residues fit in uint64 (no 128-bit arithmetic is needed).

Correction and detection compete for the same redundancy.  A decoder that corrects up
to e unknown-bad towers (given s erasures) is *guaranteed* to flag, rather than
miscorrect, any pattern of up to d unknown-bad towers only when e + d + s <= r; see
`TowerSpec.capacity`.  Patterns beyond that bound are flagged with overwhelming
probability for random garbage, but not with certainty.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, cached_property
from itertools import combinations
from math import gcd, prod

from .primes import ntt_primes_below, ntt_primes_from


@dataclass(frozen=True)
class TowerSpec:
    info: tuple[int, ...]
    guard: tuple[int, ...]
    red: tuple[int, ...]

    def __post_init__(self) -> None:
        for name in ("info", "guard", "red"):
            object.__setattr__(self, name, tuple(int(m) for m in getattr(self, name)))
        if len(self.info) < 1 or len(self.red) < 1:
            raise ValueError("need >= 1 info tower and >= 1 redundant tower")
        if self.k < 2:
            raise ValueError("need k = L + h >= 2")
        ms = self.moduli
        if any(m < 3 or m >= 1 << 32 for m in ms):
            raise ValueError("all moduli must satisfy 3 <= m < 2^32")
        if any(gcd(a, b) != 1 for a, b in combinations(ms, 2)):
            raise ValueError("moduli must be pairwise coprime")
        if min(self.red) < max(self.code_info):
            raise ValueError(
                "every redundant modulus must be >= every info/guard modulus "
                "(min(red) >= max(info+guard)); otherwise distance < r + 1"
            )

    L = property(lambda s: len(s.info))
    h = property(lambda s: len(s.guard))
    r = property(lambda s: len(s.red))
    k = property(lambda s: len(s.info) + len(s.guard))
    n = property(lambda s: len(s.info) + len(s.guard) + len(s.red))
    moduli = property(lambda s: s.info + s.guard + s.red)
    code_info = property(lambda s: s.info + s.guard)
    max_errors = property(lambda s: s.r // 2)
    storage_overhead = property(lambda s: (s.h + s.r) / s.L)

    def capacity(self, erasures: int = 0, max_errors: int | None = None) -> tuple[int, int]:
        """(e, d) for a decoder run with `erasures` known-bad towers.

        e  unknown-bad towers per column are corrected (e <= max_errors if given);
        d  unknown-bad towers per column are *guaranteed* to be flagged and never
           miscorrected (d >= e; d = r - erasures - e, the redundancy left over).

        r=2: (1, 1) corrects one tower, guarantees nothing about two;  (0, 2) is detect-only.
        r=3: (1, 2) corrects one tower and guarantees two are flagged.
        """
        if not 0 <= erasures <= self.r:
            raise ValueError(f"{erasures} erasures exceed redundancy r={self.r}")
        if max_errors is not None and max_errors < 0:
            raise ValueError("max_errors must be >= 0")
        free = self.r - erasures
        e = free // 2 if max_errors is None else min(int(max_errors), free // 2)
        return e, free - e

    @cached_property
    def Q(self) -> int:
        return prod(self.info)

    @cached_property
    def M(self) -> int:
        """Legit lift range of the code: Q * prod(guard)."""
        return prod(self.code_info)


@cache
def make_spec(N: int, L: int, h: int = 1, r: int = 2, bits: int = 30) -> TowerSpec:
    """NTT-friendly (q = 1 mod 2N) towers: info+guard just below 2^bits, red just above."""
    two_n = 2 * N
    low = ntt_primes_below(1 << bits, L + h, two_n)
    red = ntt_primes_from(1 << bits, r, two_n)
    return TowerSpec(info=tuple(low[:L]), guard=tuple(low[L:]), red=tuple(red))
