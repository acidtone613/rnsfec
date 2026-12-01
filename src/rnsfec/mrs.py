"""Vectorised mixed-radix (Garner) arithmetic over uint64 arrays; all moduli < 2^32."""

from __future__ import annotations

from functools import lru_cache
from math import prod

import numpy as np

U = np.uint64


class MRS:
    """Tables for an ordered tuple of moduli (m_0 .. m_{k-1}).

    X = a_0 + a_1 m_0 + a_2 m_0 m_1 + ... with 0 <= a_i < m_i.
    """

    def __init__(self, ms: tuple[int, ...]):
        self.ms = ms
        k = len(ms)
        self.inv = [[pow(ms[i], -1, ms[j]) if i < j else 0 for j in range(k)] for i in range(k)]
        self.prefix = [prod(ms[:i]) for i in range(k + 1)]  # python ints

    def digits(self, res) -> list[np.ndarray]:
        a: list[np.ndarray] = []
        for j, mj in enumerate(self.ms):
            m = U(mj)
            v = res[j] % m
            for i in range(j):
                v = (v + m - a[i] % m) % m
                v = v * U(self.inv[i][j]) % m
            a.append(v)
        return a

    def residue(self, digits, t: int, upto: int | None = None) -> np.ndarray:
        T = U(t)
        acc = np.zeros_like(digits[0])
        for i, a in enumerate(digits[:upto]):
            acc = (acc + (a * U(self.prefix[i] % t)) % T) % T
        return acc

    def less_than(self, digits, bound: int) -> np.ndarray:
        """Elementwise X < bound (bound is a python int)."""
        b, x = [], bound
        for m in self.ms:
            b.append(x % m)
            x //= m
        if x > 0:  # bound exceeds the representable range
            return np.ones(digits[0].shape, dtype=bool)
        lt = np.zeros(digits[0].shape, dtype=bool)
        eq = np.ones(digits[0].shape, dtype=bool)
        for i in reversed(range(len(self.ms))):
            bi = U(b[i])
            lt |= eq & (digits[i] < bi)
            eq &= digits[i] == bi
        return lt


@lru_cache(maxsize=4096)
def mrs_for(ms: tuple[int, ...]) -> MRS:
    """Cached tables per modulus tuple.

    `correct` touches up to C(n, e) distinct tuples.  If that exceeds the cache the tables
    are simply rebuilt (O(k^2) modular inverses, comparable to one subset solve), so
    overflow costs a constant factor, not a cliff.
    """
    return MRS(ms)
