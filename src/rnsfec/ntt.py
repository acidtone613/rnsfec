"""Minimal vectorised negacyclic NTT over Z_q[X]/(X^N+1), q < 2^32, q = 1 mod 2N.

Only used to *demonstrate the protection boundary* (experiments/exp_boundary.py);
it is not a performance implementation.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

U = np.uint64


def _primitive_2n_root(q: int, N: int) -> int:
    for g in range(2, q):
        psi = pow(g, (q - 1) // (2 * N), q)
        if pow(psi, N, q) == q - 1:
            return psi
    raise ValueError("no primitive 2N-th root")


def _bitrev(i: int, bits: int) -> int:
    return int(format(i, f"0{bits}b")[::-1], 2) if bits else 0


@lru_cache(maxsize=256)
def _tables(q: int, N: int):
    psi = _primitive_2n_root(q, N)
    bits = N.bit_length() - 1
    pw = [pow(psi, _bitrev(i, bits), q) for i in range(N)]
    ipsi = pow(psi, -1, q)
    ipw = [pow(ipsi, _bitrev(i, bits), q) for i in range(N)]
    return np.array(pw, dtype=np.uint64), np.array(ipw, dtype=np.uint64), pow(N, -1, q)


def ntt(a: np.ndarray, q: int) -> np.ndarray:
    N = a.shape[0]
    pw, _, _ = _tables(q, N)
    Q = U(q)
    a = a.astype(np.uint64) % Q
    m, t = 1, N
    while m < N:
        t //= 2
        A = a.reshape(m, 2, t)
        S = pw[m : 2 * m][:, None]
        V = A[:, 1, :] * S % Q
        U_ = A[:, 0, :].copy()
        A[:, 0, :] = (U_ + V) % Q
        A[:, 1, :] = (U_ + Q - V) % Q
        a = A.reshape(N)
        m *= 2
    return a


def intt(a: np.ndarray, q: int) -> np.ndarray:
    N = a.shape[0]
    _, ipw, ninv = _tables(q, N)
    Q = U(q)
    a = a.astype(np.uint64) % Q
    t, m = 1, N
    while m > 1:
        h = m // 2
        A = a.reshape(h, 2, t)
        S = ipw[h : 2 * h][:, None]
        U_ = A[:, 0, :].copy()
        V = A[:, 1, :].copy()
        A[:, 0, :] = (U_ + V) % Q
        A[:, 1, :] = (U_ + Q - V) % Q * S % Q
        a = A.reshape(N)
        t *= 2
        m = h
    return a * U(ninv) % Q


def negacyclic_naive(a, b, q: int):
    N = len(a)
    out = [0] * N
    for i in range(N):
        for j in range(N):
            k, v = i + j, int(a[i]) * int(b[j])
            if k >= N:
                out[k - N] = (out[k - N] - v) % q
            else:
                out[k] = (out[k] + v) % q
    return out
