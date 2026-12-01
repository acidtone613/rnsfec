"""Prime utilities: deterministic Miller-Rabin and NTT-friendly prime selection."""

from __future__ import annotations

_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
_MR_LIMIT = 318_665_857_834_031_151_167_461  # 12 bases are proven below this bound


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n >= _MR_LIMIT:
        raise ValueError("is_prime is only proven deterministic below ~3.18e23")
    for p in _MR_BASES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _MR_BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def ntt_primes_below(bound: int, count: int, two_n: int, exclude=()) -> list[int]:
    """`count` largest primes q < bound with q = 1 (mod 2N), descending."""
    out, q = [], ((bound - 2) // two_n) * two_n + 1
    while len(out) < count:
        if q < 3:
            raise ValueError("ran out of NTT-friendly primes")
        if q not in exclude and is_prime(q):
            out.append(q)
        q -= two_n
    return out


def ntt_primes_from(bound: int, count: int, two_n: int, exclude=()) -> list[int]:
    """`count` smallest primes q >= bound with q = 1 (mod 2N), ascending."""
    out, q = [], ((bound - 1) // two_n + 1) * two_n + 1
    while len(out) < count:
        if q not in exclude and is_prime(q):
            out.append(q)
        q += two_n
    return out
