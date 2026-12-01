"""Pure-python big-int oracle (slow, obviously correct) used to cross-check the vector code."""

from itertools import combinations
from math import prod


def crt(residues, moduli):
    M = prod(moduli)
    x = 0
    for r, m in zip(residues, moduli, strict=True):
        Mi = M // m
        x += r * Mi * pow(Mi, -1, m)
    return x % M


def lifts(info_towers, spec):
    """canonical lifts X_j in [0,Q) for each column of an (L,N) array."""
    return [
        crt([int(info_towers[i][j]) for i in range(spec.L)], spec.info) for j in range(info_towers.shape[1])
    ]


def column_is_codeword(col, spec, bound=None):
    """exists X in [0, bound) matching all n residues?"""
    bound = spec.M if bound is None else min(bound, spec.M)
    X = crt([int(c) for c in col[: spec.k]], spec.code_info)
    return X < bound and all(X % m == int(c) for m, c in zip(spec.moduli, col, strict=True))


def brute_decode(col, spec, bound=None, erasures=()):
    """all lifts X<bound within e_max errors of col (ignoring erased towers) -> set of X."""
    bound = spec.M if bound is None else min(bound, spec.M)
    ms = spec.moduli
    cands = [t for t in range(spec.n) if t not in erasures]
    e_max = (spec.r - len(erasures)) // 2
    found = set()
    for w in range(e_max + 1):
        for B in combinations(cands, w):
            use = [t for t in range(spec.n) if t not in erasures and t not in B]
            X = crt([int(col[t]) for t in use[: spec.k]], [ms[t] for t in use[: spec.k]])
            if X < bound and all(X % ms[t] == int(col[t]) for t in use):
                found.add(X)
    return found
