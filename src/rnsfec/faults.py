"""Fault injectors (all deterministic given a numpy Generator)."""

from __future__ import annotations

import numpy as np


def flip_bits(
    towers: np.ndarray, count: int, rng: np.random.Generator, container_bits: int = 32, burst: int = 1
):
    """Flip `burst` adjacent bits in each of `count` random words (within `container_bits`).

    Returns (corrupted copy, list of (tower, column) hit).  Words are not re-reduced:
    a flip can leave a word >= its modulus (an "out-of-range" fault).
    """
    out = towers.copy()
    n, N = out.shape
    hits = []
    for _ in range(count):
        t, j = int(rng.integers(n)), int(rng.integers(N))
        lo = int(rng.integers(0, container_bits - burst + 1))
        mask = ((1 << burst) - 1) << lo
        out[t, j] ^= np.uint64(mask)
        hits.append((t, j))
    return out, hits


def corrupt_tower(towers: np.ndarray, t: int, rng: np.random.Generator, moduli, mode: str = "random"):
    """Whole-tower failure: 'random' in-range garbage (hardest), 'zero', or 'ones' (stuck-at)."""
    out = towers.copy()
    if mode == "random":
        out[t] = rng.integers(0, moduli[t], out.shape[1], dtype=np.uint64)
    elif mode == "zero":
        out[t] = 0
    elif mode == "ones":
        out[t] = np.uint64(0xFFFFFFFF)
    else:
        raise ValueError(mode)
    return out


def corrupt_chunk(towers: np.ndarray, t: int, start: int, length: int, rng: np.random.Generator, moduli):
    """A contiguous run of columns in one tower (DMA chunk / DRAM row)."""
    out = towers.copy()
    if not 0 <= start < out.shape[1] or length < 1:
        raise ValueError("chunk must start inside the array and have length >= 1")
    n = min(length, out.shape[1] - start)
    out[t, start : start + n] = rng.integers(0, moduli[t], n, dtype=np.uint64)
    return out
