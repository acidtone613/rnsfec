import numpy as np
import pytest

from rnsfec import TowerCodec, make_spec
from rnsfec.baselines import TowerChecksum, replication_overhead
from rnsfec.faults import corrupt_chunk, corrupt_tower, flip_bits

SPEC = make_spec(N=64, L=4, h=1, r=2)
CODEC = TowerCodec(SPEC)


def code_array(seed=0):
    rng = np.random.default_rng(seed)
    return CODEC.encode(np.stack([rng.integers(0, m, 64, dtype=np.uint64) for m in SPEC.info]))


def test_flip_bits_is_deterministic_and_flips_exactly_the_requested_bits():
    code = code_array()
    a, hits_a = flip_bits(code, 10, np.random.default_rng(1), container_bits=32, burst=3)
    b, hits_b = flip_bits(code, 10, np.random.default_rng(1), container_bits=32, burst=3)
    assert (a == b).all() and hits_a == hits_b and (code == code_array()).all()  # input untouched
    diff = a ^ code
    assert (diff < (1 << 32)).all()  # stays inside the container
    for t, j in set(hits_a):
        assert int(diff[t, j]).bit_count() <= 3
    one, hit = flip_bits(code, 1, np.random.default_rng(2), burst=3)
    t, j = hit[0]
    assert int(one[t, j] ^ code[t, j]).bit_count() == 3 and (one != code).sum() == 1


def test_corrupt_tower_modes():
    code = code_array()
    rng = np.random.default_rng(3)
    z = corrupt_tower(code, 2, rng, SPEC.moduli, "zero")
    assert (z[2] == 0).all() and (np.delete(z, 2, axis=0) == np.delete(code, 2, axis=0)).all()
    o = corrupt_tower(code, 1, rng, SPEC.moduli, "ones")
    assert (o[1] == 0xFFFFFFFF).all()
    g = corrupt_tower(code, 0, rng, SPEC.moduli, "random")
    assert (g[0] < SPEC.moduli[0]).all() and (g[0] != code[0]).any()
    with pytest.raises(ValueError):
        corrupt_tower(code, 0, rng, SPEC.moduli, "nope")


def test_corrupt_chunk_stays_in_its_tower_and_range_and_validates():
    code = code_array()
    rng = np.random.default_rng(4)
    c = corrupt_chunk(code, 3, 10, 16, rng, SPEC.moduli)
    changed = np.argwhere(c != code)
    assert (
        len(changed) > 0
        and (changed[:, 0] == 3).all()
        and changed[:, 1].min() >= 10
        and changed[:, 1].max() < 26
    )
    tail = corrupt_chunk(code, 1, 60, 100, rng, SPEC.moduli)  # length clipped to the array
    assert tail.shape == code.shape and (tail[:, :60] == code[:, :60]).all()
    for start, length in ((64, 4), (-1, 4), (0, 0)):
        with pytest.raises(ValueError):
            corrupt_chunk(code, 0, start, length, rng, SPEC.moduli)


def test_checksum_locates_the_bad_tower_and_is_additively_homomorphic():
    code = code_array(5)
    cs = TowerChecksum(SPEC.moduli)
    sums = cs.protect(code)
    assert cs.bad_towers(code, sums) == []
    bad = code.copy()
    bad[4, 7] = (bad[4, 7] + np.uint64(1)) % np.uint64(SPEC.moduli[4])
    assert cs.bad_towers(bad, sums) == [4]  # located, not repaired
    oversized = code.copy()
    oversized[2, 3] += np.uint64(SPEC.moduli[2])  # same residue, bigger word
    assert cs.bad_towers(oversized, sums) == []
    other = code_array(6)
    both = (code + other) % CODEC._mcol
    s2 = cs.protect(other)
    assert cs.protect(both) == [(a + b) % m for a, b, m in zip(sums, s2, SPEC.moduli, strict=True)]


def test_checksum_handles_huge_oversized_words_without_wrapping():
    """Words >= 2^32 take the reduce-first path; the lean path must agree with it everywhere else."""
    code = code_array(7)
    cs = TowerChecksum(SPEC.moduli)
    sums = cs.protect(code)
    mcol = np.array(SPEC.moduli, dtype=np.uint64)[:, None]
    huge = code.copy()
    huge[1, :40] += mcol[1, 0] * np.uint64(1 << 31)  # same residues, words ~ 2^61
    assert int(huge.max()) >= 1 << 32
    assert cs.bad_towers(huge, sums) == []
    huge[1, 5] += np.uint64(1)  # a real fault inside the oversized tower
    huge[3, 9] = (huge[3, 9] + np.uint64(1)) % mcol[3, 0]
    assert cs.bad_towers(huge, sums) == [1, 3]
    assert cs.bad_towers(huge, sums) == cs.bad_towers(huge % mcol, sums)  # lean/guarded == reduce-first
    with pytest.raises(ValueError):
        cs.bad_towers(-code.astype(np.int64), sums)


def test_replication_overhead():
    assert replication_overhead(1) == 0.0 and replication_overhead(3) == 2.0
