import numpy as np
import pytest
from reference import column_is_codeword, crt, lifts

from rnsfec import HeadroomExceeded, Protected, TowerCodec, Uncorrectable, make_spec
from rnsfec.faults import flip_bits

N = 128
SPEC = make_spec(N=N, L=6, h=1, r=2)
CODEC = TowerCodec(SPEC)


def rand_info(rng):
    return np.stack([rng.integers(0, m, N, dtype=np.uint64) for m in SPEC.info])


def lift_of(p: Protected, j: int) -> int:
    return crt([int(p.towers[t, j]) for t in range(SPEC.k)], SPEC.code_info)


def test_add_neg_sub_scalar_track_the_integer_lift_exactly():
    rng = np.random.default_rng(1)
    a, b = (Protected.from_info(CODEC, rand_info(rng)) for _ in range(2))
    la, lb = lifts(a.info, SPEC), lifts(b.info, SPEC)
    s = a.add(b)
    d = a.sub(b)
    m = a.mul_scalar(1000).add(b.mul_scalar(7))
    for j in range(N):
        assert lift_of(s, j) == la[j] + lb[j] < s.bound
        assert (lift_of(d, j) - (la[j] - lb[j])) % SPEC.Q == 0 and 0 <= lift_of(d, j) < d.bound
        assert lift_of(m, j) == 1000 * la[j] + 7 * lb[j] < m.bound
    for p in (s, d, m):
        assert not p.detect().any()  # still a codeword, no decode needed
        assert not any(not column_is_codeword(p.towers[:, j], SPEC, p.bound) for j in range(N))


def test_sub_value_semantics_mod_Q():
    rng = np.random.default_rng(2)
    a, b = (Protected.from_info(CODEC, rand_info(rng)) for _ in range(2))
    d = a.sub(b).normalize()
    for t, q in enumerate(SPEC.info):
        assert ((a.towers[t] + q - b.towers[t]) % q == d.towers[t]).all()


def test_headroom_exhaustion_is_an_error_not_silent_garbage():
    rng = np.random.default_rng(3)
    p = Protected.from_info(CODEC, rand_info(rng))
    with pytest.raises(HeadroomExceeded):
        p.mul_scalar((1 << 32) - 1).mul_scalar((1 << 32) - 1)  # needs ~2^64 * Q > Q * G


def test_normalize_restores_canonical_lifts_and_bound():
    rng = np.random.default_rng(4)
    ps = [Protected.from_info(CODEC, rand_info(rng)) for _ in range(5)]
    acc = ps[0]
    for p in ps[1:]:
        acc = acc.add(p.mul_scalar(3))
    assert acc.bound > SPEC.Q
    n = acc.normalize()
    assert n.bound == SPEC.Q and not n.detect().any()
    assert (n.info == acc.info).all()  # info towers untouched
    for j in range(N):
        assert lift_of(n, j) < SPEC.Q


def test_permutation_preserves_the_code():
    rng = np.random.default_rng(5)
    p = Protected.from_info(CODEC, rand_info(rng))
    q = p.permute(rng.permutation(N))
    assert not q.detect().any()


def test_faults_midway_through_a_linear_chain_are_repaired_at_the_end():
    rng = np.random.default_rng(6)
    base = [rand_info(rng) for _ in range(6)]
    shadow = base[0].copy()  # unprotected ground truth, per tower
    acc = Protected.from_info(CODEC, base[0])
    for step, info in enumerate(base[1:], 1):
        c = int(rng.integers(1, 50))
        acc = acc.add(Protected.from_info(CODEC, info).mul_scalar(c))
        shadow = np.stack(
            [(shadow[i] + info[i] * np.uint64(c)) % np.uint64(SPEC.info[i]) for i in range(SPEC.L)]
        )
        if step == 3:  # soft errors hit the accumulator mid-chain
            for _ in range(3):
                t = int(rng.integers(SPEC.n))
                j = int(rng.integers(N))
                acc.towers[t, j] = (acc.towers[t, j] + np.uint64(12345)) % np.uint64(SPEC.moduli[t])
    fixed, rep = acc.repair()
    assert rep.n_corrected >= 1
    assert (fixed.normalize().info == shadow).all()


def test_repair_raises_when_beyond_capacity():
    rng = np.random.default_rng(7)
    p = Protected.from_info(CODEC, rand_info(rng))
    bad = p.towers.copy()
    for t in (0, 3):
        bad[t, 17] = (bad[t, 17] + np.uint64(99)) % np.uint64(SPEC.moduli[t])
    with pytest.raises(Uncorrectable):
        Protected(CODEC, bad, p.bound).repair()


def test_bitflips_through_repair():
    rng = np.random.default_rng(8)
    p = Protected.from_info(CODEC, rand_info(rng))
    while True:  # <= 1 bad word per column (within capacity)
        bad, hits = flip_bits(p.towers, 20, rng, container_bits=32)
        cols = [j for _, j in hits]
        if len(set(cols)) == len(cols):
            break
    fixed, rep = Protected(CODEC, bad, p.bound).repair()
    assert (fixed.towers == p.towers).all() and rep.n_corrected == 20


def test_two_flips_in_one_column_are_reported_not_silently_miscorrected():
    rng = np.random.default_rng(9)
    p = Protected.from_info(CODEC, rand_info(rng))
    bad = p.towers.copy()
    bad[1, 5] ^= np.uint64(1 << 3)
    bad[4, 5] ^= np.uint64(1 << 9)
    fixed, rep = CODEC.correct(bad, bound=p.bound)
    assert rep.n_uncorrectable + rep.n_ambiguous == 1 and rep.uncorrectable_mask[5]
    assert (fixed[:, 5] == bad[:, 5] % CODEC._mcol[:, 0]).all()  # left as-is, flagged


def test_permute_rejects_non_permutations():
    rng = np.random.default_rng(10)
    p = Protected.from_info(CODEC, rand_info(rng))
    for bad in (
        [0, 0, 1],
        list(range(N - 1)),
        list(range(1, N + 1)),
        np.zeros(N, dtype=int),
        np.arange(N, dtype=float),
    ):
        with pytest.raises(ValueError):
            p.permute(bad)
    assert p.permute(np.arange(N)[::-1]).towers.shape == p.towers.shape


def test_detect_honours_the_bound_and_matches_the_exact_reference_path():
    """Protected.detect now takes the fast path for bound < M too; it must equal the MRS path."""
    rng = np.random.default_rng(12)
    p = Protected.from_info(CODEC, rand_info(rng))
    bad = p.towers.copy()
    for _ in range(300):
        bad[int(rng.integers(SPEC.n)), int(rng.integers(N))] = rng.integers(1 << 20)
    q = Protected(CODEC, bad % CODEC._mcol, p.bound)
    assert (q.detect() == CODEC._mrs_bad(q.towers, q.bound)).all() and q.detect().any()
    # a codeword whose lift lies in [Q, M) is valid for the code but not for a fresh object
    X = SPEC.Q + 12345
    col = np.array([[X % m] for m in SPEC.moduli], dtype=np.uint64)
    assert Protected(CODEC, col, SPEC.Q).detect()[0] and not Protected(CODEC, col, SPEC.M).detect()[0]


def test_bound_and_dtype_validation():
    rng = np.random.default_rng(13)
    p = Protected.from_info(CODEC, rand_info(rng))
    with pytest.raises(ValueError):
        Protected(CODEC, p.towers, bound=0)
    with pytest.raises(ValueError):
        Protected(CODEC, -p.towers.astype(np.int64))
    with pytest.raises(TypeError):
        Protected(CODEC, p.towers.astype(float))


def test_repair_with_max_errors_trades_correction_for_guaranteed_detection():
    rng = np.random.default_rng(14)
    p = Protected.from_info(CODEC, rand_info(rng))
    bad = p.towers.copy()
    bad[3, 9] = (bad[3, 9] + np.uint64(1)) % np.uint64(SPEC.moduli[3])
    fixed, rep = Protected(CODEC, bad, p.bound).repair()  # r=2: corrects one bad tower
    assert (fixed.towers == p.towers).all() and (rep.correct_capacity, rep.detect_guarantee) == (1, 1)
    with pytest.raises(Uncorrectable):  # detect-only mode refuses to repair
        Protected(CODEC, bad, p.bound).repair(max_errors=0)
