import itertools
import zlib
from math import prod

import numpy as np
import pytest
from reference import brute_decode, column_is_codeword, crt, lifts

from rnsfec import Protected, TowerCodec, TowerSpec, Uncorrectable, make_spec


def tiny(r):
    red = {2: (13, 16), 3: (13, 16, 17), 4: (13, 16, 17, 19)}[r]
    return TowerSpec(info=(5, 7, 9), guard=(11,), red=red)


def all_columns(spec):
    """every lift X in [0,Q) as a column, encoded."""
    Q = spec.Q
    info = np.array([[x % m for x in range(Q)] for m in spec.info], dtype=np.uint64)
    return info, TowerCodec(spec).encode(info)


def test_spec_rejects_small_redundant_moduli():
    with pytest.raises(ValueError):
        TowerSpec(info=(7, 11, 13), guard=(), red=(3, 5))  # the v0 counterexample
    with pytest.raises(ValueError):
        TowerSpec(info=(5, 7), guard=(11,), red=(9, 13))  # 9 < guard 11
    with pytest.raises(ValueError):
        TowerSpec(info=(6, 9), guard=(), red=(13, 17))  # 6 and 9 not coprime


def test_encode_matches_bigint_lifts():
    spec = make_spec(N=64, L=5, h=1, r=2)
    rng = np.random.default_rng(0)
    info = np.stack([rng.integers(0, m, 64, dtype=np.uint64) for m in spec.info])
    code = TowerCodec(spec).encode(info)
    for j, X in enumerate(lifts(info, spec)):
        for t, m in enumerate(spec.moduli):
            assert int(code[t, j]) == X % m


def test_fast_and_mrs_detect_agree_with_oracle():
    spec = make_spec(N=64, L=5, h=1, r=3)
    c = TowerCodec(spec)
    rng = np.random.default_rng(2)
    info = np.stack([rng.integers(0, m, 200, dtype=np.uint64) for m in spec.info])
    code = c.encode(info)
    bad = code.copy()
    for _ in range(300):
        t, j = rng.integers(spec.n), rng.integers(200)
        bad[t, j] = rng.integers(spec.moduli[t])
    fast, mrs = c.detect(bad), c._mrs_bad(bad, spec.M)
    ref = np.array([not column_is_codeword(bad[:, j], spec) for j in range(200)])
    assert (fast == ref).all() and (mrs == ref).all()


@pytest.mark.parametrize("r", [2, 3, 4])
def test_exhaustive_single_unknown_error(r):
    spec = tiny(r)
    c = TowerCodec(spec)
    _, code = all_columns(spec)
    for t, m in enumerate(spec.moduli):
        for delta in range(1, m):
            bad = code.copy()
            bad[t] = (bad[t] + np.uint64(delta)) % np.uint64(m)
            fixed, rep = c.correct(bad)
            assert rep.ok and (fixed == code).all(), (r, t, delta)


@pytest.mark.parametrize("r", [2, 3, 4])
def test_exhaustive_erasures_up_to_r(r):
    spec = tiny(r)
    c = TowerCodec(spec)
    _, code = all_columns(spec)
    rng = np.random.default_rng(r)
    for s in range(1, r + 1):
        for E in itertools.combinations(range(spec.n), s):
            bad = code.copy()
            for t in E:
                bad[t] = rng.integers(0, spec.moduli[t], code.shape[1], dtype=np.uint64)
            fixed, rep = c.correct(bad, erasures=E)
            assert rep.ok and (fixed == code).all(), (r, E)


def test_error_plus_erasure_r3_and_two_errors_r4():
    rng = np.random.default_rng(9)
    spec = tiny(3)
    c = TowerCodec(spec)
    _, code = all_columns(spec)
    for e, s in itertools.permutations(range(spec.n), 2):
        bad = code.copy()
        bad[s] = rng.integers(0, spec.moduli[s], code.shape[1], dtype=np.uint64)
        bad[e] = (bad[e] + np.uint64(1)) % np.uint64(spec.moduli[e])
        fixed, rep = c.correct(bad, erasures=(s,))
        assert rep.ok and (fixed == code).all()
    spec = tiny(4)
    c = TowerCodec(spec)
    _, code = all_columns(spec)
    for a, b in itertools.combinations(range(spec.n), 2):
        bad = code.copy()
        for t in (a, b):
            bad[t] = (bad[t] + np.uint64(1 + rng.integers(spec.moduli[t] - 1))) % np.uint64(spec.moduli[t])
        fixed, rep = c.correct(bad)
        assert rep.ok and (fixed == code).all(), (a, b)


def test_beyond_capacity_matches_bruteforce_oracle():
    """For arbitrary corruption, strict correct() == the set of codewords within radius."""
    spec = tiny(2)
    c = TowerCodec(spec)
    _, code = all_columns(spec)
    rng = np.random.default_rng(5)
    bad = code.copy()
    for j in range(code.shape[1]):
        for t in rng.choice(spec.n, size=rng.integers(0, 4), replace=False):
            bad[t, j] = rng.integers(spec.moduli[t])
    fixed, rep = c.correct(bad)
    for j in range(code.shape[1]):
        sols = brute_decode(bad[:, j], spec)
        if len(sols) == 1:
            X = next(iter(sols))
            assert [int(v) for v in fixed[:, j]] == [X % m for m in spec.moduli]
            assert not rep.uncorrectable_mask[j]
        else:
            assert rep.uncorrectable_mask[j]
            assert (fixed[:, j] == bad[:, j]).all()  # left untouched, never "fixed" wrongly


def test_bound_restricts_the_legit_range():
    spec = tiny(2)
    c = TowerCodec(spec)
    _info, code = all_columns(spec)
    X = 200  # a codeword with lift 200
    col = code[:, X : X + 1]
    assert not c.detect(col, bound=201)[0] and c.detect(col, bound=200)[0]
    _, rep = c.correct(col, bound=200)
    assert rep.n_uncorrectable == 1


def test_out_of_range_words_are_reduced_and_counted():
    spec = make_spec(N=32, L=4, h=1, r=2)
    c = TowerCodec(spec)
    rng = np.random.default_rng(3)
    info = np.stack([rng.integers(0, m, 32, dtype=np.uint64) for m in spec.info])
    code = c.encode(info)
    bad = code.copy()
    bad[1, 4] = code[1, 4] + np.uint64(spec.moduli[1]) * np.uint64(2)  # same residue, oversized word
    bad[0, 9] = np.uint64(2**40 + 12345)  # garbage word
    fixed, rep = c.correct(bad)
    assert rep.n_out_of_range_words == 2 and rep.ok and (fixed == code).all()


def test_whole_tower_failure_realistic_size():
    spec = make_spec(N=512, L=8, h=1, r=2)
    c = TowerCodec(spec)
    rng = np.random.default_rng(4)
    info = np.stack([rng.integers(0, m, 512, dtype=np.uint64) for m in spec.info])
    code = c.encode(info)
    for dead in (0, 5, 8, spec.n - 1):
        bad = code.copy()
        bad[dead] = rng.integers(0, spec.moduli[dead], 512, dtype=np.uint64)
        fixed, rep = c.correct(bad)  # location NOT told to the decoder
        assert rep.ok and (fixed == code).all() and rep.tower_fixes[dead] >= 500
        bad = code.copy()
        bad[dead] = 0
        fixed, rep = c.correct(bad, erasures=(dead,))  # location known
        assert rep.ok and (fixed == code).all()


# ======================================================================================
# Exact fast detection (regression: the old fast path trusted one redundant tower)
# ======================================================================================
def small(r):
    """M = 105, tiny enough to enumerate the *entire* word space of n = 3 + r towers."""
    return TowerSpec(info=(3, 5), guard=(7,), red={1: (11,), 2: (11, 13), 3: (11, 13, 16)}[r])


def all_words(spec):
    grids = np.meshgrid(*[np.arange(m, dtype=np.uint64) for m in spec.moduli], indexing="ij")
    return np.stack([g.ravel() for g in grids])


EXHAUSTIVE_SPECS = {
    "h1r1": small(1),
    "h1r2": small(2),
    "h1r3": small(3),
    "h0r2": TowerSpec(info=(3, 5, 7), guard=(), red=(11, 13)),
    "h2r2": TowerSpec(info=(3, 5), guard=(7, 11), red=(13, 16)),
}


@pytest.mark.parametrize("name", EXHAUSTIVE_SPECS)
def test_detect_is_exact_over_the_entire_word_space(name):
    spec = EXHAUSTIVE_SPECS[name]
    c = TowerCodec(spec)
    T = all_words(spec)
    Q, M = spec.Q, spec.M
    for bound in (None, 0, 1, 2, Q - 1, Q, Q + 1, M // 2, M - 1, M):
        b = M if bound is None else min(bound, M)  # bounds above M mean M (h=0 has Q == M)
        valid = np.zeros(T.shape[1], dtype=bool)  # independent oracle: enumerate the codewords
        valid[np.ravel_multi_index([np.arange(b) % m for m in spec.moduli], spec.moduli)] = True
        assert (c.detect(T, bound) == ~valid).all(), (name, bound)
        assert (c._mrs_bad(T, b) == ~valid).all(), (name, bound)


def test_coordinated_corruption_of_all_redundant_towers_is_detected_full_size():
    """The old detector accepted red towers holding the encoding of X + c*M (c != 0)."""
    spec = make_spec(N=64, L=8, h=1, r=2)
    c = TowerCodec(spec)
    rng = np.random.default_rng(11)
    M, ci = spec.M, spec.code_info
    info = np.stack([rng.integers(0, m, 300, dtype=np.uint64) for m in ci])  # arbitrary lifts in [0, M)
    code = np.vstack([info, np.zeros((spec.r, 300), dtype=np.uint64)])
    for j in range(300):
        X = crt([int(info[t, j]) for t in range(spec.k)], ci)
        for t, m in enumerate(spec.red):
            code[spec.k + t, j] = X % m
    assert not c.detect(code).any()
    attacked = 0
    for j in range(300):
        X = crt([int(info[t, j]) for t in range(spec.k)], ci)
        v = sum(((X % m) * pow(M // m, -1, m) % m) * (M // m) for m in ci) // M  # overflow count
        for cc in (1, -1):
            if 0 <= v - cc < spec.k:
                forged = code.copy()
                for t, rho in enumerate(spec.red):
                    forged[spec.k + t, j] = (X + cc * M) % rho
                assert c.detect(forged)[j], (j, cc)
                attacked += 1
                break
    assert attacked > 100


def test_detect_edge_lifts_at_full_size_and_exact_fallback_is_exercised(monkeypatch):
    spec = make_spec(N=64, L=16, h=1, r=2)
    c = TowerCodec(spec)
    M, Q = spec.M, spec.Q
    lifts = list(range(40)) + [M - 1 - i for i in range(40)] + [Q - 1, Q, Q + 1, M // 2]
    T = np.array([[X % m for X in lifts] for m in spec.moduli], dtype=np.uint64)
    calls = []
    real = c._mrs_bad
    monkeypatch.setattr(c, "_mrs_bad", lambda T_, b: (calls.append(T_.shape[1]), real(T_, b))[1])
    assert not c.detect(T).any()
    assert sum(calls) > 0  # lifts near 0 / M hit the thin-margin fallback
    for b in (1, 20, Q, Q + 1, M - 1):
        assert (c.detect(T, b) == np.array([X >= b for X in lifts])).all(), b
    for t, m in enumerate(spec.moduli):  # any single wrong tower, everywhere
        bad = T.copy()
        bad[t] = (bad[t] + np.uint64(1)) % np.uint64(m)
        assert c.detect(bad).all(), t


# ======================================================================================
# Correction vs guaranteed detection (regression: "2 bad towers -> never silent" is false at r=2)
# ======================================================================================
def test_capacity_table():
    assert tiny(2).capacity() == (1, 1) and tiny(2).capacity(0, max_errors=0) == (0, 2)
    assert tiny(2).capacity(1) == (0, 1) and tiny(2).capacity(2) == (0, 0)
    assert tiny(3).capacity() == (1, 2) and tiny(3).capacity(1) == (1, 1)
    assert tiny(4).capacity() == (2, 2) and tiny(4).capacity(max_errors=1) == (1, 3)
    assert tiny(4).capacity(2) == (1, 1) and tiny(4).capacity(4) == (0, 0)
    for r in (2, 3, 4):
        s = tiny(r)
        for e_ in range(s.r + 1):
            for cap in (None, 0, 1, 2):
                e, d = s.capacity(e_, cap)
                assert d >= e and 2 * e + e_ <= s.r and e + d + e_ == s.r
    with pytest.raises(ValueError):
        tiny(2).capacity(3)
    with pytest.raises(ValueError):
        tiny(2).capacity(0, max_errors=-1)


def two_error_patterns(spec, code):
    """Yield (truth, corrupted) for every lift and every pair of wrong towers/values."""
    n, ncol = code.shape
    for a, b in itertools.combinations(range(n), 2):
        ma, mb = spec.moduli[a], spec.moduli[b]
        da, db = (x.ravel() for x in np.meshgrid(np.arange(1, ma), np.arange(1, mb), indexing="ij"))
        truth = np.repeat(code, len(da), axis=1)
        bad = truth.copy()
        bad[a] = (bad[a] + np.tile(da, ncol).astype(np.uint64)) % np.uint64(ma)
        bad[b] = (bad[b] + np.tile(db, ncol).astype(np.uint64)) % np.uint64(mb)
        yield truth, bad


def test_r3_corrects_one_and_guarantees_detection_of_two_exhaustive():
    spec = tiny(3)
    c = TowerCodec(spec)
    _, code = all_columns(spec)
    for _, bad in two_error_patterns(spec, code):
        fixed, rep = c.correct(bad)
        assert (rep.correct_capacity, rep.detect_guarantee) == (1, 2)
        assert rep.uncorrectable_mask.all() and (fixed == bad).all()  # flagged, never miscorrected


def test_r2_two_errors_can_be_miscorrected_and_max_errors_0_prevents_it_exhaustive():
    spec = tiny(2)
    c = TowerCodec(spec)
    _, code = all_columns(spec)
    miscorrected = total = 0
    for truth, bad in two_error_patterns(spec, code):
        fixed, rep = c.correct(bad)  # default: correct 1, guarantee 1
        miscorrected += int((~rep.uncorrectable_mask & (fixed != truth).any(axis=0)).sum())
        total += bad.shape[1]
        fixed0, rep0 = c.correct(bad, max_errors=0)  # detect-only: guarantee 2
        assert (rep0.correct_capacity, rep0.detect_guarantee) == (0, 2)
        assert rep0.uncorrectable_mask.all() and (fixed0 == bad).all()
    assert miscorrected > 0, "the r=2 bound is tight: some 2-error patterns decode to a wrong codeword"


def test_full_size_miscorrection_example_and_protected_max_errors():
    """Codewords for lifts 0 and P = Q*g/q_i sit at distance r+1; a word 2 towers from the first
    and 1 from the second decodes to the second."""
    spec = make_spec(N=64, L=6, h=1, r=2)
    c = TowerCodec(spec)
    P = prod(m for t, m in enumerate(spec.code_info) if t != 2)
    assert P < spec.Q
    A = np.zeros((spec.n, 1), dtype=np.uint64)
    B = np.array([[P % m] for m in spec.moduli], dtype=np.uint64)
    assert int((A != B).sum()) == spec.r + 1
    R = B.copy()
    R[-1, 0] = 0
    fixed, rep = c.correct(R, bound=spec.Q)
    assert rep.ok and (fixed == B).all()  # silent miscorrection (documented limit)
    fixed, rep = c.correct(R, bound=spec.Q, max_errors=0)
    assert not rep.ok and (fixed == R).all()
    with pytest.raises(Uncorrectable):
        Protected(c, R, spec.Q).repair(max_errors=0)
    with pytest.raises(Uncorrectable):
        Protected(c, R, spec.Q).normalize(max_errors=0)


def test_strict_scan_never_disagrees_with_first_solution():
    """Within the decoding radius no second solution exists, so strict and default agree."""
    rng = np.random.default_rng(21)
    for r in (2, 3, 4):
        spec = tiny(r)
        c = TowerCodec(spec)
        _, code = all_columns(spec)
        bad = code.copy()
        for j in range(code.shape[1]):
            for t in rng.choice(spec.n, size=rng.integers(0, r + 2), replace=False):
                bad[t, j] = rng.integers(spec.moduli[t])
        f1, r1 = c.correct(bad, strict=True)
        f2, r2 = c.correct(bad, strict=False)
        assert (f1 == f2).all() and (r1.uncorrectable_mask == r2.uncorrectable_mask).all()
        assert r1.n_ambiguous == r2.n_ambiguous == 0


def test_report_accounts_for_every_column_and_every_erasure_rewrite():
    spec = make_spec(N=256, L=6, h=1, r=3)
    c = TowerCodec(spec)
    rng = np.random.default_rng(31)
    info = np.stack([rng.integers(0, m, 256, dtype=np.uint64) for m in spec.info])
    code = c.encode(info)
    bad = code.copy()
    bad[2] = rng.integers(0, spec.moduli[2], 256, dtype=np.uint64)  # known-dead tower
    bad[5, [3, 40, 41]] = (bad[5, [3, 40, 41]] + np.uint64(1)) % np.uint64(spec.moduli[5])  # 3 unknown flips
    fixed, rep = c.correct(bad, erasures=(2,))
    assert (fixed == code).all() and rep.ok
    assert rep.n_columns == rep.n_clean + rep.n_corrected + rep.n_uncorrectable + rep.n_ambiguous
    assert rep.tower_fixes[2] == int((bad[2] != code[2]).sum()) > 200  # erasure rewrites are counted
    assert rep.tower_fixes[5] == 3
    assert rep.n_corrected == int((bad != code).any(axis=0).sum())
    assert rep.n_clean == 256 - rep.n_corrected


def test_inputs_are_validated_not_silently_wrapped():
    spec = make_spec(N=32, L=4, h=1, r=2)
    c = TowerCodec(spec)
    ok = np.zeros((spec.n, 8), dtype=np.int64)
    assert not c.detect(ok).any()  # non-negative int64 is fine
    neg = ok.copy()
    neg[1, 2] = -1
    with pytest.raises(ValueError):
        c.detect(neg)
    with pytest.raises(ValueError):
        c.correct(neg)
    with pytest.raises(ValueError):
        c.encode(-np.ones((spec.L, 4), dtype=np.int64))
    with pytest.raises(TypeError):
        c.detect(ok.astype(float))
    with pytest.raises(ValueError):
        c.detect(ok, bound=-1)


def test_fresh_data_stays_on_the_fast_path(monkeypatch):
    """Regression: resolving the overflow over all k towers put fresh lifts (< Q = M/2^30) inside
    the fixed-point margin, so EVERY column fell back to the slow path."""
    for h in (0, 1, 2):
        spec = make_spec(N=64, L=16, h=h, r=2)
        c = TowerCodec(spec)
        rng = np.random.default_rng(h)
        code = c.encode(np.stack([rng.integers(0, m, 4096, dtype=np.uint64) for m in spec.info]))
        calls = []
        real = c._mrs_bad
        monkeypatch.setattr(
            c, "_mrs_bad", lambda T_, b, calls=calls, real=real: (calls.append(T_.shape[1]), real(T_, b))[1]
        )
        assert not c.detect(code).any() and not c.detect(code, spec.Q).any()
        assert sum(calls) <= 4, (h, sum(calls))


# ======================================================================================
# Fast candidate-set decoder vs the independent MRS reference decoder
# ======================================================================================
DIFF_SPECS = {
    "h1r2": tiny(2),
    "h1r3": tiny(3),
    "h1r4": tiny(4),
    "h1r5": TowerSpec(info=(5, 7, 9), guard=(11,), red=(13, 16, 17, 19, 23)),
    "h0r4": TowerSpec(info=(5, 7, 9), guard=(), red=(11, 13, 16, 17)),
    "h2r4": TowerSpec(info=(5, 7), guard=(9, 11), red=(13, 16, 17, 19)),
}


def corrupt_random(spec, truth, rng, max_bad, erased=()):
    """Each column: up to max_bad random towers get a random value (possibly unchanged); erased towers are garbage."""
    bad = truth.copy()
    rest = [t for t in range(spec.n) if t not in erased]
    for j in range(truth.shape[1]):
        for t in rng.choice(rest, size=int(rng.integers(0, min(max_bad, len(rest)) + 1)), replace=False):
            bad[t, j] = rng.integers(spec.moduli[t])
    for t in erased:
        bad[t] = rng.integers(0, spec.moduli[t], truth.shape[1], dtype=np.uint64)
    return bad


def same_outcome(a, b):
    (fa, ra), (fb, rb) = a, b
    assert (fa == fb).all()
    assert (ra.uncorrectable_mask == rb.uncorrectable_mask).all()
    assert (ra.tower_fixes == rb.tower_fixes).all()
    for f in (
        "n_columns",
        "n_clean",
        "n_corrected",
        "n_uncorrectable",
        "n_ambiguous",
        "n_out_of_range_words",
        "correct_capacity",
        "detect_guarantee",
    ):
        assert getattr(ra, f) == getattr(rb, f), f


@pytest.mark.parametrize("name", DIFF_SPECS)
@pytest.mark.parametrize("erased", [(), (1,), (0, 4)])
def test_fast_decoder_equals_reference_decoder_even_beyond_capacity(name, erased):
    spec = DIFF_SPECS[name]
    c = TowerCodec(spec)
    if len(erased) > spec.r:
        pytest.skip("more erasures than redundancy")
    rng = np.random.default_rng(zlib.crc32(repr((name, erased)).encode()))
    lifts_ = rng.integers(0, spec.Q, 2500)
    truth = np.stack([lifts_ % m for m in spec.moduli]).astype(np.uint64)
    bad = corrupt_random(spec, truth, rng, max_bad=spec.r + 2, erased=erased)  # often far beyond capacity
    for bound in (None, spec.Q, spec.Q // 2 + 1):
        for max_errors in (None, 0, 1):
            fast = c.correct(bad, bound=bound, erasures=erased, max_errors=max_errors)
            c.reset_hints()
            ref = c._correct_mrs(bad, bound=bound, erasures=erased, max_errors=max_errors)
            strict = c.correct(bad, bound=bound, erasures=erased, max_errors=max_errors, strict=True)
            same_outcome(fast, ref)
            same_outcome(fast, strict)
            assert fast[1].n_ambiguous == 0


def test_hints_do_not_change_results_across_a_stream_of_calls():
    spec = tiny(4)
    c = TowerCodec(spec)
    rng = np.random.default_rng(5)
    truth = np.stack([rng.integers(0, spec.Q, 800) % m for m in spec.moduli]).astype(np.uint64)
    for _ in range(6):  # hints accumulate between calls
        bad = corrupt_random(spec, truth, rng, max_bad=3)
        warm = c.correct(bad)
        fresh = TowerCodec(spec).correct(bad)
        same_outcome(warm, fresh)
    assert c._hits


def test_known_failing_tower_is_tried_first_after_the_first_call():
    spec = make_spec(N=64, L=8, h=1, r=2)
    c = TowerCodec(spec)
    rng = np.random.default_rng(6)
    info = np.stack([rng.integers(0, m, 64, dtype=np.uint64) for m in spec.info])
    code = c.encode(info)
    dead = code.copy()
    dead[7] = rng.integers(0, spec.moduli[7], 64, dtype=np.uint64)  # tower 7 garbage, location unknown
    calls = []
    real = c._try_set
    c._try_set = lambda *a, **k: (calls.append(a[1]), real(*a, **k))[1]
    f1, r1 = c.correct(dead)
    cold = len(calls)
    calls.clear()
    f2, r2 = c.correct(dead)
    warm = len(calls)
    calls.clear()
    c.reset_hints()
    c.correct(dead)
    cold_again = len(calls)
    assert (f1 == code).all() and (f2 == code).all() and r1.ok and r2.ok
    assert cold == 8 and warm == 1 and cold_again == 8, (cold, warm, cold_again)


def test_ambiguous_columns_are_settled_exactly_on_the_mrs_fallback():
    """Lifts just above / below the basis product put X_B next to 0 / P_B, where the fixed-point margin
    cannot decide; the decoder must then decide those columns exactly, not drop them."""
    spec = make_spec(N=64, L=6, h=1, r=2)
    c = TowerCodec(spec)
    j = 2  # treat info tower j as the bad one
    comp = [t for t in range(spec.n) if t != j]
    P = prod(spec.moduli[t] for t in comp[: spec.L])
    assert P + 50 < spec.Q
    xs = [P + d for d in range(40)] + [P - 1 - d for d in range(40)]
    truth = np.array([[X % m for X in xs] for m in spec.moduli], dtype=np.uint64)
    bad = truth.copy()
    bad[j] = (bad[j] + np.uint64(1)) % np.uint64(spec.moduli[j])
    n_mrs = [0]
    real = c._mrs_solve
    c._mrs_solve = lambda *a: (n_mrs.__setitem__(0, n_mrs[0] + len(a[2])), real(*a))[1]
    fixed, rep = c.correct(bad, bound=spec.Q)
    assert n_mrs[0] > 0, "test no longer exercises the fallback"
    assert rep.ok and (fixed == truth).all()
    same_outcome((fixed, rep), c._correct_mrs(bad, bound=spec.Q))


def test_plan_cache_eviction_and_misc_paths():
    spec = tiny(4)
    c = TowerCodec(spec)
    rng = np.random.default_rng(8)
    truth = np.stack([rng.integers(0, spec.Q, 600) % m for m in spec.moduli]).astype(np.uint64)
    bad = corrupt_random(spec, truth, rng, max_bad=3)
    ref = c._correct_mrs(bad)
    c._PLAN_CACHE = 3  # force constant eviction
    same_outcome(c.correct(bad), ref)
    assert len(c._plans) <= 3
    z = np.zeros((spec.n, 0), dtype=np.uint64)  # zero columns, with and without erasures
    for er in ((), (2,)):
        f, rep = c.correct(z, erasures=er)
        assert f.shape == z.shape and rep.ok and rep.n_columns == 0
    with pytest.raises(ValueError):
        c._plan(tuple(range(spec.r + 1)))  # leaves fewer than k towers
    calls = []
    real = c._correct_mrs
    c._correct_mrs = lambda *a, **k: (calls.append(k.get("strict")), real(*a, **k))[1]
    c.correct(bad)
    c.correct(bad, strict=True)
    assert calls == [True]  # strict -> reference decoder only


def test_correct_is_exact_at_the_bound_boundary_at_full_size():
    """Tiny moduli never reach the fixed-point margin; at full size, lifts within 2 of `bound` do."""
    spec = make_spec(N=64, L=6, h=1, r=3)
    c = TowerCodec(spec)
    Q, M = spec.Q, spec.M
    checked = 0
    for b in (1, 2, 12345, Q // 3, Q - 1, Q, Q + 7, M // 2):
        xs = sorted({x for x in (b - 2, b - 1, b, b + 1) if 0 <= x < M})
        truth = np.array([[X % m for X in xs] for m in spec.moduli], dtype=np.uint64)
        for tw in (0, 3, spec.L - 1, spec.L, spec.k, spec.n - 1):
            bad = truth.copy()
            bad[tw] = (bad[tw] + np.uint64(1)) % np.uint64(spec.moduli[tw])
            fast = c.correct(bad, bound=b)
            same_outcome(fast, c._correct_mrs(bad, bound=b))
            for jx, X in enumerate(xs):  # in-range lifts are repaired, the rest flagged
                assert fast[1].uncorrectable_mask[jx] == (X >= b), (b, X, tw)
                if X < b:
                    assert (fast[0][:, jx] == truth[:, jx]).all(), (b, X, tw)
                checked += 1
    assert checked > 100
