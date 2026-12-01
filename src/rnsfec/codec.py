"""TowerCodec: encode / detect / correct for (n, N) residue arrays.

encode   info towers -> guard + redundant towers          (base extension, O(L^2) per column)
detect   which columns are not codewords                  (fast path O(k*r) per column)
correct  locate and repair up to e unknown-bad towers per column, plus s known-bad
         towers (erasures), 2e + s <= r                    (cold path; candidate-set search,
                                                            O(L*(h+1)) per candidate and column)

Detection is exact: a column passes iff there is an integer X in [0, bound) whose residues
match all n towers.  Correction is bounded-distance decoding: it returns the unique
codeword within e towers of the received column, or flags the column.  It cannot know
that the true error was *larger* than e, so patterns beyond the guaranteed-detection
radius d (see `TowerSpec.capacity`) may be miscorrected -- pass `max_errors` to trade
correction for guaranteed detection.  See docs/DESIGN.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import prod

import numpy as np

from .mrs import U, mrs_for
from .spec import TowerSpec


class Uncorrectable(Exception):
    """Raised by callers (e.g. Protected.repair) when columns cannot be repaired."""


def as_words(a, what: str = "towers") -> np.ndarray:
    """Validate and convert an integer array to contiguous uint64 (no silent wrap-around)."""
    a = np.asarray(a)
    if a.dtype == np.uint64:
        return np.ascontiguousarray(a)
    if a.dtype.kind == "u":
        return np.ascontiguousarray(a, dtype=np.uint64)
    if a.dtype.kind == "i":
        if (a < 0).any():
            raise ValueError(f"{what} contain negative values")
        return np.ascontiguousarray(a, dtype=np.uint64)
    raise TypeError(f"{what} must be an integer array, got dtype {a.dtype}")


@dataclass
class CorrectionReport:
    """Outcome of `TowerCodec.correct`.

    Every column lands in exactly one of clean / corrected / uncorrectable / ambiguous:
    n_columns == n_clean + n_corrected + n_uncorrectable + n_ambiguous.
    "corrected" means at least one word was rewritten (including words of erased towers).
    """

    n_columns: int
    n_clean: int
    n_corrected: int
    n_uncorrectable: int
    n_ambiguous: int
    n_out_of_range_words: int
    tower_fixes: np.ndarray  # per-tower number of rewritten words
    uncorrectable_mask: np.ndarray  # (N,) bool; True where data could not be repaired
    correct_capacity: int = 0  # e: unknown-bad towers per column the run could correct
    detect_guarantee: int = 0  # d: unknown-bad towers per column guaranteed flagged, never miscorrected

    @property
    def ok(self) -> bool:
        return self.n_uncorrectable == 0 and self.n_ambiguous == 0


class _Plan:
    """Exact fixed-point decoding of columns for one excluded tower set S (the towers assumed bad).

    The complement of S is split in tower order into  basis (first L towers) | garner (next h) | checks.
      1. basis -> X_B = X mod P_B.  With y_i = x_i * (P_B/b_i)^-1 mod b_i,
             sum_i y_i * (P_B/b_i) = X_B + v*P_B   and   sum_i y_i / b_i = X_B/P_B + v,
         so v = floor(sum y_i/b_i) depends on the basis towers alone, and is evaluated in fixed point
         with B fractional bits (truncation error < sum(b_i) units of 2^-B).
      2. X = X_B + s*P_B, where s = floor(X/P_B) < prod(garner moduli) is read off the garner towers by
         a short Garner step.  (Any k = L + h towers have product >= M, so this covers every lift < M.)
      3. Every check tower must agree with X, and X < bound is decided from s and the fractional part
         of X_B.
    Columns whose fixed-point margin cannot settle v or the bound are returned as ambiguous (~2^-25 of
    random columns for the all-information basis; more when S removes towers and X_B lands near 0 or
    P_B), and the caller decides them exactly on the MRS path -- the result is never approximate.
    """

    def __init__(self, spec: TowerSpec, mods: tuple[int, ...], S: tuple[int, ...]):
        L, h = spec.L, spec.h
        comp = [t for t in range(spec.n) if t not in S]
        if len(comp) < spec.k:
            raise ValueError(f"excluding {len(S)} towers leaves fewer than k={spec.k}")
        self.S, self.mods, self.L, self.h = S, mods, L, h
        self.basis, self.garn, self.chk = comp[:L], comp[L : L + h], comp[L + h :]
        self.bm = [mods[t] for t in self.basis]
        P = self.P = prod(self.bm)
        self.B = 64 - L.bit_length()  # L * 2^B < 2^64
        self.E = sum(self.bm)
        self.inv = [pow((P // m) % m, -1, m) for m in self.bm]
        self.rec = [(1 << self.B) // m for m in self.bm]
        others = self.garn + self.chk + list(S)
        self.Cq = {t: [(P // m) % mods[t] for m in self.bm] for t in others}
        self.Pm = {t: P % mods[t] for t in others}
        self.Pinv = {t: pow(P % mods[t], -1, mods[t]) for t in self.garn}
        self.mg = mrs_for(tuple(mods[t] for t in self.garn)) if h else None

    def _xb(self, t: int, y, v) -> np.ndarray:  # X_B mod m_t
        m = U(self.mods[t])
        acc = np.zeros(len(v), dtype=np.uint64)
        Cq = self.Cq[t]
        for j in range(self.L):
            acc = (acc + (y[j] * U(Cq[j])) % m) % m
        return (acc + m - (v % m) * U(self.Pm[t]) % m) % m

    def _pred(self, t: int, y, v, d) -> np.ndarray:  # X mod m_t, X = X_B + s*P_B
        p = self._xb(t, y, v)
        if self.h:
            m = U(self.mods[t])
            p = (p + (self.mg.residue(d, self.mods[t]) * U(self.Pm[t])) % m) % m
        return p

    def decode(self, T: np.ndarray, bound: int, want=(), compact: bool = True):
        """T: (n, m) reduced words.  Returns (pos, vals, amb):
        pos   indices of columns consistent with every tower outside S and with X < bound (decided);
        vals  {t: X mod m_t at pos} for t in `want`;
        amb   indices of columns this plan could not decide (caller must decide them exactly)."""
        L, h, B, P = self.L, self.h, self.B, self.P
        m_ = T.shape[1]
        y = [T[b] * U(self.inv[i]) % U(self.bm[i]) for i, b in enumerate(self.basis)]
        acc = np.zeros(m_, dtype=np.uint64)
        for i in range(L):
            acc += y[i] * U(self.rec[i])  # each term < 2^B; the sum cannot wrap
        low = acc & U((1 << B) - 1)  # frac(sum y_i/b_i) in units of 2^-B
        v = acc >> U(B)  # overflow count, valid unless ambiguous
        margin = low + U(self.E)  # true frac lies in [low, margin)
        amb = margin >= U(1 << B)  # truncation error could move v
        s_b, b_rem = divmod(bound, P)  # bound = s_b*P_B + b_rem
        x2B = b_rem << B  # X_B < b_rem  <=>  frac * 2^B < b_rem * 2^B / P_B
        xc_lt = margin <= U(x2B // P)
        xc_ge = low >= U(-(-x2B // P))
        if h:
            zs = []
            for g in self.garn:  # s mod g = (x_g - X_B) * P_B^-1 mod g
                m = U(self.mods[g])
                zs.append((T[g] + m - self._xb(g, y, v)) % m * U(self.Pinv[g]) % m)
            d = self.mg.digits(zs)  # s = sum d_j * prod(garner[:j])
            s_lt = self.mg.less_than(d, s_b)
            s_eq = self.mg.less_than(d, s_b + 1) & ~s_lt
        else:
            d = None
            s_lt = np.full(m_, s_b > 0)
            s_eq = np.full(m_, s_b == 0)
        in_rng = s_lt | (s_eq & xc_lt)
        out_rng = ~(s_lt | s_eq) | (s_eq & xc_ge)
        amb |= ~(in_rng | out_rng)  # range undecidable at this precision
        alive = in_rng & ~amb

        def squeeze(idx):
            return [a[idx] for a in y], v[idx], ([a[idx] for a in d] if h else None)

        if compact:  # reject on the first check, then work on survivors only
            pos = None
            for t in self.chk:
                if pos is None:
                    alive &= self._pred(t, y, v, d) == T[t]
                    pos = np.flatnonzero(alive)
                    y, v, d = squeeze(pos)
                elif len(pos):
                    keep = np.flatnonzero(self._pred(t, y, v, d) == T[t][pos])
                    pos = pos[keep]
                    y, v, d = squeeze(keep)
            if pos is None:
                pos = np.flatnonzero(alive)
                if want:
                    y, v, d = squeeze(pos)
        else:
            for t in self.chk:
                alive &= self._pred(t, y, v, d) == T[t]
            pos = np.flatnonzero(alive)
            if want:
                y, v, d = squeeze(pos)
        vals = {t: (self._pred(t, y, v, d) if len(pos) else np.empty(0, dtype=np.uint64)) for t in want}
        return pos, vals, np.flatnonzero(amb)


class TowerCodec:
    _PLAN_CACHE = 4096  # plans are small (O(L*(h+r)) ints); the cache is cleared when it fills
    _HINT_CACHE = 1 << 17

    def __init__(self, spec: TowerSpec):
        self.spec = spec
        self.mods = tuple(spec.moduli)
        self._mcol = np.array(self.mods, dtype=np.uint64)[:, None]
        B = 64 - spec.L.bit_length()
        if (spec.L * max(self.mods)).bit_length() + 8 > B:
            raise ValueError("too many / too wide towers for the fixed-point decoder")
        self._plans: dict[tuple[int, ...], _Plan] = {}
        self._hits: dict[
            tuple[int, ...], int
        ] = {}  # candidate set -> columns it has repaired (ordering hint)

    # ------------------------------------------------------------------ helpers
    def _reduce(self, towers: np.ndarray) -> tuple[np.ndarray, int]:
        t = as_words(towers)
        if t.ndim != 2 or t.shape[0] != self.spec.n:
            raise ValueError(f"expected an ({self.spec.n}, N) array")
        oor = int((t >= self._mcol).sum())
        return t % self._mcol, oor

    def _bound(self, bound: int | None) -> int:
        if bound is None:
            return self.spec.M
        if bound < 0:
            raise ValueError("bound must be >= 0")
        return min(int(bound), self.spec.M)

    def _plan(self, S: tuple[int, ...]) -> _Plan:
        p = self._plans.get(S)
        if p is None:
            if len(self._plans) >= self._PLAN_CACHE:
                self._plans.clear()
            p = self._plans[S] = _Plan(self.spec, self.mods, S)
        return p

    def reset_hints(self) -> None:
        """Forget which towers have failed before (affects only the order candidates are tried in)."""
        self._hits.clear()

    # ------------------------------------------------------------------- encode
    def encode(self, info: np.ndarray) -> np.ndarray:
        """(L, N) info towers -> (n, N) code array with canonical lifts (X < Q)."""
        s = self.spec
        info = as_words(info, "info towers")
        if info.ndim != 2 or info.shape[0] != s.L:
            raise ValueError(f"expected an ({s.L}, N) array")
        im = np.array(s.info, dtype=np.uint64)[:, None]
        if (info >= im).any():
            raise ValueError("info residues must be reduced")
        mrs = mrs_for(tuple(s.info))
        a = mrs.digits([info[i] for i in range(s.L)])
        out = np.empty((s.n, info.shape[1]), dtype=np.uint64)
        out[: s.L] = info
        for t in range(s.L, s.n):
            out[t] = mrs.residue(a, self.mods[t])
        return out

    # ------------------------------------------------------------------- detect
    def _fast_bad(self, T: np.ndarray, bound: int) -> np.ndarray:
        """Exact, O(L*(h+r)) per column; ambiguous columns are re-checked on the MRS path."""
        pos, _, amb = self._plan(()).decode(T, bound, (), compact=False)
        bad = np.ones(T.shape[1], dtype=bool)
        bad[pos] = False
        if len(amb):
            bad[amb] = self._mrs_bad(T[:, amb], bound)
        return bad

    def _mrs_bad(self, T: np.ndarray, bound: int) -> np.ndarray:
        """Exact reference path via full mixed-radix conversion, O(k^2) per column."""
        s = self.spec
        mrs = mrs_for(tuple(s.code_info))
        a = mrs.digits([T[i] for i in range(s.k)])
        ok = mrs.less_than(a, bound)
        for t in range(s.k, s.n):
            ok &= mrs.residue(a, self.mods[t]) == T[t]
        return ~ok

    def detect(self, towers: np.ndarray, bound: int | None = None) -> np.ndarray:
        """(N,) bool: True where the column is NOT a codeword with lift < bound.

        Exact for any bound (default: the full code range M).  Out-of-range words
        (>= modulus) are reduced first and counted separately by `correct`.
        """
        T, _ = self._reduce(towers)
        return self._fast_bad(T, self._bound(bound))

    # ------------------------------------------------------------------ correct
    def _erasure_set(self, erasures) -> tuple[int, ...]:
        s = self.spec
        E = tuple(sorted({int(e) for e in erasures}))
        if any(not 0 <= e < s.n for e in E):
            raise ValueError("erasure tower index out of range")
        if len(E) > s.r:
            raise ValueError(f"{len(E)} erasures exceed redundancy r={s.r}")
        return E

    def _mrs_solve(self, T: np.ndarray, S: tuple[int, ...], cols: np.ndarray, bound: int):
        """Exact per-set decode of T[:, cols] on the MRS path -> (ok, digits, mrs)."""
        s = self.spec
        use = [t for t in range(s.n) if t not in S]
        first, rest = use[: s.k], use[s.k :]
        mrs = mrs_for(tuple(self.mods[t] for t in first))
        sub = T[:, cols]
        a = mrs.digits([sub[t] for t in first])
        ok = mrs.less_than(a, bound)
        for t in rest:
            ok &= mrs.residue(a, self.mods[t]) == sub[t]
        return ok, a, mrs

    def _try_set(self, T: np.ndarray, S: tuple[int, ...], bound: int, want):
        """Columns of T that are consistent with every tower outside S and lift < bound, and the
        corrected values of the `want` towers there.  Always exact: undecided columns are settled on
        the MRS path.  Returns (pos, vals)."""
        pos, vals, amb = self._plan(S).decode(T, bound, want)
        if len(amb):
            ok, a, mrs = self._mrs_solve(T, S, amb, bound)
            hit = amb[ok]
            if len(hit):
                a_hit = [x[ok] for x in a]
                pos = np.concatenate([pos, hit])
                vals = {t: np.concatenate([vals[t], mrs.residue(a_hit, self.mods[t])]) for t in want}
        return pos, vals

    def correct(
        self,
        towers: np.ndarray,
        bound: int | None = None,
        erasures=(),
        strict: bool = False,
        max_errors: int | None = None,
    ) -> tuple[np.ndarray, CorrectionReport]:
        """Repair up to e unknown-bad towers per column plus the given erasures.

        e = floor((r - len(erasures)) / 2), optionally capped by `max_errors`.  Capping
        trades correction for guaranteed detection: patterns of up to
        `report.detect_guarantee` bad towers are always flagged, never miscorrected;
        beyond that a bounded-distance decoder may return a *different valid* codeword.

        Method: columns that are not codewords (exact fast `detect`) are matched against candidate
        bad-tower sets in order of weight; each candidate costs O(L*(h+1)) per column with early
        rejection after the first redundancy check, and a column stops being scanned once solved.
        Within the decoding radius the solution is unique (two codewords within e towers of one word
        would lie within 2e <= r - s of each other, below the punctured distance r - s + 1), so the
        search order cannot change the result; sets that repaired columns before are tried first
        (`reset_hints()` clears that memory).

        `strict=True` runs the independent reference decoder (`_correct_mrs`): a full scan of every
        candidate set on the mixed-radix path, flagging two different qualifying lifts as ambiguous.
        Within the radius that cannot happen, so strict mode is a defensive cross-check, not a default.
        """
        if strict:
            return self._correct_mrs(towers, bound, erasures, strict=True, max_errors=max_errors)
        s = self.spec
        T, oor = self._reduce(towers)
        N = T.shape[1]
        bound = self._bound(bound)
        E = self._erasure_set(erasures)
        e_cap, d_guar = s.capacity(len(E), max_errors)
        cands = [t for t in range(s.n) if t not in E]
        out = T.copy()
        if E:  # erased towers are rewritten even in consistent columns
            pos, vals = self._try_set(T, E, bound, E)
            for t in E:
                out[t, pos] = vals[t]
            consistent = np.zeros(N, dtype=bool)
            consistent[pos] = True
            unsolved = np.flatnonzero(~consistent)
        else:
            unsolved = np.flatnonzero(self._fast_bad(T, bound))
        if len(unsolved):
            Tu = T[:, unsolved]
            for w in range(1, e_cap + 1):  # w = 0 is the erasure-only solve above
                sets = list(combinations(cands, w))
                if self._hits:
                    sets.sort(key=lambda B_: -self._hits.get(B_, 0))
                for Bset in sets:
                    if len(unsolved) == 0:
                        break
                    S = tuple(sorted(E + Bset))
                    pos, vals = self._try_set(Tu, S, bound, S)
                    if len(pos) == 0:
                        continue
                    cols = unsolved[pos]
                    for t in S:
                        out[t, cols] = vals[t]
                    if len(self._hits) >= self._HINT_CACHE:
                        self._hits.clear()
                    self._hits[Bset] = self._hits.get(Bset, 0) + len(pos)
                    keep = np.ones(len(unsolved), dtype=bool)
                    keep[pos] = False
                    unsolved, Tu = unsolved[keep], Tu[:, keep]
                if len(unsolved) == 0:
                    break
        unc_mask = np.zeros(N, dtype=bool)
        unc_mask[unsolved] = True
        changed = out != T
        n_corrected = int(changed.any(axis=0).sum())
        n_unc = len(unsolved)
        report = CorrectionReport(
            n_columns=N,
            n_clean=N - n_corrected - n_unc,
            n_corrected=n_corrected,
            n_uncorrectable=n_unc,
            n_ambiguous=0,
            n_out_of_range_words=oor,
            tower_fixes=changed.sum(axis=1).astype(np.int64),
            uncorrectable_mask=unc_mask,
            correct_capacity=e_cap,
            detect_guarantee=d_guar,
        )
        return out, report

    # ------------------------------------------------- reference decoder (MRS)
    def _correct_mrs(
        self,
        towers: np.ndarray,
        bound: int | None = None,
        erasures=(),
        strict: bool = False,
        max_errors: int | None = None,
    ) -> tuple[np.ndarray, CorrectionReport]:
        """Reference decoder: per candidate set, a full mixed-radix conversion (O(k^2) per column).

        Slow but independent of the fixed-point machinery.  `correct(strict=True)` runs this with a full
        scan that flags two different qualifying lifts as ambiguous; the test-suite uses it as the oracle
        for the fast decoder.  Same arguments and report as `correct`.
        """
        s = self.spec
        T, oor = self._reduce(towers)
        N = T.shape[1]
        bound = self._bound(bound)
        E = tuple(sorted({int(e) for e in erasures}))
        if any(not 0 <= e < s.n for e in E):
            raise ValueError("erasure tower index out of range")
        if len(E) > s.r:
            raise ValueError(f"{len(E)} erasures exceed redundancy r={s.r}")
        e_cap, d_guar = s.capacity(len(E), max_errors)
        cands = [t for t in range(s.n) if t not in E]

        def solve(S, cols):
            use = [t for t in range(s.n) if t not in S]
            if len(use) < s.k:
                return None
            first, rest = use[: s.k], use[s.k :]
            mrs = mrs_for(tuple(self.mods[t] for t in first))
            sub = T[:, cols]
            a = mrs.digits([sub[t] for t in first])
            ok = mrs.less_than(a, bound)
            for t in rest:
                ok &= mrs.residue(a, self.mods[t]) == sub[t]
            return ok, a, mrs

        # columns already consistent once the erased towers are ignored
        ok0, a0, mrs0 = solve(E, np.arange(N))
        out = T.copy()
        if E:  # erased towers are rewritten even in consistent columns
            clean = np.flatnonzero(ok0)
            for t in E:
                out[t, clean] = mrs0.residue([x[clean] for x in a0], self.mods[t])
        bad_idx = np.flatnonzero(~ok0)
        has = np.zeros(len(bad_idx), dtype=bool)
        amb = np.zeros(len(bad_idx), dtype=bool)
        sol = np.zeros((s.n, len(bad_idx)), dtype=np.uint64)

        if len(bad_idx):
            for w in range(1, e_cap + 1):  # w = 0 is the erasure-only solve above
                for B in combinations(cands, w):
                    S = tuple(sorted(set(E) | set(B)))
                    pos = np.arange(len(bad_idx)) if strict else np.flatnonzero(~has)
                    if len(pos) == 0:
                        break
                    r_ = solve(S, bad_idx[pos])
                    if r_ is None:
                        continue
                    ok, a, mrs = r_
                    hit = pos[ok]
                    if len(hit) == 0:
                        continue
                    a_hit = [x[ok] for x in a]
                    full = np.stack([mrs.residue(a_hit, self.mods[t]) for t in range(s.n)])
                    new = ~has[hit]
                    sol[:, hit[new]] = full[:, new]
                    has[hit[new]] = True
                    old = ~new
                    if old.any():
                        differ = (sol[:, hit[old]] != full[:, old]).any(axis=0)
                        amb[hit[old][differ]] = True

        good = has & ~amb
        if good.any():
            out[:, bad_idx[good]] = sol[:, good]
        changed = out != T
        fixes = changed.sum(axis=1).astype(np.int64)
        n_corrected = int(changed.any(axis=0).sum())
        unc_mask = np.zeros(N, dtype=bool)
        unc_mask[bad_idx[~has]] = True
        unc_mask[bad_idx[amb]] = True
        n_unc, n_amb = int((~has).sum()), int(amb.sum())
        report = CorrectionReport(
            n_columns=N,
            n_clean=N - n_corrected - n_unc - n_amb,
            n_corrected=n_corrected,
            n_uncorrectable=n_unc,
            n_ambiguous=n_amb,
            n_out_of_range_words=oor,
            tower_fixes=fixes,
            uncorrectable_mask=unc_mask,
            correct_capacity=e_cap,
            detect_guarantee=d_guar,
        )
        return out, report
