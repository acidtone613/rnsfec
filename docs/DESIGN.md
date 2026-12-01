# Design

## 1. Object model
A protected object is an `(n, N)` uint64 array: n *towers* (RNS limbs) by N *columns*.
Column j is the CRT image of one integer **lift** X_j. Towers split into
`L` info (the FHE modulus Q), `h` guard (headroom), `r` redundant.
Formally an RRNS code with k = L + h information moduli and r redundant moduli, legitimate
lift range M = Q·∏guard.

**Distance condition.** If every redundant modulus ≥ every info/guard modulus then any k
towers fix the lift and d_min = r + 1 (two distinct lifts agreeing on a tower set S differ by
a nonzero multiple of ∏S < M, impossible once |S| ≥ k). A column is then uniquely decodable
with e unknown-bad and s known-bad towers iff 2e + s ≤ r. `TowerSpec` enforces the condition
(the weaker "∏red ≥ max(info)" used in the archived v0 project is *not* sufficient — see
`rnsfec.spec` and the archived counterexample).

**Correct vs detect share one budget.** Redundancy spent on correcting e unknown-bad towers is not
available for guaranteed detection: a decoder that corrects up to e (with s erasures) is guaranteed to
*flag* — never miscorrect — patterns of up to d unknown-bad towers only if e + d + s ≤ r
(`TowerSpec.capacity`). Beyond d, a received column can lie within e towers of a *different* codeword
(two codewords at distance r + 1 exist, e.g. lifts 0 and ∏(code moduli except one info modulus)), and
the decoder returns that codeword. `correct(max_errors=...)` lowers e to buy a larger d;
`CorrectionReport.correct_capacity / detect_guarantee` state what a run could promise.

The code is a statement about integers, so it applies to any `(n, N)` array of residues —
coefficient domain *or* NTT domain — as a data code.

## 2. Operations
* **encode**: MRS (Garner) digits of the L info towers, then each guard/redundant tower
  = Σ a_i · (∏_{l<i} q_l) mod t. O(L²) column-ops.
* **detect (fast, exact)**: two levels. (1) From the L info towers, y_i = x_i·(Q/q_i)^{-1} mod q_i
  gives Σ y_i·(Q/q_i) = X_c + vQ with X_c = X mod Q, and the overflow count is
  v = ⌊Σ y_i/q_i⌋ — a function of the info towers *alone*, evaluated in fixed point (B = 64 − bitlen(L)
  fractional bits). (2) X = X_c + s·Q; s = ⌊X/Q⌋ is read off the guard towers by a short Garner step, and
  every one of the r redundant towers is then an independent check of X; `X < bound` is decided from
  s and the fractional part of X_c. Columns whose fixed-point margin cannot settle v or the bound
  (probability ≈ Σq_i / 2^B ≈ 2⁻²⁵ per random column) are re-checked on the exact MRS path, so the
  result is always exact. O(L·(h+r)) per column.
  *Why not Shenoy–Kumaresan?* Taking v from a redundant tower (the classic base-extension trick)
  trusts that tower: a corruption that makes all r redundant towers encode X + c·M, c ≠ 0, passes, so
  detection falls short of the r + 1 distance. (The first version of this codec did that;
  `test_detect_is_exact_over_the_entire_word_space` enumerates the full word space of five small
  specs and `test_coordinated_corruption_…` builds the attack at full size.) Doing the fixed-point
  step over all k = L + h towers is exact too, but fresh data (X < Q = M/2³⁰) then sits inside the
  rounding margin and every column falls back to MRS; hence the two-level form.
* **correct**: bounded-distance decoding by candidate sets. The columns that are not codewords come from
  the exact fast `detect`. For each candidate bad-tower set S ⊇ erasures with |S| − |erasures| ≤ e
  (e = ⌊(r − |erasures|)/2⌋, optionally capped by `max_errors`), tried by increasing weight, a column is
  *decoded from the towers outside S* with the same two-level fixed-point solve as `detect` (basis = first L
  remaining towers → X_B = X mod P_B; next h towers → Garner digit s; X = X_B + s·P_B). It is accepted iff
  every remaining tower agrees and X < bound. Cost per candidate and column is O(L·(h+1)) for the first check,
  with early rejection: a wrong set is dropped after one check tower (probability of surviving ≈ 2⁻³⁰) and only
  survivors are compacted and carried on. A column stops being scanned once solved.
  *Exactness.* Where the fixed-point margin cannot settle the overflow count or the bound (rare), the plan
  reports the column as undecided and the candidate is decided exactly on the MRS path — such a column is
  never treated as "no solution". The fast decoder is therefore a drop-in for the reference decoder
  (`_correct_mrs`, per-candidate full mixed-radix conversion): `test_fast_decoder_equals_reference_decoder_…`
  compares outputs, masks and every report field across h = 0/1/2, r = 2–5, erasures, bounds and `max_errors`,
  deliberately including heavy corruption beyond capacity, and all result files are byte-identical to those
  produced by the reference decoder.
  *Uniqueness.* Within the radius the solution is unique (two codewords within e towers of one word would lie
  within 2e ≤ r − s of each other, below the punctured distance r − s + 1), so the order candidates are tried
  in cannot change the result. The codec therefore tries sets that repaired columns before first
  (`reset_hints()` clears this memory): a dead tower of unknown location is found after n sets on the first
  call and after one set on later calls. `strict=True` runs the reference decoder with a full scan that flags
  two different qualifying lifts as ambiguous; within the radius that cannot happen, so it is a defensive
  cross-check, not a default. Unrepairable columns are returned untouched and flagged.
  *Scaling.* Work grows with the number of candidate sets scanned until every faulty column is solved
  (≤ C(n, w) at weight w), not with clean columns; this is a constant-factor improvement over the reference
  decoder (3–5×), not a change of complexity. There is no polynomial-in-e algebraic decoder here: unlike
  Reed–Solomon, residue-code syndromes are not linear (the lift wraps around modulo M).
  *Limit:* a column with more than d bad towers may be decoded to a wrong codeword (see §1).
* Words ≥ their modulus (typical after a bit flip) are reduced mod q and counted separately.
* Inputs must be non-negative integer arrays; negative values or non-integer dtypes raise instead of
  silently wrapping to huge uint64 words.
* `CorrectionReport` partitions columns: n_columns = n_clean + n_corrected + n_uncorrectable + n_ambiguous;
  `tower_fixes` counts every rewritten word, including words of erased towers in otherwise clean columns.

## 3. Homomorphism and headroom
Operations that act on columns independently and linearly over ℤ keep the code alive without
decoding: **add, neg/sub, small-integer scalar multiple, column permutation**. Lifts grow, so
`Protected` tracks an exclusive upper bound on every lift and raises `HeadroomExceeded` rather
than letting it pass M. `normalize()` returns lifts to [0, Q) exactly: from the MRS digits over
(info ∪ guard) the digit(s) above the info towers are the overflow count k with X = X_c + kQ;
the guard/redundant towers are rebuilt from X_c. One 30-bit guard tower gives ≈2³⁰ headroom.

## 4. What is NOT preserved (measured in `experiments/exp_boundary.py`)
Pointwise product of two arrays, NTT/INTT across all towers, polynomial products, base
conversion, rescale, key switching. For the pointwise product the redundant/guard towers drift
from the code by exactly ⌊XY/Q⌋·Q mod t (verified), i.e. you would need the overflow count of
a full-width product — a base extension as expensive as re-encoding. So: **the codec protects
data between non-linear operations; it does not protect those operations.** Compute-path
protection is the job of per-operator checksums (ABFT); see COVERAGE.md.

## 5. Word size
All moduli < 2³² so residue products fit uint64 (30-bit towers). Real CPU libraries use
50–60-bit towers; porting needs 128-bit mulmod (or Montgomery) in `mrs.py`/`codec.py`. The
mathematics and the tests (exhaustive on tiny moduli, oracle cross-checks) are word-size
independent; a wide-word port is the first engineering gate.
