# Changelog

## Unreleased

### Changed: faster `correct()`
- `correct()` now decodes each candidate bad-tower set with the same exact two-level fixed-point solve as
  `detect` (basis -> Garner step -> check towers, early rejection after the first check, survivors compacted),
  instead of a full mixed-radix conversion per candidate: ~3-4x faster for scattered faults and ~4-5x for an
  unknown dead tower on the first call (more once the codec has seen that tower fail: candidate order is
  learned from previous repairs, and results never depend on order). Columns the fixed-point margin cannot
  decide are decided exactly on the MRS path, so output is identical to the old decoder (verified
  differentially, and by byte-identical experiment results).
- The previous decoder is kept as `TowerCodec._correct_mrs` and is what `correct(strict=True)` runs: an
  independent full-scan cross-check and the oracle for the differential tests.
- New: `TowerCodec.reset_hints()`. The codec holds small caches (decode plans, candidate-order hints) that
  affect speed only; one codec is not designed for concurrent use from several threads.

### Fixed
- **`detect` is now exact.** The previous fast path took the CRT overflow count from a redundant
  tower, so a column whose r redundant towers all encoded `X + c*M` (c != 0) passed as a codeword,
  contradicting d_min = r + 1. The overflow count now comes from the info towers (fixed point, with an
  exact MRS fallback for the ~2^-25 of columns where rounding could matter). `Protected.detect()` uses
  the fast path for any bound; before, only `bound >= M` did.
- Correcting 1 and "never silent" for 2 bad towers at r=2 was documented as a guarantee; it is only a
  probability. Docs and tests now state and pin the real rule: correct e, guaranteed-flag d, e + d <= r.
- `CorrectionReport` counts erased-tower rewrites in otherwise clean columns and partitions the columns
  (`n_columns == n_clean + n_corrected + n_uncorrectable + n_ambiguous`).
- Negative / non-integer inputs raise instead of wrapping to huge uint64 words; `Protected.permute`
  rejects non-permutations; `corrupt_chunk` validates its range; `Protected` requires `bound >= 1`.

- `TowerChecksum.bad_towers` no longer reduces every word before summing (the sum is identical mod q); it
  is ~10x faster and falls back to reduce-first only for words >= 2^32, where the uint64 sum could wrap.
  `exp_cost` now times this verify function and prints the detect/checksum ratio explicitly; the documented
  figure becomes ~100x (r=2) to ~150x (r=4), replacing a single "~150x" taken from a bare-sum timing.
- Lint leftovers removed (unused imports/variable, placeholder-less f-string, unused loop variable).

### Added
- `TowerSpec.capacity(erasures, max_errors)`, `correct(..., max_errors=)`, `Protected.repair/normalize(max_errors=)`,
  `CorrectionReport.correct_capacity / detect_guarantee`.
- `experiments/exp_guarantee.py`; exhaustive exact-detection tests over whole word spaces; tests for
  `faults.py`, `baselines.py` and the README quick start; GitHub Actions CI (Python 3.11/3.12, NumPy 1.26/latest).

### Changed (behaviour)
- `correct(strict=...)` and `Protected.repair(strict=...)` now default to **False**: within the decoding
  radius a second solution cannot exist, so the full subset scan only re-verified that. Correction of a few
  faulty columns is up to ~10x faster at r=4. Pass `strict=True` for the old exhaustive self-check.
- `exp_linear` also runs a c < 2^20 variant that actually triggers renormalisation; `exp_cost` reports
  best-of-7 timings against one shared baseline.
