# rnsfec — a measured boundary study of tower-level correction for RNS (FHE-style) data

[![CI](https://github.com/acidtone613/rnsfec/actions/workflows/ci.yml/badge.svg)](https://github.com/acidtone613/rnsfec/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![license](https://img.shields.io/badge/license-MIT-blue)

An RNS polynomial stack — n towers (limbs) × N columns — read as an RRNS codeword per column:
redundant towers added by base extension, so corrupted towers can be **detected, located and
repaired**, including whole-tower/device loss, in data you cannot simply recompute (stored
evaluation keys, ciphertexts at rest, cross-device transfers). The code **survives column-wise
linear operations** (add, sub, small scalars, permutations) without decoding.

This repository is the measurement of where that holds and where it stops. It is not a new code —
redundant-residue correction is classical — and not the first scheme to protect stored FHE data with
redundancy. What is recorded here is the boundary, the costs, and the cases where a plain checksum is
the better tool. Novelty questions are answered in [docs/LITERATURE.md](docs/LITERATURE.md), not on
this page.

> Status: working prototype, 73 tests, boundaries measured. Not integrated with a real FHE library
> (30-bit towers only) and no end-to-end evaluation yet — see the gates below.

## What this is not
* **Not a novel code.** RRNS correction with redundant moduli is 1970s work (Mandelbaum 1972;
  Barsi–Maestrini). The construction here is the classical one, applied at tower granularity.
* **Not new for stored FHE data in general.** X-Cipher erasure-codes whole ciphertext columns across
  servers and keeps its codewords through homomorphic addition; ReliaFHE reports sub-1% checksum
  parity for storage. Both are read in `docs/LITERATURE.md` along with what still differs.
* **Not a compute-path protector.** Exact detection costs ~100–150× a per-tower checksum verify here,
  and the code is destroyed by NTT and pointwise products — a re-encode is needed after them
  (`docs/COVERAGE.md`).
* **Not integrated.** 30-bit towers, no OpenFHE tower import/export, one CPU core, and Python call
  overhead still dominates `correct`.

## Quick start
```bash
pip install -e ".[dev]"                       # numpy>=1.26 (tested on 1.26 and 2.5) + pytest
python -m pytest tests -q                     # 73 passed
python experiments/exp_boundary.py            # what the code survives and what breaks it
python experiments/exp_storage.py 20          # fault-tolerance sweep
python experiments/exp_guarantee.py           # correct-vs-detect: what is and is not guaranteed
python experiments/exp_cost.py                # timings, incl. fast decoder vs MRS reference
```
```python
import numpy as np
from rnsfec import TowerCodec, Protected, make_spec

spec = make_spec(N=4096, L=16, h=1, r=2)  # 16 FHE towers + 1 guard + 2 redundant, 30-bit NTT primes
codec = TowerCodec(spec)
rng = np.random.default_rng(0)
info_towers = np.stack(
    [rng.integers(0, m, 4096, dtype=np.uint64) for m in spec.info]
)  # your (16, N) residues
other_info = np.stack([rng.integers(0, m, 4096, dtype=np.uint64) for m in spec.info])
code = codec.encode(info_towers)  # (16, N) uint64 -> (19, N)
bad = code.copy()
bad[5] = 0  # a tower dies, nobody tells the decoder
fixed, report = codec.correct(bad)  # repaired; report.ok, report.tower_fixes
other = Protected.from_info(codec, other_info)  # a second protected operand
acc = Protected(codec, fixed).add(other).mul_scalar(7)  # code stays valid through linear ops
acc = acc.normalize()  # exact reduction back below Q

# Correct, or only detect?  Redundancy r buys e corrected + d guaranteed-flagged with e + d <= r.
spec.capacity()  # r=2 -> (1, 1): fixes 1 bad tower, guarantees nothing about 2
_, rep = codec.correct(
    bad, max_errors=0
)  # r=2 -> detect-only: any <= 2 bad towers are flagged, never "fixed"
```

## Layout
```
src/rnsfec/  spec.py (TowerSpec, distance condition)   mrs.py (vector Garner arithmetic)
             codec.py (encode / detect / correct)       protected.py (headroom-tracked linear ops)
             ntt.py (for boundary demos)  faults.py  baselines.py
tests/       exhaustive on tiny moduli (every word of the space), big-int oracle cross-checks,
             linear-op, fault and input-validation tests
experiments/ boundary, storage, linear, cost, amplification, guarantee   docs/  DESIGN COVERAGE LITERATURE RESULTS
```

## What was measured (docs/RESULTS.md)
* r=2 (19% overhead): any single whole tower dead or garbage → exact recovery, no hint needed;
  2 known-dead towers → exact recovery. **Two unknown-bad towers in one column are not guaranteed to
  be flagged:** correcting 1 leaves no guaranteed detection of 2, and a bounded-distance decoder can
  decode such a column to a different valid codeword (constructed in `tests/test_codec.py`; ~21% of
  2-tower patterns on tiny moduli, `exp_guarantee`). For random garbage at 30-bit towers this is
  rare (~n/2³⁰ per corrupted column) and none occurred in any trial, but it is a probability, not a
  guarantee. Guarantees: r=3 corrects 1 and **always** flags 2; r=2 with `max_errors=0` is detect-only
  and always flags up to 2. In general: correct e + guaranteed-flag d ≤ r (`TowerSpec.capacity`).
* r=4 (31%): corrects 2 unknown-bad towers (e=2, d=2: three or more bad towers in a column are not
  guaranteed to be flagged); `max_errors=1` corrects 1 and always flags 3.
* Code survives add / sub / scalar / permutation (fraction of valid columns 1.000); breaks on pointwise
  product and NTT (0.000), with the drift identified exactly as ⌊XY/Q⌋·Q.
* Cost: exact detection is ≈ 100× (r=2) to ≈ 150× (r=4) a per-tower checksum verify
  (2.7–3.7 ms vs 25 µs at N=4096, L=16) — use checksums to *detect*, this to *repair*.
* The 19%/31% buys repair. For context, the published alternatives are TMR at >200% overhead with
  recovery, and SECDED ECC at 12.5% correcting single bits only — those are Rajagede & Solihin's
  measurements, quoted in `docs/LITERATURE.md`, not re-run here.

## Gates before more investment
1. Read ReliaFHE's storage-protection section (the paper's RRNS passage is already quoted and
   answered in `docs/LITERATURE.md`; the storage design itself is still unread).
2. Wide-word port (50–60-bit towers, 128-bit mulmod) and an OpenFHE tower import/export adapter.
3. Batch all candidate sets into single array operations (Python overhead is now the main cost of
   `correct`); an algebraic syndrome decoder looks unlikely for residue codes (the lift wraps around,
   so syndromes are not linear); per-word CRC → erasure marking.
4. End-to-end: fault-inject real ciphertext/key storage, compare against DRAM-ECC-equivalent and
   replication baselines on overhead and recovery.

Kill criterion, unchanged and still live: if (1) shows tower-level correction is already standard, or
(4) shows no regime where repair beats "detect + refetch from a replica" on cost, stop and write up
the boundary results alone.

## Compatibility
CPython 3.11 and 3.12, NumPy 1.26 and 2.x, one CPU core, no compiled extensions. Reduced residue
arithmetic is done in `uint64`; 128-bit mulmod is not available here, so tower moduli are 30-bit
(`make_spec`) and the fixed-point decoder requires L * max(modulus) to fit the same budget.

## License
MIT — see [LICENSE](LICENSE).
