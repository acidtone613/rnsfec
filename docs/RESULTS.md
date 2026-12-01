# Results (reproduce: `PYTHONPATH=src python experiments/<n>.py`; raw outputs in docs/results/)

Environment: CPython 3.12 + NumPy 2.5 (test suite also run on NumPy 1.26), single thread, 30-bit towers.
Timings indicative only (shared machine, ±30% run to run).

## 1. Protection boundary — which operations keep the code alive (exp_boundary)
```
N=256, L=6, guard=1, redundant=2   (fraction of columns still valid codewords)

  PRESERVED   add (a+b)                                 1.000
  PRESERVED   sub (a-b)                                 1.000
  PRESERVED   scalar mult by 12345                      1.000
  PRESERVED   column permutation (rotation-like)        1.000
  BROKEN      pointwise product a*b (EWM)               0.000
  BROKEN      NTT of every tower                        0.000
  RESTORED    INTT(NTT(a))  (round trip)                1.000
  BROKEN      polynomial product INTT(NTT a * NTT b)    0.000

drift of redundant/guard towers after a pointwise product == floor(XY/Q)*Q (mod t): True
=> every ciphertext multiplication / NTT-domain product / key switch needs a re-encode;
   the codec protects data BETWEEN those operations, not the operations.
```

## 2. Stored/transported data under faults (exp_storage; 20 trials/cell; N=1024, L=16)
```
=== L=16 info + 1 guard + r=2 redundant towers  (storage overhead 18.8%, corrects 1 unknown-bad or 2 known-bad towers per column; flagging of up to 1 unknown-bad towers is guaranteed)
scenario                                        RRNS rec/det/silent    checksum-only detects
3-bit burst x1    (single word)                  20/ 0/ 0 of 20           20/20 (repairs 0)
3-bit burst x16   (sparse upsets)                18/ 2/ 0 of 20           20/20 (repairs 0)
3-bit burst x128  (dense upsets)                  0/20/ 0 of 20           20/20 (repairs 0)
1 tower garbage   (unknown which)                20/ 0/ 0 of 20           20/20 (repairs 0)
1 tower zeroed    (known: erasure)               20/ 0/ 0 of 20           20/20 (repairs 0)
2 towers garbage  (unknown which)                 0/20/ 0 of 20           20/20 (repairs 0)
2 towers dead     (known: erasures)              20/ 0/ 0 of 20           20/20 (repairs 0)
64-column chunk garbage in one tower             20/ 0/ 0 of 20           20/20 (repairs 0)

=== L=16 info + 1 guard + r=3 redundant towers  (storage overhead 25.0%, corrects 1 unknown-bad or 3 known-bad towers per column; flagging of up to 2 unknown-bad towers is guaranteed)
scenario                                        RRNS rec/det/silent    checksum-only detects
3-bit burst x1    (single word)                  20/ 0/ 0 of 20           20/20 (repairs 0)
3-bit burst x16   (sparse upsets)                15/ 5/ 0 of 20           20/20 (repairs 0)
3-bit burst x128  (dense upsets)                  0/20/ 0 of 20           20/20 (repairs 0)
1 tower garbage   (unknown which)                20/ 0/ 0 of 20           20/20 (repairs 0)
1 tower zeroed    (known: erasure)               20/ 0/ 0 of 20           20/20 (repairs 0)
2 towers garbage  (unknown which)                 0/20/ 0 of 20           20/20 (repairs 0)
2 towers dead     (known: erasures)              20/ 0/ 0 of 20           20/20 (repairs 0)
64-column chunk garbage in one tower             20/ 0/ 0 of 20           20/20 (repairs 0)

=== L=16 info + 1 guard + r=4 redundant towers  (storage overhead 31.2%, corrects 2 unknown-bad or 4 known-bad towers per column; flagging of up to 2 unknown-bad towers is guaranteed)
scenario                                        RRNS rec/det/silent    checksum-only detects
3-bit burst x1    (single word)                  20/ 0/ 0 of 20           20/20 (repairs 0)
3-bit burst x16   (sparse upsets)                20/ 0/ 0 of 20           20/20 (repairs 0)
3-bit burst x128  (dense upsets)                 16/ 4/ 0 of 20           20/20 (repairs 0)
1 tower garbage   (unknown which)                20/ 0/ 0 of 20           20/20 (repairs 0)
1 tower zeroed    (known: erasure)               20/ 0/ 0 of 20           20/20 (repairs 0)
2 towers garbage  (unknown which)                20/ 0/ 0 of 20           20/20 (repairs 0)
2 towers dead     (known: erasures)              20/ 0/ 0 of 20           20/20 (repairs 0)
64-column chunk garbage in one tower             20/ 0/ 0 of 20           20/20 (repairs 0)

baselines: no protection -> every row above is SILENT;  3x replication -> 200% overhead.
```
Reading: **0 SILENT in a row is a measurement, not a guarantee.** What is guaranteed is in each header:
a column with ≤ e unknown-bad towers (or ≤ r known-bad) is repaired exactly, and a column with up to
d unknown-bad towers is flagged and never miscorrected (e + d ≤ r; `exp_guarantee` below shows both
the guarantee and where it stops). Beyond d the decoder can return a different valid codeword; for
random garbage at 30-bit towers that is rare (~n/2³⁰ per corrupted column) and did not occur here.
r=3 is the cheapest setting that corrects 1 tower and guarantees 2 are flagged. Checksums detect
everything here but repair nothing. (The r=4 block shifted by one trial from earlier runs only because
the new r=3 block consumes random numbers first.)

## 3. Fault inside a linear chain, repaired once at the end (exp_linear; 30 trials/cell)
```
40-step chains (acc += c * fresh, c < 1000), N=512, L=12; faults hit distinct columns

 r faults        where   recovered  detected  silent   max headroom renormalisations
 2      0     distinct          30         0       0   0
 2      1     distinct          30         0       0   0
 2      5     distinct          30         0       0   0
 2     20     distinct          30         0       0   0
 2      2  same column           3        27       0   0
 4      0     distinct          30         0       0   0
 4      1     distinct          30         0       0   0
 4      5     distinct          30         0       0   0
 4     20     distinct          30         0       0   0
 4      2  same column          30         0       0   0

same, but c < 2^20: lifts outgrow the guard tower, so the chain renormalises (and repairs) mid-way

 r faults        where   recovered  detected  silent   max headroom renormalisations
 2      0     distinct          30         0       0   29
 2      5     distinct          30         0       0   28
 2     20     distinct          30         0       0   29
 2      2  same column          30         0       0   29
 4      0     distinct          30         0       0   29
 4      5     distinct          30         0       0   30
 4     20     distinct          30         0       0   30
 4      2  same column          30         0       0   29
```
In the c < 2^20 table the chain outgrows the guard tower and renormalises about 30 times; each
renormalisation repairs first, so faults are caught as the chain goes. That is why "same column,
2 faults" now recovers 30/30 at r=2 (the first fault is repaired before the second arrives) while
in the c < 1000 table, where the repair happens once at the end, both faults hit one column and are
only detected.

## 4. Cost (exp_cost)
```
N=4096, L=16, guard=1, r=2   (storage overhead 18.8%)
  plain add of two towers sets (L towers)          0.444 ms       1.0x plain add
  protected add (n towers, code kept)              0.606 ms       1.4x plain add
  encode (base extension)                          7.459 ms      16.8x plain add
  detect, fast path (bound=M)                      2.771 ms       6.2x plain add
  detect, fast path (bound=Q, as Protected)        2.823 ms       6.4x plain add
  detect, MRS path                                 7.664 ms      17.2x plain add
  checksum, compute sums (protect)                 0.014 ms       0.0x plain add
  checksum, verify (bad_towers)                    0.023 ms       0.1x plain add
  correct, 1 faulty column (fast decoder)          4.115 ms       9.3x plain add
  correct, 1 faulty column (MRS reference)        11.856 ms      26.7x plain add
  correct, 1024 cols, one bad tower (fast)         5.429 ms      12.2x plain add
  correct, 1024 cols, one bad tower (MRS ref)     19.920 ms      44.8x plain add
  correct, whole tower garbage (fast, cold)       19.762 ms      44.5x plain add
  correct, whole tower garbage (fast, warm)        6.463 ms      14.5x plain add
  correct, whole tower garbage (MRS reference)    83.705 ms     188.4x plain add
  correct, strict full scan (MRS reference)       28.252 ms      63.6x plain add
  -> exact detect = 125x checksum verify, MRS path = 2.7x slower than exact detect
  -> correct, 1024 cols, one bad tower: fast decoder 3.7x faster than the MRS reference
  -> dead tower of unknown location: warm hints 3.1x faster than cold

N=4096, L=16, guard=1, r=4   (storage overhead 31.2%)
  plain add of two towers sets (L towers)          0.444 ms       1.0x plain add
  protected add (n towers, code kept)              0.819 ms       1.8x plain add
  encode (base extension)                          9.083 ms      20.4x plain add
  detect, fast path (bound=M)                      4.538 ms      10.2x plain add
  detect, fast path (bound=Q, as Protected)        3.850 ms       8.7x plain add
  detect, MRS path                                 8.324 ms      18.7x plain add
  checksum, compute sums (protect)                 0.015 ms       0.0x plain add
  checksum, verify (bad_towers)                    0.025 ms       0.1x plain add
  correct, 1 faulty column (fast decoder)          5.502 ms      12.4x plain add
  correct, 1 faulty column (MRS reference)        13.376 ms      30.1x plain add
  correct, 1024 cols, one bad tower (fast)         5.928 ms      13.3x plain add
  correct, 1024 cols, one bad tower (MRS ref)     20.553 ms      46.3x plain add
  correct, whole tower garbage (fast, cold)       23.249 ms      52.3x plain add
  correct, whole tower garbage (fast, warm)        9.246 ms      20.8x plain add
  correct, whole tower garbage (MRS reference)    95.693 ms     215.3x plain add
  correct, strict full scan (MRS reference)      166.976 ms     375.8x plain add
  correct, 1024 cols x 2 bad towers (fast)       132.685 ms     298.6x plain add
  correct, 1024 cols x 2 bad towers (MRS reference)   568.305 ms    1278.9x plain add
  -> exact detect = 156x checksum verify, MRS path = 2.2x slower than exact detect
  -> correct, 1024 cols, one bad tower: fast decoder 3.5x faster than the MRS reference
  -> correct, 1024 cols x 2 bad towers: fast decoder 4.3x faster than the MRS reference
  -> dead tower of unknown location: warm hints 2.5x faster than cold
```
Honest reading. **Detection:** exact detection (also what `Protected.detect()` uses, for any bound) takes
~2.6–4 ms here (r=2 → r=4), roughly 2–3× faster than the full MRS conversion and about 100–125× (r=2) to
140–160× (r=4) a per-tower checksum verify (~25 µs, independent of r); the code's value is repair and
tower-granular tolerance, not cheap detection. **Repair:** the fast candidate-set decoder is ~3–4× faster than
the MRS reference decoder it replaced (1024 columns, one bad tower), and 4.3× faster with two bad towers
per column at r=4 (132.685 ms vs 568.305 ms). A dead tower of unknown location costs 20–23 ms on the first call
(reference decoder: 84–96 ms) and 6–9 ms once the codec has seen that tower fail (what is left is mostly
the exact detect pass). The scaling is unchanged in kind: every candidate set is still tried until the faulty
columns are solved, so scattered multi-tower faults at larger r stay expensive (`1024 cols x 2 bad towers`); the
remaining cost is mostly Python/NumPy call overhead per candidate, which batching candidates would attack.
The "strict full scan" row is the reference decoder scanning every set. Timings are best-of-N against one shared
plain-add baseline on a shared machine: expect ±30% run to run (detect/checksum ratios have ranged 97–125× at
r=2 and 137–159× at r=4 across runs), and the ideal n/L = 1.19× for a protected add shows up as 1.3–1.8×. The
checksum verify (`bad_towers`) is a bare per-tower sum, because Σ words mod q equals Σ (words mod q) mod q.

## 5. Why one flipped word is catastrophic (exp_amplification)
```
single bit flip in one 30-bit residue of a 480-bit coefficient (500 flips):
  median |ΔX|/Q = 0.260   fraction with |ΔX| > Q/1000 = 1.000
  (a flipped low bit of a plain integer would change it by ~2^-480 relative)
```

## 6. Correct vs guaranteed detection (exp_guarantee; tiny moduli so miscorrection is measurable)
```
r=2  (n=6, towers sampled uniformly; 20000 random patterns per cell)
corrects e  flags d  bad towers t   recovered  flagged  MISCORRECTED   guarantee
         1        1             1       20000        0             0   corrected
         1        1             2           0    15847          4153   none
         1        1             3           0    14453          5547   none
         0        2             1           0    20000             0   flagged
         0        2             2           0    20000             0   flagged
         0        2             3           0    19893           107   none

r=3  (n=7, towers sampled uniformly; 20000 random patterns per cell)
corrects e  flags d  bad towers t   recovered  flagged  MISCORRECTED   guarantee
         1        2             1       20000        0             0   corrected
         1        2             2           0    20000             0   flagged
         1        2             3           0    19714           286   none
         1        2             4           0    19577           423   none
         0        3             1           0    20000             0   flagged
         0        3             2           0    20000             0   flagged
         0        3             3           0    20000             0   flagged
         0        3             4           0    19993             7   none

r=4  (n=8, towers sampled uniformly; 20000 random patterns per cell)
corrects e  flags d  bad towers t   recovered  flagged  MISCORRECTED   guarantee
         2        2             1       20000        0             0   corrected
         2        2             2       20000        0             0   corrected
         2        2             3           0    19529           471   none
         2        2             4           0    19138           862   none
         2        2             5           0    18997          1003   none
         1        3             1       20000        0             0   corrected
         1        3             2           0    20000             0   flagged
         1        3             3           0    20000             0   flagged
         1        3             4           0    19983            17   none
         1        3             5           0    19978            22   none
         0        4             1           0    20000             0   flagged
         0        4             2           0    20000             0   flagged
         0        4             3           0    20000             0   flagged
         0        4             4           0    20000             0   flagged
         0        4             5           0    19999             1   none

rows marked corrected/flagged are asserted exact; 'none' rows show what the bound does not promise.
```
Every `corrected` / `flagged` row is asserted exact by the script (0 miscorrections, not just "none
seen"); `none` rows show what the bound does not promise — at r=2 the default decoder miscorrects ≈21%
of 2-tower patterns on these moduli. With 30-bit towers the same events exist but a random pattern
lands on one with probability ~n/2³⁰ (and they can be constructed deliberately, see
`test_full_size_miscorrection_example_and_protected_max_errors`).
