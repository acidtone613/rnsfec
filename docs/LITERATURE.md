# Literature map (what I actually read vs. only saw a snippet of)

**Gate 1 of the README is closed (2026-12-01).** The gate asked: read ReliaFHE and the memory-fault
paper's mitigation section, then confirm or retire the claim that cross-tower RRNS correction for
stored/transferred FHE data is novel. Verdict below, then the evidence.

## Verdict: the gap is real, but it is a refutation, not a silence

The narrow claim survives; the broad one must be retired.

* **Retire:** "no source uses RRNS to protect FHE data." False as stated. Li et al. (ReliaFHE,
  ASPLOS '26) name Redundant RNS explicitly and dismiss it: *"the Redundant RNS (RRNS) has been well
  recognized as a technique for protecting computational errors [62], but it is incompatible with FHE
  because ciphertexts already reside in the RNS representation."* ReliaFHE also claims to be *"the
  first work dedicated to FHE reliability, covering both computation and storage"* — a first-claim
  this repo now has to answer, not sidestep.
* **Confirm (narrow):** no source read here adds *redundant towers to a ciphertext's own RNS basis*
  and uses them to **correct** unknown-location tower faults in stored or transferred data. Every
  FHE-reliability mechanism in the two gate papers protects by checksum/ECC/modular redundancy over
  whole ciphertexts or over kernel operands — none codes across the tower dimension. Rajagede &
  Solihin are explicit that the space is unsolved (their Observation 4), and their nearest idea,
  the modulo check, is detection-only at 11.2%.
* **The real contribution is therefore an argument, not a gap:** ReliaFHE's incompatibility claim is
  the one that has to be met, and it is answerable — a tower-level RRNS code is compatible with FHE
  precisely because the ciphertext is already in RNS: the redundant towers are added by base
  extension in the same basis, and the code is preserved by the column-linear operations. What it is
  *not* compatible with is NTT, pointwise multiplication, rescale and key switching — which
  `docs/COVERAGE.md` already concedes and quantifies. The paper should state the disagreement with
  ReliaFHE head-on; "unexplored" is no longer an accurate framing.

## What each source says, and how much of it I actually read

### Rajagede & Solihin, *Reliability Analysis of FHE Systems Under Memory Faults*, arXiv:2509.20686 — mitigation sections read in full

Read: §5.3 (ECC, TMR, checksum, output check), §5.4 (modulo check, DE-CKKS), §6.4 (their
implementations), §7.4 (results), §8. Skimmed: fault-injection methodology.

Their whole mitigation taxonomy is Table 1: SECDED ECC, TMR, checksum, output check, DataSeal,
zkOpenFHE, modulo check, OpenFHE DE-CKKS. **Coding across RNS towers appears nowhere in it.** Their
measured trade-offs:

| mechanism | overhead | detection | notes |
|---|---|---|---|
| ECC (SECDED) | 12.5% memory | 6.0% for 3+ bit bursts | corrects single-bit only |
| ECC (software) | 90.1% time | — | hardware-free fallback |
| TMR | >200% time and memory | 100% | the only one that also recovers |
| checksum | 18.8% time | 40.3% | stored data only; intermediates unprotected |
| modulo check | 1.5% time | 11.2% | only catches out-of-range values |
| output check / DE-CKKS | <1% time | high | client-side, post-decryption |
| ECC+modulo+checksum | combined | 58.5% for bursts | still 41.5% undetected |

The closest thing to this repo in their paper is §5.4.1: *"all values in the j-th slot must remain
strictly bounded by the modulus q_j. A fault can cause values to exceed their modulus bounds"* —
detection with zero storage overhead. That is the same observation `baselines`-level thinking starts
from, and their 11.2% says exactly why detection-only fails: in-range corruption is invisible to it.
Two things follow for the write-up: (a) the modulo check is the mechanism to differentiate against,
and it is a *baseline*, not prior art; (b) their Observation 4 — *"None of the evaluated mechanisms
provides a satisfactory balance of a high detection rate, low overhead … and server-side
operability"* — is the gap statement to quote. rnsfec's 19–31% for repair should be tabulated next
to TMR's >200% and ECC's 12.5%-but-single-bit.

### Li, Kumar, Zhu, Zheng, Lou, Xin, *ReliaFHE*, ASPLOS '26 — abstract + one quoted body passage; full text NOT read

Read: the complete abstract, the ACM index terms, the passage quoted above from the introduction
(as surfaced in a search excerpt of the camera-ready PDF), and an independent secondhand description
from Mu et al. (arXiv:2607.18720: *"ReliaFHE is designed for ASIC accelerators and is not
open-sourced, we reproduce its algorithmic checksum scheme in OpenFHE"*). The PDF and eReader body
would not fetch from this machine, so **the storage-protection section has not been read** — treat
the following as abstract-level, not a full read.

What it establishes: storage- **and** computation-oriented protection, *"lightweight, checksum-based
schemes to construct efficient codewords"*, aimed at NTT/iNTT, BaseConv and element-wise operations;
>10⁴ reliability improvement at ~1.5% performance or ~1.9% area overhead, with parity storage below
1%. So: checksum/ABFT codewords over kernel operands plus a sub-1% parity scheme for storage —
detection-centric, and a different point on the trade-off curve from repair-at-19%.

Two consequences, both load-bearing:

1. ReliaFHE is the strongest published claim to this territory, and it says RRNS is *incompatible*
   with FHE. rnsfec's entire premise is that this is false for the storage/transfer case. That
   disagreement must be stated explicitly, with the boundary (linear vs non-linear ops) given up
   front — otherwise a reviewer will read the paper as unaware of the one source that considered and
   rejected its construction.
2. The fairness comparison is now concrete: <1% parity with detection vs 19–31% with correction of a
   whole dead tower. Both numbers should appear side by side.

**Action item before any submission:** obtain and read ReliaFHE's storage-protection section. If its
parity scheme is over ciphertext rows in a way that admits correction, the novelty claim narrows
further.

### Caulfield, Raza, Hu, *X-Cipher*, ICICS 2024 (ePrint 2023/120) — read in full

The nearest prior art on protecting *stored* HE data with codes, and it must be cited. Design:
X-Code (MDS array code) over **packed ciphertext columns distributed across chunk servers**;
codewords are computed by homomorphic addition of ciphertexts, so they survive addition; recovery
from up to **two failed chunk servers** via homomorphic rotation and masking, at multiplicative depth
2n²+1. Space results are strong: at n=5, m=7 it stores 180 data cells in 0.93 KB of ciphertext
versus 55.8 KB unencoded.

Why it does not pre-empt this repo, stated in their own words: *"HE ciphertexts are malleable by
design; thus, codewords generated through conventional methods must be updated after any
computation."* They accept that constraint and work inside it (additive codewords only). Differences
that matter:

| | X-Cipher | rnsfec |
|---|---|---|
| granularity | whole ciphertext columns across servers | residue towers inside one ciphertext |
| fault type | erasure (server loss, location known) | errors *and* erasures, location unknown |
| recovery | reconstruct a lost column | repair corrupted words in place |
| overhead | 2/(n−2) parity columns | (h+r)/L ≈ 19% (r=2), 31% (r=4) at L=16 |
| ops preserved | homomorphic addition | add, sub, scalar, permutation (integers) |
| needs | multiple servers, packing tricks | base extension for encode |

The shared idea — redundancy that stays valid through homomorphic evaluation — is **not new**; the
granularity and the error (not erasure) correction inside the library's own RNS basis are what is.

### AR-RRNS *(Future Generation Computer Systems*, 2019) — abstract only

Configurable RRNS redundancy for distributed storage of encrypted data, with error detection and
correction and tunable storage overhead. Precedent that **RRNS-coded storage of encrypted data** is
established, so no novelty can be claimed for the idea in the abstract. It is not FHE: no homomorphic
evaluation, no tower/limb structure, no operation-preservation question. Cite it as the storage-coding
ancestor.

## The claim this evidence supports

Defensible, after the above:

> Cross-tower RRNS redundancy inside a ciphertext's own RNS basis — redundant tower moduli added by
> base extension, giving exact correction of unknown-location whole-tower faults in stored or
> transferred FHE data, with the code preserved across column-linear homomorphic operations and
> re-encoded after the non-linear ones — is not present in the FHE reliability literature we could
> read. The nearest neighbours are X-Cipher (erasure coding of whole ciphertext columns across
> servers, addition only) and the modulo check in Rajagede & Solihin (detection only, 11.2%), and
> ReliaFHE explicitly rules the construction out as incompatible with FHE. The contribution is
> refuting that incompatibility for the storage/transfer case and measuring the cost against
> checksums, ECC and TMR.

Not defensible: "RRNS error correction is new" (Mandelbaum 1972 and the whole RRNS line), "RRNS for
stored encrypted data is new" (AR-RRNS), "coding FHE data so recovery survives homomorphic
evaluation is new" (X-Cipher), or "FHE reliability is unexplored" (ReliaFHE, Rajagede & Solihin).

## Still to read before this becomes a claim in a paper

* ReliaFHE storage-protection section, from the actual PDF (blocked here).
* The memory-fault paper's cited mitigation works that could plausibly code across towers:
  DataSeal (Santriaji et al., 2024, cryptographically fortified ABFT), and their ref [62] for RRNS.
* Demirkiran et al. (RRNS error correction in analog RNS DNN accelerators, arXiv:2306.09481 /
  2309.10759) — RRNS correction at residue granularity, outside FHE but structurally the same move.
* Classical RRNS correction: Mandelbaum 1972; Barsi & Maestrini; Watson & Hastings. Read from
  secondary sources so far.

## Older notes, still accurate

* Mu et al., *An Efficient Fault-Tolerance Scheme for CKKS Computation on CPUs*, arXiv:2607.18720 —
  checksum ABFT for NTT/INVT, EWM, BConv in OpenFHE; ≤1 fault per operator; 100% empirical detection
  of 150k single-bit faults; 6.0–8.4% overhead; recovery by re-execution. Multiple/correlated faults
  per operator are out of their model. Read in full earlier; unaffected by the gate 1 work.
* *On the Vulnerability of FHE Computation to Silent Data Corruption*, arXiv:2603.23253 — read in
  part earlier; evaluates redundancy and checksum baselines, no tower-level coding seen.
* Abdelmonem, Holzbaur, Raddum, Zeh, *Efficient error detection methods for NTTs*, 2025 — snippet only.
* Mazzanti et al. (error sensitivity of privacy-aware computing), arXiv:2506.07957, 2507.20891 —
  snippet only.
* Mankali et al., *GlitchFHE*, USENIX Security 2025 — fault *attacks*, not reliability; snippet only.
* Garner / mixed-radix, Shenoy–Kumaresan base extension, BEHZ RNS-BFV — classical background, from
  memory, not re-verified here.
