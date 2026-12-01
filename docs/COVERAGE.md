# Where this codec applies (and where something else is better)

| Stage / data | Fault type | Best existing protection | This codec |
|---|---|---|---|
| NTT/INTT, EWM, BConv *compute* | transient bit flip in a core | per-operator checksums (ABFT): Mu et al. report 100% empirical detection of 150k single-bit faults at ≈6.8% runtime; re-execute on detect (<1% of runtime) | **Not applicable** (code is destroyed by these ops); exact detect costs ~150× a checksum here |
| ct+ct, ct−ct, ct×small int, slot permutations in a long linear segment | transient fault in one tower's arithmetic | checksums or DMR | **Detects and corrects in place**, code kept alive at ≈1.3× plain-add cost, repaired once at segment end |
| Evaluation / rotation / relin keys at rest (GBs, read-mostly, persistent) | memory soft errors, chip/row failures beyond DRAM ECC; SRAM/HBM w/o ECC | DRAM ECC (single-bit); replication | **Corrects ≤ ⌊r/2⌋ arbitrary-bad towers per column** at (h+r)/L overhead (19% r=2, 31% r=4 for L=16) vs 200% for 3× replication; flagging of more bad towers is guaranteed only up to r − e (r=3: correct 1, always flag 2) |
| Ciphertext / key transfer across GPUs, NICs, storage | DMA chunk corruption, failed device holding some towers | link CRC + retransmit; RAID-style parity (erasure only, not homomorphic) | Tower-granular **errors and erasures**; whole-tower failure recovered without being told which |
| Plaintext-ciphertext product, ct×ct, rescale, key switch | any | checksums + re-execute | Re-encode after the op (cost ≈ a base extension) |

Rule of thumb: if you only need to *detect*, use a checksum (≈100–150× cheaper in this
implementation). Use the codec when you must **repair data you cannot recompute** (stored keys,
transferred ciphertexts, device loss) or want long linear segments protected without decoding.

Integration points (not yet implemented against a real library): ciphertext/key (de)serialization,
host↔device and device↔device transfers, ciphertext caches, accumulate-style kernels.
