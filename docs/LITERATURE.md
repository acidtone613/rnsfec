# Literature map (what I actually read vs. only saw a snippet of)

READ IN FULL
* Mu, Yu, Hua, Kong, Ye, Hu, Li, Li, Li. *An Efficient Fault-Tolerance Scheme for CKKS Computation on
  CPUs*, arXiv 2607.18720. Checksum ABFT for NTT/INTT, EWM, BConv in OpenFHE; single-bit fault model,
  ≤1 fault per operator invocation; 100% empirical detection of 150,000 non-crashing corrupted cases;
  6.0–8.4% overhead; recovery = re-execute operator/segment (<1% of runtime). Limitation they state:
  multiple/correlated faults per operator are out of model.

SEEN ONLY AS ABSTRACT / SNIPPET — read before claiming anything
* Li, Kumar, Zhu, Zheng, Lou, Xin. *ReliaFHE*, ASPLOS 2026 (accelerator checksum protection).
* Rajagede, Solihin. *Reliability Analysis of FHE Systems Under Memory Faults*, arXiv 2509.20686
  (single and 3-bit-burst faults in 64-bit words; compares "traditional and FHE-specific"
  mitigations — **must check whether cross-tower codes were considered**).
* *On the Vulnerability of FHE Computation to Silent Data Corruption*, arXiv 2603.23253.
* Abdelmonem, Holzbaur, Raddum, Zeh. *Efficient error detection methods for NTTs*, 2025.
* Demirkiran et al., RRNS error correction in analog RNS DNN accelerators, arXiv 2306.09481 / 2309.10759.
* Mazzanti et al. (error sensitivity of privacy-aware computing), arXiv 2506.07957, 2507.20891.
* Mankali et al., *GlitchFHE*, USENIX Security 2025 (fault *attacks*).

CLASSICAL BACKGROUND (from memory, not re-verified here)
* Garner / mixed-radix conversion; Shenoy–Kumaresan base extension with a redundant modulus;
  Bajard–Eynard–Hasan–Zucca (BEHZ) RNS-BFV using redundant moduli to remove overflow;
  Mandelbaum 1972 (RRNS error correction); Goldreich–Ron–Sudan (CRT codes with errors).

STATUS OF THE NOVELTY QUESTION: **unresolved.** No source I read uses cross-tower RRNS redundancy
to *correct* faults in stored or transported FHE data, but I have read only one paper in full.
Treat any novelty claim as a hypothesis until the "snippet-only" items above are read.
