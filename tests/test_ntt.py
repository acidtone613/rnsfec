import numpy as np

from rnsfec import make_spec
from rnsfec.ntt import intt, negacyclic_naive, ntt


def test_ntt_roundtrip_and_convolution():
    N = 32
    q = make_spec(N=N, L=2, h=1, r=2).info[0]
    rng = np.random.default_rng(0)
    a, b = (rng.integers(0, q, N, dtype=np.uint64) for _ in range(2))
    assert (intt(ntt(a, q), q) == a).all()
    prod = intt(ntt(a, q) * ntt(b, q) % np.uint64(q), q)
    assert [int(x) for x in prod] == negacyclic_naive(a, b, q)
