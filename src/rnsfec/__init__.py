"""rnsfec — tower-level error correction for RNS polynomial data (research codec)."""

from .codec import CorrectionReport, TowerCodec, Uncorrectable
from .protected import HeadroomExceeded, Protected
from .spec import TowerSpec, make_spec

__all__ = [
    "CorrectionReport",
    "HeadroomExceeded",
    "Protected",
    "TowerCodec",
    "TowerSpec",
    "Uncorrectable",
    "make_spec",
]
