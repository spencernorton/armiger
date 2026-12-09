"""Armiger Foundry (Gen-5, v5.0.0) runtime package."""
from __future__ import annotations

FOUNDRY_VERSION = "5.0.0"

from .schema import (
    CAT11,
    CAT11_SCHEMA_SHA256,
    CAT11_TO_IDX,
    KNOWN_CAT10,
    LABEL_CONTRACT_VERSION,
)
from .memory_guard import MemoryDriftGuard, bucket_len, estimate_rss_drift_mib_per_hour
from .rust_core import ArmigerRustCore
from .midx_mmap_v3 import RustMmapMidxV3
from .release_parser import decode_trust_flags, parse_release_metadata
from .runtime_gen4 import ArmigerFoundryGen4Runtime
from .pipeline_adapter_v4 import Gen4PredictionResult, V4Gen4UltraPipelineAdapter

__all__ = [
    "FOUNDRY_VERSION",
    "CAT11",
    "CAT11_SCHEMA_SHA256",
    "CAT11_TO_IDX",
    "KNOWN_CAT10",
    "LABEL_CONTRACT_VERSION",
    "MemoryDriftGuard",
    "bucket_len",
    "estimate_rss_drift_mib_per_hour",
    "ArmigerRustCore",
    "RustMmapMidxV3",
    "decode_trust_flags",
    "parse_release_metadata",
    "ArmigerFoundryGen4Runtime",
    "Gen4PredictionResult",
    "V4Gen4UltraPipelineAdapter",
]
