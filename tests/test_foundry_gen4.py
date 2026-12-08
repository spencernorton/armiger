"""Verify Armiger Foundry Gen-4 (v4.0.0) manifest, runtime, and security/parity invariants."""
from __future__ import annotations

import os
from pathlib import Path
import pytest

import armiger
from armiger import artifacts
from armiger.foundry import CAT11, FOUNDRY_VERSION, V4Gen4UltraPipelineAdapter


def test_foundry_v400_version_and_manifest():
    assert armiger.__version__ == "4.0.0"
    assert FOUNDRY_VERSION == "4.0.0"
    assert len(CAT11) == 11
    assert artifacts.MANIFEST["model_version"] == "4.0.0"
    required_gen4 = {
        "potion_gen4_int8.pidx",
        "armiger_core_tier0_gen4.int8.onnx",
        "armiger_core_tier1_gen4.int8.onnx",
        "armiger_meta_refiner_gen4.onnx",
        "armiger_audio_p_gen4.int8.onnx",
        "armiger_audio_meta_gen4.onnx",
        "slex_core_rc2.npz",
        "slex_audio_px_rc2.npz",
        "policy2_rider_v3.onnx",
        "safety_tier2_v6_local.onnx",
        "gen4_runtime_config.json",
    }
    assert required_gen4.issubset(set(artifacts.MANIFEST["files"]))
    assert required_gen4.issubset(set(artifacts.PRESETS["ultra"]))
    assert required_gen4.issubset(set(artifacts.PRESETS["foundry"]))


def test_foundry_gen4_live_if_rust_core_available():
    lib_env = os.environ.get("ARMIGER_CORE_RS_LIB", "")
    if not lib_env or not Path(lib_env).is_file():
        pytest.skip("ARMIGER_CORE_RS_LIB not compiled in this environment")
    model_dir = artifacts.model_directory()
    if not (model_dir / "potion_gen4_int8.pidx").is_file():
        pytest.skip("Foundry Gen-4 weights not downloaded in model_dir")
    ad = V4Gen4UltraPipelineAdapter(model_dir, enable_mmgl=False)
    try:
        r1 = ad.classify({
            "name": "Tears.of.Steel.2012.1080p.BluRay.x264-OPEN",
            "size": 2400000000,
            "files": [{"path": "Tears.of.Steel.2012.mkv", "size": 2400000000}],
        })
        r2 = ad.classify({
            "name": "Tears.of.Steel.2012.1080p.BluRay.x264-OPEN [French Subtitles]",
            "size": 2400000000,
            "files": [{"path": "Subs/French.srt", "size": 45000}, {"path": "Tears.of.Steel.2012.mkv", "size": 2400000000}],
        })
        trap = ad.classify({
            "name": "Tears.of.Steel.2012.1080p.mkv",
            "size": 2400000000,
            "files": [{"path": "Tears.of.Steel.2012.mkv.exe", "size": 2400000000}],
        })
        assert r1["category"] == "movie"
        assert r1["heads"]["lang"]["probs"] == r2["heads"]["lang"]["probs"]
        assert r1["csam_safety"]["is_safe"] is True
        assert trap["honeypot_trap"]["is_honeypot_trap"] is True
    finally:
        ad.close()


def test_foundry_gen4_via_ultra_pipeline_security_and_parity():
    lib_env = os.environ.get("ARMIGER_CORE_RS_LIB", "")
    if not lib_env or not Path(lib_env).is_file():
        pytest.skip("ARMIGER_CORE_RS_LIB not compiled in this environment")
    model_dir = artifacts.model_directory()
    if not (model_dir / "potion_gen4_int8.pidx").is_file():
        pytest.skip("Foundry Gen-4 weights not downloaded in model_dir")
    from armiger.armiger_ultra_pipeline import ALL_11_HEAD_NAMES, ArmigerUltraPipeline

    pipe = ArmigerUltraPipeline.from_directory(model_dir, variant="foundry", offline=True, opt_in_sharing=False)
    try:
        assert pipe.health_status()["runtime_engine"] == "foundry_gen4_v4.0.0"

        # 1. Empty swarm dict must yield unknown_cold (never dead_known_zero)
        pred = pipe.classify({
            "infohash": "a" * 40,
            "name": "Tears.of.Steel.2012.1080p.mkv [passkey=deadbeefcafebabe12345678]",
            "size": 2400000000,
            "files": [{"path": "Tears.of.Steel.2012.mkv", "size": 2400000000}],
            "swarm": {},
        }, ingest_to_dht_db=True)
        assert pred.category == "movie"
        for h in ALL_11_HEAD_NAMES:
            assert h in pred.heads, f"Missing head: {h}"
        assert pred.swarm_viability["viability_tier"] == "unknown_cold"
        # 2. Passkey must be redacted from sanitized_title
        assert "deadbeefcafebabe12345678" not in pred.sanitized_title
        # 3. ingest_to_dht_db=True must execute (not stay not_requested)
        assert pred.plugin_trace.get("dht_ingest_status") != "not_requested"

        # 4. Signed CSAM tombstone revocation must fail closed in Foundry mode
        revoked_ih = "b" * 40
        from armiger.csam_guard import blind_infohash
        pipe.csam_guard.tombstone_store.blinded_hashes.add(blind_infohash(revoked_ih))
        revoked_pred = pipe.classify({
            "infohash": revoked_ih,
            "name": "Tears.of.Steel.2012.1080p.mkv",
            "size": 2400000000,
            "files": [{"path": "Tears.of.Steel.2012.mkv", "size": 2400000000}],
        })
        assert revoked_pred.csam_safety["is_safe"] is False
        assert revoked_pred.mondrian_gates["passed_all"] is False

        # 5. Disguised executable malware trap must be flagged
        trap = pipe.classify({
            "name": "Tears.of.Steel.2012.1080p.mkv",
            "size": 2400000000,
            "files": [{"path": "Tears.of.Steel.2012.mkv.exe", "size": 2400000000}],
        })
        assert trap.honeypot_trap["is_honeypot_trap"] is True
    finally:
        pipe.close()
