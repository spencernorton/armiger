"""Verify Armiger Foundry Gen-5 (v5.0.0) manifest completeness and runtime exports."""
from __future__ import annotations

import os
from pathlib import Path
import pytest

import armiger
from armiger import artifacts
from armiger.foundry import CAT11, FOUNDRY_VERSION, RustMmapMidxV3, V4Gen4UltraPipelineAdapter, parse_release_metadata


def test_foundry_v500_version_and_manifest():
    assert armiger.__version__ == "5.0.3"
    assert FOUNDRY_VERSION == "5.0.0"
    assert len(CAT11) == 11
    assert artifacts.MANIFEST["model_version"] == "5.0.0"
    assert RustMmapMidxV3 is not None
    parsed = parse_release_metadata("Tears.of.Steel.2012.1080p.BluRay.x264-OPEN")
    assert parsed.get("year") == 2012
    required_gen5 = {
        "potion_gen4_int8.pidx",
        "armiger_core_tier0_gen4.int8.onnx",
        "armiger_core_tier1_gen4.int8.onnx",
        "armiger_meta_refiner_gen4.onnx",
        "armiger_stage25_specialist_gen5.int8.onnx",
        "armiger_audio_p_gen4.int8.onnx",
        "armiger_audio_meta_gen4.onnx",
        "slex_core_rc2.npz",
        "slex_audio_px_v45.npz",
        "anidb_hash_v45.bin",
        "grab_outcome_priors_v5.json",
        "policy2_rider_v3.onnx",
        "safety_tier2_v6_local.onnx",
        "gen4_runtime_config.json",
    }
    assert required_gen5.issubset(set(artifacts.MANIFEST["files"]))
    assert required_gen5.issubset(set(artifacts.PRESETS["ultra"]))
    assert required_gen5.issubset(set(artifacts.PRESETS["foundry"]))


def test_foundry_gen5_live_if_rust_core_available():
    lib_env = os.environ.get("ARMIGER_CORE_RS_LIB", "")
    if not lib_env or not Path(lib_env).is_file():
        pytest.skip("ARMIGER_CORE_RS_LIB not compiled in this environment")
    model_dir = artifacts.model_directory()
    if not (model_dir / "armiger_stage25_specialist_gen5.int8.onnx").is_file():
        pytest.skip("Foundry Gen-5 weights not downloaded in model_dir")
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


@pytest.mark.parametrize(
    "name, is_anime, expected",
    [
        ("[Group] Example-Show - 04 [F79C11D9].mkv", False, ("Example-Show", None, 4, None)),
        ("[Group]_Example_Show_-_07v2_[720p].mkv", False, ("Example Show", None, 7, None)),
        ("[Group] Example Show S2 - 05 (1080p) [ABCDEF12].mkv", False, ("Example Show", 2, 5, None)),
        ("[Group] Example Show (2019) - 05 (1080p).mkv", False, ("Example Show", None, 5, None)),
        ("[Group] Example Show - 0892 ~ 1089 [720p]", False, ("Example Show", None, 892, 1089)),
        ("Example Show - 12 1080p WEB x264", False, ("Example Show", None, 12, None)),
        ("Example Show - 894", True, ("Example Show", None, 894, None)),
        ("Example Show - S01E03 - 24 [1080p].mkv", False, ("Example Show", 1, 3, None)),
    ],
)
def test_parse_dash_episode_numbers(name, is_anime, expected):
    p = parse_release_metadata(name, is_anime=is_anime)
    assert (p["title"], p.get("season"), p.get("episode"), p.get("episode_end")) == expected


@pytest.mark.parametrize(
    "name",
    [
        "Example Artist - 21 [FLAC]",
        "Example Show - 894",
        "Example Artist - 99 Example Songs [1080p].mkv",
        "Example Film - 2049 [1080p].mkv",
        "Example Saga - 01 (2001) [1080p].mkv",
        "[Group] Example Show - 06.5 [1080p].mkv",
        "Example Area 51 [1080p].mkv",
    ],
)
def test_dash_numbers_that_are_not_episodes(name):
    assert "episode" not in parse_release_metadata(name)
