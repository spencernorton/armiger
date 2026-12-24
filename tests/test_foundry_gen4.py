"""Verify Armiger Foundry Gen-5 (v5.0.0) manifest completeness and runtime exports."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import armiger
from armiger import artifacts
from armiger._r12_features_base import _episode_keys_from_text
from armiger.foundry import CAT11, FOUNDRY_VERSION, ArmigerFoundryGen4Runtime, RustMmapMidxV3, V4Gen4UltraPipelineAdapter, parse_release_metadata
from armiger.foundry.runtime_gen4 import _as_trained


def test_foundry_v500_version_and_manifest():
    assert armiger.__version__ == "5.1.0"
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
    runtime = ArmigerFoundryGen4Runtime(model_dir, intra_threads=2)
    assert runtime.s_tier0.get_session_options().intra_op_num_threads == 2


@pytest.mark.parametrize(
    "name, is_tv, expected",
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
def test_parse_dash_episode_numbers(name, is_tv, expected):
    p = parse_release_metadata(name, is_tv=is_tv)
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


# Styles the model's own episode reader does not cover: plural, four digits, bracketed range, and "2nd Season" (read as S04).
_BEYOND_MODEL_READER = ("Episodes 21-30", "E1071", "[01-12]", "2nd Season")


@pytest.mark.parametrize(
    "name, season, episode, episode_end",
    [
        ("Example.Show.S01E02.1080p.WEB-DL.x264-GRP.mkv", 1, 2, None),
        ("Example.Show.S01E02E03.720p.HDTV.x264-GRP", 1, 2, 3),
        ("Example.Show.S01E02-E04.720p.HDTV.x264-GRP", 1, 2, 4),
        ("Example.Show.1x05.HDTV.XviD-GRP.avi", 1, 5, None),
        ("Example Show 1x05-1x06 HDTV x264", 1, 5, 6),
        ("Example Show Season 1 Episode 5 720p", 1, 5, None),
        ("Example Show Season 1, Episodes 21-30 720p", 1, 21, 30),
        ("Example Show S03 EP08 720p", 3, 8, None),
        ("Example.Show.E05.1080p.WEB", None, 5, None),
        ("Example.Show.E1071.1080p.WEB", None, 1071, None),
        ("Example Show Ep 12 [720p]", None, 12, None),
        ("Example Show Episode 12 1080p", None, 12, None),
        ("Example.Show.EP01-16.HD1080P.x264", None, 1, 16),
        ("[Group] Example Show - 04 (1920x1080 x265 AAC).mkv", None, 4, None),
        ("[Group] Example Show Season 2 - 10 [1080p].mkv", 2, 10, None),
        ("[Group] Example Show 2nd Season - 04 [1080p].mkv", 2, 4, None),
        ("[Group] Example Show [01-12][1080p]", None, 1, 12),
        ("Example Show Season 2", 2, None, None),
        ("Example.Show.S01.1080p.BluRay.x265-GRP", 1, None, None),
    ],
)
def test_episode_styles_agree_with_the_model_reader(name, season, episode, episode_end):
    p = parse_release_metadata(name)
    assert (p["title"], p.get("season"), p.get("episode"), p.get("episode_end")) == ("Example Show", season, episode, episode_end)
    assert "year" not in p
    if episode and not any(b in name for b in _BEYOND_MODEL_READER):
        key = f"s{season:02d}e{episode:03d}" if season else f"ep{episode:04d}"
        assert key in _episode_keys_from_text(name)


@pytest.mark.parametrize(
    "name, season, episode, episode_end",
    [
        ("Example.Show.S01E1161.Some.Title.1080p.WEB-DL", 1, 1161, None),
        ("Example Show S21E1089-1091 1080p WEB-DL", 21, 1089, 1091),
        ("Example_Show_S02E05-E07_1080p.mkv", 2, 5, 7),
        ("Example Show S02E03v2 VOSTFR 720p WEB x264", 2, 3, None),
        ("Example.Show.S04E03HDTV.mp4", 4, 3, None),
        ("示例节目S09E01-24", 9, 1, 24),
        ("Example Show [S02E01-S02E22][BluRay.720p.x264]", 2, 1, 22),
        ("Example.Show.S06E13.39.Differences.1080p.WEBRip.x264", 6, 13, None),
        ("Example.Show.S14E06.201.HDTV.XviD-GRP", 14, 6, None),
        ("Example.Show.S01E05-2024.1080p", 1, 5, None),
        ("Example_Show_S02_2025_1080p", 2, None, None),
    ],
)
def test_season_and_episode_marker_edges(name, season, episode, episode_end):
    p = parse_release_metadata(name, is_tv=True)
    assert (p.get("season"), p.get("episode"), p.get("episode_end")) == (season, episode, episode_end)


@pytest.mark.parametrize(
    "name, season, episode",
    [
        ("Example Season 2 2008 1080p", 2, None),
        ("Example Episode 4 1977 1080p", None, 4),
        ("Example Show EP 3", None, 3),
    ],
)
def test_numbers_that_need_the_caller_to_say_tv(name, season, episode):
    assert not {"season", "episode"} & parse_release_metadata(name).keys()
    p = parse_release_metadata(name, is_tv=True)
    assert (p.get("season"), p.get("episode")) == (season, episode)


def test_frame_size_is_not_a_year():
    assert "year" not in parse_release_metadata("[Group] Example Show - 04 (1920x1080 AAC).mkv")
    for name in ("Example.Race.2024x83.1080p", "Example.Race.2024x124.1080p", "Example Film 2024 [1920x1080]"):
        assert parse_release_metadata(name)["year"] == 2024


def test_safety_judges_the_full_row_of_a_single_file_torrent():
    """The networks read such a torrent without its file; every part of the safety verdict must still use it."""
    seen = []

    class Runtime:
        gen45_mode = False
        rust = SimpleNamespace(featurize_batch=lambda rows: {"potion_core": np.array([[len(r["files"])] for r in rows], np.float32)})

        def _core_networks(self, rows):
            seen.append(rows)
            category = np.array([0 if r["name"] == "film.mkv" else 9 for r in rows])
            return (None,) * 3 + (np.array([[1.0, 0.0]] * len(rows)),) + (None,) * 3 + (category, None)

        def _run_safety_batch(self, rows, potion_core, is_cws):
            assert potion_core[:, 0].tolist() == [len(r["files"]) for r in rows]
            return [{"is_safety_blocked": r["name"] != "safe.mkv" and not clean} for r, clean in zip(rows, is_cws)]

    raw = [{"name": n, "files": [{"path": n}]} for n in ("film.mkv", "other.mkv", "safe.mkv")] + [{"name": "pack", "files": []}]
    networks_saw = [_as_trained(r) for r in raw]
    verdicts = ArmigerFoundryGen4Runtime._inspect_full_rows(
        Runtime(), raw, networks_saw, np.zeros((4, 1), np.float32), [False, True, False, True], lambda i, category, junk: category == 0 and junk == 0
    )
    assert [v["is_safety_blocked"] for v in verdicts] == [False, True, False, False]
    assert seen == [raw[:2]]
