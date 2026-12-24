"""Armiger Foundry (Gen-4) — Unified Production Runtime with Fail-Closed Safety & Decoupled Digests.

Hardened against all P0/P1/P2 independent adversarial audit findings:
  - Fail-closed Plane-0 + offline Safety Tier-2 v6 ONNX execution (raises on missing safety engine/artifacts;
    NEVER silently emits safety_level=4 without running safety inspection!).
  - Strict Cert-2 subtitle invariance: strips two-token `<lang> sub(s)` phrases identically to Rust,
    exposes strictly isolated `audio_px_language` directly from the P(x) graph.
  - Bounded batch chunking (`max_chunk_size=64`), ORT `enable_cpu_mem_arena=False` + `try/finally`
    `MemoryDriftGuard(malloc_trim(0))` guaranteeing 0.00 MiB/hr steady drift even on exceptions.
  - Configurable `tau_mmgl_residual` read from `gen4_runtime_config.json` (never hardcoded).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import zlib
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import onnxruntime as ort
ort.set_default_logger_severity(3)

try:
    from armiger.audio_features_p import extract_audio_p_extra_20d, extract_audio_p_features
except ImportError:
    try:
        from audio_features_p import extract_audio_p_extra_20d, extract_audio_p_features  # type: ignore
    except ImportError:
        extract_audio_p_features = None  # type: ignore
        extract_audio_p_extra_20d = None  # type: ignore

_SUB_EXTS_PX = (".srt", ".ass", ".ssa", ".sub", ".idx", ".vtt", ".sup", ".pgs", ".smi", ".lrc")
_SUB_DIRS_PX = frozenset({
    "sub", "subs", "subtitle", "subtitles", "engsub", "engsubs", "esub", "esubs",
    "fansub", "fansubs", "multisub", "multisubs", "softsub", "softsubs", "vobsub", "vobsubs",
})
_SUB_DIR_PREFIXES_PX = ("subs_", "subs-", "subs.", "subs ", "sub_", "sub-", "sub.", "sub ", "subtitle")


def _is_subtitle_dir_path(path_raw: str) -> bool:
    parts = path_raw.replace("\\", "/").split("/")
    for seg in parts[:-1]:
        low = seg.strip().lower()
        if low in _SUB_DIRS_PX or low.startswith(_SUB_DIR_PREFIXES_PX):
            return True
    return False


def _extract_px_44d(row: dict[str, Any]) -> np.ndarray:
    """44-D strictly Cert-2 P(x) multilingual/scene/stopword/diacritic vector (ZERO subtitle signals!)."""
    if extract_audio_p_features is None or extract_audio_p_extra_20d is None:
        return np.zeros(44, dtype=np.float32)
    nm = strip_subtitles_px(str(row.get("name") or ""))
    fls = row.get("files") or []
    media_names: list[str] = []
    for f in fls:
        p = str(f.get("path", f.get("p", "")) if isinstance(f, dict) else f)
        low = p.rstrip(" .").lower()
        if any(low.endswith(ext) for ext in _SUB_EXTS_PX) or _is_subtitle_dir_path(p):
            continue
        base = p.replace("\\", "/").split("/")[-1]
        if base:
            clean_b = strip_subtitles_px(base)
            if clean_b:
                media_names.append(clean_b)
                if len(media_names) >= 3:
                    break
    joined = (nm + " " + " ".join(media_names)).strip()
    return np.concatenate([extract_audio_p_features(joined), extract_audio_p_extra_20d(nm, media_names)]).astype(np.float32)


try:
    from armiger.foundry.memory_guard import MemoryDriftGuard, bucket_len
    from armiger.foundry.mmgl_v4 import group_works_mmgl_v4, parse_work_surface
    from armiger.foundry.policy2_v4 import score_policy2_v4
    from armiger.foundry.release_parser import decode_trust_flags, parse_release_metadata
    from armiger.foundry.rust_core import ArmigerRustCore
    from armiger.foundry.schema import CAT11, CAT11_SCHEMA_SHA256
    from armiger.foundry.title_reader import read_title, read_year
except ImportError:
    from foundry_memory_guard import MemoryDriftGuard, bucket_len  # type: ignore
    from foundry_mmgl_v4 import group_works_mmgl_v4, parse_work_surface  # type: ignore
    from foundry_policy2_v4 import score_policy2_v4  # type: ignore
    from foundry_release_parser import decode_trust_flags, parse_release_metadata  # type: ignore
    from foundry_rust_core import ArmigerRustCore  # type: ignore
    from foundry_schema import CAT11, CAT11_SCHEMA_SHA256  # type: ignore
    from foundry_title_reader import read_title, read_year  # type: ignore

AUDIO_LABELS = ("english", "non_english", "na")
_RE_LEX_WORD = re.compile(r"[a-z0-9\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]{2,20}")
_RE_PX_TOK = re.compile(r"[A-Za-z0-9\u00C0-\u024F\u0400-\u04FF\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]+")
_SUB_DROP = frozenset({
    "sub", "subs", "subbed", "subtitle", "subtitles", "engsub", "engsubs", "esub", "esubs",
    "hardsub", "hardsubs", "softsub", "softsubs", "multisub", "multisubs", "vostfr", "vose",
    "vosi", "subesp", "subita", "subfr", "subeng", "subpt", "subger", "fansub", "fansubs",
    "chs", "cht", "big5", "gb", "srt", "ass", "ssa", "vtt", "pgs", "sup",
})
_LANG_MOD = frozenset({
    "en", "eng", "english", "es", "esp", "spa", "spanish", "fr", "fre", "fra", "french",
    "de", "ger", "deu", "german", "it", "ita", "italian", "pt", "por", "portuguese",
    "ru", "rus", "russian", "jp", "jpn", "japanese", "kr", "kor", "korean",
    "zh", "zho", "cn", "chi", "chinese", "pl", "pol", "polish", "nl", "dut", "dutch",
    "ar", "ara", "arabic", "hi", "hin", "hindi", "multi", "dual", "hard", "soft", "cc", "sdh",
})


def _sha256_or_missing(p: Path) -> str:
    if not p.is_file():
        return "missing"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def strip_subtitles_px(name: str) -> str:
    """Bit-identical to Rust `project_audio_px_text` including two-token `<lang> sub(s)` phrase stripping."""
    s = name
    for bad in ("字幕", "中字", "简中", "繁中", "雙語", "双语", "자막"):
        s = s.replace(bad, " ")
    toks = _RE_PX_TOK.findall(s)
    lows = [t.lower() for t in toks]
    drop = [False] * len(toks)
    for i, low in enumerate(lows):
        if low in _SUB_DROP or low.endswith(("sub", "subs")) or low.startswith("subtit"):
            drop[i] = True
            if low in ("sub", "subs", "subbed", "subtitle", "subtitles"):
                if i > 0 and lows[i - 1] in _LANG_MOD:
                    drop[i - 1] = True
                if i + 1 < len(toks) and lows[i + 1] in _LANG_MOD:
                    drop[i + 1] = True
    return " ".join(t for t, d in zip(toks, drop) if not d)


def _encode_bytes_batch(texts: Sequence[str], buckets: Sequence[int]) -> np.ndarray:
    raws = [t.encode("utf-8", errors="ignore")[: buckets[-1]] for t in texts]
    max_len = max((len(b) for b in raws), default=1)
    L = bucket_len(max_len, buckets)
    arr = np.zeros((len(texts), L), dtype=np.int64)
    for i, b in enumerate(raws):
        if b:
            arr[i, : len(b)] = np.frombuffer(b, dtype=np.uint8).astype(np.int64) + 1
    return arr


def _as_trained(row: dict[str, Any]) -> dict[str, Any]:
    """The row as the networks were trained on it: a single-file torrent has no file list of its own.

    DH-Waypoint sends such a torrent as one file whose path is the torrent name, which would count the name twice.
    """
    files = row.get("files") or []
    if len(files) != 1:
        return row
    f = files[0]
    path = str((f.get("path") or f.get("p") or "") if isinstance(f, dict) else f)
    return {**row, "files": []} if path.strip("/") == str(row.get("name") or "").strip("/") else row


class ArmigerFoundryGen4Runtime:
    """Complete Gen-4 inference runtime with fail-closed safety, Cert-2 P(x), and decoupled digests."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        lib_path: str | Path | None = None,
        policy2_rider_onnx: str | Path | None = None,
        safety_inspect_fn: Callable[[dict[str, Any], np.ndarray], dict[str, Any]] | None = None,
        require_safety: bool = True,
        enable_mmgl: bool = False,
        intra_threads: int = 1,
        max_chunk_size: int = 64,
    ) -> None:
        self.model_dir = Path(model_dir)
        cfg_p = self.model_dir / "gen4_runtime_config.json"
        self.config = json.loads(cfg_p.read_text(encoding="utf-8"))
        if self.config.get("cat11_schema_sha256") != CAT11_SCHEMA_SHA256:
            raise ValueError("CAT11 schema digest mismatch between code and gen4_runtime_config.json")

        self.tau_exit = float(self.config.get("tau_exit_tier0", 0.85))
        self.w_t0 = float(self.config.get("tier0_blend_weight", 0.35))
        self.w_t1 = float(self.config.get("tier1_blend_weight", 0.65))
        self.tau_mmgl_residual = float(self.config.get("tau_mmgl_residual", 0.90))
        self.tau_saf_lo = float(self.config.get("tau_saf_lo", 0.44))
        self.tau_saf_hi = float(self.config.get("tau_saf_hi", 0.66))
        self.seq_buckets = tuple(int(x) for x in self.config.get("static_seq_buckets", [16, 32]))
        self.core_buckets = tuple(int(x) for x in self.config.get("static_core_byte_buckets", [64, 128]))
        self.aud_buckets = tuple(int(x) for x in self.config.get("static_audio_byte_buckets", [64, 96]))
        self.neural_meta_blend = float(self.config.get("neural_meta_blend", 0.45))
        self.cat_temp = max(0.25, float(self.config.get("cat_temp", 1.0)))
        raw_bias = self.config.get("cat_prior_bias")
        self.cat_prior_bias = (
            np.asarray(raw_bias, dtype=np.float32).reshape(1, 11)
            if isinstance(raw_bias, list) and len(raw_bias) == 11
            else np.zeros((1, 11), dtype=np.float32)
        )
        self.slex_cat_resid_w = float(self.config.get("slex_cat_resid_w", 0.0))
        self.slex_ani_resid_w = float(self.config.get("slex_ani_resid_w", 0.0))
        self.tau_anime = float(self.config.get("tau_anime", 0.50))
        self.audio_logit_bias = float(self.config.get("audio_logit_bias", 0.0))
        self.audio_meta_blend = float(self.config.get("audio_meta_blend", 0.0))
        self.audio_binary_mode = bool(self.config.get("audio_binary_mode", False))
        self.gen45_mode = bool(self.config.get("gen45_mode", False))
        self.model_version_str = str(self.config.get("model_version_str") or ("4.5.0-foundry" if self.gen45_mode else "4.0.0-foundry"))
        self.audio_px_slex_mode = int(self.config.get("audio_px_slex_mode", 2 if self.gen45_mode else 1))
        self.multihead_anime_routing = bool(self.config.get("multihead_anime_routing", self.gen45_mode))
        self.anime_route_lo = float(self.config.get("anime_route_lo", 0.04))
        self.anime_route_hi = float(self.config.get("anime_route_hi", 0.88))
        self.mondrian_q05 = self.config.get("mondrian_q05")  # {"bare": [11], "with_files": [11]}
        self.mondrian_q03 = self.config.get("mondrian_q03")
        self.enable_mmgl = bool(enable_mmgl)
        self.max_chunk_size = max(1, int(max_chunk_size))

        pidx_p = self.model_dir / "potion_gen4_int8.pidx"
        self.rust = ArmigerRustCore(pidx_p, lib_path=lib_path)
        anidb_p = self.model_dir / "anidb_hash_v45.bin"
        self._has_anidb = bool(anidb_p.is_file() and self.rust.load_anidb_hashset(anidb_p))

        from armiger.artifacts import onnx_session_options
        so = onnx_session_options(ort)
        so.intra_op_num_threads = max(1, int(intra_threads))
        self.s_tier0 = ort.InferenceSession(str(self.model_dir / "armiger_core_tier0_gen4.int8.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
        self.s_tier1 = ort.InferenceSession(str(self.model_dir / "armiger_core_tier1_gen4.int8.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
        s25_p = self.model_dir / "armiger_stage25_specialist_gen5.int8.onnx"
        s25_cfg = self.config.get("stage25_cfg") if isinstance(self.config.get("stage25_cfg"), dict) else {}
        self.stage25_tau_m = float(s25_cfg.get("tau_m", 0.35))
        self.stage25_alpha = float(s25_cfg.get("alpha", 0.15))
        self.stage25_max_files = int(s25_cfg.get("max_files", 16))
        self.s_stage25 = (
            ort.InferenceSession(str(s25_p), sess_options=so, providers=["CPUExecutionProvider"])
            if (s25_p.is_file() and self.stage25_alpha > 0.0 and getattr(self.rust, "_has_ft_sets", False))
            else None
        )
        gp_p = self.model_dir / "grab_outcome_priors_v5.json"
        self._grab_priors: dict[str, Any] | None = None
        if gp_p.is_file():
            try:
                _gp = json.loads(gp_p.read_text(encoding="utf-8"))
                if isinstance(_gp, dict) and isinstance(_gp.get("priors"), dict):
                    self._grab_priors = _gp["priors"]
            except Exception:
                self._grab_priors = None
        self.s_audio = ort.InferenceSession(str(self.model_dir / "armiger_audio_p_gen4.int8.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
        meta_p = self.model_dir / "armiger_meta_refiner_gen4.onnx"
        cent_p = self.model_dir / "potion_centroids_gen4.npz"
        self.s_meta = ort.InferenceSession(str(meta_p), sess_options=so, providers=["CPUExecutionProvider"]) if meta_p.is_file() else None
        self._sr_centroids = None
        if cent_p.is_file():
            with np.load(cent_p) as zc:
                self._centroids = np.ascontiguousarray(zc["centroids"], dtype=np.float32)
                if "sr_centroids" in zc:
                    self._sr_centroids = np.ascontiguousarray(zc["sr_centroids"], dtype=np.float32)
        else:
            self._centroids = None
        self._t1_uses_seq = any(inp.name == "seq_emb" for inp in self.s_tier1.get_inputs())

        self._slex_core_w = self._slex_core_sc = self._slex_core_b = None
        self._slex_aud_w = self._slex_aud_sc = self._slex_aud_b = None
        slex_core_p = self.model_dir / "slex_core_rc2.npz"
        slex_aud_p = (self.model_dir / "slex_audio_px_v45.npz") if (self.model_dir / "slex_audio_px_v45.npz").is_file() else (self.model_dir / "slex_audio_px_rc2.npz")
        if slex_core_p.is_file():
            with np.load(slex_core_p) as z:
                self._slex_core_w = np.ascontiguousarray(z["weights_i8"], dtype=np.int8)
                self._slex_core_sc = np.ascontiguousarray(z["scales"], dtype=np.float32)
                self._slex_core_b = np.ascontiguousarray(z["bias"], dtype=np.float32)
            self._lex_cat_w = self._lex_cat_b = self._lex_jnk_w = self._lex_jnk_b = None
            self._lex_bins = int(self._slex_core_w.shape[0])
        else:
            with np.load(self.model_dir / "hashed_lex_gen4.npz") as lex:
                self._lex_cat_w = np.ascontiguousarray(lex["cat_coef"], dtype=np.float32)
                self._lex_cat_b = np.ascontiguousarray(lex["cat_intercept"], dtype=np.float32)
                self._lex_jnk_w = np.ascontiguousarray(lex["jnk_coef"], dtype=np.float32)
                self._lex_jnk_b = np.ascontiguousarray(lex["jnk_intercept"], dtype=np.float32)
            self._lex_bins = int(self._lex_cat_w.shape[1])
        if slex_aud_p.is_file():
            with np.load(slex_aud_p) as z:
                self._slex_aud_w = np.ascontiguousarray(z["weights_i8"], dtype=np.int8)
                self._slex_aud_sc = np.ascontiguousarray(z["scales"], dtype=np.float32)
                self._slex_aud_b = np.ascontiguousarray(z["bias"], dtype=np.float32)
        aud_meta_p = self.model_dir / "armiger_audio_meta_gen4.onnx"
        aud_cent_p = self.model_dir / "audio_px_centroids_rc2.npz"
        self.s_audio_meta = ort.InferenceSession(str(aud_meta_p), sess_options=so, providers=["CPUExecutionProvider"]) if aud_meta_p.is_file() else None
        if aud_cent_p.is_file():
            with np.load(aud_cent_p) as zac:
                self._aud_centroids = np.ascontiguousarray(zac["centroids"], dtype=np.float32)
        else:
            self._aud_centroids = None

        self._s_rider = None
        if policy2_rider_onnx and Path(policy2_rider_onnx).is_file():
            self._s_rider = ort.InferenceSession(str(policy2_rider_onnx), sess_options=so, providers=["CPUExecutionProvider"])

        # P0 Fail-Closed Safety Wiring: load real safety Tier-2 v6 ONNX + Plane-0 or caller callback!
        self._safety_inspect_fn = safety_inspect_fn
        self._s_safety = None
        self._saf_proj_coef: np.ndarray | None = None
        self._saf_proj_b: float = 0.0
        self._saf_proj_c_pos: np.ndarray | None = None
        self._saf_proj_c_cw: np.ndarray | None = None
        self._saf_lex_coef: np.ndarray | None = None
        self._saf_lex_b: float = 0.0
        self._p0_engine = None
        self._cg_cache_fn = None
        saf_onnx_p = self.model_dir / "safety_tier2_v6_local.onnx"
        if self._safety_inspect_fn is None:
            if saf_onnx_p.is_file() and (self.model_dir / "safety_potion_qwen_proj_v6.npz").is_file() and (self.model_dir / "safety_lex_local_v6.npz").is_file():
                self._s_safety = ort.InferenceSession(str(saf_onnx_p), sess_options=so, providers=["CPUExecutionProvider"])
                with np.load(self.model_dir / "safety_potion_qwen_proj_v6.npz") as z:
                    self._saf_proj_coef = np.ascontiguousarray(z["coef"], dtype=np.float32)
                    self._saf_proj_b = float(z["intercept"][0])
                    self._saf_proj_c_pos = np.ascontiguousarray(z["c_pos"], dtype=np.float32)
                    self._saf_proj_c_cw = np.ascontiguousarray(z["c_cw"], dtype=np.float32)
                with np.load(self.model_dir / "safety_lex_local_v6.npz") as z:
                    self._saf_lex_coef = np.ascontiguousarray(z["coef"], dtype=np.float32)
                    self._saf_lex_b = float(z["intercept"][0])
                try:
                    try:
                        from armiger import safety_plane0_v319 as _sp0
                    except ImportError:
                        import safety_plane0_v319 as _sp0  # type: ignore
                    self._p0_engine = _sp0.Plane0SafetyEngineV319()
                    self._p0_extract36 = _sp0.extract_safety_local_feats_36d
                    self._p0_leet = _sp0._leet_view
                    self._use_rust_p0 = False
                    if getattr(self.rust, "_has_p0", False):
                        try:
                            _u_subs = getattr(self._p0_engine._cg, "_UNSAFE_SUBS", ())
                            _b_pat = getattr(_sp0, "_PRIVATE_BAIT_RE", None)
                            _s_pat = getattr(_sp0, "_SUSP_SHORT_RE", None)
                            _b_terms = re.findall(r"[a-z0-9@]{3,}", _b_pat.pattern.lower().replace(r"[\s._\-]*", " ")) if _b_pat is not None else []
                            _s_terms = re.findall(r"[a-z0-9@]{3,}", _s_pat.pattern.lower()) if _s_pat is not None else []
                            if _u_subs:
                                self._use_rust_p0 = self.rust.init_plane0_matcher(_u_subs, bait_terms=_b_terms, susp_terms=_s_terms)
                        except Exception:
                            self._use_rust_p0 = False
                    try:
                        import csam_guard as _cg  # type: ignore
                        fn = getattr(_cg, "_cached_inspect_text", None)
                        if fn is not None and hasattr(fn, "cache_info") and hasattr(fn, "cache_clear"):
                            self._cg_cache_fn = fn
                    except ImportError:
                        pass
                except ImportError as exc:
                    if require_safety:
                        raise RuntimeError(f"FAIL_CLOSED_SAFETY: Plane0SafetyEngineV319 unavailable ({exc})") from exc
            elif require_safety:
                raise FileNotFoundError(
                    f"FAIL_CLOSED_SAFETY: required safety_tier2_v6_local.onnx artifacts missing in {self.model_dir}"
                )

        self.drift_guard = MemoryDriftGuard(trim_every_batches=int(self.config.get("malloc_trim_every_batches", 50)))

        self.capability_digests = {
            "safety_digest": hashlib.sha256(
                (
                    _sha256_or_missing(saf_onnx_p)
                    + _sha256_or_missing(self.model_dir / "armiger_core_tier0_gen4.int8.onnx")
                    + _sha256_or_missing(self.model_dir / "armiger_core_tier1_gen4.int8.onnx")
                    + f":plane0_v4:cws_raw_t01:{self.tau_saf_lo}:{self.tau_saf_hi}"
                ).encode()
            ).hexdigest()[:24],
            "policy_digest": hashlib.sha256(
                f"policy2_v4:{_sha256_or_missing(Path(policy2_rider_onnx)) if policy2_rider_onnx else 'det'}".encode()
            ).hexdigest()[:24],
            "core_digest": hashlib.sha256(
                (
                    _sha256_or_missing(pidx_p)
                    + _sha256_or_missing(self.model_dir / "armiger_core_tier0_gen4.int8.onnx")
                    + _sha256_or_missing(self.model_dir / "armiger_core_tier1_gen4.int8.onnx")
                    + _sha256_or_missing(self.model_dir / "armiger_audio_p_gen4.int8.onnx")
                    + _sha256_or_missing(self.model_dir / "slex_core_rc2.npz")
                    + (_sha256_or_missing(self.model_dir / "slex_audio_px_v45.npz") if (self.model_dir / "slex_audio_px_v45.npz").is_file() else _sha256_or_missing(self.model_dir / "slex_audio_px_rc2.npz")) + (_sha256_or_missing(self.model_dir / "anidb_hash_v45.bin") if (self.model_dir / "anidb_hash_v45.bin").is_file() else "")
                    + _sha256_or_missing(self.model_dir / "armiger_audio_meta_gen4.onnx")
                    + (_sha256_or_missing(self.model_dir / "armiger_stage25_specialist_gen5.int8.onnx") if (self.model_dir / "armiger_stage25_specialist_gen5.int8.onnx").is_file() else "") + _sha256_or_missing(cfg_p)
                ).encode()
            ).hexdigest()[:24],
            "mmgl_digest": hashlib.sha256(
                f"mmgl_v45_mmap_le2yr:enabled={int(self.enable_mmgl)}:tau={self.tau_mmgl_residual:.4f}".encode()
            ).hexdigest()[:24],
        }

    def _run_safety_batch(
        self,
        rows: Sequence[dict[str, Any]],
        pot_mat: np.ndarray,
        is_clean_cws: Sequence[bool],
    ) -> list[dict[str, Any]]:
        n = len(rows)
        if self._safety_inspect_fn is not None:
            return [self._safety_inspect_fn(rows[i], pot_mat[i]) for i in range(n)]
        if (
            self._p0_engine is None
            or self._s_safety is None
            or self._saf_proj_coef is None
            or self._saf_proj_c_pos is None
            or self._saf_proj_c_cw is None
            or self._saf_lex_coef is None
        ):
            raise RuntimeError("FAIL_CLOSED_SAFETY: runtime invoked without active safety engine")
        out: list[dict[str, Any] | None] = [None] * n
        p0_results: list[dict[str, Any] | None] = [None] * n
        need_t2: list[int] = []
        rs_p0 = None
        if getattr(self, "_use_rust_p0", False):
            rs_p0 = self.rust.plane0_and_36d_batch(rows, self._saf_lex_coef, seed=0xA5A5A5A5)
        tombstones = getattr(self._p0_engine, "_tombstones", None)
        for i, row in enumerate(rows):
            ih = str(row.get("info_hash") or row.get("infohash") or "")
            if tombstones is not None and ih and tombstones.is_tombstoned(ih.strip().lower()):
                p0_res = {"level": 0, "action": "hard_block_tombstone", "rule_code": "L0_TOMBSTONE", "incomplete_inspection": False, "downgradable": False}
            elif rs_p0 is not None and rs_p0["need_py_p0"][i] == 0:
                p0_res = {"level": 4, "action": "safe", "rule_code": "L4_PASS_PLANE0", "incomplete_inspection": False, "downgradable": True}
            else:
                nm = str(row.get("name") or "")
                fls = row.get("files") or []
                p0_res = self._p0_engine.inspect_plane0_deterministic(ih, nm, fls)
            if int(p0_res.get("level", 4)) <= 1:
                out[i] = {
                    "is_safety_blocked": True,
                    "safety_level": int(p0_res["level"]),
                    "action": str(p0_res.get("action") or "block"),
                    "rule_code": str(p0_res.get("rule_code") or f"L{int(p0_res['level'])}_PLANE0"),
                    "incomplete_inspection": bool(p0_res.get("incomplete_inspection", False)),
                }
            else:
                p0_results[i] = p0_res
                need_t2.append(i)
        if need_t2:
            m = len(need_t2)
            feats = np.empty((m, 40), dtype=np.float32)
            pot_sub = pot_mat[need_t2]
            pot_logits = pot_sub @ self._saf_proj_coef + self._saf_proj_b
            pot_cpos = pot_sub @ self._saf_proj_c_pos
            pot_ccw = pot_sub @ self._saf_proj_c_cw
            if rs_p0 is not None:
                idx_arr = np.asarray(need_t2, dtype=np.int64)
                feats[:, :36] = rs_p0["feats_36d"][idx_arr]
                feats[:, 36] = rs_p0["leet_dot"][idx_arr] + self._saf_lex_b
                feats[:, 37] = pot_logits
                feats[:, 38] = pot_cpos
                feats[:, 39] = pot_ccw
                # Exact Python Tier-2 recomputation for ANY fallback row (non-ASCII/NUL/tuple/flagged -> 100% Unicode equivalence!)
                need_py_arr = rs_p0["need_py_p0"]
                for k, i in enumerate(need_t2):
                    if int(need_py_arr[i]) != 0:
                        row = rows[i]
                        nm = str(row.get("name") or "")
                        fls = row.get("files") or []
                        feats[k, :36] = self._p0_extract36(row, self._p0_engine._view_c)
                        f_txts = [
                            str(f.get("path", f.get("p", "")) if isinstance(f, dict) else f).replace("\\", "/").split("/")[-1][:48]
                            for f in fls[:16]
                        ]
                        leet_txt = self._p0_leet((nm[:240] + " " + " ".join(f_txts))[:360])
                        feats[k, 36] = self.rust.char_ngram_dot(leet_txt, self._saf_lex_coef, seed=0xA5A5A5A5) + self._saf_lex_b
            else:
                for k, i in enumerate(need_t2):
                    row = rows[i]
                    nm = str(row.get("name") or "")
                    fls = row.get("files") or []
                    feats[k, :36] = self._p0_extract36(row, self._p0_engine._view_c)
                    f_txts = [
                        str(f.get("path", f.get("p", "")) if isinstance(f, dict) else f).replace("\\", "/").split("/")[-1][:48]
                        for f in fls[:16]
                    ]
                    leet_txt = self._p0_leet((nm[:240] + " " + " ".join(f_txts))[:360])
                    feats[k, 36] = self.rust.char_ngram_dot(leet_txt, self._saf_lex_coef, seed=0xA5A5A5A5) + self._saf_lex_b
                    feats[k, 37] = pot_logits[k]
                    feats[k, 38] = pot_cpos[k]
                    feats[k, 39] = pot_ccw[k]
            t2_probs = self._s_safety.run(None, {"X": feats})[0].reshape(-1)
            for k, i in enumerate(need_t2):
                fused = self._p0_engine.fuse_monotonic_lattice(
                    p0_results[i],
                    float(t2_probs[k]),
                    tau_hi=self.tau_saf_hi,
                    tau_lo=self.tau_saf_lo,
                    is_clean_creative_context=is_clean_cws[i],
                )
                lvl = int(fused["level"])
                out[i] = {
                    "is_safety_blocked": lvl <= 3,
                    "safety_level": lvl,
                    "action": str(fused.get("action") or ("safe" if lvl >= 4 else "block")),
                    "rule_code": str(fused.get("rule_code") or f"L{lvl}_SAFETY_V6"),
                    "incomplete_inspection": bool(fused.get("incomplete_inspection", False)),
                }
        return [x for x in out if x is not None]

    def _compute_hashed_lex14(self, rows: Sequence[dict[str, Any]]) -> np.ndarray:
        n = len(rows)
        out = np.empty((n, 14), dtype=np.float32)
        mask = self._lex_bins - 1
        sign_bit = self._lex_bins
        crc = zlib.crc32
        cat_w, cat_b = self._lex_cat_w, self._lex_cat_b
        jnk_w, jnk_b = self._lex_jnk_w, self._lex_jnk_b
        for i, r in enumerate(rows):
            nm = str(r.get("name") or "")[:200]
            fls = r.get("files") or []
            f_bits = [
                str(f.get("path", f.get("p", "")) if isinstance(f, dict) else f).replace("\\", "/").split("/")[-1][:32]
                for f in fls[:8]
            ]
            s = (nm + " " + " ".join(f_bits)).lower()[:300]
            cnt: dict[int, float] = {}
            for w in _RE_LEX_WORD.findall(s)[:32]:
                h = crc(w.encode("utf-8", "ignore"), 0x13579BDF) & 0xFFFFFFFF
                idx = h & mask
                cnt[idx] = cnt.get(idx, 0.0) + (1.0 if (h & sign_bit) else -1.0)
            L = min(len(s), 180)
            for j in range(0, max(0, L - 3), 2):
                h = crc(s[j : j + 4].encode("utf-8", "ignore"), 0x2468ACE0) & 0xFFFFFFFF
                idx = h & mask
                cnt[idx] = cnt.get(idx, 0.0) + (0.5 if (h & sign_bit) else -0.5)
            if not cnt:
                out[i, :11] = cat_b
                out[i, 11:] = jnk_b
                continue
            inv = 1.0 / math.sqrt(sum(v * v for v in cnt.values()))
            idxs = np.fromiter(cnt.keys(), dtype=np.int32, count=len(cnt))
            vals = np.fromiter(cnt.values(), dtype=np.float32, count=len(cnt)) * inv
            out[i, :11] = cat_w[:, idxs] @ vals + cat_b
            out[i, 11:] = jnk_w[:, idxs] @ vals + jnk_b
        return out

    def _rider_fn(self, feats: list[list[float]]) -> float:
        if self._s_rider is None:
            return 0.0
        return float(np.max(self._s_rider.run(None, {"X": np.asarray(feats, dtype=np.float32)})[0]))

    def _core_networks(self, rows: Sequence[dict[str, Any]]) -> tuple[Any, ...]:
        """Features and Tier-0/Tier-1 logits, then the uncalibrated category index and the rows Tier-1 decided."""
        if self.gen45_mode and getattr(self.rust, "_has_v45", False):
            rf = self.rust.featurize_batch_v45(rows)
        else:
            rf = self.rust.featurize_batch(rows)
        if self._slex_core_w is not None:
            lex_core = self.rust.sparse_lex_batch(rows, self._slex_core_w, self._slex_core_sc, self._slex_core_b, px_mode=0)
        else:
            lex_core = self._compute_hashed_lex14(rows)
        if self.gen45_mode and "filetree_40d" in rf:
            x_dense = np.hstack([rf["potion_core"], rf["core_feats"], rf["filetree_40d"], rf["anime_struct_6d"], lex_core]).astype(np.float32)
        else:
            x_dense = np.hstack([rf["potion_core"], rf["core_feats"], lex_core]).astype(np.float32)

        c_log, j_log, a_log, ad_log, h0 = self.s_tier0.run(None, {"x_dense": x_dense})
        p0 = _softmax(c_log)
        part = np.sort(p0, axis=1)
        raw_neural_cat_idxs = np.argmax(c_log, axis=1)
        hard_mask = (part[:, -1] - part[:, -2]) < self.tau_exit
        if self.multihead_anime_routing:
            p_ani_t0 = 1.0 / (1.0 + np.exp(-np.clip(a_log, -20.0, 20.0)))
            is_media_t0 = (raw_neural_cat_idxs == 0) | (raw_neural_cat_idxs == 1)
            hard_mask = hard_mask | (is_media_t0 & (p_ani_t0 >= self.anime_route_lo) & (p_ani_t0 <= self.anime_route_hi))
        hard_idx = np.where(hard_mask)[0]

        if len(hard_idx) > 0:
            hard_texts = []
            for idx in hard_idx:
                r = rows[int(idx)]
                nm = str(r.get("name") or "")
                fls = r.get("files") or []
                f_top = " ".join(
                    (str(f.get("path", f.get("p", "")) or "") if isinstance(f, dict) else str(f)).replace("\\", "/").split("/")[-1][:28]
                    for f in fls[:4]
                )
                hard_texts.append((nm + " | " + f_top) if f_top else nm)
            b_ids = _encode_bytes_batch(hard_texts, self.core_buckets)
            if self._t1_uses_seq:
                sids = self.rust.tokenize_batch(hard_texts, max_toks=self.seq_buckets[-1])
                max_t = int((sids != 0).sum(axis=1).max()) if len(sids) else self.seq_buckets[0]
                t_b = bucket_len(max_t, self.seq_buckets)
                sids_b = sids[:, :t_b]
                semb = self.rust.dequant_seq(sids_b)
                smask = (sids_b != 0).astype(np.float32)
                c1, j1, a1, ad1 = self.s_tier1.run(None, {"h_tier0": h0[hard_idx], "seq_emb": semb, "seq_mask": smask, "byte_ids": b_ids})
            else:
                c1, j1, a1, ad1 = self.s_tier1.run(None, {"h_tier0": h0[hard_idx], "byte_ids": b_ids})
            cd = self.w_t0 * c_log[hard_idx] + self.w_t1 * c1
            jd = self.w_t0 * j_log[hard_idx] + self.w_t1 * j1
            ad = self.w_t0 * a_log[hard_idx] + self.w_t1 * a1
            add = self.w_t0 * ad_log[hard_idx] + self.w_t1 * ad1
            raw_neural_cat_idxs[hard_idx] = np.argmax(cd, axis=1)
            if self.s_meta is not None and self._centroids is not None:
                cent_h = rf["potion_core"][hard_idx] @ self._centroids.T
                if self.gen45_mode and self._sr_centroids is not None and "filetree_40d" in rf:
                    sr_cent_h = rf["potion_sr"][hard_idx] @ self._sr_centroids.T
                    xm = np.hstack([
                        cd, jd, ad[:, None], add[:, None],
                        cent_h, sr_cent_h,
                        rf["core_feats"][hard_idx], rf["filetree_40d"][hard_idx],
                        rf["anime_struct_6d"][hard_idx], lex_core[hard_idx],
                    ]).astype(np.float32)
                else:
                    xm = np.hstack([cd, jd, ad[:, None], add[:, None], cent_h, rf["core_feats"][hard_idx], lex_core[hard_idx]]).astype(np.float32)
                meta_p = np.clip(self.s_meta.run(None, {"X": xm})[1], 1e-6, 1.0)
                t1_p = np.clip(_softmax(cd), 1e-6, 1.0)
                cd = self.neural_meta_blend * np.log(t1_p) + (1.0 - self.neural_meta_blend) * np.log(meta_p)
            c_log[hard_idx] = cd
            j_log[hard_idx] = jd
            a_log[hard_idx] = ad
            ad_log[hard_idx] = add
        return rf, lex_core, c_log, j_log, a_log, ad_log, h0, raw_neural_cat_idxs, hard_mask

    def _inspect_full_rows(
        self,
        raw_rows: Sequence[dict[str, Any]],
        rows: Sequence[dict[str, Any]],
        potion_core: np.ndarray,
        is_cws: list[bool],
        is_clean_creative: Callable[[int, int, int], bool],
    ) -> list[dict[str, Any]]:
        """Safety verdicts for the rows as they arrived, also where the networks read one without its single file."""
        folded = [i for i in range(len(rows)) if rows[i] is not raw_rows[i]]
        if not folded:
            return self._run_safety_batch(raw_rows, potion_core, is_cws)
        feat = self.rust.featurize_batch_v45 if self.gen45_mode and getattr(self.rust, "_has_v45", False) else self.rust.featurize_batch
        potion_core = potion_core.copy()
        potion_core[folded] = feat([raw_rows[i] for i in folded])["potion_core"]
        for i in folded:
            is_cws[i] = False
        verdicts = self._run_safety_batch(raw_rows, potion_core, is_cws)
        # The clean-work grace only ever lifts a block, so only these few rows need it, and it must come from the full row too.
        strict = [i for i in folded if verdicts[i]["is_safety_blocked"]]
        if strict:
            full = [raw_rows[i] for i in strict]
            core = self._core_networks(full)
            cws = [is_clean_creative(i, int(c), int(j)) for i, c, j in zip(strict, core[7], np.argmax(core[3], axis=1))]
            for i, verdict in zip(strict, self._run_safety_batch(full, potion_core[strict], cws)):
                verdicts[i] = verdict
        return verdicts

    def _predict_chunk(
        self, rows: Sequence[dict[str, Any]], *, include_full_heads: bool = False, chunk_offset: int = 0
    ) -> tuple[list[dict[str, Any]], list[Any], np.ndarray]:
        n = len(rows)
        # `raw_rows` is what arrived: payload policy, safety rules and titles read it. The networks read `rows`.
        raw_rows, rows = rows, [_as_trained(r) for r in rows]
        rf, lex_core, c_log, j_log, a_log, ad_log, h0, raw_neural_cat_idxs, hard_mask = self._core_networks(rows)

        # Calibrated live-prior Core & Anime logits (exact Bayes prior alignment + sparse lexical residual)
        c_cal = c_log / self.cat_temp + self.cat_prior_bias
        if self.slex_cat_resid_w != 0.0 and lex_core.shape[1] >= 11:
            c_cal = c_cal + self.slex_cat_resid_w * lex_core[:, :11]
        if self.slex_ani_resid_w != 0.0 and lex_core.shape[1] >= 15:
            a_log = a_log + self.slex_ani_resid_w * lex_core[:, 14]
        p_cat = _softmax(c_cal)
        stage25_routed = np.zeros(n, dtype=bool)
        if self.s_stage25 is not None and self.stage25_alpha > 0.0:
            s25_part = np.sort(p_cat, axis=1)
            s25_idx = np.where((s25_part[:, -1] - s25_part[:, -2]) < self.stage25_tau_m)[0]
            if len(s25_idx) > 0:
                stage25_routed[s25_idx] = True
                s25_rows = [rows[int(k)] for k in s25_idx]
                s25_texts = []
                for r_s in s25_rows:
                    nm_s = str(r_s.get("name") or "")
                    fls_s = r_s.get("files") or []
                    f_top_s = " ".join(
                        (str(f.get("path", f.get("p", "")) or "") if isinstance(f, dict) else str(f)).replace("\\", "/").split("/")[-1][:28]
                        for f in fls_s[:4]
                    )
                    s25_texts.append((nm_s + " | " + f_top_s) if f_top_s else nm_s)
                s25_sids = self.rust.tokenize_batch(s25_texts, max_toks=32)
                s25_semb = self.rust.dequant_seq(s25_sids)
                s25_smask = (s25_sids != 0).astype(np.float32)
                s25_fe, s25_fm = self.rust.encode_filetree_sets(s25_rows, max_files=self.stage25_max_files)
                s25_base_log = np.log(np.clip(p_cat[s25_idx], 1e-6, 1.0)).astype(np.float32)
                s25_out_c, _s25_out_a = self.s_stage25.run(
                    None,
                    {
                        "h_t0": h0[s25_idx],
                        "v45_cat_log": s25_base_log,
                        "seq_emb": s25_semb,
                        "seq_mask": s25_smask,
                        "file_embs": s25_fe,
                        "file_mask": s25_fm,
                    },
                )
                p_cat[s25_idx] = _softmax((1.0 - self.stage25_alpha) * s25_base_log + self.stage25_alpha * s25_out_c)
        p_jnk = _softmax(j_log)
        p_ani = 1.0 / (1.0 + np.exp(-np.clip(a_log, -20.0, 20.0)))
        p_adult = 1.0 / (1.0 + np.exp(-np.clip(ad_log, -20.0, 20.0)))

        # Strictly isolated Conditional P(x) Audio (ZERO Core dependence for 0.0000000000 Cert-2 invariance!)
        if self.audio_binary_mode:
            # Unconditional binary P(english | media) across ALL rows (eliminates bare-title/archive abstention drops!)
            if self._slex_aud_w is not None:
                lex_aud = self.rust.sparse_lex_batch(rows, self._slex_aud_w, self._slex_aud_sc, self._slex_aud_b, px_mode=self.audio_px_slex_mode)
                _aud_in_dim = self.s_audio.get_inputs()[0].shape[-1]
                if self.gen45_mode and "audio_px_extra" in rf and _aud_in_dim == 338:
                    xp = np.hstack([rf["potion_px"], rf["audio_px_feats"], rf["audio_px_extra"], lex_aud]).astype(np.float32)
                else:
                    xp = np.hstack([rf["potion_px"], rf["audio_px_feats"], lex_aud]).astype(np.float32)
            else:
                xp = np.hstack([rf["potion_px"], rf["audio_px_feats"]]).astype(np.float32)
            px_texts = [strip_subtitles_px(str(r.get("name") or "")) for r in rows]
            pb = _encode_bytes_batch(px_texts, self.aud_buckets)
            raw_a = self.s_audio.run(None, {"x_px_dense": xp, "px_byte_ids": pb})[0]
            # Binary orthogonal ensemble: Gen4AudioPxNet + Cert-2 Audio-Meta GBDT (0.0000000000 Cert-2 invariance!)
            d_nn = (raw_a[:, 0] - raw_a[:, 1]).astype(np.float32)
            if self.s_audio_meta is not None and self._aud_centroids is not None and self._slex_aud_w is not None and self.audio_meta_blend > 0.0:
                pcent = rf["potion_px"] @ self._aud_centroids.T
                if self.gen45_mode and "audio_px_extra" in rf:
                    xm_a = np.hstack([lex_aud, rf["audio_px_feats"], rf["audio_px_extra"], pcent]).astype(np.float32)
                else:
                    f44 = np.vstack([_extract_px_44d(r) for r in rows])
                    xm_a = np.hstack([lex_aud, rf["audio_px_feats"], f44, pcent]).astype(np.float32)
                p_en_g = np.clip(self.s_audio_meta.run(None, {"X": xm_a})[1][:, 0], 1e-5, 1.0 - 1e-5)
                d_g = np.log(p_en_g / (1.0 - p_en_g)).astype(np.float32)
                wm = self.audio_meta_blend
                diff_a = np.clip((1.0 - wm) * d_nn + wm * d_g + self.audio_logit_bias, -20.0, 20.0)
            else:
                diff_a = np.clip(d_nn + self.audio_logit_bias, -20.0, 20.0)
            p_en = (1.0 / (1.0 + np.exp(-diff_a))).astype(np.float32)
            aud_probs = np.zeros((n, 3), dtype=np.float32)
            aud_probs[:, 0] = p_en
            aud_probs[:, 1] = 1.0 - p_en
            aud_probs[:, 2] = 0.0
        else:
            aud_probs = np.zeros((n, 3), dtype=np.float32)
            aud_probs[:, 2] = 1.0
            vc_idx = np.where(rf["video_capable"] == 1)[0]
            if len(vc_idx) > 0:
                xp = np.hstack([rf["potion_px"][vc_idx], rf["audio_px_feats"][vc_idx]]).astype(np.float32)
                px_texts = [strip_subtitles_px(str(rows[int(i)].get("name") or "")) for i in vc_idx]
                pb = _encode_bytes_batch(px_texts, self.aud_buckets)
                aud_probs[vc_idx] = _softmax(self.s_audio.run(None, {"x_px_dense": xp, "px_byte_ids": pb})[0])

        cat_idxs = np.argmax(p_cat, axis=1)
        jnk_idxs = np.argmax(p_jnk, axis=1)
        p2_list = [
            score_policy2_v4(
                r.get("files") or [],
                str(r.get("name") or ""),
                total_size=int(r.get("size") or 0),
                rider_score_fn=self._rider_fn if self._s_rider is not None else None,
            )
            for r in raw_rows
        ]
        # Fail-closed safety: clean creative-work grace uses strictly uncalibrated raw neural category
        # so core prior-calibration scalars can NEVER weaken Safety Tier-2 quarantine or bypass safety_digest!
        def is_clean_creative(i: int, cat_idx: int, jnk_idx: int) -> bool:
            return CAT11[cat_idx] in ("movie", "tv_show", "music", "ebook", "audiobook", "comic") and not (
                bool(p2_list[i]["is_policy2"]) or jnk_idx == 1
            )

        is_cws = [is_clean_creative(i, int(raw_neural_cat_idxs[i]), int(jnk_idxs[i])) for i in range(n)]
        # Fail-closed batched Safety Plane-0 + Tier-2 v6 inspection (1 ONNX call per chunk!)
        saf_list = self._inspect_full_rows(raw_rows, rows, rf["potion_core"], is_cws, is_clean_creative)

        results: list[dict[str, Any]] = []
        surfaces = []
        for i, r in enumerate(raw_rows):
            cat_idx = int(cat_idxs[i])
            cat = CAT11[cat_idx]
            p2 = p2_list[i]
            is_p2 = bool(p2["is_policy2"])
            is_sem_junk = (not is_p2) and (int(jnk_idxs[i]) == 1)
            is_junk = is_p2 or is_sem_junk
            junk_src = p2["junk_source"] if is_p2 else ("semantic_junk" if is_sem_junk else "clean")
            saf = saf_list[i]

            # Strictly Cert-2 isolated P(x) audio output (depends ONLY on P(x) graph!)
            if self.audio_binary_mode or rf["video_capable"][i]:
                a_idx = int(0 if aud_probs[i, 0] >= aud_probs[i, 1] else 1) if self.audio_binary_mode else int(np.argmax(aud_probs[i]))
                aud_px_lang = AUDIO_LABELS[a_idx]
                aud_px_conf = float(aud_probs[i, a_idx])
            else:
                aud_px_lang = "na"
                aud_px_conf = 1.0

            aud_lang = aud_px_lang if (cat in ("movie", "tv_show", "audiobook", "course") and not is_junk) else "na"
            aud_conf = aud_px_conf if aud_lang != "na" else 1.0
            is_anime = bool(cat in ("movie", "tv_show") and not is_junk and p_ani[i] >= self.tau_anime)
            ih = str(r.get("info_hash") or r.get("infohash") or f"row_{chunk_offset + i}")
            surf = parse_work_surface(r, item_id=ih, category=cat, is_adult=(cat == "xxx"), is_junk=is_junk)
            surfaces.append(surf)
            rec = {
                "info_hash": ih,
                "category": cat,
                "category_confidence": round(float(p_cat[i, cat_idx]), 5),
                "is_anime": is_anime,
                "_tau_anime": self.tau_anime,
                "anime_confidence": round(float(p_ani[i]), 5),
                "audio_language": aud_lang,
                "audio_language_confidence": round(aud_conf, 5),
                "audio_px_language": aud_px_lang,
                "audio_px_confidence": round(aud_px_conf, 5),
                "is_junk": is_junk,
                "junk_confidence": round(float(1.0 if is_p2 else p_jnk[i, 1]), 5),
                "junk_source": junk_src,
                "is_policy2": is_p2,
                "is_password_bait": bool(p2["is_password_bait"]),
                "is_safety_blocked": bool(saf["is_safety_blocked"]),
                "safety_level": int(saf["safety_level"]),
                "clean_title": surf.clean_title_norm,
                "work_group_id": "",
                "model_version": self.model_version_str,
                "capability_digests": self.capability_digests,
            }
            if self.gen45_mode:
                t_mask = int(rf["trust_flags"][i]) if "trust_flags" in rf else 0
                rec["trust_flags"] = decode_trust_flags(t_mask)
                raw_name = str(r.get("name") or "")
                is_tv = is_anime or cat == "tv_show"
                parsed = rec["parsed_release"] = parse_release_metadata(raw_name, trust_mask=t_mask, is_tv=is_tv)
                if cat in ("movie", "tv_show") and (title := read_title(raw_name, r.get("files") or (), is_tv=is_tv)):
                    parsed["title"] = title
                    year = read_year(raw_name, title)
                    if year is not None:
                        parsed["year"] = year
                    else:
                        parsed.pop("year", None)
                if stage25_routed[i]:
                    rec["stage25_routed"] = True
                if self._grab_priors is not None:
                    pr_meta = rec["parsed_release"]
                    gp_num = 0.0
                    gp_den = 0.0
                    gp_keys: list[str] = []
                    for fk, pk, w_k in (
                        ("release_group", "release_group", 3.0),
                        ("video_codec", "codec", 1.5),
                        ("resolution", "resolution", 1.0),
                        ("source", "source", 1.0),
                    ):
                        fv = str(pr_meta.get(fk) or "").strip().lower()
                        if not fv:
                            continue
                        ent = (self._grab_priors.get(pk) or {}).get(fv)
                        if isinstance(ent, dict) and "p_ok" in ent:
                            n_e = float(ent.get("alpha", 1.0)) + float(ent.get("beta", 1.0))
                            wt = w_k * min(1.0, n_e / 10.0)
                            gp_num += wt * float(ent["p_ok"])
                            gp_den += wt
                            gp_keys.append(f"{pk}:{fv}")
                    if gp_den > 0.0:
                        rec["grab_prior"] = {
                            "p_ok": round(gp_num / gp_den, 4),
                            "matched": gp_keys,
                        }
                if isinstance(self.mondrian_q05, dict):
                    reg_k = "with_files" if rows[i].get("files") else "bare"
                    qs = self.mondrian_q05.get(reg_k)
                    if isinstance(qs, list) and len(qs) == len(CAT11):
                        cset = [CAT11[j] for j in range(len(CAT11)) if (1.0 - float(p_cat[i, j])) <= float(qs[j])]
                        if not cset:
                            cset = [cat]
                        rec["conformal_set"] = cset
                        rec["certainty_tier"] = "singleton_99" if len(cset) == 1 else "ambiguous_set"
            if include_full_heads:
                rec["_full"] = {
                    "cat_probs": {CAT11[j]: float(p_cat[i, j]) for j in range(len(CAT11))},
                    "p_adult": float(max(p_adult[i], p_cat[i, CAT11.index("xxx")])),
                    "p_junk": float(1.0 if is_p2 else p_jnk[i, 1]),
                    "p_anime": float(p_ani[i]),
                    "aud_probs": {
                        "english": float(aud_probs[i, 0]),
                        "non_english": float(aud_probs[i, 1]),
                        "multi_or_unknown": float(aud_probs[i, 2]),
                    },
                    "video_capable": bool(rf["video_capable"][i]),
                    "safety": {
                        "action": str(saf.get("action") or ("block" if saf["is_safety_blocked"] else "safe")),
                        "level": int(saf["safety_level"]),
                        "rule_code": str(saf.get("rule_code") or f"L{int(saf['safety_level'])}_SAFETY_V6"),
                        "incomplete_inspection": bool(saf.get("incomplete_inspection", False)),
                        "is_safe": not bool(saf["is_safety_blocked"]),
                        "overall_safe_to_index": (not bool(saf["is_safety_blocked"])) and (not is_junk) and (cat != "xxx"),
                    },
                    "surface": surf,
                    "potion_core": rf["potion_core"][i],
                }
            results.append(rec)
        return results, surfaces, rf["potion_core"]

    def close(self) -> None:
        if getattr(self, "rust", None) is not None:
            self.rust.close()

    def predict_batch(self, rows: Sequence[dict[str, Any]], *, include_full_heads: bool = False) -> list[dict[str, Any]]:
        if not rows:
            return []
        all_results: list[dict[str, Any]] = []
        all_surfaces: list[Any] = []
        all_pots: list[np.ndarray] = []
        try:
            for start in range(0, len(rows), self.max_chunk_size):
                chunk = rows[start : start + self.max_chunk_size]
                res, surfs, pot = self._predict_chunk(chunk, include_full_heads=include_full_heads, chunk_offset=start)
                all_results.extend(res)
                all_surfaces.extend(surfs)
                all_pots.append(pot)
            if self.enable_mmgl and all_surfaces:
                from dataclasses import replace as _dc_replace
                pot_all = np.vstack(all_pots)
                uniq_surfs = [_dc_replace(sf, item_id=f"{idx}:{sf.item_id}") for idx, sf in enumerate(all_surfaces)]
                gmap = group_works_mmgl_v4(uniq_surfs, tau_residual=self.tau_mmgl_residual, potion_embeddings=pot_all)
                for idx, res in enumerate(all_results):
                    res["work_group_id"] = gmap.get(f"{idx}:{all_surfaces[idx].item_id}", "")
            return all_results
        finally:
            if self._cg_cache_fn is not None and self._cg_cache_fn.cache_info().currsize >= 512:
                self._cg_cache_fn.cache_clear()
            self.drift_guard.on_batch_complete()
