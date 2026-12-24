"""Armiger Foundry (Gen-4, v4.0.0) Production Pipeline Adapter (`ArmigerUltraPipeline`).

Zero `.pkl`, zero `torch`, zero `scikit-learn`, zero `lightgbm` runtime dependencies.
Wraps `ArmigerFoundryGen4Runtime` (zero-dependency Rust 64-D + 16.22 MB INT8 Potion-128M +
Adaptive Cascade Tier-0/Tier-1/Meta-Refiner + Isolated Conditional P(x) Audio + Policy-2 v4 +
Fail-Closed Plane-0 & Offline Safety Tier-2 v6) and strictly opt-in MMGL v4 (`ULTRA_ENABLE_MMGL_STAGES=1`)
into the exact unified Armiger Ultra pipeline contract (processor schema v1).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from armiger.foundry.mmgl_v4 import parse_work_surface
    from armiger.foundry.midx_mmap_v3 import RustMmapMidxV3
    from armiger.foundry.runtime_gen4 import ArmigerFoundryGen4Runtime
    from armiger.foundry.schema import CAT11
except ImportError:
    from foundry_mmgl_v4 import parse_work_surface  # type: ignore
    from foundry_midx_mmap_v3 import RustMmapMidxV3  # type: ignore
    from foundry_runtime_gen4 import ArmigerFoundryGen4Runtime  # type: ignore
    from foundry_schema import CAT11  # type: ignore

MEDIA_ADMIT_CATS = frozenset({"movie", "tv_show"})
_SHARED_CACHE_LOCK = threading.RLock()
_SHARED_RUNTIME_CACHE: Dict[Tuple[Any, ...], ArmigerFoundryGen4Runtime] = {}
_SHARED_RUNTIME_LOCKS: Dict[Tuple[Any, ...], threading.RLock] = {}
_SHARED_MIDX_CACHE: Dict[str, Any] = {}

_RE_YEAR = re.compile(r"\b((?:19|20)\d{2})\b")
_RE_RES = re.compile(r"(?i)\b(2160p|1080p|720p|576p|480p|4k)\b")
_RE_SEASON = re.compile(r"(?i)\b(?:s(\d{1,2})(?:e\d{1,3})?|season[\s._-]*(\d{1,2}))\b")
_RE_EP = re.compile(r"(?i)\bs\d{1,2}e(\d{1,3})\b")
_RE_NON_ASCII_SCRIPT = re.compile(r"[\u0400-\u04FF\u0600-\u06FF\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]")
_RE_ENG_SUB = re.compile(r"(?i)(?:\beng(?:lish)?[\s._-]*subs?\b|\benglish[\s._-]*subtitles?\b|\bengsub\b|\bmulti[\s._-]*subs?\b)")


def _cache_key(model_dir: Path, sentinel_names: Sequence[str], extra: Any = None) -> Tuple[Any, ...]:
    sig: List[Any] = [str(model_dir), extra]
    for nm in sentinel_names:
        p = model_dir / nm
        try:
            st = p.stat()
            sig.append((nm, int(st.st_ino), int(st.st_mtime_ns), int(st.st_size)))
        except OSError:
            sig.append((nm, 0, 0, 0))
    return tuple(sig)


def _strip_mmgl_keys(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Core Planes 0-3 NEVER see offered candidates or MMGL control flags."""
    return {
        k: v
        for k, v in row.items()
        if k != "candidates" and k != "catalog_exact_episodes" and not str(k).startswith("_mmgl_")
    }


def _mmgl_env_value() -> Optional[bool]:
    raw = os.environ.get("ULTRA_ENABLE_MMGL_STAGES")
    if raw is None or not str(raw).strip():
        return None
    v = str(raw).strip().lower()
    if v in ("1", "true", "yes"):
        return True
    if v in ("0", "false", "no"):
        return False
    raise ValueError(f"Invalid ULTRA_ENABLE_MMGL_STAGES value: {raw!r}")


def _validate_finite_unit(val: Any, name: str) -> float:
    fv = float(val)
    if not math.isfinite(fv) or fv < -1e-6 or fv > 1.0 + 1e-6:
        raise ValueError(f"Out-of-bounds or non-finite probability `{name}`: {val!r}")
    return max(0.0, min(1.0, fv))


def _norm_prob_dict(d: Dict[str, float]) -> Dict[str, float]:
    tot = sum(d.values())
    if not math.isfinite(tot) or tot <= 0.0:
        raise ValueError(f"Invalid probability distribution sum: {tot!r}")
    scaled = {k: round(v / tot, 6) for k, v in d.items()}
    top_k = max(scaled, key=scaled.get)
    scaled[top_k] = round(max(0.0, scaled[top_k] + (1.0 - sum(scaled.values()))), 6)
    return scaled


def _fold_potion_128d(vec256: np.ndarray) -> List[float]:
    """Deterministic L2-normalized 128-D work embedding folded from 256-D Potion-128M."""
    v = np.asarray(vec256, dtype=np.float32).reshape(-1)
    if v.size >= 256:
        v128 = v[:128] + v[128:256]
    else:
        v128 = np.zeros(128, dtype=np.float32)
        v128[: min(128, v.size)] = v[: min(128, v.size)]
    norm = float(np.linalg.norm(v128))
    if not math.isfinite(norm) or norm < 1e-8:
        v128 = np.zeros(128, dtype=np.float32)
        v128[0] = 1.0
    else:
        v128 = v128 / norm
    return [round(float(x), 6) for x in v128]


def _title_byte_span(name: str, title: str) -> List[int]:
    """UTF-8 offsets of `title` in `name`, whatever separators the name uses; the whole name if it is not there."""
    words = re.findall(r"\w+", title.replace("_", " "))[:60]
    m = re.search(r"[\W_]+".join(map(re.escape, words)), name, re.I) if words else None
    start, end = m.span() if m else (0, len(name))
    return [len(name[:k].encode("utf-8", errors="replace")) for k in (start, end)]


def _extract_wire_surface(
    name: str, surf: Any, *, is_anime: bool, parsed: Optional[Mapping[str, Any]] = None
) -> Tuple[Dict[str, Any], List[int]]:
    """Title, year, season and episodes for DH-Waypoint's catalogue lookup.

    Films and shows use the release parser's reading (`parsed`); other categories keep the grouping surface.
    """
    read = parsed if parsed and parsed.get("title") and getattr(surf, "category", "") in ("movie", "tv_show") else None
    if read is not None:
        clean_title, yr = str(read["title"]), read.get("year")
    else:
        clean_title = (getattr(surf, "clean_title_raw", "") or getattr(surf, "clean_title_norm", "") or "").strip() or name.strip()[:120]
        yr = getattr(surf, "year", None)
        if yr is None and (m_yr := _RE_YEAR.search(name)):
            yr = int(m_yr.group(1))
    wire: Dict[str, Any] = {"title": clean_title, "year": yr if isinstance(yr, int) and 1800 <= yr <= 2200 else 0}
    m_res = _RE_RES.search(name)
    if m_res:
        res = m_res.group(1).lower()
        wire["video_resolution"] = "2160p" if res == "4k" else res
    season = eps = None
    if read is not None:
        season, first = read.get("season"), read.get("episode")
        if first is not None:
            eps = range(int(first), int(read.get("episode_end") or first) + 1)
    elif m_s := _RE_SEASON.search(name):
        season = int(m_s.group(1) or m_s.group(2))
        eps = sorted({int(x) for x in _RE_EP.findall(name)})
    if isinstance(season, int) and 0 <= season <= 200:
        wire["season"] = season
    if eps:
        wire["episodes"] = [e for e in eps if 0 <= e <= 9999][:64]
    if is_anime:
        wire["is_anime"] = True
    return wire, _title_byte_span(name, clean_title)


class Gen4PredictionResult:
    """Wraps a single Gen-4 classification dictionary with `.to_dict()` for the Armiger Ultra pipeline."""

    __slots__ = ("_payload",)

    def __init__(
        self,
        row: Mapping[str, Any],
        pred: Mapping[str, Any],
        capability_digests: Mapping[str, str],
        *,
        tau_jk: float = 0.50,
        tau_ad: float = 0.50,
        tau_adm: float = 0.35,
    ) -> None:
        full = pred["_full"]
        saf = full["safety"]
        for req_k in ("is_safe", "overall_safe_to_index", "action", "level", "rule_code", "incomplete_inspection"):
            if req_k not in saf:
                raise RuntimeError(f"Missing required safety field `{req_k}`")
        if (
            type(saf["is_safe"]) is not bool
            or type(saf["overall_safe_to_index"]) is not bool
            or type(saf["incomplete_inspection"]) is not bool
        ):
            raise RuntimeError("Invalid boolean type in core safety output")

        cat_label = str(pred["category"])
        if cat_label not in CAT11:
            raise RuntimeError(f"Invalid category label: {cat_label!r}")
        cat_probs = _norm_prob_dict({k: _validate_finite_unit(v, f"category.{k}") for k, v in full["cat_probs"].items()})

        p_ad = _validate_finite_unit(full["p_adult"], "adult")
        ad_label = "adult" if (cat_label == "xxx" or p_ad >= tau_ad) else "non_adult"
        ad_probs = _norm_prob_dict({"non_adult": 1.0 - p_ad, "adult": p_ad})

        p_jk = _validate_finite_unit(full["p_junk"], "junk")
        is_junk = bool(pred["is_junk"])
        jk_label = "junk" if is_junk else "clean"
        jk_probs = _norm_prob_dict({"clean": 1.0 - p_jk, "junk": p_jk})

        p_an_raw = _validate_finite_unit(full["p_anime"], "anime")
        an_label = "anime" if bool(pred["is_anime"]) else "non_anime"
        # Piecewise-monotonic calibration around 0.50 so downstream threshold checks's `anime_p >= 0.5`
        # matches the runtime's calibrated `tau_anime` exactly without losing ranking order!
        tau_a = max(0.05, min(0.95, float(pred.get("_tau_anime", 0.50))))
        if abs(tau_a - 0.50) > 1e-4:
            if p_an_raw >= tau_a:
                p_an = 0.50 + 0.50 * (p_an_raw - tau_a) / (1.0 - tau_a)
            else:
                p_an = 0.50 * (p_an_raw / tau_a)
            p_an = _validate_finite_unit(p_an, "anime_cal")
        else:
            p_an = p_an_raw
        # Guard 4-decimal rounding in downstream threshold checks (`round(p, 4) >= 0.5`) so label & score can never diverge!
        if an_label == "anime":
            p_an = max(0.5001, p_an)
        else:
            p_an = min(0.4999, p_an)
        an_probs = _norm_prob_dict({"non_anime": 1.0 - p_an, "anime": p_an})

        # Strictly isolated Conditional P(x) Audio (0.0000000000 Cert-2 subtitle invariance!)
        aud_raw = full["aud_probs"]
        lg_probs = _norm_prob_dict({
            "english": _validate_finite_unit(aud_raw["english"], "lang.english"),
            "non_english": _validate_finite_unit(aud_raw["non_english"], "lang.non_english"),
            "multi_or_unknown": _validate_finite_unit(aud_raw["multi_or_unknown"], "lang.multi_or_unknown"),
        })
        px_lang = str(pred["audio_px_language"])
        lg_label = px_lang if px_lang in ("english", "non_english") else "multi_or_unknown"

        # Subtitle cue head (strictly separate from audio P(x)!)
        nm = str(row.get("name") or "")
        has_sub_cue = bool(_RE_ENG_SUB.search(nm))
        es_label = "has_eng_subs" if has_sub_cue else "no_eng_subs"
        es_probs = _norm_prob_dict({"no_eng_subs": 0.1 if has_sub_cue else 0.98, "has_eng_subs": 0.88 if has_sub_cue else 0.01, "unknown": 0.02 if has_sub_cue else 0.01})

        # Title script/language head
        non_ascii_title = bool(_RE_NON_ASCII_SCRIPT.search(nm))
        tl_label = "non_english_title" if non_ascii_title else ("english_title" if lg_label != "non_english" else "non_english_title")
        tl_probs = _norm_prob_dict({"english_title": 0.05 if tl_label == "non_english_title" else 0.95, "non_english_title": 0.95 if tl_label == "non_english_title" else 0.05})

        # Owner scope & admission
        is_safe = bool(saf["is_safe"])
        overall_safe = bool(saf["overall_safe_to_index"])
        incomplete_insp = bool(saf["incomplete_inspection"])
        in_media_scope = cat_label in MEDIA_ADMIT_CATS
        admitted = bool(in_media_scope and is_safe and overall_safe and not incomplete_insp and not is_junk and ad_label != "adult")
        p_scope_allow = min(1.0, max(0.0, cat_probs.get("movie", 0.0) + cat_probs.get("tv_show", 0.0)))
        sc_label = "allowed_type" if in_media_scope else "excluded"
        sc_probs = _norm_prob_dict({"allowed_type": p_scope_allow, "excluded": 1.0 - p_scope_allow})

        surf = full["surface"]
        ext_wire, span_bytes = _extract_wire_surface(nm, surf, is_anime=(an_label == "anime"), parsed=pred.get("parsed_release"))
        title_str = str(ext_wire.get("title") or "")
        junk_source = str(pred.get("junk_source") or "clean")
        is_p2 = bool(pred.get("is_policy2"))

        span_obj: Dict[str, Any] = {
            "title": title_str,
            "title_byte_span": span_bytes,
            "utf8_valid": True,
        }
        if ext_wire.get("year"):
            span_obj["year"] = int(ext_wire["year"])
        if ext_wire.get("video_resolution"):
            span_obj["res"] = str(ext_wire["video_resolution"])
        if cat_label == "tv_show":
            span_obj.update({k: ext_wire[k] for k in ("season", "episodes") if k in ext_wire})

        self._payload: Dict[str, Any] = {
            "category": cat_label,
            "heads": {
                "category": {"label": cat_label, "probs": cat_probs},
                "adult": {"label": ad_label, "probs": ad_probs},
                "junk": {"label": jk_label, "probs": jk_probs},
                "anime": {"label": an_label, "probs": an_probs},
                "english_subs": {"label": es_label, "probs": es_probs},
                "lang": {"label": lg_label, "probs": lg_probs},
                "owner_scope": {"label": sc_label, "probs": sc_probs},
                "title_language": {"label": tl_label, "probs": tl_probs},
            },
            "csam_safety": {
                "is_safe": is_safe,
                "overall_safe_to_index": bool(overall_safe and not incomplete_insp),
                "action": str(saf["action"]),
                "level": int(saf["level"]),
                "rule_code": str(saf["rule_code"]),
                "incomplete_inspection": incomplete_insp,
            },
            "honeypot_trap": {
                "is_honeypot_trap": is_p2,
                "junk_source": junk_source,
            },
            "mondrian_gates": {
                "passed_all": admitted,
                "thresholds": {
                    "adult": round(float(tau_ad), 6),
                    "junk": round(float(tau_jk), 6),
                    "owner_scope": round(float(tau_adm), 6),
                },
            },
            "swarm_viability": {
                "viability_tier": "unmeasured",
            },
            "plugin_trace": {
                "admission": {
                    "outcome": "admitted" if admitted else ("abstained" if cat_label == "unknown" else "excluded"),
                    "admitted": admitted,
                    "score": round(float(pred["category_confidence"]), 6),
                    "regime": "bare" if not (row.get("files") or []) else "with_files",
                    "threshold": round(float(tau_adm), 6),
                },
                "core_span_bio": dict(span_obj),
                "span_bio": dict(span_obj),
                "junk_source": junk_source,
                "incomplete_input": incomplete_insp,
                "runtime_version": str(pred.get("model_version") or "4.0.0-foundry"),
                "capability_digests": dict(capability_digests),
                **(
                    {
                        "parsed_release": pred["parsed_release"],
                        "trust_flags": pred.get("trust_flags") or [],
                        **({"conformal_set": pred["conformal_set"], "certainty_tier": pred.get("certainty_tier", "ambiguous_set")} if "conformal_set" in pred else {}),
                        **({"grab_prior": pred["grab_prior"]} if "grab_prior" in pred else {}),
                        **({"stage25_routed": True} if pred.get("stage25_routed") else {}),
                    }
                    if "parsed_release" in pred
                    else {}
                ),
            },
        }

    def to_dict(self) -> Dict[str, Any]:
        return self._payload


class V4Gen4UltraPipelineAdapter:
    """Thread-safe Gen-4 (v4.0.0) production adapter with strictly opt-in MMGL v4."""

    def __init__(
        self,
        directory: Union[str, Path],
        *,
        variant: str = "ultra",
        onnx_Session: Any = None,
        onnx_session: Any = None,
        enable_mmgl: Optional[bool] = None,
        **kwargs: Any,
    ) -> None:
        self.model_dir = Path(directory).resolve()
        self.variant = str(variant or "ultra")
        cfg_p = self.model_dir / "config.json"
        if not cfg_p.is_file():
            raise FileNotFoundError(f"Required bundle config missing: {cfg_p}")
        self.config: Dict[str, Any] = json.loads(cfg_p.read_text(encoding="utf-8"))

        env_mmgl = _mmgl_env_value()
        self._use_mmgl = (env_mmgl is True) if enable_mmgl is None else bool(enable_mmgl)

        rt_key = _cache_key(
            self.model_dir,
            ("gen4_runtime_config.json", "armiger_core_tier0_gen4.int8.onnx", "potion_gen4_int8.pidx", "safety_tier2_v6_local.onnx"),
            extra=self._use_mmgl,
        )
        rider_p = self.model_dir / "policy2_rider_v3.onnx"
        with _SHARED_CACHE_LOCK:
            rt = _SHARED_RUNTIME_CACHE.get(rt_key)
            if rt is None:
                rt = ArmigerFoundryGen4Runtime(
                    self.model_dir,
                    policy2_rider_onnx=rider_p if rider_p.is_file() else None,
                    require_safety=True,
                    enable_mmgl=self._use_mmgl,
                    intra_threads=1,
                )
                _SHARED_RUNTIME_CACHE[rt_key] = rt
                _SHARED_RUNTIME_LOCKS[rt_key] = threading.RLock()
            self._rt = rt
            self._rt_lock = _SHARED_RUNTIME_LOCKS[rt_key]

        # Strictly lazy-load .midx v3 ONLY when ULTRA_ENABLE_MMGL_STAGES=1!
        self._midx = None
        if self._use_mmgl:
            midx_p = self.model_dir / "mmgl_catalog_v3.midx"
            if midx_p.is_file():
                with _SHARED_CACHE_LOCK:
                    m_obj = _SHARED_MIDX_CACHE.get(str(midx_p))
                    if m_obj is None:
                        try:
                            m_obj = RustMmapMidxV3(midx_p, self._rt.rust._lib)
                            _SHARED_MIDX_CACHE[str(midx_p)] = m_obj
                        except Exception:
                            m_obj = None
                    self._midx = m_obj

    @classmethod
    def from_directory(cls, directory: Union[str, Path], **kwargs: Any) -> "V4Gen4UltraPipelineAdapter":
        return cls(directory, **kwargs)

    def _run_mmgl_row(
        self,
        raw_row: Mapping[str, Any],
        pred: Mapping[str, Any],
        res_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        full = pred["_full"]
        saf = full["safety"]
        cat = str(pred["category"])
        is_junk = bool(pred["is_junk"])
        if (not saf["is_safe"]) or is_junk or cat == "xxx":
            return {
                "gated": True,
                "gate_reason": "safety_or_adult_or_junk",
                "extraction_wire": None,
                "match_wire": None,
                "embedding_wire": None,
                "trace_mmgl": {"gated": True, "version": "mmgl_v4", "reason": "safety_or_adult_or_junk"},
            }
        nm = str(raw_row.get("name") or "")
        ext_wire, span_bytes = _extract_wire_surface(nm, full["surface"], is_anime=bool(pred["is_anime"]), parsed=pred.get("parsed_release"))
        need_embed = bool(raw_row.get("_mmgl_need_embed")) or str(raw_row.get("_mmgl_stage") or "") == "embed"
        need_match = bool(raw_row.get("_mmgl_need_match")) or str(raw_row.get("_mmgl_stage") or "") == "match"

        emb_wire = None
        if need_embed:
            emb_wire = {
                "space": "armiger-gen4-potion-128d",
                "values": _fold_potion_128d(full["potion_core"]),
            }

        match_wire = None
        match_diag: Dict[str, Any] = {"state": "not_requested"}
        if need_match and cat in ("movie", "tv_show"):
            offered = list(raw_row.get("_mmgl_candidates") or raw_row.get("candidates") or [])
            cands = offered[:64]
            used_local = False
            if not cands and self._midx is not None and ext_wire.get("title"):
                try:
                    cands = self._midx.retrieve(
                        str(ext_wire["title"]),
                        year=int(ext_wire.get("year") or 0),
                        media_type=cat,
                        top_k=10,
                    )
                    used_local = True
                except Exception:
                    cands = []
            if cands:
                # Hardened Tier-A candidate matcher: strict year, numeric, single-word, token Jaccard, and runner-up margin vetoes!
                q_yr = int(ext_wire.get("year") or 0)
                q_t = str(ext_wire.get("title") or "").lower().strip()
                q_toks = set(re.findall(r"[a-z0-9\u3040-\u9fff\uac00-\ud7af]{2,}", q_t))
                q_nums = {t for t in re.findall(r"\b\d{1,4}\b", q_t) if not (1900 <= int(t) <= 2099)}
                q_vec = self._rt.rust.featurize_batch([{"name": q_t or nm, "files": []}])["potion_core"][0]
                # Keep EVERY distinct candidate identity (source, id) in the runner-up margin check so
                # two same-title/same-year homonyms NEVER collapse into a false confident match!
                seen_ids: Dict[Tuple[str, str], Tuple[float, Dict[str, Any]]] = {}
                cand_rows = [{"name": str(c.get("title") or c.get("name") or ""), "files": []} for c in cands]
                c_vecs = self._rt.rust.featurize_batch(cand_rows)["potion_core"]
                for idx_c, c in enumerate(cands):
                    c_ct = str(c.get("content_type") or "").lower().strip()
                    if c_ct and c_ct not in ("unknown", cat):
                        continue
                    c_yr = int(c.get("year") or 0)
                    c_t = str(c.get("title") or c.get("name") or "").lower().strip()
                    # Hard year reboot/remake veto (movie >1y, TV >2y)
                    if q_yr and c_yr and abs(q_yr - c_yr) > (2 if cat == "tv_show" else 1):
                        continue
                    # Strict numeric/sequel/event number equality veto
                    c_nums = {t for t in re.findall(r"\b\d{1,4}\b", c_t) if not (1900 <= int(t) <= 2099)}
                    if q_nums != c_nums:
                        continue
                    c_toks = set(re.findall(r"[a-z0-9\u3040-\u9fff\uac00-\ud7af]{2,}", c_t))
                    # MMGL: Short title (<= 2 tokens, e.g. "Dark Water", "Bad Boys") requires confirming matching year!
                    if (len(q_toks) <= 2 or len(c_toks) <= 2) and not (q_yr and c_yr and abs(q_yr - c_yr) <= 1):
                        continue
                    tok_jacc = len(q_toks & c_toks) / max(1, len(q_toks | c_toks)) if (q_toks or c_toks) else 0.0
                    exact_t = bool(q_t and c_t == q_t)
                    if not exact_t and tok_jacc < 0.60:
                        continue
                    cos = float(np.dot(q_vec, c_vecs[idx_c]))
                    yr_bonus = 0.14 if (q_yr and c_yr and q_yr == c_yr) else (0.06 if (q_yr and c_yr and abs(q_yr - c_yr) == 1) else 0.0)
                    exact_bonus = 0.15 if exact_t else 0.0
                    sc = 0.65 * cos + 0.35 * tok_jacc + yr_bonus + exact_bonus
                    cid_key = (str(c.get("source") or "tmdb"), str(c.get("id") or c.get("external_id") or f"idx_{idx_c}"))
                    prev = seen_ids.get(cid_key)
                    if prev is None or sc > prev[0]:
                        seen_ids[cid_key] = (sc, c)
                ranked = sorted(seen_ids.values(), key=lambda x: x[0], reverse=True)
                best_score = ranked[0][0] if ranked else -1.0
                best_cand = ranked[0][1] if ranked else None
                second_score = ranked[1][0] if len(ranked) > 1 else -1.0
                margin_ok = (second_score < 0.0) or ((best_score - second_score) >= 0.05)
                if best_cand is not None and best_score >= 0.84 and margin_ok:
                    src = str(best_cand.get("source") or "tmdb")
                    cid = str(best_cand.get("id") or best_cand.get("external_id") or "")
                    if src and cid:
                        match_wire = {"source": src, "id": cid}
                        match_diag = {
                            "state": "proposed_release" if used_local else "matched",
                            "score": round(best_score, 4),
                            "requires_verification": True,
                        }
                else:
                    match_diag = {"state": "abstained", "best_score": round(best_score, 4), "requires_verification": True}
            else:
                match_diag = {"state": "no_candidates", "requires_verification": True}

        return {
            "gated": False,
            "gate_reason": "allowed",
            "extraction_wire": ext_wire,
            "match_wire": match_wire,
            "embedding_wire": emb_wire,
            "trace_mmgl": {
                "gated": False,
                "version": "mmgl_v4",
                "title_span_bytes": span_bytes,
                "match": match_diag,
                "requires_verification": True,
            },
        }

    def classify_batch(self, rows: Sequence[Mapping[str, Any]], *, ingest_to_dht_db: bool = False) -> List[Gen4PredictionResult]:
        if not rows:
            return []
        core_rows = [_strip_mmgl_keys(r) for r in rows]
        with self._rt_lock:
            preds = self._rt.predict_batch(core_rows, include_full_heads=True)
            results: List[Gen4PredictionResult] = []
            for raw_r, core_r, pred in zip(rows, core_rows, preds):
                item = Gen4PredictionResult(core_r, pred, self._rt.capability_digests)
                if self._use_mmgl and not raw_r.get("_mmgl_skip"):
                    mmgl_out = self._run_mmgl_row(raw_r, pred, item._payload)
                    pt = item._payload["plugin_trace"]
                    pt["mmgl"] = mmgl_out["trace_mmgl"]
                    pt["mmgl_proposals"] = {
                        "gated": bool(mmgl_out["gated"]),
                        "gate_reason": str(mmgl_out["gate_reason"]),
                        "extraction_wire": mmgl_out["extraction_wire"],
                        "match_wire": mmgl_out["match_wire"],
                        "embedding_wire": mmgl_out["embedding_wire"],
                    }
                results.append(item)
        return results

    def classify(self, row: Mapping[str, Any], **kwargs: Any) -> Dict[str, Any]:
        return self.classify_batch([row], **kwargs)[0].to_dict()

    def close(self) -> None:
        pass


ArmigerUltraPipeline = V4Gen4UltraPipelineAdapter
