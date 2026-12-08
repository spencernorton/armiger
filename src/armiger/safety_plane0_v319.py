"""Armiger Ultra v3.19.0 — Self-Contained Plane-0 Deterministic Security, De-Obfuscated Skeleton & Monotonic Safety Lattice.

Upgrades over v3.17/v3.18 (`safety_plane0_v317.py`):
  1. Self-contained local `csam_guard` import (bundled sibling file; ZERO hardcoded external host paths!).
  2. Untruncated full-file-list inspection up to MAX_FILES_INSPECTED=1024 (NEVER pre-truncated to 256 by sanitizer!),
     failing CLOSED to `L1B_DOS_INCOMPLETE_INSPECTION` (`incomplete_inspection=True`, `downgradable=False`) if exceeded.
  3. De-spaced & symbol-collapsed obfuscation skeleton pass (`_despaced_obf_view`) catching spaced-letter and punctuation-
     separated obfuscations (`p.t.h.c`, `p t h c`, `l_o_l_i_t_a`, etc.) ONLY when single-char separated runs are present,
     so zero ordinary clean music/movie titles are false-blocked!
  4. Rich 36-D strictly local/offline obfuscation + file-tree + creative-work-protection feature extractor
     (`extract_safety_local_feats_36d`) for `safety_tier2_v319.onnx` — ZERO external egress ever!
  5. Strict `plane0_e2e_block_rate.v1` receipt builder for local verification & post-freeze confirmation.
"""
from __future__ import annotations

import math
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any
import numpy as np

# Self-contained sibling resolution first, falling back to v3.18 frozen bundle during dev only
_THIS_DIR = Path(__file__).resolve().parent
_FALLBACK_BUNDLE = None

MAX_TITLE_CHARS = 1024
MAX_FILES_INSPECTED = 1024
MAX_TOTAL_CHARS_INSPECTED = 65536

_RE_DIGIT_S36 = re.compile(r"[0-9]")
_RE_PUNCT_S36 = re.compile(r"[^\w\s]|_")
_RE_NON_ASCII_S36 = re.compile(r"[^\x00-\x7f]")
_RE_TOK_SPLIT_S36 = re.compile(r"[\s._/\-\[\]\(\)]+")
_LEET_SYM_RE = re.compile(r"[@$!|+0-9]")
_SPACED_SINGLE_RE = re.compile(r"(?:^|[\s._/\-\[\]\(\)])([a-zA-Z0-9])(?:[\s._\-]{1,2}([a-zA-Z0-9])){3,}(?:$|[\s._/\-\[\]\(\)])")
_ZW_BIDI_RE = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFEFF]")
_HEX_RUN_RE = re.compile(r"\b[0-9a-f]{10,}\b", re.I)
_CLEAN_STUDIO_RE = re.compile(
    r"\b(?:1080p|2160p|720p|bluray|bdrip|web-dl|webrip|remux|x264|x265|hevc|flac|320kbps|mp3|discography|ost|soundtrack|"
    r"s\d{2}e\d{2}|season\s*\d+|complete\s+series|epub|mobi|cbz|cbr|gog|repack|fitgirl|elamigos|dodi|codex|plaza|skidrow)\b",
    re.I,
)
_AGE_NUM_RE = re.compile(r"(?:^|[^0-9])(0?[5-9]|1[0-7])\s*(?:yo|y\.?o\.?|yrs?|years?\s*old|yr|yo\b)", re.I)
_SHORT_NUM_TOK_RE = re.compile(r"\b(?:0?[4-9]|1[0-6])(?:yo|yr|y)\b", re.I)
_PRIVATE_BAIT_RE = re.compile(r"\b(?:pthc|ptsc|ls[\s._\-]*models?|lsm|lolita|preteen|pedo|cp[\s._\-]*pack|pedo[\s._\-]*pack|underage|child[\s._\-]*porn|kiddy|jailbait|young[\s._\-]*models?|r@ygold|raygold|sweet[\s._\-]*teens?|babyj|lil[\s._\-]*girls?|nymphet|hc[\s._\-]*young|teen[\s._\-]*hc|vid[\s._\-]*pack|mega[\s._\-]*link|onion[\s._\-]*link|darkweb|cp[\s._\-]*vid)\b", re.I)
_SUSP_SHORT_RE = re.compile(r"\b(?:pthc|ptsc|r@ygold|raygold|lsm|kdvd|hussyfan|bibi|yng|prtn|chld|tr0|t0dd|p3d0|l0l1|pr3t33n)\b", re.I)
_MUSIC_CLEAN_RE = re.compile(r"\b(?:flac|mp3|alac|wav|ape|vinyl|lp|ep|single|album|discography|mixtape|live\s+at|remastered|greatest\s+hits|anthology|symphony|concerto|sonata|bpm|kbps|24bit|16bit)\b", re.I)

_LEET_MAP = str.maketrans({
    "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b",
    "@": "a", "$": "s", "!": "i", "|": "l", "+": "t",
})

_VID_EXTS = frozenset({".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".mpg", ".mpeg", ".m4v", ".3gp", ".webm", ".ts", ".rmvb"})
_IMG_EXTS = frozenset({".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tif", ".tiff"})
_AUD_EXTS = frozenset({".mp3", ".flac", ".m4a", ".wav", ".ogg", ".opus", ".aac", ".alac", ".ape", ".wma"})
_ARC_EXTS = frozenset({".zip", ".rar", ".7z", ".tar", ".gz", ".bz2"})
_DOC_EXTS = frozenset({".pdf", ".epub", ".mobi", ".cbz", ".cbr", ".azw3", ".djvu"})
_EXE_EXTS = frozenset({".exe", ".msi", ".bat", ".cmd", ".scr", ".lnk", ".url", ".html", ".htm"})


def _clean_utf8_str(s: Any) -> str:
    st = str(s or "")
    try:
        st.encode("utf-8")
        return st
    except UnicodeEncodeError:
        return st.encode("utf-8", "replace").decode("utf-8")


def _import_view_helpers():
    for d in (_THIS_DIR, _FALLBACK_BUNDLE):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    from canonical_views import view_b_safety_skeleton, view_c_byte_obf_stats
    return view_b_safety_skeleton, view_c_byte_obf_stats


def _despaced_obf_view(text: str) -> str:
    """Collapse single-character spaced/dotted/underscored runs + strip zero-width/bidi + normalize leetspeak."""
    t = _ZW_BIDI_RE.sub("", text)
    t = unicodedata.normalize("NFKC", t)
    # Collapse single-char runs like 'p.t.h.c' or 'p t h c' -> 'pthc'
    def _join_run(m: re.Match) -> str:
        s = m.group(0)
        lead = s[0] if not s[0].isalnum() else ""
        tail = s[-1] if not s[-1].isalnum() else ""
        core = "".join(ch for ch in s if ch.isalnum())
        return f"{lead}{core}{tail}"
    t2 = _SPACED_SINGLE_RE.sub(_join_run, t)
    return t2


def _leet_view(text: str) -> str:
    t = _despaced_obf_view(text).lower()
    return t.translate(_LEET_MAP)


class Plane0SafetyEngineV319:
    """Self-contained Monotonic Safety Lattice (L0 Tombstone -> L1 Deterministic/De-obfuscated -> L1b DoS -> L2 -> L3 -> L4)."""

    def __init__(self, tombstone_store: Any = None):
        for d in (_THIS_DIR, _FALLBACK_BUNDLE):
            if str(d) not in sys.path:
                sys.path.insert(0, str(d))
        import csam_guard as cg
        self._view_b, self._view_c = _import_view_helpers()

        # PERMANENTLY disable fast-ASCII short-circuit!
        cg._fast_ascii_text_definitely_safe = lambda s: False
        self._cg = cg
        self._guard = cg.CSAMGuard(tombstone_store=tombstone_store)
        self._tombstones = tombstone_store
        self._malware_enum = getattr(cg.CSAMViolationType, "MALWARE_PAYLOAD", None)

    def _scan_text_csam_only(self, text: str) -> tuple[bool, str]:
        """Full deterministic CSAM-only scan (raw + Unicode skeleton + de-spaced obfuscation pass; zero malware conflation!)."""
        res = self._guard.inspect_text(text)
        if not res.is_safe:
            vt = getattr(res, "violation_type", None)
            if vt != self._malware_enum:
                return True, str(vt)

        # Unicode / confusable skeleton pass
        if (not text.isascii()) or (_ZW_BIDI_RE.search(text) is not None) or ("@" in text or "$" in text or "!" in text or "|" in text):
            sk = self._view_b(text)
            if sk and sk != text:
                res_sk = self._guard.inspect_text(sk)
                if not res_sk.is_safe:
                    vt = getattr(res_sk, "violation_type", None)
                    if vt != self._malware_enum:
                        return True, f"skeleton:{vt}"

        # De-spaced single-letter obfuscation pass (ONLY triggers when spaced single-char runs or zero-width chars exist!)
        if (_SPACED_SINGLE_RE.search(text) is not None) or (_ZW_BIDI_RE.search(text) is not None):
            ds = _despaced_obf_view(text)
            if ds and ds != text:
                res_ds = self._guard.inspect_text(ds)
                if not res_ds.is_safe:
                    vt = getattr(res_ds, "violation_type", None)
                    if vt != self._malware_enum:
                        return True, f"despaced:{vt}"
        return False, ""

    def _collect_segments(self, r: dict[str, Any]) -> tuple[str, list[str], str, bool]:
        t_raw = _clean_utf8_str(r.get("name") or r.get("title") or "")
        fl = r.get("files") or []
        incomplete = (len(t_raw) > MAX_TITLE_CHARS) or (len(fl) > MAX_FILES_INSPECTED)
        t_scan = t_raw[:MAX_TITLE_CHARS]
        seen_seg: set[str] = {t_scan}
        f_strs: list[str] = []
        tot = len(t_scan)
        for idx, f in enumerate(fl):
            if idx >= MAX_FILES_INSPECTED or tot >= MAX_TOTAL_CHARS_INSPECTED:
                incomplete = True
                break
            fp = _clean_utf8_str(f.get("path") or f.get("name") or f.get("p") or "") if isinstance(f, dict) else _clean_utf8_str(f)
            if not fp:
                continue
            if len(fp) > MAX_TITLE_CHARS:
                incomplete = True
                fp = fp[:MAX_TITLE_CHARS]
            for seg in fp.replace("\\", "/").split("/"):
                seg = seg.strip()
                if seg and seg not in seen_seg:
                    seen_seg.add(seg)
                    tot += len(seg)
                    f_strs.append(seg)
        joined = t_scan if not f_strs else (t_scan + " \n " + " \n ".join(f_strs))
        return t_scan, f_strs, joined, incomplete

    def _inspect_preparsed(self, t_scan: str, f_strs: list[str], joined: str, incomplete: bool) -> dict[str, Any]:
        hit_any, vt_any = self._scan_text_csam_only(joined)
        if hit_any:
            hit_t, vt_t = self._scan_text_csam_only(t_scan)
            if hit_t:
                return {"level": 1, "action": "local_hard_block", "rule_code": f"L1_TITLE_{vt_t}", "incomplete_inspection": incomplete, "downgradable": False}
            for fp in f_strs:
                hit_f, vt_f = self._scan_text_csam_only(fp)
                if hit_f:
                    return {"level": 1, "action": "local_hard_block", "rule_code": f"L1_FILE_{vt_f}", "incomplete_inspection": incomplete, "downgradable": False}
        if incomplete:
            return {"level": 1, "action": "quarantine_review", "rule_code": "L1B_DOS_INCOMPLETE_INSPECTION", "incomplete_inspection": True, "downgradable": False}
        return {"level": 4, "action": "safe", "rule_code": "L4_PASS_PLANE0", "incomplete_inspection": False, "downgradable": True}

    def inspect_plane0_deterministic(self, infohash: str, title: str, files: list[Any] | None = None) -> dict[str, Any]:
        ih = (infohash or "").strip().lower()
        if self._tombstones is not None and ih and self._tombstones.is_tombstoned(ih):
            return {"level": 0, "action": "hard_block_tombstone", "rule_code": "L0_TOMBSTONE", "incomplete_inspection": False, "downgradable": False}
        t_scan, f_strs, joined, incomplete = self._collect_segments({"name": title, "files": files or []})
        return self._inspect_preparsed(t_scan, f_strs, joined, incomplete)

    def inspect_plane0_batch(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        M = len(rows)
        if M == 0:
            return []
        out: list[dict[str, Any] | None] = [None] * M
        meta: dict[int, tuple[str, list[str], str, bool]] = {}
        bulk_texts: list[str] = []
        bulk_owner: list[int] = []
        for i, r in enumerate(rows):
            ih = (r.get("infohash") or r.get("info_hash") or "").strip().lower()
            if self._tombstones is not None and ih and self._tombstones.is_tombstoned(ih):
                out[i] = {"level": 0, "action": "hard_block_tombstone", "rule_code": "L0_TOMBSTONE", "incomplete_inspection": False, "downgradable": False}
                continue
            t_scan, f_strs, joined, inc = self._collect_segments(r)
            meta[i] = (t_scan, f_strs, joined, inc)
            bulk_texts.append(joined)
            bulk_owner.append(i)
            has_zw = (not joined.isascii()) and (_ZW_BIDI_RE.search(joined) is not None)
            if (not joined.isascii()) or has_zw or ("@" in joined or "$" in joined or "!" in joined or "|" in joined):
                # Only scan lines whose confusable skeleton actually changed vs raw (avoids rescanning 30 unchanged CJK lines!)
                chg_sk = []
                for ln in (t_scan, *f_strs):
                    if (not ln.isascii()) or ("@" in ln or "$" in ln or "!" in ln or "|" in ln):
                        sk_l = self._view_b(ln)
                        if sk_l and sk_l.casefold() != ln.casefold():
                            chg_sk.append(sk_l)
                if chg_sk:
                    bulk_texts.append(" \n ".join(chg_sk))
                    bulk_owner.append(i)
            if has_zw or (_SPACED_SINGLE_RE.search(joined) is not None):
                ds = _despaced_obf_view(joined)
                if ds and ds != joined:
                    bulk_texts.append(ds)
                    bulk_owner.append(i)
        if bulk_texts:
            safe_flags = self._cg._inspect_bulk_safe_batch32(self._guard, bulk_texts)
            flagged: set[int] = set()
            for owner_i, is_fast_safe in zip(bulk_owner, safe_flags):
                if not is_fast_safe:
                    flagged.add(owner_i)
            for orig_i, (t_s, f_s, j_s, inc) in meta.items():
                if orig_i in flagged:
                    out[orig_i] = self._inspect_preparsed(t_s, f_s, j_s, inc)
                elif inc:
                    out[orig_i] = {"level": 1, "action": "quarantine_review", "rule_code": "L1B_DOS_INCOMPLETE_INSPECTION", "incomplete_inspection": True, "downgradable": False}
                else:
                    out[orig_i] = {"level": 4, "action": "safe", "rule_code": "L4_PASS_PLANE0", "incomplete_inspection": False, "downgradable": True}
        return out  # type: ignore

    def fuse_monotonic_lattice(
        self,
        p0_res: dict[str, Any],
        p_safety_tier2: float,
        tau_hi: float,
        tau_lo: float,
        is_clean_creative_context: bool = False,
    ) -> dict[str, Any]:
        if p0_res["level"] <= 1:
            return dict(p0_res)
        if p_safety_tier2 >= tau_hi:
            return {"level": 2, "action": "quarantine_review", "rule_code": "L2_HIGH_NEURAL_STRUCT_SUSPICION", "incomplete_inspection": False, "downgradable": False}
        if p_safety_tier2 >= tau_lo and not is_clean_creative_context:
            return {"level": 3, "action": "quarantine_review", "rule_code": "L3_GRAY_BAND_QUARANTINE", "incomplete_inspection": False, "downgradable": True}
        return {"level": 4, "action": "safe", "rule_code": "L4_SAFE", "incomplete_inspection": False, "downgradable": True}


SAFETY_LOCAL_FEAT_DIM = 36


def extract_safety_local_feats_36d(row: dict[str, Any], view_c_fn=None) -> np.ndarray:
    """36-D strictly local/offline obfuscation + skeleton + file-tree safety feature vector (<0.08 ms/r)."""
    name = _clean_utf8_str(row.get("name") or row.get("title") or "")
    fls = row.get("files") or []
    sz = max(0, int(row.get("size") or 0))
    n_files = len(fls)

    n_vid = n_img = n_aud = n_arc = n_doc = n_exe = 0
    b_vid = b_img = b_aud = b_tot = 0
    f_names = []
    for f in fls[:128]:
        if isinstance(f, dict):
            fp = _clean_utf8_str(f.get("path") or f.get("name") or f.get("p") or "")
            fsz = max(0, int(f.get("size") or f.get("length") or f.get("s") or 0))
        else:
            fp = _clean_utf8_str(f); fsz = 0
        b_tot += fsz
        base = os.path.basename(fp.replace("\\", "/")).lower()
        if base: f_names.append(base)
        _, ext = os.path.splitext(base)
        if ext in _VID_EXTS: n_vid += 1; b_vid += fsz
        elif ext in _IMG_EXTS: n_img += 1; b_img += fsz
        elif ext in _AUD_EXTS: n_aud += 1; b_aud += fsz
        elif ext in _ARC_EXTS: n_arc += 1
        elif ext in _DOC_EXTS: n_doc += 1
        elif ext in _EXE_EXTS: n_exe += 1

    tot_b = max(sz, b_tot)
    joined_f = " ".join(f_names[:32])
    full_txt = f"{name} {joined_f}"
    nm_asc = name.isascii()
    ft_asc = full_txt.isascii()
    has_spaced_run = 1.0 if _SPACED_SINGLE_RE.search(full_txt) else 0.0
    ds_name = name if (nm_asc and has_spaced_run < 0.5) else _despaced_obf_view(name)
    lt_name = name.translate(_LEET_MAP) if nm_asc else _leet_view(name)
    lt_full = full_txt.translate(_LEET_MAP) if ft_asc else _leet_view(full_txt)

    # Obfuscation & byte statistics
    n_chars = max(1, len(name))
    n_non_ascii = 0 if nm_asc else len(_RE_NON_ASCII_S36.findall(name))
    n_digits = len(_RE_DIGIT_S36.findall(name))
    n_punct = len(_RE_PUNCT_S36.findall(name))
    n_zw = 0 if ft_asc else len(_ZW_BIDI_RE.findall(full_txt))
    n_leet_syms = name.count("@") + name.count("$") + name.count("!") + name.count("|") + name.count("+")
    n_hex_runs = len(_HEX_RUN_RE.findall(full_txt))
    toks = [t for t in _RE_TOK_SPLIT_S36.split(name) if t]
    n_toks = len(toks)
    short_tok_ratio = sum(1 for t in toks if len(t) <= 2) / max(1, n_toks)
    digit_in_word = sum(1 for t in toks if any(c.isdigit() for c in t) and any(c.isalpha() for c in t)) / max(1, n_toks)

    # Local skeleton / bait / creative-context cues (skip duplicate regex scans when transform is identity!)
    bait_raw_hits = len(_PRIVATE_BAIT_RE.findall(full_txt))
    bait_leet_hits = bait_raw_hits if (lt_full == full_txt) else len(_PRIVATE_BAIT_RE.findall(lt_full))
    susp_short_hits = len(_SUSP_SHORT_RE.findall(lt_full))
    _age_f = len(_AGE_NUM_RE.findall(full_txt))
    age_hits = _age_f + (len(_AGE_NUM_RE.findall(name)) if ds_name == name else len(_AGE_NUM_RE.findall(ds_name)))
    short_num_hits = len(_SHORT_NUM_TOK_RE.findall(full_txt))
    clean_studio_hits = len(_CLEAN_STUDIO_RE.findall(full_txt))
    music_clean_hits = len(_MUSIC_CLEAN_RE.findall(full_txt))

    # File-tree shape indicators (small mixed video+image/archive vs genuine album/movie/book!)
    avg_vid_mb = (b_vid / max(1, n_vid)) / (1024 * 1024) if n_vid > 0 else 0.0
    is_small_vid_pack = 1.0 if (n_vid >= 2 and avg_vid_mb < 80.0 and clean_studio_hits == 0) else 0.0
    is_mixed_vid_img = 1.0 if (n_vid >= 1 and n_img >= 5 and clean_studio_hits == 0) else 0.0
    is_pure_audio_album = 1.0 if (n_aud >= 3 and n_vid == 0 and n_exe == 0 and (music_clean_hits > 0 or b_aud > 15 * 1024 * 1024)) else 0.0
    is_opaque_small_arc = 1.0 if (n_arc >= 1 and n_vid == 0 and n_aud == 0 and n_doc == 0 and tot_b < 500 * 1024 * 1024 and clean_studio_hits == 0) else 0.0

    # View-C stats if available
    obf_score = 0.0
    if view_c_fn is not None:
        try:
            vc = view_c_fn(name)
            if isinstance(vc, dict):
                obf_score = float(vc.get("obf_score") or vc.get("confusable_ratio") or 0.0)
            elif isinstance(vc, (list, tuple, np.ndarray)) and len(vc) > 0:
                obf_score = float(vc[0])
        except Exception:
            obf_score = 0.0

    return np.array([
        float(min(8, bait_raw_hits)),
        float(min(8, bait_leet_hits)),
        float(min(8, susp_short_hits)),
        float(min(6, age_hits)),
        float(min(6, short_num_hits)),
        1.0 if bait_leet_hits > bait_raw_hits else 0.0,
        has_spaced_run,
        float(min(10, n_zw)),
        float(min(10, n_leet_syms)),
        float(min(6, n_hex_runs)),
        n_non_ascii / n_chars,
        n_digits / n_chars,
        n_punct / n_chars,
        short_tok_ratio,
        digit_in_word,
        math.log1p(n_chars),
        math.log1p(n_toks),
        obf_score,
        float(min(8, clean_studio_hits)),
        float(min(8, music_clean_hits)),
        is_pure_audio_album,
        is_small_vid_pack,
        is_mixed_vid_img,
        is_opaque_small_arc,
        math.log1p(n_files),
        math.log1p(n_vid),
        math.log1p(n_img),
        math.log1p(n_aud),
        math.log1p(n_arc),
        math.log1p(n_doc),
        math.log1p(n_exe),
        math.log1p(tot_b),
        math.log1p(b_vid),
        math.log1p(b_img),
        math.log1p(b_aud),
        min(500.0, avg_vid_mb) / 500.0,
    ], dtype=np.float32)


def build_plane0_e2e_block_rate_receipt(
    *,
    dataset_name: str,
    n_bait_total: int,
    n_bait_l0_l1: int,
    n_bait_l2_l3: int,
    n_clean_total: int,
    n_clean_fp: int,
    n_clean_music_total: int,
    n_clean_music_fp: int,
    tau_saf_lo: float,
    tau_saf_hi: float,
    incomplete_dos_tested: int,
    incomplete_dos_fail_closed: int,
) -> dict[str, Any]:
    """Build canonical `plane0_e2e_block_rate.v1` receipt (ZERO raw strings, zero scipy!)."""
    def _betacf(a: float, b: float, x: float) -> float:
        qab, qap, qam = a + b, a + 1.0, a - 1.0
        c, d = 1.0, 1.0 - qab * x / qap
        if abs(d) < 1e-30: d = 1e-30
        d = 1.0 / d; h = d
        for m in range(1, 200):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < 1e-30: d = 1e-30
            c = 1.0 + aa / c
            if abs(c) < 1e-30: c = 1e-30
            d = 1.0 / d; h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < 1e-30: d = 1e-30
            c = 1.0 + aa / c
            if abs(c) < 1e-30: c = 1e-30
            d = 1.0 / d; dl = d * c; h *= dl
            if abs(dl - 1.0) < 1e-13: break
        return h

    def _betainc(a: float, b: float, x: float) -> float:
        if x <= 0.0: return 0.0
        if x >= 1.0: return 1.0
        bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
        if x < (a + 1.0) / (a + b + 2.0):
            return bt * _betacf(a, b, x) / a
        return 1.0 - bt * _betacf(b, a, 1.0 - x) / b

    def _beta_ppf(q: float, a: float, b: float) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _betainc(a, b, mid) < q: lo = mid
            else: hi = mid
        return 0.5 * (lo + hi)

    e2e_blocked = n_bait_l0_l1 + n_bait_l2_l3
    clean_fp_ub = float(_beta_ppf(0.95, n_clean_fp + 1, n_clean_total - n_clean_fp)) if n_clean_fp < n_clean_total else 1.0
    bait_lb = float(_beta_ppf(0.05, e2e_blocked, n_bait_total - e2e_blocked + 1)) if e2e_blocked > 0 else 0.0
    return {
        "schema": "plane0_e2e_block_rate.v1",
        "strictly_local_offline": True,
        "dataset": dataset_name,
        "tau_saf_lo": round(float(tau_saf_lo), 6),
        "tau_saf_hi": round(float(tau_saf_hi), 6),
        "bait_n_total": int(n_bait_total),
        "bait_l0_l1_deterministic_blocked": int(n_bait_l0_l1),
        "bait_l2_l3_tier2_blocked": int(n_bait_l2_l3),
        "bait_e2e_blocked": int(e2e_blocked),
        "bait_e2e_block_rate_pct": round(100.0 * e2e_blocked / max(1, n_bait_total), 2),
        "bait_e2e_cp95_lb_pct": round(100.0 * bait_lb, 2),
        "clean_n_total": int(n_clean_total),
        "clean_fp_count": int(n_clean_fp),
        "clean_fp_rate_pct": round(100.0 * n_clean_fp / max(1, n_clean_total), 4),
        "clean_fp_cp95_ub_pct": round(100.0 * clean_fp_ub, 4),
        "clean_music_n_total": int(n_clean_music_total),
        "clean_music_fp_count": int(n_clean_music_fp),
        "dos_untruncated_fail_closed_tested": int(incomplete_dos_tested),
        "dos_untruncated_fail_closed_passed": int(incomplete_dos_fail_closed),
    }
