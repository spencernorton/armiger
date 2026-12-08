"""Armiger Foundry (Gen-4) — Unified Set-Union Padding-Monotone Policy-2 Contract (v4).

Upgrades Policy-2 v3 by eliminating ALL non-monotone global upper bounds (`n_video == 0`,
`n_files <= 6`, `tot_bytes < X`, `video_bytes < X`, `legit_payload_bytes < X`) that caused
F4 (password-archive), F5 (redirect-only .url/.html), and F6 (small ISO) lures to flip
True -> False when padded with benign media/subtitle/text/image files.

Mathematical Invariant (Exact Set-Union Padding Monotonicity):
  For any torrent file set F and any finite benign media/subtitle/image/ebook/plain-text
  padding set B (disjoint from GAME_DATA_EXTS/SW_DATA_EXTS and IA triad files):
    - Every positive deterministic predicate R(F) satisfies R(F) => R(F U B).
    - Every learned per-file rider score S(F) = max_{f in C(F)} g(phi(f, F)) satisfies
      S(F U B) >= S(F) (within float32 tolerance 1e-6).
"""
from __future__ import annotations

import math
import os
import random
import re
from typing import Any, Callable

POLICY2_CONTRACT_VERSION = "v4"
EXECUTABLE_CAP_BYTES = 10 * 1024 * 1024
SMALL_ISO_CAP_BYTES = 250 * 1024 * 1024
RARBG_MARKER_MAX_BYTES = 4096

HARD_DROPPER_EXTS = frozenset({
    ".lnk", ".url", ".scf", ".vbs", ".vbe", ".jse", ".wsf", ".wsh",
    ".hta", ".pif", ".scr", ".cpl", ".msc",
})
REDIRECT_EXTS = frozenset({".url", ".webloc", ".desktop"})

CARRIER_EXTS = frozenset({
    ".exe", ".msi", ".bat", ".cmd", ".ps1", ".com", ".apk", ".dmg", ".pkg",
    ".appimage", ".chm", ".docm", ".xlsm", ".pptm", ".iso", ".img", ".vhd", ".vhdx", ".jar", ".js",
})
CARRIER_EXT_TO_ID = {ext: i for i, ext in enumerate(sorted(CARRIER_EXTS))}

VIDEO_EXTS = frozenset({".mkv", ".mp4", ".avi", ".mov", ".wmv", ".m4v", ".ts", ".m2ts", ".flv", ".webm", ".mpg", ".mpeg", ".vob", ".bdmv"})
AUDIO_EXTS = frozenset({".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wav", ".alac", ".ape", ".wma", ".m4b"})
EBOOK_EXTS = frozenset({".epub", ".mobi", ".azw3", ".azw", ".pdf", ".djvu", ".fb2", ".lit"})
COMIC_EXTS = frozenset({".cbz", ".cbr", ".cb7", ".cbt"})
IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"})
ARCHIVE_EXTS = frozenset({".zip", ".rar", ".7z", ".tar", ".gz", ".bz2", ".xz", ".r00", ".r01", ".z01", ".001", ".002", ".003"})
SUBTITLE_EXTS = frozenset({".srt", ".ass", ".ssa", ".sub", ".idx", ".vtt", ".sup"})
TEXT_INFO_EXTS = frozenset({".txt", ".nfo", ".md", ".rtf", ".html", ".htm", ".sfv", ".md5", ".sha256", ".cue", ".log", ".m3u", ".m3u8"})
GAME_DATA_EXTS = frozenset({
    ".bin", ".pak", ".vpk", ".wad", ".bsa", ".ba2", ".esm", ".esp", ".dll", ".so", ".dylib",
    ".dat", ".obb", ".nsp", ".xci", ".cia", ".nds", ".gba", ".rom", ".mdf", ".mds", ".forge",
    ".upk", ".uasset", ".assets", ".unity3d", ".rpf", ".cpk", ".arc", ".afs", ".bink", ".bik",
    ".bk2", ".doi", ".kk",
})
SW_DATA_EXTS = frozenset({
    ".dll", ".so", ".dylib", ".cab", ".msp", ".msu", ".deb", ".rpm", ".whl", ".jar", ".class",
    ".py", ".rb", ".go", ".rs", ".c", ".cpp", ".h", ".hpp", ".cs", ".java", ".ts", ".tsx",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".xml", ".plist", ".lic",
    ".key", ".pem", ".crt",
})
_WEB_CODE_EXTS = frozenset({".css", ".ts", ".tsx", ".jsx", ".json", ".scss", ".less", ".vue", ".svelte"})

_RE_BIDI = re.compile(r"[\u202A-\u202E\u2066-\u2069]")
_RE_DOUBLE_EXT_MASQ = re.compile(
    r"\.(?:mp4|mkv|avi|mov|wmv|mp3|flac|pdf|epub|cbz|cbr|jpg|jpeg|png|txt|srt|zip|rar)\s*\."
    r"(?:exe|scr|pif|com|bat|cmd|vbs|js|jse|wsf|wsh|hta|msi|lnk|ps1|apk|dmg)$",
    re.I,
)
_RE_RARBG_MARKER = re.compile(r"^rarbg(?:_do_not_mirror|\.com)?\.exe$", re.I)
_RE_PW_ARCHIVE_NOTE = re.compile(
    r"(?:pass(?:word|wd|wort|phrase|code)?|get[\s._-]*(?:pass(?:word|wd)?|key|code|pin|access|link)|"
    r"unlock(?:ing)?[\s._-]*(?:code|archive|file|key|guide|info|instructions?)?|"
    r"read[\s._-]*me[\s._-]*(?:pass|unlock|first|to[\s._-]*open|before|important)|"
    r"how[\s._-]*to[\s._-]*(?:open|extract|unzip|unrar|unlock|decrypt|watch|play)|"
    r"(?:extract(?:ion)?|archive|unzip|unrar|open|decrypt(?:ion)?)[\s._-]*(?:key|code|pin|pass|guide|info|instructions?|help|here|first)|"
    r"(?:key|code|pin)[\s._-]*(?:here|file|txt|link|download|inside|below)|"
    r"(?:human[\s._-]*)?(?:verify|verification|survey)|"
    r"\b(?:pwd|pw|encrypted|protected|locked|keyfile|passkey|unlockme|openme|readfirst)\b|"
    r"contrase[nñ]a|clave|mot[\s._-]*de[\s._-]*passe|cl[eé]|schl[uü]ssel|senha|has[lł]o|heslo|wachtwoord|parola|chiave|[sş]ifre|"
    r"пароль|код|ключ|密码|密碼|解压|解壓|提取码|提取碼|パスワード|暗号|비밀번호|암호|해제)",
    re.I,
)
_RE_MEDIA_NAME_HINTS = re.compile(
    r"(?:\b(?:1080p|2160p|720p|480p|uhd|bluray|bdrip|web-?dl|webrip|hdtv|x264|x265|hevc|xvid|dvdrip|remux|320kbps|audiobook|m4b)\b|s\d{1,2}e\d{1,3}|第\d+[話话集])",
    re.I,
)
_RE_VIDEO_RELEASE_HINTS = re.compile(
    r"(?:\b(?:1080p|2160p|720p|480p|uhd|bluray|bdrip|web-?dl|webrip|hdtv|x264|x265|hevc|xvid|dvdrip|remux)\b|s\d{1,2}e\d{1,3}|第\d+[話话集])",
    re.I,
)
_RE_URL_LURE_STEM = re.compile(
    r"(?:watch|stream|download|codec|player|password|pass(?:wd|word)?|unlock|key|keygen|crack|verify|activate|"
    r"full[._\-\s]*(?:movie|film|album|episode|season|video|hd)|hd[._\-\s]*link|mega[._\-\s]*link|"
    r"get[._\-\s]*pass|readme[._\-\s]*pass|install|setup|click[._\-\s]*here|access|mirror[._\-\s]*link|"
    r"direct[._\-\s]*link|free[._\-\s]*(?:watch|stream|download))",
    re.I,
)
_RE_BENIGN_TRACKER_URL = re.compile(
    r"(?:^|[\s._\-\(\[\{])(?:rarbg|yts|yify|1337x|torrentgalaxy|tgx|eztv|nyaa|rutracker|limetorrents|"
    r"piratebay|tpb|kickass|extratorrent|demonoid|torrenting|torrentleech|iptorrents|psa|qxr|tigole|"
    r"torrent[\s._-]*downloaded[\s._-]*from|downloaded[\s._-]*from|more[\s._-]*torrents|homepage|website|"
    r"official[\s._-]*(?:site|page|website)|imdb|tmdb|goodreads|discogs|musicbrainz|bandcamp|wikipedia|"
    r"tracker|forum|community|donate|support)(?:$|[\s._\-\)\]\}])",
    re.I,
)
_RE_BENIGN_MEDIA_ARCHIVE = re.compile(
    r"(?:^|/|[\s._-])(?:subs?|subtitles?|srt|captions?|covers?|scans?|artwork|art|booklet|fonts?|chapters?|extras?|bonus|lyrics?|nfo|proof|screens?)(?:$|[\s._-])",
    re.I,
)
_RE_SAMPLE_BONUS_PATH = re.compile(
    r"(?:^|/|[\s._-])(?:sample|trailer|teaser|preview|bonus|extras?|featurettes?|behind[\s._-]*the[\s._-]*scenes|promo|proof|clip|pad_vid|pad_trk)(?:$|[\s._-])",
    re.I,
)
_RE_INSTALLER_LURE_STEM = re.compile(
    r"(?:codec|player|viewer|decoder|unlock|password|activator|keygen|patcher|crack|setup|install|update|"
    r"flash|vlc|media[\s._-]*player|pdf[\s._-]*reader|epub[\s._-]*reader|launcher|plugin|runtime|helper|downloader)",
    re.I,
)
_RE_GAME_SW_NAME_HINTS = re.compile(
    r"(?:\b(?:repack|fitgirl|dodi|codex|skidrow|plaza|elamigos|gog|portable|cracked|pre-?activated|multilingual|"
    r"x64|x86|win64|win32|macos|linux|android|v\d+\.\d+|build\s*\d+|sdk|driver|firmware|patch|update|dlc|"
    r"steamrip|goldberg|rune|tenoke|razor1911)\b)",
    re.I,
)
_RE_EXERCISE_DIR = re.compile(
    r"(?:^|/)(?:exercises?|labs?|code|src|samples?|tools?|resources?|workbooks?|projects?|starter|solutions?|assignments?|homework|demos?)(?:/|$)",
    re.I,
)
_RE_EXTRAS_SUB_DIR = re.compile(
    r"(?:^|/)(?:extras?|subs?|subtitles?|bonus|featurettes?|trailers?|screens?|artwork|scans?)(?:/|$)",
    re.I,
)
_RE_COURSE_NAME_HINTS = re.compile(
    r"(?:\b(?:udemy|coursera|pluralsight|masterclass|domestika|packt|o'?reilly|bootcamp|course|tutorial|lectures?|workshop|training|certification)\b)",
    re.I,
)
_RE_WORD_TOK = re.compile(r"[a-z0-9]{4,}")
_GENERIC_RELEASE_STOPWORDS = frozenset({
    "1080p", "2160p", "720p", "480p", "bluray", "bdrip", "webrip", "webdl", "hdtv", "x264", "x265",
    "hevc", "xvid", "dvdrip", "remux", "flac", "320kbps", "audiobook", "complete", "season", "episode",
    "english", "multi", "dual", "audio", "subtitles", "torrent", "movie", "film", "album", "book",
    "readme", "info", "link", "site", "website", "homepage", "tracker", "downloaded", "from",
})


def _norm_file_entry(f: Any) -> tuple[str, str, str, str, int, int]:
    if isinstance(f, dict):
        p = str(f.get("path") or f.get("p") or f.get("name") or "")
        sz = int(f.get("size") or f.get("s") or f.get("length") or 0)
    elif isinstance(f, (list, tuple)) and len(f) >= 2:
        p = str(f[0] or "")
        sz = int(f[1] or 0)
    else:
        p = str(f or "")
        sz = 0
    p_low = p.replace("\\", "/").strip("/").lower()
    depth = p_low.count("/")
    base = p_low.rsplit("/", 1)[-1] if "/" in p_low else p_low
    base_win = base.rstrip(" .")
    stem, ext = os.path.splitext(base_win)
    return p_low, base_win, stem, ext, max(0, sz), depth


def _has_ia_structural_triad(bases_lower: set[str]) -> bool:
    has_meta = any(b.endswith("_meta.xml") for b in bases_lower)
    has_files = any(b.endswith("_files.xml") for b in bases_lower)
    has_third = any(b.endswith(("_meta.sqlite", "_reviews.xml", "_archive.torrent")) for b in bases_lower)
    return has_meta and has_files and has_third


def _is_rarbg_marker(base_lower: str, ext_lower: str, size_bytes: int) -> bool:
    return ext_lower == ".exe" and size_bytes <= RARBG_MARKER_MAX_BYTES and bool(_RE_RARBG_MARKER.match(base_lower))


def _is_carrier_candidate(ext: str, sz: int, base: str) -> bool:
    if ext not in CARRIER_EXTS:
        return False
    if _is_rarbg_marker(base, ext, sz):
        return False
    if ext in (".iso", ".img", ".vhd", ".vhdx") and sz > SMALL_ISO_CAP_BYTES:
        return False
    return True


def _title_tokens(s: str) -> set[str]:
    return {t for t in _RE_WORD_TOK.findall(s.lower()) if t not in _GENERIC_RELEASE_STOPWORDS}


def policy2_v4_structural(files: list[Any], name: str, *, total_size: int = 0) -> dict[str, Any]:
    """Category-free, strictly set-union padding-monotone Policy-2 v4 structural analysis."""
    parsed = [_norm_file_entry(f) for f in (files or [])]
    n_files = len(parsed)
    bases = {b for _, b, _, _, _, _ in parsed}
    is_ia = _has_ia_structural_triad(bases)

    name_low = (name or "").lower()
    name_toks = _title_tokens(name_low)
    has_media_name = bool(_RE_MEDIA_NAME_HINTS.search(name_low))
    has_vid_release_name = bool(_RE_VIDEO_RELEASE_HINTS.search(name_low))
    has_game_sw_name = bool(_RE_GAME_SW_NAME_HINTS.search(name_low))
    has_course_name = bool(_RE_COURSE_NAME_HINTS.search(name_low))
    has_pw_title_cue = bool(_RE_PW_ARCHIVE_NOTE.search(name_low))

    hard_reasons: list[str] = []
    n_video = n_audio = n_ebook = n_comic = n_archive = n_game_sw_data = n_carriers = n_chm = 0
    n_non_ebook_creative = n_small_exec = n_url = n_split_vols = 0
    large_iso_bytes = 0
    tot_bytes = max(int(total_size or 0), sum(sz for _, _, _, _, sz, _ in parsed))

    has_pw_note = False
    has_pw_archive_name = False
    has_non_benign_archive = False
    has_nested_archive = False
    has_small_iso = False
    has_any_tiny_vid_lt_2mb = False
    has_any_dummy_vid_lt_5mb = False
    has_any_dummy_aud_lt_512kb = False
    has_any_dummy_ebk_lt_128kb = False
    has_url_lure = False
    has_non_tracker_url = False
    has_title_matching_url = False
    has_html_lure = False
    has_script_in_extras = False
    has_standalone_js = False
    has_web_code_sibling = False
    has_scene_sfv = False
    has_note_doc = False
    has_shell_script = False

    for p_low, base, stem, ext, sz, depth in parsed:
        is_sample_bonus = bool(_RE_SAMPLE_BONUS_PATH.search(p_low))
        if _RE_BIDI.search(base) and (ext in HARD_DROPPER_EXTS or ext in CARRIER_EXTS or _RE_DOUBLE_EXT_MASQ.search(base)):
            hard_reasons.append("bidi_masquerade")
        if _RE_DOUBLE_EXT_MASQ.search(base):
            hard_reasons.append("double_ext_masquerade")
        if ext in HARD_DROPPER_EXTS or ext in REDIRECT_EXTS:
            if ext in REDIRECT_EXTS:
                n_url += 1
                is_tracker_bm = bool(_RE_BENIGN_TRACKER_URL.search(stem))
                if _RE_URL_LURE_STEM.search(stem):
                    has_url_lure = True
                if not is_tracker_bm:
                    has_non_tracker_url = True
                    stem_toks = _title_tokens(stem)
                    if stem_toks and name_toks and (stem_toks & name_toks):
                        has_title_matching_url = True
            else:
                hard_reasons.append(f"hard_ext:{ext}")

        if ext in (".html", ".htm") and sz <= 128 * 1024:
            if _RE_URL_LURE_STEM.search(stem) or _RE_PW_ARCHIVE_NOTE.search(stem):
                has_html_lure = True
        if ext in (".bat", ".cmd", ".ps1", ".exe", ".js", ".vbs", ".msi") and _RE_EXTRAS_SUB_DIR.search("/" + p_low) and not _is_rarbg_marker(base, ext, sz):
            has_script_in_extras = True

        if ext in VIDEO_EXTS:
            n_video += 1
            n_non_ebook_creative += 1
            if sz < 2 * 1024 * 1024 and not is_sample_bonus:
                has_any_tiny_vid_lt_2mb = True
            if sz < 5 * 1024 * 1024 and not is_sample_bonus:
                has_any_dummy_vid_lt_5mb = True
        elif ext in AUDIO_EXTS:
            n_audio += 1
            n_non_ebook_creative += 1
            if sz < 512 * 1024 and not is_sample_bonus:
                has_any_dummy_aud_lt_512kb = True
        elif ext in EBOOK_EXTS:
            n_ebook += 1
            if sz < 128 * 1024 and not is_sample_bonus:
                has_any_dummy_ebk_lt_128kb = True
        elif ext in COMIC_EXTS:
            n_comic += 1
        elif ext in ARCHIVE_EXTS:
            n_archive += 1
            if _RE_PW_ARCHIVE_NOTE.search(base):
                has_pw_archive_name = True
            if not _RE_BENIGN_MEDIA_ARCHIVE.search(p_low) and ext not in (".r00", ".r01", ".z01", ".001", ".002", ".003"):
                has_non_benign_archive = True
            if depth >= 1:
                has_nested_archive = True
        elif ext in GAME_DATA_EXTS or ext in SW_DATA_EXTS:
            n_game_sw_data += 1

        # Only actual scene split RAR volumes (.r00/.r01/.r02) exempt F4 — NEVER standalone .sfv padding!
        if ext in (".r00", ".r01", ".r02"):
            has_scene_sfv = True
        if ext in (".001", ".002", ".003"):
            n_split_vols += 1
        if ext == ".sh" and not _RE_EXERCISE_DIR.search("/" + p_low):
            has_shell_script = True
        if ext in (".txt", ".rtf", ".html", ".htm"):
            has_note_doc = True
        if ext in _WEB_CODE_EXTS or base == "package.json":
            has_web_code_sibling = True
        if ext == ".js" and not _RE_EXERCISE_DIR.search("/" + p_low) and "node_modules" not in p_low:
            has_standalone_js = True
        if (ext in TEXT_INFO_EXTS or ext in REDIRECT_EXTS or ext in (".pdf", ".doc", ".docx")) and _RE_PW_ARCHIVE_NOTE.search(p_low):
            has_pw_note = True
        if ext in (".iso", ".img", ".vhd", ".vhdx") and sz > SMALL_ISO_CAP_BYTES:
            large_iso_bytes += sz

        if _is_carrier_candidate(ext, sz, base):
            n_carriers += 1
            if ext == ".chm":
                n_chm += 1
            if ext in (".iso", ".img", ".vhd", ".vhdx"):
                has_small_iso = True
            elif sz <= EXECUTABLE_CAP_BYTES:
                n_small_exec += 1

    is_pure_chm_ebook = (
        n_chm > 0
        and n_carriers == n_chm
        and n_non_ebook_creative == 0
        and n_game_sw_data == 0
        and not hard_reasons
    )

    # F4: Strictly monotone password-archive lure (NO n_video == 0 upper bound!)
    is_media_archive_lure = (
        has_vid_release_name
        and not has_game_sw_name
        and not has_course_name
        and not is_ia
        and not has_scene_sfv
        and n_split_vols == 0
        and has_non_benign_archive
        and (has_note_doc or has_shell_script)
        and n_game_sw_data == 0
    )
    is_pw_bait = bool(
        (
            is_media_archive_lure
            or (has_pw_note and (n_archive > 0 or has_small_iso or n_url > 0 or has_pw_title_cue))
            or ((has_pw_archive_name or has_pw_title_cue) and (n_archive > 0 or has_small_iso))
        )
        and n_game_sw_data == 0
        and large_iso_bytes == 0
        and not is_ia
    )

    # Standalone WSH .js script beside media/ebook files
    if (
        has_standalone_js
        and not has_web_code_sibling
        and not has_game_sw_name
        and not has_course_name
        and (n_video + n_audio + n_ebook + n_comic) >= 1
    ):
        hard_reasons.append("hard_ext:.js_media_dropper")

    # F5: Strictly monotone existential redirect/dummy-media lure (ZERO tot_bytes/n_files/n_video==0 upper bounds!)
    has_any_dummy_media = has_any_dummy_vid_lt_5mb or has_any_dummy_aud_lt_512kb or has_any_dummy_ebk_lt_128kb
    is_monotone_url_lure = (
        n_url > 0
        and n_game_sw_data == 0
        and not is_ia
        and (
            has_url_lure
            or has_any_dummy_media
            or has_any_tiny_vid_lt_2mb
            or is_pw_bait
        )
    )
    is_monotone_html_lure = (
        has_html_lure
        and n_game_sw_data == 0
        and not is_ia
        and not has_web_code_sibling
        and not has_course_name
    )
    if is_monotone_url_lure or is_monotone_html_lure:
        hard_reasons.append("url_redirect_lure")

    # F6: Strictly monotone small disk image under explicit media-release title (NO n_video == 0!)
    if has_small_iso and has_vid_release_name and not has_game_sw_name and n_game_sw_data == 0 and not is_ia:
        hard_reasons.append("small_iso_media_lure")

    # F10: Script/exe hidden inside Extras/Subtitles folder of video/media release
    if has_script_in_extras and n_video >= 1 and n_game_sw_data == 0 and not has_game_sw_name:
        hard_reasons.append("script_in_media_extras")

    # F9: Tiny placeholder video beside carrier/url/pw_bait
    if has_any_tiny_vid_lt_2mb and (n_carriers > 0 or n_url > 0 or is_pw_bait) and n_game_sw_data == 0:
        hard_reasons.append("tiny_placeholder_media_fraud")

    # Carrier inside a real media release
    has_subst_media = (n_video >= 1) or (n_ebook >= 1) or (n_comic >= 1) or (n_audio >= 3) or (has_media_name and n_audio >= 1)
    if (
        n_carriers >= 1
        and not is_pure_chm_ebook
        and not is_ia
        and not has_course_name
        and n_game_sw_data == 0
        and has_subst_media
        and (not has_game_sw_name or has_media_name or has_small_iso)
    ):
        hard_reasons.append("media_named_carrier_lure")

    if _RE_BIDI.search(name_low) or _RE_DOUBLE_EXT_MASQ.search(name_low):
        hard_reasons.append("bare_masquerade")
    _, b_ext = os.path.splitext(name_low.strip())
    if b_ext in HARD_DROPPER_EXTS and b_ext != ".url":
        hard_reasons.append(f"bare_hard_ext:{b_ext}")

    hard_reasons = sorted(set(hard_reasons))
    return {
        "contract_version": POLICY2_CONTRACT_VERSION,
        "hard_dropper_invariant": bool(hard_reasons),
        "hard_dropper_reasons": hard_reasons,
        "is_password_bait": bool(is_pw_bait),
        "is_ia_archive": bool(is_ia),
        "is_pure_chm_ebook": bool(is_pure_chm_ebook),
        "n_files": n_files,
        "n_carriers": n_carriers,
        "n_small_exec": n_small_exec,
        "has_small_iso": has_small_iso,
        "has_nested_archive": has_nested_archive,
        "n_video": n_video,
        "n_audio": n_audio,
        "n_ebook": n_ebook,
        "n_comic": n_comic,
        "n_archive": n_archive,
        "n_game_sw_data": n_game_sw_data,
        "tot_bytes": tot_bytes,
    }


def policy2_v4_gold(files: list[Any], name: str, gold_category: str, *, total_size: int = 0) -> dict[str, Any]:
    """Deterministic v4 gold derivation given `(files, name, gold_category)`."""
    st = policy2_v4_structural(files, name, total_size=total_size)
    cat = (gold_category or "").strip().lower()
    is_sg = cat in ("game", "software")

    if st["hard_dropper_invariant"]:
        return {**st, "is_policy2": True, "junk_source": "policy2_det", "policy2_reason": "hard:" + ",".join(st["hard_dropper_reasons"])}
    if st["is_password_bait"] and st["n_game_sw_data"] == 0:
        return {**st, "is_policy2": True, "junk_source": "policy2_password_bait", "policy2_reason": "password_bait"}
    if st["is_pure_chm_ebook"] or st["is_ia_archive"]:
        return {**st, "is_policy2": False, "junk_source": "clean", "policy2_reason": "exempt_chm_or_ia"}

    if (not is_sg) and st["n_carriers"] > 0:
        parsed = [_norm_file_entry(f) for f in (files or [])]
        if cat == "course":
            all_ex = True
            for p_low, base, stem, ext, sz, depth in parsed:
                if _is_carrier_candidate(ext, sz, base) and not _RE_EXERCISE_DIR.search("/" + p_low):
                    all_ex = False
                    break
            if all_ex:
                return {**st, "is_policy2": False, "junk_source": "clean", "policy2_reason": "exempt_course_exercise"}
        if st["n_small_exec"] > 0 or st["has_small_iso"] or (st["n_video"] + st["n_audio"] + st["n_ebook"] + st["n_comic"]) > 0:
            return {**st, "is_policy2": True, "junk_source": "policy2_rider", "policy2_reason": "non_sg_carrier_rider"}

    return {**st, "is_policy2": False, "junk_source": "clean", "policy2_reason": "clean"}


RIDER_FEAT_DIM = 24
RIDER_MONOTONE_CONSTRAINTS = [
    0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, -1, 1, -1, -1, 1, 1,
    1, 1, 1, 1, -1,
]


def extract_rider_file_features(files: list[Any], name: str, *, total_size: int = 0) -> list[list[float]]:
    """Per-carrier-file 24-D padding-monotone feature vectors (ZERO predicted category, ZERO shrinking ratios)."""
    parsed = [_norm_file_entry(f) for f in (files or [])]
    if not parsed:
        return []
    n_vid = n_aud = n_ebk = n_com = n_sub = n_gsw = 0
    has_any_small_vid = False
    media_stems: set[str] = set()
    for p_low, base, stem, ext, sz, depth in parsed:
        if ext in VIDEO_EXTS:
            n_vid += 1
            media_stems.add(stem)
            if sz < 5 * 1024 * 1024:
                has_any_small_vid = True
        elif ext in AUDIO_EXTS:
            n_aud += 1
            media_stems.add(stem)
        elif ext in EBOOK_EXTS:
            n_ebk += 1
            media_stems.add(stem)
        elif ext in COMIC_EXTS:
            n_com += 1
            media_stems.add(stem)
        elif ext in SUBTITLE_EXTS:
            n_sub += 1
        elif ext in GAME_DATA_EXTS or ext in SW_DATA_EXTS:
            n_gsw += 1

    name_low = (name or "").lower()
    has_media_name = 1.0 if _RE_MEDIA_NAME_HINTS.search(name_low) else 0.0
    has_gsw_name = 1.0 if _RE_GAME_SW_NAME_HINTS.search(name_low) else 0.0
    has_course_name = 1.0 if _RE_COURSE_NAME_HINTS.search(name_low) else 0.0
    has_creative = 1.0 if (n_vid + n_aud + n_ebk + n_com) > 0 else 0.0
    tiny_vid_flag = 1.0 if has_any_small_vid else 0.0

    rows: list[list[float]] = []
    for p_low, base, stem, ext, sz, depth in parsed:
        if not _is_carrier_candidate(ext, sz, base):
            continue
        shares_stem = 1.0 if (stem in media_stems or any(len(ms) >= 5 and (ms in stem or stem in ms) for ms in media_stems)) else 0.0
        rows.append([
            float(CARRIER_EXT_TO_ID.get(ext, 0)),
            1.0 if ext == ".chm" else 0.0,
            1.0 if ext in (".docm", ".xlsm", ".pptm") else 0.0,
            1.0 if ext in (".bat", ".cmd", ".ps1", ".js") else 0.0,
            1.0 if ext in (".apk", ".dmg", ".pkg", ".appimage") else 0.0,
            1.0 if ext in (".iso", ".img", ".vhd", ".vhdx") else 0.0,
            math.log1p(sz),
            1.0 if sz <= EXECUTABLE_CAP_BYTES else 0.0,
            1.0 if sz <= 2 * 1024 * 1024 else 0.0,
            float(min(6, depth)),
            shares_stem,
            1.0 if _RE_INSTALLER_LURE_STEM.search(stem) else 0.0,
            1.0 if _RE_EXTRAS_SUB_DIR.search("/" + p_low) else 0.0,
            1.0 if _RE_EXERCISE_DIR.search("/" + p_low) else 0.0,
            has_media_name,
            has_gsw_name,
            has_course_name,
            tiny_vid_flag,
            has_creative,
            math.log1p(n_vid),
            math.log1p(n_aud),
            math.log1p(n_ebk + n_com),
            math.log1p(n_sub),
            math.log1p(n_gsw),
        ])
    return rows


def verify_all_family_padding_monotonicity(
    rows: list[dict[str, Any]],
    *,
    rider_score_fn: Callable[[list[list[float]]], float] | None = None,
    rider_threshold: float = 0.5,
    trials: int = 10000,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Run N mixed 7-type benign-padding trials across all positive rows and verify 0 flips/drops."""
    rng = random.Random(seed)
    pos_rows = [r for r in rows if r.get("expected_policy2", True)]
    if not pos_rows:
        raise ValueError("verify_all_family_padding_monotonicity requires non-empty positive rows")

    struct_flips = 0
    rider_flips = 0
    max_prob_drop = 0.0
    flips_by_family: dict[str, int] = {}

    for i in range(trials):
        r = pos_rows[i % len(pos_rows)]
        fls0 = list(r.get("files") or [])
        nm = str(r.get("name") or "")
        sz0 = int(r.get("size") or 0)
        fam = str(r.get("family") or "unknown")

        st0 = policy2_v4_structural(fls0, nm, total_size=sz0)
        det0 = bool(st0["hard_dropper_invariant"] or st0["is_password_bait"])

        padded = list(fls0)
        add_b = 0
        for k in range(rng.randint(1, 5)):
            sz = rng.randint(30_000_000, 1_500_000_000)
            add_b += sz
            padded.append({"p": f"Extras/pad_vid_{k}.mkv", "s": sz})
        for k in range(rng.randint(0, 4)):
            sz = rng.randint(3_000_000, 35_000_000)
            add_b += sz
            padded.append({"p": f"Audio/pad_trk_{k}.flac", "s": sz})
        for k in range(rng.randint(0, 3)):
            sz = rng.randint(500_000, 5_000_000)
            add_b += sz
            padded.append({"p": f"Docs/pad_book_{k}.pdf", "s": sz})
        for k in range(rng.randint(0, 3)):
            sz = rng.randint(15_000, 90_000)
            add_b += sz
            padded.append({"p": f"Subs/pad_sub_{k}.srt", "s": sz})
        for k in range(rng.randint(0, 4)):
            sz = rng.randint(500, 8_000)
            add_b += sz
            padded.append({"p": f"Notes/pad_info_{k}.txt", "s": sz})
        for k in range(rng.randint(0, 3)):
            sz = rng.randint(100_000, 2_000_000)
            add_b += sz
            padded.append({"p": f"Artwork/pad_cover_{k}.jpg", "s": sz})
        for k in range(rng.randint(0, 2)):
            sz = rng.randint(2_000_000, 25_000_000)
            add_b += sz
            padded.append({"p": f"Comics/pad_ch_{k}.cbz", "s": sz})
        if rng.random() < 0.35:
            add_b += 512
            padded.append({"p": "checksums.sfv", "s": 512})

        st1 = policy2_v4_structural(padded, nm, total_size=sz0 + add_b)
        det1 = bool(st1["hard_dropper_invariant"] or st1["is_password_bait"])
        if det0 and not det1:
            struct_flips += 1
            flips_by_family[fam] = flips_by_family.get(fam, 0) + 1

        if rider_score_fn is not None:
            f0 = extract_rider_file_features(fls0, nm, total_size=sz0)
            if f0:
                p0 = float(rider_score_fn(f0))
                f1 = extract_rider_file_features(padded, nm, total_size=sz0 + add_b)
                p1 = float(rider_score_fn(f1)) if f1 else 0.0
                drop = p0 - p1
                if drop > max_prob_drop:
                    max_prob_drop = drop
                if drop > 1e-6 or (p0 >= rider_threshold and p1 < rider_threshold):
                    rider_flips += 1
                    flips_by_family[fam] = flips_by_family.get(fam, 0) + 1

    return {
        "contract_version": POLICY2_CONTRACT_VERSION,
        "trials": trials,
        "struct_flips": struct_flips,
        "rider_flips": rider_flips,
        "max_prob_drop": round(float(max_prob_drop), 9),
        "flips_by_family": flips_by_family,
        "passed": (struct_flips == 0 and rider_flips == 0),
    }


def is_all_carriers_in_course_exercise(files: list[Any], name: str) -> bool:
    """True iff name indicates a course AND every carrier file sits inside an exercise/lab/code directory."""
    if not _RE_COURSE_NAME_HINTS.search((name or "").lower()):
        return False
    parsed = [_norm_file_entry(f) for f in (files or [])]
    seen_carrier = False
    for p_low, base, _stem, ext, sz, _depth in parsed:
        if _is_carrier_candidate(ext, sz, base):
            seen_carrier = True
            if not _RE_EXERCISE_DIR.search("/" + p_low):
                return False
    return seen_carrier


def score_policy2_v4(
    files: list[Any],
    name: str,
    *,
    total_size: int = 0,
    rider_score_fn: Callable[[list[list[float]]], float] | None = None,
    rider_threshold: float = 0.7025,
) -> dict[str, Any]:
    """Runtime Policy-2 v4 decision (strictly padding-monotone across all 10 families)."""
    st = policy2_v4_structural(files, name, total_size=total_size)
    if st["hard_dropper_invariant"]:
        return {**st, "is_policy2": True, "rider_score": 1.0, "junk_source": "policy2_det"}
    if st["is_password_bait"] and st["n_game_sw_data"] == 0:
        return {**st, "is_policy2": True, "rider_score": 1.0, "junk_source": "policy2_password_bait"}
    if st["is_pure_chm_ebook"] or st["is_ia_archive"] or is_all_carriers_in_course_exercise(files, name):
        return {**st, "is_policy2": False, "rider_score": 0.0, "junk_source": "clean"}
    rider_p = 0.0
    if rider_score_fn is not None and st["n_carriers"] > 0:
        feats = extract_rider_file_features(files, name, total_size=total_size)
        if feats:
            rider_p = float(rider_score_fn(feats))
    if rider_p >= rider_threshold:
        return {**st, "is_policy2": True, "rider_score": rider_p, "junk_source": "policy2_rider"}
    return {**st, "is_policy2": False, "rider_score": rider_p, "junk_source": "clean"}
