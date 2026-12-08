"""Canonical Gen-4 label schema, Unicode/CJK normalization, and aggregate-only receipt validation."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any

LABEL_CONTRACT_VERSION = "v4"

CAT11: tuple[str, ...] = (
    "movie",
    "tv_show",
    "music",
    "game",
    "software",
    "ebook",
    "audiobook",
    "comic",
    "course",
    "xxx",
    "unknown",
)
CAT11_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CAT11)}
KNOWN_CAT10: tuple[str, ...] = CAT11[:10]
CAT11_SCHEMA_SHA256: str = hashlib.sha256(json.dumps(list(CAT11)).encode("utf-8")).hexdigest()

_RE_CJK_ANY = re.compile(r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF]")
_RE_BIDI_CONTROL = re.compile(r"[\u202A-\u202E\u2066-\u2069\u200E\u200F]")
_RE_NON_ALNUM_UNI = re.compile(r"[\W_]+", re.UNICODE)
_RE_ASCII_NONWS = re.compile(r"\S")
_RE_ASCII_LAT = re.compile(r"[A-Za-z]")

_T2S_TABLE = str.maketrans({
    "進": "进", "擊": "击", "國": "国", "語": "语", "話": "话", "劇": "剧", "場": "场", "動": "动",
    "畫": "画", "漫": "漫", "書": "书", "劍": "剑", "龍": "龙", "愛": "爱", "戰": "战", "記": "记",
    "傳": "传", "說": "说", "學": "学", "園": "园", "夢": "梦", "風": "风", "雲": "云", "電": "电",
    "影": "影", "視": "视", "頻": "频", "音": "音", "樂": "乐", "遊": "游", "戲": "戏", "軟": "软",
    "體": "体", "漢": "汉", "繁": "繁", "簡": "简", "粵": "粤", "雙": "双", "無": "无", "聖": "圣",
    "魔": "魔", "靈": "灵", "魂": "魂", "鬼": "鬼", "滅": "灭", "刃": "刃", "呪": "咒", "術": "术",
    "廻": "回", "迴": "回", "錄": "录", "編": "编", "輯": "辑", "結": "结", "終": "终", "極": "极",
    "異": "异", "世": "世", "界": "界", "轉": "转", "生": "生", "實": "实", "驗": "验", "鐵": "铁",
    "鋼": "钢", "鍊": "炼", "金": "金", "師": "师", "團": "团", "隊": "队", "長": "长", "開": "开",
    "關": "关", "門": "门", "問": "问", "題": "题", "號": "号", "點": "点", "線": "线", "面": "面",
    "頭": "头", "發": "发", "現": "现", "時": "时", "間": "间", "機": "机", "會": "会",
    "對": "对", "與": "与", "為": "为", "從": "从", "來": "来", "過": "过", "還": "还", "這": "这",
    "個": "个", "們": "们", "裡": "里", "裏": "里", "後": "后", "復": "复", "複": "复", "萬": "万",
    "億": "亿", "歲": "岁", "華": "华", "東": "东", "亞": "亚", "歐": "欧", "美": "美", "島": "岛",
    "偵": "侦", "探": "探", "俠": "侠", "盜": "盗", "賊": "贼", "獵": "猎", "殺": "杀",
    "傷": "伤", "淚": "泪", "戀": "恋", "櫻": "樱", "蒼": "苍", "紅": "红", "藍": "蓝", "綠": "绿",
    "黃": "黄", "黑": "黑", "銀": "银", "輝": "辉", "閃": "闪", "耀": "耀", "響": "响", "聲": "声",
    "優": "优", "館": "馆", "廳": "厅", "宮": "宫", "殿": "殿", "城": "城", "鎮": "镇", "鄉": "乡",
    "邊": "边", "境": "境", "紀": "纪", "元": "元", "歷": "历", "史": "史", "詩": "诗", "詞": "词",
    "卷": "卷", "冊": "册", "頁": "页", "張": "张", "條": "条", "種": "种", "類": "类", "別": "别",
    "裝": "装", "備": "备", "檔": "档", "案": "案", "資": "资", "料": "料", "庫": "库", "網": "网",
    "絡": "络", "訊": "讯", "息": "息", "報": "报", "導": "导", "演": "演", "員": "员", "監": "监",
    "督": "督", "製": "制", "作": "作", "行": "行", "版": "版", "權": "权", "專": "专",
    "單": "单", "曲": "曲", "歌": "歌", "舞": "舞", "集": "集", "季": "季",
})


def fold_cjk_t2s(s: str) -> str:
    return s.translate(_T2S_TABLE)


def fold_latin_diacritics(s: str) -> str:
    if s.isascii():
        return s
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")


def norm_unicode(s: str) -> str:
    """Nondestructive Unicode normalization shared across Core, Rust, .midx v3, and MMGL v4."""
    if not s:
        return ""
    x = unicodedata.normalize("NFKC", str(s))
    if ("\u202a" <= max(x)) or ("\u200e" in x) or ("\u200f" in x):
        x = _RE_BIDI_CONTROL.sub("", x)
    x = x.casefold().translate(_T2S_TABLE)
    return _RE_NON_ALNUM_UNI.sub(" ", x).strip()


def script_ratios(s: str) -> dict[str, float]:
    """Compute Han, Hiragana, Katakana, Hangul, Cyrillic, and Latin character ratios."""
    if not s:
        return {"han": 0.0, "hiragana": 0.0, "katakana": 0.0, "hangul": 0.0, "cyrillic": 0.0, "latin": 0.0}
    if s.isascii():
        n = len(s) - s.count(" ") - s.count("\t") - s.count("\n") - s.count("\r")
        if n <= 0:
            return {"han": 0.0, "hiragana": 0.0, "katakana": 0.0, "hangul": 0.0, "cyrillic": 0.0, "latin": 0.0}
        if "\x0b" in s or "\x0c" in s:
            n = len(_RE_ASCII_NONWS.findall(s))
        lat = len(_RE_ASCII_LAT.findall(s))
        return {"han": 0.0, "hiragana": 0.0, "katakana": 0.0, "hangul": 0.0, "cyrillic": 0.0, "latin": lat / float(max(1, n))}
    n = han = hira = kata = hang = cyr = lat = 0
    for ch in s:
        if ch.isspace():
            continue
        o = ord(ch)
        n += 1
        if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF:
            han += 1
        elif 0x3040 <= o <= 0x309F:
            hira += 1
        elif 0x30A0 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF66 <= o <= 0xFF9D:
            kata += 1
        elif 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F:
            hang += 1
        elif 0x0400 <= o <= 0x04FF:
            cyr += 1
        elif (65 <= o <= 90) or (97 <= o <= 122) or (0x00C0 <= o <= 0x024F):
            lat += 1
    d = float(max(1, n))
    return {
        "han": han / d,
        "hiragana": hira / d,
        "katakana": kata / d,
        "hangul": hang / d,
        "cyrillic": cyr / d,
        "latin": lat / d,
    }


def script_bucket(s: str) -> str:
    r = script_ratios(s)
    if r["hiragana"] + r["katakana"] > 0.05:
        return "jp"
    if r["hangul"] > 0.05:
        return "kr"
    if r["han"] > 0.05:
        return "zh"
    if r["cyrillic"] > 0.10:
        return "cyr"
    if r["latin"] > 0.10:
        return "lat"
    return "other"


def extract_cjk_bigrams_within_runs(nu: str) -> list[str]:
    """Extract CJK character bigrams strictly within contiguous CJK runs."""
    if not nu or nu.isascii():
        return []
    out: list[str] = []
    run: list[str] = []

    def _flush() -> None:
        if not run:
            return
        if len(run) == 1:
            out.append(run[0])
        else:
            for i in range(len(run) - 1):
                out.append(run[i] + run[i + 1])
        run.clear()

    for ch in nu:
        o = ord(ch)
        if (0x3040 <= o <= 0x30FF) or (0x3400 <= o <= 0x4DBF) or (0x4E00 <= o <= 0x9FFF) or (0xAC00 <= o <= 0xD7AF):
            run.append(ch)
        else:
            _flush()
    _flush()
    return out


def unified_index_tokens(nu: str) -> list[str]:
    """Unified tokenizer across .midx v3 build, retrieval, and MMGL v4 reranking."""
    if not nu:
        return []
    toks: list[str] = []
    seen: set[str] = set()
    for bg in extract_cjk_bigrams_within_runs(nu):
        if bg not in seen:
            seen.add(bg)
            toks.append(bg)
    non_cjk = _RE_CJK_ANY.sub(" ", nu)
    for w in non_cjk.split():
        if len(w) >= 2 and w not in seen:
            seen.add(w)
            toks.append(w)
    return toks


def assert_interior_threshold(name: str, value: float, lo: float, hi: float, eps: float = 1e-9) -> None:
    """Fail-fast guard: reject thresholds/hyperparameters clipped against search bounds."""
    if not (lo + eps < float(value) < hi - eps):
        raise ValueError(
            f"CALIBRATION_BOUNDARY_FAILURE: '{name}'={value} landed on/outside search bound ({lo}, {hi})."
        )


# Closed aggregate-only receipt validator (closes nt-heavy B4 raw-data leakage risk)
_FORBIDDEN_RECEIPT_KEYS = frozenset({
    "torrent_name",
    "raw_name",
    "raw_title",
    "clean_title",
    "files",
    "file_paths",
    "paths",
    "infohash",
    "info_hash",
    "infohashes",
    "sample_rows",
    "raw_rows",
    "examples",
    "false_positives",
    "false_negatives",
    "prompt",
    "completion",
})
_RE_INFOHASH_40 = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{40}(?![0-9a-fA-F])")
_RE_SECRET_PATTERN = re.compile(
    r"(?i)(?:glpat-[a-z0-9_-]{16,}|ghp_[a-z0-9]{20,}|sk-[a-z0-9]{20,}|-----BEGIN\s+[A-Z ]*PRIVATE KEY|passkey=[a-z0-9]{12,})"
)
_ALLOWED_HEX_KEY_SUBSTRINGS = ("sha256", "digest", "git_sha", "commit", "manifest", "hash", "image_id")


def validate_aggregate_receipt(obj: Any, *, path: str = "$") -> None:
    """Reject any receipt containing raw torrent fields, unapproved 40-hex infohashes, or secrets."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_low = str(k).strip().lower()
            if k_low in _FORBIDDEN_RECEIPT_KEYS:
                raise ValueError(f"RECEIPT_PRIVACY_VIOLATION: forbidden raw field '{path}.{k}'")
            validate_aggregate_receipt(v, path=f"{path}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            validate_aggregate_receipt(item, path=f"{path}[{i}]")
    elif isinstance(obj, str):
        if _RE_SECRET_PATTERN.search(obj):
            raise ValueError(f"RECEIPT_SECRET_VIOLATION: credential pattern at '{path}'")
        # Allow 40-hex git commits / sha256 digests ONLY under explicit hash/commit/digest keys
        last_key = path.rsplit(".", 1)[-1].split("[", 1)[0].lower()
        if _RE_INFOHASH_40.search(obj) and not any(tok in last_key for tok in _ALLOWED_HEX_KEY_SUBSTRINGS):
            raise ValueError(
                f"RECEIPT_INFOHASH_VIOLATION: unkeyed 40-hex string (possible infohash) at '{path}'"
            )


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


def strip_subtitles_px(name: str) -> str:
    """Bit-identical to Rust `project_audio_px_text` including two-token `<lang> sub(s)` phrase stripping."""
    s = name or ""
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
