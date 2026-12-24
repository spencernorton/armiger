"""Extract a clean film or TV work title from a torrent or file name."""

from __future__ import annotations

import re

_VIDEO_EXTS = frozenset("mkv mp4 avi mov wmv flv webm m4v mpg mpeg ts m2ts mts rmvb rm vob ogm divx iso 3gp f4v xv asf m4p tp dpg".split())
_MEDIA_EXTS = _VIDEO_EXTS | frozenset("ac3 dts mka flac mp3 aac wav".split())
_STRIP_EXT_RE = re.compile(
    r"\.(?:mkv|mp4|avi|mov|wmv|flv|webm|m4v|m4p|mpg|mpeg|ts|m2ts|mts|rmvb|rm|vob|ogm|divx|iso|3gp|f4v|xv|asf|tp|dpg|ac3|dts|mka|flac|mp3|srt|ass|ssa|sub|nfo|rar|zip|7z|torrent)$",
    re.I,
)

# Domain shapes: inline TLDs exclude words and tech tags (.to, .be, .ws)
_TLDS_META = "com|net|org|ru|su|info|biz|xyz|pw|ws|sx|vip|cc|tv|pro|app|co|es|to|ua|pl|de|fr|it|uk|jp|kr|cn|tw|hk|me|io"
_TLDS_INLINE = "com|net|org|ru|su|info|biz|xyz|vip|cc"
_WWW = r"(?:https?://|www\.)[a-z0-9\u0400-\u04ff][a-z0-9\u0400-\u04ff.-]{1,40}\.[a-z\u0400-\u04ff]{2,12}\b"
_DOMAIN_META_RE = re.compile(rf"{_WWW}|\b[a-z0-9\u0400-\u04ff][a-z0-9\u0400-\u04ff-]{{2,30}}\.(?:{_TLDS_META})\b", re.I)
_DOMAIN_INLINE_RE = re.compile(rf"{_WWW}|\b[a-z0-9\u0400-\u04ff][a-z0-9\u0400-\u04ff-]{{2,30}}\.(?:{_TLDS_INLINE})\b", re.I)
_LEAD_SITE_RE = re.compile(rf"^(?:{_WWW}|[\u4e00-\u9fff]{{0,8}}[a-z0-9\u0400-\u04ff-]{{2,30}}\.(?:{_TLDS_INLINE}))(?:\s*在线电影\s*|[\s._\-–—:|]+)", re.I)
_LEAD_PAREN_SITE_RE = re.compile(rf"^[^\s/\\]{{1,20}}\([a-z0-9.-]{{3,35}}\.(?:{_TLDS_META})\)(?:[\s._]+(?:2160|1080|720|480)[pPiI])?[\s._\-]+", re.I)
_AD_PHRASE_RE = re.compile(
    r"[^\s.]{0,8}(?:电影|影视|剧集|资源)(?:网|天堂|之家|港)?\s*(?:地址发布页|www\.|http)|地址发布页|收藏不迷路|"
    r"更多.{0,12}(?:资源|影视|访问|分享|蓝光|原盘)|关注微信|公众号|免费(?:高清)?(?:下载|资源)|请访问|最新域名|域名找回|无水印|高清(?:剧集|影视)|抢先版|下载请|发布页|招募翻译"
)
_CAT_BRACKET_RE = re.compile(
    r"^(?:国漫|日漫|动漫|番剧|日剧|韩剧|美剧|英剧|港剧|台剧|泰剧|国产剧|大陆剧|网剧|电影|电视剧|动画|综艺|纪录片|合集|完结|连载|新番|同步网络|字幕组|压制组|制作|한국영화|美国|英国|日本|韩国|中国|法国|德国|香港|台湾|欧美|动作|剧情|喜剧|科幻|恐怖|悬疑)$"
)

_CJK_RE, _CYR_RE, _LAT_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]"), re.compile(r"[\u0400-\u04ff]"), re.compile(r"[A-Za-z]")
_WORD_RE = re.compile(r"[\w\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff]")

# Leading wrappers (no ^ on _LEAD_BRACKET_RE so .match(s, pos) works at any offset)
_LEAD_BRACKET_RE = re.compile(r"\s*(?:\[([^\[\]]{1,120})\]|【([^【】]{1,120})】)\s*")
_LEAD_PAREN_RE = re.compile(r"^\s*\(([^()]{1,100})\)\s*")
_LEAD_DATE_RE = re.compile(
    r"^(?:(?:19|20)\d{2}[.\-/ ](?:0?[1-9]|1[0-2])[.\-/ ](?:0?[1-9]|[12]\d|3[01])|(?:0?[1-9]|[12]\d|3[01])[.\-/](?:0?[1-9]|1[0-2])[.\-/](?:(?:19|20)\d{2}|\d{2})"
    r"|(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])|(?:[12]\d)(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])|(?:0?[1-9]|1[0-2])月(?:0?[1-9]|[12]\d|3[01])日)"
    r"(?=[\s._\-]+[^\d]|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af])[\s._\-]*"
)
_LEAD_YEAR_RE = re.compile(r"^(?:19\d{2}|20[0-2]\d)(?:\s*год)?(?:(?:\s*[-–—]\s*|[._\-]+)(?=\S)|\s+(?=[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff]))")
_LEAD_BRAND_RE = re.compile(r"^(?:(?:[A-Z][A-Za-z0-9]{2,}(?:TV|NOW|RAW|BOX|HD)\s+)+|(?:DivX|XviD|mp4|mkv|avi)(?:\s*-\s*|\.))(?=\S)")
_LEAD_TRACK_RE = re.compile(r"^0\d(?:\.\s+|\s+-\s+|\s+(?=[A-Z\u0400-\u04ff]))")
_BOOK_QUOTE_RE = re.compile(r"《([^《》]{1,100})》")

# Hard unambiguous release/tech cut markers (safe anywhere after title start)
_HARD_TECH_RE = re.compile(
    r"(?:^|(?<=[\s._\-(\[【+]))(?:"
    r"(?:HD|BD|TC|TS)?(?:2160|1440|1080|720|576|540|480|432|400|360|240)[pPiIрР](?:60|50|30)?|\d{3,4}x\d{3,4}[pPiI]?|\d{3,4}x(?![A-Za-z0-9])|(?:24|25|30|50|60|120)\s?fps|UHD|FHD"
    r"|Blu-?Ray|BD-?Rip|BDrp|BR-?Rip|BDRemux|Remux|BDMV|BDISO|RMVB|WEB-?DL(?:-?Rip)?|WEB[\s._]+DL|WEB-?Rip|HDTV(?:-?Rip)?|PDTV|SDTV|TV-?Rip|SAT-?Rip|IPTV-?Rip"
    r"|DVD-?Rip|DVD[\s._]+Rip|DVD-?SCR|DVDScreener|DVD-?[59R]|HD-?Rip|VHS-?Rip|HDStr|iPPV|HDCAM|CAM-?Rip|HDTS|HDTC|TELESYNC|TELECINE|HDTScr|SCREENER|WORKPRINT"
    r"|x26[45]|H\.?26[45]|HEVC|XviD|DivX|MPEG-?[24]|VC-?1|10bit|8bit|Hi10p|HDR10\+?|DoVi|HLG"
    r"|DDP?5\.?1|DD5\.?1|DD2\.?0|DTS-?HD|DTS-?MA|DTS|E-?AC-?3|AC-?3|AAC|FLAC|TrueHD|LPCM|[26]CH|2Audios?|3Audios?|Dual-?Audio|Multi-?Audio"
    r"|NTSC|PAL|MP4|MKV|AVI|AVO|DVO|MVO|PFO|Dubl|Lektor|Napisy|Castellano|Subt|Сериал|VOSTFR|SUBFRENCH|TRUEFRENCH|MULTISUBS?|MULTILANG|HARDSUB|SOFTSUB|SubEsp|SubIta|SubEng|RoSubbed|ESub"
    r"|with[\s._]+(?:eng|rus|fre|ger|spa|ita|multi)[\s._]+sub(?:title)?s?|DIRECTOR'?S\.?\s*CUT|OPEN\.?MATTE|CD\d+(?:\.\d+)?|DISC\s*\d+|DISK\s*\d+|Full[\s._]+Event|Rip[\s._]+by|AMZN|DSNP|ATVP|HMAX|PMTP|PCOK"
    r")(?=$|[\s._\-()\[】\]+,])",
    re.I,
)
_GLUED_TECH_RE = re.compile(r"(?:BD-?Rip|DVD-?Rip|WEB-?DL|HDTVRip|\d{3,4}x\d{3,4}|(?:1920|1280|1024)高清)", re.I)
_UPPER_HARD_RE = re.compile(r"(?:^|(?<=[\s._\-(\[【+]))(?:VHS|RUS[\s._]+(?:MVO|DVO|AVO|VO|DUB|SUB))(?=$|[\s._\-()\[】\]+,])")
_CJK_TECH_RE = re.compile(
    r"(?:HD|BD|TC|TS)?(?:电影(?:高清|标清|完整|未删|中字)|国语|粤语|英语|日语|韩语|中字|中英|中日|中韩|中法|国英|国粤|国韩|国日|"
    r"中文字幕|简繁|双语|双字|无字|特效字幕|外挂字幕|内封|内嵌|配音|音轨|多音轨|高清版?|标清版?|超清版?|杜比视界|蓝光版?|原盘|"
    r"全集|大结局|完结|更新至|连载|未分级|未删[减节]版?|删减版?|加长版?|完整版?|导剪版?|清晰|网剧|同步网络|简体中文|繁体中文|人工(?:翻译|英语|中字)|저용량)",
    re.I,
)

# Soft tags peeled ONLY from the right end (preserves "The Italian Job", "Uncut Gems", "Bad Batch")
_SOFT_CI = (
    "4K|8K|HD|BD|DVD|CAM|TS|TC|R5|SCR|LD|MD|AVC|DDP|Atmos|PCM|Opus|MP3|AV1|VP9|HDR|SDR|DV|Dolby|3D|IMAX|"
    r"5\.1|7\.1|2\.0|Dual|Multi|OAD|OVA|HQ|V2|V3|VF2|VFF|VFQ|DOKU|UNRATED|EXTENDED|THEATRICAL|REMASTERED|"
    r"UNCUT|PROPER|REPACK|INTERNAL|COMPLETE|INT[EÉ]GRALE|CUSTOM|CRITERION|FULLSCREEN|WIDESCREEN|HYBRID|"
    r"DUBBED|SUBBED|ESPECIAL|MOVIE\s*V\d+|RESHARE|FRENCH|GERMAN|SPANISH|ITALIAN|ITALIA|ITALIANO|RUSSIAN|"
    "ENGLISH|JAPANESE|KOREAN|CHINESE|HINDI|POLISH|TURKISH|DUTCH|SWEDISH|PORTUGUESE|LATINO|INGLES|CZECH|"
    "HUNGARIAN|UKRAINIAN|ARABIC|TELUGU|TAMIL|KANNADA|RUS|ENG|ITA|FRA|FRE|GER|DEU|ESP|JPN|JAP|KOR|CHS|CHT|"
    "CHN|HIN|UKR|SRB|HRV|SLV|CZE|NLD|VOST|VOSE|VOSI|DUB|SUBS?|BIG5|GBK|HULU|Озвучка"
)
# Uppercase-only short tags so ordinary words ("Cat", "raw", "Web", "fin") stay intact
_SOFT_CS = (
    "WEB|RAW|CAT|FIN|NOR|DAN|SPA|POR|POL|TUR|CHI|GRE|HUN|IND|ARA|HEB|THA|VIE|BUL|RUM|RON|LAT|DUT|SWE|NL|"
    "RU|EN|DE|FR|IT|ES|PT|PL|JP|KR|CN|ZH|UA|TR|SE|NO|DK|FI|CZ|HU|GR|HE|AR|HI|TH|VI|ID|VO|SP|DC|OC|BR|NF|CR|GB|WS|FS|VHS"
)
_SOFT_TRAIL_RE = re.compile(rf"(?:[\s._+]+|\s+-\s+)(?:{_SOFT_CI})(?:\s*[\d.]+)?\s*$", re.I)
_SOFT_UPPER_RE = re.compile(rf"(?:[\s._+]+|\s+-\s+)(?:{_SOFT_CS})\s*$")
# Right before a broadcast date, "RAW" is part of the show's name and not a "no subtitles" tag
_DATED_RAW_RE = re.compile(r"(?<![A-Za-z0-9])RAW(?=[\s._-]+(?:19|20)\d{2}[\s._-]\d{2}[\s._-]\d{2}(?!\d))")
_SOFT_FULL_CI_RE, _SOFT_FULL_CS_RE = re.compile(rf"^(?:{_SOFT_CI})$", re.I), re.compile(rf"^(?:{_SOFT_CS})$")
_META_PAREN_SOFT_RE = re.compile(rf"^(?:{_SOFT_CI}|{_SOFT_CS}|USA|UK|USSR|СССР|[A-Z0-9-]{{2,6}}TV)(?:[.+][\w.+-]*)?(?:[\s,/]+[\w.+-]+){{0,3}}$", re.I)
_META_PAREN_WORD_RE = re.compile(r"^(?:by\s+|rip\s+by|vol\.?\s*\d|disc\s*\d|выпуск|коллекция)|режиссерск|расширенн|озвучк|перевод|русск|дубляж|оригинал|субтитр|subtitles?|titulky|audio\s+[A-Z]{2}", re.I)
_SHORT_CODE_PAREN_RE = re.compile(r"^(?:[A-Za-z]{2,3}|\d{1,2})$")

# Multilingual season / episode / count markers
_SEASON_EP_RE = re.compile(
    r"(?<![A-Za-z0-9])S\d{1,2}[\s._\-]{0,3}E\d{2,4}(?!\d)|"
    r"(?<![A-Za-z0-9])S(?:(?:\d{1,2}|(?:19|20)\d{2})(?:[\s._\-]?E\d{1,4}(?:[-–]E?\d{1,4})?|[-–]S?\d{1,2})?|[-._]\d{1,2}[-._]E[-._]\d{1,4}|[-._]\d{1,2}[-._]\d{1,2})(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])\d{1,2}[xXхХ]\d{1,4}(?:[-–]\d{1,4})?(?![A-Za-z0-9])|(?<![A-Za-z0-9])(?:EP|Ep)[.\s_\-]*\d{1,4}(?:[-–]\d{1,4})?(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])E\d{2,4}(?:[-–]E?\d{2,4})?(?![A-Za-z0-9])|(?<![A-Za-z0-9])(?:Season|Temporada|Saison|Stagione|Staffel|Sezon|Seizoen|Series)[\s._\-]*\d{1,3}(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])\d{1,2}(?:st|nd|rd|th)[\s._]+Season(?![A-Za-z])|(?<![A-Za-z0-9])(?:Episode|Episodio|Cap[ií]tulo|Folge|Odcinek)[\s._\-]*\d{1,4}(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])\d{1,2}of\d{1,2}(?![A-Za-z0-9])|(?<![A-Za-z0-9])\d{1,3}[\s._\-]*B[öo]l[üu]m(?![A-Za-z])|(?<![A-Za-z0-9])(?:Сезон|Серия|Серии)[\s._\-]*\d{1,3}"
    r"|(?<![A-Za-z0-9])\d{1,3}(?:[-–]\d{1,3})?[\s._]*(?:[cс]езон|[cс]ери[яий]|seria|serii|serij|выпуск|vipycki)"
    r"|第\s*[0-9一二三四五六七八九十百零两]+\s*[季部集话話回期弹彈卷]|全\s*[0-9一二三四五六七八九十百零]+\s*[集话話回期夜]|年番\d*"
    r"|시즌\s*\d{1,2}|\d{1,3}(?:[-–~]\d{1,3})?[화회](?![\uac00-\ud7af])|(?<![A-Za-z0-9])(?:Complete[\s._]+Series|Mini-?Series|Various[\s._]+Episodes)(?![A-Za-z])",
    re.I,
)
_MONTHS = "Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
_DATE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:(?:19|20)\d{2}[.\-/](?:0?[1-9]|1[0-2])[.\-/](?:0?[1-9]|[12]\d|3[01])|(?:0?[1-9]|[12]\d|3[01])[.\-/](?:0?[1-9]|1[0-2])[.\-/](?:(?:19|20)\d{2}|\d{2})"
    rf"|(?:19|20)\d{{2}}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])|(?:[12]\d)(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])|\d{{1,2}}(?:st|nd|rd|th)?[\s._]+(?:{_MONTHS})[\s._]+(?:19|20)\d{{2}})(?![A-Za-z0-9])",
    re.I,
)
_YEAR_RE = re.compile(r"(?<!\d)(?:19\d{2}|20[0-3]\d)(?:г\.?)?(?:[-–_](?:19\d{2}|20[0-3]\d|\d{2}))?(?!\d)")
_SPORTS_PRE_RE = re.compile(r"\b(?:NBA|NFL|NHL|MLB|MLS|UFC|WWE|AEW|UEFA|UCL|EPL|NASCAR|F1|ATP|WTA|Football|Hockey|Biathlon|League|Bundesliga|Волейбол|Баскетбол|Футбол|Хоккей|Биатлон|Конкур|Батут|Лига|Чемпионат|ЧМ|ОИ|Кубок|Товарищеский)\b", re.I)
_SPORTS_CONT_RE = re.compile(r"\b(?:vs\.?|at|week|round|stage|group|final|finals|semi|quarter|sprint|game|leg|match|matchday|review|RS|QF|SF|ECSF|WCSF|SC|LP|R\d{2}|тур|этап|финал\w*|матч|плей-офф|обзор|годов)\b|@|\b[A-Z]{3,4}\s*[-–]\s*[A-Z]{3,4}\b|[\u0400-\u04ff]{3,}\s*[-–—]\s*[\u0400-\u04ff]{3,}", re.I)

_BRACKET_START_RE, _TRAILING_PAREN_RE = re.compile(r"[\[\【]"), re.compile(r"\s*[(\（][^()\（\）]{1,120}[)\）]\s*$")
_ANY_PAREN_RE, _EP_QUOTE_RE = re.compile(r"[(\（]([^()\（\）]{1,120})[)\）]"), re.compile(r"\s+[-–—]\s+\d{1,4}\s*「[^」]{0,80}」?\s*$")
_CJK_AT_RE = re.compile(r"(?<=[\u4e00-\u9fff0-9])@[\u4e00-\u9fffA-Za-z0-9_]{2,20}\s*$")
_TV_DASH_EP_RE = re.compile(r"\s+[-–—]\s+\d{1,4}(?:\s*[-–~]\s*\d{1,4})?(?:v\d+)?(?:\s*(?:END|FIN|FINAL))?\s*$", re.I)
_TV_TRAIL_EP_RE = re.compile(r"(?:[\s._]+(?:N\.|#)\s*\d{1,4}|[\s._]+\d{1,4}[-–~]\d{1,4}|[\s._]+0[1-9]\d{0,2}(?:v\d+)?|[\s._]+Week[\s._]+\d{1,2})\s*$", re.I)
_FANSUB_EP_RE = re.compile(r"\s+[1-9]\d{1,2}\s*$")
_CJK_TRAIL_EP_RE = re.compile(r"(?<=[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af])(?:\d{1,3}[-–~]\d{1,4}|0[1-9]\d?)\s*$")
_CJK_TV_GLUED_EP_RE = re.compile(r"(?<=[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af])\d{2,3}\s*$")
_TRAIL_PUNCT_RE, _LEAD_PUNCT_RE = re.compile(r"[\s._\-–—:|+/,;~]+$"), re.compile(r"^[\s._\-–—:|+/,;~]+")
_SEP_RUN_RE = re.compile(r"[\s._+]{5,}")  # long runs would make the searches below slow
_SLASH_SEP_RE, _DOT_SEP_RE, _MULTI_WS_RE = re.compile(r"\s+[/／]\s+"), re.compile(r"(?<!\d)\.(?!\d)|\.(?=\s|$)"), re.compile(r"\s{2,}")
_META_NUM_RE = re.compile(r"[\d\s.\-–~+vV#]+|\d{1,2}版|(?:19|20)\d{2}(?:[-–]\d{2,4})?|-+[^-]{2,25}-+")
_RELEASE_YEAR_RE = re.compile(r"(?<![\dA-Za-z])(?:19[0-9]{2}|20[0-3][0-9])(?![\dpix]|[.,]\d{3}\b)")
_YEAR4_RE, _DATE68_RE, _HEX_HASH_RE = re.compile(r"(?:19|20)\d{2}"), re.compile(r"(?:19|20)?\d{6}"), re.compile(r"[0-9a-fA-F]{16,}")


def _is_meta_bracket(chunk: str) -> bool:
    c = chunk.strip()
    if not c or _DOMAIN_META_RE.search(c) or _AD_PHRASE_RE.search(c) or _CAT_BRACKET_RE.fullmatch(c) or _META_NUM_RE.fullmatch(c):
        return True
    if _DATE_RE.search(c) or _HARD_TECH_RE.search(c) or _CJK_TECH_RE.search(c) or _UPPER_HARD_RE.search(c):
        return True
    ms = _SEASON_EP_RE.search(c)
    return bool((ms and ms.start() <= 2) or _META_PAREN_SOFT_RE.fullmatch(c) or _META_PAREN_WORD_RE.search(c))


def _strip_leading(s: str) -> tuple[str, bool]:
    brackets, pos = [], 0
    while len(brackets) < 10 and (m := _LEAD_BRACKET_RE.match(s, pos)):
        brackets.append((m.group(1) if m.group(1) is not None else m.group(2)).strip())
        pos = m.end()
    had_group = bool(brackets)
    rest = _LEAD_PUNCT_RE.sub("", s[pos:]).strip()
    if brackets:
        if len(brackets) >= 2 and _DATE68_RE.fullmatch(brackets[0]) and not _is_meta_bracket(brackets[1]):
            return brackets[1], False
        if rest and not (_HARD_TECH_RE.match(rest) or _CJK_TECH_RE.match(rest) or _SEASON_EP_RE.match(rest)):
            s = rest
        else:
            clean_b = [b for b in brackets if b and not (_DOMAIN_META_RE.search(b) or _AD_PHRASE_RE.search(b)
                       or _YEAR4_RE.fullmatch(b) or _CAT_BRACKET_RE.fullmatch(b))]
            s = rest if not clean_b else (clean_b[1] if len(clean_b) > 1 and not _is_meta_bracket(clean_b[1]) else clean_b[0])

    for _ in range(3):
        if (mp := _LEAD_PAREN_RE.match(s)) and _is_meta_bracket(mp.group(1)) and s[mp.end():].strip():
            s = s[mp.end():].strip()
        else:
            break
    s = _LEAD_PUNCT_RE.sub("", _LEAD_PAREN_SITE_RE.sub("", _LEAD_SITE_RE.sub("", s)))
    if m := _LEAD_DATE_RE.match(s):
        s = s[m.end():]
    if (m := _LEAD_YEAR_RE.match(s)) and (after := s[m.end():].strip()):
        if not (_YEAR_RE.search(after[:40]) or _HARD_TECH_RE.match(after) or _SEASON_EP_RE.match(after)):
            s = after
    for rx in (_LEAD_BRAND_RE, _LEAD_TRACK_RE):
        if (m := rx.match(s)) and s[m.end():].strip():
            s = s[m.end():].strip()
    return s.strip(), had_group


def _cut_earliest(s: str, is_tv: bool) -> str:
    cut = len(s)
    for rx in (_AD_PHRASE_RE, _DOMAIN_INLINE_RE):
        if (m := rx.search(s)) and m.start() > 0:
            cut = min(cut, m.start())
    s = s[:cut]
    if (mb := _BOOK_QUOTE_RE.search(s)) and mb.start() <= 16 and mb.group(1).strip():
        return mb.group(1).strip()

    cut = len(s)
    for rx in (_BRACKET_START_RE, _SEASON_EP_RE, _HARD_TECH_RE, _GLUED_TECH_RE, _UPPER_HARD_RE, _CJK_TECH_RE):
        if (m := rx.search(s)) and m.start() > 0:
            cut = min(cut, m.start())
    if (m_d := _DATE_RE.search(s[:cut])) and m_d.start() > 0:
        if not (is_tv and _SPORTS_PRE_RE.search(s[:m_d.start()].replace("_", " ")) and _SPORTS_CONT_RE.search(s[m_d.end():cut].replace("_", " "))):
            cut = min(cut, m_d.start())

    sub = s[:cut]
    if years := [m for m in _YEAR_RE.finditer(sub) if m.start() > 0]:
        chosen = years[-1] if len(years) >= 2 else years[0]
        pre_y, post_y = sub[:chosen.start()].replace("_", " "), sub[chosen.end():].replace("_", " ").strip()
        if not (is_tv and post_y and (_SPORTS_CONT_RE.search(post_y) or _SPORTS_PRE_RE.search(pre_y) or _SPORTS_PRE_RE.search(post_y))):
            if (y_pos := chosen.start() - (1 if chosen.start() > 0 and sub[chosen.start() - 1] in "(（" else 0)) > 0:
                cut = min(cut, y_pos)

    sub = s[:cut]
    for m in _ANY_PAREN_RE.finditer(sub):
        inner = m.group(1).strip()
        if m.start() > 0 and _is_meta_bracket(inner) and not (_SHORT_CODE_PAREN_RE.fullmatch(inner) and sub[m.end():].strip(" .-_")):
            cut = min(cut, m.start())
            break
    prefix = s[:cut]
    for op, cl in (("(", ")"), ("（", "）")):
        if (oi := prefix.rfind(op)) > 0 and oi > prefix.rfind(cl):
            cut, prefix = min(cut, oi), s[:min(cut, oi)]
    return s[:cut]


def _clean_title(s: str, is_tv: bool, had_group: bool) -> str:
    s = _TRAIL_PUNCT_RE.sub("", s)
    if (m_sl := _SLASH_SEP_RE.search(s)) and m_sl.start() > 0:
        s = s[:m_sl.start()].rstrip()
    while (m := _TRAILING_PAREN_RE.search(s)) and m.start() > 0:
        inner, head = m.group(0).strip()[1:-1].strip(), s[:m.start()]
        head_nl, inner_nl = bool(_CJK_RE.search(head) or _CYR_RE.search(head)), bool(_CJK_RE.search(inner) or _CYR_RE.search(inner))
        if _is_meta_bracket(inner) or (head_nl != inner_nl and (head_nl or bool(_LAT_RE.search(head)))):
            s = _TRAIL_PUNCT_RE.sub("", head)
        else:
            break

    s = _EP_QUOTE_RE.sub("", _CJK_AT_RE.sub("", s.replace("_", " ")))
    def peel(text: str, rounds: int) -> str:
        for _ in range(rounds):
            t2 = _SOFT_TRAIL_RE.sub("", text)
            t2 = _SOFT_UPPER_RE.sub("", text) if t2 == text else t2
            if t2 == text or not t2.strip():
                break
            text = _TRAIL_PUNCT_RE.sub("", t2)
        return text

    s = peel(s, 8)
    ep_rxs = [_TV_DASH_EP_RE, _TV_TRAIL_EP_RE, _CJK_TRAIL_EP_RE, _CJK_TV_GLUED_EP_RE] if is_tv else [_CJK_TRAIL_EP_RE]
    if is_tv and had_group:
        ep_rxs.append(_FANSUB_EP_RE)
    for rx in ep_rxs:
        if (s2 := rx.sub("", s)).strip():
            s = s2
    s = peel(s, 4)
    if "." in s:
        s = _DOT_SEP_RE.sub(" ", s)
    return _MULTI_WS_RE.sub(" ", _TRAIL_PUNCT_RE.sub("", _LEAD_PUNCT_RE.sub("", s))).strip()


def _extract_one(raw: str, is_tv: bool) -> str:
    if not raw or not isinstance(raw, str):
        return ""
    s = _SEP_RUN_RE.sub(" ", raw.lstrip()[:600].replace("\xa0", " ").replace("\u3000", " ")).strip()
    if not s or not _WORD_RE.search(s):
        return ""
    s, had_group = _strip_leading(_DATED_RAW_RE.sub("Raw", _STRIP_EXT_RE.sub("", s)).strip())
    if not s:
        return ""
    s = _cut_earliest(s, is_tv)
    if not s or _DOMAIN_META_RE.fullmatch(s.strip()):
        return ""
    s = _clean_title(s, is_tv, had_group)
    if not s or not _WORD_RE.search(s) or _HEX_HASH_RE.fullmatch(s):
        return ""
    if _HARD_TECH_RE.fullmatch(s) or _SEASON_EP_RE.fullmatch(s):
        return ""
    return "" if (_SOFT_FULL_CI_RE.fullmatch(s) or _SOFT_FULL_CS_RE.fullmatch(s)) else s


def _best_media_file(files) -> str:
    best_vid, best_aud = ("", -1), ("", -1)
    try:
        for item in files or ():
            path, size = (item.get("path", ""), item.get("size", 0) or 0) if isinstance(item, dict) else (item, 0)
            if not isinstance(path, str) or not path:
                continue
            base = path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
            ext = base.rsplit(".", 1)[-1].lower() if "." in base else ""
            if ext in _VIDEO_EXTS and size > best_vid[1]:
                best_vid = (base, size)
            elif ext in _MEDIA_EXTS and size > best_aud[1]:
                best_aud = (base, size)
    except Exception:
        return ""
    return best_vid[0] or best_aud[0]


def read_year(name: str, title: str) -> int | None:
    """The release year for `title` in `name`: the first year after the title ('2012 (2009)', '1917 2019'), else one just before it."""
    try:
        words = re.findall(r"\w+", str(title).replace("_", " "))[:40]
        at = re.search(r"[\W_]+".join(map(re.escape, words)), name, re.I) if words else None
        start, end = at.span() if at else (0, 0)
        if m := _RELEASE_YEAR_RE.search(name, end):
            return int(m.group())
        before = _RELEASE_YEAR_RE.findall(name[:start])
        return int(before[-1]) if before else None
    except Exception:
        return None


def read_title(name: str, files=(), *, is_tv: bool = False) -> str:
    """Read the work title of a film or TV show from a torrent name."""
    try:
        if title := _extract_one(name, is_tv):
            return title
        fallback = _best_media_file(files)
        return _extract_one(fallback, is_tv) if fallback else ""
    except Exception:
        return ""
