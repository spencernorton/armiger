//! Armiger Foundry (Gen-4) — Zero-Dependency Pure-Rust Native Core (`libarmiger_core_rs.so`).
//!
//! Capabilities (100% Rust stdlib, zero external crates, offline reproducible build):
//!   1. `.pidx` v1 Pruned INT8 Potion-multilingual-128M Unigram Viterbi tokenizer + embedding lookup.
//!   2. Single-pass zero-copy UTF-8 structural + Unicode script + media/release featurizer (64-D).
//!   3. Mathematically Cert-2-invariant `P(x)` subtitle-stripped audio projection + video-capable flag.
//!   4. Fast CRC32-hashed lexical sparse dot product (for core hashed_lex and local safety_lex).
//!   5. Static power-of-2 length bucketing helpers.

use std::ffi::CStr;
use std::fs::File;
use std::io::Read;
use std::os::raw::{c_char, c_int};
use std::slice;

const PIDX_MAGIC: &[u8; 8] = b"PIDX0001";
const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[inline]
fn crc32_seeded(bytes: &[u8], seed: u32) -> u32 {
    // IEEE 802.3 CRC32 (matches Python zlib.crc32(bytes, seed) bit-for-bit!)
    let mut crc = !seed;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB88320u32 & mask);
        }
    }
    !crc
}

#[repr(C)]
struct HashEntry {
    key_hash: u64,
    str_off: u32,
    str_len: u16,
    _pad: u16,
    tok_id: u32,
    score: f32,
}

pub struct PotionTable {
    vocab_size: usize,
    dim: usize,
    max_piece_bytes: usize,
    ht_mask: usize,
    ht: Vec<HashEntry>,
    strings: Vec<u8>,
    scales: Vec<f32>,
    weights: Vec<i8>,
}

impl PotionTable {
    fn load(path: &str) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open failed: {e}"))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| format!("read failed: {e}"))?;
        if buf.len() < 48 || &buf[0..8] != PIDX_MAGIC {
            return Err("invalid PIDX header".to_string());
        }
        let u32_at = |off: usize| -> u32 {
            u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
        };
        let u64_at = |off: usize| -> u64 {
            u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
        };
        let vocab_size = u32_at(8) as usize;
        let dim = u32_at(12) as usize;
        let max_piece_bytes = u32_at(16) as usize;
        let ht_cap = u32_at(20) as usize;
        let strings_len = u32_at(24) as usize;
        let ht_off = usize::try_from(u64_at(32)).map_err(|_| "ht_off overflow")?;
        let strings_off = usize::try_from(u64_at(40)).map_err(|_| "strings_off overflow")?;
        if vocab_size == 0 || dim == 0 || dim > 4096 || !ht_cap.is_power_of_two() || ht_cap < 2 {
            return Err("invalid PIDX dimensions".to_string());
        }
        let ht_bytes_len = ht_cap.checked_mul(24).ok_or("ht_bytes overflow")?;
        let ht_end = ht_off.checked_add(ht_bytes_len).ok_or("ht_end overflow")?;
        let scales_off = strings_off.checked_add(strings_len).ok_or("scales_off overflow")?;
        let scales_bytes = vocab_size.checked_mul(4).ok_or("scales_bytes overflow")?;
        let weights_off = scales_off.checked_add(scales_bytes).ok_or("weights_off overflow")?;
        let weights_bytes = vocab_size.checked_mul(dim).ok_or("weights_bytes overflow")?;
        let expected_end = weights_off.checked_add(weights_bytes).ok_or("expected_end overflow")?;
        if ht_off < 48 || ht_end > buf.len() || scales_off > buf.len() || expected_end > buf.len() {
            return Err(format!("corrupt PIDX bounds: len={}, ht_end={}, end={}", buf.len(), ht_end, expected_end));
        }

        let mut ht = Vec::with_capacity(ht_cap);
        let mut has_empty_slot = false;
        for i in 0..ht_cap {
            let o = ht_off + i * 24;
            let key_hash = u64::from_le_bytes(buf[o..o + 8].try_into().unwrap());
            let str_off = u32::from_le_bytes(buf[o + 8..o + 12].try_into().unwrap());
            let str_len = u16::from_le_bytes(buf[o + 12..o + 14].try_into().unwrap());
            let tok_id = u32::from_le_bytes(buf[o + 16..o + 20].try_into().unwrap());
            let score = f32::from_le_bytes(buf[o + 20..o + 24].try_into().unwrap());
            if str_len == 0 {
                has_empty_slot = true;
            } else {
                let s_end = (str_off as usize).checked_add(str_len as usize).ok_or("str_end overflow")?;
                if s_end > strings_len || (tok_id as usize) >= vocab_size || !score.is_finite() {
                    return Err("corrupt PIDX hash entry".to_string());
                }
            }
            ht.push(HashEntry { key_hash, str_off, str_len, _pad: 0, tok_id, score });
        }
        if !has_empty_slot {
            return Err("corrupt PIDX: hash table completely full".to_string());
        }
        let strings = buf[strings_off..strings_off + strings_len].to_vec();
        let mut scales = Vec::with_capacity(vocab_size);
        for i in 0..vocab_size {
            let o = scales_off + i * 4;
            scales.push(f32::from_le_bytes(buf[o..o + 4].try_into().unwrap()));
        }
        let weights: Vec<i8> = buf[weights_off..expected_end].iter().map(|&b| b as i8).collect();
        Ok(Self {
            vocab_size,
            dim,
            max_piece_bytes,
            ht_mask: ht_cap - 1,
            ht,
            strings,
            scales,
            weights,
        })
    }

    #[inline]
    fn lookup(&self, piece: &[u8]) -> Option<(u32, f32)> {
        let h = fnv1a_64(piece);
        let mut slot = (h as usize) & self.ht_mask;
        for _ in 0..self.ht.len() {
            let e = &self.ht[slot];
            if e.str_len == 0 {
                return None;
            }
            if e.key_hash == h && (e.str_len as usize) == piece.len() {
                let s0 = e.str_off as usize;
                if let Some(slice_bytes) = self.strings.get(s0..s0 + piece.len()) {
                    if slice_bytes == piece {
                        return Some((e.tok_id, e.score));
                    }
                }
            }
            slot = (slot + 1) & self.ht_mask;
        }
        None
    }

    /// Normalize text identically to Potion-multilingual-128M (space around ASCII punct, Metaspace ▁)
    /// and run exact Viterbi Unigram segmentation + INT8 dequantize mean-pooling + L2-normalization.
    fn encode_into(&self, text: &str, out: &mut [f32]) -> usize {
        for v in out.iter_mut() {
            *v = 0.0;
        }
        if text.is_empty() || out.len() < self.dim {
            return 0;
        }
        // Build Metaspace-normalized UTF-8 buffer (capped to 384 bytes for bounded O(1) worst-case latency)
        let mut norm = Vec::with_capacity(text.len().min(384) + 64);
        let mut last_was_space = true;
        // Always prepend Metaspace '▁' (0xE2 0x96 0x81) per prepend_scheme="always"
        norm.extend_from_slice("▁".as_bytes());
        for ch in text.chars() {
            if norm.len() >= 380 {
                break;
            }
            if ch.is_whitespace() {
                if !last_was_space {
                    norm.extend_from_slice("▁".as_bytes());
                    last_was_space = true;
                }
                continue;
            }
            let is_ascii_punct = ch.is_ascii_punctuation();
            if is_ascii_punct {
                if !last_was_space {
                    norm.extend_from_slice("▁".as_bytes());
                }
                norm.push(ch as u8);
                norm.extend_from_slice("▁".as_bytes());
                last_was_space = true;
            } else {
                let mut tmp = [0u8; 4];
                let s = ch.encode_utf8(&mut tmp);
                norm.extend_from_slice(s.as_bytes());
                last_was_space = false;
            }
        }
        // Strip trailing metaspace if any
        while norm.ends_with("▁".as_bytes()) {
            let new_len = norm.len() - 3;
            norm.truncate(new_len);
        }
        let n = norm.len();
        if n == 0 {
            return 0;
        }

        // Exact Viterbi DP over valid UTF-8 char boundaries
        let mut dp_score = vec![f32::NEG_INFINITY; n + 1];
        let mut dp_prev = vec![0usize; n + 1];
        let mut dp_tok = vec![u32::MAX; n + 1];
        dp_score[0] = 0.0;

        let mut i = 0usize;
        while i < n {
            // Advance to next valid UTF-8 boundary
            let ch_len = utf8_char_len(norm[i]).min(n - i);
            if dp_score[i].is_finite() {
                let base_s = dp_score[i];
                let mut matched_any = false;
                let max_end = (i + self.max_piece_bytes).min(n);
                let mut j = i + ch_len;
                while j <= max_end {
                    if let Some((tid, sc)) = self.lookup(&norm[i..j]) {
                        matched_any = true;
                        let cand = base_s + sc;
                        if cand > dp_score[j] {
                            dp_score[j] = cand;
                            dp_prev[j] = i;
                            dp_tok[j] = tid;
                        }
                    }
                    if j == n {
                        break;
                    }
                    j += utf8_char_len(norm[j]).min(n - j);
                }
                if !matched_any {
                    // Fallback single-char step with heavy UNK penalty
                    let j1 = i + ch_len;
                    let cand = base_s - 20.0;
                    if cand > dp_score[j1] {
                        dp_score[j1] = cand;
                        dp_prev[j1] = i;
                        dp_tok[j1] = u32::MAX;
                    }
                }
            }
            i += ch_len;
        }

        // Backtrack token IDs and accumulate dequantized INT8 vectors
        let mut pos = n;
        let mut count = 0usize;
        let dim = self.dim;
        while pos > 0 {
            let tid = dp_tok[pos];
            if (tid as usize) < self.vocab_size {
                let sc = self.scales[tid as usize];
                let w_row = &self.weights[(tid as usize) * dim..(tid as usize + 1) * dim];
                for d in 0..dim {
                    out[d] += (w_row[d] as f32) * sc;
                }
                count += 1;
            }
            let prev = dp_prev[pos];
            if prev >= pos {
                break;
            }
            pos = prev;
        }

        if count > 0 {
            let mut sq = 0.0f32;
            for d in 0..dim {
                sq += out[d] * out[d];
            }
            let inv = if sq > 1e-12 { 1.0 / sq.sqrt() } else { 0.0 };
            for d in 0..dim {
                out[d] *= inv;
            }
        }
        count
    }
}

#[inline]
fn utf8_char_len(first_byte: u8) -> usize {
    if first_byte < 0x80 {
        1
    } else if (first_byte & 0xE0) == 0xC0 {
        2
    } else if (first_byte & 0xF0) == 0xE0 {
        3
    } else {
        4
    }
}

/// Subtitle-stripped `P(x)` text projection for mathematically exact Cert-2 invariance!
/// Removes subtitle cue tokens (EngSub, HardSub, SoftSub, MultiSub, VOSE, VOSTFR, Subtitles, 字幕, 中字, 자막)
/// so adding/changing ANY subtitle cue or `.srt`/`.ass`/`.sub` file produces BIT-IDENTICAL output.
fn is_sub_marker_tok(low: &str) -> bool {
    matches!(
        low,
        "sub" | "subs" | "subbed" | "subtitle" | "subtitles" | "engsub" | "engsubs"
            | "esub" | "esubs" | "hardsub" | "hardsubs" | "softsub" | "softsubs"
            | "multisub" | "multisubs" | "vostfr" | "vose" | "vosi" | "subesp"
            | "subita" | "subfr" | "subeng" | "subpt" | "subger" | "fansub" | "fansubs"
            | "chs" | "cht" | "big5" | "gb" | "srt" | "ass" | "ssa" | "vtt" | "pgs" | "sup"
    ) || low.ends_with("sub")
        || low.ends_with("subs")
        || low.starts_with("subtit")
}

fn is_lang_modifier_tok(low: &str) -> bool {
    matches!(
        low,
        "en" | "eng" | "english" | "es" | "esp" | "spa" | "spanish" | "fr" | "fre" | "fra" | "french"
            | "de" | "ger" | "deu" | "german" | "it" | "ita" | "italian" | "pt" | "por" | "portuguese"
            | "ru" | "rus" | "russian" | "jp" | "jpn" | "japanese" | "kr" | "kor" | "korean"
            | "zh" | "zho" | "cn" | "chi" | "chinese" | "pl" | "pol" | "polish" | "nl" | "dut" | "dutch"
            | "ar" | "ara" | "arabic" | "hi" | "hin" | "hindi" | "multi" | "dual" | "hard" | "soft" | "cc" | "sdh"
    )
}

fn project_audio_px_text(name: &str) -> String {
    let cleaned = name
        .replace("字幕", " ")
        .replace("中字", " ")
        .replace("简中", " ")
        .replace("繁中", " ")
        .replace("雙語", " ")
        .replace("双语", " ")
        .replace("자막", " ");
    let mut toks: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in cleaned.chars() {
        if ch.is_alphanumeric() {
            cur.push(ch);
        } else if !cur.is_empty() {
            toks.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        toks.push(cur);
    }
    // Drop subtitle tokens AND any adjacent `<lang> sub(s)` / `sub(s) <lang>` modifiers!
    let mut drop_mask = vec![false; toks.len()];
    let lows: Vec<String> = toks.iter().map(|t| t.to_ascii_lowercase()).collect();
    for i in 0..toks.len() {
        if is_sub_marker_tok(&lows[i]) {
            drop_mask[i] = true;
            // ONLY bare generic subtitle words ("sub", "subs", "subbed", "subtitle", "subtitles")
            // consume an adjacent standalone language modifier (e.g. "English Subs"); compound tags
            // like "EngSub" or "HardSub" NEVER eat preceding spoken-audio language tags like "JPN"!
            let is_bare_sub = matches!(lows[i].as_str(), "sub" | "subs" | "subbed" | "subtitle" | "subtitles");
            if is_bare_sub {
                if i > 0 && is_lang_modifier_tok(&lows[i - 1]) {
                    drop_mask[i - 1] = true;
                }
                if i + 1 < toks.len() && is_lang_modifier_tok(&lows[i + 1]) {
                    drop_mask[i + 1] = true;
                }
            }
        }
    }
    let mut out = String::with_capacity(name.len());
    for (i, t) in toks.into_iter().enumerate() {
        if !drop_mask[i] {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(&t);
        }
    }
    out
}

/// Check if a file path extension is a subtitle file (stripped completely from P(x)!).
#[inline]
fn is_subtitle_ext(ext: &str) -> bool {
    matches!(ext, "srt" | "ass" | "ssa" | "sub" | "idx" | "vtt" | "sup" | "pgs" | "smi" | "lrc")
}

#[inline]
fn is_subtitle_dir_path(path_raw: &str) -> bool {
    let mut it = path_raw.split(['/', '\\']).peekable();
    while let Some(seg) = it.next() {
        if it.peek().is_none() {
            break; // filename itself is not a directory segment
        }
        let low = seg.trim().to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "sub" | "subs" | "subtitle" | "subtitles" | "engsub" | "engsubs" | "esub" | "esubs"
            | "fansub" | "fansubs" | "multisub" | "multisubs" | "softsub" | "softsubs" | "vobsub" | "vobsubs"
        ) || low.starts_with("subs_") || low.starts_with("subs-") || low.starts_with("subs.") || low.starts_with("subs ")
            || low.starts_with("sub_") || low.starts_with("sub-") || low.starts_with("sub.") || low.starts_with("sub ")
            || low.starts_with("subtitle")
        {
            return true;
        }
    }
    false
}

#[inline]
fn is_video_ext(ext: &str) -> bool {
    matches!(ext, "mkv" | "mp4" | "avi" | "mov" | "wmv" | "m4v" | "ts" | "m2ts" | "flv" | "webm" | "mpg" | "mpeg" | "vob")
}

#[inline]
fn is_audio_ext(ext: &str) -> bool {
    matches!(ext, "mp3" | "flac" | "m4a" | "aac" | "ogg" | "opus" | "wav" | "alac" | "ape" | "wma" | "m4b")
}

#[inline]
fn is_ebook_ext(ext: &str) -> bool {
    matches!(ext, "epub" | "mobi" | "azw3" | "azw" | "pdf" | "djvu" | "fb2" | "lit")
}

#[inline]
fn is_comic_ext(ext: &str) -> bool {
    matches!(ext, "cbz" | "cbr" | "cb7" | "cbt")
}

#[inline]
fn is_archive_ext(ext: &str) -> bool {
    matches!(ext, "zip" | "rar" | "7z" | "tar" | "gz" | "bz2" | "xz")
}

#[inline]
fn is_exec_ext(ext: &str) -> bool {
    matches!(ext, "exe" | "msi" | "bat" | "cmd" | "ps1" | "com" | "apk" | "dmg" | "pkg" | "appimage" | "lnk" | "scr" | "vbs" | "hta")
}

#[inline]
fn is_image_ext(ext: &str) -> bool {
    matches!(ext, "jpg" | "jpeg" | "png" | "webp" | "gif" | "bmp" | "tif" | "tiff" | "psd")
}

#[inline]
fn is_game_data_ext(ext: &str) -> bool {
    matches!(
        ext,
        "bin" | "pak" | "vpk" | "wad" | "bsa" | "ba2" | "esm" | "esp" | "obb" | "nsp" | "xci"
            | "cia" | "nds" | "gba" | "rom" | "mdf" | "mds" | "forge" | "upk" | "uasset"
            | "assets" | "unity3d" | "rpf" | "cpk" | "arc" | "afs" | "bik" | "bk2" | "doi"
    )
}

#[inline]
fn is_sw_data_ext(ext: &str) -> bool {
    matches!(
        ext,
        "dll" | "so" | "dylib" | "cab" | "msp" | "msu" | "deb" | "rpm" | "whl" | "jar"
            | "py" | "rb" | "go" | "rs" | "c" | "cpp" | "h" | "cs" | "java" | "ts" | "tsx"
            | "json" | "yaml" | "yml" | "toml" | "ini" | "cfg" | "xml" | "plist" | "vst" | "vst3" | "aaxplugin"
    )
}

/// Extract 64-D rich core structural/script/file/size/domain features + 16-D strictly Cert-2-invariant P(x)
/// audio features + video_capable flag + compact top-4 filename string in ONE zero-copy pass!
fn extract_single_pass_feats(
    name: &str,
    size_bytes: u64,
    files_joined: &str,
    core_out: &mut [f32],     // len >= 64
    audio_px_out: &mut [f32], // len >= 16
    top_files_out: &mut String,
) -> u8 {
    for v in core_out.iter_mut() { *v = 0.0; }
    for v in audio_px_out.iter_mut() { *v = 0.0; }

    // 1. Single UTF-8 scan of title for scripts, brackets, digits
    let mut n_nonws = 0u32;
    let mut n_han = 0u32;
    let mut n_hira = 0u32;
    let mut n_kata = 0u32;
    let mut n_hang = 0u32;
    let mut n_cyr = 0u32;
    let mut n_lat = 0u32;
    let mut n_dig = 0u32;
    let mut n_brack = 0u32;
    let mut has_bidi = 0.0f32;
    for ch in name.chars() {
        if ch.is_whitespace() { continue; }
        n_nonws += 1;
        let o = ch as u32;
        if (0x4E00..=0x9FFF).contains(&o) || (0x3400..=0x4DBF).contains(&o) { n_han += 1; }
        else if (0x3040..=0x309F).contains(&o) { n_hira += 1; }
        else if (0x30A0..=0x30FF).contains(&o) || (0xFF66..=0xFF9D).contains(&o) { n_kata += 1; }
        else if (0xAC00..=0xD7AF).contains(&o) { n_hang += 1; }
        else if (0x0400..=0x04FF).contains(&o) { n_cyr += 1; }
        else if ch.is_ascii_alphabetic() || (0x00C0..=0x024F).contains(&o) { n_lat += 1; }
        else if ch.is_ascii_digit() { n_dig += 1; }
        if matches!(ch, '[' | ']' | '【' | '】' | '「' | '」') { n_brack += 1; }
        if (0x202A..=0x202E).contains(&o) || (0x2066..=0x2069).contains(&o) { has_bidi = 1.0; }
    }
    let inv_n = 1.0 / (n_nonws.max(1) as f32);
    core_out[0] = (name.len() as f32).ln_1p();
    core_out[1] = (size_bytes as f32).ln_1p();
    core_out[2] = (n_han as f32) * inv_n;
    core_out[3] = (n_hira as f32) * inv_n;
    core_out[4] = (n_kata as f32) * inv_n;
    core_out[5] = (n_hang as f32) * inv_n;
    core_out[6] = (n_cyr as f32) * inv_n;
    core_out[7] = (n_lat as f32) * inv_n;
    core_out[8] = (n_dig as f32) * inv_n;
    core_out[9] = (n_brack as f32).ln_1p();
    core_out[10] = has_bidi;

    // 2. Single scan of file list (strictly separating subtitle files from P(x)!)
    top_files_out.clear();
    let mut n_files = 0u32;
    let mut n_vid = 0u32;
    let mut n_vid_px = 0u32;
    let mut n_aud_px = 0u32;
    let mut n_aud = 0u32;
    let mut n_ebk = 0u32;
    let mut n_com = 0u32;
    let mut n_sub = 0u32;
    let mut n_arc = 0u32;
    let mut n_exe = 0u32;
    let mut n_iso = 0u32;
    let mut n_url = 0u32;
    let mut n_img = 0u32;
    let mut n_gdata = 0u32;
    let mut n_swdata = 0u32;
    let mut n_m4b = 0u32;
    let mut n_flac = 0u32;
    let mut n_mp3 = 0u32;
    let mut n_cue_log = 0u32;
    let mut n_pdf = 0u32;
    let mut n_epub = 0u32;
    let mut vid_bytes = 0u64;
    let mut aud_bytes = 0u64;
    let mut ebk_bytes = 0u64;
    let mut com_bytes = 0u64;
    let mut img_bytes = 0u64;
    let mut gdata_bytes = 0u64;
    let mut swdata_bytes = 0u64;
    let mut arc_bytes = 0u64;
    let mut sum_file_bytes = 0u64;
    let mut max_file_bytes = 0u64;
    let mut max_depth = 0u32;
    let mut has_tiny_vid = 0.0f32;
    let mut has_chapter_file = 0.0f32;
    let mut has_track_file = 0.0f32;
    let mut has_lesson_file = 0.0f32;
    let mut has_ep_file = 0.0f32;
    let mut has_adult_file = 0.0f32;
    let mut top_added = 0usize;
    let mut px_file_has_eng_dub = 0.0f32;
    let mut px_file_has_non_eng = 0.0f32;

    for line in files_joined.split('\n') {
        if line.is_empty() { continue; }
        n_files += 1;
        let (path_raw, sz) = match line.rsplit_once('\t') {
            Some((p, s)) => (p, s.parse::<u64>().unwrap_or(0)),
            None => (line, 0u64),
        };
        sum_file_bytes = sum_file_bytes.saturating_add(sz);
        if sz > max_file_bytes { max_file_bytes = sz; }
        let depth = path_raw.bytes().filter(|&b| b == b'/' || b == b'\\').count() as u32;
        if depth > max_depth { max_depth = depth; }
        let base_raw = path_raw.rsplit(['/', '\\']).next().unwrap_or(path_raw);
        let ext_low = base_raw
            .rsplit_once('.')
            .map(|(_, e)| e.trim_end_matches([' ', '.']).to_ascii_lowercase())
            .unwrap_or_default();
        let b_low = base_raw.to_ascii_lowercase();

        if top_added < 5 && !is_subtitle_ext(&ext_low) && !matches!(ext_low.as_str(), "nfo" | "sfv" | "txt" | "jpg" | "png") {
            if !top_files_out.is_empty() { top_files_out.push(' '); }
            // Keep first 36 chars of distinctive member filename for Potion context
            for ch in base_raw.chars().take(36) { top_files_out.push(ch); }
            top_added += 1;
        }

        if b_low.contains("chapter") || b_low.contains("part ") || b_low.contains("part_") || b_low.contains("disc ") || b_low.contains("cd0") {
            has_chapter_file = 1.0;
        }
        if b_low.contains("lesson") || b_low.contains("lecture") || b_low.contains("module") || b_low.contains("section") || b_low.contains("tutorial") {
            has_lesson_file = 1.0;
        }
        if b_low.contains("s01e") || b_low.contains("s02e") || b_low.contains("episode") || b_low.contains(" - 01") || b_low.contains("ep01") {
            has_ep_file = 1.0;
        }
        if b_low.contains("xxx") || b_low.contains("hentai") || b_low.contains("porn") || b_low.contains("jav") || b_low.contains("r18") || b_low.contains("nsfw") || b_low.contains("eroge") {
            has_adult_file = 1.0;
        }

        if is_subtitle_ext(&ext_low) {
            n_sub += 1;
            continue;
        }
        if is_video_ext(&ext_low) {
            n_vid += 1;
            vid_bytes = vid_bytes.saturating_add(sz);
            if sz < 2 * 1024 * 1024 { has_tiny_vid = 1.0; }
            if !is_subtitle_dir_path(path_raw) {
                n_vid_px += 1;
                let p_low = project_audio_px_text(path_raw).to_ascii_lowercase();
                if p_low.contains("eng dub") || p_low.contains("english") || p_low.contains("dual audio") {
                    px_file_has_eng_dub = 1.0;
                }
                if p_low.contains("french") || p_low.contains("german") || p_low.contains("spanish")
                    || p_low.contains("russian") || p_low.contains("italian") || p_low.contains("hindi")
                    || p_low.contains("japanese") || p_low.contains("korean")
                {
                    px_file_has_non_eng = 1.0;
                }
            }
        } else if is_audio_ext(&ext_low) {
            n_aud += 1;
            if !is_subtitle_dir_path(path_raw) {
                n_aud_px += 1;
            }
            aud_bytes = aud_bytes.saturating_add(sz);
            if ext_low == "m4b" { n_m4b += 1; }
            else if ext_low == "flac" { n_flac += 1; }
            else if ext_low == "mp3" { n_mp3 += 1; }
            if b_low.starts_with("01") || b_low.starts_with("02") || b_low.contains(" - ") {
                has_track_file = 1.0;
            }
        } else if is_ebook_ext(&ext_low) {
            n_ebk += 1;
            ebk_bytes = ebk_bytes.saturating_add(sz);
            if ext_low == "pdf" { n_pdf += 1; }
            else if ext_low == "epub" || ext_low == "mobi" || ext_low == "azw3" { n_epub += 1; }
        } else if is_comic_ext(&ext_low) {
            n_com += 1;
            com_bytes = com_bytes.saturating_add(sz);
        } else if is_image_ext(&ext_low) {
            n_img += 1;
            img_bytes = img_bytes.saturating_add(sz);
        } else if is_game_data_ext(&ext_low) {
            n_gdata += 1;
            gdata_bytes = gdata_bytes.saturating_add(sz);
        } else if is_sw_data_ext(&ext_low) {
            n_swdata += 1;
            swdata_bytes = swdata_bytes.saturating_add(sz);
        } else if is_archive_ext(&ext_low) {
            n_arc += 1;
            arc_bytes = arc_bytes.saturating_add(sz);
        } else if is_exec_ext(&ext_low) {
            n_exe += 1;
        } else if ext_low == "iso" || ext_low == "img" {
            n_iso += 1;
        } else if ext_low == "url" || ext_low == "webloc" {
            n_url += 1;
        } else if ext_low == "cue" || ext_low == "log" || ext_low == "m3u" || ext_low == "m3u8" {
            n_cue_log += 1;
        }
    }

    let tot_b = (size_bytes.max(sum_file_bytes).max(1)) as f32;
    let nf_f = (n_files.max(1)) as f32;
    core_out[11] = (n_files as f32).ln_1p();
    core_out[12] = (n_vid as f32).ln_1p();
    core_out[13] = (n_aud as f32).ln_1p();
    core_out[14] = (n_ebk as f32).ln_1p();
    core_out[15] = (n_com as f32).ln_1p();
    core_out[16] = (n_sub as f32).ln_1p();
    core_out[17] = (n_arc as f32).ln_1p();
    core_out[18] = (n_exe as f32).ln_1p();
    core_out[19] = (n_iso as f32).ln_1p();
    core_out[20] = (n_url as f32).ln_1p();
    core_out[21] = (vid_bytes as f32).ln_1p();
    core_out[22] = (aud_bytes as f32).ln_1p();
    core_out[23] = (ebk_bytes as f32).ln_1p();
    core_out[24] = (max_depth.min(10) as f32) / 10.0;
    core_out[25] = has_tiny_vid;

    // Release lexical cues on lowercase title
    let nl = name.to_ascii_lowercase();
    let has_any = |pats: &[&str]| -> f32 {
        if pats.iter().any(|p| nl.contains(p)) { 1.0 } else { 0.0 }
    };
    core_out[26] = has_any(&["1080p", "2160p", "720p", "bluray", "web-dl", "webrip", "hdtv", "remux", "x264", "x265", "hevc"]);
    core_out[27] = has_any(&["s01", "s02", "s03", "s04", "s05", "season", "episode", "complete", "e01", "e02"]);
    core_out[28] = has_any(&["repack", "fitgirl", "dodi", "codex", "skidrow", "plaza", "gog", "steamrip", "rune", "tenoke", "elamigos", "dlc", "nsz", "nsp", "xci"]);
    core_out[29] = has_any(&["udemy", "coursera", "pluralsight", "masterclass", "bootcamp", "course", "tutorial", "packt", "oreilly", "domestika", "linkedin learning"]);
    core_out[30] = has_any(&["xxx", "jav", "hentai", "onlyfans", "porn", "nsfw", "r18", "eroge", "doujin", "成年", "brazzers", "naughty", "mfc", "chaturbate"]);
    core_out[31] = has_any(&["audiobook", "m4b", "unabridged", "librivox", "audible", "narrated", "read by", "audio book"]);

    // Rich dims 32..63: byte-shares, audio/ebook/comic/game/software specialization!
    core_out[32] = (n_img as f32).ln_1p();
    core_out[33] = (n_gdata as f32).ln_1p();
    core_out[34] = (n_swdata as f32).ln_1p();
    core_out[35] = (n_m4b as f32).ln_1p();
    core_out[36] = (n_flac as f32).ln_1p();
    core_out[37] = (n_mp3 as f32).ln_1p();
    core_out[38] = (n_cue_log as f32).ln_1p();
    core_out[39] = (n_pdf as f32).ln_1p();
    core_out[40] = (n_epub as f32).ln_1p();
    core_out[41] = (vid_bytes as f32) / tot_b;
    core_out[42] = (aud_bytes as f32) / tot_b;
    core_out[43] = (ebk_bytes as f32) / tot_b;
    core_out[44] = (com_bytes as f32) / tot_b;
    core_out[45] = (img_bytes as f32) / tot_b;
    core_out[46] = (gdata_bytes as f32) / tot_b;
    core_out[47] = (swdata_bytes as f32) / tot_b;
    core_out[48] = (arc_bytes as f32) / tot_b;
    core_out[49] = ((sum_file_bytes as f32) / nf_f).ln_1p();
    core_out[50] = (max_file_bytes as f32).ln_1p();
    core_out[51] = if n_aud > 0 { ((aud_bytes as f32) / (n_aud as f32)).ln_1p() } else { 0.0 };
    core_out[52] = if n_vid > 0 { ((vid_bytes as f32) / (n_vid as f32)).ln_1p() } else { 0.0 };
    core_out[53] = has_chapter_file;
    core_out[54] = has_track_file;
    core_out[55] = has_lesson_file;
    core_out[56] = has_ep_file;
    core_out[57] = has_adult_file;
    core_out[58] = has_any(&["flac", "320kbps", "mp3", "discography", "ost", "soundtrack", "vinyl", "album", "ep]", "single", "va -", "various artists"]);
    core_out[59] = has_any(&["x64", "x86", "win64", "macos", "linux", "android", "portable", "crack", "keygen", "patch", "multilingual", "vst", "adobe", "autodesk", "windows 11"]);
    core_out[60] = has_any(&["epub", "pdf", "mobi", "azw3", "magazine", "edition", "press", "handbook", "textbook", "true pdf"]);
    core_out[61] = has_any(&["manga", "comic", "cbz", "cbr", "webtoon", "manhwa", "manhua", "一般コミック", "vol.", "ch.", "tankobon", "marvel", "dc comics"]);
    core_out[62] = if n_files == 0 { 1.0 } else { 0.0 }; // bare-title flag
    core_out[63] = (n_aud as f32) / nf_f;

    // 3. Strictly subtitle-stripped P(x) audio features (ZERO dependence on n_sub or subtitle tokens!)
    let px_name = project_audio_px_text(name);
    let mut px_nonws = 0u32;
    let mut px_han = 0u32;
    let mut px_kana = 0u32;
    let mut px_hang = 0u32;
    let mut px_cyr = 0u32;
    let mut px_lat = 0u32;
    for ch in px_name.chars() {
        if ch.is_whitespace() { continue; }
        px_nonws += 1;
        let o = ch as u32;
        if (0x4E00..=0x9FFF).contains(&o) || (0x3400..=0x4DBF).contains(&o) { px_han += 1; }
        else if (0x3040..=0x30FF).contains(&o) || (0xFF66..=0xFF9D).contains(&o) { px_kana += 1; }
        else if (0xAC00..=0xD7AF).contains(&o) { px_hang += 1; }
        else if (0x0400..=0x04FF).contains(&o) { px_cyr += 1; }
        else if ch.is_ascii_alphabetic() || (0x00C0..=0x024F).contains(&o) { px_lat += 1; }
    }
    let inv_px = 1.0 / (px_nonws.max(1) as f32);
    let px_low = px_name.to_ascii_lowercase();
    let px_has = |pats: &[&str]| -> f32 {
        if pats.iter().any(|p| px_low.contains(p)) { 1.0 } else { 0.0 }
    };
    audio_px_out[0] = (px_han as f32) * inv_px;
    audio_px_out[1] = (px_kana as f32) * inv_px;
    audio_px_out[2] = (px_hang as f32) * inv_px;
    audio_px_out[3] = (px_cyr as f32) * inv_px;
    audio_px_out[4] = (px_lat as f32) * inv_px;
    audio_px_out[5] = px_has(&["english", "eng dub", "eng-dub", "en dub", "english dub"]);
    audio_px_out[6] = px_has(&["dual audio", "dual-audio", "multi audio", "multi-audio", "multi"]);
    audio_px_out[7] = px_has(&["french", "truefrench", "vff", "vfq", "vf2", "français"]);
    audio_px_out[8] = px_has(&["german", "deutsch", "ger"]);
    audio_px_out[9] = px_has(&["spanish", "latino", "castellano", "espanol", "español", "spa"]);
    audio_px_out[10] = px_has(&["italian", "ita", "portuguese", "dublado", "pt-br", "polish", "lektor", "pl"]);
    audio_px_out[11] = px_has(&["russian", "rus", "dub", "mvo", "avo", "ukr"]);
    audio_px_out[12] = px_has(&["hindi", "tamil", "telugu", "malayalam", "kannada", "punjabi", "bollywood", "bengali"]);
    audio_px_out[13] = px_has(&["japanese", "jpn", "korean", "kor", "chinese", "mandarin", "cantonese", "raw", "bdmv"]);
    audio_px_out[14] = px_file_has_eng_dub;
    audio_px_out[15] = px_file_has_non_eng;

    // Video/Audio-head gating flag (STRICTLY P(x)-invariant: depends ONLY on video/audiobook/course cues, NEVER subtitles!)
    let video_capable = n_vid_px > 0 || core_out[26] > 0.0 || core_out[27] > 0.0 || core_out[29] > 0.0 || n_aud_px > 0;
    if video_capable { 1 } else { 0 }
}

// ============================================================================
// C-ABI EXPORTS (called directly from Python ctypes / numpy with ZERO overhead)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn armiger_pidx_open(path_ptr: *const c_char) -> *mut PotionTable {
    if path_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(path_str) = CStr::from_ptr(path_ptr).to_str() else {
        return std::ptr::null_mut();
    };
    match PotionTable::load(path_str) {
        Ok(tbl) => Box::into_raw(Box::new(tbl)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn armiger_pidx_close(handle: *mut PotionTable) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn armiger_pidx_info(
    handle: *const PotionTable,
    out_vocab: *mut u32,
    out_dim: *mut u32,
) -> c_int {
    if handle.is_null() {
        return -1;
    }
    let tbl = &*handle;
    if !out_vocab.is_null() { *out_vocab = tbl.vocab_size as u32; }
    if !out_dim.is_null() { *out_dim = tbl.dim as u32; }
    0
}

/// Single-call batch featurizer: extracts Potion-128M (256-D), P(x) subtitle-stripped Potion-128M (256-D),
/// core structural features (32-D), P(x) audio features (16-D), and video_capable flag for N rows in ONE C-ABI call!
#[no_mangle]
pub unsafe extern "C" fn armiger_featurize_batch(
    handle: *const PotionTable,
    n_rows: usize,
    names_ptrs: *const *const c_char,
    sizes: *const u64,
    files_ptrs: *const *const c_char,
    out_potion_core: *mut f32,
    out_potion_px: *mut f32,
    out_core_feats: *mut f32,
    out_audio_px_feats: *mut f32,
    out_video_capable: *mut u8,
) -> c_int {
    if n_rows == 0 {
        return 0;
    }
    if handle.is_null()
        || names_ptrs.is_null()
        || sizes.is_null()
        || files_ptrs.is_null()
        || out_potion_core.is_null()
        || out_potion_px.is_null()
        || out_core_feats.is_null()
        || out_audio_px_feats.is_null()
        || out_video_capable.is_null()
    {
        return -1;
    }
    let tbl = &*handle;
    let dim = tbl.dim;
    let Some(pot_len) = n_rows.checked_mul(dim) else { return -2; };
    let Some(core_len) = n_rows.checked_mul(64) else { return -2; };
    let Some(aud_len) = n_rows.checked_mul(16) else { return -2; };
    let names = slice::from_raw_parts(names_ptrs, n_rows);
    let szs = slice::from_raw_parts(sizes, n_rows);
    let files = slice::from_raw_parts(files_ptrs, n_rows);
    let pot_core = slice::from_raw_parts_mut(out_potion_core, pot_len);
    let pot_px = slice::from_raw_parts_mut(out_potion_px, pot_len);
    let c_feats = slice::from_raw_parts_mut(out_core_feats, core_len);
    let a_feats = slice::from_raw_parts_mut(out_audio_px_feats, aud_len);
    let v_cap = slice::from_raw_parts_mut(out_video_capable, n_rows);
    let mut top_files_buf = String::with_capacity(200);
    let mut pot_text_buf = String::with_capacity(384);

    for i in 0..n_rows {
        let nm_cow = if names[i].is_null() {
            std::borrow::Cow::Borrowed("")
        } else {
            CStr::from_ptr(names[i]).to_string_lossy()
        };
        let fl_cow = if files[i].is_null() {
            std::borrow::Cow::Borrowed("")
        } else {
            CStr::from_ptr(files[i]).to_string_lossy()
        };
        let nm = nm_cow.as_ref();
        let fl = fl_cow.as_ref();
        let vc = extract_single_pass_feats(
            nm,
            szs[i],
            fl,
            &mut c_feats[i * 64..(i + 1) * 64],
            &mut a_feats[i * 16..(i + 1) * 16],
            &mut top_files_buf,
        );
        // Fuse name + compact top member filenames into potion_core for rich music/audiobook/course/game semantics!
        pot_text_buf.clear();
        pot_text_buf.push_str(nm);
        if !top_files_buf.is_empty() {
            pot_text_buf.push(' ');
            pot_text_buf.push_str(&top_files_buf);
        }
        tbl.encode_into(&pot_text_buf, &mut pot_core[i * dim..(i + 1) * dim]);
        v_cap[i] = vc;
        if vc != 0 {
            let px_txt = project_audio_px_text(nm);
            tbl.encode_into(&px_txt, &mut pot_px[i * dim..(i + 1) * dim]);
        } else {
            for v in &mut pot_px[i * dim..(i + 1) * dim] {
                *v = 0.0;
            }
        }
    }
    0
}

/// Fast signed CRC32 char-ngram (n=3,4,5) sparse dot product matching Python `hashed_lex`/`safety_lex`.
#[no_mangle]
pub unsafe extern "C" fn armiger_char_ngram_dot(
    text_ptr: *const c_char,
    weights_ptr: *const f32,
    n_bins: usize,
    seed: u32,
) -> f32 {
    if text_ptr.is_null() || weights_ptr.is_null() || !n_bins.is_power_of_two() {
        return 0.0;
    }
    let Ok(s) = CStr::from_ptr(text_ptr).to_str() else {
        return 0.0;
    };
    let weights = slice::from_raw_parts(weights_ptr, n_bins);
    let chars: Vec<char> = s.chars().take(360).collect();
    let l = chars.len();
    if l < 3 {
        return 0.0;
    }
    let mask = (n_bins - 1) as u32;
    let sign_bit = n_bins as u32;
    // Small stack-like accumulation via sorted indices -> exact L2 norm matching Python!
    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(l * 3);
    let mut utf8_buf = String::with_capacity(24);
    for &n in &[3usize, 4, 5] {
        if l < n { continue; }
        for j in 0..=(l - n) {
            utf8_buf.clear();
            for &c in &chars[j..j + n] {
                utf8_buf.push(c);
            }
            let h = crc32_seeded(utf8_buf.as_bytes(), seed);
            let idx = h & mask;
            let val = if (h & sign_bit) != 0 { 1.0f32 } else { -1.0f32 };
            pairs.push((idx, val));
        }
    }
    if pairs.is_empty() {
        return 0.0;
    }
    pairs.sort_unstable_by_key(|p| p.0);
    let mut dot = 0.0f32;
    let mut sq = 0.0f32;
    let mut i = 0;
    while i < pairs.len() {
        let idx = pairs[i].0;
        let mut sum = pairs[i].1;
        i += 1;
        while i < pairs.len() && pairs[i].0 == idx {
            sum += pairs[i].1;
            i += 1;
        }
        if sum != 0.0 {
            sq += sum * sum;
            dot += sum * weights[idx as usize];
        }
    }
    if sq > 1e-12 { dot / sq.sqrt() } else { 0.0 }
}

impl PotionTable {
    /// Run Viterbi Unigram segmentation and write up to `max_toks` 1-based token IDs (`1..=vocab_size`, 0=PAD).
    fn tokenize_into(&self, text: &str, out_ids: &mut [u32]) -> usize {
        for v in out_ids.iter_mut() { *v = 0; }
        if text.is_empty() || out_ids.is_empty() { return 0; }
        let mut norm = Vec::with_capacity(text.len().min(384) + 64);
        let mut last_was_space = true;
        norm.extend_from_slice("▁".as_bytes());
        for ch in text.chars() {
            if norm.len() >= 380 { break; }
            if ch.is_whitespace() {
                if !last_was_space { norm.extend_from_slice("▁".as_bytes()); last_was_space = true; }
                continue;
            }
            if ch.is_ascii_punctuation() {
                if !last_was_space { norm.extend_from_slice("▁".as_bytes()); }
                norm.push(ch as u8);
                norm.extend_from_slice("▁".as_bytes());
                last_was_space = true;
            } else {
                let mut tmp = [0u8; 4];
                norm.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                last_was_space = false;
            }
        }
        while norm.ends_with("▁".as_bytes()) { norm.truncate(norm.len() - 3); }
        let n = norm.len();
        if n == 0 { return 0; }
        let mut dp_score = vec![f32::NEG_INFINITY; n + 1];
        let mut dp_prev = vec![0usize; n + 1];
        let mut dp_tok = vec![u32::MAX; n + 1];
        dp_score[0] = 0.0;
        let mut i = 0usize;
        while i < n {
            let ch_len = utf8_char_len(norm[i]).min(n - i);
            if dp_score[i].is_finite() {
                let base_s = dp_score[i];
                let mut matched_any = false;
                let max_end = (i + self.max_piece_bytes).min(n);
                let mut j = i + ch_len;
                while j <= max_end {
                    if let Some((tid, sc)) = self.lookup(&norm[i..j]) {
                        matched_any = true;
                        let cand = base_s + sc;
                        if cand > dp_score[j] { dp_score[j] = cand; dp_prev[j] = i; dp_tok[j] = tid; }
                    }
                    if j == n { break; }
                    j += utf8_char_len(norm[j]).min(n - j);
                }
                if !matched_any {
                    let j1 = i + ch_len;
                    let cand = base_s - 20.0;
                    if cand > dp_score[j1] { dp_score[j1] = cand; dp_prev[j1] = i; dp_tok[j1] = u32::MAX; }
                }
            }
            i += ch_len;
        }
        let mut rev: Vec<u32> = Vec::with_capacity(out_ids.len());
        let mut pos = n;
        while pos > 0 {
            let tid = dp_tok[pos];
            if (tid as usize) < self.vocab_size { rev.push(tid + 1); }
            let prev = dp_prev[pos];
            if prev >= pos { break; }
            pos = prev;
        }
        rev.reverse();
        let take = rev.len().min(out_ids.len());
        out_ids[..take].copy_from_slice(&rev[..take]);
        take
    }

    fn dequant_table_into(&self, out_fp32: &mut [f32]) {
        // Row 0 is PAD (zeros); rows 1..=vocab_size are dequantized INT8 Potion vectors!
        let dim = self.dim;
        for v in out_fp32[..dim].iter_mut() { *v = 0.0; }
        for tid in 0..self.vocab_size {
            let sc = self.scales[tid];
            let src = &self.weights[tid * dim..(tid + 1) * dim];
            let dst = &mut out_fp32[(tid + 1) * dim..(tid + 2) * dim];
            for d in 0..dim {
                dst[d] = (src[d] as f32) * sc;
            }
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn armiger_pidx_tokenize_batch(
    handle: *const PotionTable,
    n_rows: usize,
    max_toks: usize,
    texts_ptrs: *const *const c_char,
    out_ids: *mut u32,
) -> c_int {
    if n_rows == 0 || max_toks == 0 { return 0; }
    if handle.is_null() || texts_ptrs.is_null() || out_ids.is_null() { return -1; }
    let Some(tot) = n_rows.checked_mul(max_toks) else { return -2; };
    let tbl = &*handle;
    let ptrs = slice::from_raw_parts(texts_ptrs, n_rows);
    let ids = slice::from_raw_parts_mut(out_ids, tot);
    for i in 0..n_rows {
        let s_cow = if ptrs[i].is_null() { std::borrow::Cow::Borrowed("") } else { CStr::from_ptr(ptrs[i]).to_string_lossy() };
        tbl.tokenize_into(s_cow.as_ref(), &mut ids[i * max_toks..(i + 1) * max_toks]);
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn armiger_pidx_dequant_seq(
    handle: *const PotionTable,
    n_rows: usize,
    seq_len: usize,
    tok_ids: *const u32,
    out_seq_emb: *mut f32,
) -> c_int {
    if n_rows == 0 || seq_len == 0 { return 0; }
    if handle.is_null() || tok_ids.is_null() || out_seq_emb.is_null() { return -1; }
    let tbl = &*handle;
    let dim = tbl.dim;
    let Some(n_tok) = n_rows.checked_mul(seq_len) else { return -2; };
    let Some(n_floats) = n_tok.checked_mul(dim) else { return -2; };
    let ids = slice::from_raw_parts(tok_ids, n_tok);
    let dst = slice::from_raw_parts_mut(out_seq_emb, n_floats);
    for (idx, &tid1) in ids.iter().enumerate() {
        let row_dst = &mut dst[idx * dim..(idx + 1) * dim];
        if tid1 == 0 || (tid1 as usize) > tbl.vocab_size {
            for v in row_dst.iter_mut() { *v = 0.0; }
        } else {
            let tid = (tid1 - 1) as usize;
            let sc = tbl.scales[tid];
            let src = &tbl.weights[tid * dim..(tid + 1) * dim];
            for d in 0..dim {
                row_dst[d] = (src[d] as f32) * sc;
            }
        }
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn armiger_pidx_export_table_fp32(
    handle: *const PotionTable,
    out_fp32: *mut f32,
    out_len: usize,
) -> c_int {
    if handle.is_null() || out_fp32.is_null() { return -1; }
    let tbl = &*handle;
    let Some(need) = (tbl.vocab_size + 1).checked_mul(tbl.dim) else { return -2; };
    if out_len < need { return -3; }
    tbl.dequant_table_into(slice::from_raw_parts_mut(out_fp32, need));
    0
}


// ============================================================================
// Gen-4 v4.0.0-rc2: Native Rust High-Resolution Sparse Lexical Engine
//   - Bit-identical between training CSR extraction and INT8 SIMD inference
//   - mode=0 (Core + Junk + Anime): word unigrams, word bigrams, char 3/4/5-grams,
//     file extensions + count buckets, member basenames, size/file-count buckets.
//   - mode=1 (Strictly Cert-2 Isolated Audio P(x)): runs ONLY on project_audio_px_text()
//     and non-subtitle member basenames (0.0000000000 subtitle invariance!).
// ============================================================================

#[inline]
fn fnv1a_32(bytes: &[u8], seed: u32) -> u32 {
    let mut h: u32 = 0x811C_9DC5u32 ^ seed;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

#[inline]
fn slex_hash_pair(bytes: &[u8], seed: u32, n_bins: usize, wt: f32, out: &mut Vec<(u32, f32)>) {
    let h = fnv1a_32(bytes, seed);
    let mask = (n_bins - 1) as u32;
    let idx = h & mask;
    let sign = if (h & (n_bins as u32)) != 0 { 1.0f32 } else { -1.0f32 };
    out.push((idx, sign * wt));
}

fn extract_slex_features_norm(
    name: &str,
    size_bytes: u64,
    files_joined: &str,
    n_bins: usize,
    px_mode: u32,
    out_norm: &mut Vec<(u32, f32)>,
) {
    out_norm.clear();
    if n_bins == 0 || (n_bins & (n_bins - 1)) != 0 {
        return;
    }
    let mut raw: Vec<(u32, f32)> = Vec::with_capacity(256);

    let title_src: String = if px_mode != 0 {
        project_audio_px_text(name)
    } else {
        name.to_string()
    };
    let lower_title: String = title_src.chars().take(200).flat_map(|c| c.to_lowercase()).collect();

    // 1. Word unigrams & word bigrams on title
    let mut words: Vec<String> = Vec::with_capacity(48);
    let mut cur = String::new();
    for ch in lower_title.chars() {
        if ch.is_alphanumeric() {
            cur.push(ch);
        } else if !cur.is_empty() {
            if cur.chars().count() >= 2 && cur.chars().count() <= 24 && words.len() < 48 {
                words.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.chars().count() >= 2 && cur.chars().count() <= 24 && words.len() < 48 {
        words.push(cur);
    }

    let w_uni = if px_mode != 0 { 1.15f32 } else { 1.0f32 };
    let w_bi = if px_mode != 0 { 1.05f32 } else { 0.95f32 };
    let mut bi_buf = String::with_capacity(64);
    for (i, w) in words.iter().enumerate() {
        slex_hash_pair(w.as_bytes(), 0x1357_9BDF, n_bins, w_uni, &mut raw);
        if i + 1 < words.len() {
            bi_buf.clear();
            bi_buf.push_str(w);
            bi_buf.push('\x1f');
            bi_buf.push_str(&words[i + 1]);
            slex_hash_pair(bi_buf.as_bytes(), 0x517C_C1B7, n_bins, w_bi, &mut raw);
        }
    }

    // 2. Char 3-grams (stride 2), 4-grams (stride 1), 5-grams (stride 2) on title
    let chars: Vec<char> = lower_title.chars().take(160).collect();
    let clen = chars.len();
    let mut gbuf = String::with_capacity(24);
    if clen >= 3 {
        let mut j = 0usize;
        while j + 3 <= clen {
            gbuf.clear();
            gbuf.push(chars[j]); gbuf.push(chars[j + 1]); gbuf.push(chars[j + 2]);
            slex_hash_pair(gbuf.as_bytes(), 0x3333_3333, n_bins, 0.35, &mut raw);
            j += 2;
        }
    }
    if clen >= 4 {
        for j in 0..=(clen - 4) {
            gbuf.clear();
            gbuf.push(chars[j]); gbuf.push(chars[j + 1]); gbuf.push(chars[j + 2]); gbuf.push(chars[j + 3]);
            slex_hash_pair(gbuf.as_bytes(), 0x2468_ACE0, n_bins, 0.45, &mut raw);
        }
    }
    if clen >= 5 {
        let mut j = 0usize;
        while j + 5 <= clen {
            gbuf.clear();
            for k in 0..5 { gbuf.push(chars[j + k]); }
            slex_hash_pair(gbuf.as_bytes(), 0x5555_5555, n_bins, 0.40, &mut raw);
            j += 2;
        }
    }

    // 3. Member file signals
    if px_mode == 0 {
        let mut ext_counts: Vec<(String, u32)> = Vec::new();
        let mut n_files = 0u32;
        let mut f_words_added = 0usize;
        let mut f_gram_chars = String::with_capacity(128);
        for line in files_joined.split('\n') {
            if line.is_empty() { continue; }
            n_files += 1;
            let path_raw = match line.rsplit_once('\t') {
                Some((p, _)) => p,
                None => line,
            };
            let base_raw = path_raw.rsplit(['/', '\\']).next().unwrap_or(path_raw);
            if let Some((_, ext_raw)) = base_raw.rsplit_once('.') {
                let ext = ext_raw.to_ascii_lowercase();
                if !ext.is_empty() && ext.len() <= 10 && ext.bytes().all(|b| b.is_ascii_alphanumeric()) {
                    if let Some(entry) = ext_counts.iter_mut().find(|(k, _)| *k == ext) {
                        entry.1 += 1;
                    } else if ext_counts.len() < 16 {
                        ext_counts.push((ext, 1));
                    }
                }
            }
            if n_files <= 12 {
                let bl: String = base_raw.chars().take(64).flat_map(|c| c.to_lowercase()).collect();
                if f_gram_chars.len() < 96 {
                    if !f_gram_chars.is_empty() { f_gram_chars.push(' '); }
                    f_gram_chars.push_str(&bl);
                }
                let mut fw = String::new();
                for ch in bl.chars() {
                    if ch.is_alphanumeric() {
                        fw.push(ch);
                    } else if !fw.is_empty() {
                        if fw.chars().count() >= 2 && fw.chars().count() <= 20 && f_words_added < 36 {
                            let mut tag = String::with_capacity(fw.len() + 2);
                            tag.push_str("f:");
                            tag.push_str(&fw);
                            slex_hash_pair(tag.as_bytes(), 0x71B3_2C91, n_bins, 0.70, &mut raw);
                            f_words_added += 1;
                        }
                        fw.clear();
                    }
                }
                if fw.chars().count() >= 2 && fw.chars().count() <= 20 && f_words_added < 36 {
                    let mut tag = String::with_capacity(fw.len() + 2);
                    tag.push_str("f:");
                    tag.push_str(&fw);
                    slex_hash_pair(tag.as_bytes(), 0x71B3_2C91, n_bins, 0.70, &mut raw);
                    f_words_added += 1;
                }
            }
        }
        // File extension tokens + log-count buckets
        for (ext, cnt) in &ext_counts {
            let mut t1 = String::with_capacity(ext.len() + 4);
            t1.push_str("ext:"); t1.push_str(ext);
            slex_hash_pair(t1.as_bytes(), 0x9E37_79B9, n_bins, 1.35, &mut raw);
            let cb = if *cnt >= 20 { "3" } else if *cnt >= 5 { "2" } else if *cnt >= 2 { "1" } else { "0" };
            let mut t2 = String::with_capacity(ext.len() + 8);
            t2.push_str("extc:"); t2.push_str(ext); t2.push(':'); t2.push_str(cb);
            slex_hash_pair(t2.as_bytes(), 0x9E37_79B9, n_bins, 0.85, &mut raw);
        }
        // File basename char 4-grams (stride 2)
        let fchars: Vec<char> = f_gram_chars.chars().take(96).collect();
        if fchars.len() >= 4 {
            let mut j = 0usize;
            while j + 4 <= fchars.len() {
                gbuf.clear();
                gbuf.push(fchars[j]); gbuf.push(fchars[j + 1]); gbuf.push(fchars[j + 2]); gbuf.push(fchars[j + 3]);
                slex_hash_pair(gbuf.as_bytes(), 0x6A09_E667, n_bins, 0.30, &mut raw);
                j += 2;
            }
        }
        // Size bucket + file-count bucket tokens
        let sz_b = if size_bytes == 0 { 0u32 } else { (63 - size_bytes.leading_zeros()).min(40) / 3 + 1 };
        let fc_b = if n_files == 0 { 0u32 } else if n_files == 1 { 1 } else if n_files <= 5 { 2 } else if n_files <= 20 { 3 } else if n_files <= 100 { 4 } else { 5 };
        let sz_tok = format!("sz:{}", sz_b);
        let fc_tok = format!("fc:{}", fc_b);
        slex_hash_pair(sz_tok.as_bytes(), 0xBB67_AE85, n_bins, 1.0, &mut raw);
        slex_hash_pair(fc_tok.as_bytes(), 0xBB67_AE85, n_bins, 0.9, &mut raw);
    } else {
        // Strictly Cert-2 P(x) mode: ONLY non-subtitle member file basenames, subtitle-stripped!
        let mut added = 0usize;
        for line in files_joined.split('\n') {
            if line.is_empty() || added >= 8 { continue; }
            let path_raw = match line.rsplit_once('\t') {
                Some((p, _)) => p,
                None => line,
            };
            if is_subtitle_dir_path(path_raw) {
                continue;
            }
            let base_raw = path_raw.rsplit(['/', '\\']).next().unwrap_or(path_raw);
            let base_trim = base_raw.trim_end_matches([' ', '.']);
            if let Some((_, ext_raw)) = base_trim.rsplit_once('.') {
                let ext = ext_raw.trim_end_matches([' ', '.']).to_ascii_lowercase();
                if is_subtitle_ext(&ext) {
                    continue;
                }
            }
            let clean_b = project_audio_px_text(base_raw);
            if clean_b.is_empty() { continue; }
            let bl: String = clean_b.chars().take(64).flat_map(|c| c.to_lowercase()).collect();
            for tok in bl.split_whitespace().take(12) {
                if tok.chars().count() >= 2 && tok.chars().count() <= 20 {
                    let mut tag = String::with_capacity(tok.len() + 3);
                    tag.push_str("pf:"); tag.push_str(tok);
                    slex_hash_pair(tag.as_bytes(), 0x71B3_2C91, n_bins, 0.75, &mut raw);
                }
            }
            added += 1;
        }
    }

    if raw.is_empty() {
        return;
    }
    raw.sort_unstable_by_key(|p| p.0);
    let mut sq = 0.0f32;
    let mut i = 0usize;
    while i < raw.len() {
        let idx = raw[i].0;
        let mut sum = raw[i].1;
        i += 1;
        while i < raw.len() && raw[i].0 == idx {
            sum += raw[i].1;
            i += 1;
        }
        if sum.abs() > 1e-7 {
            sq += sum * sum;
            out_norm.push((idx, sum));
        }
    }
    if sq > 1e-12 {
        let inv = 1.0f32 / sq.sqrt();
        for p in out_norm.iter_mut() {
            p.1 *= inv;
        }
    } else {
        out_norm.clear();
    }
}

/// Production INT8 sparse lexical scoring: `weights_i8` has shape `(n_bins, n_cols)` row-major,
/// `scales` and `bias` have length `n_cols`, `out_logits` has shape `(n_rows, n_cols)`.
#[no_mangle]
pub unsafe extern "C" fn armiger_sparse_lex_batch(
    n_rows: usize,
    names_ptrs: *const *const c_char,
    sizes_ptr: *const u64,
    files_ptrs: *const *const c_char,
    px_mode: u32,
    weights_i8: *const i8,
    scales_f32: *const f32,
    bias_f32: *const f32,
    n_bins: usize,
    n_cols: usize,
    out_logits: *mut f32,
) -> c_int {
    if n_rows == 0 || n_cols == 0 { return 0; }
    if names_ptrs.is_null() || sizes_ptr.is_null() || files_ptrs.is_null()
        || weights_i8.is_null() || scales_f32.is_null() || bias_f32.is_null() || out_logits.is_null()
    {
        return -1;
    }
    if n_bins == 0 || (n_bins & (n_bins - 1)) != 0 || n_cols > 64 {
        return -2;
    }
    let Some(w_len) = n_bins.checked_mul(n_cols) else { return -2; };
    let Some(o_len) = n_rows.checked_mul(n_cols) else { return -2; };
    let names = slice::from_raw_parts(names_ptrs, n_rows);
    let sizes = slice::from_raw_parts(sizes_ptr, n_rows);
    let files = slice::from_raw_parts(files_ptrs, n_rows);
    let w = slice::from_raw_parts(weights_i8, w_len);
    let sc = slice::from_raw_parts(scales_f32, n_cols);
    let bias = slice::from_raw_parts(bias_f32, n_cols);
    let out = slice::from_raw_parts_mut(out_logits, o_len);

    let mut feats: Vec<(u32, f32)> = Vec::with_capacity(256);
    let mut acc = [0.0f32; 64];
    for r in 0..n_rows {
        let nm = if names[r].is_null() { std::borrow::Cow::Borrowed("") } else { CStr::from_ptr(names[r]).to_string_lossy() };
        let fl = if files[r].is_null() { std::borrow::Cow::Borrowed("") } else { CStr::from_ptr(files[r]).to_string_lossy() };
        extract_slex_features_norm(nm.as_ref(), sizes[r], fl.as_ref(), n_bins, px_mode, &mut feats);
        for c in 0..n_cols { acc[c] = 0.0; }
        for &(idx, val) in &feats {
            let row_w = &w[(idx as usize) * n_cols..(idx as usize + 1) * n_cols];
            for c in 0..n_cols {
                acc[c] += val * (row_w[c] as f32);
            }
        }
        let dst = &mut out[r * n_cols..(r + 1) * n_cols];
        for c in 0..n_cols {
            dst[c] = acc[c] * sc[c] + bias[c];
        }
    }
    0
}

/// Training CSR extraction using the EXACT SAME Rust tokenizer/hasher (zero train/serve skew!).
/// Writes up to `max_nnz` entries into `out_indices`/`out_values` and `n_rows + 1` offsets into `out_indptr`.
/// Returns total nnz required (if > max_nnz, caller reallocates and retries).
#[no_mangle]
pub unsafe extern "C" fn armiger_sparse_lex_extract_csr(
    n_rows: usize,
    names_ptrs: *const *const c_char,
    sizes_ptr: *const u64,
    files_ptrs: *const *const c_char,
    px_mode: u32,
    n_bins: usize,
    max_nnz: usize,
    out_indptr: *mut u64,
    out_indices: *mut u32,
    out_values: *mut f32,
) -> i64 {
    if n_rows == 0 { return 0; }
    if names_ptrs.is_null() || sizes_ptr.is_null() || files_ptrs.is_null()
        || out_indptr.is_null() || out_indices.is_null() || out_values.is_null()
    {
        return -1;
    }
    if n_bins == 0 || (n_bins & (n_bins - 1)) != 0 {
        return -2;
    }
    let names = slice::from_raw_parts(names_ptrs, n_rows);
    let sizes = slice::from_raw_parts(sizes_ptr, n_rows);
    let files = slice::from_raw_parts(files_ptrs, n_rows);
    let indptr = slice::from_raw_parts_mut(out_indptr, n_rows + 1);
    let indices = slice::from_raw_parts_mut(out_indices, max_nnz);
    let values = slice::from_raw_parts_mut(out_values, max_nnz);

    let mut feats: Vec<(u32, f32)> = Vec::with_capacity(256);
    let mut pos: usize = 0;
    indptr[0] = 0;
    for r in 0..n_rows {
        let nm = if names[r].is_null() { std::borrow::Cow::Borrowed("") } else { CStr::from_ptr(names[r]).to_string_lossy() };
        let fl = if files[r].is_null() { std::borrow::Cow::Borrowed("") } else { CStr::from_ptr(files[r]).to_string_lossy() };
        extract_slex_features_norm(nm.as_ref(), sizes[r], fl.as_ref(), n_bins, px_mode, &mut feats);
        for &(idx, val) in &feats {
            if pos < max_nnz {
                indices[pos] = idx;
                values[pos] = val;
            }
            pos += 1;
        }
        indptr[r + 1] = pos as u64;
    }
    pos as i64
}
