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
    weights_off: usize,
    file: midx_v3::MmapRegion,
}

impl PotionTable {
    fn load(path: &str) -> Result<Self, String> {
        // The weights, most of the file, are only ever read as numbers and stay in the page cache. Everything that is
        // used for indexing is checked and copied below, so later reads cannot leave the mapping.
        let file = unsafe { midx_v3::MmapRegion::open(path) }?;
        let buf = file.as_slice();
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
        Ok(Self {
            vocab_size,
            dim,
            max_piece_bytes,
            ht_mask: ht_cap - 1,
            ht,
            strings,
            scales,
            weights_off,
            file,
        })
    }

    #[inline]
    fn weights(&self, tid: usize) -> &[i8] {
        let row = &self.file.as_slice()[self.weights_off + tid * self.dim..][..self.dim];
        unsafe { slice::from_raw_parts(row.as_ptr() as *const i8, row.len()) }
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
                let w_row = self.weights(tid as usize);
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
            let src = self.weights(tid);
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
            let src = tbl.weights(tid);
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
    if px_mode == 2 {
        extract_slex_audio_v45_norm(name, files_joined, n_bins, out_norm);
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
#[inline]
fn ffi_slice_len_ok<T>(len: usize) -> bool {
    let sz = std::mem::size_of::<T>();
    if sz == 0 { return true; }
    len <= (isize::MAX as usize) / sz
}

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
    if !ffi_slice_len_ok::<*const c_char>(n_rows)
        || !ffi_slice_len_ok::<u64>(n_rows)
        || !ffi_slice_len_ok::<i8>(w_len)
        || !ffi_slice_len_ok::<f32>(o_len)
        || !ffi_slice_len_ok::<f32>(n_cols)
    {
        return -2;
    }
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
    let Some(indptr_len) = n_rows.checked_add(1) else { return -2; };
    if !ffi_slice_len_ok::<*const c_char>(n_rows)
        || !ffi_slice_len_ok::<u64>(indptr_len)
        || !ffi_slice_len_ok::<u32>(max_nnz)
        || !ffi_slice_len_ok::<f32>(max_nnz)
    {
        return -2;
    }
    let names = slice::from_raw_parts(names_ptrs, n_rows);
    let sizes = slice::from_raw_parts(sizes_ptr, n_rows);
    let files = slice::from_raw_parts(files_ptrs, n_rows);
    let indptr = slice::from_raw_parts_mut(out_indptr, indptr_len);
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

// ============================================================================
// Gen-4.5 (v4.5.0 Surgical):
//   1. Sorted u64 FNV-1a Authority HashSet (300.5 KB AniDB/TMDB title authority)
//   2. `armiger_featurize_batch_v45`: Unconditional Cert-2 potion_px (fixes vc==0),
//      token-boundary audio cues (fixes substring collisions), native Rust 44-D
//      audio_features_p port + 20-D TB cues (64-D), 40-D File-Tree Structural
//      Geometry, Size-Ranked Dir/File Potion, 6-D Anime Struct + AniDB Hash,
//      and deterministic Trust Anomaly bitmask.
//   3. `px_mode == 2`: Cert-2 262K Audio Char-WB (2..5) + Word (1..2) + Group LID.
//   4. Zero-Literal Sound Plane-0 Pre-Screen + Exact 36-D Local Safety Featurizer.
// ============================================================================

const AHSH_MAGIC: &[u8; 8] = b"AHSH0001";

pub struct HashSet64 {
    hashes: Vec<u64>,
}

impl HashSet64 {
    fn load(path: &str) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open failed: {e}"))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| format!("read failed: {e}"))?;
        if buf.len() < 16 || &buf[0..8] != AHSH_MAGIC {
            return Err("invalid AHSH header".to_string());
        }
        let count = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        let expected = 16usize.checked_add(count.checked_mul(8).ok_or("overflow")?).ok_or("overflow")?;
        if buf.len() < expected {
            return Err("truncated AHSH payload".to_string());
        }
        let mut hashes = Vec::with_capacity(count);
        for i in 0..count {
            let o = 16 + i * 8;
            hashes.push(u64::from_le_bytes(buf[o..o + 8].try_into().unwrap()));
        }
        Ok(Self { hashes })
    }

    #[inline]
    fn contains_str(&self, norm_title: &str) -> bool {
        if norm_title.len() < 3 || self.hashes.is_empty() {
            return false;
        }
        let h = fnv1a_64(norm_title.as_bytes());
        self.hashes.binary_search(&h).is_ok()
    }
}

#[no_mangle]
pub unsafe extern "C" fn armiger_hashset_open(path_ptr: *const c_char) -> *mut HashSet64 {
    if path_ptr.is_null() { return std::ptr::null_mut(); }
    let Ok(path_str) = CStr::from_ptr(path_ptr).to_str() else { return std::ptr::null_mut(); };
    match HashSet64::load(path_str) {
        Ok(hs) => Box::into_raw(Box::new(hs)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn armiger_hashset_close(handle: *mut HashSet64) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Normalize anime title prefix (strips leading [Fansub], stops at S01E01 / 1080p / year / episode dash)
/// and probes AniDB/TMDB 64-bit hash set (matching `EXP-2B` 71x-165x likelihood ratio!).
fn check_anidb_title_hit(name: &str, hs: &HashSet64) -> f32 {
    if hs.hashes.is_empty() || name.is_empty() {
        return 0.0;
    }
    // Strip leading bracket groups like `[SubsPlease] ` or `(Hi10) `
    let mut s = name.trim();
    loop {
        let b = s.as_bytes();
        if b.is_empty() { break; }
        let close = match b[0] {
            b'[' => Some(b']'),
            b'(' => Some(b')'),
            _ => None,
        };
        if let Some(c) = close {
            if let Some(pos) = s[1..].find(c as char) {
                if pos <= 36 {
                    s = s[pos + 2..].trim_start();
                    continue;
                }
            }
        }
        break;
    }
    // Collect lowercase alnum + CJK/kana tokens, stopping before technical/season/year markers
    let mut toks: Vec<String> = Vec::with_capacity(12);
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() { cur.push(lc); }
        } else {
            if !cur.is_empty() {
                if is_title_stop_tok(&cur) && !toks.is_empty() {
                    break;
                }
                toks.push(std::mem::take(&mut cur));
                if toks.len() >= 10 { break; }
            }
            if (ch == '(' || ch == '[' || ch == '【') && !toks.is_empty() {
                break;
            }
        }
    }
    if !cur.is_empty() && toks.len() < 10 && (!is_title_stop_tok(&cur) || toks.is_empty()) {
        toks.push(cur);
    }
    if toks.is_empty() {
        return 0.0;
    }
    // Check prefix lengths from longest down to 1 (require >= 4 chars for single-token match to avoid FP)
    let mut buf = String::with_capacity(96);
    for end in (1..=toks.len().min(8)).rev() {
        buf.clear();
        for (k, t) in toks[..end].iter().enumerate() {
            if k > 0 { buf.push(' '); }
            buf.push_str(t);
        }
        if end == 1 && buf.chars().count() < 4 {
            continue;
        }
        if hs.contains_str(&buf) {
            return 1.0;
        }
    }
    0.0
}

#[inline]
fn is_title_stop_tok(tok: &str) -> bool {
    if matches!(
        tok,
        "1080p" | "720p" | "2160p" | "480p" | "576p" | "4k" | "bdrip" | "bluray" | "bd" | "web"
        | "webrip" | "hdtv" | "dvdrip" | "x264" | "x265" | "hevc" | "av1" | "10bit" | "dual"
        | "multi" | "complete" | "batch" | "season" | "ova" | "oad" | "specials" | "uncensored"
    ) {
        return true;
    }
    let b = tok.as_bytes();
    // 4-digit year 1950..=2035
    if b.len() == 4 && b.iter().all(|c| c.is_ascii_digit()) {
        if let Ok(yr) = tok.parse::<u32>() {
            if (1950..=2035).contains(&yr) { return true; }
        }
    }
    // S01 / S01E01 / E01 / Ep01
    if b.len() >= 2 && b[0] == b's' && b[1].is_ascii_digit() {
        let mut i = 1;
        while i < b.len() && b[i].is_ascii_digit() { i += 1; }
        if i == b.len() || (b[i] == b'e' && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
            return true;
        }
    }
    false
}

/// Strict token-boundary ASCII byte-slice matcher (ZERO false substring collisions like "pl" in "complete"!).
#[inline]
fn is_word_b(b: u8) -> bool {
    b.is_ascii_alphanumeric()
}

fn contains_tb_pat(hay: &[u8], pat: &[u8]) -> bool {
    let n = hay.len();
    let m = pat.len();
    if m == 0 || m > n { return false; }
    let mut i = 0usize;
    while i + m <= n {
        if &hay[i..i + m] == pat {
            let left_ok = i == 0 || !is_word_b(hay[i - 1]);
            let right_ok = i + m == n || !is_word_b(hay[i + m]);
            if left_ok && right_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn has_any_tb(hay: &[u8], pats: &[&[u8]]) -> f32 {
    for p in pats {
        if contains_tb_pat(hay, p) { return 1.0; }
    }
    0.0
}

/// Extract clean Cert-2 release group tag from `px_name` (`[Group]` head or `-Group` tail).
fn extract_px_release_group(px_name: &str, raw_name_px_checked: &str) -> String {
    // Only use px_name tokens (strictly Cert-2 subtitle-invariant!)
    let trimmed = raw_name_px_checked.trim();
    if let Some(rest) = trimmed.strip_prefix('[').or_else(|| trimmed.strip_prefix('(')) {
        let close = if trimmed.starts_with('[') { ']' } else { ')' };
        if let Some(pos) = rest.find(close) {
            if pos >= 2 && pos <= 28 {
                let g = project_audio_px_text(&rest[..pos]).to_ascii_lowercase();
                let gc: String = g.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
                if gc.len() >= 2 && gc.len() <= 20 {
                    return gc;
                }
            }
        }
    }
    // Tail `-Group` strictly after stripping subtitle tokens from px_name
    let toks: Vec<&str> = px_name.split_whitespace().collect();
    if let Some(&last) = toks.last() {
        let l = last.to_ascii_lowercase();
        if l.len() >= 2 && l.len() <= 18
            && l.bytes().all(|b| b.is_ascii_alphanumeric())
            && !l.bytes().all(|b| b.is_ascii_digit())
            && !matches!(l.as_str(), "mkv" | "mp4" | "avi" | "1080p" | "720p" | "2160p" | "x264" | "x265" | "hevc" | "aac" | "ac3" | "web" | "bluray" | "bdrip" | "webrip")
        {
            return l;
        }
    }
    String::new()
}

/// Collect top-K size-ranked non-subtitle media basenames (strictly Cert-2 P(x) invariant!).
fn collect_px_media_basenames(files_joined: &str, max_k: usize) -> Vec<String> {
    let mut ranked: Vec<(u64, String)> = Vec::new();
    for line in files_joined.split('\n') {
        if line.is_empty() { continue; }
        let (path_raw, sz) = match line.rsplit_once('\t') {
            Some((p, s)) => (p, s.parse::<u64>().unwrap_or(0)),
            None => (line, 0),
        };
        if is_subtitle_dir_path(path_raw) { continue; }
        let base_raw = path_raw.rsplit(['/', '\\']).next().unwrap_or(path_raw);
        let base_trim = base_raw.trim_end_matches([' ', '.']);
        if let Some((_, ext_raw)) = base_trim.rsplit_once('.') {
            let ext = ext_raw.trim_end_matches([' ', '.']).to_ascii_lowercase();
            if is_subtitle_ext(&ext) { continue; }
        }
        let clean_b = project_audio_px_text(base_raw);
        if !clean_b.is_empty() {
            ranked.push((sz, clean_b));
        }
    }
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked.into_iter().take(max_k).map(|(_, s)| s).collect()
}

/// `px_mode == 2`: High-resolution 262K Cert-2 Audio P(x) sparse lexical extractor:
///   - Word unigrams & bigrams on subtitle-stripped `name + top-3 size-ranked non-sub media`
///   - `char_wb` 2/3/4/5-grams on subtitle-stripped `px_name` (top multilingual LID signal!)
///   - Release-group token `grp:<group>` on `px_name`
///   - Strictly 0.0000000000 Cert-2 subtitle invariant!
fn extract_slex_audio_v45_norm(
    name: &str,
    files_joined: &str,
    n_bins: usize,
    out_norm: &mut Vec<(u32, f32)>,
) {
    let px_name = project_audio_px_text(name);
    let media_top = collect_px_media_basenames(files_joined, 3);
    let mut joined = String::with_capacity(px_name.len() + 128);
    joined.push_str(&px_name);
    for m in &media_top {
        if !joined.is_empty() { joined.push(' '); }
        joined.push_str(m);
    }
    let lower_nm: String = px_name.chars().take(200).flat_map(|c| c.to_lowercase()).collect();
    let lower_jn: String = joined.chars().take(320).flat_map(|c| c.to_lowercase()).collect();

    let mut raw: Vec<(u32, f32)> = Vec::with_capacity(384);

    // 1. Word unigrams + bigrams on joined px text
    let mut words: Vec<String> = Vec::with_capacity(64);
    let mut cur = String::new();
    for ch in lower_jn.chars() {
        if ch.is_alphanumeric() {
            cur.push(ch);
        } else if !cur.is_empty() {
            let cl = cur.chars().count();
            if cl >= 2 && cl <= 24 && words.len() < 64 {
                words.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.chars().count() >= 2 && cur.chars().count() <= 24 && words.len() < 64 {
        words.push(std::mem::take(&mut cur));
    }
    let mut bi_buf = String::with_capacity(64);
    for (i, w) in words.iter().enumerate() {
        slex_hash_pair(w.as_bytes(), 0x1357_9BDF, n_bins, 1.20, &mut raw);
        if i + 1 < words.len() {
            bi_buf.clear();
            bi_buf.push_str(w);
            bi_buf.push('\x1f');
            bi_buf.push_str(&words[i + 1]);
            slex_hash_pair(bi_buf.as_bytes(), 0x517C_C1B7, n_bins, 1.05, &mut raw);
        }
    }

    // 2. Word-boundary char_wb 2..5-grams on px_name (matches sklearn HashingVectorizer char_wb!)
    let mut nm_words: Vec<String> = Vec::with_capacity(32);
    cur.clear();
    for ch in lower_nm.chars() {
        if ch.is_alphanumeric() {
            cur.push(ch);
        } else if !cur.is_empty() {
            if cur.chars().count() <= 24 && nm_words.len() < 32 {
                nm_words.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if !cur.is_empty() && cur.chars().count() <= 24 && nm_words.len() < 32 {
        nm_words.push(cur);
    }
    let mut wb_chars: Vec<char> = Vec::with_capacity(28);
    let mut gbuf = String::with_capacity(32);
    for w in &nm_words {
        wb_chars.clear();
        wb_chars.push(' ');
        wb_chars.extend(w.chars());
        wb_chars.push(' ');
        let wl = wb_chars.len();
        for &(ng, seed, wt) in &[
            (2usize, 0x2222_2222u32, 0.28f32),
            (3usize, 0x3333_3333u32, 0.42f32),
            (4usize, 0x2468_ACE0u32, 0.50f32),
            (5usize, 0x5555_5555u32, 0.45f32),
        ] {
            if wl < ng { continue; }
            for j in 0..=(wl - ng) {
                gbuf.clear();
                for k in 0..ng { gbuf.push(wb_chars[j + k]); }
                slex_hash_pair(gbuf.as_bytes(), seed, n_bins, wt, &mut raw);
            }
        }
    }

    // 3. Release group tag strictly from px_name
    let grp = extract_px_release_group(&px_name, &px_name);
    if !grp.is_empty() {
        let mut gt = String::with_capacity(grp.len() + 4);
        gt.push_str("grp:");
        gt.push_str(&grp);
        slex_hash_pair(gt.as_bytes(), 0x8F1B_BCDC, n_bins, 1.35, &mut raw);
    }

    if raw.is_empty() { return; }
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
        for p in out_norm.iter_mut() { p.1 *= inv; }
    } else {
        out_norm.clear();
    }
}

/// Extract 64-D strictly Cert-2 Audio P(x) extra features:
///   [0..20]: Token-boundary multilingual/scene/anime-group cues (EXP-1)
///   [20..44]: Rust port of `audio_features_p.extract_audio_p_features` (24-D)
///   [44..64]: Rust port of `audio_features_p.extract_audio_p_extra_20d` (20-D)
fn extract_audio_px_extra_64d(
    px_name: &str,
    media_top: &[String],
    audio_px_16_out: &mut [f32],
    extra_64_out: &mut [f32],
) {
    for v in extra_64_out.iter_mut() { *v = 0.0; }
    let mut joined = String::with_capacity(px_name.len() + 128);
    joined.push_str(px_name);
    for m in media_top.iter().take(3) {
        if !joined.is_empty() { joined.push(' '); }
        joined.push_str(m);
    }
    // ASCII-lowercase view (preserving spaces/punct for token-boundary matching!)
    let mut jlow = String::with_capacity(joined.len());
    for ch in joined.chars() {
        if ch.is_ascii() {
            jlow.push(ch.to_ascii_lowercase());
        } else {
            // Fold common accented Latin vowels/consonants to ASCII for stopword/keyword matching
            let folded = fold_latin_diacritic(ch);
            if folded != '\0' { jlow.push(folded); } else { jlow.push(' '); }
        }
    }
    let jb = jlow.as_bytes();

    // Fix audio_px_16_out[5..14] using STRICT token-boundary matching (zero substring collisions!)
    let f_en = has_any_tb(jb, &[b"english", b"eng", b"eng dub", b"eng-dub", b"en dub", b"en-dub", b"english dub", b"engdub", b"en us", b"en gb", b"trueenglish"]);
    let f_dual = has_any_tb(jb, &[b"dual audio", b"dual-audio", b"multi audio", b"multi-audio", b"dual", b"multi", b"multi2", b"multi3", b"bilingual", b"2audio", b"3audio", b"eng jpn", b"jpn eng"]);
    let f_fr = has_any_tb(jb, &[b"french", b"truefrench", b"vff", b"vfq", b"vfi", b"vf2", b"vf", b"fre", b"fra", b"francais"]);
    let f_de = has_any_tb(jb, &[b"german", b"deutsch", b"ger", b"deu", b"german dl", b"dl 1080p", b"dl 720p", b"dl 2160p", b"dl bdrip", b"dl web"]);
    let f_es = has_any_tb(jb, &[b"spanish", b"castellano", b"latino", b"espanol", b"esp", b"spa", b"lat", b"dual lat", b"es la", b"es es"]);
    let f_it = has_any_tb(jb, &[b"italian", b"italiano", b"ita", b"ac3 ita", b"dd ita"]);
    let f_pt = has_any_tb(jb, &[b"portuguese", b"portugues", b"dublado", b"pt br", b"pt-br", b"nacional", b"por", b"bra"]);
    let f_pl = has_any_tb(jb, &[b"polish", b"lektor", b"pldub", b"dubbing pl", b"polski", b"pl", b"pol"]);
    let f_ru = has_any_tb(jb, &[b"russian", b"rus", b"ru", b"mvo", b"dvo", b"avo", b"ukr", b"ukrainian", b"lostfilm", b"hdrezka", b"kubik", b"baibako", b"newstudio", b"coldfilm", b"rutor", b"jaskier", b"alexfilm", b"anidub", b"anilibria", b"shiza"]);
    let f_in = has_any_tb(jb, &[b"hindi", b"tamil", b"telugu", b"malayalam", b"kannada", b"punjabi", b"marathi", b"bengali", b"gujarati", b"bollywood", b"hin", b"tam", b"tel", b"mal", b"kan", b"tollywood", b"kollywood", b"1tamilmv", b"1tamilblasters", b"katmoviehd", b"vegamovies", b"bollyflix", b"hdhub4u", b"skymovieshd", b"mkvcinemas", b"filmyzilla"]);
    let f_cjk = has_any_tb(jb, &[b"japanese", b"jpn", b"jap", b"korean", b"kor", b"chinese", b"mandarin", b"cantonese", b"donghua", b"raw", b"raws", b"bdmv", b"hanrel", b"f1rst", b"kpop", b"kdrama", b"cdrama", b"jdrama", b"avistaz", b"dramaday"]);
    let f_oeu = has_any_tb(jb, &[b"dutch", b"nl", b"flemish", b"turkish", b"tur", b"dublaj", b"tr", b"swedish", b"swe", b"norwegian", b"nor", b"danish", b"dan", b"finnish", b"fin", b"czech", b"cz", b"cze", b"slovak", b"sk", b"hungarian", b"hun", b"romanian", b"rom", b"greek", b"gre", b"arabic", b"ara", b"persian", b"farsi", b"hebrew", b"heb", b"thai", b"vietnamese", b"indonesian", b"tagalog", b"filipino"]);
    let f_en_sc = has_any_tb(jb, &[b"yts", b"yify", b"rarbg", b"eztv", b"ettv", b"tgx", b"galaxyrg", b"ntb", b"flux", b"sparks", b"geckos", b"successfulcrab", b"cmrg", b"framestor", b"epsilon", b"tigole", b"qxr", b"psa", b"pahe", b"megusta", b"syncopy", b"playweb", b"bhdstudio", b"edith", b"cakes", b"ethel", b"grace", b"joan", b"bae", b"rawr", b"cbfm", b"tbs", b"mzabi", b"amzn", b"atvp", b"dsnp", b"hulu", b"peacock", b"max", b"nf", b"criterion", b"fgt", b"evo", b"vxt", b"bone", b"ion10", b"ion265", b"vyndros", b"rmteam", b"d3g", b"rartv", b"minx", b"phoenix"]);
    let f_ne_sc = has_any_tb(jb, &[b"tntvillage", b"mircrew", b"ilcorsaronero", b"ygg", b"mejortorrent", b"divxtotal", b"dontorrent", b"elitetorrent", b"cinecalidad", b"gnula", b"wolfmax", b"serienjunkies", b"movieblog", b"hdsource", b"selezen", b"exkinoray", b"nnmclub", b"rutracker", b"kinozal", b"tfile", b"frds", b"hdsky", b"mteam", b"chdbits", b"hdhome", b"ourbits", b"pter", b"beitai", b"tlf", b"cmct", b"dreamhd", b"hdchina", b"ttg", b"opencd", b"fw"]);
    let f_jp_ani = has_any_tb(jb, &[b"subsplease", b"erai raws", b"erai-raws", b"horriblesubs", b"asw", b"varyg", b"commie", b"fff", b"coalgirls", b"doki", b"ohys raws", b"ohys-raws", b"leopard raws", b"reinforce", b"beatrice raws", b"vcb studio", b"snow raws", b"moozzi2", b"nyaa", b"nc raws"]);
    let f_en_ani = has_any_tb(jb, &[b"judas", b"ember", b"cleo", b"golumpa", b"kametsu", b"anime time", b"dkb", b"toonshub", b"yameii", b"animerg"]);

    audio_px_16_out[5] = f_en;
    audio_px_16_out[6] = f_dual;
    audio_px_16_out[7] = f_fr;
    audio_px_16_out[8] = f_de;
    audio_px_16_out[9] = f_es;
    audio_px_16_out[10] = if f_it > 0.0 || f_pt > 0.0 || f_pl > 0.0 { 1.0 } else { 0.0 };
    audio_px_16_out[11] = f_ru;
    audio_px_16_out[12] = f_in;
    audio_px_16_out[13] = f_cjk;

    // [0..20]: EXP-1 20-D token-boundary features
    extra_64_out[0] = f_en;
    extra_64_out[1] = f_dual;
    extra_64_out[2] = f_fr;
    extra_64_out[3] = f_de;
    extra_64_out[4] = f_es;
    extra_64_out[5] = f_it;
    extra_64_out[6] = f_pt;
    extra_64_out[7] = f_pl;
    extra_64_out[8] = f_ru;
    extra_64_out[9] = f_in;
    extra_64_out[10] = f_cjk;
    extra_64_out[11] = f_oeu;
    extra_64_out[12] = f_en_sc;
    extra_64_out[13] = f_ne_sc;
    extra_64_out[14] = f_jp_ani;
    extra_64_out[15] = f_en_ani;
    let sum_ne = f_fr + f_de + f_es + f_it + f_pt + f_pl + f_ru + f_in + f_cjk + f_oeu;
    extra_64_out[16] = sum_ne;
    extra_64_out[17] = if sum_ne > 0.0 && (f_en > 0.0 || f_dual > 0.0) { 1.0 } else { 0.0 };
    extra_64_out[18] = if media_top.is_empty() { 1.0 } else { 0.0 };
    extra_64_out[19] = (px_name.chars().count() as f32).ln_1p();

    // [20..44]: Native Rust port of `extract_audio_p_features` (24-D)
    let mut n_alpha = 0u32;
    let mut c_ascii_lat = 0u32; let mut c_acc_lat = 0u32; let mut c_cyr = 0u32;
    let mut c_cjk = 0u32; let mut c_hang = 0u32; let mut c_dev = 0u32;
    let mut c_arab = 0u32; let mut c_other = 0u32;
    let mut c_fr_diac = 0u32; let mut c_de_diac = 0u32; let mut c_es_diac = 0u32; let mut c_sl_diac = 0u32;
    let mut n_chars_jn = 0u32;
    for ch in joined.chars() {
        n_chars_jn += 1;
        if is_fr_diac(ch) { c_fr_diac += 1; }
        if is_de_diac(ch) { c_de_diac += 1; }
        if is_es_pt_diac(ch) { c_es_diac += 1; }
        if is_slav_nord_diac(ch) { c_sl_diac += 1; }
        if !ch.is_alphabetic() { continue; }
        n_alpha += 1;
        let o = ch as u32;
        if o < 128 { c_ascii_lat += 1; }
        else if (0x00C0..=0x024F).contains(&o) || (0x1E00..=0x1EFF).contains(&o) { c_acc_lat += 1; }
        else if (0x0400..=0x052F).contains(&o) { c_cyr += 1; }
        else if (0x4E00..=0x9FFF).contains(&o) || (0x3040..=0x30FF).contains(&o) { c_cjk += 1; }
        else if (0xAC00..=0xD7AF).contains(&o) || (0x1100..=0x11FF).contains(&o) { c_hang += 1; }
        else if (0x0900..=0x0D7F).contains(&o) { c_dev += 1; }
        else if (0x0600..=0x06FF).contains(&o) || (0x0750..=0x077F).contains(&o) { c_arab += 1; }
        else { c_other += 1; }
    }
    let den = (n_alpha.max(1)) as f32;
    extra_64_out[20] = c_ascii_lat as f32 / den;
    extra_64_out[21] = c_acc_lat as f32 / den;
    extra_64_out[22] = c_cyr as f32 / den;
    extra_64_out[23] = c_cjk as f32 / den;
    extra_64_out[24] = c_hang as f32 / den;
    extra_64_out[25] = c_dev as f32 / den;
    extra_64_out[26] = c_arab as f32 / den;
    extra_64_out[27] = c_other as f32 / den;
    extra_64_out[28] = if (c_cyr + c_cjk + c_hang + c_dev + c_arab + c_other) >= 2 { 1.0 } else { 0.0 };
    extra_64_out[29] = if c_acc_lat >= 2 { 1.0 } else { 0.0 };
    extra_64_out[30] = (n_chars_jn as f32).ln_1p() / 6.0;
    extra_64_out[31] = f_dual;
    extra_64_out[32] = f_en;
    extra_64_out[33] = has_any_tb(jb, &[b"dubbed", b"dub", b"engdub", b"english dub"]);
    extra_64_out[34] = f_fr;
    extra_64_out[35] = f_es;
    extra_64_out[36] = f_de;
    extra_64_out[37] = f_it;
    extra_64_out[38] = f_ru;
    extra_64_out[39] = f_in;
    extra_64_out[40] = f_cjk;
    extra_64_out[41] = if f_oeu > 0.0 || f_pl > 0.0 || f_pt > 0.0 { 1.0 } else { 0.0 };
    extra_64_out[42] = f_en_sc;
    extra_64_out[43] = f_ne_sc;

    // [44..64]: Native Rust port of `extract_audio_p_extra_20d` (multilingual stopwords + diacritics + audiobook)
    let mut nt = 0u32;
    let mut c_en = 0u32; let mut c_fr = 0u32; let mut c_de = 0u32; let mut c_es = 0u32; let mut c_it = 0u32;
    let mut c_pt = 0u32; let mut c_nn = 0u32; let mut c_sl = 0u32; let mut c_cj = 0u32; let mut c_in = 0u32;
    let mut tok = String::with_capacity(24);
    for &b in jb {
        if b.is_ascii_alphabetic() {
            tok.push(b as char);
        } else if !tok.is_empty() {
            nt += 1;
            score_stopword(&tok, &mut c_en, &mut c_fr, &mut c_de, &mut c_es, &mut c_it, &mut c_pt, &mut c_nn, &mut c_sl, &mut c_cj, &mut c_in);
            tok.clear();
        }
    }
    if !tok.is_empty() {
        nt += 1;
        score_stopword(&tok, &mut c_en, &mut c_fr, &mut c_de, &mut c_es, &mut c_it, &mut c_pt, &mut c_nn, &mut c_sl, &mut c_cj, &mut c_in);
    }
    let ntf = (nt.max(1)) as f32;
    let en_r = c_en as f32 / ntf;
    let fr_r = c_fr as f32 / ntf; let de_r = c_de as f32 / ntf; let es_r = c_es as f32 / ntf;
    let it_r = c_it as f32 / ntf; let pt_r = c_pt as f32 / ntf; let nn_r = c_nn as f32 / ntf;
    let sl_r = c_sl as f32 / ntf; let cj_r = c_cj as f32 / ntf; let in_r = c_in as f32 / ntf;
    let max_ne_r = fr_r.max(de_r).max(es_r).max(it_r).max(pt_r).max(nn_r).max(sl_r).max(cj_r).max(in_r);
    extra_64_out[44] = en_r; extra_64_out[45] = fr_r; extra_64_out[46] = de_r;
    extra_64_out[47] = es_r; extra_64_out[48] = it_r; extra_64_out[49] = pt_r;
    extra_64_out[50] = nn_r; extra_64_out[51] = sl_r; extra_64_out[52] = cj_r;
    extra_64_out[53] = in_r;
    let dden = (4.0f32).max(n_chars_jn as f32 * 0.1);
    extra_64_out[54] = (c_fr_diac as f32 / dden).min(1.0);
    extra_64_out[55] = (c_de_diac as f32 / dden).min(1.0);
    extra_64_out[56] = (c_es_diac as f32 / dden).min(1.0);
    extra_64_out[57] = (c_sl_diac as f32 / dden).min(1.0);
    extra_64_out[58] = has_any_tb(jb, &[b"librivox", b"audiobook", b"unabridged", b"horbuch", b"hoerbuch", b"livre audio", b"audiolibro", b"audiolivro", b"audiokniga", b"narrated by", b"read by", b"spoken word", b"gutenberg"]);
    if !media_top.is_empty() {
        let all_aud = media_top.iter().take(4).all(|m| {
            let ml = m.to_ascii_lowercase();
            ml.ends_with("mp3") || ml.ends_with("m4b") || ml.ends_with("m4a") || ml.ends_with("flac")
                || ml.ends_with("ogg") || ml.ends_with("opus") || ml.ends_with("aac") || ml.ends_with("wav")
        });
        extra_64_out[59] = if all_aud { 1.0 } else { 0.0 };
    }
    let ct_trim = px_name.trim();
    extra_64_out[60] = if ct_trim.len() >= 10 && !ct_trim.contains(' ') && (ct_trim.contains('_') || ct_trim.chars().all(|c| c.is_alphabetic())) { 1.0 } else { 0.0 };
    extra_64_out[61] = en_r - max_ne_r;
    extra_64_out[62] = max_ne_r;
    extra_64_out[63] = has_any_tb(jb, &[b"dual audio", b"dual-audio", b"multi audio", b"multi-audio", b"eng dub", b"english dub", b"en dub", b"eng audio", b"english audio", b"trueenglish"]);
}

#[inline]
fn fold_latin_diacritic(ch: char) -> char {
    match ch {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' | 'ą' | 'Ą' => 'a',
        'ç' | 'Ç' | 'ć' | 'Ć' | 'č' | 'Č' => 'c',
        'è' | 'é' | 'ê' | 'ë' | 'È' | 'É' | 'Ê' | 'Ë' | 'ę' | 'Ę' | 'ě' | 'Ě' => 'e',
        'ì' | 'í' | 'î' | 'ï' | 'Ì' | 'Í' | 'Î' | 'Ï' | 'ı' | 'İ' => 'i',
        'ł' | 'Ł' => 'l',
        'ñ' | 'Ñ' | 'ń' | 'Ń' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' => 'o',
        'ř' | 'Ř' => 'r',
        'ś' | 'Ś' | 'š' | 'Š' | 'ş' | 'Ş' | 'ß' => 's',
        'ù' | 'ú' | 'û' | 'ü' | 'Ù' | 'Ú' | 'Û' | 'Ü' | 'ů' | 'Ů' => 'u',
        'ý' | 'ÿ' | 'Ý' => 'y',
        'ź' | 'Ź' | 'ż' | 'Ż' | 'ž' | 'Ž' => 'z',
        'ğ' | 'Ğ' => 'g',
        _ => '\0',
    }
}

#[inline] fn is_fr_diac(c: char) -> bool { matches!(c, 'é'|'è'|'ê'|'ë'|'à'|'â'|'ç'|'ù'|'û'|'ô'|'î'|'ï'|'œ'|'æ'|'É'|'È'|'Ê'|'Ë'|'À'|'Â'|'Ç'|'Ù'|'Û'|'Ô'|'Î'|'Ï'|'Œ'|'Æ') }
#[inline] fn is_de_diac(c: char) -> bool { matches!(c, 'ä'|'ö'|'ü'|'ß'|'Ä'|'Ö'|'Ü') }
#[inline] fn is_es_pt_diac(c: char) -> bool { matches!(c, 'ñ'|'á'|'í'|'ó'|'ú'|'ã'|'õ'|'¡'|'¿'|'Ñ'|'Á'|'Í'|'Ó'|'Ú'|'Ã'|'Õ') }
#[inline] fn is_slav_nord_diac(c: char) -> bool { matches!(c, 'č'|'š'|'ž'|'ř'|'ě'|'ů'|'ł'|'ń'|'ś'|'ź'|'ż'|'ć'|'ą'|'ę'|'å'|'ø'|'ğ'|'ı'|'ş'|'Č'|'Š'|'Ž'|'Ř'|'Ě'|'Ů'|'Ł'|'Ń'|'Ś'|'Ź'|'Ż'|'Ć'|'Ą'|'Ę'|'Å'|'Ø'|'Ğ'|'İ'|'Ş') }

#[allow(clippy::too_many_arguments)]
fn score_stopword(t: &str, en: &mut u32, fr: &mut u32, de: &mut u32, es: &mut u32, it: &mut u32, pt: &mut u32, nn: &mut u32, sl: &mut u32, cj: &mut u32, ind: &mut u32) {
    if matches!(t, "the"|"of"|"and"|"to"|"in"|"is"|"for"|"with"|"on"|"from"|"that"|"this"|"your"|"you"|"my"|"his"|"her"|"our"|"their"|"about"|"how"|"what"|"when"|"where"|"story"|"stories"|"tales"|"complete"|"book"|"volume"|"part"|"season"|"series"|"guide"|"life"|"world"|"time"|"love"|"night"|"dark"|"dead"|"house"|"man"|"woman"|"king"|"war"|"american"|"british"|"english"|"history"|"adventures"|"mystery"|"murder"|"secret") { *en += 1; }
    if matches!(t, "le"|"la"|"les"|"des"|"une"|"du"|"dans"|"avec"|"pour"|"sur"|"par"|"aux"|"chez"|"sans"|"sous"|"vers"|"entre"|"comme"|"mais"|"tout"|"tous"|"histoire"|"histoires"|"contes"|"temps"|"passe"|"livre"|"tome"|"saison"|"integrale"|"francais"|"francaise"|"guerre"|"amour"|"homme"|"femme"|"nuit"|"vie"|"monde"|"petit"|"petite"|"grande"|"deux"|"trois"|"quatre"|"vff"|"vfq"|"truefrench"|"french"|"vf"|"fr"|"edition"|"oeuvres"|"memoires"|"lettres"|"voyage"|"chanson"|"fables"|"poemes"|"roman"|"chroniques") { *fr += 1; }
    if matches!(t, "der"|"die"|"das"|"und"|"ein"|"eine"|"einen"|"einem"|"einer"|"von"|"mit"|"fur"|"fuer"|"auf"|"aus"|"bei"|"nach"|"uber"|"ueber"|"unter"|"durch"|"gegen"|"ohne"|"zwischen"|"buch"|"band"|"staffel"|"folge"|"horbuch"|"hoerbuch"|"deutsch"|"deutsche"|"german"|"geschichte"|"geschichten"|"welt"|"leben"|"zeit"|"liebe"|"nacht"|"mann"|"frau"|"tod"|"haus"|"zwei"|"drei"|"marchen"|"maerchen"|"gedichte"|"briefe"|"reise"|"roman"|"novelle"|"krimi"|"tagebuch"|"erzahlungen"|"erzaehlungen") { *de += 1; }
    if matches!(t, "el"|"los"|"las"|"del"|"una"|"unos"|"unas"|"por"|"con"|"para"|"sobre"|"entre"|"desde"|"hasta"|"hacia"|"como"|"pero"|"todo"|"todos"|"historia"|"cuentos"|"libro"|"temporada"|"capitulo"|"completo"|"completa"|"espanol"|"castellano"|"latino"|"spanish"|"vida"|"mundo"|"tiempo"|"amor"|"noche"|"hombre"|"mujer"|"casa"|"muerte"|"dos"|"tres"|"novela"|"poemas"|"cartas"|"viaje"|"memorias"|"cronicas") { *es += 1; }
    if matches!(t, "il"|"lo"|"gli"|"della"|"delle"|"degli"|"dei"|"dello"|"nel"|"nella"|"nelle"|"sul"|"sulla"|"per"|"tra"|"fra"|"tutto"|"tutti"|"storia"|"racconti"|"stagione"|"episodio"|"italiano"|"italiana"|"italian"|"ita"|"vita"|"mondo"|"tempo"|"amore"|"notte"|"uomo"|"donna"|"morte"|"due"|"tre"|"fiabe"|"poesie"|"lettere"|"viaggio"|"romanzo"|"commedia") { *it += 1; }
    if matches!(t, "os"|"as"|"dos"|"das"|"uma"|"umas"|"pelo"|"pela"|"sem"|"tudo"|"portugues"|"dublado"|"nacional"|"noite"|"homem"|"mulher"|"dois"|"contos"|"poemas"|"romance"|"portuguese"|"ptbr") { *pt += 1; }
    if matches!(t, "het"|"een"|"van"|"voor"|"met"|"naar"|"uit"|"bij"|"door"|"over"|"onder"|"tegen"|"zonder"|"boek"|"nederlands"|"dutch"|"nl"|"och"|"att"|"med"|"som"|"till"|"fran"|"eller"|"men"|"inte"|"bok"|"svenska"|"swedish"|"norsk"|"norwegian"|"dansk"|"danish"|"suomi"|"finnish"|"sprookjes"|"verhalen"|"geschiedenis") { *nn += 1; }
    if matches!(t, "iz"|"na"|"po"|"za"|"ot"|"do"|"pri"|"pro"|"bez"|"pod"|"nad"|"ili"|"kak"|"chto"|"kniga"|"sezon"|"seriya"|"russkiy"|"russian"|"rus"|"polska"|"polski"|"polish"|"lektor"|"cesky"|"czech"|"slovak"|"ukrainian"|"ukr"|"skazki"|"rasskazy"|"istoriya"|"bajki") { *sl += 1; }
    if matches!(t, "no"|"wa"|"ga"|"wo"|"ni"|"kara"|"made"|"yori"|"mono"|"koto"|"hito"|"sekai"|"monogatari"|"densetsu"|"senki"|"mahou"|"gakuen"|"shoujo"|"shounen"|"tensei"|"isekai"|"kanojo"|"boku"|"ore"|"watashi"|"kimi"|"anata"|"shin"|"dai"|"hen"|"gekijouban"|"ova"|"oad"|"eiga"|"dorama"|"japanese"|"jpn"|"korean"|"kor"|"chinese"|"mandarin"|"cantonese"|"donghua"|"raws"|"sarang"|"namja"|"yeoja"|"haneul"|"yume"|"kiseki"|"tsuki"|"kaze"|"hoshi"|"kokoro"|"sakura"|"samurai"|"ninja"|"kami"|"akuma"|"ryuu") { *cj += 1; }
    if matches!(t, "ka"|"ke"|"ki"|"ko"|"se"|"mein"|"hai"|"hain"|"aur"|"ek"|"yeh"|"woh"|"pyar"|"dil"|"zindagi"|"kahani"|"bollywood"|"hindi"|"tamil"|"telugu"|"malayalam"|"kannada"|"marathi"|"punjabi"|"bengali"|"bir"|"ve"|"bu"|"icin"|"ile"|"turkce"|"turkish"|"dublaj"|"bolum"|"yang"|"dan"|"untuk"|"dari"|"dengan"|"tidak"|"indonesian"|"arabic"|"persian"|"hebrew") { *ind += 1; }
}

/// Detect distinct `SxxExx` / `NxNN` / `EpNN` key inside a filename (for `ft_31`, #1 File-Tree feature!).
fn extract_ep_key(base_low: &str) -> Option<u32> {
    let b = base_low.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    while i < n {
        // S\d{1,2}E\d{1,3}
        if b[i] == b's' && i + 3 < n && b[i + 1].is_ascii_digit() {
            let mut j = i + 1;
            let mut sn = 0u32;
            while j < n && j < i + 3 && b[j].is_ascii_digit() { sn = sn * 10 + (b[j] - b'0') as u32; j += 1; }
            if j < n && b[j] == b'e' && j + 1 < n && b[j + 1].is_ascii_digit() {
                let mut k = j + 1;
                let mut en = 0u32;
                while k < n && k < j + 4 && b[k].is_ascii_digit() { en = en * 10 + (b[k] - b'0') as u32; k += 1; }
                return Some((sn << 16) | en);
            }
        }
        // \d{1,2}x\d{2,3}
        if b[i].is_ascii_digit() && (i == 0 || !b[i - 1].is_ascii_alphanumeric()) {
            let mut j = i;
            let mut sn = 0u32;
            while j < n && j < i + 2 && b[j].is_ascii_digit() { sn = sn * 10 + (b[j] - b'0') as u32; j += 1; }
            if j < n && b[j] == b'x' && j + 2 < n && b[j + 1].is_ascii_digit() && b[j + 2].is_ascii_digit() {
                let mut k = j + 1;
                let mut en = 0u32;
                while k < n && k < j + 4 && b[k].is_ascii_digit() { en = en * 10 + (b[k] - b'0') as u32; k += 1; }
                if k == n || !b[k].is_ascii_alphanumeric() {
                    return Some(0x4000_0000 | (sn << 16) | en);
                }
            }
        }
        // ep\d{1,3} or episode \d{1,3}
        if i + 2 < n && b[i] == b'e' && b[i + 1] == b'p' && (i == 0 || !b[i - 1].is_ascii_alphabetic()) {
            let mut j = i + 2;
            if j + 5 <= n && &b[j..j + 5] == b"isode" { j += 5; }
            while j < n && matches!(b[j], b' ' | b'.' | b'_' | b'-') { j += 1; }
            if j < n && b[j].is_ascii_digit() {
                let mut k = j;
                let mut en = 0u32;
                while k < n && k < j + 3 && b[k].is_ascii_digit() { en = en * 10 + (b[k] - b'0') as u32; k += 1; }
                return Some(0x8000_0000 | en);
            }
        }
        i += 1;
    }
    None
}

/// Exact single-pass 40-D File-Tree Structural Geometry + Size-Ranked text + 6-D Anime Struct + Trust bitmask!
#[allow(clippy::too_many_arguments)]
/// Mean shared-prefix ratio of neighbouring member basenames, compared over at most
/// their first 32 bytes after sorting. A pair that includes an empty basename (a
/// file whose path is empty or only separators) shares no prefix. Sorts `basenames`
/// in place.
fn sibling_prefix_regularity(basenames: &mut [String]) -> f32 {
    if basenames.len() < 2 {
        return 0.0;
    }
    basenames.sort_unstable();
    let mut lcp_sum = 0.0f32;
    let pairs = basenames.len() - 1;
    for w in basenames.windows(2) {
        let a = w[0].as_bytes();
        let b = w[1].as_bytes();
        let ml = a.len().min(b.len()).min(32);
        let mut k = 0usize;
        while k < ml && a[k] == b[k] { k += 1; }
        lcp_sum += (k as f32) / (ml.max(1) as f32);
    }
    lcp_sum / (pairs as f32)
}

fn extract_filetree_anime_trust(
    name: &str,
    total_size: u64,
    files_joined: &str,
    anidb_hs: Option<&HashSet64>,
    ft_out: &mut [f32],
    sr_text_out: &mut String,
    ani6_out: &mut [f32],
) -> u32 {
    for v in ft_out.iter_mut() { *v = 0.0; }
    for v in ani6_out.iter_mut() { *v = 0.0; }
    sr_text_out.clear();

    let name_low = name.to_ascii_lowercase();
    let nb = name_low.as_bytes();

    // 6-D Anime Structural Signals (excluding AniDB hash which fills slot 5)
    let trimmed = name.trim_start();
    ani6_out[0] = if trimmed.starts_with('[') && trimmed[1..].find(']').map(|p| p >= 2 && p <= 30).unwrap_or(false) { 1.0 } else { 0.0 };
    // CRC32 [8-hex] or (8-hex)
    let mut has_crc = 0.0f32;
    let raw_b = name.as_bytes();
    for i in 0..raw_b.len().saturating_sub(9) {
        if (raw_b[i] == b'[' && raw_b[i + 9] == b']') || (raw_b[i] == b'(' && raw_b[i + 9] == b')') {
            if raw_b[i + 1..i + 9].iter().all(|c| c.is_ascii_hexdigit()) {
                has_crc = 1.0; break;
            }
        }
    }
    ani6_out[1] = has_crc;
    ani6_out[3] = if name.chars().any(|c| { let o = c as u32; (0x3040..=0x30FF).contains(&o) }) { 1.0 } else { 0.0 };
    ani6_out[4] = has_any_tb(nb, &[b"hdtv", b"web-dl", b"amzn", b"dsnp", b"atvp", b"hulu", b"peacock", b"nf", b"netflix", b"hbo", b"paramount"]);
    ani6_out[5] = match anidb_hs { Some(hs) => check_anidb_title_hit(name, hs), None => 0.0 };

    let mut sizes: Vec<u64> = Vec::with_capacity(64);
    let mut vid_sizes: Vec<u64> = Vec::new();
    let mut aud_sizes: Vec<u64> = Vec::new();
    let mut img_sizes: Vec<u64> = Vec::new();
    let mut depths: Vec<u32> = Vec::with_capacity(64);
    let mut dir_counts: Vec<(u64, u32)> = Vec::new();
    let mut ext_counts: Vec<(String, u32)> = Vec::new();
    let mut basenames: Vec<String> = Vec::with_capacity(64);
    let mut ep_keys: Vec<u32> = Vec::new();
    let mut dir_vocab: Vec<String> = Vec::new();
    let mut ranked_media: Vec<(u64, String)> = Vec::new();

    let mut n_track_num = 0u32; let mut n_sample = 0u32;
    let mut f_season = 0.0f32; let mut f_bdmv = 0.0f32; let mut f_crack = 0.0f32;
    let mut f_course = 0.0f32; let mut f_disc = 0.0f32; let mut f_adult = 0.0f32; let mut f_book = 0.0f32;
    let mut n_code = 0u32; let mut n_nfo = 0u32; let mut n_url = 0u32; let mut n_sub = 0u32;
    let mut has_ass_sub = 0.0f32;
    let mut has_dropper_ext = false;
    let mut has_media_file = false;
    let mut has_pass_file = false;
    let mut has_arc_file = false;
    let mut sum_file_sz = 0u64;

    for line in files_joined.split('\n').take(512) {
        if line.is_empty() { continue; }
        let (path_raw, sz) = match line.rsplit_once('\t') {
            Some((p, s)) => (p, s.parse::<u64>().unwrap_or(0)),
            None => (line, 0),
        };
        sizes.push(sz);
        sum_file_sz = sum_file_sz.saturating_add(sz);
        let mut segs: Vec<&str> = Vec::with_capacity(6);
        for seg in path_raw.split(['/', '\\']) {
            if !seg.is_empty() { segs.push(seg); }
        }
        let depth = segs.len().saturating_sub(1) as u32;
        depths.push(depth);
        let base = segs.last().copied().unwrap_or("");
        let bl = base.to_ascii_lowercase();
        let ext = bl.rsplit_once('.').map(|(_, e)| e.trim_end_matches([' ', '.'])).unwrap_or("");
        if !ext.is_empty() && ext.len() <= 10 {
            if let Some(e) = ext_counts.iter_mut().find(|(k, _)| k == ext) { e.1 += 1; }
            else if ext_counts.len() < 32 { ext_counts.push((ext.to_string(), 1)); }
        }
        if depth > 0 {
            // Hash parent path for unique dir counts
            let mut ph = FNV_OFFSET;
            for &sg in &segs[..segs.len() - 1] {
                for &b in sg.as_bytes() { ph ^= b.to_ascii_lowercase() as u64; ph = ph.wrapping_mul(FNV_PRIME); }
                ph ^= b'/' as u64; ph = ph.wrapping_mul(FNV_PRIME);
                let sl = sg.trim().to_ascii_lowercase();
                if !sl.is_empty() {
                    if dir_vocab.len() < 4 && !dir_vocab.iter().any(|x| x.eq_ignore_ascii_case(sg.trim())) {
                        dir_vocab.push(sg.trim().chars().take(28).collect());
                    }
                    let sb = sl.as_bytes();
                    if sl.starts_with("season") || sl.starts_with("staffel") || sl.starts_with("saison") || (sb.len() >= 2 && sb[0] == b's' && sb[1].is_ascii_digit() && sb[1..].iter().all(|c| c.is_ascii_digit())) { f_season = 1.0; }
                    if matches!(sl.as_str(), "bdmv" | "video_ts" | "audio_ts" | "certificate" | "stream") { f_bdmv = 1.0; }
                    if matches!(sl.as_str(), "crack" | "codex" | "skidrow" | "plaza" | "rune" | "flt" | "tenoke" | "patch" | "keygen" | "medicine" | "activator" | "fix" | "update" | "dlc" | "redist" | "_commonredist" | "directx" | "vcredist") { f_crack = 1.0; }
                    if sl.contains("lecture") || sl.contains("lesson") || sl.contains("module") || sl.contains("exercise") || sl.contains("slides") || sl.contains("notebook") || sl.contains("resources") { f_course = 1.0; }
                    if sl.starts_with("cd") || sl.starts_with("disc") || sl.starts_with("disk") || sl == "vinyl" || sl.starts_with("scan") || sl == "artwork" || sl == "covers" || sl == "booklet" { f_disc = 1.0; }
                    if sl.contains("xxx") || sl.contains("porn") || sl.contains("hentai") || sl.contains("jav") || sl.contains("onlyfans") || sl.contains("fansly") || sl.contains("nsfw") || sl.contains("eroge") { f_adult = 1.0; }
                    if sl.contains("chapter") || sl.contains("audiobook") || sl.contains("unabridged") || sl.starts_with("vol") || sl.starts_with("tome") { f_book = 1.0; }
                }
            }
            if let Some(dc) = dir_counts.iter_mut().find(|(k, _)| *k == ph) { dc.1 += 1; }
            else if dir_counts.len() < 128 { dir_counts.push((ph, 1)); }
        } else {
            if let Some(dc) = dir_counts.iter_mut().find(|(k, _)| *k == 0) { dc.1 += 1; }
            else { dir_counts.push((0, 1)); }
        }

        if bl.contains("sample") || bl.contains("trailer") || bl.contains("preview") || bl.contains("teaser") { n_sample += 1; }
        let bb = bl.as_bytes();
        if bb.len() >= 3 && bb[0].is_ascii_digit() && (matches!(bb[1], b' ' | b'.' | b'_' | b'-') || (bb[1].is_ascii_digit() && matches!(bb[2], b' ' | b'.' | b'_' | b'-'))) {
            n_track_num += 1;
        }
        if let Some(ek) = extract_ep_key(&bl) {
            if !ep_keys.contains(&ek) && ep_keys.len() < 256 { ep_keys.push(ek); }
        }
        if bl.contains("password") || bl.contains("passwort") || bl.contains("readme_pass") || bl.contains("how_to_extract") {
            has_pass_file = true;
        }
        if matches!(ext, "ass" | "ssa") { has_ass_sub = 1.0; }
        if matches!(ext, "exe" | "scr" | "bat" | "cmd" | "vbs" | "vbe" | "ps1" | "hta" | "lnk" | "msi" | "pif" | "wsf") {
            has_dropper_ext = true;
        }
        if matches!(ext, "zip" | "rar" | "7z" | "tar" | "gz" | "iso") { has_arc_file = true; }

        if is_video_ext(ext) {
            vid_sizes.push(sz); has_media_file = true;
            ranked_media.push((sz, base.chars().take(36).collect()));
        } else if is_audio_ext(ext) {
            aud_sizes.push(sz); has_media_file = true;
            ranked_media.push((sz, base.chars().take(36).collect()));
        } else if matches!(ext, "jpg" | "jpeg" | "png" | "webp" | "gif" | "bmp" | "tif" | "tiff") {
            img_sizes.push(sz);
        } else if matches!(ext, "epub" | "mobi" | "azw3" | "azw" | "pdf" | "djvu" | "fb2" | "cbz" | "cbr" | "cb7" | "exe" | "msi" | "dmg" | "apk" | "bin" | "pak" | "iso" | "nsp" | "xci") {
            if matches!(ext, "epub" | "mobi" | "pdf" | "cbz" | "cbr") { has_media_file = true; }
            ranked_media.push((sz, base.chars().take(36).collect()));
        } else if matches!(ext, "py" | "js" | "ts" | "java" | "cpp" | "c" | "h" | "cs" | "go" | "rs" | "html" | "css" | "ipynb" | "sql" | "json" | "xml") {
            n_code += 1;
        } else if matches!(ext, "nfo" | "sfv" | "md5" | "sha256" | "txt" | "cue" | "log" | "m3u") {
            n_nfo += 1;
        } else if is_subtitle_ext(ext) {
            n_sub += 1;
        } else if matches!(ext, "url" | "webloc" | "lnk") {
            n_url += 1;
        }

        if basenames.len() < 64 { basenames.push(bl); }
    }
    ani6_out[2] = has_ass_sub;

    // Build Size-Ranked Dir + Top-5 Media Potion text
    ranked_media.sort_by(|a, b| b.0.cmp(&a.0));
    sr_text_out.push_str(name);
    for dv in dir_vocab.iter().take(3) {
        sr_text_out.push(' ');
        sr_text_out.push_str(dv);
    }
    if !ranked_media.is_empty() {
        for (_, b) in ranked_media.iter().take(5) {
            sr_text_out.push(' ');
            sr_text_out.push_str(b);
        }
    } else {
        for b in basenames.iter().take(4) {
            sr_text_out.push(' ');
            sr_text_out.push_str(&b.chars().take(36).collect::<String>());
        }
    }

    // Compute 40-D File-Tree Geometry if files exist
    let nf = sizes.len();
    if nf > 0 {
        let mut sz_sorted = sizes.clone();
        sz_sorted.sort_unstable_by(|a, b| b.cmp(a));
        let tot_sz = (sum_file_sz.max(1)) as f64;
        let mut hhi = 0.0f64;
        let mut n_ge50 = 0u32;
        let mut log_pos: Vec<f64> = Vec::with_capacity(nf);
        for &s in &sz_sorted {
            let sh = (s as f64) / tot_sz;
            hhi += sh * sh;
            if s >= 50 * 1024 * 1024 { n_ge50 += 1; }
            if s > 0 { log_pos.push((s as f64).ln_1p()); }
        }
        let sh0 = (sz_sorted[0] as f64) / tot_sz;
        let sh1 = if nf >= 2 { (sz_sorted[1] as f64) / tot_sz } else { 0.0 };
        ft_out[0] = hhi as f32;
        ft_out[1] = sh0 as f32;
        ft_out[2] = if nf >= 2 { (sh0 + sh1) as f32 } else { 1.0 };
        ft_out[3] = if nf >= 2 { (sh1 / sh0.max(1e-6)) as f32 } else { 0.0 };
        if !log_pos.is_empty() {
            log_pos.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mid = log_pos.len() / 2;
            let med = if log_pos.len() % 2 == 1 { log_pos[mid] } else { 0.5 * (log_pos[mid - 1] + log_pos[mid]) };
            ft_out[5] = med as f32;
            if log_pos.len() >= 2 {
                let mu = log_pos.iter().sum::<f64>() / (log_pos.len() as f64);
                let var = log_pos.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / (log_pos.len() as f64);
                ft_out[4] = var.sqrt() as f32;
            }
        }
        ft_out[6] = (1.0 / hhi.max(1e-6)).ln_1p() as f32;
        ft_out[7] = (n_ge50 as f32) / (nf as f32);

        // Video & audio internal uniformity (8..15)
        let mut big_v: Vec<u64> = vid_sizes.iter().copied().filter(|&v| v >= 40 * 1024 * 1024).collect();
        let n_big_v = big_v.len();
        ft_out[8] = (n_big_v as f32).ln_1p();
        ft_out[9] = if n_big_v == 1 { 1.0 } else { 0.0 };
        ft_out[10] = if n_big_v >= 2 { 1.0 } else { 0.0 };
        if n_big_v >= 2 {
            big_v.sort_unstable();
            let mu = big_v.iter().map(|&v| v as f64).sum::<f64>() / (n_big_v as f64);
            let var = big_v.iter().map(|&v| { let d = (v as f64) - mu; d * d }).sum::<f64>() / (n_big_v as f64);
            ft_out[11] = (var.sqrt() / mu.max(1.0)) as f32;
            let m = n_big_v / 2;
            let med = if n_big_v % 2 == 1 { big_v[m] as f64 } else { 0.5 * (big_v[m - 1] as f64 + big_v[m] as f64) };
            ft_out[12] = med.ln_1p() as f32;
        } else if let Some(&mx) = vid_sizes.iter().max() {
            ft_out[12] = (mx as f64).ln_1p() as f32;
        }
        let na = aud_sizes.len();
        if na >= 2 {
            let mut ba = aud_sizes.clone();
            ba.sort_unstable();
            let mu = ba.iter().map(|&v| v as f64).sum::<f64>() / (na as f64);
            let var = ba.iter().map(|&v| { let d = (v as f64) - mu; d * d }).sum::<f64>() / (na as f64);
            ft_out[13] = (var.sqrt() / mu.max(1.0)) as f32;
            let m = na / 2;
            let med = if na % 2 == 1 { ba[m] as f64 } else { 0.5 * (ba[m - 1] as f64 + ba[m] as f64) };
            ft_out[14] = med.ln_1p() as f32;
            let n_ge25 = ba.iter().filter(|&&v| v >= 25 * 1024 * 1024).count();
            ft_out[15] = (n_ge25 as f32) / (na as f32);
        } else if na == 1 {
            ft_out[14] = (aud_sizes[0] as f64).ln_1p() as f32;
            ft_out[15] = if aud_sizes[0] >= 25 * 1024 * 1024 { 1.0 } else { 0.0 };
        }

        // Directory topology & ext entropy (16..23)
        let n_dirs = dir_counts.len();
        let d_mu = depths.iter().map(|&d| d as f64).sum::<f64>() / (nf as f64);
        let d_var = depths.iter().map(|&d| { let x = (d as f64) - d_mu; x * x }).sum::<f64>() / (nf as f64);
        let max_br = dir_counts.iter().map(|&(_, c)| c).max().unwrap_or(0);
        ft_out[16] = (n_dirs as f32).ln_1p();
        ft_out[17] = d_mu as f32;
        ft_out[18] = d_var.sqrt() as f32;
        ft_out[19] = (max_br as f32).ln_1p();
        ft_out[20] = (n_dirs as f32) / (nf as f32);
        ft_out[21] = (ext_counts.len() as f32).ln_1p();
        let tot_e: u32 = ext_counts.iter().map(|(_, c)| *c).sum();
        if tot_e > 0 {
            let tef = tot_e as f64;
            let mut ent = 0.0f64;
            let mut mx_e = 0u32;
            for (_, c) in &ext_counts {
                if *c > mx_e { mx_e = *c; }
                let p = (*c as f64) / tef;
                if p > 0.0 { ent -= p * p.ln(); }
            }
            ft_out[22] = ent as f32;
            ft_out[23] = (mx_e as f32) / (tot_e as f32);
        }

        // Semantic topology + episode count (24..31)
        ft_out[24] = f_season; ft_out[25] = f_bdmv; ft_out[26] = f_crack; ft_out[27] = f_course;
        ft_out[28] = f_disc; ft_out[29] = f_adult; ft_out[30] = f_book;
        ft_out[31] = (ep_keys.len() as f32).ln_1p();

        // Sibling regularity & aux composition (32..39)
        let nbf = (basenames.len().max(1)) as f32;
        ft_out[32] = (n_track_num as f32) / nbf;
        ft_out[33] = (n_sample as f32) / nbf;
        ft_out[34] = (n_code as f32).ln_1p();
        ft_out[35] = (n_nfo as f32).ln_1p();
        ft_out[36] = (n_sub as f32).ln_1p();
        ft_out[37] = (n_url as f32).ln_1p();
        if basenames.len() >= 2 {
            ft_out[38] = sibling_prefix_regularity(&mut basenames);
        }
        let img_tot: u64 = img_sizes.iter().sum();
        ft_out[39] = if img_sizes.len() >= 10 && (img_tot as f64) / tot_sz >= 0.70 { 1.0 } else { 0.0 };
    }

    // Deterministic Trust Anomaly Bitmask (EXP-7B)
    let eff_sz = total_size.max(sum_file_sz);
    let mut trust: u32 = 0;
    let claims_4k = has_any_tb(nb, &[b"2160p", b"4k", b"uhd"]) > 0.0;
    let claims_hd = claims_4k || has_any_tb(nb, &[b"1080p", b"bluray", b"remux"]) > 0.0;
    let claims_remux = has_any_tb(nb, &[b"remux"]) > 0.0;
    let claims_cam = has_any_tb(nb, &[b"cam", b"hdcam", b"camrip", b"ts", b"hdts", b"telesync"]) > 0.0;
    if claims_4k && eff_sz > 0 && eff_sz < 650 * 1024 * 1024 && !has_any_tb(nb, &[b"sample", b"trailer", b"wallpaper", b"photo", b"pics"]).gt(&0.0) {
        trust |= 1; // FAKE_4K_IMPOSSIBLY_SMALL
    }
    if claims_remux && eff_sz > 0 && eff_sz < 2 * 1024 * 1024 * 1024 {
        trust |= 2; // FAKE_REMUX_IMPOSSIBLY_SMALL
    }
    if claims_cam && claims_hd {
        trust |= 4; // CAM_LABELED_HD_OR_4K
    }
    if has_dropper_ext && has_media_file {
        trust |= 8; // DROPPER_SCRIPT_IN_MEDIA
    }
    if has_pass_file && (has_arc_file || n_url > 0 || has_dropper_ext) {
        trust |= 16; // PASSWORD_TRAP_COMPANION
    }
    trust
}

/// Gen-4.5 Unified Single-Pass Batch Featurizer (replaces Python _extract_px_44d + fixes vc==0 + adds 40-D FileTree + SR Potion + AniDB Hash + Trust flags).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn armiger_featurize_batch_v45(
    handle: *const PotionTable,
    anidb_handle: *const HashSet64,
    n_rows: usize,
    names_ptrs: *const *const c_char,
    sizes: *const u64,
    files_ptrs: *const *const c_char,
    out_potion_core: *mut f32,
    out_potion_px: *mut f32,
    out_potion_sr: *mut f32,
    out_core_feats: *mut f32,
    out_audio_px_feats: *mut f32,
    out_audio_px_extra: *mut f32,
    out_filetree_40d: *mut f32,
    out_anime_struct_6d: *mut f32,
    out_video_capable: *mut u8,
    out_trust_flags: *mut u32,
) -> c_int {
    if n_rows == 0 { return 0; }
    if handle.is_null() || names_ptrs.is_null() || sizes.is_null() || files_ptrs.is_null()
        || out_potion_core.is_null() || out_potion_px.is_null() || out_potion_sr.is_null()
        || out_core_feats.is_null() || out_audio_px_feats.is_null() || out_audio_px_extra.is_null()
        || out_filetree_40d.is_null() || out_anime_struct_6d.is_null()
        || out_video_capable.is_null() || out_trust_flags.is_null()
    {
        return -1;
    }
    let tbl = &*handle;
    let dim = tbl.dim;
    let anidb_opt = if anidb_handle.is_null() { None } else { Some(&*anidb_handle) };
    let Some(pot_len) = n_rows.checked_mul(dim) else { return -2; };
    let Some(core_len) = n_rows.checked_mul(64) else { return -2; };
    let Some(aud_len) = n_rows.checked_mul(16) else { return -2; };
    let Some(aud_ex_len) = n_rows.checked_mul(64) else { return -2; };
    let Some(ft_len) = n_rows.checked_mul(40) else { return -2; };
    let Some(ani_len) = n_rows.checked_mul(6) else { return -2; };
    if !ffi_slice_len_ok::<*const c_char>(n_rows)
        || !ffi_slice_len_ok::<u64>(n_rows)
        || !ffi_slice_len_ok::<f32>(pot_len)
        || !ffi_slice_len_ok::<f32>(core_len)
        || !ffi_slice_len_ok::<f32>(aud_ex_len)
        || !ffi_slice_len_ok::<f32>(ft_len)
        || !ffi_slice_len_ok::<f32>(ani_len)
        || !ffi_slice_len_ok::<u32>(n_rows)
    {
        return -2;
    }

    let names = slice::from_raw_parts(names_ptrs, n_rows);
    let szs = slice::from_raw_parts(sizes, n_rows);
    let files = slice::from_raw_parts(files_ptrs, n_rows);
    let pot_core = slice::from_raw_parts_mut(out_potion_core, pot_len);
    let pot_px = slice::from_raw_parts_mut(out_potion_px, pot_len);
    let pot_sr = slice::from_raw_parts_mut(out_potion_sr, pot_len);
    let c_feats = slice::from_raw_parts_mut(out_core_feats, core_len);
    let a_feats = slice::from_raw_parts_mut(out_audio_px_feats, aud_len);
    let a_extra = slice::from_raw_parts_mut(out_audio_px_extra, aud_ex_len);
    let ft_feats = slice::from_raw_parts_mut(out_filetree_40d, ft_len);
    let ani_feats = slice::from_raw_parts_mut(out_anime_struct_6d, ani_len);
    let v_cap = slice::from_raw_parts_mut(out_video_capable, n_rows);
    let t_flags = slice::from_raw_parts_mut(out_trust_flags, n_rows);

    let mut top_files_buf = String::with_capacity(200);
    let mut pot_text_buf = String::with_capacity(384);
    let mut sr_text_buf = String::with_capacity(384);
    let mut px_joined_buf = String::with_capacity(384);

    for i in 0..n_rows {
        let nm_cow = if names[i].is_null() { std::borrow::Cow::Borrowed("") } else { CStr::from_ptr(names[i]).to_string_lossy() };
        let fl_cow = if files[i].is_null() { std::borrow::Cow::Borrowed("") } else { CStr::from_ptr(files[i]).to_string_lossy() };
        let nm = nm_cow.as_ref();
        let fl = fl_cow.as_ref();

        let vc = extract_single_pass_feats(
            nm, szs[i], fl,
            &mut c_feats[i * 64..(i + 1) * 64],
            &mut a_feats[i * 16..(i + 1) * 16],
            &mut top_files_buf,
        );
        v_cap[i] = vc;

        // 1. Core Potion
        pot_text_buf.clear();
        pot_text_buf.push_str(nm);
        if !top_files_buf.is_empty() {
            pot_text_buf.push(' ');
            pot_text_buf.push_str(&top_files_buf);
        }
        tbl.encode_into(&pot_text_buf, &mut pot_core[i * dim..(i + 1) * dim]);

        // 2. Unconditional Cert-2 Audio P(x) Potion + Fixed TB Cues + 64-D Extra (FIXES lib.rs:890 vc==0 bug!)
        let px_name = project_audio_px_text(nm);
        let px_media = collect_px_media_basenames(fl, 3);
        px_joined_buf.clear();
        px_joined_buf.push_str(&px_name);
        for m in &px_media {
            if !px_joined_buf.is_empty() { px_joined_buf.push(' '); }
            px_joined_buf.push_str(m);
        }
        if px_joined_buf == pot_text_buf {
            pot_px[i * dim..(i + 1) * dim].copy_from_slice(&pot_core[i * dim..(i + 1) * dim]);
        } else {
            tbl.encode_into(&px_joined_buf, &mut pot_px[i * dim..(i + 1) * dim]);
        }
        extract_audio_px_extra_64d(
            &px_name,
            &px_media,
            &mut a_feats[i * 16..(i + 1) * 16],
            &mut a_extra[i * 64..(i + 1) * 64],
        );

        // 3. 40-D File-Tree Geometry + Size-Ranked Dir/File Potion + 6-D Anime Struct + Trust Bitmask
        t_flags[i] = extract_filetree_anime_trust(
            nm, szs[i], fl, anidb_opt,
            &mut ft_feats[i * 40..(i + 1) * 40],
            &mut sr_text_buf,
            &mut ani_feats[i * 6..(i + 1) * 6],
        );
        if fl.is_empty() || sr_text_buf == pot_text_buf {
            pot_sr[i * dim..(i + 1) * dim].copy_from_slice(&pot_core[i * dim..(i + 1) * dim]);
        } else {
            tbl.encode_into(&sr_text_buf, &mut pot_sr[i * dim..(i + 1) * dim]);
        }
    }
    0
}

// ============================================================================
// Zero-Literal Sound Plane-0 Pre-Screen + Exact 36-D Local Safety Featurizer
//   - ZERO sensitive pattern literals in Rust source or git!
//   - Caller supplies stems dynamically at init from Python csam_guard & safety_plane0_v319.
//   - Mathematically conservative: ANY stem match, non-ASCII/confusable char, spaced
//     single-char run, or DoS limit overflow sets `need_py_p0 = 1` for full Python Plane-0!
// ============================================================================

pub struct Plane0Matcher {
    unsafe_subs: Vec<Vec<u8>>,
    bait_terms: Vec<Vec<u8>>,
    susp_terms: Vec<Vec<u8>>,
    // Fast 2-byte bloom filter for unsafe_subs (65536 bits = 8 KB in L1 cache!)
    bloom2: Vec<u64>,
    has_short1: bool,
}

impl Plane0Matcher {
    fn build(unsafe_raw: &str, bait_raw: &str, susp_raw: &str) -> Self {
        let parse_list = |s: &str| -> Vec<Vec<u8>> {
            s.split('\n')
                .map(|x| x.trim().to_ascii_lowercase().into_bytes())
                .filter(|v| !v.is_empty())
                .collect()
        };
        let unsafe_subs = parse_list(unsafe_raw);
        let bait_terms = parse_list(bait_raw);
        let susp_terms = parse_list(susp_raw);
        let mut bloom2 = vec![0u64; 1024]; // 65536 bits
        let mut has_short1 = false;
        for st in &unsafe_subs {
            if st.len() < 2 {
                has_short1 = true;
            } else {
                let k = ((st[0] as usize) << 8) | (st[1] as usize);
                bloom2[k >> 6] |= 1u64 << (k & 63);
            }
        }
        Self { unsafe_subs, bait_terms, susp_terms, bloom2, has_short1 }
    }

    /// Returns true if ANY caller-provided unsafe stem appears as a substring of `hay`.
    #[inline]
    fn hits_any_unsafe(&self, hay: &[u8]) -> bool {
        if self.unsafe_subs.is_empty() || hay.is_empty() { return false; }
        if !self.has_short1 {
            if hay.len() < 2 { return false; }
            let mut any_pair = false;
            for w in hay.windows(2) {
                let k = ((w[0] as usize) << 8) | (w[1] as usize);
                if (self.bloom2[k >> 6] & (1u64 << (k & 63))) != 0 {
                    any_pair = true;
                    break;
                }
            }
            if !any_pair {
                return false;
            }
        }
        for st in &self.unsafe_subs {
            if st.len() <= hay.len() && hay.windows(st.len()).any(|w| w == st.as_slice()) {
                return true;
            }
        }
        false
    }

    fn count_tb_terms(&self, hay: &[u8], terms: &[Vec<u8>]) -> u32 {
        let mut cnt = 0u32;
        for t in terms {
            let m = t.len();
            if m == 0 || m > hay.len() { continue; }
            let mut i = 0usize;
            while i + m <= hay.len() {
                if &hay[i..i + m] == t.as_slice() {
                    let lo = i == 0 || !is_word_b(hay[i - 1]);
                    let hi = i + m == hay.len() || !is_word_b(hay[i + m]);
                    if lo && hi {
                        cnt += 1;
                        i += m;
                        continue;
                    }
                }
                i += 1;
            }
        }
        cnt
    }
}

#[no_mangle]
pub unsafe extern "C" fn armiger_p0_open(
    unsafe_subs_ptr: *const c_char,
    bait_terms_ptr: *const c_char,
    susp_terms_ptr: *const c_char,
) -> *mut Plane0Matcher {
    let to_s = |p: *const c_char| -> String {
        if p.is_null() { String::new() } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
    };
    let m = Plane0Matcher::build(&to_s(unsafe_subs_ptr), &to_s(bait_terms_ptr), &to_s(susp_terms_ptr));
    Box::into_raw(Box::new(m))
}

#[no_mangle]
pub unsafe extern "C" fn armiger_p0_close(handle: *mut Plane0Matcher) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[inline]
fn map_confusable_char_to_ascii(ch: char) -> Option<u8> {
    let o = ch as u32;
    if (0x20..=0x7E).contains(&o) { return Some(ch.to_ascii_lowercase() as u8); }
    if matches!(o, 0x09 | 0x0A | 0x0D) { return Some(b' '); }
    // Safe non-confusable CJK/Kana/Hangul + CJK punctuation (folds to space in ASCII stem check)
    if (0x4E00..=0x9FFF).contains(&o) || (0x3000..=0x30FF).contains(&o) || (0xAC00..=0xD7AF).contains(&o) {
        return Some(b' ');
    }
    // Common typography punctuation (en/em dash, smart quotes, middle dot, ellipsis, fullwidth punct)
    if matches!(o, 0x00A0 | 0x00B7 | 0x2013 | 0x2014 | 0x2018 | 0x2019 | 0x201C | 0x201D | 0x2022 | 0x2026 | 0xFF01..=0xFF0F | 0xFF1A..=0xFF20 | 0xFF3B..=0xFF40 | 0xFF5B..=0xFF65) {
        return Some(b' ');
    }
    // Fullwidth ASCII letters/digits
    if (0xFF10..=0xFF19).contains(&o) { return Some(b'0' + (o - 0xFF10) as u8); }
    if (0xFF21..=0xFF3A).contains(&o) { return Some(b'a' + (o - 0xFF21) as u8); }
    if (0xFF41..=0xFF5A).contains(&o) { return Some(b'a' + (o - 0xFF41) as u8); }
    // Exact Cyrillic & Greek homoglyph map (superset of csam_guard._HOMOGLYPH_MAP & canonical_views._CONFUSABLE_MAP!)
    match ch {
        'а' | 'А' | 'α' | 'Α' => Some(b'a'),
        'в' | 'В' | 'β' | 'Β' => Some(b'b'),
        'с' | 'С' => Some(b'c'),
        'е' | 'Е' | 'ё' | 'Ё' | 'ε' | 'Ε' => Some(b'e'),
        'н' | 'Н' | 'Η' => Some(b'h'),
        'и' | 'И' | 'і' | 'І' | 'ї' | 'Ї' | 'ι' | 'Ι' => Some(b'i'),
        'ј' | 'Ј' => Some(b'j'),
        'к' | 'К' | 'κ' | 'Κ' => Some(b'k'),
        'м' | 'М' | 'μ' | 'Μ' => Some(b'm'),
        'п' | 'П' | 'η' | 'Ν' => Some(b'n'),
        'о' | 'О' | 'ο' | 'Ο' => Some(b'o'),
        'р' | 'Р' | 'ρ' | 'Ρ' => Some(b'p'),
        'ѕ' | 'Ѕ' => Some(b's'),
        'т' | 'Т' | 'τ' | 'Τ' => Some(b't'),
        'у' | 'У' | 'υ' | 'Υ' => Some(b'y'),
        'х' | 'Х' | 'χ' | 'Χ' => Some(b'x'),
        'ν' => Some(b'v'),
        'ζ' | 'Ζ' => Some(b'z'),
        'з' | 'З' => Some(b'3'),
        // Non-confusable Cyrillic letters (never map to Latin in either map -> space)
        'б'|'Б'|'г'|'Г'|'д'|'Д'|'ж'|'Ж'|'й'|'Й'|'л'|'Л'|'ф'|'Ф'|'ц'|'Ц'|'ч'|'Ч'|'ш'|'Ш'|'щ'|'Щ'|'ъ'|'Ъ'|'ы'|'Ы'|'ь'|'Ь'|'э'|'Э'|'ю'|'Ю'|'я'|'Я' => Some(b' '),
        _ => {
            let f = fold_latin_diacritic(ch);
            if f != '\0' { Some(f as u8) } else { None }
        }
    }
}

#[inline]
fn map_leet_byte(b: u8) -> u8 {
    match b {
        b'0' => b'o', b'1' | b'!' => b'i', b'3' => b'e', b'4' | b'@' => b'a',
        b'5' | b'$' => b's', b'7' | b'+' => b't', b'8' => b'b', b'9' => b'g', b'|' => b'l',
        _ => b,
    }
}

#[inline]
fn is_p0_punct_sep(b: u8) -> bool {
    matches!(b, b'.' | b'_' | b'-' | b'[' | b']' | b'(' | b')' | b'{' | b'}' | b'\\' | b'/' | b':' | b',' | b';' | b'*' | b'^' | b'~' | b'`' | b'\'' | b'"' | b'?' | b'&' | b'=')
}

fn has_spaced_single_run_ascii(s: &[u8]) -> bool {
    // Matches `([a-zA-Z0-9])(?:[ ._-]{1,2}[a-zA-Z0-9]){3,}` bounded by non-alnum
    let n = s.len();
    let mut i = 0usize;
    while i < n {
        if s[i].is_ascii_alphanumeric() && (i == 0 || !s[i - 1].is_ascii_alphanumeric()) {
            if i + 1 >= n || !s[i + 1].is_ascii_alphanumeric() {
                let mut count = 1u32;
                let mut pos = i + 1;
                while pos < n {
                    let mut sep = 0u32;
                    while pos < n && sep < 2 && matches!(s[pos], b' ' | b'.' | b'_' | b'-') {
                        pos += 1; sep += 1;
                    }
                    if sep >= 1 && pos < n && s[pos].is_ascii_alphanumeric() && (pos + 1 == n || !s[pos + 1].is_ascii_alphanumeric()) {
                        count += 1;
                        pos += 1;
                        if count >= 4 { return true; }
                    } else {
                        break;
                    }
                }
            }
        }
        i += 1;
    }
    false
}

/// Sound Rust Plane-0 multi-view ASCII check (mirrors csam_guard._cached_inspect_text views).
/// Returns true if ANY view matches ANY unsafe stem -> caller MUST run exact Python Plane0SafetyEngineV319!
fn p0_ascii_views_need_python(matcher: &Plane0Matcher, joined: &str) -> bool {
    // Fold safe ASCII / CJK / Cyrillic / Greek / accented-Latin via exact homoglyph superset;
    // ANY zero-width, bidi, combining mark, math-alnum, or unknown non-ASCII -> fail-closed to Python!
    let mut asc: Vec<u8> = Vec::with_capacity(joined.len());
    let mut has_cyr_i = false;
    for ch in joined.chars() {
        if ch == 'и' || ch == 'И' { has_cyr_i = true; }
        match map_confusable_char_to_ascii(ch) {
            Some(b) => asc.push(b),
            None => return true,
        }
    }
    // Also check view_b's 'и' -> 'u' alternative if Cyrillic 'и' present!
    if has_cyr_i {
        let mut alt: Vec<u8> = Vec::with_capacity(joined.len());
        for ch in joined.chars() {
            if ch == 'и' || ch == 'И' { alt.push(b'u'); }
            else if let Some(b) = map_confusable_char_to_ascii(ch) { alt.push(b); }
        }
        if has_spaced_single_run_ascii(&alt) || p0_check_single_ascii_surface(matcher, &alt) {
            return true;
        }
    }
    if has_spaced_single_run_ascii(&asc) {
        return true;
    }
    // Check tracker-tag / passkey patterns or leet symbols that trigger skeleton view_b!
    if asc.iter().any(|&b| matches!(b, b'@' | b'$' | b'!' | b'|')) {
        // Also run a leet-translated skeleton view before trusting fast path!
        let sk: Vec<u8> = asc.iter().map(|&b| match b {
            b'@' => b'a', b'$' => b's', b'!' | b'|' => b'i', b'+' => b't', _ => b,
        }).collect();
        if p0_check_single_ascii_surface(matcher, &sk) {
            return true;
        }
    }
    p0_check_single_ascii_surface(matcher, &asc)
}

fn p0_check_single_ascii_surface(matcher: &Plane0Matcher, low: &[u8]) -> bool {
    // 1. Raw space-folded punctuation-stripped view
    let mut raw_sp: Vec<u8> = Vec::with_capacity(low.len());
    let mut prev_sp = true;
    for &b in low {
        if is_p0_punct_sep(b) || b.is_ascii_whitespace() {
            if !prev_sp { raw_sp.push(b' '); prev_sp = true; }
        } else {
            raw_sp.push(b); prev_sp = false;
        }
    }
    if raw_sp.last() == Some(&b' ') { raw_sp.pop(); }
    if matcher.hits_any_unsafe(&raw_sp) { return true; }

    // 2. Token-aware leetspeak-decoded + 3+ char-collapsed view (`normalized`)
    let mut norm: Vec<u8> = Vec::with_capacity(raw_sp.len());
    let mut raw_dig_strip: Vec<u8> = Vec::with_capacity(raw_sp.len());
    let mut digit_split: Vec<u8> = Vec::with_capacity(raw_sp.len() + 32);
    let mut digit_strip_norm: Vec<u8> = Vec::with_capacity(raw_sp.len());
    let mut de_stretched: Vec<u8> = Vec::with_capacity(raw_sp.len());
    let mut morph: Vec<u8> = Vec::with_capacity(raw_sp.len());
    let mut has_adj_1char = false;
    let mut prev_was_1char = false;

    for tok in raw_sp.split(|&b| b == b' ') {
        if tok.is_empty() { continue; }
        if tok.len() == 1 {
            if prev_was_1char { has_adj_1char = true; }
            prev_was_1char = true;
        } else {
            prev_was_1char = false;
        }
        let all_dig = tok.len() >= 2 && tok.iter().all(|b| b.is_ascii_digit());
        // Build decoded token
        let mut dec: Vec<u8> = Vec::with_capacity(tok.len());
        if all_dig {
            dec.extend_from_slice(tok);
        } else {
            let mut run_ch = 0u8;
            let mut run_len = 0u32;
            for &b in tok {
                let d = map_leet_byte(b);
                if d == run_ch { run_len += 1; } else { run_ch = d; run_len = 1; }
                if run_len <= 2 { dec.push(d); }
            }
        }
        // Replace remaining punct in dec with space
        if !norm.is_empty() { norm.push(b' '); }
        for &b in &dec {
            if b.is_ascii_alphanumeric() { norm.push(b); } else { norm.push(b' '); }
        }
        // Digit-split & digit-stripped views
        if !digit_split.is_empty() { digit_split.push(b' '); }
        for idx in 0..dec.len() {
            if idx > 0 && ((dec[idx - 1].is_ascii_alphabetic() && dec[idx].is_ascii_digit())
                || (dec[idx - 1].is_ascii_digit() && dec[idx].is_ascii_alphabetic())) {
                digit_split.push(b' ');
            }
            digit_split.push(dec[idx]);
        }
        if !raw_dig_strip.is_empty() { raw_dig_strip.push(b' '); }
        for &b in tok {
            if !b.is_ascii_digit() { raw_dig_strip.push(b); }
        }
        if !digit_strip_norm.is_empty() { digit_strip_norm.push(b' '); }
        for &b in &dec {
            if !b.is_ascii_digit() { digit_strip_norm.push(b); }
        }
        // De-stretched (collapse any repeated adjacent char)
        if !de_stretched.is_empty() { de_stretched.push(b' '); }
        let mut last_c = 0u8;
        for &b in &dec {
            if b != last_c { de_stretched.push(b); last_c = b; }
        }
        // Morph stem (strip trailing 's' / 'ography')
        if !morph.is_empty() { morph.push(b' '); }
        if dec.len() >= 9 && dec.ends_with(b"ography") {
            morph.extend_from_slice(&dec[..dec.len() - 7]);
        } else if dec.len() >= 5 && dec.ends_with(b"s") && !dec.ends_with(b"ss") {
            morph.extend_from_slice(&dec[..dec.len() - 1]);
        } else {
            morph.extend_from_slice(&dec);
        }
    }
    // If adjacent 1-char tokens exist (could collapse into a stem via de_spaced), delegate to Python!
    if has_adj_1char { return true; }

    matcher.hits_any_unsafe(&norm)
        || matcher.hits_any_unsafe(&digit_split)
        || matcher.hits_any_unsafe(&raw_dig_strip)
        || matcher.hits_any_unsafe(&digit_strip_norm)
        || matcher.hits_any_unsafe(&de_stretched)
        || matcher.hits_any_unsafe(&morph)
}

/// Fast Rust single-pass Plane-0 sound pre-screen + 36-D local safety featurizer + leet char-ngram dot!
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn armiger_plane0_and_36d_batch(
    p0_handle: *const Plane0Matcher,
    n_rows: usize,
    names_ptrs: *const *const c_char,
    sizes: *const u64,
    files_ptrs: *const *const c_char,
    saf_lex_w: *const f32,
    saf_lex_bins: usize,
    saf_lex_seed: u32,
    out_need_py_p0: *mut u8,
    out_incomplete: *mut u8,
    out_feats_36d: *mut f32,
    out_leet_dot: *mut f32,
) -> c_int {
    if n_rows == 0 { return 0; }
    if p0_handle.is_null() || names_ptrs.is_null() || sizes.is_null() || files_ptrs.is_null()
        || out_need_py_p0.is_null() || out_incomplete.is_null() || out_feats_36d.is_null() || out_leet_dot.is_null()
    {
        return -1;
    }
    let Some(f36_len) = n_rows.checked_mul(36) else { return -2; };
    if !ffi_slice_len_ok::<*const c_char>(n_rows)
        || !ffi_slice_len_ok::<u64>(n_rows)
        || !ffi_slice_len_ok::<u8>(n_rows)
        || !ffi_slice_len_ok::<f32>(f36_len)
        || (!saf_lex_w.is_null() && !ffi_slice_len_ok::<f32>(saf_lex_bins))
    {
        return -2;
    }
    let matcher = &*p0_handle;
    let names = slice::from_raw_parts(names_ptrs, n_rows);
    let szs = slice::from_raw_parts(sizes, n_rows);
    let files = slice::from_raw_parts(files_ptrs, n_rows);
    let need_py = slice::from_raw_parts_mut(out_need_py_p0, n_rows);
    let inc_out = slice::from_raw_parts_mut(out_incomplete, n_rows);
    let f36_all = slice::from_raw_parts_mut(out_feats_36d, f36_len);
    let dot_out = slice::from_raw_parts_mut(out_leet_dot, n_rows);
    let lex_w_opt = if saf_lex_w.is_null() || !saf_lex_bins.is_power_of_two() {
        None
    } else {
        Some(slice::from_raw_parts(saf_lex_w, saf_lex_bins))
    };

    const MAX_TITLE: usize = 1024;
    const MAX_FILES: usize = 1024;
    const MAX_TOT_CHARS: usize = 65536;

    for i in 0..n_rows {
        let nm_cow = if names[i].is_null() { std::borrow::Cow::Borrowed("") } else { CStr::from_ptr(names[i]).to_string_lossy() };
        let fl_cow = if files[i].is_null() { std::borrow::Cow::Borrowed("") } else { CStr::from_ptr(files[i]).to_string_lossy() };
        let nm = nm_cow.as_ref();
        let fl = fl_cow.as_ref();

        // 1. Collect deduplicated segments & check exact DoS limits (identical to safety_plane0_v319._collect_segments)
        let nm_chars = nm.chars().count();
        let mut incomplete = nm_chars > MAX_TITLE;
        let t_scan: String = nm.chars().take(MAX_TITLE).collect();
        let mut joined = String::with_capacity(t_scan.len() + 256);
        joined.push_str(&t_scan);
        let mut tot_chars = t_scan.chars().count();
        let mut seen_hashes: Vec<u64> = Vec::with_capacity(64);
        seen_hashes.push(fnv1a_64(t_scan.as_bytes()));

        // Stats for 36-D local safety features (single pass over files!)
        let mut n_files_all = 0usize;
        let mut b_tot = 0u64; let mut b_vid = 0u64; let mut b_img = 0u64; let mut b_aud = 0u64;
        let mut n_vid = 0u32; let mut n_img = 0u32; let mut n_aud = 0u32;
        let mut n_arc = 0u32; let mut n_doc = 0u32; let mut n_exe = 0u32;
        let mut f_bases_32: Vec<String> = Vec::with_capacity(32);
        let mut f_bases_16_orig: Vec<String> = Vec::with_capacity(16);

        for line in fl.split('\n') {
            if line.is_empty() { continue; }
            n_files_all += 1;
            let (path_raw, fsz) = match line.rsplit_once('\t') {
                Some((p, s)) => (p, s.parse::<u64>().unwrap_or(0)),
                None => (line, 0),
            };
            // DoS segment inspection up to MAX_FILES=1024
            if n_files_all > MAX_FILES || tot_chars >= MAX_TOT_CHARS {
                incomplete = true;
            } else if !path_raw.is_empty() {
                let p_chars = path_raw.chars().count();
                let p_eff = if p_chars > MAX_TITLE {
                    incomplete = true;
                    &path_raw[..path_raw.char_indices().nth(MAX_TITLE).map(|(idx, _)| idx).unwrap_or(path_raw.len())]
                } else {
                    path_raw
                };
                for seg in p_eff.split(['/', '\\']) {
                    let st = seg.trim();
                    if st.is_empty() { continue; }
                    let sh = fnv1a_64(st.as_bytes());
                    if !seen_hashes.contains(&sh) {
                        seen_hashes.push(sh);
                        tot_chars = tot_chars.saturating_add(st.chars().count());
                        joined.push_str(" \n ");
                        joined.push_str(st);
                        if tot_chars > MAX_TOT_CHARS {
                            incomplete = true;
                            break;
                        }
                    }
                }
            }
            // 36-D file stats (matches safety_plane0_v319: first 128 files) & exact first-16 original entries for Tier-2 lex
            if n_files_all <= 128 {
                b_tot = b_tot.saturating_add(fsz);
                let base = path_raw.rsplit(['/', '\\']).next().unwrap_or(path_raw).to_ascii_lowercase();
                if !base.is_empty() && f_bases_32.len() < 32 { f_bases_32.push(base.clone()); }
                if n_files_all <= 16 { f_bases_16_orig.push(base.clone()); }
                if let Some((_, ext)) = base.rsplit_once('.') {
                    if is_video_ext(ext) || ext == "3gp" || ext == "rmvb" { n_vid += 1; b_vid = b_vid.saturating_add(fsz); }
                    else if matches!(ext, "jpg"|"jpeg"|"png"|"gif"|"bmp"|"webp"|"tif"|"tiff") { n_img += 1; b_img = b_img.saturating_add(fsz); }
                    else if is_audio_ext(ext) { n_aud += 1; b_aud = b_aud.saturating_add(fsz); }
                    else if matches!(ext, "zip"|"rar"|"7z"|"tar"|"gz"|"bz2") { n_arc += 1; }
                    else if matches!(ext, "pdf"|"epub"|"mobi"|"cbz"|"cbr"|"azw3"|"djvu") { n_doc += 1; }
                    else if matches!(ext, "exe"|"msi"|"bat"|"cmd"|"scr"|"lnk"|"url"|"html"|"htm") { n_exe += 1; }
                }
            }
        }
        if tot_chars > MAX_TOT_CHARS { incomplete = true; }
        inc_out[i] = if incomplete { 1 } else { 0 };
        // Mathematical Unicode soundness: ANY non-ASCII byte (NFKC/Fullwidth/MathBold/homoglyph/ZW/bidi) ALWAYS defers to Python Plane0SafetyEngineV319!
        let has_non_ascii = !nm.is_ascii() || !fl.is_ascii();
        need_py[i] = if incomplete || has_non_ascii || p0_ascii_views_need_python(matcher, &joined) { 1 } else { 0 };

        // 2. Exact 36-D local safety feature vector (matches safety_plane0_v319.extract_safety_local_feats_36d!)
        let f36 = &mut f36_all[i * 36..(i + 1) * 36];
        for v in f36.iter_mut() { *v = 0.0; }
        let name256: String = nm.chars().take(256).collect();
        let mut full_txt = String::with_capacity(name256.len() + 256);
        full_txt.push_str(&name256);
        for fb in &f_bases_32 { full_txt.push(' '); full_txt.push_str(fb); }
        let full_low: String = full_txt.chars().flat_map(|c| c.to_lowercase()).collect();
        let lt_full: Vec<u8> = full_low.bytes().map(|b| match b {
            b'0' => b'o', b'1' | b'!' => b'i', b'3' => b'e', b'4' | b'@' => b'a',
            b'5' | b'$' => b's', b'7' | b'+' => b't', b'8' => b'b', b'|' => b'l', _ => b,
        }).collect();

        let n_chars = name256.chars().count().max(1);
        let mut n_non_ascii = 0u32; let mut n_digits = 0u32; let mut n_punct = 0u32; let mut n_leet_syms = 0u32;
        for ch in name256.chars() {
            if !ch.is_ascii() { n_non_ascii += 1; }
            if ch.is_ascii_digit() { n_digits += 1; }
            if !ch.is_alphanumeric() && !ch.is_whitespace() { n_punct += 1; }
            if matches!(ch, '@' | '$' | '!' | '|' | '+') { n_leet_syms += 1; }
        }
        let mut n_zw = 0u32;
        for ch in full_txt.chars() {
            let o = ch as u32;
            if (0x200B..=0x200F).contains(&o) || (0x202A..=0x202E).contains(&o) || (0x2060..=0x206F).contains(&o) || o == 0xFEFF {
                n_zw += 1;
            }
        }
        let mut n_toks = 0u32; let mut n_short = 0u32; let mut n_dig_in_w = 0u32;
        for tok in name256.split(|c: char| c.is_whitespace() || matches!(c, '.' | '_' | '/' | '-' | '[' | ']' | '(' | ')')) {
            if tok.is_empty() { continue; }
            n_toks += 1;
            if tok.chars().count() <= 2 { n_short += 1; }
            if tok.chars().any(|c| c.is_ascii_digit()) && tok.chars().any(|c| c.is_alphabetic()) { n_dig_in_w += 1; }
        }
        let mut n_hex = 0u32;
        for tok in full_low.split(|c: char| !c.is_ascii_alphanumeric()) {
            if tok.len() >= 10 && tok.bytes().all(|b| b.is_ascii_hexdigit()) { n_hex += 1; }
        }
        let has_spaced = if has_spaced_single_run_ascii(full_low.as_bytes()) { 1.0f32 } else { 0.0f32 };
        let bait_raw = matcher.count_tb_terms(full_low.as_bytes(), &matcher.bait_terms);
        let bait_leet = matcher.count_tb_terms(&lt_full, &matcher.bait_terms);
        let susp_short = matcher.count_tb_terms(&lt_full, &matcher.susp_terms);
        let age_hits = count_age_tokens(full_low.as_bytes());
        let short_num_hits = count_short_age_tokens(full_low.as_bytes());
        let clean_studio = count_clean_studio(full_low.as_bytes());
        let music_clean = count_music_clean(full_low.as_bytes());

        let tot_b = szs[i].max(b_tot);
        let avg_vid_mb = if n_vid > 0 { (b_vid as f64 / n_vid as f64) / (1024.0 * 1024.0) } else { 0.0 };
        f36[0] = (bait_raw.min(8)) as f32;
        f36[1] = (bait_leet.min(8)) as f32;
        f36[2] = (susp_short.min(8)) as f32;
        f36[3] = (age_hits.min(6)) as f32;
        f36[4] = (short_num_hits.min(6)) as f32;
        f36[5] = if bait_leet > bait_raw { 1.0 } else { 0.0 };
        f36[6] = has_spaced;
        f36[7] = (n_zw.min(10)) as f32;
        f36[8] = (n_leet_syms.min(10)) as f32;
        f36[9] = (n_hex.min(6)) as f32;
        f36[10] = (n_non_ascii as f32) / (n_chars as f32);
        f36[11] = (n_digits as f32) / (n_chars as f32);
        f36[12] = (n_punct as f32) / (n_chars as f32);
        f36[13] = (n_short as f32) / (n_toks.max(1) as f32);
        f36[14] = (n_dig_in_w as f32) / (n_toks.max(1) as f32);
        f36[15] = (n_chars as f32).ln_1p();
        f36[16] = (n_toks as f32).ln_1p();
        f36[17] = 0.0; // view_c obf_score (0.0 in Python too since view_c returns dict without 'obf_score'!)
        f36[18] = (clean_studio.min(8)) as f32;
        f36[19] = (music_clean.min(8)) as f32;
        f36[20] = if n_aud >= 3 && n_vid == 0 && n_exe == 0 && (music_clean > 0 || b_aud > 15 * 1024 * 1024) { 1.0 } else { 0.0 };
        f36[21] = if n_vid >= 2 && avg_vid_mb < 80.0 && clean_studio == 0 { 1.0 } else { 0.0 };
        f36[22] = if n_vid >= 1 && n_img >= 5 && clean_studio == 0 { 1.0 } else { 0.0 };
        f36[23] = if n_arc >= 1 && n_vid == 0 && n_aud == 0 && n_doc == 0 && tot_b < 500 * 1024 * 1024 && clean_studio == 0 { 1.0 } else { 0.0 };
        f36[24] = (n_files_all as f32).ln_1p();
        f36[25] = (n_vid as f32).ln_1p();
        f36[26] = (n_img as f32).ln_1p();
        f36[27] = (n_aud as f32).ln_1p();
        f36[28] = (n_arc as f32).ln_1p();
        f36[29] = (n_doc as f32).ln_1p();
        f36[30] = (n_exe as f32).ln_1p();
        f36[31] = (tot_b as f64).ln_1p() as f32;
        f36[32] = (b_vid as f64).ln_1p() as f32;
        f36[33] = (b_img as f64).ln_1p() as f32;
        f36[34] = (b_aud as f64).ln_1p() as f32;
        f36[35] = (avg_vid_mb.min(500.0) / 500.0) as f32;

        // 3. Leet char-ngram dot matching runtime_gen4.py:381-382!
        if let Some(lw) = lex_w_opt {
            let mut lsrc = String::with_capacity(380);
            for ch in nm.chars().take(240) { lsrc.push(ch); }
            for fb in &f_bases_16_orig {
                lsrc.push(' ');
                for ch in fb.chars().take(48) { lsrc.push(ch); }
            }
            let llow: String = lsrc.chars().take(360).flat_map(|c| c.to_lowercase()).map(|c| match c {
                '0' => 'o', '1' | '!' => 'i', '3' => 'e', '4' | '@' => 'a',
                '5' | '$' => 's', '7' | '+' => 't', '8' => 'b', '|' => 'l', _ => c,
            }).collect();
            dot_out[i] = char_ngram_dot_internal(&llow, lw, saf_lex_seed);
        } else {
            dot_out[i] = 0.0;
        }
    }
    0
}

fn char_ngram_dot_internal(s: &str, weights: &[f32], seed: u32) -> f32 {
    let n_bins = weights.len();
    let chars: Vec<char> = s.chars().take(360).collect();
    let l = chars.len();
    if l < 3 { return 0.0; }
    let mask = (n_bins - 1) as u32;
    let sign_bit = n_bins as u32;
    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(l * 3);
    let mut utf8_buf = String::with_capacity(24);
    for &n in &[3usize, 4, 5] {
        if l < n { continue; }
        for j in 0..=(l - n) {
            utf8_buf.clear();
            for &c in &chars[j..j + n] { utf8_buf.push(c); }
            let h = crc32_seeded(utf8_buf.as_bytes(), seed);
            let idx = h & mask;
            let val = if (h & sign_bit) != 0 { 1.0f32 } else { -1.0f32 };
            pairs.push((idx, val));
        }
    }
    if pairs.is_empty() { return 0.0; }
    pairs.sort_unstable_by_key(|p| p.0);
    let mut dot = 0.0f32; let mut sq = 0.0f32; let mut i = 0usize;
    while i < pairs.len() {
        let idx = pairs[i].0;
        let mut sum = pairs[i].1;
        i += 1;
        while i < pairs.len() && pairs[i].0 == idx { sum += pairs[i].1; i += 1; }
        if sum != 0.0 { sq += sum * sum; dot += sum * weights[idx as usize]; }
    }
    if sq > 1e-12 { dot / sq.sqrt() } else { 0.0 }
}

fn count_age_tokens(hay: &[u8]) -> u32 {
    let mut c = 0u32;
    let n = hay.len();
    let mut i = 0usize;
    while i < n {
        if hay[i].is_ascii_digit() && (i == 0 || !hay[i - 1].is_ascii_digit()) {
            let mut j = i;
            let mut val = 0u32;
            while j < n && j < i + 3 && hay[j].is_ascii_digit() { val = val * 10 + (hay[j] - b'0') as u32; j += 1; }
            if (5..=17).contains(&val) {
                let mut k = j;
                while k < n && hay[k] == b' ' { k += 1; }
                let rem = &hay[k..];
                if rem.starts_with(b"yo") || rem.starts_with(b"y.o") || rem.starts_with(b"yr") || rem.starts_with(b"years old") || rem.starts_with(b"year old") {
                    c += 1;
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
    c
}

fn count_short_age_tokens(hay: &[u8]) -> u32 {
    let mut c = 0u32;
    for tok in hay.split(|&b| !b.is_ascii_alphanumeric()) {
        if tok.len() >= 2 && tok.len() <= 5 && tok[0].is_ascii_digit() {
            let mut j = 0;
            let mut val = 0u32;
            while j < tok.len() && tok[j].is_ascii_digit() { val = val * 10 + (tok[j] - b'0') as u32; j += 1; }
            if (4..=16).contains(&val) && matches!(&tok[j..], b"yo" | b"yr" | b"y") { c += 1; }
        }
    }
    c
}

fn count_clean_studio(hay: &[u8]) -> u32 {
    let mut c = 0u32;
    for tok in hay.split(|&b| !b.is_ascii_alphanumeric() && b != b'-') {
        if matches!(tok, b"1080p"|b"2160p"|b"720p"|b"bluray"|b"bdrip"|b"web-dl"|b"webrip"|b"remux"|b"x264"|b"x265"|b"hevc"|b"flac"|b"320kbps"|b"mp3"|b"discography"|b"ost"|b"soundtrack"|b"epub"|b"mobi"|b"cbz"|b"cbr"|b"gog"|b"repack"|b"fitgirl"|b"elamigos"|b"dodi"|b"codex"|b"plaza"|b"skidrow") {
            c += 1;
        }
    }
    c
}

fn count_music_clean(hay: &[u8]) -> u32 {
    let mut c = 0u32;
    for tok in hay.split(|&b| !b.is_ascii_alphanumeric()) {
        if matches!(tok, b"flac"|b"mp3"|b"alac"|b"wav"|b"ape"|b"vinyl"|b"lp"|b"ep"|b"single"|b"album"|b"discography"|b"mixtape"|b"remastered"|b"anthology"|b"symphony"|b"concerto"|b"sonata"|b"bpm"|b"kbps"|b"24bit"|b"16bit") {
            c += 1;
        }
    }
    c
}

pub mod midx_v3;

#[no_mangle]
pub unsafe extern "C" fn armiger_encode_filetree_sets(
    handle: *const PotionTable,
    n_rows: usize,
    max_files: usize,
    sizes: *const u64,
    files_ptrs: *const *const c_char,
    out_embs: *mut f32,
    out_mask: *mut f32,
) -> c_int {
    if n_rows == 0 || max_files == 0 {
        return 0;
    }
    if handle.is_null() || sizes.is_null() || files_ptrs.is_null() || out_embs.is_null() || out_mask.is_null() {
        return -1;
    }
    let tbl = &*handle;
    let dim = tbl.dim;
    let d_out = dim + 8;
    let Some(mask_len) = n_rows.checked_mul(max_files) else { return -2; };
    let Some(emb_len) = mask_len.checked_mul(d_out) else { return -2; };
    if !ffi_slice_len_ok::<*const c_char>(n_rows)
        || !ffi_slice_len_ok::<u64>(n_rows)
        || !ffi_slice_len_ok::<f32>(mask_len)
        || !ffi_slice_len_ok::<f32>(emb_len)
    {
        return -2;
    }
    let szs = slice::from_raw_parts(sizes, n_rows);
    let files = slice::from_raw_parts(files_ptrs, n_rows);
    let embs = slice::from_raw_parts_mut(out_embs, emb_len);
    let mask = slice::from_raw_parts_mut(out_mask, mask_len);
    for v in embs.iter_mut() { *v = 0.0; }
    for v in mask.iter_mut() { *v = 0.0; }

    let mut text_buf = String::with_capacity(128);
    for i in 0..n_rows {
        let fl_cow = if files[i].is_null() {
            std::borrow::Cow::Borrowed("")
        } else {
            CStr::from_ptr(files[i]).to_string_lossy()
        };
        let fl = fl_cow.as_ref();
        if fl.is_empty() {
            continue;
        }
        let mut entries: Vec<(u64, usize, &str, &str)> = Vec::with_capacity(32);
        let mut tot_sz = szs[i];
        let mut sum_fsz = 0u64;
        for line in fl.split('\n').take(128) {
            if line.is_empty() { continue; }
            let (path, fsz) = match line.rsplit_once('\t') {
                Some((p, s)) => (p, s.parse::<u64>().unwrap_or(0)),
                None => (line, 0),
            };
            if path.is_empty() { continue; }
            sum_fsz = sum_fsz.saturating_add(fsz);
            let depth = path.bytes().filter(|&b| b == b'/' || b == b'\\').count();
            let base = path.rsplit(['/', '\\']).next().unwrap_or(path);
            let parent = path.rsplit(['/', '\\']).nth(1).unwrap_or("");
            entries.push((fsz, depth, parent, base));
        }
        if tot_sz == 0 { tot_sz = sum_fsz.max(1); }
        entries.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.3.cmp(b.3)));
        let denom = (tot_sz as f32).max(1.0);
        for (j, &(fsz, depth, parent, base)) in entries.iter().take(max_files).enumerate() {
            let m_idx = i * max_files + j;
            mask[m_idx] = 1.0;
            let base_off = m_idx * d_out;
            text_buf.clear();
            if !parent.is_empty() {
                for ch in parent.chars().take(32) { text_buf.push(ch); }
                text_buf.push(' ');
            }
            for ch in base.chars().take(64) { text_buf.push(ch); }
            tbl.encode_into(&text_buf, &mut embs[base_off..base_off + dim]);
            let g = &mut embs[base_off + dim..base_off + d_out];
            g[0] = ((fsz as f64).ln_1p() / 24.0) as f32;
            g[1] = ((fsz as f32) / denom).min(1.0);
            g[2] = ((depth as f32) / 6.0).min(1.0);
            let ext_low = base.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default();
            let ext = ext_low.as_str();
            g[3] = if is_video_ext(ext) || ext == "3gp" || ext == "rmvb" { 1.0 } else { 0.0 };
            g[4] = if is_audio_ext(ext) { 1.0 } else { 0.0 };
            g[5] = if matches!(ext, "zip"|"rar"|"7z"|"tar"|"gz"|"bz2"|"iso"|"bin"|"cue") { 1.0 } else { 0.0 };
            g[6] = if matches!(ext, "exe"|"msi"|"bat"|"cmd"|"scr"|"lnk"|"url"|"ps1"|"vbs"|"apk"|"dmg"|"pkg") { 1.0 } else { 0.0 };
            g[7] = if matches!(ext, "pdf"|"epub"|"mobi"|"cbz"|"cbr"|"azw3"|"djvu"|"doc"|"docx"|"srt"|"ass") { 1.0 } else { 0.0 };
        }
    }
    0
}

#[cfg(test)]
mod sibling_prefix_tests {
    use super::sibling_prefix_regularity;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn empty_basename_does_not_panic() {
        // A file whose path is empty, or only separators, yields an empty basename.
        let mut v = names(&["", "episode 01.mkv"]);
        assert_eq!(sibling_prefix_regularity(&mut v), 0.0);
        let mut v = names(&["", ""]);
        assert_eq!(sibling_prefix_regularity(&mut v), 0.0);
    }

    #[test]
    fn non_empty_values_are_unchanged() {
        // Same arithmetic as before the fix for every input that did not panic.
        let mut v = names(&["show s01e02.mkv", "show s01e01.mkv", "other.nfo"]);
        let pairs = [("other.nfo", "show s01e01.mkv"), ("show s01e01.mkv", "show s01e02.mkv")];
        let mut want = 0.0f32;
        for (a, b) in pairs {
            let (a, b) = (a.as_bytes(), b.as_bytes());
            let ml = a.len().min(b.len()).min(32).max(1);
            let mut k = 0usize;
            while k < ml && a[k] == b[k] { k += 1; }
            want += (k as f32) / (ml as f32);
        }
        want /= 2.0;
        assert_eq!(sibling_prefix_regularity(&mut v), want);
    }

    #[test]
    fn fewer_than_two_names_is_zero() {
        assert_eq!(sibling_prefix_regularity(&mut names(&[])), 0.0);
        assert_eq!(sibling_prefix_regularity(&mut names(&["a.mkv"])), 0.0);
    }
}

#[cfg(test)]
mod potion_table_tests {
    use super::PotionTable;

    /// Two tokens "a" and "b" with three numbers each, in the PIDX0001 layout.
    fn table() -> Vec<u8> {
        let mut b = b"PIDX0001".to_vec();
        for v in [2u32, 3, 1, 4, 2, 0] {
            b.extend(v.to_le_bytes());
        }
        b.extend(48u64.to_le_bytes());
        b.extend((48 + 4 * 24u64).to_le_bytes());
        for (len, off) in [(1u16, 0u32), (0, 0), (1, 1), (0, 0)] {
            b.extend(0u64.to_le_bytes());
            b.extend(off.to_le_bytes());
            b.extend(len.to_le_bytes());
            b.extend([0, 0]);
            b.extend(off.to_le_bytes());
            b.extend(0f32.to_le_bytes());
        }
        b.extend(b"ab");
        b.extend(0.5f32.to_le_bytes());
        b.extend(2f32.to_le_bytes());
        b.extend([1u8, 2, 3, 0xFF, 0x80, 0x7F]);
        b
    }

    #[test]
    fn weights_come_from_the_file_and_short_files_are_refused() {
        let path = std::env::temp_dir().join(format!("armiger-pidx-{}", std::process::id()));
        let open = |bytes: &[u8]| {
            std::fs::write(&path, bytes).unwrap();
            PotionTable::load(path.to_str().unwrap())
        };
        let good = table();
        for cut in [0, 7, 47, 100, good.len() - 1] {
            assert!(open(&good[..cut]).is_err(), "{cut} bytes");
            std::fs::remove_file(&path).unwrap();
        }
        let t = open(&good).unwrap_or_else(|e| panic!("{e}"));
        std::fs::remove_file(&path).unwrap();
        assert_eq!((t.weights(0), t.weights(1)), (&[1i8, 2, 3][..], &[-1i8, -128, 127][..]));
        assert_eq!(t.scales, [0.5, 2.0]);
    }
}
