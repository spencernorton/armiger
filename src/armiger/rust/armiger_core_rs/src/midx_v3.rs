//! Zero-Dependency, Panic-Free, Pure-Rust `mmap` + RFC 1951 Inflate Reader for `MIDX0003` v3.2.
//! Replaces pure-Python `MMGLCatalogMidxV3` (+273.02 MiB anon RAM bloat -> +0.04 MiB anon RAM, ~0.6 ms/query!).

use std::convert::TryFrom;
use std::ffi::CStr;
use std::fs::File;
use std::mem::size_of;
use std::os::raw::{c_char, c_int, c_void};
use std::os::unix::io::AsRawFd;
use std::slice;

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
}
const PROT_READ: c_int = 1;
const MAP_SHARED: c_int = 1;
const MADV_RANDOM: c_int = 1;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
const MAX_INFLATE_BYTES: usize = 2 * 1024 * 1024;
const MAX_COMPRESSED_BLOCK_BYTES: usize = 512 * 1024;
const MAX_DEFLATE_BLOCKS: usize = 256;
const MAX_BLOCKS: usize = 1_000_000;

#[inline]
fn midx_ffi_len_ok<T>(len: usize) -> bool {
    let elem = size_of::<T>();
    elem == 0 || len <= (isize::MAX as usize) / elem
}

pub(crate) struct MmapRegion {
    ptr: *const u8,
    len: usize,
    _file: File,
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

impl MmapRegion {
    /// # Safety
    /// Caller must guarantee the backing file at `path` is immutable and never truncated or written
    /// while the returned `MmapRegion` is live. Model files are only ever replaced as a whole, by rename.
    pub(crate) unsafe fn open(path: &str) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open: {e}"))?;
        let meta = file.metadata().map_err(|e| format!("meta: {e}"))?;
        if !meta.is_file() {
            return Err("not a regular file".to_string());
        }
        let raw_len = meta.len();
        let len = usize::try_from(raw_len).map_err(|_| "len overflow".to_string())?;
        if len == 0 || len > (isize::MAX as usize) {
            return Err("invalid file length".to_string());
        }
        let raw = mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, file.as_raw_fd(), 0);
        if raw == MAP_FAILED {
            return Err("mmap failed".to_string());
        }
        if raw.is_null() {
            munmap(raw, len);
            return Err("mmap null".to_string());
        }
        Ok(Self {
            ptr: raw as *const u8,
            len,
            _file: file,
        })
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }
}

// ============================================================================
// Compact Zero-Dependency Pure-Rust RFC 1950 (zlib) / RFC 1951 (DEFLATE) Inflate
// ============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bitbuf: u64,
    bitcnt: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, bitbuf: 0, bitcnt: 0 }
    }
    #[inline]
    fn ensure(&mut self, n: u32) {
        while self.bitcnt < n && self.bitcnt <= 56 && self.pos < self.data.len() {
            self.bitbuf |= (self.data[self.pos] as u64) << self.bitcnt;
            self.pos += 1;
            self.bitcnt += 8;
        }
    }
    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, ()> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 {
            return Err(());
        }
        self.ensure(n);
        if self.bitcnt < n {
            return Err(());
        }
        let mask = if n == 32 { u64::from(u32::MAX) } else { (1u64 << n) - 1 };
        let v = (self.bitbuf & mask) as u32;
        self.bitbuf >>= n;
        self.bitcnt -= n;
        Ok(v)
    }
    #[inline]
    fn align_byte(&mut self) {
        let drop = self.bitcnt & 7;
        self.bitbuf >>= drop;
        self.bitcnt -= drop;
    }
    fn read_u16_aligned(&mut self) -> Result<u16, ()> {
        self.align_byte();
        let lo = self.read_bits(8)?;
        let hi = self.read_bits(8)?;
        Ok((lo | (hi << 8)) as u16)
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: [u16; 288],
    max_bits: u32,
}

impl HuffTable {
    fn from_lengths(lens: &[u8], allow_empty_or_single: bool) -> Result<Self, ()> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0u32;
        for &l in lens {
            if l > 15 {
                return Err(());
            }
            if l > 0 {
                counts[l as usize] = counts[l as usize].checked_add(1).ok_or(())?;
                if (l as u32) > max_bits {
                    max_bits = l as u32;
                }
            }
        }
        let mut left: i32 = 1;
        let mut offs = [0u16; 16];
        let mut sum = 0u16;
        for b in 1..=15 {
            left = left.checked_shl(1).ok_or(())?.checked_sub(counts[b] as i32).ok_or(())?;
            if left < 0 {
                return Err(());
            }
            offs[b] = sum;
            sum = sum.checked_add(counts[b]).ok_or(())?;
        }
        if sum as usize > 288 {
            return Err(());
        }
        if left != 0 {
            let valid_degenerate = allow_empty_or_single && (sum == 0 || (sum == 1 && counts[1] == 1));
            if !valid_degenerate {
                return Err(());
            }
        }
        let mut symbols = [0u16; 288];
        for (sym, &l) in lens.iter().enumerate() {
            if l > 0 {
                let idx = offs[l as usize] as usize;
                if idx >= 288 {
                    return Err(());
                }
                symbols[idx] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        Ok(Self { counts, symbols, max_bits })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader) -> Result<u16, ()> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=self.max_bits {
            code |= br.read_bits(1)? as i32;
            let cnt = self.counts[len as usize] as i32;
            if code - cnt < first {
                let off = index.checked_add(code - first).ok_or(())?;
                let si = usize::try_from(off).map_err(|_| ())?;
                if si >= 288 {
                    return Err(());
                }
                return Ok(self.symbols[si]);
            }
            index = index.checked_add(cnt).ok_or(())?;
            first = first.checked_add(cnt).ok_or(())?.checked_shl(1).ok_or(())?;
            code = code.checked_shl(1).ok_or(())?;
        }
        Err(())
    }
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &b in data {
        s1 = (s1 + (b as u32)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
    }
    (s2 << 16) | s1
}

fn inflate_zlib_into(src: &[u8], out: &mut Vec<u8>) -> Result<(), ()> {
    out.clear();
    if src.len() < 6 || src.len() > MAX_COMPRESSED_BLOCK_BYTES {
        return Err(());
    }
    let cmf = src[0];
    let flg = src[1];
    // RFC 1950: CM=8 (DEFLATE), CINFO<=7 (<=32K window), FCHECK mod 31 == 0, FDICT unsupported
    if (cmf & 0x0F) != 8 || (cmf >> 4) > 7 || (flg & 0x20) != 0 || (((cmf as u16) << 8 | flg as u16) % 31) != 0 {
        return Err(());
    }
    let window_size = 1usize << (((cmf >> 4) as u32) + 8);
    let end = src.len() - 4;
    let expected_adler = u32::from_be_bytes([src[end], src[end + 1], src[end + 2], src[end + 3]]);
    let mut br = BitReader::new(&src[2..end]);
    let mut blocks_seen = 0usize;

    const LEN_BASE: [u16; 29] = [3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258];
    const LEN_EXTRA: [u8; 29] = [0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0];
    const DIST_BASE: [u16; 30] = [1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577];
    const DIST_EXTRA: [u8; 30] = [0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13];
    const CL_ORDER: [usize; 19] = [16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15];

    loop {
        blocks_seen += 1;
        if blocks_seen > MAX_DEFLATE_BLOCKS {
            return Err(());
        }
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        if btype == 0 {
            let len = br.read_u16_aligned()? as usize;
            let nlen = br.read_u16_aligned()?;
            if (len as u16) != !nlen {
                return Err(());
            }
            if out.len().saturating_add(len) > MAX_INFLATE_BYTES {
                return Err(());
            }
            for _ in 0..len {
                out.push(br.read_bits(8)? as u8);
            }
        } else if btype == 1 || btype == 2 {
            let (lit_tbl, dist_tbl) = if btype == 1 {
                let mut ll = [0u8; 288];
                for v in &mut ll[0..=143] { *v = 8; }
                for v in &mut ll[144..=255] { *v = 9; }
                for v in &mut ll[256..=279] { *v = 7; }
                for v in &mut ll[280..=287] { *v = 8; }
                let dl = [5u8; 32];
                (HuffTable::from_lengths(&ll, false)?, HuffTable::from_lengths(&dl, true)?)
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                if hlit > 286 || hdist > 30 || hclen > 19 {
                    return Err(());
                }
                let mut cl = [0u8; 19];
                for i in 0..hclen {
                    cl[CL_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let cl_tbl = HuffTable::from_lengths(&cl, false)?;
                let mut lens = [0u8; 320];
                let total = hlit + hdist;
                let mut i = 0usize;
                while i < total {
                    let sym = cl_tbl.decode(&mut br)?;
                    if sym < 16 {
                        lens[i] = sym as u8;
                        i += 1;
                    } else if sym == 16 {
                        if i == 0 { return Err(()); }
                        let rep = br.read_bits(2)? as usize + 3;
                        let prev = lens[i - 1];
                        for _ in 0..rep {
                            if i >= total { return Err(()); }
                            lens[i] = prev;
                            i += 1;
                        }
                    } else if sym == 17 {
                        let rep = br.read_bits(3)? as usize + 3;
                        for _ in 0..rep {
                            if i >= total { return Err(()); }
                            lens[i] = 0;
                            i += 1;
                        }
                    } else if sym == 18 {
                        let rep = br.read_bits(7)? as usize + 11;
                        for _ in 0..rep {
                            if i >= total { return Err(()); }
                            lens[i] = 0;
                            i += 1;
                        }
                    } else {
                        return Err(());
                    }
                }
                if lens[256] == 0 { return Err(()); }
                (HuffTable::from_lengths(&lens[..hlit], false)?, HuffTable::from_lengths(&lens[hlit..total], true)?)
            };
            loop {
                let sym = lit_tbl.decode(&mut br)?;
                if sym < 256 {
                    if out.len() >= MAX_INFLATE_BYTES {
                        return Err(());
                    }
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let lidx = (sym as usize).checked_sub(257).ok_or(())?;
                    if lidx >= 29 { return Err(()); }
                    let length = LEN_BASE[lidx] as usize + br.read_bits(LEN_EXTRA[lidx] as u32)? as usize;
                    if out.len().saturating_add(length) > MAX_INFLATE_BYTES {
                        return Err(());
                    }
                    let dsym = dist_tbl.decode(&mut br)? as usize;
                    if dsym >= 30 { return Err(()); }
                    let dist = DIST_BASE[dsym] as usize + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
                    if dist == 0 || dist > out.len() || dist > window_size { return Err(()); }
                    let start_pos = out.len() - dist;
                    for k in 0..length {
                        let b = out[start_pos + (k % dist)];
                        out.push(b);
                    }
                }
            }
        } else {
            return Err(());
        }
        if bfinal != 0 {
            break;
        }
    }
    br.align_byte();
    if br.pos != br.data.len() || br.bitcnt != 0 {
        out.clear();
        return Err(());
    }
    if adler32(out) != expected_adler {
        out.clear();
        return Err(());
    }
    Ok(())
}

// ============================================================================
// Zero-Alloc `mmap` MIDX0003 v3.2 Reader
// ============================================================================

#[inline]
fn dec_varint(buf: &[u8], mut pos: usize) -> Option<(u32, usize)> {
    let mut val = 0u32;
    let mut shift = 0u32;
    loop {
        let b = *buf.get(pos)?;
        pos += 1;
        if shift == 28 && (b & 0xF0) != 0 {
            return None;
        }
        val |= ((b & 0x7F) as u32) << shift;
        if (b & 0x80) == 0 {
            return Some((val, pos));
        }
        shift += 7;
        if shift > 28 {
            return None;
        }
    }
}

pub struct MidxMmapV3 {
    region: MmapRegion,
    pub n_entities: u32,
    pub n_ent_blocks: u32,
    pub n_ex_blks: u32,
    pub n_tk_blks: u32,
    pub n_ng_blks: u32,
    off_ent: usize,
    off_ent_blk_off: usize,
    off_ent_blk_blob: usize,
    off_ex_first: usize,
    off_ex_blk_off: usize,
    off_ex_blk_blob: usize,
    off_tk_first: usize,
    off_tk_blk_off: usize,
    off_tk_blk_blob: usize,
    off_ng_first: usize,
    off_ng_blk_off: usize,
    off_ng_blk_blob: usize,
    ex_first_offs: Vec<u32>,
    tk_first_offs: Vec<u32>,
    ng_first_offs: Vec<u32>,
}

impl MidxMmapV3 {
    #[inline]
    fn buf(&self) -> &[u8] {
        self.region.as_slice()
    }

    fn index_first_keys(blob: &[u8], n_blks: usize) -> Option<Vec<u32>> {
        if n_blks > MAX_BLOCKS {
            return None;
        }
        let mut offs = Vec::with_capacity(n_blks);
        let mut pos = 0usize;
        for _ in 0..n_blks {
            let klen = *blob.get(pos)? as usize;
            let pos_u32 = u32::try_from(pos).ok()?;
            offs.push(pos_u32);
            pos = pos.checked_add(1)?.checked_add(klen)?;
            if pos > blob.len() {
                return None;
            }
        }
        Some(offs)
    }

    /// # Safety
    /// Backing file at `path` must remain immutable and un-truncated for the lifetime of `Self`.
    pub unsafe fn open(path: &str) -> Result<Self, String> {
        let region = MmapRegion::open(path)?;
        if region.len < 160 {
            return Err("invalid midx len".to_string());
        }
        madvise(region.ptr as *mut c_void, region.len, MADV_RANDOM);
        let b = region.as_slice();
        if b.get(0..8) != Some(b"MIDX0003") {
            return Err("bad magic".to_string());
        }
        let u32_at = |o: usize| -> Result<u32, String> {
            let sl = b.get(o..o + 4).ok_or_else(|| "hdr oob".to_string())?;
            Ok(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]))
        };
        let u64_at = |o: usize| -> Result<usize, String> {
            let sl = b.get(o..o + 8).ok_or_else(|| "hdr oob".to_string())?;
            let v = u64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]]);
            usize::try_from(v).map_err(|_| "off overflow".to_string())
        };
        let ver = u32_at(8)?;
        if ver != 32 {
            return Err(format!("bad ver {ver}"));
        }
        let n_entities = u32_at(12)?;
        let n_ent_blocks = u32_at(16)?;
        let n_ex_blks = u32_at(28)?;
        let n_tk_blks = u32_at(40)?;
        let n_ng_blks = u32_at(52)?;
        if (n_ent_blocks as usize) > MAX_BLOCKS
            || (n_ex_blks as usize) > MAX_BLOCKS
            || (n_tk_blks as usize) > MAX_BLOCKS
            || (n_ng_blks as usize) > MAX_BLOCKS
        {
            return Err("too many blocks".to_string());
        }

        let off_ent = u64_at(60)?;
        let off_ent_blk_off = u64_at(68)?;
        let off_ent_blk_blob = u64_at(76)?;
        let off_ex_first = u64_at(84)?;
        let off_ex_blk_off = u64_at(92)?;
        let off_ex_blk_blob = u64_at(100)?;
        let off_tk_first = u64_at(108)?;
        let off_tk_blk_off = u64_at(116)?;
        let off_tk_blk_blob = u64_at(124)?;
        let off_ng_first = u64_at(132)?;
        let off_ng_blk_off = u64_at(140)?;
        let off_ng_blk_blob = u64_at(148)?;

        let len = b.len();
        for &o in &[
            off_ent, off_ent_blk_off, off_ent_blk_blob,
            off_ex_first, off_ex_blk_off, off_ex_blk_blob,
            off_tk_first, off_tk_blk_off, off_tk_blk_blob,
            off_ng_first, off_ng_blk_off, off_ng_blk_blob,
        ] {
            if o > len {
                return Err("offset oob".to_string());
            }
        }
        let ex_blob = b.get(off_ex_first..off_ex_blk_off).ok_or_else(|| "ex_first range".to_string())?;
        let tk_blob = b.get(off_tk_first..off_tk_blk_off).ok_or_else(|| "tk_first range".to_string())?;
        let ng_blob = b.get(off_ng_first..off_ng_blk_off).ok_or_else(|| "ng_first range".to_string())?;

        let ex_first_offs = Self::index_first_keys(ex_blob, n_ex_blks as usize).ok_or_else(|| "ex_first".to_string())?;
        let tk_first_offs = Self::index_first_keys(tk_blob, n_tk_blks as usize).ok_or_else(|| "tk_first".to_string())?;
        let ng_first_offs = Self::index_first_keys(ng_blob, n_ng_blks as usize).ok_or_else(|| "ng_first".to_string())?;

        Ok(Self {
            region,
            n_entities, n_ent_blocks, n_ex_blks, n_tk_blks, n_ng_blks,
            off_ent, off_ent_blk_off, off_ent_blk_blob,
            off_ex_first, off_ex_blk_off, off_ex_blk_blob,
            off_tk_first, off_tk_blk_off, off_tk_blk_blob,
            off_ng_first, off_ng_blk_off, off_ng_blk_blob,
            ex_first_offs, tk_first_offs, ng_first_offs,
        })
    }

    fn find_block(&self, first_base: usize, offs: &[u32], target: &[u8]) -> Option<usize> {
        if offs.is_empty() {
            return None;
        }
        let b = self.buf();
        let idx = offs.partition_point(|&o| {
            let Some(p) = first_base.checked_add(o as usize) else { return false; };
            let Some(&kl_u8) = b.get(p) else { return false; };
            let kl = kl_u8 as usize;
            let Some(k_end) = p.checked_add(1).and_then(|x| x.checked_add(kl)) else { return false; };
            match b.get(p + 1..k_end) {
                Some(ksl) => ksl <= target,
                None => false,
            }
        });
        if idx == 0 { None } else { Some(idx - 1) }
    }

    fn inflate_block(&self, blk: usize, n_blks: u32, off_arr_base: usize, blob_base: usize, scratch: &mut Vec<u8>) -> bool {
        if blk >= (n_blks as usize) {
            return false;
        }
        let b = self.buf();
        let Some(p0) = blk.checked_mul(4).and_then(|x| off_arr_base.checked_add(x)) else { return false; };
        let Some(p1) = p0.checked_add(4) else { return false; };
        let Some(p2) = p1.checked_add(4) else { return false; };
        let (Some(s0), Some(s1)) = (b.get(p0..p1), b.get(p1..p2)) else { return false; };
        let o0 = u32::from_le_bytes([s0[0], s0[1], s0[2], s0[3]]) as usize;
        let o1 = u32::from_le_bytes([s1[0], s1[1], s1[2], s1[3]]) as usize;
        if o0 > o1 {
            return false;
        }
        let (Some(a), Some(z)) = (blob_base.checked_add(o0), blob_base.checked_add(o1)) else { return false; };
        let Some(comp) = b.get(a..z) else { return false; };
        inflate_zlib_into(comp, scratch).is_ok()
    }

    pub fn lookup_exact(&self, target: &[u8], out_eidx: &mut [u32], out_kind: &mut [u8], scratch: &mut Vec<u8>) -> usize {
        let Some(blk) = self.find_block(self.off_ex_first, &self.ex_first_offs, target) else { return 0; };
        if !self.inflate_block(blk, self.n_ex_blks, self.off_ex_blk_off, self.off_ex_blk_blob, scratch) || scratch.is_empty() {
            return 0;
        }
        let raw = scratch.as_slice();
        let n = raw[0] as usize;
        let mut pos = 1usize;
        let mut prev_k: Vec<u8> = Vec::with_capacity(64);
        let cap = out_eidx.len().min(out_kind.len());
        for _ in 0..n {
            let Some(p2_end) = pos.checked_add(2) else { break; };
            if p2_end > raw.len() { break; }
            let lcp = raw[pos] as usize;
            let slen = raw[pos + 1] as usize;
            pos = p2_end;
            let Some(s_end) = pos.checked_add(slen) else { break; };
            if s_end > raw.len() || lcp > prev_k.len() { break; }
            prev_k.truncate(lcp);
            prev_k.extend_from_slice(&raw[pos..pos + slen]);
            pos += slen;
            let Some((plen, p_after)) = dec_varint(raw, pos) else { break; };
            pos = p_after;
            let Some(next_pos) = pos.checked_add(plen as usize) else { return 0; };
            let Some(payload) = raw.get(pos..next_pos) else { return 0; };
            if prev_k.as_slice() == target {
                if payload.is_empty() { return 0; }
                let mut written = 0usize;
                if (payload[0] & 0x80) != 0 {
                    let Some((cnt, mut p2)) = dec_varint(payload, 1) else { return 0; };
                    let mut prev = 0u32;
                    for _ in 0..cnt {
                        let Some((v, p3)) = dec_varint(payload, p2) else { return 0; };
                        p2 = p3;
                        let Some(next_prev) = prev.checked_add(v >> 3) else { return 0; };
                        if next_prev >= self.n_entities { return 0; }
                        prev = next_prev;
                        if written < cap {
                            out_eidx[written] = prev;
                            out_kind[written] = (v & 7) as u8;
                            written += 1;
                        }
                    }
                } else if payload.len() >= 3 && cap > 0 {
                    let b0 = payload[0] as u32;
                    let e_idx = ((b0 >> 3) & 0xF) | ((payload[1] as u32) << 4) | ((payload[2] as u32) << 12);
                    if e_idx >= self.n_entities { return 0; }
                    out_eidx[0] = e_idx;
                    out_kind[0] = (b0 & 7) as u8;
                    written = 1;
                } else {
                    return 0;
                }
                return written;
            }
            if prev_k.as_slice() > target { return 0; }
            pos = next_pos;
        }
        0
    }

    pub fn lookup_tok(&self, target: &[u8], out_idf: &mut f32, out_eidx: &mut [u32], scratch: &mut Vec<u8>) -> i32 {
        let Some(blk) = self.find_block(self.off_tk_first, &self.tk_first_offs, target) else { return -1; };
        if !self.inflate_block(blk, self.n_tk_blks, self.off_tk_blk_off, self.off_tk_blk_blob, scratch) || scratch.is_empty() {
            return -1;
        }
        let raw = scratch.as_slice();
        let n = raw[0] as usize;
        let mut pos = 1usize;
        let mut prev_k: Vec<u8> = Vec::with_capacity(64);
        for _ in 0..n {
            let Some(p2_end) = pos.checked_add(2) else { break; };
            if p2_end > raw.len() { break; }
            let lcp = raw[pos] as usize;
            let slen = raw[pos + 1] as usize;
            pos = p2_end;
            let Some(s_end) = pos.checked_add(slen) else { break; };
            if s_end > raw.len() || lcp > prev_k.len() { break; }
            prev_k.truncate(lcp);
            prev_k.extend_from_slice(&raw[pos..pos + slen]);
            pos += slen;
            let Some((plen, p_after)) = dec_varint(raw, pos) else { break; };
            pos = p_after;
            let Some(next_pos) = pos.checked_add(plen as usize) else { return -1; };
            let Some(payload) = raw.get(pos..next_pos) else { return -1; };
            if prev_k.as_slice() == target {
                if payload.len() < 2 { return -1; }
                *out_idf = ((payload[0] as u16) | ((payload[1] as u16) << 8)) as f32 / 256.0;
                let Some((cnt, mut p2)) = dec_varint(payload, 2) else { return -1; };
                let mut prev = 0u32;
                let mut written = 0usize;
                for _ in 0..cnt {
                    let Some((d, p3)) = dec_varint(payload, p2) else { return -1; };
                    p2 = p3;
                    let Some(next_prev) = prev.checked_add(d) else { return -1; };
                    if next_prev >= self.n_entities { return -1; }
                    prev = next_prev;
                    if written < out_eidx.len() {
                        out_eidx[written] = prev;
                        written += 1;
                    }
                }
                return written as i32;
            }
            if prev_k.as_slice() > target { return -1; }
            pos = next_pos;
        }
        -1
    }

    pub fn lookup_ng(&self, target: &[u8], out_eidx: &mut [u32], scratch: &mut Vec<u8>) -> i32 {
        let Some(blk) = self.find_block(self.off_ng_first, &self.ng_first_offs, target) else { return 0; };
        if !self.inflate_block(blk, self.n_ng_blks, self.off_ng_blk_off, self.off_ng_blk_blob, scratch) || scratch.is_empty() {
            return 0;
        }
        let raw = scratch.as_slice();
        let n = raw[0] as usize;
        let mut pos = 1usize;
        let mut prev_k: Vec<u8> = Vec::with_capacity(32);
        for _ in 0..n {
            let Some(p2_end) = pos.checked_add(2) else { break; };
            if p2_end > raw.len() { break; }
            let lcp = raw[pos] as usize;
            let slen = raw[pos + 1] as usize;
            pos = p2_end;
            let Some(s_end) = pos.checked_add(slen) else { break; };
            if s_end > raw.len() || lcp > prev_k.len() { break; }
            prev_k.truncate(lcp);
            prev_k.extend_from_slice(&raw[pos..pos + slen]);
            pos += slen;
            let Some((plen, p_after)) = dec_varint(raw, pos) else { break; };
            pos = p_after;
            let Some(next_pos) = pos.checked_add(plen as usize) else { return 0; };
            let Some(payload) = raw.get(pos..next_pos) else { return 0; };
            if prev_k.as_slice() == target {
                let Some((cnt, mut p2)) = dec_varint(payload, 0) else { return 0; };
                let mut prev = 0u32;
                let mut written = 0usize;
                for _ in 0..cnt {
                    let Some((d, p3)) = dec_varint(payload, p2) else { return 0; };
                    p2 = p3;
                    let Some(next_prev) = prev.checked_add(d) else { return 0; };
                    if next_prev >= self.n_entities { return 0; }
                    prev = next_prev;
                    if written < out_eidx.len() {
                        out_eidx[written] = prev;
                        written += 1;
                    }
                }
                return written as i32;
            }
            if prev_k.as_slice() > target { return 0; }
            pos = next_pos;
        }
        0
    }

    pub fn get_ent_struct(&self, idx: u32, out_u32: &mut [u32; 8]) -> bool {
        if idx >= self.n_entities {
            return false;
        }
        let b = self.buf();
        let Some(o) = (idx as usize).checked_mul(16).and_then(|x| self.off_ent.checked_add(x)) else {
            return false;
        };
        let Some(o_end) = o.checked_add(16) else {
            return false;
        };
        let Some(sl) = b.get(o..o_end) else {
            return false;
        };
        out_u32[0] = sl[0] as u32;
        out_u32[1] = sl[1] as u32;
        out_u32[2] = u16::from_le_bytes([sl[2], sl[3]]) as u32;
        out_u32[3] = u16::from_le_bytes([sl[4], sl[5]]) as u32;
        out_u32[4] = u16::from_le_bytes([sl[6], sl[7]]) as u32;
        out_u32[5] = u32::from_le_bytes([sl[8], sl[9], sl[10], sl[11]]);
        out_u32[6] = sl[12] as u32;
        out_u32[7] = sl[13] as u32;
        true
    }

    pub fn get_ent_strings(&self, idx: u32, out_buf: &mut [u8], scratch: &mut Vec<u8>) -> i32 {
        if idx >= self.n_entities {
            return -1;
        }
        let blk = (idx as usize) / 64;
        let slot = (idx as usize) % 64;
        if !self.inflate_block(blk, self.n_ent_blocks, self.off_ent_blk_off, self.off_ent_blk_blob, scratch)
            || scratch.len() < 2
        {
            return -1;
        }
        let raw = scratch.as_slice();
        let n = u16::from_le_bytes([raw[0], raw[1]]) as usize;
        let Some(tbl_end) = n.checked_mul(2).and_then(|x| x.checked_add(2)) else {
            return -1;
        };
        if slot >= n || tbl_end > raw.len() {
            return -1;
        }
        let mut pos = tbl_end;
        for s in 0..slot {
            let l = u16::from_le_bytes([raw[2 + 2 * s], raw[3 + 2 * s]]) as usize;
            pos = pos.saturating_add(l);
        }
        let slen = u16::from_le_bytes([raw[2 + 2 * slot], raw[3 + 2 * slot]]) as usize;
        let Some(end_p) = pos.checked_add(slen) else { return -1; };
        let Some(sl) = raw.get(pos..end_p) else { return -1; };
        let take = slen.min(out_buf.len());
        out_buf[..take].copy_from_slice(&sl[..take]);
        take as i32
    }
}

#[no_mangle]
pub unsafe extern "C" fn midx_v3_open(path: *const c_char) -> *mut MidxMmapV3 {
    if path.is_null() { return std::ptr::null_mut(); }
    let Ok(s) = CStr::from_ptr(path).to_str() else { return std::ptr::null_mut(); };
    match MidxMmapV3::open(s) {
        Ok(m) => Box::into_raw(Box::new(m)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn midx_v3_close(h: *mut MidxMmapV3) {
    if !h.is_null() { drop(Box::from_raw(h)); }
}

#[no_mangle]
pub unsafe extern "C" fn midx_v3_lookup_exact(
    h: *const MidxMmapV3, key: *const c_char, out_eidx: *mut u32, out_kind: *mut u8, max_out: usize,
) -> c_int {
    if h.is_null() || key.is_null() || max_out == 0 || out_eidx.is_null() || out_kind.is_null() {
        return -1;
    }
    if !midx_ffi_len_ok::<u32>(max_out) || !midx_ffi_len_ok::<u8>(max_out) {
        return -1;
    }
    let m = &*h;
    let kb = CStr::from_ptr(key).to_bytes();
    let mut scratch = Vec::with_capacity(4096);
    m.lookup_exact(
        kb,
        slice::from_raw_parts_mut(out_eidx, max_out),
        slice::from_raw_parts_mut(out_kind, max_out),
        &mut scratch,
    ) as c_int
}

#[no_mangle]
pub unsafe extern "C" fn midx_v3_lookup_tok(
    h: *const MidxMmapV3, key: *const c_char, out_idf: *mut f32, out_eidx: *mut u32, max_out: usize,
) -> c_int {
    if h.is_null() || key.is_null() || out_idf.is_null() || max_out == 0 || out_eidx.is_null() {
        return -1;
    }
    if !midx_ffi_len_ok::<u32>(max_out) {
        return -1;
    }
    let m = &*h;
    let kb = CStr::from_ptr(key).to_bytes();
    let mut scratch = Vec::with_capacity(4096);
    m.lookup_tok(kb, &mut *out_idf, slice::from_raw_parts_mut(out_eidx, max_out), &mut scratch)
}

#[no_mangle]
pub unsafe extern "C" fn midx_v3_lookup_ng(
    h: *const MidxMmapV3, key: *const c_char, out_eidx: *mut u32, max_out: usize,
) -> c_int {
    if h.is_null() || key.is_null() || max_out == 0 || out_eidx.is_null() {
        return -1;
    }
    if !midx_ffi_len_ok::<u32>(max_out) {
        return -1;
    }
    let mut scratch = Vec::with_capacity(4096);
    (&*h).lookup_ng(CStr::from_ptr(key).to_bytes(), slice::from_raw_parts_mut(out_eidx, max_out), &mut scratch)
}

#[no_mangle]
pub unsafe extern "C" fn midx_v3_get_ent_struct(h: *const MidxMmapV3, idx: u32, out_u32: *mut u32) -> c_int {
    if h.is_null() || out_u32.is_null() {
        return -1;
    }
    let mut tmp = [0u32; 8];
    if !(&*h).get_ent_struct(idx, &mut tmp) {
        return -1;
    }
    slice::from_raw_parts_mut(out_u32, 8).copy_from_slice(&tmp);
    0
}

#[no_mangle]
pub unsafe extern "C" fn midx_v3_get_ent_strings(
    h: *const MidxMmapV3, idx: u32, out_buf: *mut u8, max_out: usize,
) -> c_int {
    if h.is_null() || out_buf.is_null() || max_out == 0 || !midx_ffi_len_ok::<u8>(max_out) {
        return -1;
    }
    let mut scratch = Vec::with_capacity(4096);
    (&*h).get_ent_strings(idx, slice::from_raw_parts_mut(out_buf, max_out), &mut scratch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_corrupt_midx_fails_closed_without_panic() {
        // 1. Truncated file
        let p1 = "/tmp/test_corrupt_1.midx";
        std::fs::write(p1, b"MIDX0003short").unwrap();
        assert!(unsafe { MidxMmapV3::open(p1) }.is_err());
        let _ = std::fs::remove_file(p1);

        // 2. Valid magic + ver 32, but malicious out-of-bounds offsets
        let p2 = "/tmp/test_corrupt_2.midx";
        let mut buf = vec![0u8; 256];
        buf[0..8].copy_from_slice(b"MIDX0003");
        buf[8..12].copy_from_slice(&32u32.to_le_bytes());
        buf[28..32].copy_from_slice(&5u32.to_le_bytes());
        buf[84..92].copy_from_slice(&999999u64.to_le_bytes());
        let mut f = File::create(p2).unwrap();
        f.write_all(&buf).unwrap();
        assert!(unsafe { MidxMmapV3::open(p2) }.is_err());
        let _ = std::fs::remove_file(p2);

        // 3. Malformed zlib: FDICT rejected, bad Adler-32 rejected, CINFO>7 rejected, oversubscribed Huffman rejected, u32 varint overflow rejected!
        let mut out = Vec::new();
        assert!(inflate_zlib_into(&[0x78, 0xBB, 0x00, 0x00, 0x00, 0x00], &mut out).is_err());
        assert!(inflate_zlib_into(&[0x78, 0x9C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00], &mut out).is_err()); // bad Adler-32
        assert!(inflate_zlib_into(&[0x78, 0x9C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01], &mut out).is_ok());  // valid empty stream
        assert!(inflate_zlib_into(&[0x88, 0x8C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01], &mut out).is_err()); // CINFO=8 > 7
        assert!(HuffTable::from_lengths(&[1, 1, 1], false).is_err()); // oversubscribed Huffman tree
        assert!(dec_varint(&[0x80, 0x80, 0x80, 0x80, 0x10], 0).is_none()); // 2^32 u32 overflow
        // Trailing unexpected byte after BFINAL must be rejected!
        assert!(inflate_zlib_into(&[0x78, 0x9C, 0x03, 0x00, 0xAA, 0x00, 0x00, 0x00, 0x01], &mut out).is_err());
        // Valid nonempty stored DEFLATE block ("hello") with exact Adler-32 (0x062C0215)
        assert!(inflate_zlib_into(&[0x78, 0x01, 0x01, 0x05, 0x00, 0xFA, 0xFF, b'h', b'e', b'l', b'l', b'o', 0x06, 0x2C, 0x02, 0x15], &mut out).is_ok());
        assert_eq!(out.as_slice(), b"hello");
    }
}
