"""Zero-dependency Python ctypes bridge for `libarmiger_core_rs.so` (Armiger Foundry Gen-4)."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _default_lib_path() -> Path:
    env_p = os.environ.get("ARMIGER_CORE_RS_LIB", "").strip()
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    here = Path(__file__).resolve().parents[1]
    self_dir = Path(__file__).resolve().parent
    for name in ("libarmiger_core_rs.so", "libarmiger_core_rs.dylib"):
        for cand in (
            Path("/usr/local/lib") / name,
            Path("/app") / name,
            self_dir / name,
            here / "rust" / "armiger_core_rs" / "target" / "release" / name,
            here / "foundry" / name,
        ):
            if cand.is_file():
                return cand
    raise FileNotFoundError("Compiled libarmiger_core_rs shared library not found")


class ArmigerRustCore:
    """Single-pass Rust UTF-8 featurizer + pruned INT8 Potion-128M + Cert-2 P(x) engine."""

    def __init__(self, pidx_path: str | Path, lib_path: str | Path | None = None) -> None:
        lp = Path(lib_path) if lib_path else _default_lib_path()
        self._lib = ctypes.CDLL(str(lp))

        self._lib.armiger_pidx_open.argtypes = [ctypes.c_char_p]
        self._lib.armiger_pidx_open.restype = ctypes.c_void_p

        self._lib.armiger_pidx_close.argtypes = [ctypes.c_void_p]
        self._lib.armiger_pidx_close.restype = None

        self._lib.armiger_pidx_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self._lib.armiger_pidx_info.restype = ctypes.c_int

        self._lib.armiger_featurize_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self._lib.armiger_featurize_batch.restype = ctypes.c_int

        self._lib.armiger_char_ngram_dot.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_uint32,
        ]
        self._lib.armiger_char_ngram_dot.restype = ctypes.c_float

        self._lib.armiger_pidx_tokenize_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_uint32),
        ]
        self._lib.armiger_pidx_tokenize_batch.restype = ctypes.c_int

        self._lib.armiger_pidx_dequant_seq.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float),
        ]
        self._lib.armiger_pidx_dequant_seq.restype = ctypes.c_int

        self._lib.armiger_pidx_export_table_fp32.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
        ]
        self._lib.armiger_pidx_export_table_fp32.restype = ctypes.c_int

        self._has_slex = hasattr(self._lib, "armiger_sparse_lex_batch")
        if self._has_slex:
            self._lib.armiger_sparse_lex_batch.argtypes = [
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_int8),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
            ]
            self._lib.armiger_sparse_lex_batch.restype = ctypes.c_int

            self._lib.armiger_sparse_lex_extract_csr.argtypes = [
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.c_uint32,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_float),
            ]
            self._lib.armiger_sparse_lex_extract_csr.restype = ctypes.c_int64

        self._handle = self._lib.armiger_pidx_open(str(pidx_path).encode("utf-8"))
        if not self._handle:
            raise RuntimeError(f"Failed to open PIDX file: {pidx_path}")

        v = ctypes.c_uint32(0)
        d = ctypes.c_uint32(0)
        self._lib.armiger_pidx_info(self._handle, ctypes.byref(v), ctypes.byref(d))
        self.vocab_size = int(v.value)
        self.dim = int(d.value)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.armiger_pidx_close(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def _serialize_files(files: Any) -> bytes:
        if not files:
            return b""
        parts: list[str] = []
        for f in files:
            if isinstance(f, dict):
                p = str(f.get("path") or f.get("p") or f.get("name") or "")
                s = int(f.get("size") or f.get("s") or f.get("length") or 0)
            elif isinstance(f, (list, tuple)) and len(f) >= 2:
                p = str(f[0] or "")
                s = int(f[1] or 0)
            else:
                p = str(f or "")
                s = 0
            if "\n" in p:
                p = p.replace("\n", " ")
            if "\t" in p:
                p = p.replace("\t", " ")
            parts.append(f"{p}\t{s}")
        return "\n".join(parts).encode("utf-8", errors="ignore")

    def featurize_batch(self, rows: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
        """Extract all core + P(x) Potion & structural tensors for a batch in ONE Rust C-ABI call."""
        n = len(rows)
        pot_core = np.empty((n, self.dim), dtype=np.float32)
        pot_px = np.empty((n, self.dim), dtype=np.float32)
        core_feats = np.empty((n, 64), dtype=np.float32)
        audio_px_feats = np.empty((n, 16), dtype=np.float32)
        video_cap = np.empty((n,), dtype=np.uint8)
        if n == 0:
            return {
                "potion_core": pot_core,
                "potion_px": pot_px,
                "core_feats": core_feats,
                "audio_px_feats": audio_px_feats,
                "video_capable": video_cap,
            }

        names_b = [str(r.get("name") or r.get("title") or "").encode("utf-8", errors="ignore") for r in rows]
        files_b = [self._serialize_files(r.get("files") or []) for r in rows]
        sizes_arr = np.asarray([max(0, int(r.get("size") or 0)) for r in rows], dtype=np.uint64)

        names_c = (ctypes.c_char_p * n)(*names_b)
        files_c = (ctypes.c_char_p * n)(*files_b)

        rc = self._lib.armiger_featurize_batch(
            self._handle,
            n,
            names_c,
            sizes_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            files_c,
            pot_core.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pot_px.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            core_feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            audio_px_feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            video_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError(f"armiger_featurize_batch failed rc={rc}")
        return {
            "potion_core": pot_core,
            "potion_px": pot_px,
            "core_feats": core_feats,
            "audio_px_feats": audio_px_feats,
            "video_capable": video_cap,
        }

    def char_ngram_dot(self, text: str, weights: np.ndarray, seed: int = 0xA5A5A5A5) -> float:
        w = np.ascontiguousarray(weights, dtype=np.float32)
        return float(
            self._lib.armiger_char_ngram_dot(
                text.encode("utf-8", errors="ignore"),
                w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                w.size,
                int(seed) & 0xFFFFFFFF,
            )
        )

    def tokenize_batch(self, texts: Sequence[str], max_toks: int = 48) -> np.ndarray:
        n = len(texts)
        out = np.zeros((n, max_toks), dtype=np.uint32)
        if n == 0:
            return out
        enc = [str(t or "").encode("utf-8", errors="ignore") for t in texts]
        ptrs = (ctypes.c_char_p * n)(*enc)
        rc = self._lib.armiger_pidx_tokenize_batch(
            self._handle, n, max_toks, ptrs, out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        )
        if rc != 0:
            raise RuntimeError(f"armiger_pidx_tokenize_batch failed rc={rc}")
        return out

    def dequant_seq(self, tok_ids: np.ndarray) -> np.ndarray:
        ids = np.ascontiguousarray(tok_ids, dtype=np.uint32)
        n, seq_len = ids.shape
        out = np.empty((n, seq_len, self.dim), dtype=np.float32)
        rc = self._lib.armiger_pidx_dequant_seq(
            self._handle, n, seq_len,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"armiger_pidx_dequant_seq failed rc={rc}")
        return out

    def export_embedding_table_fp32(self) -> np.ndarray:
        tbl = np.empty((self.vocab_size + 1, self.dim), dtype=np.float32)
        rc = self._lib.armiger_pidx_export_table_fp32(
            self._handle, tbl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), tbl.size
        )
        if rc != 0:
            raise RuntimeError(f"armiger_pidx_export_table_fp32 failed rc={rc}")
        return tbl

    def sparse_lex_batch(
        self,
        rows: Sequence[dict[str, Any]],
        weights_i8: np.ndarray,
        scales_f32: np.ndarray,
        bias_f32: np.ndarray,
        *,
        px_mode: int = 0,
    ) -> np.ndarray:
        """Score a batch against a `(n_bins, n_cols)` INT8 sparse lexical matrix in native Rust."""
        if not self._has_slex:
            raise RuntimeError("Loaded libarmiger_core_rs does not export armiger_sparse_lex_batch")
        n = len(rows)
        w = np.require(weights_i8, dtype=np.int8, requirements=("C", "A"))
        sc = np.require(scales_f32, dtype=np.float32, requirements=("C", "A"))
        b = np.require(bias_f32, dtype=np.float32, requirements=("C", "A"))
        if w.ndim != 2 or sc.ndim != 1 or b.ndim != 1:
            raise ValueError(f"sparse_lex_batch shape mismatch: w={w.shape}, sc={sc.shape}, b={b.shape}")
        n_bins, n_cols = int(w.shape[0]), int(w.shape[1])
        if n_bins == 0 or (n_bins & (n_bins - 1)) != 0 or not (1 <= n_cols <= 64):
            raise ValueError(f"sparse_lex_batch invalid dimensions: n_bins={n_bins}, n_cols={n_cols}")
        if sc.shape[0] != n_cols or b.shape[0] != n_cols:
            raise ValueError(f"sparse_lex_batch scales/bias length mismatch: sc={sc.shape[0]}, b={b.shape[0]}, n_cols={n_cols}")
        out = np.empty((n, n_cols), dtype=np.float32)
        if n == 0:
            return out
        names_b = [str(r.get("name") or r.get("title") or "").encode("utf-8", errors="ignore") for r in rows]
        files_b = [self._serialize_files(r.get("files") or []) for r in rows]
        sizes_arr = np.asarray([max(0, int(r.get("size") or 0)) for r in rows], dtype=np.uint64)
        names_c = (ctypes.c_char_p * n)(*names_b)
        files_c = (ctypes.c_char_p * n)(*files_b)
        rc = self._lib.armiger_sparse_lex_batch(
            n,
            names_c,
            sizes_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            files_c,
            int(px_mode),
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_bins,
            n_cols,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"armiger_sparse_lex_batch failed with rc={rc}")
        return out

    def sparse_lex_extract_csr(
        self,
        rows: Sequence[dict[str, Any]],
        *,
        n_bins: int = 131072,
        px_mode: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract exact L2-normalized `(indptr, indices, values)` CSR arrays using Rust."""
        if not self._has_slex:
            raise RuntimeError("Loaded libarmiger_core_rs does not export armiger_sparse_lex_extract_csr")
        n = len(rows)
        if n == 0:
            return np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
        names_b = [str(r.get("name") or r.get("title") or "").encode("utf-8", errors="ignore") for r in rows]
        files_b = [self._serialize_files(r.get("files") or []) for r in rows]
        sizes_arr = np.asarray([max(0, int(r.get("size") or 0)) for r in rows], dtype=np.uint64)
        names_c = (ctypes.c_char_p * n)(*names_b)
        files_c = (ctypes.c_char_p * n)(*files_b)
        cap = max(n * 260, 4096)
        indptr = np.empty(n + 1, dtype=np.uint64)
        indices = np.empty(cap, dtype=np.uint32)
        values = np.empty(cap, dtype=np.float32)
        nnz = int(self._lib.armiger_sparse_lex_extract_csr(
            n, names_c, sizes_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            files_c, int(px_mode), int(n_bins), cap,
            indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ))
        if nnz < 0:
            raise RuntimeError(f"armiger_sparse_lex_extract_csr failed rc={nnz}")
        if nnz > cap:
            indices = np.empty(nnz, dtype=np.uint32)
            values = np.empty(nnz, dtype=np.float32)
            nnz2 = int(self._lib.armiger_sparse_lex_extract_csr(
                n, names_c, sizes_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                files_c, int(px_mode), int(n_bins), nnz,
                indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ))
            if nnz2 != nnz:
                raise RuntimeError(f"CSR retry mismatch: {nnz2} != {nnz}")
        return indptr.astype(np.int64), indices[:nnz].astype(np.int32), values[:nnz]
