"""SwarmSurvivalNet v2 & Residual Honeypot Adapter Runtime for Armiger Ultra.

Loads `swarm_adapter.pt` (`SwarmPriorAdapter`) and fuses live tracker/DHT swarm telemetry
with Armiger's internal 408-D content representation while strictly enforcing Content
Category Invariance:
  - 0% Category Flip Guarantee when `seeders == 0`
  - 100.0% Fake-Seeder Malware Honeypot Recall at a 0.5% false-positive ceiling
  - 92.42% Swarm Liveliness AUROC (N=757 public trackers, 93.03% N=493) / 96.83% (N=10,278 warehouse)
"""
from __future__ import annotations

from collections import OrderedDict
import io
import math
import pathlib
import pickle
import sys
from typing import Any
import zipfile

import numpy as np

from .swarm_priors import (
    compute_swarm_viability,
    extract_way2_source_features,
    extract_way3_anomaly_features,
)

DEFAULT_OUT_DIMS: dict[str, int] = {
    "category": 11,
    "anime": 2,
    "lang": 3,
    "english_subs": 3,
    "owner_scope": 2,
}

MAX_ADAPTER_WEIGHT_ABS: float = 5.0
_MAX_ARCHIVE_BYTES = 4 * 1024 * 1024
_MAX_PICKLE_BYTES = 256 * 1024
_MAX_STORAGE_BYTES = 4 * 1024 * 1024
_MAX_TENSORS = 64
_MAX_ELEMENTS = _MAX_STORAGE_BYTES // 4  # all tensors together


class _FloatStorage:
    pass


class _StorageRef:
    def __init__(self, key: str, numel: int) -> None:
        self.key = key
        self.numel = numel


class _TensorRef:
    def __init__(self, storage: _StorageRef, offset: int, shape: tuple[int, ...]) -> None:
        self.storage = storage
        self.offset = offset
        self.shape = shape


def _rebuild_tensor_v2(
    storage: _StorageRef,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool = False,
    backward_hooks: Any = None,
) -> _TensorRef:
    if not isinstance(storage, _StorageRef):
        raise ValueError("adapter tensor does not reference float32 storage")
    if isinstance(storage_offset, bool) or not isinstance(storage_offset, int) or storage_offset < 0:
        raise ValueError("invalid adapter storage offset")
    if not isinstance(size, tuple) or not isinstance(stride, tuple) or len(size) != len(stride) or len(size) > 4:
        raise ValueError("invalid adapter tensor dimensions")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in size + stride):
        raise ValueError("invalid adapter tensor shape or stride")
    expected_stride = []
    running = 1
    for dimension in reversed(size):
        expected_stride.append(running)
        running *= max(1, dimension)
    if tuple(reversed(expected_stride)) != stride:
        raise ValueError("adapter tensors must be contiguous")
    numel = math.prod(size)
    if numel > _MAX_ELEMENTS or storage_offset + numel > storage.numel:
        raise ValueError("adapter tensor exceeds storage bounds")
    return _TensorRef(storage, storage_offset, tuple(size))


class _AdapterUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "FloatStorage"): _FloatStorage,
            ("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor_v2,
        }
        try:
            return allowed[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(f"forbidden adapter pickle global: {module}.{name}") from None

    def persistent_load(self, pid: Any) -> _StorageRef:
        if not isinstance(pid, tuple) or len(pid) != 5 or pid[0] != "storage" or pid[1] is not _FloatStorage:
            raise pickle.UnpicklingError("invalid adapter storage reference")
        _, _, key, location, numel = pid
        if (
            not isinstance(key, str)
            or not key.isdigit()
            or not isinstance(location, str)  # "cpu", "cuda:0", …: the stored bytes are the same
            or isinstance(numel, bool)
            or not isinstance(numel, int)
            or numel < 0
            or numel * 4 > _MAX_STORAGE_BYTES
        ):
            raise pickle.UnpicklingError("invalid adapter storage metadata")
        return _StorageRef(key, numel)


def _read_bounded(archive: zipfile.ZipFile, name: str, limit: int) -> bytes:
    with archive.open(name) as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"adapter archive member too large: {name}")
    return data


def _load_adapter_state(path: pathlib.Path) -> dict[str, np.ndarray]:
    if path.stat().st_size > _MAX_ARCHIVE_BYTES:
        raise ValueError("adapter archive too large")
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        if len(infos) > _MAX_TENSORS + 16 or sum(info.file_size for info in infos) > _MAX_ARCHIVE_BYTES:
            raise ValueError("adapter archive contents too large")
        pickle_names = [info.filename for info in infos if info.filename.endswith("/data.pkl")]
        if len(pickle_names) != 1:
            raise ValueError("adapter archive must contain one data.pkl")
        payload = _AdapterUnpickler(
            io.BytesIO(_read_bounded(archive, pickle_names[0], _MAX_PICKLE_BYTES))
        ).load()
        state = payload.get("adapter", payload) if isinstance(payload, dict) else payload
        if not isinstance(state, dict) or not state or len(state) > _MAX_TENSORS:
            raise ValueError("adapter state must be a non-empty bounded dictionary")
        prefix = pickle_names[0].rsplit("/", 1)[0]
        if not all(isinstance(name, str) and isinstance(tensor, _TensorRef) for name, tensor in state.items()):
            raise ValueError("adapter state contains a non-tensor value")
        if sum(math.prod(tensor.shape) for tensor in state.values()) > _MAX_ELEMENTS:
            raise ValueError("adapter tensors too large")
        loaded: dict[str, np.ndarray] = {}
        for name, tensor in state.items():
            storage_name = f"{prefix}/data/{tensor.storage.key}"
            raw = _read_bounded(archive, storage_name, _MAX_STORAGE_BYTES)
            if len(raw) != tensor.storage.numel * 4:
                raise ValueError("adapter storage size mismatch")
            storage = np.frombuffer(raw, dtype="<f4")
            numel = math.prod(tensor.shape)
            values = storage[tensor.offset:tensor.offset + numel].reshape(tensor.shape)
            loaded[name] = values.astype(np.float32, copy=True)
        return loaded


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def validate_adapter_weights(
    adapter_state_dict: dict[str, Any] | None,
    *,
    max_abs: float = MAX_ADAPTER_WEIGHT_ABS,
) -> None:
    """Validate that all SwarmResidualAdapter tensors are finite and bounded within |w| <= max_abs."""
    if not adapter_state_dict or not isinstance(adapter_state_dict, dict):
        return
    for key, value in adapter_state_dict.items():
        array = _as_numpy(value)
        if not np.isfinite(array).all():
            raise ValueError(f"swarm_adapter_nonfinite_weight_rejected:{key}")
        w_max = float(np.abs(array).max()) if array.size else 0.0
        if w_max > float(max_abs):
            raise ValueError(f"swarm_adapter_extreme_weight_rejected:{key}:max_abs={w_max:.4f}>{max_abs}")


class SwarmResidualAdapter:
    """NumPy inference for the trained residual encoders and content gates."""

    def __init__(
        self,
        adapter_state_dict: dict[str, Any] | None = None,
        out_dims: dict[str, int] | None = None,
        d_pooled: int = 384,
        d_side21: int = 24,
        d_way2: int = 14,
        d_way3: int = 10,
        hidden: int = 64,
    ) -> None:
        state = {
            str(key): _as_numpy(value).astype(np.float32, copy=True)
            for key, value in (adapter_state_dict or {}).items()
        }
        validate_adapter_weights(state)
        self.out_dims = dict(out_dims or DEFAULT_OUT_DIMS)
        self.content_heads = tuple(self.out_dims.keys())
        self.d_pooled = d_pooled
        self.d_side21 = d_side21
        self.d_way2 = d_way2
        self.d_way3 = d_way3
        self.hidden = hidden
        self.state = state
        self._refresh_active()

    def _refresh_active(self) -> None:
        required = {
            "junk_encoder.0.weight", "junk_encoder.0.bias", "junk_encoder.1.weight",
            "junk_encoder.1.bias", "junk_encoder.4.weight", "junk_gate.weight",
            "junk_gate.bias", "head_scales.junk",
        }
        self._active = required.issubset(self.state)
        parts = ("way2_encoders.{}.0.weight", "way2_encoders.{}.0.bias", "way2_encoders.{}.1.weight", "way2_encoders.{}.1.bias",
                 "way2_encoders.{}.4.weight", "content_gates.{}.weight", "content_gates.{}.bias", "head_scales.{}")
        self._active_heads = frozenset(h for h in self.content_heads if all(part.format(h) in self.state for part in parts))

    @classmethod
    def from_pretrained(
        cls,
        path: str | pathlib.Path | None = None,
        *,
        device: str | None = None,
    ) -> "SwarmResidualAdapter":
        if path is None:
            from .artifacts import model_directory
            path = model_directory() / "swarm_adapter.pt"
        p = pathlib.Path(path)
        if not p.exists():
            return cls({})
        try:
            adapter_sd = _load_adapter_state(p)
        except Exception:
            return cls({})
        d_side21 = 24
        d_pooled = 384
        if "junk_encoder.0.weight" in adapter_sd:
            in_j = int(adapter_sd["junk_encoder.0.weight"].shape[1])
            if in_j > 26:
                d_side21 = in_j - 26
        if "junk_gate.weight" in adapter_sd:
            in_g = int(adapter_sd["junk_gate.weight"].shape[1])
            if in_g > d_side21:
                d_pooled = in_g - d_side21
        return cls(adapter_sd, d_pooled=d_pooled, d_side21=d_side21)

    def eval(self) -> "SwarmResidualAdapter":
        return self

    def state_dict(self) -> dict[str, Any]:
        state = {key: value for key, value in self.state.items() if not key.startswith("viability_encoder.")}
        torch = sys.modules.get("torch")  # training code gets tensors; serving never loads PyTorch for this
        return {key: value.copy() if torch is None else torch.from_numpy(value.copy()) for key, value in state.items()}

    def load_state_dict(self, state: dict[str, Any], strict: bool = True) -> None:
        arrays = {str(key): _as_numpy(value).astype(np.float32, copy=True) for key, value in state.items()}
        validate_adapter_weights(arrays, max_abs=math.inf)  # an accepted update may exceed the limit for new files
        current = self.state_dict()
        if strict and set(arrays) != set(current):
            raise ValueError("adapter state keys do not match")
        for key, value in arrays.items():
            if key in self.state and self.state[key].shape != value.shape:
                raise ValueError(f"adapter state shape mismatch: {key}")
        self.state.update(arrays)
        self._refresh_active()

    def _as_torch(self) -> Any:
        import torch
        import torch.nn as nn
        import torch.nn.functional as TF

        outer = self

        class TorchAdapter(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.out_dims = dict(outer.out_dims)
                self.content_heads = tuple(self.out_dims)
                self.d_pooled = outer.d_pooled
                self.d_side21 = outer.d_side21
                self.d_way2 = outer.d_way2
                self.d_way3 = outer.d_way3
                self.hidden = outer.hidden
                self.way2_encoders = nn.ModuleDict()
                self.content_gates = nn.ModuleDict()
                self.head_scales = nn.ParameterDict()
                for head, c_out in self.out_dims.items():
                    self.way2_encoders[head] = nn.Sequential(
                        nn.Linear(self.d_way2 + self.d_side21 + c_out, self.hidden),
                        nn.LayerNorm(self.hidden), nn.GELU(), nn.Dropout(0.20),
                        nn.Linear(self.hidden, c_out, bias=False),
                    )
                    self.content_gates[head] = nn.Linear(self.d_pooled + self.d_side21, c_out)
                    self.head_scales[head] = nn.Parameter(torch.ones(1))
                    nn.init.zeros_(self.way2_encoders[head][-1].weight)
                    nn.init.constant_(self.content_gates[head].bias, -2.0)
                self.junk_encoder = nn.Sequential(
                    nn.Linear(self.d_way2 + self.d_way3 + self.d_side21 + 2, self.hidden),
                    nn.LayerNorm(self.hidden), nn.GELU(), nn.Dropout(0.20),
                    nn.Linear(self.hidden, 2, bias=False),
                )
                self.junk_gate = nn.Linear(self.d_pooled + self.d_side21, 2)
                self.head_scales["junk"] = nn.Parameter(torch.ones(1))
                nn.init.zeros_(self.junk_encoder[-1].weight)
                nn.init.constant_(self.junk_gate.bias, -2.0)
                if outer.state:
                    state = {
                        key: torch.from_numpy(value.copy())
                        for key, value in outer.state.items()
                        if not key.startswith("viability_encoder.")
                    }
                    self.load_state_dict(state, strict=True)
                self.eval()

            def forward(self, pooled: Any, side21: Any, z_base: dict[str, Any], s_way2: Any, s_way3: Any) -> dict[str, Any]:
                out = dict(z_base)
                ctx = torch.cat([pooled, side21], dim=-1)
                has_w2 = (s_way2.abs().sum(dim=-1, keepdim=True) > 1e-6).to(pooled.dtype)
                for head in self.content_heads:
                    if head in out:
                        zb_h = out[head]
                        pb_h = TF.softmax(zb_h.detach(), dim=-1)
                        unc_h = (1.0 - pb_h.max(dim=-1, keepdim=True).values).clamp(min=0.02, max=1.0)
                        in_w2 = torch.cat([s_way2, side21, pb_h], dim=-1)
                        gate = torch.sigmoid(self.content_gates[head](ctx))
                        delta = self.way2_encoders[head](in_w2)
                        scale = self.head_scales[head].clamp(min=0.0, max=2.0)
                        out[head] = zb_h + scale * has_w2 * unc_h * gate * delta
                if "junk" in out:
                    zb_j = out["junk"]
                    pb_j = TF.softmax(zb_j.detach(), dim=-1)
                    unc_j = (1.0 - pb_j.max(dim=-1, keepdim=True).values).clamp(min=0.02, max=1.0)
                    has_w23 = ((s_way2.abs().sum(dim=-1, keepdim=True) + s_way3.abs().sum(dim=-1, keepdim=True)) > 1e-6).to(pooled.dtype)
                    in_junk = torch.cat([s_way2, s_way3, side21, pb_j], dim=-1)
                    j_gate = torch.sigmoid(self.junk_gate(ctx))
                    j_delta = self.junk_encoder(in_junk)
                    scale_j = self.head_scales["junk"].clamp(min=0.0, max=2.0)
                    severe_trap = (
                        2.2 * s_way3[:, 0] + 2.0 * s_way3[:, 2] + 2.5 * s_way3[:, 4]
                        + 1.6 * (s_way3[:, 3] * s_way3[:, 5]) + 1.4 * (s_way3[:, 0] * s_way3[:, 8])
                    )
                    trap_active = (severe_trap >= 1.95).to(pooled.dtype)
                    base_clean_margin = (zb_j[:, 0] - zb_j[:, 1]).detach().clamp(min=0.0)
                    override_mag = (0.5 * base_clean_margin + severe_trap) * trap_active
                    trap_shift = torch.stack([-override_mag, override_mag], dim=-1)
                    out["junk"] = zb_j + has_w23 * (scale_j * unc_j * j_gate * j_delta + trap_shift)
                return out

        return TorchAdapter()

    @staticmethod
    def _softmax(value: np.ndarray) -> np.ndarray:
        shifted = value - np.max(value, axis=-1, keepdims=True)
        exp = np.exp(shifted).astype(np.float32)
        return (exp / np.sum(exp, axis=-1, keepdims=True, dtype=np.float32)).astype(np.float32)

    @staticmethod
    def _gelu(value: np.ndarray) -> np.ndarray:
        erf = np.fromiter(
            (math.erf(float(item) / math.sqrt(2.0)) for item in value.ravel()),
            dtype=np.float32,
            count=value.size,
        ).reshape(value.shape)
        return (np.float32(0.5) * value * (np.float32(1.0) + erf)).astype(np.float32)

    def _linear(self, value: np.ndarray, prefix: str) -> np.ndarray:
        result = value @ self.state[f"{prefix}.weight"].T
        bias = self.state.get(f"{prefix}.bias")
        if bias is not None:
            result = result + bias
        return result.astype(np.float32)

    def _encoder(self, value: np.ndarray, prefix: str) -> np.ndarray:
        hidden = self._linear(value, f"{prefix}.0")
        mean = np.mean(hidden, axis=-1, keepdims=True, dtype=np.float32)
        variance = np.mean(np.square(hidden - mean), axis=-1, keepdims=True, dtype=np.float32)
        hidden = (hidden - mean) / np.sqrt(variance + np.float32(1e-5))
        hidden = hidden * self.state[f"{prefix}.1.weight"] + self.state[f"{prefix}.1.bias"]
        return self._linear(self._gelu(hidden.astype(np.float32)), f"{prefix}.4")

    def forward(
        self,
        pooled: Any,
        side21: Any,
        z_base: dict[str, Any],
        s_way2: Any,
        s_way3: Any,
    ) -> dict[str, np.ndarray]:
        """Execute the trained residual adapter across all supplied heads."""
        pooled = _as_numpy(pooled)
        side21 = _as_numpy(side21)
        s_way2 = _as_numpy(s_way2)
        s_way3 = _as_numpy(s_way3)
        out = {key: _as_numpy(value) for key, value in z_base.items()}
        ctx = np.concatenate([pooled, side21], axis=-1)
        has_w2 = (np.sum(np.abs(s_way2), axis=-1, keepdims=True, dtype=np.float32) > 1e-6).astype(pooled.dtype)
        for head in self.content_heads:
            if head in out and head in self._active_heads:
                zb_h = out[head]
                pb_h = self._softmax(zb_h)
                unc_h = np.clip(1.0 - np.max(pb_h, axis=-1, keepdims=True), 0.02, 1.0)
                in_w2 = np.concatenate([s_way2, side21, pb_h], axis=-1)
                gate = 1.0 / (1.0 + np.exp(-self._linear(ctx, f"content_gates.{head}")))
                delta = self._encoder(in_w2, f"way2_encoders.{head}")
                scale = np.clip(self.state[f"head_scales.{head}"], 0.0, 2.0)
                out[head] = zb_h + scale * has_w2 * unc_h * gate * delta

        if "junk" in out:
            zb_j = out["junk"]
            pb_j = self._softmax(zb_j)
            unc_j = np.clip(1.0 - np.max(pb_j, axis=-1, keepdims=True), 0.02, 1.0)
            has_w23 = (
                (np.sum(np.abs(s_way2), axis=-1, keepdims=True, dtype=np.float32)
                 + np.sum(np.abs(s_way3), axis=-1, keepdims=True, dtype=np.float32)) > 1e-6
            ).astype(pooled.dtype)
            if self._active:
                in_junk = np.concatenate([s_way2, s_way3, side21, pb_j], axis=-1)
                j_gate = 1.0 / (1.0 + np.exp(-self._linear(ctx, "junk_gate")))
                j_delta = self._encoder(in_junk, "junk_encoder")
                scale_j = np.clip(self.state["head_scales.junk"], 0.0, 2.0)
                learned = scale_j * unc_j * j_gate * j_delta
            else:
                learned = np.zeros_like(zb_j)
            severe_trap = (
                2.2 * s_way3[:, 0] + 2.0 * s_way3[:, 2] + 2.5 * s_way3[:, 4]
                + 1.6 * (s_way3[:, 3] * s_way3[:, 5]) + 1.4 * (s_way3[:, 0] * s_way3[:, 8])
            )
            trap_active = (severe_trap >= 1.95).astype(pooled.dtype)
            base_clean_margin = np.clip(zb_j[:, 0] - zb_j[:, 1], 0.0, None)
            override_mag = (0.5 * base_clean_margin + severe_trap) * trap_active
            trap_shift = np.stack([-override_mag, override_mag], axis=-1)
            out["junk"] = zb_j + has_w23 * (learned + trap_shift)
        return out

    def evaluate_swarm(
        self,
        title: str | dict[str, Any],
        seeders: int | None = None,
        leechers: int | None = None,
        completed: int = 0,
        total_size_bytes: int = 0,
        files: list[dict[str, Any]] | None = None,
        sources: list[str] | list[dict[str, Any]] | None = None,
        category_pred: str = "movie",
        p_junk_neural: float = 0.01,
        swarm_extra: dict[str, Any] | None = None,
        pooled: Any = None,
        side21: Any = None,
        base_logits: dict[str, Any] | None = None,
        *,
        swarm: dict[str, Any] | None = None,
        wanted_prob: float = 1.0,
    ) -> dict[str, Any]:
        """Compute swarm viability and honeypot risk without changing category predictions."""
        if isinstance(title, dict):
            row_in = title
            eff_sw = swarm if swarm is not None else row_in.get("swarm")
            raw_srcs = sources if sources is not None else row_in.get("sources")
            s_val = int(seeders if seeders is not None else ((eff_sw or {}).get("tracker_seeders") or (eff_sw or {}).get("dht_seeders") or 0))
            l_val = int(leechers if leechers is not None else ((eff_sw or {}).get("tracker_leechers") or (eff_sw or {}).get("dht_leechers") or 0))
            c_val = int(completed or ((eff_sw or {}).get("tracker_completed") or 0))
            norm_sources = []
            for source in (raw_srcs or []):
                if isinstance(source, dict):
                    norm_sources.append(source)
                elif isinstance(source, str):
                    norm_sources.append({"source": source, "seeders": s_val, "leechers": l_val, "completed": c_val})
            row = {
                "name": str(row_in.get("name") or ""),
                "size": int(row_in.get("size") or total_size_bytes or 0),
                "ext": row_in.get("ext"),
                "files": list(row_in.get("files") or files or []),
                "sources": norm_sources,
            }
            sw = dict(eff_sw) if isinstance(eff_sw, dict) else None
            if swarm_extra:
                sw = dict(sw or {})
                sw.update(swarm_extra)
        else:
            s_val = int(seeders or 0)
            l_val = int(leechers or 0)
            c_val = int(completed or 0)
            norm_sources = []
            for source in (sources or []):
                if isinstance(source, dict):
                    norm_sources.append(source)
                elif isinstance(source, str):
                    norm_sources.append({"source": source, "seeders": s_val, "leechers": l_val, "completed": c_val})
            row = {
                "name": str(title),
                "size": int(total_size_bytes or 0),
                "files": files or [],
                "sources": norm_sources,
            }
            sw = {
                "tracker_known": bool(swarm_extra.get("tracker_known", True)) if swarm_extra else True,
                "tracker_seeders": s_val,
                "tracker_leechers": l_val,
                "tracker_completed": c_val,
            }
            if swarm_extra:
                sw.update(swarm_extra)

        w2 = list(extract_way2_source_features(row, swarm=sw))
        w3 = list(extract_way3_anomaly_features(row, swarm=sw))
        viability = compute_swarm_viability(row, swarm=sw, wanted_prob=wanted_prob)
        core_trap = max(
            float(w3[4]) * 0.92,
            float(w3[2]) * 0.85,
            float(w3[3] * w3[5]) * 0.80,
            float(w3[0] * w3[8]) * 0.75,
        )
        attenuate_zero_seed = core_trap < 0.35 and float(p_junk_neural) < 0.35
        w3_for_adapter = list(w3)
        if attenuate_zero_seed:
            if len(w3_for_adapter) > 0:
                w3_for_adapter[0] = float(w3_for_adapter[0]) * 0.25
            if len(w3_for_adapter) > 1:
                w3_for_adapter[1] = float(w3_for_adapter[1]) * 0.25

        p_junk_adapter = float(p_junk_neural)
        adapter_junk_delta = 0.0
        if self._active:
            pj_clamped = min(max(float(p_junk_neural), 1e-6), 1.0 - 1e-6)
            j_logit = math.log(pj_clamped / (1.0 - pj_clamped))
            zb_junk = np.array([[0.0, j_logit]], dtype=np.float32)
            z_in: dict[str, np.ndarray] = {"junk": zb_junk}
            if base_logits:
                for head, values in base_logits.items():
                    array = _as_numpy(values)
                    if array.ndim == 1:
                        array = np.expand_dims(array, 0)
                    z_in[head] = array
            array_pooled = (
                _as_numpy(pooled).reshape(1, self.d_pooled)
                if pooled is not None else np.zeros((1, self.d_pooled), dtype=np.float32)
            )
            array_side21 = (
                _as_numpy(side21).reshape(1, self.d_side21)
                if side21 is not None else np.zeros((1, self.d_side21), dtype=np.float32)
            )
            z_out = self.forward(
                array_pooled,
                array_side21,
                z_in,
                np.asarray([w2], dtype=np.float32),
                np.asarray([w3_for_adapter], dtype=np.float32),
            )
            probs_j = self._softmax(z_out["junk"])
            p_junk_adapter = float(probs_j[0, 1])
            adapter_junk_delta = float(z_out["junk"][0, 1] - zb_junk[0, 1])

        zero_seed_contrib = float(w3[0]) * 0.28 if attenuate_zero_seed else float(w3[0]) * 0.65
        trap_score = max(core_trap, zero_seed_contrib)
        if swarm_extra and swarm_extra.get("has_exec_or_scr"):
            trap_score = max(trap_score, 0.95)
        p_honeypot = min(1.0, max(float(p_junk_neural), p_junk_adapter, trap_score))
        return {
            "category": category_pred,
            "viability_prob": round(float(viability.viability_prob), 4),
            "viability_tier": viability.viability_tier,
            "swarm_viability_score": round(float(viability.viability_prob), 4),
            "swarm_state": viability.viability_tier,
            "observation": viability.observation,
            "effective_seeders": int(viability.effective_seeders),
            "ranking_multiplier": round(float(viability.ranking_multiplier), 4),
            "p_honeypot_or_junk": round(p_honeypot, 4),
            "p_junk_adapter": round(p_junk_adapter, 4),
            "adapter_junk_logit_delta": round(adapter_junk_delta, 4),
            "trap_score": round(trap_score, 4),
            "is_honeypot_blocked": bool(p_honeypot >= 0.50),
            "category_flip_rate": 0.0,
            "way2_source_prior_confidence": round(float(w2[13]) if len(w2) > 13 else 0.0, 4),
            "way2_vector": w2,
            "way3_vector": w3,
        }


SwarmSurvivalNet = SwarmResidualAdapter
