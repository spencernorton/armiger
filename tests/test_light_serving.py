from __future__ import annotations

import os
import pickle
import struct
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from armiger.artifacts import model_directory, onnx_session_options
from armiger.swarm_survival import SwarmResidualAdapter, _as_numpy, _load_adapter_state, validate_adapter_weights


def test_numpy_adapter_matches_torch_on_random_inputs() -> None:
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch is optional and blocked in the no-torch test run")
    torch.set_num_threads(1)
    adapter = SwarmResidualAdapter.from_pretrained(model_directory() / "swarm_adapter.pt")
    torch_adapter = adapter._as_torch()
    rng = np.random.default_rng(20261224)
    pooled = rng.normal(size=(4, 384)).astype(np.float32)
    side21 = rng.normal(size=(4, 24)).astype(np.float32)
    way2 = rng.normal(size=(4, 14)).astype(np.float32)
    way3 = rng.normal(size=(4, 10)).astype(np.float32)
    logits = {
        head: rng.normal(size=(4, dimensions)).astype(np.float32)
        for head, dimensions in {**adapter.out_dims, "junk": 2}.items()
    }
    with torch.no_grad():
        expected = torch_adapter.forward(
            torch.from_numpy(pooled),
            torch.from_numpy(side21),
            {key: torch.from_numpy(value) for key, value in logits.items()},
            torch.from_numpy(way2),
            torch.from_numpy(way3),
        )
    actual = adapter.forward(pooled, side21, logits, way2, way3)
    for head in logits:
        np.testing.assert_allclose(actual[head], expected[head].numpy(), rtol=0, atol=1e-5)


def test_numpy_adapter_stored_values_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    adapter = SwarmResidualAdapter.from_pretrained(model_directory() / "swarm_adapter.pt")
    result = adapter.evaluate_swarm(
        title="Example.Movie.2024.1080p",
        seeders=8500,
        leechers=12,
        completed=0,
        total_size_bytes=15_000_000,
        files=[{"path": "Codec_Pack_Setup.exe", "size": 15_000_000}],
        sources=[{"source": "dht", "seeders": 8500, "leechers": 12, "completed": 0}],
        p_junk_neural=0.02,
        swarm_extra={"has_exec_or_scr": True},
    )
    assert result["p_junk_adapter"] == 0.9998
    assert result["adapter_junk_logit_delta"] == 6.3373
    assert result["p_honeypot_or_junk"] == 0.9998
    assert result["is_honeypot_blocked"] is True


def test_strict_adapter_loader_reads_valid_checkpoint() -> None:
    state = _load_adapter_state(model_directory() / "swarm_adapter.pt")
    assert len(state) == 54
    assert state["junk_gate.weight"].shape == (2, 408)
    assert all(value.dtype == np.float32 for value in state.values())


def test_strict_adapter_loader_refuses_other_pickle_globals(tmp_path) -> None:
    path = tmp_path / "unsafe.pt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("adapter/data.pkl", b"\x80\x02cos\nsystem\n.")
    with pytest.raises(pickle.UnpicklingError, match="forbidden adapter pickle global"):
        _load_adapter_state(path)


def _write_checkpoint(path, shapes, values, location="cpu") -> None:
    """A PyTorch checkpoint, written without PyTorch, whose tensors all share one float32 storage."""
    def text(value: str) -> bytes:
        return b"X" + struct.pack("<I", len(value)) + value.encode()

    def ints(numbers) -> bytes:
        return b"(" + b"".join(b"J" + struct.pack("<i", number) for number in numbers) + b"t"

    storage = b"(" + text("storage") + b"ctorch\nFloatStorage\n" + text("0") + text(location) + b"J" + struct.pack("<i", values.size) + b"tQ"
    body = b"\x80\x02}("
    for name, shape in shapes.items():
        strides = [int(np.prod(shape[axis + 1:])) for axis in range(len(shape))]
        body += text(name) + b"ctorch._utils\n_rebuild_tensor_v2\n(" + storage + b"J" + struct.pack("<i", 0)
        body += ints(shape) + ints(strides) + b"\x89ccollections\nOrderedDict\n)RtR"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("adapter/data.pkl", body + b"u.")
        archive.writestr("adapter/data/0", values.astype("<f4").tobytes())


def test_adapter_saved_on_a_graphics_card_loads(tmp_path) -> None:
    values = np.arange(6, dtype=np.float32)
    _write_checkpoint(tmp_path / "adapter.pt", {"junk_gate.weight": (2, 3)}, values, location="cuda:0")
    state = _load_adapter_state(tmp_path / "adapter.pt")
    np.testing.assert_array_equal(state["junk_gate.weight"], values.reshape(2, 3))


def test_small_adapter_file_cannot_expand_into_large_memory(tmp_path) -> None:
    shapes = {f"tensor{number}": (1_000_000,) for number in range(60)}
    _write_checkpoint(tmp_path / "adapter.pt", shapes, np.zeros(1_000_000, dtype=np.float32))
    assert (tmp_path / "adapter.pt").stat().st_size < 50_000
    with pytest.raises(ValueError, match="too large"):
        _load_adapter_state(tmp_path / "adapter.pt")


def test_adapter_limits_apply_to_new_files_but_not_to_a_rollback() -> None:
    adapter = SwarmResidualAdapter({"junk_gate.bias": np.zeros(2, dtype=np.float32)})
    updated = {"junk_gate.bias": np.array([7.0, 0.0], dtype=np.float32)}
    with pytest.raises(ValueError, match="extreme_weight"):
        SwarmResidualAdapter(updated)
    adapter.load_state_dict(updated)
    np.testing.assert_array_equal(_as_numpy(adapter.state_dict()["junk_gate.bias"]), updated["junk_gate.bias"])
    with pytest.raises(ValueError, match="nonfinite"):
        adapter.load_state_dict({"junk_gate.bias": np.array([np.nan, 0.0], dtype=np.float32)})
    validate_adapter_weights({"scalar": np.float32(1.0)})
    with pytest.raises(ValueError, match="extreme_weight"):
        validate_adapter_weights({"scalar": np.float32(9.0)})


def test_incomplete_content_head_is_skipped() -> None:
    full = SwarmResidualAdapter.from_pretrained(model_directory() / "swarm_adapter.pt")
    state = {key: value for key, value in full.state.items() if key != "content_gates.category.weight"}
    logits = {head: np.zeros((1, dimensions), dtype=np.float32) for head, dimensions in {**full.out_dims, "junk": 2}.items()}
    inputs = np.ones((1, 384), np.float32), np.ones((1, 24), np.float32), logits, np.ones((1, 14), np.float32), np.ones((1, 10), np.float32)
    partial, complete = SwarmResidualAdapter(state).forward(*inputs), full.forward(*inputs)
    np.testing.assert_array_equal(partial["category"], logits["category"])
    assert not np.array_equal(complete["category"], logits["category"])
    np.testing.assert_array_equal(partial["anime"], complete["anime"])


def test_serving_never_imports_torch() -> None:
    code = (
        "import sys; from armiger.swarm_survival import SwarmResidualAdapter; "
        "adapter = SwarmResidualAdapter.from_pretrained(); assert adapter.state_dict(); print('torch' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "False"


def _need_rust_core() -> None:
    library = os.environ.get("ARMIGER_CORE_RS_LIB", "")
    if not library or not os.path.isfile(library):
        pytest.skip("ARMIGER_CORE_RS_LIB not compiled in this environment")


def test_foundry_skips_catalog_and_legacy_session(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from armiger import ArmigerUltraPipeline

    _need_rust_core()
    monkeypatch.setenv("ARMIGER_ENGINE", "foundry")
    monkeypatch.delenv("ARMIGER_DISABLE_GEN4", raising=False)
    pipe = ArmigerUltraPipeline.from_directory(
        model_directory(), preload_catalog=True, offline=True, opt_in_sharing=False,
        rsi_mode="pull_only", runtime_cache_dir=tmp_path / "runtime",
    )
    try:
        assert pipe._gen4_adapter is not None
        assert pipe._zero_cue_catalog is None
        assert pipe.onnx_session is None
        assert pipe.health_status()["runtime_engine"] == "foundry_gen5_v5.0.0"
        assert pipe.onnx_session is None
    finally:
        pipe.close()


def test_legacy_session_is_ready_after_loading(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from armiger import ArmigerUltraPipeline

    monkeypatch.setenv("ARMIGER_DISABLE_GEN4", "1")
    pipe = ArmigerUltraPipeline.from_directory(
        model_directory(), offline=True, opt_in_sharing=False,
        rsi_mode="pull_only", runtime_cache_dir=tmp_path / "runtime",
    )
    try:
        assert pipe.onnx_session is not None and pipe.onnx_path is not None
        assert pipe.health_status()["runtime_engine"] == "onnx_legacy"
        assert pipe.classify({"name": "Example Movie 2024 1080p", "files": []}).category == "movie"
    finally:
        pipe.close()


def test_onnx_session_options_are_bounded() -> None:
    import onnxruntime as ort

    options = onnx_session_options(ort)
    assert options.intra_op_num_threads == 1
    assert options.inter_op_num_threads == 1
    assert options.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    assert options.enable_cpu_mem_arena is False
    assert options.enable_mem_pattern is False


def test_streaming_directory_merkle_root_matches_bundle_builder(tmp_path) -> None:
    from types import SimpleNamespace

    from armiger.armiger_ultra_pipeline import ArmigerUltraPipeline
    from armiger.oci_sqlite_catalog import build_torrent_bundle

    contents = {
        "calibration.json": b"{}",
        "vocab.json": b"v" * 300_000,
        "config.json": b"c" * 17,
        "armiger.int8.onnx": b"i" * 262_144,
        "armiger_ultra.fp32.onnx": b"u" * 400_001,
        "swarm_adapter.pt": b"a" * 13,
    }
    for name, data in contents.items():
        (tmp_path / name).write_bytes(data)
    expected = build_torrent_bundle(
        bundle_name="armiger-weights-ultra-v5.0.0",
        files_map=contents,
        pubkey_32=b"\x00" * 32,
        salt=b"armiger:weights:ultra",
        seq=1,
    )
    pipeline = SimpleNamespace(variant="ultra")
    assert ArmigerUltraPipeline._compute_directory_merkle_root(pipeline, tmp_path) == expected.merkle_root_hex


def test_onnx_runtime_usage_reporting_is_off() -> None:
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    code = "import os, armiger; print(os.environ['ORT_DISABLE_TELEMETRY'])"
    assert subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.strip() == "1"
