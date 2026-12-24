"""Native DH-Waypoint processor protocol v1 adapter for Armiger Ultra."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import threading
import time
from typing import Any, Mapping, Sequence

from . import __version__ as PACKAGE_VERSION
from .artifacts import MANIFEST as ARTIFACT_MANIFEST, PRESETS as ARTIFACT_PRESETS, VARIANT_ALIASES

CONTRACT = "dh-waypoint.processor.v1"
CAPABILITIES = ("classify", "extract", "language", "policy")
MAX_PROCESS_BODY = 262144  # 256 KiB (v1.MaxBody)
MAX_BATCH_BODY = 4 * 1024 * 1024  # 4 MiB (v1.MaxBatchBody)
MAX_BATCH_JOBS = 32
_MAX_INT64 = 2**63 - 1

_ALL_STAGES = frozenset({"classify", "extract", "match", "language", "policy", "embed"})
_CAPABILITIES_SET = frozenset(CAPABILITIES)
_VALID_CONTENT_TYPES = frozenset({"movie", "tv_show", "music", "ebook", "audiobook", "comic", "game", "software", "xxx"})
_SPOKEN_CATEGORIES = frozenset({"movie", "tv_show", "audiobook", "course", "xxx"})
_BINDING_HEX64 = ("job_id", "input_revision", "pipeline_revision", "configuration_digest")
_JOB_FIELDS = frozenset((*_BINDING_HEX64, "contract", "processor", "stage", "capabilities", "configuration", "input", "deadline"))
_IDENTITY_FIELDS = frozenset({"id", "version", "model_version", "policy_version", "artifact_digest", "capability_digests"})
_UPDATE_KEYS = ("active_seq", "active_bundle_merkle_root", "model_source", "runtime_engine")
_EXTRACTION_FIELDS = (
    ("video_resolution", ("resolution", "video_resolution"), None),
    ("video_source", ("source", "video_source"), None),
    ("video_codec", ("video_codec", "codec"), None),
    ("release_group", ("release_group",), 128),
)

_HEX64_RE = re.compile(r"[a-f0-9]{64}")
_HEX40_RE = re.compile(r"[a-f0-9]{40}")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._+-]{0,95}")
_BAD_TOKEN_RE = re.compile(r"[^a-zA-Z0-9._+-]+")
_RFC3339_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?(Z|[+-]\d{2}:\d{2})", re.ASCII)


class RequestError(Exception):
    """Structured HTTP error that never carries untrusted input or exception text."""

    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status, self.code = status, code


def _require(cond: bool, status: int, code: str) -> None:
    if not cond:
        raise RequestError(status, code)


def _is_finite(v: Any) -> bool:
    return type(v) is int or (type(v) is float and math.isfinite(v))


def _is_size(v: Any) -> bool:
    return type(v) is int and 0 <= v <= _MAX_INT64


def _utf8_ok(v: Any, limit: int, nonempty: bool = False) -> bool:
    try:
        return isinstance(v, str) and (not nonempty or bool(v)) and len(v.encode("utf-8")) <= limit
    except UnicodeEncodeError:  # a lone surrogate, from an escape such as \ud800
        return False


def _utf8_clip(text: str, limit: int) -> str:
    raw = text.encode("utf-8")
    return text if len(raw) <= limit else raw[:limit].decode("utf-8", errors="ignore").strip()


def _parse_rfc3339(value: Any) -> datetime:
    # Python 3.10 fromisoformat rejects 'Z' and fractional lengths other than 3 or 6.
    m = _RFC3339_RE.fullmatch(value) if isinstance(value, str) else None
    _require(m is not None, 422, "invalid_deadline")
    base, frac, tz = m.groups()
    iso = f"{base}.{frac[:6].ljust(6, '0')}" if frac else base
    try:
        return datetime.fromisoformat(f"{iso}{'+00:00' if tz == 'Z' else tz}").astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise RequestError(422, "invalid_deadline") from exc


def _pipeline_model_version(pipeline: Any) -> str:
    rt = getattr(getattr(pipeline, "_gen4_adapter", None), "_rt", None)
    cfg = getattr(pipeline, "config", None)
    sources = (
        getattr(pipeline, "model_version", None),
        getattr(rt, "model_version_str", None),
        cfg.get("model_version") if isinstance(cfg, Mapping) else None,
        ARTIFACT_MANIFEST.get("model_version"),
    )
    raw = next((c.strip() for c in sources if isinstance(c, str) and c.strip()), "unknown")
    cleaned = _BAD_TOKEN_RE.sub("-", raw.removeprefix("armiger-ultra-")).strip("-") or "unknown"
    token = f"armiger-ultra-{cleaned[:82]}"
    return token if _TOKEN_RE.fullmatch(token) else "armiger-ultra-unknown"


def _read_rss_bytes() -> int | None:
    try:
        with open("/proc/self/statm", encoding="ascii") as fh:
            pages = int(fh.read().split()[1])
        page_size = os.sysconf("SC_PAGE_SIZE")
        return pages * page_size if pages >= 0 and page_size > 0 else None
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def parse_strict_json(raw: bytes, max_bytes: int) -> Any:
    """Decode strict UTF-8 JSON with size, duplicate-key, finite-number and recursion checks."""
    _require(len(raw) <= max_bytes, 413, "body_too_large")
    _require(bool(raw), 400, "malformed_json")
    def _no_dupes(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            _require(k not in obj, 400, "duplicate_key")
            obj[k] = v
        return obj
    def _no_const(_: str) -> Any:
        raise RequestError(400, "malformed_json")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dupes, parse_constant=_no_const)
    except RequestError:
        raise
    except RecursionError as exc:
        raise RequestError(400, "json_depth") from exc
    except (UnicodeDecodeError, ValueError, TypeError) as exc:
        raise RequestError(400, "malformed_json") from exc


class WaypointProcessor:
    """Implements DH-Waypoint processor protocol v1 on top of an Armiger pipeline."""

    def __init__(
        self, pipeline: Any, *, min_confidence: float | None = None, token: str | None = None,
        max_concurrency: int = 2, max_wait_seconds: float = 5.0, package_version: str = PACKAGE_VERSION,
    ) -> None:
        self.pipeline = pipeline
        raw_mc = min_confidence if min_confidence is not None else os.environ.get("ARMIGER_MIN_CONFIDENCE")
        try:
            mc_val = float(raw_mc.strip() if isinstance(raw_mc, str) else raw_mc)
            self.default_min_confidence = mc_val if math.isfinite(mc_val) and 0.0 <= mc_val <= 1.0 else 0.6
        except (ValueError, TypeError):
            self.default_min_confidence = 0.6
        self.package_version = str(package_version)
        eff_token = os.environ.get("ARMIGER_PROCESSOR_TOKEN", "") if token is None else token
        self._token_bytes = f"Bearer {eff_token}".encode("utf-8") if eff_token else None
        self.instance_id = secrets.token_hex(16)
        self.started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        self._slots = threading.BoundedSemaphore(max(1, int(max_concurrency)))
        self._max_wait_seconds = float(max_wait_seconds)
        self._stats_lock = threading.Lock()
        self._attempts, self._last_observed_at, self._identity_cache = 0, None, None
        self._outcomes: dict[str, int] = {"completed": 0, "abstained": 0, "excluded": 0}
        variant = str(getattr(pipeline, "variant", "ultra") or "ultra").lower().strip()
        names = ARTIFACT_PRESETS.get(VARIANT_ALIASES.get(variant, variant), ARTIFACT_PRESETS["ultra"])
        files_meta = ARTIFACT_MANIFEST.get("files") or {}
        self._pinned_hashes = {n: str(files_meta[n]["sha256"]) for n in sorted(names) if n in files_meta}

    def check_auth(self, authorization_header: str | None) -> bool:
        return self._token_bytes is None or hmac.compare_digest((authorization_header or "").encode("utf-8"), self._token_bytes)

    def _pipeline_health(self) -> dict[str, Any]:
        if hasattr(self.pipeline, "health_status"):
            try:
                if isinstance(health := self.pipeline.health_status(), Mapping):
                    return dict(health)
            except Exception:
                return {}
        return {k: getattr(self.pipeline, k, 0 if k == "active_seq" else None) for k in _UPDATE_KEYS}

    def identity(self) -> dict[str, str]:
        health = self._pipeline_health()
        cache_key = tuple(health.get(k) for k in _UPDATE_KEYS)
        if self._identity_cache is not None and self._identity_cache[0] == cache_key:
            return dict(self._identity_cache[1])
        policy_version = f"native-1-min-confidence-{self.default_min_confidence:.2f}"
        canonical = json.dumps(
            {
                "package_version": self.package_version, "policy_version": policy_version,
                "model_files": self._pinned_hashes, "update": dict(zip(_UPDATE_KEYS, cache_key)),
            },
            sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        )
        ident = {
            "id": "armiger-ultra", "version": self.package_version,
            "model_version": _pipeline_model_version(self.pipeline), "policy_version": policy_version,
            "artifact_digest": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        }
        self._identity_cache = (cache_key, ident)
        return dict(ident)

    def manifest(self) -> dict[str, Any]:
        return {
            "contract": CONTRACT, "processor": self.identity(), "capabilities": list(CAPABILITIES),
            "qualification": "unqualified",
            "configuration_schema": {
                "$schema": "http://json-schema.org/draft-07/schema#", "type": "object", "additionalProperties": False,
                "properties": {
                    "min_confidence": {"type": "number", "minimum": 0, "maximum": 1, "default": self.default_min_confidence},
                    "exclude_junk": {"type": "boolean", "default": False},
                },
            },
        }

    def status(self) -> dict[str, Any]:
        with self._stats_lock:
            attempts, outcomes, observed_at = self._attempts, dict(self._outcomes), self._last_observed_at
        telemetry: dict[str, Any] = {"inference_ms": None, "rss_bytes": _read_rss_bytes(), "cpu_milliseconds": None}
        if observed_at is not None:
            telemetry["observed_at"] = observed_at
        return {
            "instance_id": self.instance_id, "started_at": self.started_at, "contract": CONTRACT,
            "processor": self.identity(), "state": "ready", "attempts": attempts,
            "unique_torrents": None, "outcomes": outcomes, "telemetry": telemetry,
        }

    def _validate_job(self, job: Any, expected_id: Mapping[str, str], now: datetime) -> dict[str, Any]:
        _require(isinstance(job, dict), 400, "malformed_json")
        _require(set(job).issubset(_JOB_FIELDS), 400, "unknown_property")
        _require(job.get("contract") == CONTRACT, 422, "incompatible_contract")
        _require(all(isinstance(job.get(k), str) and bool(_HEX64_RE.fullmatch(job[k])) for k in _BINDING_HEX64), 422, "invalid_binding")

        stage = job.get("stage")
        _require(isinstance(stage, str) and stage in _ALL_STAGES, 422, "invalid_binding")
        caps: list[str] = []
        if (raw_caps := job.get("capabilities")) is not None:
            ok_caps = isinstance(raw_caps, list) and all(isinstance(c, str) and c in _ALL_STAGES for c in raw_caps)
            _require(ok_caps and len(set(raw_caps)) == len(raw_caps), 422, "invalid_capabilities")
            caps = raw_caps
        effective_caps = caps or [stage]
        _require(all(c in _CAPABILITIES_SET for c in effective_caps), 422, "unsupported_capability")

        proc = job.get("processor")
        _require(isinstance(proc, dict), 422, "processor_mismatch")
        _require(set(proc).issubset(_IDENTITY_FIELDS), 400, "unknown_property")
        cd = proc.get("capability_digests")
        _require((cd is None or (isinstance(cd, dict) and not any(cd.values()))) and all(proc.get(k) == v for k, v in expected_id.items()), 422, "processor_mismatch")

        config = job.get("configuration")
        _require(isinstance(config, dict) and set(config).issubset({"min_confidence", "exclude_junk"}), 422, "invalid_configuration")
        mc, ej = config.get("min_confidence", self.default_min_confidence), config.get("exclude_junk", False)
        _require(_is_finite(mc) and 0 <= mc <= 1 and isinstance(ej, bool), 422, "invalid_configuration")

        deadline_dt = _parse_rfc3339(job.get("deadline"))
        inp = job.get("input")
        _require(isinstance(inp, dict), 422, "invalid_input")
        info_hash, name, size = inp.get("info_hash"), inp.get("name"), inp.get("size")
        _require(isinstance(info_hash, str) and bool(_HEX40_RE.fullmatch(info_hash)), 422, "invalid_input")
        _require(_utf8_ok(name, 4096, nonempty=True) and _is_size(size), 422, "invalid_input")

        files: list[dict[str, Any]] = []
        if (raw_files := inp.get("files")) is not None:
            _require(isinstance(raw_files, list) and len(raw_files) <= 256, 422, "invalid_input")
            for f in raw_files:
                _require(isinstance(f, dict) and _utf8_ok(f.get("path"), 4096) and _is_size(f.get("size")), 422, "invalid_input")
                files.append({"path": f["path"], "size": f["size"]})

        ext_raw = inp.get("extension")
        _require(ext_raw is None or _utf8_ok(ext_raw, 64), 422, "invalid_input")
        _require(now < deadline_dt, 408, "deadline_expired")

        # Synthesize one file from extension when files is empty (matches legacy Go bridge).
        if not files and ext_raw and (ext := ext_raw.strip().lower().lstrip(".")):
            files = [{"path": name if name.lower().endswith("." + ext) else f"{name}.{ext}", "size": size}]

        # Single-stage jobs in validate.go may only emit a proposal for job.stage.
        allowed_caps = set(effective_caps) if len(caps) > 1 else (set(effective_caps) & {stage})
        return {
            "binding": {"contract": CONTRACT, **{k: job[k] for k in _BINDING_HEX64}, "processor": dict(expected_id), "stage": stage},
            "pipeline_row": {"name": name, "size": size, "files": files, "infohash": info_hash},
            "allowed_caps": allowed_caps, "min_confidence": float(mc), "exclude_junk": ej, "deadline": deadline_dt,
        }

    def _build_extraction(self, pred: Mapping[str, Any], category: str) -> dict[str, Any] | None:
        trace = pred.get("plugin_trace") or {}
        parsed, span_bio, heads = trace.get("parsed_release") or {}, trace.get("span_bio") or {}, pred.get("heads") or {}

        ex: dict[str, Any] = {}
        if isinstance(raw_title := parsed.get("title") or span_bio.get("title"), str) and (title := _utf8_clip(raw_title.strip(), 512)):
            ex["title"] = title
        for year in (parsed.get("year"), span_bio.get("year")):
            if type(year) is int and 1 <= year <= 2200:
                ex["year"] = year
                break
        if category == "tv_show":
            if type(season := parsed.get("season")) is int and 0 <= season <= 1000:
                ex["season"] = season
            eps: list[int] = []
            if isinstance(raw_eps := parsed.get("episodes"), list):
                eps = [e for e in raw_eps if type(e) is int and 0 <= e <= 10000]
            elif type(ep := parsed.get("episode")) is int and 0 <= ep <= 10000:
                ep_end = parsed.get("episode_end")
                if not (type(ep_end) is int and ep_end >= ep):
                    eps = [ep]
                elif ep_end <= 10000 and (ep_end - ep + 1) <= 100:
                    eps = list(range(ep, ep_end + 1))
            if 1 <= len(eps) <= 100:
                ex["episodes"] = eps
        for out_key, src_keys, limit in _EXTRACTION_FIELDS:
            val = next((parsed.get(k) for k in src_keys if isinstance(parsed.get(k), str) and parsed[k].strip()), None)
            if val and (cleaned := _utf8_clip(val.strip(), limit) if limit else val.strip()):
                ex[out_key] = cleaned
        if (anime := (heads.get("anime") or {}).get("label") or pred.get("anime")) in ("anime", "non_anime"):
            ex["is_anime"] = anime == "anime"

        has_meta = any(k in ex for k in ("video_resolution", "video_source", "video_codec", "release_group", "is_anime"))
        return ex if (ex.get("title") or has_meta) else None

    def _build_trace(self, pred: Mapping[str, Any], category: str, default_rt: str) -> dict[str, Any]:
        heads, plugin_trace = pred.get("heads") or {}, pred.get("plugin_trace") or {}
        lang = (heads.get("lang") or {}).get("label") or pred.get("lang")
        audio_lang = "none" if category not in _SPOKEN_CATEGORIES else {"english": "english", "non_english": "foreign"}.get(lang, "unknown")
        raw_adult_p = ((heads.get("adult") or {}).get("probs") or {}).get("adult", 0.0)
        return {
            "audio_language": audio_lang,
            "anime": ((heads.get("anime") or {}).get("label") or pred.get("anime")) == "anime",
            "neural_heads": {"category": category, "adult_p": round(float(raw_adult_p), 6) if _is_finite(raw_adult_p) else 0.0},
            "runtime": str(plugin_trace.get("runtime_version") or default_rt),
        }

    def _map_prediction(self, job: Mapping[str, Any], pred: Mapping[str, Any], telemetry: Mapping[str, Any], default_rt: str) -> dict[str, Any]:
        allowed, heads = job["allowed_caps"], pred.get("heads") or {}
        cat_head = heads.get("category") or {}
        label = str(cat_head.get("label") or pred.get("category") or "unknown")
        base = {
            **job["binding"], "evidence": [], "retry_after_seconds": 0,
            "telemetry": dict(telemetry), "trace": self._build_trace(pred, label, default_rt),
        }

        def _abstain(reason: str) -> dict[str, Any]:
            return {**base, "outcome": "abstained", "proposal": None, "reasons": [reason], "uncertainty": None}

        def _exclude(reason: str) -> dict[str, Any]:
            return {**base, "outcome": "excluded", "proposal": {"exclusion": {"reason": reason, "scope": "publication"}}, "reasons": [reason], "uncertainty": None}

        # a. CSAM safety gate. CSAMGuard also flags disguised .mkv.exe droppers as
        # is_safe=False with violation_type="malware_payload" while Foundry reports
        # L4_SAFE; route those to step b so they are never reported as csam_content.
        csam, malware_only = pred.get("csam_safety") or {}, False
        if csam.get("is_safe") is False:
            vtype, rule_code = str(csam.get("violation_type") or "").lower(), str(csam.get("rule_code") or "")
            if vtype in ("malware_payload", "safety_gate_junk") and rule_code in ("", "L4_SAFE"):
                malware_only = True
            else:
                return _exclude("csam_content") if "policy" in allowed else _abstain("csam_content")

        # b. Honeypot trap or junk
        is_trap = bool((pred.get("honeypot_trap") or {}).get("is_honeypot_trap"))
        if is_trap or malware_only or pred.get("junk") == "junk" or (heads.get("junk") or {}).get("label") == "junk":
            return _exclude("junk_or_malware") if job["exclude_junk"] and "policy" in allowed else _abstain("unsafe_or_junk")

        # c. Category without a DH-Waypoint content type
        if label not in _VALID_CONTENT_TYPES:
            return _abstain("category_outside_content_types")

        # d. Confidence threshold (probs[label], falling back to legacy confidence only when probs is missing)
        probs = cat_head.get("probs")
        raw_conf = probs.get(label) if isinstance(probs, Mapping) and probs else cat_head.get("confidence")
        if not _is_finite(raw_conf) or not (job["min_confidence"] <= float(raw_conf) <= 1.0):
            return _abstain("low_confidence")

        # e. Capability-scoped proposal
        proposal: dict[str, Any] = {}
        if "classify" in allowed:
            proposal["content_type"] = label
        if label in ("movie", "tv_show"):
            if "extract" in allowed and (ex := self._build_extraction(pred, label)) is not None:
                proposal["extraction"] = ex
            lang = (heads.get("lang") or {}).get("label") or pred.get("lang")
            if "language" in allowed and lang in ("english", "non_english"):
                subs = (heads.get("english_subs") or {}).get("label") or pred.get("english_subs")
                proposal["language"] = {"audio": ["en"] if lang == "english" else [], "subtitles": ["en"] if subs == "has_eng_subs" else [], "evidence": "metadata_claim"}
        if not proposal:
            return _abstain("no_applicable_proposal")
        unc = round(max(0.0, min(1.0, 1.0 - float(raw_conf))), 6)
        return {**base, "outcome": "completed", "proposal": proposal, "reasons": ["armiger_category"], "uncertainty": unc}

    def _classify(self, rows: list[dict[str, Any]]) -> list[dict[str, Any] | None]:
        """One prediction per row. If a batch fails, its rows are tried alone, so one bad torrent cannot block the others."""
        try:
            raw = self.pipeline.classify_batch(rows) if hasattr(self.pipeline, "classify_batch") else [self.pipeline.classify(r) for r in rows]
            preds = [p.to_dict() if hasattr(p, "to_dict") else dict(p) for p in raw]
            if len(preds) == len(rows):
                return preds
        except Exception:
            pass
        return [None] if len(rows) == 1 else [self._classify([row])[0] for row in rows]

    def _execute_jobs(self, jobs: Sequence[Any], expected_id: Mapping[str, str]) -> list[tuple[int, dict[str, Any]]]:
        now = datetime.now(timezone.utc)
        outcomes: list[tuple[int, dict[str, Any]]] = [(503, {"error": "inference_unavailable"})] * len(jobs)
        valid: list[tuple[int, dict[str, Any]]] = []
        for idx, job in enumerate(jobs):
            try:
                valid.append((idx, self._validate_job(job, expected_id, now)))
            except RequestError as exc:
                outcomes[idx] = (exc.status, {"error": exc.code})
        if not valid:
            return outcomes

        max_rem = max((v["deadline"] - datetime.now(timezone.utc)).total_seconds() for _, v in valid)
        if not self._slots.acquire(timeout=min(max(0.0, max_rem), self._max_wait_seconds)):
            for idx, _ in valid:
                outcomes[idx] = (503, {"error": "service_busy"})
            return outcomes

        try:
            check_now = datetime.now(timezone.utc)
            run: list[tuple[int, dict[str, Any]]] = []
            for idx, v in valid:
                if check_now < v["deadline"]:
                    run.append((idx, v))
                else:
                    outcomes[idx] = (503, {"error": "service_busy"})
            if not run:
                return outcomes

            start = time.perf_counter()
            preds = self._classify([v["pipeline_row"] for _, v in run])
            elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
        finally:
            self._slots.release()

        default_rt = str(self._pipeline_health().get("runtime_engine") or self.package_version)
        done = datetime.now(timezone.utc)
        observed_at = done.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        telemetry = {"observed_at": observed_at, "inference_ms": round(elapsed_ms / len(run), 3), "rss_bytes": _read_rss_bytes(), "cpu_milliseconds": None}
        mapped = []
        for (idx, v), pred in zip(run, preds):
            if pred is None:
                continue
            if done >= v["deadline"]:  # DH-Waypoint has given up on this attempt
                outcomes[idx] = (408, {"error": "deadline_expired"})
                continue
            mapped.append((idx, self._map_prediction(v, pred, telemetry, default_rt)))
            outcomes[idx] = (200, mapped[-1][1])
        with self._stats_lock:
            self._attempts += len(mapped)
            self._last_observed_at = observed_at
            for _, res in mapped:
                self._outcomes[res["outcome"]] = self._outcomes.get(res["outcome"], 0) + 1
        return outcomes

    def process_raw(self, raw_body: bytes) -> tuple[int, dict[str, Any]]:
        try:
            payload = parse_strict_json(raw_body, MAX_PROCESS_BODY)
        except RequestError as exc:
            return exc.status, {"error": exc.code}
        return self._execute_jobs([payload], self.identity())[0]

    def process_batch_raw(self, raw_body: bytes) -> tuple[int, dict[str, Any]]:
        try:
            payload = parse_strict_json(raw_body, MAX_BATCH_BODY)
            _require(isinstance(payload, dict), 400, "malformed_json")
            _require(set(payload).issubset({"contract", "jobs"}), 400, "unknown_property")
            _require(payload.get("contract") == CONTRACT, 422, "incompatible_contract")
            jobs = payload.get("jobs")
            _require(isinstance(jobs, list), 400, "malformed_json")
            _require(1 <= len(jobs) <= MAX_BATCH_JOBS, 422, "invalid_batch_size")
        except RequestError as exc:
            return exc.status, {"error": exc.code}
        expected_id = self.identity()
        return 200, {"contract": CONTRACT, "processor": expected_id, "results": [{"status": st, "body": body} for st, body in self._execute_jobs(jobs, expected_id)]}
