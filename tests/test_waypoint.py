"""Unit and live-model tests for the native DH-Waypoint processor endpoint."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import http.client, json, os, threading, time
from pathlib import Path

import pytest

import armiger
from armiger import artifacts
from armiger.server import create_server
from armiger.waypoint import CONTRACT, MAX_BATCH_BODY, MAX_PROCESS_BODY, WaypointProcessor


def _deadline(delta_s: float = 30.0) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=delta_s)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _pred(
    *, category="movie", cat_prob=0.94, include_probs=True, legacy_conf=None,
    lang="english", english_subs="no_eng_subs", anime="non_anime", adult_p=0.002,
    junk="clean", honeypot=False, csam_safe=True, csam_extra=None,
    parsed_release=None, span_bio=None, runtime_version="5.0.0-foundry-test",
) -> dict:
    cat_head: dict = {"label": category}
    if include_probs:
        cat_head["probs"] = {category: cat_prob}
    if legacy_conf is not None:
        cat_head["confidence"] = legacy_conf
    trace = {k: v for k, v in (("parsed_release", parsed_release), ("span_bio", span_bio), ("runtime_version", runtime_version)) if v is not None}
    return {
        "category": category, "junk": junk, "anime": anime, "lang": lang, "english_subs": english_subs,
        "csam_safety": {"is_safe": csam_safe, **(csam_extra or {})},
        "honeypot_trap": {"is_honeypot_trap": honeypot},
        "heads": {
            "category": cat_head,
            "adult": {"label": "non_adult", "probs": {"non_adult": 1.0 - adult_p, "adult": adult_p}},
            "junk": {"label": junk, "probs": {"clean": 0.05 if junk == "junk" else 0.99, "junk": 0.95 if junk == "junk" else 0.01}},
            "anime": {"label": anime, "probs": {"non_anime": 0.1 if anime == "anime" else 0.99, "anime": 0.9 if anime == "anime" else 0.01}},
            "lang": {"label": lang, "probs": {lang: 0.95}},
            "english_subs": {"label": english_subs, "probs": {english_subs: 0.95}},
        },
        "plugin_trace": trace,
    }


class StubPipeline:
    def __init__(self, resolver=None, *, model_version="5.0.0-stub", seq=3, merkle="a" * 64):
        self.model_version, self.variant = model_version, "ultra"
        self.active_seq, self.active_bundle_merkle_root = seq, merkle
        self.model_source, self.runtime_engine = "baked_image", "foundry_gen5_v5.0.0"
        self.resolver = resolver or (lambda _row: _pred())
        self.batch_calls: list[list[dict]] = []

    def health_status(self):
        return {
            "active_seq": self.active_seq,
            "active_bundle_merkle_root": self.active_bundle_merkle_root,
            "model_source": self.model_source,
            "runtime_engine": self.runtime_engine,
            "last_dht_check_ts": time.time(),
        }

    def classify(self, row):
        return self.classify_batch([row])[0]

    def classify_batch(self, rows):
        self.batch_calls.append(list(rows))
        return [self.resolver(row) for row in rows]


def _job(
    identity: dict, *, name="Example.Movie.2022.1080p.BluRay.x264-GRP", size=2_400_000_000,
    files=None, extension="mkv", stage="classify", capabilities=None,
    configuration=None, deadline=None, extra_input=None,
) -> dict:
    inp = {
        "info_hash": "0123456789abcdef0123456789abcdef01234567",
        "name": name, "size": size,
        "files": [{"path": f"{name}.mkv", "size": size}] if files is None else files,
        "extension": extension,
        **(extra_input or {}),
    }
    job = {
        "contract": CONTRACT,
        "job_id": "1" * 64, "input_revision": "2" * 64,
        "pipeline_revision": "3" * 64, "configuration_digest": "4" * 64,
        "processor": dict(identity), "stage": stage,
        "configuration": {} if configuration is None else configuration,
        "input": inp, "deadline": deadline or _deadline(),
    }
    if capabilities is not None:
        job["capabilities"] = capabilities
    return job


def test_identity_caching_and_manifest(monkeypatch):
    pipe = StubPipeline(model_version="5.0.0_foundry / stage25")
    wp = WaypointProcessor(pipe)
    id1 = wp.identity()
    assert id1 == WaypointProcessor(StubPipeline(model_version="5.0.0_foundry / stage25")).identity()
    assert id1["id"] == "armiger-ultra" and id1["version"] == armiger.__version__
    assert id1["model_version"] == "armiger-ultra-5.0.0_foundry-stage25"
    assert id1["policy_version"] == "native-1-min-confidence-0.60"
    assert len(id1["artifact_digest"]) == 64 and "capability_digests" not in id1

    # Cache invalidates when activated update changes on the same instance
    pipe.active_seq = 4
    pipe.active_bundle_merkle_root = "b" * 64
    assert wp.identity()["artifact_digest"] != id1["artifact_digest"]

    # Changes on package version or ARMIGER_MIN_CONFIDENCE; invalid env falls back to 0.6
    assert WaypointProcessor(StubPipeline(model_version="5.0.0_foundry / stage25"), package_version="5.9.9").identity()["artifact_digest"] != id1["artifact_digest"]
    monkeypatch.setenv("ARMIGER_MIN_CONFIDENCE", "0.75")
    wp_pol = WaypointProcessor(StubPipeline())
    assert wp_pol.identity()["policy_version"] == "native-1-min-confidence-0.75"
    assert wp_pol.identity()["artifact_digest"] != id1["artifact_digest"]
    monkeypatch.setenv("ARMIGER_MIN_CONFIDENCE", "not-a-number")
    assert WaypointProcessor(StubPipeline()).default_min_confidence == 0.6

    m = wp.manifest()
    assert m["contract"] == CONTRACT and m["capabilities"] == ["classify", "extract", "language", "policy"]
    assert "features" not in m and m["qualification"] == "unqualified"
    schema = m["configuration_schema"]
    assert schema["$schema"] == "http://json-schema.org/draft-07/schema#" and schema["additionalProperties"] is False
    assert schema["properties"]["min_confidence"]["default"] == 0.6 and schema["properties"]["exclude_junk"]["default"] is False


@pytest.mark.parametrize(
    "pred_kwargs, caps, cfg, exp_outcome, exp_reason, exp_excl",
    [
        ({"category": "movie", "cat_prob": 0.99, "csam_safe": False, "junk": "junk"}, ["classify", "policy"], {}, "excluded", "csam_content", "csam_content"),
        ({"category": "movie", "cat_prob": 0.99, "csam_safe": False}, None, {}, "abstained", "csam_content", None),
        ({"category": "movie", "cat_prob": 0.95, "honeypot": True}, ["classify", "policy"], {}, "abstained", "unsafe_or_junk", None),
        ({"category": "movie", "cat_prob": 0.95, "honeypot": True}, ["classify", "policy"], {"exclude_junk": True}, "excluded", "junk_or_malware", "junk_or_malware"),
        ({"category": "movie", "cat_prob": 0.95, "csam_safe": False, "junk": "junk", "csam_extra": {"violation_type": "malware_payload", "rule_code": "L4_SAFE"}}, ["classify", "policy"], {"exclude_junk": True}, "excluded", "junk_or_malware", "junk_or_malware"),
        ({"category": "course", "cat_prob": 0.99}, None, {}, "abstained", "category_outside_content_types", None),
        ({"category": "unknown", "cat_prob": 0.99}, None, {}, "abstained", "category_outside_content_types", None),
        ({"category": "movie", "cat_prob": 0.55, "legacy_conf": 0.99}, None, {}, "abstained", "low_confidence", None),
        ({"category": "movie", "cat_prob": 0.55, "legacy_conf": 0.99}, None, {"min_confidence": 0.5}, "completed", "armiger_category", None),
        ({"category": "movie", "include_probs": False, "legacy_conf": 0.88}, None, {}, "completed", "armiger_category", None),
    ],
)
def test_decision_order_and_confidence(pred_kwargs, caps, cfg, exp_outcome, exp_reason, exp_excl):
    wp = WaypointProcessor(StubPipeline(lambda _: _pred(**pred_kwargs)))
    st, res = wp.process_raw(json.dumps(_job(wp.identity(), capabilities=caps, configuration=cfg)).encode())
    assert st == 200
    assert res["outcome"] == exp_outcome
    assert res["reasons"] == [exp_reason]
    if exp_excl:
        assert res["proposal"] == {"exclusion": {"reason": exp_excl, "scope": "publication"}}
        assert res["uncertainty"] is None
    elif exp_outcome == "abstained":
        assert res["proposal"] is None
    else:
        assert res["proposal"]["content_type"] == "movie"
        assert 0.0 <= res["uncertainty"] <= 1.0


def test_extraction_language_trace_capabilities_and_input_mapping():
    def resolver(row):
        if "Show" in row["name"]:
            return _pred(
                category="tv_show", cat_prob=0.97, lang="non_english", english_subs="has_eng_subs",
                anime="anime", adult_p=0.001,
                parsed_release={"title": "Example Show", "year": 2021, "season": 2, "episode": 3, "episode_end": 5, "resolution": "1080p", "source": "webdl", "video_codec": "x265", "release_group": "GRP"},
            )
        if "Film" in row["name"]:
            return _pred(
                category="movie", cat_prob=0.92, lang="english",
                parsed_release={"season": 1, "episode": 1, "resolution": "2160p"},
                span_bio={"title": "Example Film", "year": 2019},
            )
        return _pred(category="music", cat_prob=0.96, lang="multi_or_unknown")

    pipe = StubPipeline(resolver)
    wp = WaypointProcessor(pipe)
    ident = wp.identity()

    tv_job = _job(
        ident, name="Example.Show.S02E03-E05.1080p.WEB-DL.x265-GRP", files=[], extension="mkv",
        capabilities=["classify", "extract", "language", "policy"],
        extra_input={"sources": [{"source": "dht"}], "swarm": {"tracker_known": True}, "future_hint": {"x": 1}},
    )
    st, res = wp.process_raw(json.dumps(tv_job).encode())
    assert st == 200 and res["outcome"] == "completed"
    assert res["proposal"]["extraction"] == {
        "title": "Example Show", "year": 2021, "season": 2, "episodes": [3, 4, 5],
        "video_resolution": "1080p", "video_source": "webdl", "video_codec": "x265",
        "release_group": "GRP", "is_anime": True,
    }
    assert res["proposal"]["language"] == {"audio": [], "subtitles": ["en"], "evidence": "metadata_claim"}
    assert "english_audio" not in res["proposal"]["language"]
    assert res["trace"] == {"audio_language": "foreign", "anime": True, "neural_heads": {"category": "tv_show", "adult_p": 0.001}, "runtime": "5.0.0-foundry-test"}
    sent = pipe.batch_calls[-1][0]
    assert set(sent.keys()) == {"name", "size", "files", "infohash"}
    assert sent["files"] == [{"path": "Example.Show.S02E03-E05.1080p.WEB-DL.x265-GRP.mkv", "size": 2_400_000_000}]

    # Movie: span_bio fallback, no season/episodes, no double .mkv suffix
    st, res = wp.process_raw(json.dumps(_job(ident, name="Example.Film.2019.mkv", files=[], extension=".mkv", capabilities=["classify", "extract", "language"])).encode())
    assert st == 200 and res["proposal"]["extraction"]["title"] == "Example Film" and res["proposal"]["extraction"]["year"] == 2019
    assert "season" not in res["proposal"]["extraction"] and "episodes" not in res["proposal"]["extraction"]
    assert res["proposal"]["language"] == {"audio": ["en"], "subtitles": [], "evidence": "metadata_claim"}
    assert pipe.batch_calls[-1][0]["files"] == [{"path": "Example.Film.2019.mkv", "size": 2_400_000_000}]

    # Music: no extraction/language, trace.audio_language == "none"
    st, res = wp.process_raw(json.dumps(_job(ident, name="Example Artist - Album", capabilities=["classify", "extract", "language"])).encode())
    assert st == 200 and res["proposal"] == {"content_type": "music"} and res["trace"]["audio_language"] == "none"

    # Single-stage jobs only emit their stage field or abstain
    for stage, name, exp_out, exp_keys in (
        ("classify", "Example.Film.2019.mkv", "completed", {"content_type"}),
        ("extract", "Example.Film.2019.mkv", "completed", {"extraction"}),
        ("language", "Example.Film.2019.mkv", "completed", {"language"}),
        ("policy", "Example.Film.2019.mkv", "abstained", set()),
        ("extract", "Example Artist - Album", "abstained", set()),
    ):
        st, out = wp.process_raw(json.dumps(_job(ident, name=name, stage=stage)).encode())
        assert st == 200 and out["outcome"] == exp_out and set((out["proposal"] or {}).keys()) == exp_keys


@pytest.mark.parametrize(
    "raw_or_mutator, exp_status, exp_err",
    [
        (b'{"a":1,"a":2}', 400, "duplicate_key"),
        (b'{"a": NaN}', 400, "malformed_json"),
        (b"\xff\xfe", 400, "malformed_json"),
        (("[" * 60000 + "0" + "]" * 60000).encode(), 400, "json_depth"),
        (b" " * (MAX_PROCESS_BODY + 1), 413, "body_too_large"),
        (lambda ident: json.dumps({**_job(ident, name="SecretName123"), "extra": 1}).encode(), 400, "unknown_property"),
        (lambda ident: json.dumps(_job({**ident, "artifact_digest": "f" * 64}, name="SecretName123")).encode(), 422, "processor_mismatch"),
        (lambda ident: json.dumps(_job(ident, stage="match")).encode(), 422, "unsupported_capability"),
        (lambda ident: json.dumps(_job(ident, configuration={"unknown": 1})).encode(), 422, "invalid_configuration"),
        (lambda ident: json.dumps(_job(ident, configuration={"min_confidence": 1.5})).encode(), 422, "invalid_configuration"),
        (lambda ident: json.dumps(_job(ident, configuration={"min_confidence": True})).encode(), 422, "invalid_configuration"),
        (lambda ident: json.dumps(_job(ident, configuration={"min_confidence": 10**400})).encode(), 422, "invalid_configuration"),
        (lambda ident: json.dumps(_job(ident, size=2**63)).encode(), 422, "invalid_input"),
        (lambda ident: json.dumps(_job(ident, files=[{"path": "Example.mkv", "size": 10**400}])).encode(), 422, "invalid_input"),
        (lambda ident: json.dumps(_job(ident, configuration={"exclude_junk": "yes"})).encode(), 422, "invalid_configuration"),
        (lambda ident: json.dumps(_job(ident, deadline="not-a-date")).encode(), 422, "invalid_deadline"),
        (lambda ident: json.dumps(_job(ident, deadline=_deadline(-5.0))).encode(), 408, "deadline_expired"),
        (lambda ident: json.dumps(_job(ident, deadline="0001-01-01T00:00:00+23:00")).encode(), 422, "invalid_deadline"),
        (lambda ident: json.dumps(_job(ident, capabilities=[{}])).encode(), 422, "invalid_capabilities"),
        (lambda ident: json.dumps(_job(ident, name="Silver \ud800 Harbor")).encode(), 422, "invalid_input"),
        (lambda ident: json.dumps({**_job(ident), "job_id": "a" * 64 + "\n"}).encode(), 422, "invalid_binding"),
    ],
)
def test_validation_errors_and_privacy(raw_or_mutator, exp_status, exp_err):
    wp = WaypointProcessor(StubPipeline())
    raw = raw_or_mutator(wp.identity()) if callable(raw_or_mutator) else raw_or_mutator
    st, body = wp.process_raw(raw)
    assert st == exp_status and body["error"] == exp_err
    assert "SecretName123" not in json.dumps(body)


def test_pipeline_error_privacy_and_batch_isolation():
    private_name = "PrivateSyntheticTorrent999"
    wp_err = WaypointProcessor(StubPipeline(lambda row: (_ for _ in ()).throw(RuntimeError(f"boom {row['name']}"))))
    st, body = wp_err.process_raw(json.dumps(_job(wp_err.identity(), name=private_name)).encode())
    assert st == 503 and "boom" not in json.dumps(body) and private_name not in json.dumps(body)

    pipe = StubPipeline(lambda row: _pred(category="movie" if "One" in row["name"] else "game", cat_prob=0.91))
    wp = WaypointProcessor(pipe)
    ident = wp.identity()
    jobs = [
        _job(ident, name="Example.One.2020.mkv"),
        _job(ident, name="Bad.Config", configuration={"min_confidence": 2.0}),
        _job(ident, name="Expired", deadline=_deadline(-5.0)),
        {**_job(ident, name="Bad.Prop"), "bogus": 1},
        _job(ident, name="Example.Two.Game"),
    ]
    st, resp = wp.process_batch_raw(json.dumps({"contract": CONTRACT, "jobs": jobs}).encode())
    assert st == 200 and resp["contract"] == CONTRACT and resp["processor"] == ident
    assert len(pipe.batch_calls) == 1 and [r["name"] for r in pipe.batch_calls[0]] == ["Example.One.2020.mkv", "Example.Two.Game"]
    res = resp["results"]
    assert res[0]["status"] == 200 and res[0]["body"]["proposal"]["content_type"] == "movie"
    assert res[1] == {"status": 422, "body": {"error": "invalid_configuration"}}
    assert res[2] == {"status": 408, "body": {"error": "deadline_expired"}}
    assert res[3] == {"status": 400, "body": {"error": "unknown_property"}}
    assert res[4]["status"] == 200 and res[4]["body"]["proposal"]["content_type"] == "game"

    assert wp.process_batch_raw(b" " * (MAX_BATCH_BODY + 1))[0] == 413
    assert wp.process_batch_raw(json.dumps({"contract": CONTRACT, "jobs": []}).encode())[0] == 422
    assert wp.process_batch_raw(json.dumps({"contract": CONTRACT, "jobs": [jobs[0]] * 33}).encode())[0] == 422


def test_one_failing_torrent_does_not_block_its_batch():
    def resolver(row):
        if row["name"] == "Bad.Torrent":
            raise RuntimeError("synthetic failure")
        return _pred(category="movie", cat_prob=0.91)

    wp = WaypointProcessor(StubPipeline(resolver))
    jobs = [_job(wp.identity(), name=name) for name in ("Example.One.2020.mkv", "Bad.Torrent", "Example.Two.2021.mkv")]
    st, resp = wp.process_batch_raw(json.dumps({"contract": CONTRACT, "jobs": jobs}).encode())
    assert st == 200 and [r["status"] for r in resp["results"]] == [200, 503, 200]
    assert resp["results"][1]["body"] == {"error": "inference_unavailable"}
    assert wp.status()["attempts"] == 2


@pytest.mark.parametrize("slow_part", ["classify_batch", "health_status"])
def test_result_after_the_deadline_is_not_reported_as_finished(slow_part):
    wp = WaypointProcessor(StubPipeline())
    wp.identity()
    fast = getattr(wp.pipeline, slow_part)
    calls = []

    def slow(*args):
        calls.append(1)
        if slow_part == "classify_batch" or len(calls) > 2:  # the first two health checks build the job and its identity
            time.sleep(0.4)
        return fast(*args)

    setattr(wp.pipeline, slow_part, slow)
    assert wp.process_raw(json.dumps(_job(wp.identity(), deadline=_deadline(0.2))).encode()) == (408, {"error": "deadline_expired"})
    assert wp.status()["attempts"] == 0


def test_concurrency_limit_and_503_on_wait_timeout():
    entered, release, lock = threading.Event(), threading.Event(), threading.Lock()
    in_flight = max_seen = 0

    def slow(_row):
        nonlocal in_flight, max_seen
        with lock:
            in_flight += 1
            max_seen = max(max_seen, in_flight)
            if in_flight == 2:
                entered.set()
        release.wait(timeout=3.0)
        with lock:
            in_flight -= 1
        return _pred()

    wp = WaypointProcessor(StubPipeline(slow), max_concurrency=2, max_wait_seconds=0.15)
    ident, results = wp.identity(), []
    threads = [threading.Thread(target=lambda: results.append(wp.process_raw(json.dumps(_job(ident)).encode()))) for _ in range(2)]
    for t in threads:
        t.start()
    assert entered.wait(timeout=2.0)

    third_st, third_body = wp.process_raw(json.dumps(_job(ident, deadline=_deadline(0.15))).encode())
    release.set()
    for t in threads:
        t.join(timeout=2.0)
    assert max_seen == 2 and third_st == 503 and third_body["error"] == "service_busy" and [s for s, _ in results] == [200, 200]


def test_http_routes_keep_alive_auth_and_status():
    server = create_server(StubPipeline(lambda _: _pred(category="movie", cat_prob=0.93)), port=0, processor_token="secret-test-token")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            # /healthz and /v1/classify stay open without bearer token
            conn.request("GET", "/healthz")
            r = conn.getresponse()
            assert r.status == 200 and r.version == 11 and json.loads(r.read())["status"] == "ok"

            conn.request("POST", "/v1/classify", body=b'{"name":"Example.2020.mkv"}', headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            assert r.status == 200 and json.loads(r.read())["category"] == "movie"

            for path in ("/v1/manifest", "/v1/status"):
                conn.request("GET", path)
                r = conn.getresponse()
                assert r.status == 401 and r.read()

            auth = {"Authorization": "Bearer secret-test-token", "Content-Type": "application/json"}
            conn.request("GET", "/v1/manifest", headers=auth)
            manifest = json.loads(conn.getresponse().read())

            conn.request("GET", "/v1/status", headers=auth)
            st0 = json.loads(conn.getresponse().read())
            assert st0["state"] == "ready" and st0["attempts"] == 0 and st0["unique_torrents"] is None and "observed_at" not in st0["telemetry"]

            job = _job(manifest["processor"], capabilities=["classify", "extract", "language", "policy"])
            conn.request("POST", "/v1/process", body=json.dumps(job).encode(), headers=auth)
            assert json.loads(conn.getresponse().read())["outcome"] == "completed"

            conn.request("POST", "/v1/process_batch", body=json.dumps({"contract": CONTRACT, "jobs": [job, job]}).encode(), headers=auth)
            assert len(json.loads(conn.getresponse().read())["results"]) == 2

            conn.request("GET", "/v1/status", headers=auth)
            st1 = json.loads(conn.getresponse().read())
            assert st1["attempts"] == 3 and st1["outcomes"]["completed"] == 3 and st1["telemetry"]["observed_at"]
            conn.request("GET", "/v1/status", headers=auth)
            assert json.loads(conn.getresponse().read())["telemetry"]["observed_at"] == st1["telemetry"]["observed_at"]

            conn.request("POST", "/v1/feedback", body=b"{}", headers=auth)
            r = conn.getresponse()
            assert r.status == 404 and r.read()
        finally:
            conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def test_live_local_model_waypoint_end_to_end():
    lib_env = os.environ.get("ARMIGER_CORE_RS_LIB", "")
    if not lib_env or not Path(lib_env).is_file():
        pytest.skip("ARMIGER_CORE_RS_LIB not compiled in this environment")
    model_dir = artifacts.model_directory()
    if not (model_dir / "armiger_stage25_specialist_gen5.int8.onnx").is_file():
        pytest.skip("Local model directory not present")

    old_engine = os.environ.get("ARMIGER_ENGINE")
    os.environ["ARMIGER_ENGINE"] = "foundry"
    try:
        pipeline = armiger.ArmigerUltraPipeline.from_directory(model_dir, preload_catalog=False, rsi_mode="pull_only", opt_in_sharing=False, offline=True)
    finally:
        if old_engine is None:
            os.environ.pop("ARMIGER_ENGINE", None)
        else:
            os.environ["ARMIGER_ENGINE"] = old_engine

    try:
        wp = WaypointProcessor(pipeline)
        ident, caps = wp.identity(), ["classify", "extract", "language", "policy"]
        jobs = [
            _job(ident, name="Tears.of.Steel.2012.1080p.BluRay.x264-OPEN", files=[{"path": "Tears.of.Steel.2012.mkv", "size": 2_400_000_000}], capabilities=caps),
            _job(ident, name="Example.Show.S01E02.1080p.WEB-DL.x264-GRP", size=1_500_000_000, files=[{"path": "Example.Show.S01E02.mkv", "size": 1_500_000_000}], capabilities=caps),
            _job(ident, name="Tears.of.Steel.2012.1080p.mkv", files=[{"path": "Tears.of.Steel.2012.mkv.exe", "size": 2_400_000_000}], capabilities=caps, configuration={"exclude_junk": True}),
        ]
        st, resp = wp.process_batch_raw(json.dumps({"contract": CONTRACT, "jobs": jobs}).encode())
        assert st == 200 and all(item["status"] == 200 for item in resp["results"])
        r_movie, r_tv, r_trap = [item["body"] for item in resp["results"]]
        assert r_movie["outcome"] == "completed" and r_movie["proposal"]["content_type"] == "movie" and r_movie["proposal"]["extraction"]["year"] == 2012
        assert r_tv["outcome"] == "completed" and r_tv["proposal"]["content_type"] == "tv_show" and r_tv["proposal"]["extraction"]["season"] == 1 and r_tv["proposal"]["extraction"]["episodes"] == [2]
        assert r_trap["outcome"] == "excluded" and r_trap["proposal"] == {"exclusion": {"reason": "junk_or_malware", "scope": "publication"}}
    finally:
        if hasattr(pipeline, "close"):
            pipeline.close()
