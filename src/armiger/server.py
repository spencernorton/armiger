"""Small local HTTP interface for the standalone Ultra container."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os

from .waypoint import MAX_BATCH_BODY, MAX_PROCESS_BODY, WaypointProcessor


class _ArmigerHTTPServer(ThreadingHTTPServer):
    daemon_threads = True


def create_server(
    pipeline,
    host="127.0.0.1",
    port=8096,
    *,
    min_confidence=None,
    processor_token=None,
    max_concurrency=2,
):
    waypoint = WaypointProcessor(
        pipeline,
        min_confidence=min_confidence,
        token=processor_token,
        max_concurrency=max_concurrency,
    )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def setup(self):
            super().setup()
            self.connection.settimeout(30)

        def respond(self, status, payload, *, close=False):
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if close:
                self.close_connection = True
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self, max_bytes):
            """The request body and an error status, one of them None. Only bodies with a stated length are read."""
            try:
                length = int(self.headers.get("Content-Length") or -1)
            except ValueError:
                length = -1
            if length < 0 or "Transfer-Encoding" in self.headers:
                return None, 400
            if length > max_bytes:
                return None, 413
            raw = self.rfile.read(length)
            return (raw, None) if len(raw) == length else (None, 400)

        def do_GET(self):
            if self.path in ("/", "/healthz"):
                health_extra = pipeline.health_status() if hasattr(pipeline, "health_status") else {
                    "active_seq": int(getattr(pipeline, "active_seq", 0)),
                    "active_bundle_merkle_root": getattr(pipeline, "active_bundle_merkle_root", None),
                    "model_source": str(getattr(pipeline, "model_source", "baked_image")),
                    "last_dht_check_ts": getattr(pipeline, "last_dht_check_ts", None),
                    "sharing_status": pipeline.sharing_status() if hasattr(pipeline, "sharing_status") else None,
                }
                self.respond(200, {
                    "status": "ok",
                    "service": "armiger-ultra",
                    "classify": "/v1/classify",
                    **health_extra,
                })
                return
            if self.path in ("/v1/manifest", "/v1/status"):
                if not waypoint.check_auth(self.headers.get("Authorization")):
                    self.respond(401, {"error": "unauthorized"})
                    return
                if self.path == "/v1/manifest":
                    self.respond(200, waypoint.manifest())
                else:
                    self.respond(200, waypoint.status())
                return
            self.respond(404, {"error": "not_found"})

        def do_POST(self):
            if self.path == "/v1/classify":
                self._handle_legacy_classify()
                return
            if self.path in ("/v1/process", "/v1/process_batch"):
                if not waypoint.check_auth(self.headers.get("Authorization")):
                    self.respond(401, {"error": "unauthorized"}, close=True)
                    return
                limit = MAX_PROCESS_BODY if self.path == "/v1/process" else MAX_BATCH_BODY
                try:
                    raw, err_status = self._read_body(limit)
                except TimeoutError:
                    self.respond(408, {"error": "request_timeout"}, close=True)
                    return
                except OSError:
                    self.close_connection = True
                    return
                if err_status is not None:
                    err_code = "body_too_large" if err_status == 413 else "malformed_json"
                    self.respond(err_status, {"error": err_code}, close=True)
                    return
                if self.path == "/v1/process":
                    status, payload = waypoint.process_raw(raw)
                else:
                    status, payload = waypoint.process_batch_raw(raw)
                self.respond(status, payload)
                return
            self.respond(404, {"error": "not_found"}, close=True)

        def _handle_legacy_classify(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024 * 1024:
                    self.respond(413, {"error": "request_must_be_between_1_byte_and_1_MiB"}, close=True)
                    return
                self.connection.settimeout(15)
                raw = self.rfile.read(length)
                if len(raw) != length:
                    self.respond(400, {"error": "invalid_metadata", "detail": "Incomplete request body"}, close=True)
                    return
                item = json.loads(raw)
                if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
                    raise ValueError("Supply a JSON object with a nonempty name")
                result = pipeline.classify(item)
                self.respond(200, result.to_dict() if hasattr(result, "to_dict") else result)
            except (ValueError, TypeError, KeyError, TimeoutError) as error:
                self.respond(400, {"error": "invalid_metadata", "detail": str(error)})
            except Exception:
                self.respond(500, {"error": "classification_failed"})

        def log_message(self, fmt, *args):
            return

    server = _ArmigerHTTPServer((host, port), Handler)
    server.waypoint = waypoint
    return server


def serve(directory=None, *, host="127.0.0.1", port=8096, offline=False):
    from . import ArmigerUltraPipeline
    from .artifacts import download_model

    print("Preparing Armiger Ultra and verifying model files.", flush=True)
    model_dir = download_model(directory, offline=offline)
    pipeline = ArmigerUltraPipeline.from_directory(
        model_dir,
        preload_catalog=True,
        rsi_mode=os.environ.get("ARMIGER_DHT_RSI_MODE") or None,
        opt_in_sharing=None,
        offline=offline,
    )
    server = create_server(pipeline, host, port)
    print(f"Armiger Ultra ready on {host}:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    finally:
        if hasattr(pipeline, "stop_auto_update_poller"):
            pipeline.stop_auto_update_poller()
        server.server_close()
