# DH-Waypoint native processor endpoint

`python -m armiger serve` implements the `dh-waypoint.processor.v1` HTTP contract directly alongside `/healthz` and `POST /v1/classify`, so DH-Waypoint can talk to the Armiger container without a separate bridge container.

Endpoints served over HTTP/1.1 with keep-alive:

- `GET /v1/manifest` — processor identity, capabilities (`classify`, `extract`, `language`, `policy`), and configuration schema
- `GET /v1/status` — process instance ID, readiness state, attempt and outcome counts, and RSS telemetry
- `POST /v1/process` — evaluate a single job (up to 256 KiB)
- `POST /v1/process_batch` — evaluate 1–32 jobs in one model batch (up to 4 MiB)

## What it proposes

For each job, Armiger only proposes fields permitted by the job's requested capabilities:

- **`policy`** — publication exclusion for CSAM blocks (`csam_content`), and for honeypot traps or junk (`junk_or_malware`) when `exclude_junk` is enabled.
- **`classify`** — content type (`movie`, `tv_show`, `music`, `ebook`, `audiobook`, `comic`, `game`, `software`, `xxx`) when confidence meets `min_confidence`. Categories without a DH-Waypoint type (`course`, `unknown`) abstain.
- **`extract`** (movies and TV shows only) — title, year, `is_anime`, resolution, source, video codec, release group, plus season and episodes for TV shows.
- **`language`** (movies and TV shows only) — `metadata_claim` audio (`["en"]` for English, `[]` for non-English) and English subtitle presence.

Every reply also carries a small `trace` summary (`audio_language`, `anime`, `neural_heads`, `runtime`) and per-job timing/RSS telemetry.

## Configuration

Per-registration JSON configuration accepts two optional keys:

- `min_confidence` (number `0..1`, default `0.6`, or the value of `ARMIGER_MIN_CONFIDENCE` when valid): predictions below this threshold abstain with `low_confidence`.
- `exclude_junk` (boolean, default `false`): when `true`, honeypot traps and junk items return an `excluded` proposal (`junk_or_malware`) instead of abstaining (`unsafe_or_junk`).

## Bearer token

Set `ARMIGER_PROCESSOR_TOKEN` to require `Authorization: Bearer <token>` on `/v1/manifest`, `/v1/status`, `/v1/process`, and `/v1/process_batch` (constant-time comparison, HTTP 401 otherwise). `/healthz` and `/v1/classify` remain unchanged.

## What it never does

- It does not accept or use swarm/tracker fields from DH-Waypoint jobs; only torrent name, size, file list, and infohash are sent to the model.
- It does not inspect media payloads, delete records, or accept `/v1/feedback` pushes.
- It never includes torrent names or internal exception text in error responses or logs.
- It caps in-flight inference to 2 concurrent calls, waiting up to the job's deadline (capped at 5 s) before returning HTTP 503.
