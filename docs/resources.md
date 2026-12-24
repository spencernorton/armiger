# Resources and measurement scope

## The HTTP service in 5.1.0

Both versions ran with the published container command on the same x86-64 host,
limited to one CPU and 512 MiB. "Own memory" is the container's anonymous memory.
The rest is cached files, which the kernel can drop.

| | 5.0.3 | 5.1.0 |
| --- | ---: | ---: |
| Image | 1.9 GB | 599 MB |
| Ready after | 2.8 s | 1.3 s |
| Own memory after start-up | 372 MiB | 76 MiB |
| Own memory after 18,000 requests | 369 MiB | 79 MiB |
| Highest total, cached files included | 512 MiB (the limit) | 235 MiB |
| Typical request, two clients at once | 89 ms | 4.6 ms |

## Armiger Ultra v5.0.0 (Foundry Gen-5) Resource Envelope

- **Active weights:** **`30.2 MB`** (`30,171,740` bytes across `18` active files, excluding optional `.midx` catalog — `21.1x` smaller than `v3.11` and `7.0x` smaller than `v3.18.0`).
- **4-stage (`512 MiB / 1-vCPU` Docker soak):** **`118.95 MiB`** steady anon RAM (`145.03 MiB` peak, `-5.32 MiB` drift, `0` OOMs, `0 B` RSS growth across `4,096` unique 64-file rows), `2.17 ms/row` B16, `2.69 ms` p50, `7.01 ms` p95.
- **Full 6-stage MMGL (`512 MiB / 1-vCPU` Docker soak, Rust `mmap` `MIDX0003`):** **`119.44 MiB`** steady anon RAM (**`+0.49 MiB`** over 4-stage vs `+273.02 MiB` Python — `557x` less incremental RAM; `175.07 MiB` peak, `-5.18 MiB` drift, `0` OOMs), `3.64 ms/row` B16, `2.86 ms` p50, `12.27 ms` p95.

## Model files and working memory

Model bundle 4.0.0 (Foundry Gen-4) ships **`26.1 MB` (`26,129,076` bytes)** of active 4-stage INT8/Rust + ONNX weights across 15 files (`potion_gen4_int8.pidx` `17.0 MB`, `armiger_meta_refiner_gen4.onnx` `2.7 MB`, `armiger_core_tier1_gen4.int8.onnx` `1.7 MB`, `slex_core_rc2.npz` `1.6 MB`, `armiger_core_tier0_gen4.int8.onnx` `1.4 MB`, plus Audio `P(x)`, Safety v6, and Policy-2 v4 files) and retains the legacy standalone ONNX files below for backward compatibility. MB means decimal bytes;
GiB means 1,073,741,824 bytes. File sizes are not RAM requirements.

| File | Bytes | Rounded file size |
| --- | ---: | ---: |
| `armiger.int8.onnx` | 8,232,221 | 8.2 MB |
| `armiger_ultra.fp32.onnx` | 31,727,281 | 31.7 MB |

Sizes and checksums are recorded in the [pinned model manifest](../src/armiger/model_manifest.json).
The INT8 file's name and the small neural network do not establish a tiny
whole-process memory footprint.

There are different execution paths:

- **Standalone ONNX:** the `ArmigerStandaloneONNX` interface performs neural
  inference and its associated output processing. It omits the Ultra catalogue
  and swarm components. Its current-release working RAM has not been established
  by a resource benchmark in this repository.
- **GitHub Ultra package:** `ArmigerUltraPipeline` adds the packaged catalogue,
  calibration, metadata rules and optional swarm components. Selecting INT8
  retains those components; it does not select the standalone interface.
- **Complete released SDK:** directly loading the fuller Hugging Face SDK
  snapshot with its additional authority indexes and policy modules is a separate
  integration. The GitHub package's eight-file model manifest is not a manifest
  of that entire SDK. Equal neural weight versions do not establish full policy
  or output parity between these paths.

A Linux x86-64 Zen 2 single-worker container running **Armiger Ultra v4.0.0 (Foundry Gen-4)** was observed over a 16-hour continuous live run (`1,802,994` review attempts, `847,242` completed) at **`106.2 MiB`** steady container memory (`20.7%` of a `512 MiB` limit, `-70.1%` vs `v3.18.0`'s `355.4 MiB`) and **`5.93 ms`** live inference latency (`2.78x` faster than `v3.18.0`'s `16.51 ms`; `0` OOMs, `0` restarts), alongside a 2-hour interleaved soak (`817,668` rows) at `104.8 MiB` max anonymous memory (`-0.49 MiB/active-hr` drift) and `2.28 ms/row` B32 throughput. The multi-arch Docker image (`ghcr.io/spencernorton/armiger:4.0.0`) compiles `libarmiger_core_rs.so` for Linux x86-64 and ARM64 and activates Foundry Gen-4 by default; bare Python wheel installs retain legacy ONNX fallback until the included Rust crate (`src/armiger/rust/armiger_core_rs`) is compiled. Previously, a Linux x86-64 CPU service using the complete R13.11 SDK was observed on
2026-11-02 with one persistent worker, both FP32/INT8 sessions used, and an
integration adapter that clears request-only caches. During a 628.8-second
observation with 4,301 natural classification attempts, whole-container memory
was 2,231,607,296–2,250,448,896 bytes (about 2.1 GiB). Its configured limit was
4 GiB. This is one deployment observation, not a minimum requirement, a memory
benchmark of the standalone/GitHub Ultra interfaces, or a guarantee for other
batches, versions or integrations. The observation records resources and
completion, not classification accuracy. Measure the actual path you deploy.

ONNX execution buffers, loaded sessions, Python objects, reference data and
optional libraries all contribute to working memory. Allow additional resources
for Bitmagnet, Rats Search, their databases and the host OS.

## Timing and cost

No current-release end-to-end CPU/GPU latency or throughput guarantee is made.
The `0.21 ms/item` GPU headline lacks enough published hardware, batch, model
and timing scope to reproduce it and is not endorsed here. Neural-kernel timing, full policy processing, connector work
and HTTP round trips are different measurements.

The committed M4 Pro timing receipt is a historical measurement on the model
hashes it names. Those hashes differ from model bundle 4.0.0; relabelling that
timing as a new release does not remeasure it. Historical API prices and local
cost estimates are not current price quotes or measured total ownership costs.
See [evaluation status](evaluation.md).

## Prediction boundaries

Classification reads names, file lists and supplied counters. Audio/subtitle,
junk, adult-content and honeypot outputs are metadata estimates or policy flags.
They do not inspect media payloads, scan executable contents, certify English
speech, establish lawful content or guarantee a safe or available download.
An optional connector may separately inspect an already downloaded file with
`ffprobe`; that is a different operation with its own evidence requirements.
Cryptographic checks establish the origin/integrity of update data, not model
accuracy or payload safety. Sharing is optional; see the documented
[privacy limits](distributed-updates.md).
