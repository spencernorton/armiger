# Changelog

## 5.1.0 — 2026-12-24

- Answer the [DH-Waypoint processor protocol](docs/dh-waypoint.md) in the HTTP service itself (`GET /v1/manifest`, `GET /v1/status`, `POST /v1/process`, `POST /v1/process_batch`), so DH-Waypoint needs one Armiger container and no bridge. It proposes the category, the title, year, season and episodes, the audio language and safety exclusions. `ARMIGER_PROCESSOR_TOKEN` optionally protects these four paths. The existing endpoints are unchanged.
- Serve without PyTorch. After start-up the service holds 76 MiB of memory of its own instead of 372 MiB, it is ready in 1.3 s instead of 2.8 s, and the image is 599 MB instead of 1.9 GB. With a limit of one CPU, a typical request takes 4.6 ms instead of 89 ms. The swarm adapter now runs on NumPy; the `torch` and `ultra` extras remain for local training tools. The Rust core reads the word table's weights from the mapped model file instead of copying them into memory.
- Judge a torrent whose only file has the torrent's own name by that name once, not twice. This is how DH-Waypoint sends a single-file torrent. On 5,459 labelled torrents sent that way, the category is right for 94.6% instead of 94.1%. All other predictions are unchanged.
- Read the title of films and shows better in `plugin_trace.parsed_release`. On 5,237 labelled names that were not used to develop it, the title now equals the labelled one for 84.2%, up from 56.6%. It leaves out site prefixes, release tags and the season part, and uses the largest video's name if the torrent's name has no title.
- Read season and episode markers next to underscores or CJK letters (`星河往事S09E01-24`), with a version tag (`S01E05v2`) and with four-digit episodes: `S01E1161` was read as episode 116.
- Turn off ONNX Runtime's usage reporting to Microsoft, which its recent official Linux builds switch on by default. Set `ORT_DISABLE_TELEMETRY=0` to allow it.
- The real-container acceptance also answers a DH-Waypoint job. Model bundle 5.0.0 is unchanged.

## 5.0.3 — 2026-12-18

- Read every common season and episode style in `plugin_trace.parsed_release`, not only `SxxEyy`: `1x05`, `Ep 12`, `Episode 12`, `E05`, `Season 2`, `2nd Season`, `Season 1 Episode 5`, joined `S01E02E03`, anime numbers such as `[Group] Example Show - 04 [1080p].mkv` and `S2 - 05`, and ranges such as `(01-12)` and `EP01-16`. These names returned no `season` or `episode`, and some kept the number in `title`.
- A number without `SxxEyy` counts as an episode only when the name shows it is video (resolution, video codec, video extension or CRC tag) or the model classified the torrent as TV or anime, so an album such as `Example Artist - 21 [FLAC]` is unchanged. `season` is set only when the name gives one, so absolute numbers are returned as written.
- Stop reading a frame size such as `1920x1080` as the year 1920.
- Classification, model bundle 5.0.0 and all other `parsed_release` fields are unchanged.

## 5.0.2 — 2026-12-15

- Fix classification of a torrent whose name is empty or only whitespace. Building its sanitised title called a method that does not exist (`AnonymityGuard.sanitize_title`), so the whole batch raised `AttributeError`. The Bitmagnet and Rats Search connectors log the error and retry, so a poller that met such a torrent stopped classifying anything while that torrent was among its recent untagged torrents. Present since 4.0.0 in the default Foundry engine.
- A file whose path is `null` no longer fails Stage-2 classification when the Python API is called directly. The connectors already send an empty string.
- The real-container acceptance classifies a blank-named torrent and a torrent with an empty file path through each connector, and the pipeline tests cover blank names and empty, slash-only and null paths. Model bundle 5.0.0 is unchanged.

## 5.0.1 — 2026-12-14

- Fix a crash in the Rust featurizer when a torrent lists a file whose path is empty, or made only of slashes. Its empty file name made the sibling-prefix feature index past the end of the string, which aborted the process (`index out of bounds: the len is 0 but the index is 0`). A Bitmagnet poller that met such a torrent crashed before tagging the batch, so it picked the same torrent up again after every restart (#77). Every other input produces the same feature values as 5.0.0, and Rust unit tests now cover the empty and the unchanged cases. Model bundle 5.0.0 is unchanged.

## [5.0.0] - 2026-12-09

- **Armiger Ultra `v5.0.0` (Foundry Gen-5):** Ship zero-dependency Rust `mmap` + RFC 1951 DEFLATE `MIDX0003` reader (`midx_v3.rs`, `midx_mmap_v3.py`), Stage-2.5 Hard-Slice Conditional Specialist (`3.55 MB` Static-INT8 DeepSets + 3-layer Transformer, `+0.014 ms/row` amortized), Rust Plane-0 + 40-D file-tree geometry, Cert-2-exact Audio `P(x)` v4.5 (`262K` Char-WB + 3-seed AudioPxNet + 84-D Audio-Meta), Multi-Head Anime Gate (`284 KB` AniDB-35K hash table), train-calibrated Static QOperator INT8 (`0.0000000000` `B1`-vs-`B32` batch invariance), additive `parsed_release` / `trust_flags` / `conformal_set` / `certainty_tier`, and decoupled `14.8 KB` `grab_outcome_priors_v5.json` (`30.2 MB` active weights across 18 files).
- **Zero-False-Merge 6-Stage MMGL v4.5 inside `512 MiB`:** `15/15` adversarial homonyms vetoed (`0.00%` FP), `1,283/1,283` (`100.0%`) MediaInfo Tier-A year consistency, and **`+0.49 MiB`** incremental RAM (`119.44 MiB` total 6-stage steady anon vs `+273.02 MiB` Python catalog — `557x` less incremental RAM, `0` OOMs).
- **Verified Zero-Regression Accuracy & Safety:** Sealed `cal_c` (`N=1,820`) Cat-11 `94.51%`, Clean-10 `95.86%`, `unknown` `64.56%` (`+8.11 pp` vs `v4.0.0`), Audio `P(x)` `89.35%` (`+3.05 pp`, `p=0.0125`), Anime F1 `90.48%` (`+5.48 pp`), `xxx -> media` leaks `3` (`-62.5%` vs `v3.18.0`); sealed `R35-live` (`N=1,197`) Cat-11 `95.24%` (`0` adult leaks); MediaInfo ground truth (`N=3,899`) `99.82%` Cat-11 / `98.46%` Audio `P(x)`; strictly post-freeze `R36-live` Audio `P(x)` `+5.10 pp` and `R37-live` Cat-11 `+1.78 pp` / Clean-10 `+1.97 pp`.
- Add four `v5.0.0` multi-generation evolution, accuracy/MMGL, capability matrix, and shipped scorecard visuals (`docs/assets/chart1_v500_*.png`..`chart4_v500_*.png`) and retain full backward compatibility for `ArmigerStandaloneONNX` (`armiger.int8.onnx`).

## 4.0.0

- Introduce **Armiger Foundry Gen-4 (`v4.0.0`)** (`armiger-ultra-4.0.0-foundry-rust-potion-slex131k-int8` on `NorviTech/armiger-ultra` at `a0531ea49518683193ce592c06dc4507605179d9` and `NorviTech/armiger` at `5be5d8b84f81349174d9bc04549f233f4aa69fc1`), replacing the ~310 MB FP32 ensemble with a **`26.1 MB` (`26,129,076` B)** 15-file 4-stage INT8/Rust + ONNX runtime (`12x` smaller on disk, `0` `.pkl`, `0` PyTorch runtime calls in the Foundry Gen-4 engine).
- Ship the zero-dependency Rust featurizer & pruned `16.2 MiB` (`17.0 MB`) INT8 Potion-128M Unigram library (`src/armiger/rust/armiger_core_rs/`) compiled natively for Linux `amd64` and `arm64` in `examples/Dockerfile` (with `ARMIGER_ENGINE=foundry` active by default in Docker), paired with `src/armiger/foundry/` (`ArmigerFoundryGen4Runtime`, `V4Gen4UltraPipelineAdapter`), local fail-closed Safety Tier-2 v6 (`safety_plane0_v319.py`, `safety_tier2_v6_local.onnx`), and Policy-2 v4 malware-trap defense (`policy2_rider_v3.onnx`).
- Verified across strictly post-freeze `R35-live` (`N=1,200`, `1,197` resolved 3-provider LOTO: `94.82%` Cat-11 [`+1.67 pp`, `p=0.0045`], `96.83%` Clean-10, `93.21%` Audio `P(x)` [`+1.79 pp`]), strict OOS `cal_c` (`N=1,820`: `94.29%` Cat-11 [`+1.16 pp`], `98.35%` Junk), `26,000`-item live shadow blind audit (`230` vs `163` wins, `p=0.00085`, `1,320` vs `539` Policy-2 traps), 2-hour Zen 2 soak (`15/15` gates PASS, `104.8 MiB` max anon, `-0.49 MiB/active-hr` drift, `2.28 ms/row` B32), and 16-hour continuous production (`1,802,994` attempts / `847,242` completed at `106.2 MiB` RAM [`-70.1%`] and `5.93 ms` latency [`2.78x` faster], `0` OOMs).
- Add four `v4.0.0` evaluation, telemetry, soak, and architecture/verification figures (`docs/assets/chart1_v400_*.png`..`chart4_v400_*.png`), retain full backward compatibility for `ArmigerStandaloneONNX` (`armiger.int8.onnx`), CSAM revocation tombstones, passkey title sanitization, swarm viability (`unknown_cold` on empty swarm), and `ingest_to_dht_db`, and keep pinned `spencernorton/Armiger-Connectors` `v1.2.10` (`99dcc59b8e733b4063bf09f61bcb80b73e802bd1`) in `examples/Dockerfile`.

## 3.18.0

- Promote pure-ML 4-plane ONNX model bundle `3.18.0` (`armiger-ultra-3.18.0-rc6-v4-mmgl-v2-onnx-fp32`, master SHA-256 `97f93fb71c8aa4a8067a2f5c3138ae9f5f93f153ce3b82d60ace933f05eb96ef` on `NorviTech/armiger-ultra` at `24298733e81d8237e30f93f716135a6a5812e359` and `NorviTech/armiger` at `2a20e72df644f6fee0872cfee17b85d79cfa2c4d`, DHT `seq=41` / `seq=3018`), pinning `armiger_ultra.fp32.onnx` (`31,727,281` B, `sha256=f67bf4fd05a4288733820163a93ee4cd4629defd7c6ceeabd7f0bc8ded9c4e93`), `armiger.int8.onnx` (`8,232,221` B, `sha256=6eb60a01939cb6c655af31f64e14598bfe94acd5041dac0e3f04c699f9e49efb`), unified `32K` SentencePiece Unigram `vocab.json` (`993,823` B), `calibration.json` (`78,603` B), and `config.json` (`6,921` B).
- Remove all remaining post-processing torrent-title rules (`0` `.pkl`, `0` PyTorch runtime imports, `0` title rules) while improving unseen live accuracy across all `5` zero-overlap holdouts (`R26` + `R28`–`R32-live`, `N = 20,831`; pooled `442` vs `289` wins, `p = 1.7e-8`; `R32-live` `Unified Prod +1.45 pp`, `Anime +2.09 pp`, `Audio Strict P(x) +1.94 pp`, `Unknown +16.95 pp`, `Title Span +11.61 pp`; pooled `XXX` leaks cut `-50%`).
- Ship `armiger_v4_runtime.py`, hardened Policy-2 APK/creative-media dropper traps in `canonical_views.py` (`190/190` red-team canaries, `60/60` droppers), fix portable `V3161_BUNDLE` resolution in `safety_plane0_v317.py`, and publish updated multi-release progression, live production runtime, 2-hour Zen 2 soak, and safety certification figures (`docs/assets/chart1_v318_*.png`..`chart4_v318_*.png`).

## 3.17.0

- Promote clean-sheet 4-plane hybrid model bundle `3.17.0` (`v3.17.0-rc3`, `root_sha = 181b4712311ba49f59e0aa0f0d97a4ea574568adeb0b7fedc2f237b6090fb1fd` on `NorviTech/armiger-ultra` at `13e972ac637debf07979dc0ac4268367e562c5f1` and `NorviTech/armiger` at `ec64feb9a3ba531114ffb8aeee75b8ae55f3c9df`, DHT `seq=40` / `seq=3017`), pinning `armiger_ultra.fp32.onnx` (`28,580,490` B, `sha256=d77547768dd293d3630ea1bda802db272221f2499222e4464f642564c9344cbe`), `armiger.int8.onnx` (`7,371,593` B, `sha256=89a59815e6fa4596608036fd4910798aa41122493fa5f229758c72038d6f15c6`), unified 32K SentencePiece Unigram + extension `vocab.json` (`993,823` B), `calibration.json` (`78,603` B), and `config.json` (`6,633` B).
- Include the clean-sheet `v3.17.0` runtime and Stage-1 ONNX compatibility bridge (`v317_stage1_bridge.py`, `armiger_v317_runtime.py`, `featurizer_v317.py`, `tokenizer_v317.py`, `canonical_views.py`, `audio_features_p.py`, `authority_v317.py`, `hashed_lex_v317.py`, `safety_plane0_v317.py`) and updated `R26-live` / `R27-live` / `7`-suite / BitAgent live production cutover verification figures (`docs/assets/chart1_v317_*.png`..`chart4_v317_*.png`).
- Keep pinned `spencernorton/Armiger-Connectors` `v1.2.10` (`99dcc59b8e733b4063bf09f61bcb80b73e802bd1`) in `examples/Dockerfile`.

## 3.15.4

- Promote model bundle `3.15.4` (`v5.4-pareto` on `NorviTech/armiger-ultra` at `e47d3ee7d2f05a41c993814968b8d9a9a4042f63` and `NorviTech/armiger` at `0fd371b31c43bb1284c85e52efcee8f34bf10bc0`, DHT `seq=39` / `seq=3016`), pinning updated `armiger_ultra.fp32.onnx` (`33,861,027` B), `armiger.int8.onnx` (`8,877,572` B), `calibration.json`, and `config.json`.
- Keep pinned `spencernorton/Armiger-Connectors` `v1.2.10` (`99dcc59b8e733b4063bf09f61bcb80b73e802bd1`) in `examples/Dockerfile`.

## 3.13.2

- Pin `spencernorton/Armiger-Connectors` `v1.2.10` (`99dcc59b8e733b4063bf09f61bcb80b73e802bd1`) in `examples/Dockerfile`. The Bitmagnet `/torznab` proxy now runs unclassified release rescue on ID-based searches (`imdbid`, `tmdbid`, `tvdbid`) by resolving canonical titles through Bitmagnet's GraphQL `content.search` with a bounded 24-hour cache, keeping linked items first and enforcing requested `season`/`ep` filters ([Armiger-Connectors#26](https://github.com/spencernorton/Armiger-Connectors/pull/26), [Armiger-Connectors#20](https://github.com/spencernorton/Armiger-Connectors/issues/20)). Model bundle 3.12.0 is unchanged.

## 3.13.1

- Pin `spencernorton/Armiger-Connectors` `v1.2.9` (`eadc6c40b62473e2ee7ce0def542ee539b0a5f60`) in `examples/Dockerfile`. The Bitmagnet poller's `contentType` repair now queries one `armiger-*` tag per request instead of one OR across all ten, which never returned on very large catalogs ([Armiger-Connectors#20](https://github.com/spencernorton/Armiger-Connectors/issues/20)). A failed repair no longer skips classification in the same cycle.
- Add `BITMAGNET_GRAPHQL_TIMEOUT_SECONDS` (default `10`) for catalogs where Postgres needs longer than 10 seconds per GraphQL query. Model bundle 3.12.0 is unchanged.

## 3.13.0

- Update the pinned model bundle to `3.12.0` (`v3.0-gold-r13.13` on `NorviTech/armiger-ultra` at `41cb0db4c3dfce2e3866fb67d414f0ca7026af2a`, DHT `seq=15` / `seq=3015`), refreshing `config.json` (`sha256=e3133bf37b9bafb34bbf8ff240c8562c2a1063aabadf6df6460c80d8046aae06`) and regenerating the benchmark and README overview figures.

Historical entries below preserve earlier announcements. Their numerical, timing, privacy and safety wording is qualified by the current [evaluation status](docs/evaluation.md) and [resource/prediction limits](docs/resources.md); it is not current-release validation.

## 3.12.2

- Clarify model-file size versus working RAM and the distinct runtime paths. Describe audio-language, junk and availability outputs as metadata estimates, with no payload-safety guarantee.
- Withdraw current benchmark promotion pending reconciliation of displayed model/cohort values and their receipts. Preserve historical data and graphics; this change introduces no new evaluation or model qualification.
- Correct stale model-file sizes and require an explicit update-channel choice in setup instructions. Model bundle3.11.0 and inference behavior are unchanged.

## 3.12.1

- Model bundle remains `3.11.0` (`v3.0-gold-r13.11`, DHT `seq=14` / `seq=3014`) unchanged. Require an explicit model update channel: set `ARMIGER_UPDATE_CHANNEL` to `dht` (DHT peer-wire first, Hugging Face webseed fallback), `hf` (Hugging Face webseed), or `off`. Background updating no longer starts without a channel; health output reports `update_channel` (`not_configured` when unset). The legacy `ARMIGER_DHT_AUTO_UPDATE` switch still maps to `dht`/`off`, and Docker Compose examples now require the variable to be set.

## 3.11.0

- Update the pinned model bundle to `3.11.0` (`v3.0-gold-r13.11` on `NorviTech/armiger-ultra` at `1ac1b682f36a6d371aef2a9183aef032a19be98f`, DHT `seq=14` / `seq=3014`), enforcing zero train-split regex-only tokens (`0` zero-train tokens across `3,810` regex tokens), eliminating post-hoc evaluation overrides by integrating runtime post-catalog resolution into `r13_8_combiner_runtime.py`, and retraining the GPU 255-dim `ResidualCombinerNet` (`r13_8_combiner.pkl` `sha256=7d055151ee403fa766cc0e4b72812870ca11dde6e357cc98636989c484e6e848`) on the conserved Gold neural backbone (`97.29%` Clean v3 9-category Macro-F1, `92.70%` strictly disjoint Fresh Balanced 1,000 Macro-F1, `88.78%` Gold Val Macro-F1, and `81.86%` Gold Test Macro-F1).
- Sync `calibration.json` (`sha256=27d04c6e0832b7f8bce3d9564497d85f6cca7bf4c90895c07bc8417c243f64ef`) and `config.json` (`sha256=87d3255383f800023bde1d596dbd85dd4d23098c30945213623ee24d4d71911d`) bundle manifests, and refresh the canonical evaluation and overview charts.

## 3.10.0

- Update the pinned model bundle to `3.10.0` (`v3.0-gold-r13.10` on `NorviTech/armiger-ultra` at `b9f70a0448fc98f4113126552f46bbd42eaecf0e`, DHT `seq=13` / `seq=3013`), eliminating curated validation stems (`CURATED_CANONICAL_STEMS = {}`), recovering `Suite 2 (W5A)` title span extraction (`71.89%` exact-row, `0.00pp` drift vs `R13.7`), and achieving `97.29%` Clean v3 9-category Macro-F1 (`N=1,355`, 9/9 categories `>= 95.45%` F1).
- Sync `calibration.json` and `config.json` bundle manifests (`r13_6_lang_llr.json` + `r13_2_audio_language_guard.py` audio-guard bundle parity), and refresh the canonical evaluation and overview charts (`93.32%` 10-class category accuracy, `87.50%` video slice, `86.86%` title matching, `91.54%` byte-verified speech / `95.00%` file-tree).

## 3.8.2

- Explain the local classifier, optional Ultra pipeline and integration outputs with a README architecture diagram. Model bundle 3.8.0 is unchanged.

## 3.8.1

- Pin `spencernorton/Armiger-Connectors` `v1.2.7` (`283f4461c18f2b873460c4cde8f43d03ac4e3c03`) in `examples/Dockerfile` so published `ghcr.io/spencernorton/armiger:3.8.1` and `:latest` images include Bitmagnet `POST /import` `contentType` hint writeback, Torznab `Unknown` (`8000`) category promotion and `tvsearch`/`movie` category rescue, hardened `repair_unknown_content_types` pagination, and bounded JSON request validation.
- Support `"int8"`, `"armiger"`, and `"fp32"` variant aliases in `armiger.artifacts.download_model` and `python -m armiger` CLI commands, and preserve single-file `extension`/`ext` hints in `encode_torrent_features` and `_file_tree_structural_override`.
- Verify `examples/Dockerfile` and `docs/bitmagnet-configuration.md` connector pins in `ci/release_contract.py`, and exercise live Bitmagnet `/import` `contentType` writeback and Torznab category rescue in `ci/runtime_acceptance.py`.

## 3.8.0

- Update the pinned model bundle to `3.8.0` (`v3.0-gold-r13.8` on `NorviTech/armiger-ultra` at `7de69d7a94def2425e7d873aff7df1c041ab03da`, DHT `seq=12` / `seq=3012`), sync the `v3.8.0` `calibration.json` parameters and bundle plugin manifests, and refresh the canonical evaluation and overview charts (`91.87%` 10-class category accuracy, `85.08%` video slice, `84.44%` title matching, `90.20%` byte-verified speech).

## 3.4.1

- Fix `Permission denied` on fresh Bitmagnet and Rats Search connector startup by restoring searchable permissions on bundled connector and model directories while keeping downloaded files read-only (#48).
- Verify both connector scripts and every bundled Ultra model file as the non-root runtime user during image builds. Update all supported Compose setups to the corrected image.

## 3.4.0

- Update the pinned model bundle to `3.4.0` (`v3.0-gold-r13.4` on `NorviTech/armiger-ultra` at `43c4a795e1a2e55826478b4b57ff7c95e3c77730`, DHT `seq=9` / `seq=3009`), sync the `v3.4.0` `calibration.json` parameters and bundle plugin manifests, and refresh the canonical evaluation and overview charts (`91.87%` 10-class category accuracy, `85.08%` video slice, `84.44%` title matching, `90.20%` byte-verified speech).

## 3.3.4

- Pin `spencernorton/Armiger-Connectors` `9b00089a06df24497e45d2f2144eb14a1bb03ac2` (`v1.2.5`) in `examples/Dockerfile` to emit canonical human-readable Bitmagnet swarm viability tags (`armiger-viability-alive-viable`, `armiger-viability-degraded`, `armiger-viability-stalled`, `armiger-viability-dead`, `armiger-viability-unknown-cold`) and automatically migrate and remove legacy hash-truncated viability tags (`armiger-viability-dea-c24281f7`, `armiger-viability-deg-7c170f8b`, `armiger-viability-sus-cdc9d2c6`) on startup (`#42`).

## 3.3.3

- Pin `NorviTech/armiger-ultra` revision `18ef5418b3858ee4f70c137540febb5343b8754e` with canonical BEP 46 `.torrent` metadata and `zero_cue_catalog.sqlite.zlib` webseed assets, fix package-qualified import and webseed transfer budget in `verify_dht.py`, accept unsorted KRPC framing keys (`bdecode_krpc`) from Mainline `libtorrent` routers, and prioritize responsive Mainline DHT bootstrap routers.

## 3.3.2

- Update the pinned model bundle to `3.3.0` (`v3.0-gold-r13.3` on `NorviTech/armiger-ultra`), refresh the canonical evaluation and overview charts, publish `ghcr.io/spencernorton/armiger-ultra` tags, and expose `ARMIGER_DHT_AUTO_UPDATE` in the Docker and Compose setups.

## 3.3.1

- Paginate the Bitmagnet poller across multi-batch 60-second crawl flushes (`#37`), expose `BITMAGNET_POLL_SECONDS` and `BITMAGNET_BATCH_SIZE` in the full Bitmagnet Compose file, and document Portainer stack setup and crawler scaling.

## 3.3.0

- Background BEP 44/46 auto-update polling, verified runtime overlay hot-swap, and opt-in contribution push.

## 3.2.1

- Fix Torznab XML filtering when upstream indexers such as Prowlarr send numeric file counts in the `files` attribute.

## 3.2.0

- Prebuilt Armiger images with the verified Ultra model for x86-64 and ARM64, plus a pinned Rats Search backend image.
- Ready-to-run fresh Compose setups without cloning, building or required environment files.
- Standalone Ultra HTTP classification service.

## 3.1.0

- Installable Python package with verified, pinned model downloads and offline loading.
- Consolidated documentation and prominent Ultra, Bitmagnet and Rats Search setup paths.
- Unified tests and installed-wheel verification.

Model weights remain at version 3.0.0. Historical details are in [GitHub Releases](https://github.com/spencernorton/armiger/releases).
