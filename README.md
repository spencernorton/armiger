<h1 align="center">Armiger</h1>

<p align="center">
  <a href="https://norvitech.com/ai-models/#armiger"><img alt="Armiger on NorviTech" src="https://img.shields.io/badge/NorviTech-Suite-FD8024.svg"></a>
  <a href="https://github.com/spencernorton/armiger/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/spencernorton/armiger/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/spencernorton/armiger/releases"><img alt="Latest release" src="https://img.shields.io/github/v/release/spencernorton/armiger?label=release"></a>
  <a href="https://huggingface.co/NorviTech/armiger-ultra"><img alt="Hugging Face models" src="https://img.shields.io/badge/Hugging_Face-models-FFD21E.svg?logo=huggingface&amp;logoColor=black"></a>
  <a href="LICENSE"><img alt="Apache-2.0 licence" src="https://img.shields.io/badge/licence-Apache--2.0-blue.svg"></a>
  <a href="https://buy.stripe.com/8x26oH2U44f65TRe574wM04"><img alt="Donate via Stripe" src="https://img.shields.io/badge/donate-Stripe-635bff.svg?logo=stripe&amp;logoColor=white"></a>
</p>

Armiger helps Bitmagnet and Rats Search label torrents by type and language, using names and file lists. **Armiger Ultra** also adds title matching, metadata-based audio-language estimates and download-availability scores. It runs on a CPU; no GPU or paid API is required.

The latest published [comparison charts](#comparison-charts) are available below with their [evaluation scope and provenance notes](docs/evaluation.md).

```mermaid
flowchart LR
    Input[Names and file lists] --> Model[Local ONNX classifier]
    Model --> Labels[Type and language predictions]
    Labels --> Ultra[Optional Ultra pipeline]
    Catalog[(Local reference catalogue)] --> Ultra
    Ultra --> Output[Labels and matched metadata]
    Labels --> Output
    Output --> Use[Python API, HTTP or connectors]
```

Names and metadata go in; labels and optional catalogue matches come out. The
classifier runs locally and does not download or inspect media payloads.

## Choose your setup

1. **[Bitmagnet + Armiger Ultra](examples/bitmagnet/README.md)** — set up Bitmagnet + Armiger Ultra, filter via the Torznab proxy (`:8097`), browse `armiger-*` tags, and configure all environment variables.
2. **[Rats Search + Armiger Ultra](examples/rats-search/README.md)** — classify items in Rats Search.
3. **[Standalone Armiger Ultra](docs/quickstart.md)** — run the ready-made Armiger container on its own.

Choose one guide. The Docker setups include Armiger Ultra, so you do **not** need to install the standalone version first. Both integration guides start with a fresh, all-in-one installation. Save the Compose file from your guide, choose `ARMIGER_UPDATE_CHANNEL=dht`, `hf` or `off`, and run `docker compose up -d`; no source build or Python installation is needed.

## What Armiger does

Armiger reads names, file paths, sizes and optional swarm counters. It predicts content type, language, subtitle availability and other metadata. Ultra combines those predictions with its catalog and additional checks.

It does not inspect media payloads. Metadata predictions can be wrong and do not prove that a download is safe. See [evaluation and limitations](docs/evaluation.md) for measured results and label coverage. Sharing is off by default.

Armiger Ultra **v4.0.0 (Foundry Gen-4)** uses **`26.1 MB` (`26,129,076` bytes)** of active 4-stage INT8/Rust + ONNX weights across 15 files (`12x` smaller than `v3.18.0`'s ~310 MB bundle) — observed live across `1,802,994` review attempts (`847,242` completed) at **`106.2 MiB`** steady container RAM (`20.7%` of a `512 MiB` limit, `-70.1%` vs `v3.18.0`'s `355.4 MiB`) and **`5.93 ms`** live inference latency (`2.78x` faster than `v3.18.0`'s `16.51 ms`; `0` OOMs, `0` restarts). The multi-arch Docker image (`ghcr.io/spencernorton/armiger:4.0.0`, Linux x86-64 and ARM64) ships the compiled Rust core (`libarmiger_core_rs.so`) with Foundry Gen-4 active by default; standalone Python wheel installs retain `ArmigerStandaloneONNX` (`8.2 MB` INT8) and legacy ONNX fallback until the included Rust crate (`src/armiger/rust/armiger_core_rs`) is compiled. File sizes alone do not establish working RAM on every host; see [resources and measurement scope](docs/resources.md).

## Comparison charts

### Armiger Ultra v4.0.0 (Foundry Gen-4: Rust + INT8 Potion-128M + 131K Sparse Lexical) vs `v3.18.0`

![Armiger Ultra v4.0.0 vs v3.18.0 Sealed Holdouts and Live Shadow Audit](docs/assets/chart1_v400_vs_v318_accuracy_and_shadow.png)

![Armiger Ultra v4.0.0 Multi-Generation Live Production Footprint and Speed](docs/assets/chart2_v400_live_production_progression.png)

![Armiger Ultra v4.0.0 2-Hour Zen 2 Soak Telemetry](docs/assets/chart3_v400_zen2_2h_soak_telemetry.png)

![Armiger Ultra v4.0.0 Foundry Architecture and Safety Certifications](docs/assets/chart4_v400_architecture_and_safety_certs.png)

### Archived historical comparison figures

**Latest published figures — provenance under review.** These archived charts
retain their original model labels and scores. Their displayed values and
vector-based source records still need reconciliation; they do not establish
verified current-release performance. [Evaluation notes](docs/evaluation.md)
explain the model, cohort and receipt differences.

![Latest published Armiger Ultra comparison with cloud teacher models across six dimensions; provenance under review](docs/assets/armiger_vs_llms_overall_and_6dims.png)

Cloud teacher comparisons use separate common-support and swarm cohorts;
panel-specific sample counts and metrics must remain separate.

![Latest published Armiger Ultra comparison with open-source torrent classifiers and parsers; provenance under review](docs/assets/armiger_vs_torrent_classifiers_6dims.png)

Classifier and parser comparisons include catalogue, language and metadata
screening tasks. These hybrid results do not measure standalone INT8 accuracy
or payload safety. [Source records and archived figures](docs/evaluation.md).

## More information

- [Armiger on NorviTech](https://norvitech.com/ai-models/#armiger)
- [Armiger Ultra settings for Bitmagnet](docs/bitmagnet-configuration.md)
- [Python API and component reference](docs/reference.md)
- [Optional distributed updates](docs/distributed-updates.md)
- [Other integrations](https://github.com/spencernorton/Armiger-Connectors) — DH-Waypoint, Torznab and Arr.
- [Help and bug reports](https://github.com/spencernorton/armiger/issues) · [Contributing](.github/CONTRIBUTING.md) · [Security reporting](.github/SECURITY.md)

Library **4.0.0** uses model bundle **4.0.0** (Foundry Gen-4). The Docker image includes verified model files. Python installs download them from a fixed [Hugging Face](https://huggingface.co/NorviTech/armiger-ultra) revision and verify them before use. Apache-2.0: [license](LICENSE), [notices](NOTICE), [use policy](.github/LEGAL.md).

---

<p align="center">
  <a href="https://norvitech.com"><img alt="Part of the NorviTech Suite — open-source apps for the Linux desktop and the self-hosted stack" src="https://norvitech.com/assets/banner.svg" width="640"></a>
</p>

<p align="center">
  <a href="https://github.com/spencernorton/helios">Helios</a> ·
  <a href="https://github.com/spencernorton/DH-Waypoint">DH-Waypoint</a> ·
  <a href="https://github.com/spencernorton/armiger">Armiger</a> ·
  <a href="https://github.com/spencernorton/xnote">XNote</a> ·
  <a href="https://github.com/spencernorton/xnote-placement">XNote Placement</a> ·
  <a href="https://github.com/spencernorton/snipsnap">SnipSnap</a> ·
  <a href="https://github.com/spencernorton/conductor">Conductor</a> ·
  <a href="https://github.com/spencernorton/norvi-os">NorviOS</a> ·
  <a href="https://github.com/spencernorton/indigo">Indigo</a> ·
  <a href="https://github.com/spencernorton/roadtrack">Road Track</a> ·
  <a href="https://norvitech.com">norvitech.com</a>
</p>
