## Armiger Ultra v5.0.0 (Foundry Gen-5) Verification Summary

- **Sealed `unbiased_cal_c` (`N = 1,820`):** Cat-11 **`94.51%`** (`+1.38 pp` vs `v3.18.0`, `+0.39 pp` vs `v4.0.0`), Clean-10 **`95.86%`**, `unknown` **`64.56%`** (`+8.11 pp` vs `v4.0.0`), binary Audio `P(x)` **`89.35%`** (`+3.05 pp` vs `v4.0.0`, `p = 0.0125`), Anime F1 **`90.48%`** (`+5.48 pp` vs `v4.0.0`), Adult F1 **`97.01%`**, `xxx -> media` leaks **`3`** (`-62.5%` vs `v3.18.0`'s `8`).
- **Sealed `R35-live` (`N = 1,197`):** Cat-11 **`95.24%`** (`+2.09 pp` vs `v3.18.0`), Clean-10 **`97.36%`**, Anime F1 **`87.88%`** (`+5.91 pp` vs `v4.0.0`), `xxx -> media` leaks **`0`**.
- **Strictly post-freeze 3-provider LOTO:** `R36-live` (`v4.5.0` vs `v4.0.0`, `N = 398`): Audio `P(x)` **`+5.10 pp`** (`89.80% -> 94.90%`, `6W/1L`); `R37-live` (`v5.0.0` vs `v4.0.0`, `N = 395`): Cat-11 **`+1.78 pp`** (`17W/10L`), Clean-10 **`+1.97 pp`**, `xxx -> media` halved (`2 -> 1`).
- **Content-derived MediaInfo ground truth (`N = 3,899`):** Cat-11 **`99.82%`**, Audio `P(x)` **`98.46%`**.
- **6-Stage MMGL v4.5 (`0.00%` FP):** `15/15` adversarial short/yearless homonyms vetoed (`0` FPs), `8/10` true pairs merged, `1,283/1,509` (`85.02%`) MediaInfo Tier-A matched with `1,283/1,283` (`100.0%`) year consistency.
- **Certifications & Invariance:** `512/512` `0.0` ORT `1.19.2` parity, `0.0000000000` `B1`-vs-`B32` Static-INT8 invariance, `0/1,000` offline + `0/200` HTTP `Cert-2` subtitle invariance (`0.0` max diff), `6/6` Policy-2 malware traps blocked (`2/2` benign spared).

# Evaluation status and limitations

## Armiger Ultra v4.0.0 (Foundry Gen-4) qualification & live production telemetry

Software 4.0.0 uses model bundle 4.0.0 (`armiger-ultra-4.0.0-foundry-rust-potion-slex131k-int8`, pinned Hugging Face revision `a0531ea49518683193ce592c06dc4507605179d9`, production artifact digest `70c67caabd703a07239fb7c0aa57fdfc2f7f4365256f6fea2c44d8ca00e497b7`), replacing the legacy ~310 MB FP32 ensemble with a zero-PyTorch, zero-`.pkl` 4-stage Foundry Gen-4 runtime (`26.1 MB` / `26,129,076` bytes active weights across 15 files — `12x` smaller than `v3.18.0`):

- **Architecture:** Single-pass zero-dependency Rust featurizer (`libarmiger_core_rs.so`) + pruned `16.2 MiB` (`17.0 MB`) INT8 Potion-128M Unigram table (`potion_gen4_int8.pidx`) + `131K`/`65K` INT8 Sparse Lexical (`slex_core_rc2.npz`, `slex_audio_px_rc2.npz`) + adaptive 2-tier cascade (`Tier-0` fast path resolving `78.8%`, `Tier-1` + `Meta-Refiner` on `21.2%`) + strictly isolated binary Audio `P(x)` + local Safety v6 & Policy-2 v4 malware-trap defense.
- **Strictly Post-Freeze One-Shot `R35-live` (`N = 1,200` total, `1,197` resolved 3-provider LOTO, `0` training overlap):** **`94.82%`** Cat-11 overall vs `v3.18.0`'s `93.15%` (**`+1.67 pp`**, `33` wins vs `13` losses, McNemar `p = 0.0045`); **`96.83%`** Clean Cat-10 (`N = 1,103`, `+0.54 pp` vs `96.28%`); **`93.21%`** binary Audio `P(x)` (`N = 280`, **`+1.79 pp`** vs `91.43%`, `0` unknown drops); **`95.96%`** Anime (`N = 297`, parity vs `96.30%`, `p = 1.00`).
- **Strict OOS Calibration Holdout `cal_c` (`N = 1,820`):** **`94.29%`** Cat-11 overall vs `v3.18.0`'s `93.13%` (**`+1.16 pp`**, `49` wins vs `28` losses, `p = 0.022`); **`95.40%`** Clean Cat-10 (`+0.28 pp`); **`95.23%`** Media Exact (`+1.37 pp`); **`98.35%`** Junk (`+7.20 pp`); **`96.96%`** Adult F1 (`+1.06 pp`); **`97.29%`** Anime (`+0.22 pp`).
- **Unseen `26,000`-Item Live Shadow Blind Disagreement Audit (`N = 26,000`):** **`230` v4.0.0 wins vs `163` v3.18.0 wins** (`58.5%`, McNemar `p = 0.00085`), **`1,320`** Policy-2 disguised-executable traps caught vs `539` on `v3.18.0`, `0` unsafe admissions, `0/26,000` core drift between 4-stage and optional 6-stage modes.
- **2-Hour Interleaved AMD Zen 2 Soak (`1 vCPU` / `512 MiB`, `12` cycles, `817,668` rows):** **`15/15`** hard qualification gates PASS, **`2.28 ms/row`** B32 (**`2.89x` faster** than `v3.18.0`'s `6.60 ms/row`), **`104.8 MiB`** max anon RAM (`3.23x` lower than `338.8 MiB`), **`-0.49 MiB/active-hr`** drift (vs `+9.44 MiB/active-hr`), `0` errors, `0` refaults.
- **16-Hour Continuous Live Production Telemetry (`1 vCPU` / `512 MiB` Linux x86-64 container):** **`1,802,994` live review attempts** (`847,242` completed, `889,040` excluded, `66,712` abstained), **`106.2 MiB`** steady container RAM (`20.7%` of `512 MiB`, **`-70.1%`** vs `v3.18.0`'s `355.4 MiB`), **`5.93 ms`** live inference latency (**`2.78x` faster** than `v3.18.0`'s `16.51 ms`), `0` OOMs, `0` container restarts.
- **Project Verification Checks (`7/7` PASS):** `0/1,000` offline + `0/200` HTTP Cert-2 subtitle invariance test-case flips (`max |dP| = 0.0000000000`), `6/6` Policy-2 disguised-executable fixtures flagged (`2/2` benign software/game controls spared), `512/512` `ORT 1.19.2` head parity (`max |diff| = 3e-5`), strict zero-unknown-field schema check PASS. These checks evaluate metadata rules and model predictions only; Armiger does not inspect media payloads or certify download safety.

![Armiger Ultra v4.0.0 vs v3.18.0 Sealed Holdouts and Live Shadow Audit](assets/chart1_v400_vs_v318_accuracy_and_shadow.png)

![Armiger Ultra v4.0.0 Multi-Generation Live Production Footprint and Speed](assets/chart2_v400_live_production_progression.png)

![Armiger Ultra v4.0.0 2-Hour Zen 2 Soak Telemetry](assets/chart3_v400_zen2_2h_soak_telemetry.png)

![Armiger Ultra v4.0.0 Foundry Architecture and Verification Scorecard](assets/chart4_v400_architecture_and_safety_certs.png)
---

### Historical: Armiger Ultra v3.18.0 qualification & comparison

Software 3.18.0 uses model bundle 3.18.0 (`armiger-ultra-3.18.0-rc6-v4-mmgl-v2-onnx-fp32`, master SHA-256 `97f93fb71c8aa4a8067a2f5c3138ae9f5f93f153ce3b82d60ace933f05eb96ef`), a 100% pure-ML 4-plane ONNX runtime (`0` `.pkl` files, `0` PyTorch runtime imports, `0` handwritten torrent-title post-processing rules):

- **Pristine Post-Freeze One-Shot `R32-live` (`N = 4,386`, `3,392` prod + `994` stress, zero training overlap):** `Unified Prod` **`91.83%`** vs `v3.17.0` `90.39%` (`+1.45 pp`, McNemar `p = 9.18e-5`), `Adult/XXX Prod` **`97.53%`** (`+1.28 pp`, `p = 0.0167`), `Anime` **`94.72%`** (`+2.09 pp`, `p = 1.57e-4`), `Audio Strict P(x)` **`91.92%`** (`+1.94 pp`, `p = 0.0300`), `Unknown Abstention` **`59.32%`** (`+16.95 pp`, `p = 1.54e-8`, `known_fa = 0.226%`), `Title Span F1 >= 0.80` **`71.42%`** (`+11.61 pp`, `p = 8.85e-53`), and `CSAM Bait Recall` **`21.05%`** (`+12.63 pp`, `p = 0.0169`) at parity clean specificity (`99.05%` vs `99.26%`, `p = 0.238`).
- **All `5` Unseen Live Holdouts (`R26` + `R28`–`R32-live`, `N = 20,831` total / `15,474` prod):** `v3.18.0` wins **`5/5`** cohorts on `Unified Prod` (`442` wins vs `289` losses, `p = 1.7e-8`), `Anime`, `Audio Strict P(x)`, `Unknown Abstention`, and `Title Span`, while cutting pooled production `XXX` admission leaks by **`50%` (`34 -> 17`)**. On `R26-live` (`N = 3,104`), `v3.18.0` sets an all-time high of **`92.72%` `Unified Prod`** (vs `73.74%` in `v3.12.0`, `89.15%` in `v3.15.4`, and `91.53%` in `v3.17.0`) and recovers the `96.57%` `Anime` peak with zero rules.
- **Historical Suites 1–4 (`N = 7,189`, honest rule-era tradeoff):** On `Suite 2 (Beyond Confirmation)`, `v3.18.0` gains **`+2.18 pp` Audio (`96.94%`)** and **`+2.20 pp` Anime (`96.07%`)** vs `v3.17.0` (`3-of-3 Cat-10 = 95.91%`). On legacy October suites (`S1 heldout_20261026 = 93.08%`, `S3 val_v3_clean = 94.89%`, `S4 fresh_balanced_1000 = 91.10%`), legacy rule+`.pkl` releases (`v3.12.0`–`v3.15.4`) score higher on the older fixed distributions while trailing `v3.18.0` by `3.6–19.0 pp` on unseen live `R26-live`; `v3.18.0` sits within `-0.24` to `-0.70 pp` of `v3.17.0` after removing all remaining post-processing rules.
- **Safety, Invariance & Production Hardware (`512 MiB` / `1` vCPU Zen 2):** `Cert 1` untouched safety FP `1/9,695` (`CP95 UB = 0.0489% <= 0.05%`), `Cert 2` subtitle invariance `2,000/2,000` bitwise exact (`max |dP| = 0.0`), `Cert 3` fake-game malware `500/500` blocked (`0` clean FPs), `190/190` (`100.0%`) red-team canaries (`60/60` Policy-2 droppers), `2.02`-hour passive Zen 2 soak (`604,476` rows, `0` errors, `0` OOM, `11.02 ms/row`), and live 93-minute production steady-state **`355.4 MiB / 512 MiB` (`-70.7%` RSS vs `v3.15.4`'s `1,212 MiB`)** at **`13.8–14.0 ms` p50** across `127,094` live reviews (`0` failed, `0` refaults).

![Armiger Ultra v3.18.0 vs Historical Releases Accuracy Progression](assets/chart1_v318_vs_older_releases_accuracy.png)

![Armiger Ultra v3.18.0 Live Production Runtime Progression](assets/chart2_v318_live_production_progression.png)

![Armiger Ultra v3.18.0 2-Hour Zen 2 Soak Telemetry](assets/chart3_v318_zen2_2h_soak_telemetry.png)

![Armiger Ultra v3.18.0 Safety, Invariance, and Live Shadow Certifications](assets/chart4_v318_safety_and_invariance_certs.png)

## Historical: Armiger Ultra v3.17.0 qualification & live production verification

Software 3.17.0 uses model bundle 3.17.0 (`v3.17.0-rc3` clean-sheet 4-plane architecture, `root_sha = 181b4712311ba49f59e0aa0f0d97a4ea574568adeb0b7fedc2f237b6090fb1fd`):

- **Sealed `R26-live` (`N = 2,520`):** `11`-class category accuracy **`90.36%`** (`+14.13 pp` over `v3.16.1`'s `76.23%`), `10`-class non-unknown **`91.37%`**, `xxx` recall **`95.21%`** (`+12.77 pp`), `unknown` recall **`69.03%`** (`+67.26 pp`), audio `P(x)` non-English recall **`87.77%`**, junk recall **`97.31%`** (`99.04%` clean specificity), and **`0.00%`** admitted-media corruption (`0 / 822`).
- **All `7` Regression Benchmark Suites (`N = 10,851`):** `heldout_20261026` (`N = 2,670`) **`98.05%`** (`+18.39 pp` vs `v3.16.1`), `R22-live` (`N = 2,795`) **`94.67%`** (`+20.54 pp`), Suite 1 Multilingual (`N = 1,000`) **`98.60%`**, Suite 2 Game (`N = 755`) **`99.60%`**, Suite 3 Structural (`N = 735`) **`98.64%`**, Suite 4 Adversarial (`N = 896`) **`98.21%`**, and Suite 5 Multilingual Stress (`N = 2,000`) **`99.00%`**.
- **Prospective `R27-live` Audit & `180`-Canary Red-Team Suite:** Blind `253`-row `v3.17.0` vs `v3.16.1` disagreement audit passed **`86.17% -> 13.83%`** (`6.23x` win ratio, McNemar `p = 1.98e-28`); Policy-2 software/game exemption audit achieved **`100.00%` (`144 / 144`)** precision; and all **`180 / 180` (`100.00%`)** red-team canaries passed.
- **Production CI Soak & Live Cutover:** `4,096`-row CI soak worker RSS **`359.04 MiB`** (`+0.88 MiB` growth, `460.37 MiB` cgroup peak); live BitAgent production container RSS dropped **`1,212.0 MiB -> 283.1 MiB` (`-76.6%`)** and inference latency dropped **`38.62 ms -> 8.05 ms` (`4.80x` faster)**.

![Armiger Ultra v3.17.0 R26-live and 7-suite benchmark comparison](assets/chart1_v317_benchmark_and_suites_comparison.png)

![Armiger Ultra v3.17.0 R27-live disagreement audit, Policy-2 exemption, and 180-canary verification](assets/chart2_v317_r27_disagreement_and_canaries.png)

![Armiger Ultra v3.17.0 R27-live prospective BitAgent shadow replay](assets/chart3_v317_r27_live_shadow_replay.png)

![Armiger Ultra v3.17.0 production CI soak and live BitAgent Stack 499 cutover](assets/chart4_v317_production_memory_and_live_cutover.png)

## Current-release comparison status

Software 4.0.0 uses model bundle 4.0.0. The latest published comparison graphics
are displayed as archived figures while their data and provenance remain under
review. They do not establish verified current-release performance. No replacement
score, new sample count or new model evaluation accompanies their restoration.

The [archived overview](assets/armiger_overview.png) displays model 3.12.0 and
2,484 items. Its [data receipt](../benchmarks/README_OVERVIEW.json) instead
records model 3.0.0, 2,835 items and different scores. The overview renderer builds
that older receipt data but reads newer aggregate values directly inside its
render function. The detailed chart renderer similarly uses newer aggregate
values while the statistical manifest retains older vector-based panels.
File hashes and successful image regeneration do not establish that the
displayed statistics match the receipt or were measured for the current model.

The public M4 Pro [timing receipt](../benchmarks/receipts/hardware_and_api_cost_receipt.json)
identifies older ONNX hashes, not the pinned 4.0.0 hashes. Those measurements
must not be advertised as current-version end-to-end timing. The unqualified GPU timing headline is not supported by that receipt; see
[resources](resources.md).

Promoting a figure as a verified current-release comparison requires an explicit model/pipeline identity, named
cohorts and label/exposure scope, matching item-level evidence and denominators,
and a renderer/receipt that describes the same displayed values. A reproducible
plot alone does not establish independent or unseen evaluation data. The separate
fresh balanced benchmark remains unfinished; this page does not claim its
completion or enlarge its sample count. Archived scores are not current release
qualification, universal safety rates or general superiority claims.

## Latest published comparison figures

The README and model cards display the following original PNGs unchanged.
They retain the unresolved renderer/receipt differences described above.

![Archived Armiger Ultra versus cloud teacher models; provenance under review](assets/armiger_vs_llms_overall_and_6dims.png)

Cloud teacher results use panel-specific common-support and swarm cohorts.
Their displayed confidence intervals and model labels still require reconciliation
with the vector-based statistical manifest.

![Archived Armiger Ultra versus open-source torrent classifiers and parsers; provenance under review](assets/armiger_vs_torrent_classifiers_6dims.png)

These are hybrid metadata-processing comparisons, not a standalone INT8 accuracy
measurement or a payload inspection. Keep the individual category, catalogue,
language, screening and swarm denominators separate.

## Historical model 3.0.0 results

The account below describes the named historical cohorts and components. It is
retained for traceability, rather than as validation of the newer chart images
or model 4.0.0. Standalone neural and hybrid results must remain separate.

- **Cloud teacher comparison (identical cohorts, non-circular LOTO):** **`95.66%`** 6-dimension mean on the `N=757` Public-Tracker swarm cohort (**`96.39%`** with `N=10,278` Multi-Source Corpus Swarm AUROC). On common-support leave-one-teacher-out category panels, `OpenAI GPT (Fast Tier)` reaches `97.84%` vs. Armiger Ultra `94.56%` (`N=974`) and `Google Gemini Flash` reaches `97.05%` vs. Armiger Ultra `94.70%` (`N=982`); Armiger Ultra leads the 4-dimension LOTO composite against GPT (`95.74%` vs. `95.17%`) and trails Gemini (`95.83%` vs. `97.32%`).
- **Fresh non-teacher baselines (identical inputs, no label-curation role):** on the `beyond_confirmation` labelled subset (category `N=967`), the v3.0.0 hybrid reaches **`92.76%`** vs. **`92.45%`** for `Claude Haiku 4.5` and **`47.67%`** for the locally served 8B-class `Qwen3-8B` (see [`benchmarks/receipts/llm_beyond_fresh_receipt.json`](../benchmarks/receipts/llm_beyond_fresh_receipt.json)).
- **Open-source classifiers (identical `N=2,835` denominator):** **`94.85%`** 11-class accuracy on `oct15_confirmation` (`95.83%` Movie-vs-TV, `95.06%` Catalog Matching, `96.70%` Strict Audio Language), compared to `72.24%` for `MIMMO BERT 360M`, `53.58%` for `RTN`/`PTT`, and `38.69%` for `GuessIt`. Title-only parsers (`RTN`, `GuessIt`, `PTN`, `Anitomy`) are video/anime-focused rather than 11-class general classifiers.
- **Audited splits (`N=10,262` unmutated ground-truth keys; standalone neural → fair hybrid with ZeroCueCatalog):** `oct15_confirmation` (`N=2,835`) `94.46%` → **`94.85%`** FP32; `fresh_confirmation` (`N=1,402`) `92.30%` → **`92.58%`**; `beyond_confirmation` (`N=1,025`) `91.61%` → **`93.07%`**; `zero_cue_2000` (`N=2,000`) `85.55%` → **`91.00%`**; `multilang_3000` (`N=3,000`) `97.40%` → **`98.33%`**; 5-split weighted mean `93.00%` → **`94.63%`** FP32 (`92.94%` → **`94.56%`** INT8).
- **Locked Gold R5-Test per-head results:** **`98.83%`** Title Language (`N=511`), **`98.18%`** English Subtitles (`N=110`; thin support, preliminary), **`98.09%`** Owner Scope (`N=996`), and Title Dice F1 **`0.8730`** with `0` illegal BIO transitions (`N=996`). Safety gates: **`99.23%`** balanced junk/sample accuracy on `beyond_confirmation` (`N=977`) and **`98.49%`** adult/NSFW isolation (`N=2,781`). Per-head detail is in [`docs/base-model.md`](reference.md).
- **Historical provenance account:** the detailed figures in [`assets/`](assets) (including the cost and per-category figures) are deterministically generated from [`benchmarks/canonical_eval_vectors.json`](../benchmarks/canonical_eval_vectors.json) by [`benchmarks/generate_canonical_charts.py`](../benchmarks/generate_canonical_charts.py) and verified by [`benchmarks/CHARTS_MANIFEST.json`](../benchmarks/CHARTS_MANIFEST.json) and [`benchmarks/test_chart_integrity.py`](../benchmarks/test_chart_integrity.py) (`10,000` paired bootstrap resamples, `seed=20261018`, exact McNemar tests, identical-denominator and LOTO anti-circularity locks). See [`docs/CHART_PIPELINE.md`](evaluation.md#reproduce-the-results). Artifact hashes are pinned in the [pinned model manifest](../src/armiger/model_manifest.json).

The historical SwarmSurvivalNet receipt reports **96.83%** AUROC on the Multi-Source corpus (`N=10,278`) and **92.42%** on the Public-Tracker cohort (`N=757`). These are distinct historical cohorts and ranking metrics, not percentage-correct or current-release guarantees.

## Historical qualification limits

The release accepts a 0.3–2.0 percentage-point decline from the internal Pre-Gold checkpoint in exchange for training provenance, span extraction and the signed update chain. The absolute 500-canary gate fails for every shipped generation; v3.0.0 used baseline-relative comparison and a degraded-candidate rollback test. That is not a passing absolute safety qualification. The locked subtitle test has only 110 labels; adult/junk have no positives in that Gold test. Relevant production-cohort evidence is reported above.

## Reproduce the archived calculation

From an installed development checkout:

```bash
python -m pip install -e '.[ultra,dev]'
PYTHONPATH=benchmarks python benchmarks/build_canonical_eval_vectors.py
PYTHONPATH=benchmarks python benchmarks/generate_canonical_charts.py
python benchmarks/generate_readme_overview.py
python -m pytest benchmarks/test_chart_integrity.py tests/test_readme_overview.py
```

These commands reproduce the archived pipeline, including the mismatch described above; they do not repair it or qualify a new release. The vector builder reads the committed receipts. The chart generator verifies receipt hashes, identical comparison denominators, teacher-disjoint comparisons, family-clustered paired bootstrap intervals (10,000 resamples; seed 20261018), and exact paired tests. The manifest records source and figure hashes. These checks remain required after presentation changes.

Figures are under `docs/assets/`; raw evidence and the signed seq=3006 release bundle remain under [`benchmarks/receipts/`](../benchmarks/receipts/). Regenerating images requires the optional `charts` dependencies. Without them the statistical verifier reuses and checks the committed images.
