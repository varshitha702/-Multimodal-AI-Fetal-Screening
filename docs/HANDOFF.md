# HANDOFF: CarmentaAI, Fetal Heart & Health Screening (brief 3, heart first)

State on **4 Dec 2026**, after the guide's change request ("first identify what the image shows, lead with the
heart and overall fetal health, keep the head as one part"). For rewriting the report, the slides, the IEEE paper
and the patent. Every number below was produced by code in this repository; the source file is given for each.
Paper-ready figures: [`paper_figures/`](paper_figures/); all result tables with sources:
[`paper_tables.md`](paper_tables.md).

Name: **CarmentaAI** (renamed from FetalAI on 4 Dec 2026), after Carmenta, the Roman goddess of childbirth and
prophecy: the system looks at the baby's heart and health before birth. Code identifiers follow it (environment
prefix `CARMENTAAI_`, logger names `carmentaai.*`, launcher `start_carmentaai.bat`).

> Academic research prototype, **not a medical device**. This sentence must stay in the report, slides, paper and
> UI. The repository must stay **private** (patent pending).

## 1. One-paragraph summary

CarmentaAI is a heart-first fetal health screening prototype:
- **Routing ("what is this image?"):** a calibrated EfficientNet-B0 plane classifier decides whether an ultrasound
  image is a **heart** view (thorax / four-chamber), a **head** view (trans-thalamic) or neither (**re-acquire**).
- **Heart:** a two-channel U-Net trained on **FOCUS** segments the fetal heart and thorax; ellipses are fitted and
  the **cardiothoracic ratio (CTR)** is reported with ± SD from test-time augmentation and a re-scan flag.
- **Head (one part):** the trans-thalamic plane gate, an HC18 U-Net, **HC in mm** ± SD and its
  **INTERGROWTH-21st centile**.
- **Fetal heart rate:** a CTG recording is classified Normal / Suspect / Pathological by XGBoost with SHAP reasons.
- **Fetal health summary:** documented rules R1–R9, organised **Heart → Growth → Image quality**.

Held-out results:
- Heart (FOCUS test, n = 50): Dice heart **0.920**, thorax **0.948**; P_CTR **91.1 %** (published U-Net 90.2 %);
  CTR MAE **0.038**.
- Routing: **96.8 %** of FOCUS images unseen by the router go to heart; **0.4 %** of non-thorax images do.
- Head: Dice **0.973**, HC MAE **2.18 mm**. Plane classifier: accuracy **94.0 %**, ECE 0.035 → **0.014**.
- CTG: macro-F1 **0.963**, pathological recall **27/27**.

The weak spots are reported, not hidden: CTR agreement is moderate (r 0.54, a +0.027 bias on test that validation
did not show); there is **no reference range** for the CTR, so it is never labelled abnormal; FETAL_PLANES_DB has no
cardiac-view labels, so another thorax view can reach the heart pipeline; the head gate accepts only 60 % of HC18
images; the four datasets come from **different patients**, so the summary is illustrative.

## 2. What makes CarmentaAI different (with evidence)

1. **It identifies the image before it measures anything.** Heart, head or re-acquire, decided by a calibrated
   classifier with thresholds fixed on validation, with an explicit user override. *Evidence:* 96.8 % of unseen
   FOCUS heart images routed to heart, 0.4 % false heart among 4,611 non-thorax images, 95.6 % of trans-thalamic
   images routed to head. `outputs/routing_metrics.json`, ADR-0010.
2. **Heart first, measured the way the dataset defines it.** CTR = heart minor axis / thorax minor axis (FOCUS),
   from ellipses fitted to a two-channel segmentation; on par with the published FOCUS U-Net (Dice 0.920 vs 0.891,
   P_CTR 91.1 % vs 90.2 %). No invented reference range. `outputs/heart_test_metrics.json`.
3. **It says how much to trust each measurement.** 8 test-time-augmented passes give CTR ± SD or HC ± SD, an
   uncertainty map and a re-scan flag with validation thresholds. *Evidence:* flagged CTR MAE 0.068 vs 0.029
   (catches the worst heart failure); flagged HC MAE 3.68 vs 1.99 mm. The CTR SD itself does not track the
   per-image error (ρ 0.08, n.s.); the HC SD only modestly (ρ 0.27). `outputs/*uncertainty_metrics.json`.
4. **One explained fetal health summary, heart first.** The heart is seen twice, size (CTR) and rhythm (CTG with
   SHAP); rules R1–R9, a pathological CTG always escalates, missing inputs are listed, never assumed normal; every
   rule unit-tested (F01–F24). ADR-0011.

What we do **not** claim: clinical validation, a CTR reference range, a calibrated combined risk, four-chamber
specificity, or performance on other hospitals' machines (see §9).

## 3. Final architecture and stack

```text
Browser ── Next.js 15.5 + TypeScript + Tailwind (frontend/, :3000): Overview, Ultrasound, Heart rate,
              │  Health summary, Evidence
              │  POST /analyze (multipart, analysis=auto|heart|head), /heart/predict, /predict, /plane-check,
              │       /ctg/predict, /health-summary (alias /screening/summary)
              │  GET /health, /model-info, /ctg/examples, /reference/hc-centiles
              ▼
         FastAPI + Pydantic v2 + Uvicorn (backend/app, :8000)
              ├─► ml/planes.PlaneClassifier + ml/routing.route   ── heart / head / re-acquire
              ├─► ml/heart.HeartSegmenter (2-channel U-Net) ─► ellipses ─► CTR, CTAR; ml/heart.heart_tta
              ├─► ml/inference.Segmenter (head U-Net) ─► ml/geometry (HC) ─► ml/intergrowth (centile); TTA
              ├─► ml/ctg.CTGModel (XGBoost Booster + SHAP TreeExplainer)
              └─► ml/fusion.summarize (rules R1–R9, sections Heart → Growth → Image quality)
Offline: ml/focus → train_heart → evaluate_heart, evaluate_heart_uncertainty · ml/evaluate_routing ·
         HC18 (masks → split → train → evaluate) · train_planes → evaluate_planes · evaluate_uncertainty · train_ctg
Paper:   scripts/make_paper_figures.py → docs/paper_figures/ · scripts/make_paper_tables.py → docs/paper_tables.md
```

Diagrams (architecture, routing, heart pipeline, flowchart, UML use-case / class / two sequence diagrams, DFD 0
and 1; all 10 plus the README diagram render, checked with `scripts/check_mermaid.py`):
[`ARCHITECTURE.md`](ARCHITECTURE.md). Decisions: [`adr/`](adr/) (11 ADRs; 0010 heart-first routing and CTR, 0011
Fetal health summary).

| Part | Technology |
|---|---|
| Heart segmentation | U-Net (base 32, 7,762,498 parameters), 2 sigmoid channels (heart, thorax), 384 × 384 input |
| Head segmentation | Same U-Net with 1 channel, 256 × 256 input |
| Routing and plane gate | torchvision EfficientNet-B0 (ImageNet), plane head (6) + brain sub-plane head (4), 320 × 320, temperature-scaled |
| CTG | XGBoost 2.1, SHAP TreeExplainer; scikit-learn baselines |
| Training | PyTorch 2.5.1 + CUDA 12.1, AMP, NVIDIA RTX 4050 Laptop 6 GB |
| Backend / frontend | FastAPI, Pydantic 2 / Next.js 15.5.29, React 19.2.9, Tailwind 3.4 |
| Deployment | Docker Compose (python:3.11-slim + CPU torch; node:22-alpine); one-click Windows launcher + demo bundle |
| Tests / CI | pytest, FastAPI TestClient, `node --test`, Playwright + Chrome, ruff, GitHub Actions |

## 4. Real metrics

### 4.1 Fetal heart (brief 3; `outputs/heart_test_metrics.json`, `docs/MODEL_CARD.md`)

FOCUS (Zenodo 14597550, CC BY 4.0): 300 four-chamber images. Every image is a pixel-identical FETAL_PLANES_DB
"Fetal thorax" image → real patient IDs (215 patients). Duplicates removed (one was in both official train and
test); split train 196 / val 50 / test 50 (official test set unchanged), no patient in two splits
(`data/splits/focus_split.csv`). Training: 113 epochs, 20.3 min, best epoch 88, val Dice heart 0.916 / thorax 0.938.

| FOCUS test, n = 50 | This work | Published U-Net |
|---|---|---|
| Dice heart / thorax | **0.920** ± 0.031 / **0.948** ± 0.040 | 0.891 / 0.940 |
| HD95 heart / thorax (px, mean; median) | 19.5 (16.2) / 40.6 (23.0) | 25.6 / 32.7 |
| P_CTR | **91.1 %** | 90.2 % |
| CTR MAE (95 % CI), bias, Bland–Altman limits | 0.038 (0.026–0.053), +0.027, −0.082 to +0.137 | — |
| CTR Pearson r; CTAR MAE | 0.536; 0.025 | — |
| TTA: flagged 7/50, MAE flagged vs unflagged | 0.068 vs 0.029 (worst case `testing/044` flagged) | — |

Measurement check: fitting ellipses to the reference masks reproduces the annotated CTR within 0.0013 (mean).

### 4.2 Routing (`outputs/routing_metrics.json`, `outputs/routing_calibration.json`)

Heart threshold P(thorax) ≥ **0.9236**, chosen on the plane model's validation split (thorax recall 95.2 %,
non-thorax to heart 0.5 %). Head = existing TT gate (P ≥ 0.138).

| Held-out images | heart | head | re-acquire |
|---|---|---|---|
| FOCUS unseen by the plane model (n = 123) | **96.8 %** | 0 | 4 |
| FETAL_PLANES_DB test, Fetal thorax (n = 660) | 84.9 % | 0 | 100 |
| FETAL_PLANES_DB test, trans-thalamic (n = 765) | 0 | **95.6 %** | 34 |
| FETAL_PLANES_DB test, non-thorax (n = 4,611) | **0.4 %** | 1,011 | 3,581 |
| HC18 test split (n = 151) | 1 | 58.3 % | 62 |

37 of the 50 FOCUS test images were training images of the plane classifier, so routing is reported on unseen
FOCUS images only.

### 4.3 Head (Phase 1; `outputs/test_metrics.json`)

HC18: 999 images, 806 examination groups, split 696 / 152 / 151 by group. Test: Dice **0.973** ± 0.028, IoU
0.948, HC MAE **2.18 mm** (1.48 %), bias −0.10 mm, limits −5.89 to +5.69 mm, 0 ellipse-fit failures. Geometry
check 0.009 mm; INTERGROWTH-21st: all 189 table cells within 0.06 mm.

### 4.4 Plane classifier and TT gate (`outputs/plane_metrics.json`)

Official FETAL_PLANES_DB test (5,271 images, 896 patients): accuracy **94.0 %**, macro-F1 0.934; sub-plane 82.7 %;
ECE 0.035 → **0.014**; TT accepted 95.7 %, non-brain rejected 99.8 %; HC18 accepted 60.3 % (31.5 % below HC 100 mm).

### 4.5 Measurement uncertainty (`outputs/uncertainty_metrics.json`, `outputs/heart_uncertainty_metrics.json`)

| | Heart (CTR), n = 50 | Head (HC), n = 151 |
|---|---|---|
| Primary value (validation MAE) | TTA mean (0.0323 vs 0.0328) | single pass |
| Spearman ρ SD vs error | 0.08 (CI −0.24 to 0.38), n.s. | **0.27** (CI 0.11–0.41) |
| Flagged; MAE flagged vs unflagged | 7 (14 %); 0.068 vs 0.029 | 17 (11 %); 3.68 vs 1.99 mm |

### 4.6 CTG (`outputs/ctg_metrics.json`)

UCI Cardiotocography: 2,126 records, split 1,488 / 317 / 321 with duplicates kept together. Test: XGBoost
macro-F1 **0.963** (0.935–0.986), ROC-AUC 0.987, pathological recall **27/27**; random forest 0.910; logistic
regression 0.778. Suspect is the weakest class (recall 0.884).

## 5. Test counts (`docs/TESTING.md`)

| Suite | Cases | Result |
|---|---|---|
| Backend API, T01–T61 | 83 | 83 pass |
| ML unit/integration, U01–U32 | 32 | 32 pass |
| Fetal heart, H01–H20 | 20 | 20 pass |
| Routing, R01–R07 | 7 | 7 pass |
| Plane gate, P01–P13 | 13 | 13 pass |
| TTA uncertainty, Q01–Q09 | 14 | 14 pass |
| CTG, C01–C08 | 8 | 8 pass |
| Fetal health summary rules, F01–F24 | 28 | 28 pass |
| INTERGROWTH-21st, G01–G08 | 14 | 14 pass |
| Frontend smoke, S1–S3 | 3 | 3 pass |
| End-to-end UI in Chrome with the real models, E01–E24 | 24 | 24 pass |
| **Total** | **246** | **246 pass, 0 fail** |

Local Python run: **219 passed**. GitHub Actions CI on PRs #18–#22: Python job 171 → 193 → **211 passed, 8
skipped** (the 8 need raw datasets or the trained segmentation checkpoint, not in the repository); ruff clean;
frontend lint + build + smoke passed. UI run: `docs/evidence/ui_e2e_run.txt`.

## 6. Screenshots and figures

**Paper figures** (`docs/paper_figures/`, 300 dpi PNG + PDF, regenerate with `python scripts/make_paper_figures.py`):

| File | Shows |
|---|---|
| `fig01_system_architecture` | System block diagram (routing → heart / head / re-acquire, CTG, TTA, Fetal health summary) |
| `fig02_routing_flowchart` | Routing rule with the validation thresholds and the user override |
| `fig03_heart_segmentation_examples` | Best / median / worst CTR error on the FOCUS test set |
| `fig04_ctr_agreement_bland_altman` | CTR scatter and Bland–Altman (n = 50) |
| `fig05_hc_agreement_bland_altman` | HC scatter and Bland–Altman (n = 151) |
| `fig06_plane_confusion` | Plane classifier confusion matrix (n = 5,271) |
| `fig07_ctg_confusion` | CTG XGBoost confusion matrix (n = 321) |
| `fig08_ctg_shap_summary` | Mean \|SHAP\| per class for the most influential CTG features |
| `fig09_routing_confusion` | Routes chosen for held-out images by true class |
| `fig10a/b/c_ui_*` | UI: heart result, Fetal health summary, re-acquire with override |

**Screenshots** (`docs/screenshots/`, from `scripts/ui_e2e.py`): `ui_landing*.png` (four-chamber replay),
`ui_heart_result.png`, `ui_route_heart.png`, `ui_heart_uncertainty.png`, `ui_heart_low_reliability.png`,
`ui_route_reacquire.png`, `ui_results_centile.png`, `ui_plane_check_pass.png`, `ui_plane_check_warn.png` (femur →
re-acquire), `ui_low_reliability.png`, `ui_uncertainty_map.png`, `ui_ctg_page.png`, `ui_ctg_result.png`,
`ui_health_summary_heart*.png`, `ui_screening_summary_urgent.png`, `ui_evidence.png`, `ui_evidence_routing.png`,
`ui_report_print.png`, `ui_report_example.pdf`, `ui_results_light.png`, `ui_mobile*.png`, `ui_error_corrupted.png`,
`swagger_docs.png`. Earlier evaluation figures: `docs/figures/heart_*.png`, `routing_confusion.png`, and the
Phase-1 / brief-2 figures (`mask_bug_before_after.png`, `training_curves.png`, `plane_*.png`, `uncertainty_*.png`,
`ctg_*.png`).

## 7. Features: done, cut, moved to Phase 2

| Item | Status |
|---|---|
| Phase 1 and brief 2 (HC pipeline, plane gate, TTA uncertainty, CTG + summary, UI) | **Done** (PRs #1–#17) |
| **Step 1** FOCUS dataset, patient split, heart/thorax U-Net, CTR, TTA | **Done** (PR #18) |
| **Step 2** routing + `/analyze` + `/heart/predict` | **Done** (PR #19) |
| **Step 3** Fetal health summary, heart first, R1–R9 | **Done** (PR #20) |
| **Step 4** heart-first website, dataset samples, CTG as one recording | **Done** (PRs #21, #22) |
| **Step 5** docs, paper figures and tables, handoff | **Done** (this PR) |
| Abnormal-CTR flag | **Cut** (no cited reference range; rule R3 documented, not active) |
| Second heart dataset / four-chamber-specific check | **Moved to Phase 2** (no verified download and licence; no cardiac-view labels) |
| Re-run of the full Docker Compose stack with the frontend container | Not re-run after brief 3 (Dockerfile and compose updated for the heart checkpoint; backend container last verified in brief 2) |

Phase 2 ([`ROADMAP.md`](ROADMAP.md)): cited CTR reference range (activate R3), four-chamber view check,
multi-seed training, the +0.027 CTR bias, clinical validation with paired data, learned fusion, local fine-tuning,
better uncertainty, external validation, deployment.

## 8. Bugs and data issues found: root cause and fix

| # | Issue | Root cause | Fix | Evidence |
|---|---|---|---|---|
| 1 | "Dice 1.0" in the old pipeline | HC18 outlines resized before filling → empty masks | Fill at original resolution, then resize | `docs/evidence/README.md`, test U03 |
| 2 | Empty prediction scored as perfect | Smoothed Dice = 1 when both empty | NaN for empty targets | test U06 |
| 3 | **FOCUS train/test leak** | One image in both official training (021) and test (008); 3 more in-train duplicates | Pixel-hash dedup, patient IDs from FETAL_PLANES_DB | `outputs/focus_split_summary.json`, H06, H08 |
| 4 | **Routing evaluated on the classifier's own training images** | FOCUS comes from FETAL_PLANES_DB; 37/50 FOCUS test images were plane-model training images | Report routing on unseen FOCUS images only | `focus_split.csv` column `plane_model_split` |
| 5 | Ambiguous CTR definition | FOCUS paper: "minor axis"; toolkit: 4th column, which is the major axis in 37/600 ellipses | Minor-axis ratio (orientation-free); toolkit value kept as `ctr_official` | `docs/DATASET.md` Part 4 |
| 6 | CTG demo looked like choosing the answer | Buttons named Normal / Suspect / Pathological | Neutral Sample A–F, doctors' label after classification | PR #22, E18 |
| 7 | Horizontal scroll on phones | Grid columns sized to long unbreakable text | `grid-cols-[minmax(0,1fr)]` | E12 |
| 8–15 | Earlier issues (dashboard drift, ellipse orientation, HC18 filename ambiguity, CTG duplicates, femur title, CPU TTA, PNG encoding, Docker scikit-learn) | see brief-2 handoff in git history | fixed | PRs #7–#14 |

## 9. Limitations and deviations (say these before the evaluators ask)

* **CTR agreement is moderate** (r 0.54) with a **+0.027 bias on test** not seen on validation (+0.003); the worst
  case is a thorax under-segmentation. One seed, one input size; the published baseline is a 10-run mean.
* **No CTR reference range**: the value is shown for information and never labelled abnormal.
* **Routing cannot tell a four-chamber view from another thorax view** (FETAL_PLANES_DB labels only "thorax");
  84.9 % of all thorax test images are routed to heart. One early-gestation HC18 head was routed to heart.
* **Head gate on HC18: 60 % accepted** (domain shift, early gestation); an explicit "Analyse as head" measures.
* **Uncertainty**: the flag separates worse measurements, but the SD is not a reliable per-image error estimate.
* **Fusion is illustrative**: FOCUS, HC18, FETAL_PLANES_DB and UCI CTG are different patients; no measured
  accuracy for the combined level.
* **Small, single-source data**: 196 heart training images (two Barcelona hospitals); 27 pathological CTGs.
* Latency measured on a Windows laptop that throttles background processes; Docker CPU figures are more reliable.

## 10. Module mapping (team)

| Member | Module | Main files (brief 3) |
|---|---|---|
| Pujari Varshitha | Data: FOCUS download, inspection, patient split; HC18 and FETAL_PLANES_DB pipelines | `ml/focus.py`, `data/splits/focus_split.csv`, `docs/DATASET.md` |
| Nachiketha K G | Models: heart U-Net, CTR evaluation and TTA, routing logic and evaluation | `ml/heart.py`, `ml/train_heart.py`, `ml/evaluate_heart*.py`, `ml/routing.py`, `ml/evaluate_routing.py`, `docs/MODEL_CARD.md` |
| Vishwas K | Backend: `/analyze`, `/heart/predict`, `/health-summary`, Fetal health summary rules | `backend/app/api/v1/heart_routes.py`, `backend/app/services/heart_service.py`, `ml/fusion.py`, `docs/API.md` |
| Rakshitha V | Frontend: rebrand, heart-first workstation, route badge, report, evidence tabs, CTG samples | `frontend/src/components/scan/*`, `report/`, `landing/`, `ctg/` |
| Yashwanth Gowda M N | Tests and docs: H, R, F, T46–T61, E01–E24, paper figures and tables, handoff | `tests/`, `scripts/ui_e2e.py`, `scripts/make_paper_*.py`, `docs/` |

## 11. How to demo (7 minutes)

0. `start_carmentaai.bat` (or backend `scripts\run_backend.bat` + `cd frontend && npm run build && npm run start`).
   API docs: <http://localhost:8000/docs>.
1. **Overview**: the hero replays the real heart result of FOCUS test 008; scroll the pipeline (route → heart →
   head → trust → fuse).
2. **Ultrasound → "Heart · FOCUS test 008"** → Analyse: red HEART badge, overlay, CTR **0.461 ± 0.005**
   (reference 0.435), reliability OK, "reference range not established"; toggle the uncertainty map.
3. **"Heart · FOCUS test 044"**: the worst test case, CTR 0.706, **"Low: re-scan"**: the system flags its failure.
4. **"Femur"**: RE-ACQUIRE ("looks like fetal femur"); click **Analyse as heart** → no CTR is invented.
5. **"Head · HC18 544"** (GA 20+0 fills in): HEAD badge, plane PASS, HC 170.9 ± 1.6 mm, 42nd centile.
6. **Heart rate**: one recording gives one verdict; Sample C → Classify → PATHOLOGICAL with SHAP; "doctors said
   Pathological".
7. **Health summary**: **Urgent review**, Heart section first (CTR, heart rate), R1 lit; point at the
   different-patients caveat. Then **Evidence** (Heart, Routing tabs) and the printed report.

## 12. Pull requests

#1–#11 Phase 1 · #12 plane gate · #13 TTA uncertainty · #14 CTG + screening summary · #15 handoff · #16 UI
redesign · #17 demo launcher · **#18 heart dataset and model** · **#19 routing + heart API** · **#20 Fetal health
summary** · **#21 heart-first website** · **#22 CTG one recording, one verdict** · step 5 docs (this PR).
