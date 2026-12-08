# CarmentaAI: Fetal Heart & Health Screening

[![CI](https://github.com/varshitha702/-Multimodal-AI-Fetal-Screening/actions/workflows/ci.yml/badge.svg)](https://github.com/varshitha702/-Multimodal-AI-Fetal-Screening/actions/workflows/ci.yml)

B.Tech Major Project, REVA University (formerly *FetalAI*; named after Carmenta, the Roman goddess of childbirth
and prophecy). CarmentaAI **first identifies what a fetal ultrasound image shows** and leads
with the **heart**:

* **Heart view** (thorax / four-chamber) → heart and thorax are segmented by a two-channel U-Net trained on FOCUS,
  ellipses are fitted and the **cardiothoracic ratio (CTR)** is reported with its uncertainty;
* **Head view** (trans-thalamic) → the head is one part: plane gate, U-Net, **head circumference (HC)** in mm and
  its **INTERGROWTH-21st centile**;
* **anything else** → "please re-acquire", naming what the image looks like (the user can always override);
* **CTG recording** → the fetal **heart-rate class** (Normal / Suspect / Pathological, XGBoost + SHAP);
* one rule-based **Fetal health summary**, heart first (Heart → Growth → Image quality).

Every measurement carries ± SD and a "low reliability, re-scan" flag from test-time augmentation. FastAPI backend,
Next.js web app, 246 automated tests, CI.

> **Academic research prototype, not a medical device.** It is not clinically validated and must not be used
> for diagnosis, reassurance, triage or pregnancy-care decisions.

![CarmentaAI landing page](docs/screenshots/ui_landing.png)

## Results (held-out test data; full tables with sources: [`docs/paper_tables.md`](docs/paper_tables.md))

### Fetal heart (FOCUS official test set, n = 50, patient-disjoint)

| Metric | This work | Published U-Net baseline (FOCUS) |
|---|---|---|
| Dice heart / thorax | **0.920** / **0.948** | 0.891 / 0.940 |
| P_CTR (FOCUS metric) | **91.1 %** | 90.2 % |
| CTR mean absolute error (95 % CI) | 0.038 (0.026–0.053) | — |
| CTR bias, 95 % limits of agreement | +0.027, [−0.082, +0.137] | — |
| Flagged low reliability: MAE flagged vs unflagged | 7 / 50: 0.068 vs 0.029 | — |

CTR = heart minor axis / thorax minor axis, as defined by FOCUS. No reference range was found in an accessible
primary source, so the CTR is **reported, never labelled abnormal**.

### Routing: "what is this image?" (held-out images)

| Images | Routed correctly |
|---|---|
| FOCUS heart images unseen by the router (n = 123) | **96.8 %** to heart |
| FETAL_PLANES_DB non-thorax test images (n = 4,611) | 0.4 % wrongly to heart |
| FETAL_PLANES_DB trans-thalamic test images (n = 765) | **95.6 %** to head |

### Head (HC18 test split, n = 151) and plane gate (FETAL_PLANES_DB official test, n = 5,271)

| Metric | Value |
|---|---|
| Head Dice / HC mean absolute error | **0.973** / **2.18 mm** (bias −0.10 mm) |
| HC ± SD: flagged vs unflagged MAE | 3.68 vs 1.99 mm (Spearman ρ SD vs error 0.27) |
| Plane accuracy / macro-F1 (6 classes); ECE after temperature scaling | **94.0 %** / 0.934; 0.014 |
| Trans-thalamic accepted / non-brain rejected / HC18 accepted | 95.7 % / 99.8 % / 60.3 % |

### Fetal heart rate (UCI Cardiotocography test split, n = 321)

| Model | Macro-F1 (95 % CI) | ROC-AUC | Pathological recall |
|---|---|---|---|
| **XGBoost (deployed)** | **0.963** (0.935–0.986) | 0.987 | **27 / 27** |
| Random forest | 0.910 | 0.988 | 0.963 |
| Logistic regression | 0.778 | 0.960 | 0.889 |

The four datasets come from **different patients**, so the Fetal health summary is rule-based and illustrative,
not calibrated. Details and limitations: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Features

* **Routing** (`ml/routing.py`): the calibrated FETAL_PLANES_DB plane classifier decides heart / head /
  re-acquire; the heart threshold was chosen on validation (thorax recall ≥ 95 %); explicit user override.
* **Fetal heart** (`ml/heart.py`): two-channel U-Net (heart, thorax), ellipse fit at original resolution, CTR and
  area ratio, TTA ± SD and low-reliability flag; leakage-safe FOCUS split with patient IDs recovered from
  FETAL_PLANES_DB.
* **Fetal head** (one part): standard-plane gate, HC18 U-Net, ellipse → HC (Ramanujan) × pixel spacing,
  INTERGROWTH-21st centile verified against all 189 published cells, TTA ± SD.
* **Fetal heart rate**: XGBoost on the 21 SisPorto CTG features with SHAP reasons; six held-out sample
  recordings with the doctors' label shown only after classification.
* **Fetal health summary**: rules R1–R9 in three sections, Heart → Growth → Image quality; a pathological CTG
  always escalates; anything not provided is listed as not assessed.
* **REST API** (FastAPI): `/api/v1/analyze` (start here), `/api/v1/heart/predict`, `/api/v1/predict`,
  `/api/v1/plane-check`, `/api/v1/ctg/predict`, `/api/v1/ctg/examples`, `/api/v1/health-summary`,
  `/api/v1/health`, `/api/v1/model-info`; 400/413/415/422/503 errors; OpenAPI docs at `/docs`.
* **Web app** (Next.js 15, dark and light): landing page with a four-chamber "live analysis replay", Ultrasound
  workstation (route badge, heart or head result, uncertainty map, five one-click dataset images), Heart rate
  (CTG), Fetal health summary (decision trace) and Evidence pages; printable report; mobile layout.
* **Paper outputs**: `docs/paper_figures/` (300 dpi colour figures) and `docs/paper_tables.md`, both regenerated
  from the committed result files by `scripts/make_paper_figures.py` and `scripts/make_paper_tables.py`.

## Architecture

```mermaid
flowchart LR
    U([User]) --> FE[Next.js frontend :3000]
    FE -->|/api/v1/analyze| API[FastAPI backend :8000]
    API --> RT[Routing<br/>plane classifier]
    RT -->|heart| HP[Heart U-Net<br/>CTR +- SD]
    RT -->|head| GP[Plane gate, head U-Net<br/>HC +- SD, centile]
    RT -->|else| RA[Re-acquire]
    FE -->|/api/v1/ctg/predict| CTG[XGBoost + SHAP<br/>heart-rate class]
    FE -->|/api/v1/health-summary| FUS[Fetal health summary<br/>rules R1-R9]
```

More diagrams (routing, heart pipeline, flowchart, UML use-case/class/sequence, DFD level 0/1):
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## One-click demo (any Windows laptop, no GPU needed)

1. On the development machine: `powershell -ExecutionPolicy Bypass -File scripts\make_demo_bundle.ps1` builds
   `dist\CarmentaAI-demo.zip`. It holds the code, the four trained models and `demo_samples\` (heart, head and femur
   dataset images, each giving a different result).
2. On the demo laptop: install Python 3.11 (or 3.10/3.12) and Node.js 20+, unzip, double-click `start_carmentaai.bat`.
   The first run installs CPU PyTorch and the npm packages (internet, about 10–20 min), later runs start in under
   a minute offline. The browser opens at http://localhost:3000; close the two server windows to stop.

The web app also has the same sample images built in ("Or try a dataset image" on the Ultrasound page).

## Quickstart (Windows, from the repository root)

Prerequisites: Python 3.11, Node 22, an NVIDIA GPU for training (inference also runs on CPU).

```powershell
# 1. Python environment
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-dev.txt

# 2. Datasets into data/raw/ (see data/README.md): FOCUS (Zenodo 14597550), HC18 (Zenodo 1327317),
#    FETAL_PLANES_DB (Zenodo 3904280), UCI Cardiotocography (CTG.xls)

# 3. Heart: split (needs FETAL_PLANES_DB for patient IDs), train (~20 min on an RTX 4050), evaluate
python -m ml.focus
python -m ml.train_heart
python -m ml.evaluate_heart
python -m ml.evaluate_heart_uncertainty

# 4. Head, plane gate and routing
python -m ml.train;  python -m ml.evaluate
python -m ml.train_planes --size 320 --batch-size 32;  python -m ml.evaluate_planes
python -m ml.evaluate_uncertainty
python -m ml.evaluate_routing

# 5. CTG (the trained model outputs/ctg_xgb.json is committed, so this is optional)
python -m ml.train_ctg

# 6. Backend on http://localhost:8000 (docs at /docs), frontend on http://localhost:3000
scripts\run_backend.bat
cd frontend; npm install; npm run dev
```

### Or with Docker (backend on CPU + frontend)

Needs Docker Desktop and the trained checkpoints `outputs/heart_unet_best.pth`, `outputs/hc18_unet_best.pth` and
`outputs/plane_classifier_best.pth` (mounted read-only):

```powershell
docker compose up --build      # web app http://localhost:3000, API docs http://localhost:8000/docs
```

Tests: `python -m pytest`, `cd frontend; npm run test:smoke`, `python scripts\ui_e2e.py`; see
[`docs/TESTING.md`](docs/TESTING.md). The `.pth` checkpoints are not committed (steps 3–4 regenerate them); every
model is optional at runtime (the endpoint that needs a missing one returns 503).

## Screenshots

| | |
|---|---|
| Landing page (four-chamber replay) | ![](docs/screenshots/ui_landing.png) |
| Pregnancy monitor: doctor dashboard by alert level | ![](docs/screenshots/ui_pregnancy_dashboard.png) |
| Patient timeline (gestational weeks, cited bands) | ![](docs/screenshots/ui_pregnancy_timeline.png) |
| New visit, heart first: CTG trace → FIGO 2015 | ![](docs/screenshots/ui_pregnancy_visit_ctg.png) |
| Parent view (plain language) | ![](docs/screenshots/ui_pregnancy_parent.png) |
| Ultrasound: routed to HEART, CTR ± SD | ![](docs/screenshots/ui_heart_result.png) |
| Ultrasound: RE-ACQUIRE with "Analyse as heart / head" | ![](docs/screenshots/ui_route_reacquire.png) |
| Ultrasound: routed to HEAD, HC ± SD and centile | ![](docs/screenshots/ui_results_centile.png) |
| Heart: low reliability (worst FOCUS test case) | ![](docs/screenshots/ui_heart_low_reliability.png) |
| Fetal heart rate (CTG, gauge + SHAP) | ![](docs/screenshots/ui_ctg_page.png) |
| Fetal health summary, heart first | ![](docs/screenshots/ui_health_summary_heart.png) |
| Evidence: routing | ![](docs/screenshots/ui_evidence_routing.png) |
| Printable report | ![](docs/screenshots/ui_report_print.png) |
| Mobile | ![](docs/screenshots/ui_mobile.png) |
| API docs | ![](docs/screenshots/swagger_docs.png) |
| Bug found: empty masks (before / after) | ![](docs/screenshots/mask_bug_before_after.png) |

## Repository layout

```text
ml/          heart (focus, heart, train/evaluate_heart), routing, head (masks, split, train, evaluate, geometry,
             inference, intergrowth), plane gate (planes), uncertainty, CTG (ctg, train_ctg), fusion
backend/     FastAPI service (api / core / schemas / services)
frontend/    Next.js + TypeScript + Tailwind web app (public/demo: dataset sample images)
dashboard/   Streamlit research dashboard (head only, legacy fallback)
scripts/     dataset checks, paper figures and tables, demo bundle, launchers, end-to-end UI check
tests/       pytest (ML + backend API)
docs/        architecture, API, dataset/model cards, testing, roadmap, ADRs, paper figures and tables, handoff
data/        datasets (gitignored) + committed split CSVs
outputs/     metrics, predictions, calibration files and plots (checkpoints gitignored)
legacy/      retired experiments, kept for history
```

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [API](docs/API.md) · [Dataset cards](docs/DATASET.md) ·
[Model cards](docs/MODEL_CARD.md) · [Testing](docs/TESTING.md) · [Paper tables](docs/paper_tables.md) ·
[Roadmap](docs/ROADMAP.md) · [ADRs](docs/adr/) · [Handoff](docs/HANDOFF.md) · [Changelog](CHANGELOG.md) ·
[Contributing](CONTRIBUTING.md)

## Team

| Member | Module |
|---|---|
| Pujari Varshitha | Datasets and preprocessing (FOCUS, HC18, FETAL_PLANES_DB) |
| Nachiketha K G | Models and evaluation (heart and head U-Nets, plane classifier, routing logic, TTA) |
| Vishwas K | FastAPI backend, routing and heart APIs, Fetal health summary |
| Rakshitha V | Frontend (heart-first web app) |
| Yashwanth Gowda M N | CTG model, testing, documentation |

## Citation and licence of data

* FOCUS: S. Wu et al., "FOCUS: Four-chamber Ultrasound Image Dataset for Fetal Cardiac Biometric Measurement",
  Zenodo doi:10.5281/zenodo.14597550 (CC BY 4.0); H. Zhang, H. Xie, T. Ye, S. Wu, "You Can Detect It: Fetal
  Biometric Estimation Using Ellipse Detection", MICCAI 2025.
* HC18: T. L. A. van den Heuvel et al., *PLoS ONE* 13(8): e0200412, 2018; Zenodo doi:10.5281/zenodo.1327317.
* FETAL_PLANES_DB: X. P. Burgos-Artizzu et al., *Scientific Reports* 10, 10200 (2020); Zenodo 3904280.
* UCI Cardiotocography: D. Ayres-de-Campos et al., *J Matern Fetal Med* 9(5):311-318, 2000; UCI dataset 193.

**Disclaimer:** research and teaching use only. Not a medical device. The repository is private (patent pending).
