# Roadmap

## Phase 1 (70 %, review 14 Nov 2026): done

| Item | Status | Evidence |
|---|---|---|
| Fix the HC18 empty-mask bug and the fake Dice metric | Done | `docs/evidence/README.md` |
| Leakage-safe group split (70/15/15, seed 42) | Done | `data/splits/hc18_split.csv` |
| GPU training (256 px, AMP, augmentation, early stopping) | Done | val Dice 0.976 |
| Held-out evaluation incl. HC error in mm | Done | test Dice 0.973, HC MAE 2.18 mm |
| FastAPI backend (health, model-info, predict) | Done | `docs/API.md` |
| Next.js frontend with report, light/dark, responsive | Done | `docs/screenshots/ui_*.png` |
| Tests + CI (pytest, smoke, end-to-end, GitHub Actions) | Done | `docs/TESTING.md` |
| Documentation (architecture, model card, dataset card, ADRs) | Done | `docs/` |
| Docker Compose (backend CPU + frontend), verified end to end | Done | `docker-compose.yml` |
| HC-for-gestational-age centile (INTERGROWTH-21st), verified against the published table | Done | `ml/intergrowth.py`, `tests/test_intergrowth.py` |

## Phase-1 extension (brief 2, 13 Nov 2026 feature freeze)

| Item | Status | Evidence |
|---|---|---|
| **A. Standard-plane quality gate** (FETAL_PLANES_DB, two-head EfficientNet-B0, temperature scaling, gate in `/predict`, UI badge, override) | Done | `docs/MODEL_CARD.md` (plane acc 94.0 %, ECE 0.014, TT accepted 95.7 %, HC18 accepted 60.3 %), ADR-0006 |
| **B. Measurement uncertainty** (8-pass test-time augmentation, HC ± SD, uncertainty map, validation-chosen low-reliability flag) | Done | `docs/MODEL_CARD.md` addendum (Spearman ρ 0.27, flagged MAE 3.68 vs 1.99 mm), ADR-0007 |
| **C. CTG branch + rule-based screening summary** (XGBoost vs LR/RF, SHAP, `/ctg/predict`, `/screening/summary`, CTG form, summary card) | Done | `docs/MODEL_CARD.md` (CTG macro-F1 0.963, Pathological recall 27/27), ADR-0008 |

## Brief 3: heart first (guide's change request, 4 Dec 2026)

| Item | Status | Evidence |
|---|---|---|
| **1. Fetal heart**: FOCUS dataset, leakage-safe patient split, two-channel heart/thorax U-Net, CTR and CTAR as FOCUS defines them, TTA ± SD | Done (PR #18) | Dice heart 0.920 / thorax 0.948, P_CTR 91.1 % (published U-Net 90.2 %), CTR MAE 0.038; `docs/MODEL_CARD.md`, ADR-0010 |
| **2. Routing** heart / head / re-acquire with the calibrated plane classifier; `/analyze`, `/heart/predict` | Done (PR #19) | 96.8 % of unseen FOCUS images → heart, 0.4 % false heart; `outputs/routing_metrics.json` |
| **3. Fetal health summary**, heart first, rules R1–R9 | Done (PR #20) | `ml/fusion.py`, F01–F24, ADR-0011 |
| **4. Website** rebrand "Fetal Heart & Health Screening", heart-first flow, dataset samples, CTG as one recording | Done (PR #21, #22) | E01–E24, `docs/screenshots/ui_heart_result.png` |
| **5. Docs, paper figures and tables, handoff** | Done | `docs/paper_figures/`, `docs/paper_tables.md`, `docs/HANDOFF.md` |
| Heart-size flag (rule R3) | Brief 3: cut (no range found). **Brief 4 (#30): active on the area ratio**, ASE 2023 normal < 0.34; diameter ratio stays information only | `ml/fusion.py`, F25-F28, MODEL_CARD |
| Congenital heart disease detection from images | **Phase 2**: needs labelled hospital data and clinical validation; no public labelled fetal CHD image dataset | MODEL_CARD (heart size reference) |
| Second heart dataset / four-chamber-specific view check (e.g. first-trimester heart views) | **Moved to Phase 2**: no verified download and licence; FETAL_PLANES_DB has no cardiac-view labels | ADR-0010 |

## Phase 2 (remaining 30 %)

1. **Plane gate on local data.** The gate (done, see above) accepts only 60 % of HC18 images because of
   domain shift and early gestation; fine-tune and re-validate it on paired local hospital images, and add
   within-plane quality scoring (landmarks, symmetry).
2. **Learned multimodal fusion.** The CTG branch and a rule-based summary are done (see above); with paired
   ultrasound + CTG data from the same pregnancies (ethics approval needed), learn feature-level fusion and
   calibrate the combined risk; validate the CTG model on external tracings.
3. **Better uncertainty.** TTA is done (modest correlation with error, ρ 0.27); next: MC dropout or deep
   ensembles, and calibrating the SD into a prediction interval on paired local data.
4. **Stronger model and validation.** Pretrained-encoder U-Net (e.g. ResNet/EfficientNet encoder), k-fold
   cross-validation, external validation on another dataset.
5. **Gestational-age estimation from HC** (the reverse direction; HC-for-GA centiles are already done).
   Only with an equation taken from its cited source and unit-tested against that source's published values.
6. **Optimisation.** ONNX export, TensorRT / ONNX Runtime inference, CPU-only deployment profile.
7. **Persistence and security.** PostgreSQL with migrations instead of the SQLite prototype database, a real
   identity provider instead of the demo login (Brief 4 #34/#35), audit log of who acknowledged / resolved each alert.
8. **Deployment.** Cloud deployment of the Docker Compose stack (GPU image optional).
9. **Usability study** with clinicians (task-based evaluation of the UI and report).
10. **Heart, next steps.** Congenital heart disease detection (hospital data + clinical validation); a
    gestational-age-matched diameter-CTR reference (e.g. Sirilert et al. 2019) once GA is captured with the image
    and the measurement method is confirmed; sensitivity of the area-ratio flag on confirmed cardiomegaly cases;
    add a four-chamber-specific view check (needs cardiac-view labels); multi-seed / 10-run training to compare
    fairly with the published FOCUS baseline; investigate the +0.027 CTR bias seen on test (not on validation);
    end-diastole frame selection from cine loops.

11. **Pregnancy monitor, next steps (Brief 4).** Appointment scheduling, so the parent view can list upcoming
    check-ups (today it says "keep your next appointment as planned"; there is no schedule data); SMS / e-mail
    notifications (alerts are in-app only); ultrasound re-dating of the gestational age; storing the analysed images
    with the visit; a reassuring parent sentence per module ("the heart-rate tracing looked normal") only once the
    module's normal result is clinically validated: today an absent alert is never shown as "normal".
