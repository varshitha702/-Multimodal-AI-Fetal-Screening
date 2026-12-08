# Dataset cards: FOCUS (heart), HC18, FETAL_PLANES_DB, UCI CTG and the Brief-4 datasets

Brief-4 datasets (Parts 5-11): CTU-UHB intrapartum CTG (M1); adfecgdb, SUFHSDB, simulated fetal PCG and NInFEA
(M2 heartbeat); UCI Maternal Health Risk (M4); Matonia et al. 2020 fetal ECG (M2, Part 11). A usability summary
closes Part 11.

Owner: Pujari Varshitha (dataset and preprocessing), for all datasets.

# Part 1: HC18 (head segmentation and HC)

## Source

**HC18 grand challenge** (automated measurement of fetal head circumference).
T. L. A. van den Heuvel, D. de Bruijn, C. L. de Korte, B. van Ginneken, "Automated measurement of fetal head
circumference using 2D ultrasound images", *PLoS ONE* 13(8): e0200412, 2018.
Data: Zenodo, doi:10.5281/zenodo.1327317 (CC BY 4.0). The data is **not committed** to this repository
(`data/raw/` is gitignored); see `data/README.md` for the expected layout.

## Contents (as verified by `scripts/check_hc18.py`)

| Part | Files | Labels |
|---|---|---|
| `training_set/` | 999 images `NNN_HC.png` / `NNN_kHC.png` + 999 `*_Annotation.png` | Ellipse outline (1–2 px) per image |
| `training_set_pixel_size_and_HC.csv` | 999 rows: `filename, pixel size(mm), head circumference (mm)` | Reference HC in mm |
| `test_set/` | 335 images | **No public labels** |
| `test_set_pixel_size.csv` | 335 rows: `filename, pixel size(mm)` | none |

* Images are 8-bit grayscale, mostly 800 × 540 px (a few between 738 and 800 px wide, 539–563 px high).
* Pixel spacing differs per image (it is stored in the CSV and needed for mm measurements).
* Reference HC in the training CSV spans 44.3–346.4 mm.

## Findings during this project

1. **Annotations are outlines, not filled masks.** They must be filled before training (see the bug
   below and `ml/masks.py`).
2. **Repeat scans of the same fetus.** Files sharing a numeric prefix (`014_HC`, `014_2HC`, `014_3HC`) are
   repeat scans of the same fetus with nearly identical HC. 999 images → **806 groups**
   (642 single, 141 ×2, 17 ×3, 6 ×4). The split is therefore done by group.
3. **One exact duplicate.** `training_set/392_HC.png` and `392_2HC.png` are byte-identical (same pixel
   size and HC). They are in the same group, so they cannot leak across splits.
4. **Test-set filenames reuse training-set names.** `test_set/000_HC.png` is a different image from
   `training_set/000_HC.png`. Anything keyed by filename alone is ambiguous; the frontend's pixel-size lookup
   is keyed by a SHA-256 of the file bytes instead.
5. **Fitting the reference outlines reproduces the CSV HC** to an MAE of 0.009 mm (ellipse fit + Ramanujan
   perimeter), which confirms how the reference HC was defined.

## Preprocessing (`ml/masks.py`, `ml/dataset.py`)

1. Annotation outline → `cv2.fitEllipse` on all outline pixels **at original resolution** → filled ellipse.
2. Filled mask resized to 256 × 256 (area interpolation, threshold 0.5); all 999 masks non-empty
   (foreground 3.6–57.6 %, mean 30.1 %).
3. Image converted to grayscale, resized to 256 × 256 (area interpolation), scaled to [0, 1].
4. Training-only augmentation: horizontal flip, rotation ±15°, scale 0.9–1.1, brightness/contrast jitter.

## Split (`ml/split.py` → `data/splits/hc18_split.csv`, committed)

Seed 42, 70/15/15 **by examination group**, stratified by HC quintile. HC18 has no patient IDs, so the group
prefix is the best available proxy; this is documented as an image-group-level split, not a verified
patient-level split.

| Split | Images | Groups | HC range (mm) | Mean HC (mm) |
|---|---|---|---|---|
| train | 696 | 565 | 44.3 – 346.4 | 175.3 |
| val | 152 | 120 | 56.8 – 335.0 | 172.7 |
| test | 151 | 121 | 60.3 – 323.3 | 171.7 |

The official 335-image test set has no public labels and is used only for qualitative demos
(`docs/screenshots/official_test_set_qualitative.png`).

## The empty-mask bug (found and fixed)

The original trainer resized the outline to 128 × 128 with nearest-neighbour **before** filling it, which broke
the 1-px outline so that **999 / 999 masks came out empty**; the epsilon-smoothed Dice then reported a fake
1.0. Evidence and fix: `docs/evidence/README.md`, `docs/screenshots/mask_bug_before_after.png`.

## Ethics and privacy

HC18 is a public, de-identified research dataset. The application does not store uploaded images.
Do not upload identifiable patient data to demos.

# Part 2: FETAL_PLANES_DB (standard-plane quality gate, Feature A)

## Source

X. P. Burgos-Artizzu, D. Coronado-Gutiérrez, B. Valenzuela-Alcaraz, E. Bonet-Carne, E. Eixarch, F. Crispi,
E. Gratacós, "Evaluation of deep convolutional neural networks for automatic classification of common
maternal fetal ultrasound planes", *Scientific Reports* 10, 10200 (2020). Data: Zenodo record 3904280
(doi:10.5281/zenodo.3904280, CC BY 4.0). Not committed (`data/raw/` is gitignored); layout in `data/README.md`.

## Contents (verified after download)

* 12,400 PNG images from **1,792 patients**, 18–40 weeks of gestation, routine screening at two Barcelona hospitals.
  Machines: Voluson E6 (5,862), Aloka (5,114), Voluson S10 (1,082), other (342).
* `FETAL_PLANES_DB_data.csv` (`;`-separated, last column name `Train ` has a trailing space):
  `Plane` (6 classes), `Brain_plane` (Trans-thalamic / Trans-cerebellum / Trans-ventricular / Other /
  Not A Brain), `Patient_num`, and the **official** `Train` flag (1 = train, 0 = test).
* The official train and test sets share **no patients** (896 / 896).

## Split (`ml/train_planes.py` → `data/splits/fetal_planes_split.csv`, committed)

* **test** = official `Train == 0` rows, untouched (final evaluation only).
* official `Train == 1` rows → **train / val by `Patient_num`** (15 % of patients to val, seed 42), so no
  patient has images in both. The script asserts this.

| Plane | train | val | test | total |
|---|---|---|---|---|
| Fetal brain | 1,402 | 218 | 1,472 | 3,092 |
| Fetal abdomen | 309 | 44 | 358 | 711 |
| Fetal femur | 454 | 62 | 524 | 1,040 |
| Fetal thorax | 934 | 124 | 660 | 1,718 |
| Maternal cervix | 848 | 133 | 645 | 1,626 |
| Other | 2,144 | 457 | 1,612 | 4,213 |
| **Images (patients)** | **6,091 (762)** | **1,038 (134)** | **5,271 (896)** | **12,400 (1,792)** |

Brain sub-planes (train / val / test): Trans-thalamic 755 / 118 / 765, Trans-cerebellum 319 / 56 / 339,
Trans-ventricular 263 / 32 / 302, Other 65 / 12 / 66.

## Preprocessing

Grayscale → **letterbox** to a square (aspect ratio kept, black padding, which matches the ultrasound
background) → resize → replicate to 3 channels → ImageNet normalisation (`ml/planes.py`, shared by training
and inference). Training-only augmentation on the GPU: horizontal flip, rotation ±12°, scale 0.85–1.15,
shift ±6 %, contrast/brightness/gamma jitter.

## Known domain gap with HC18

FETAL_PLANES_DB images span 18–40 weeks of gestation (two BCNatal sites, Hospital Clínic and Hospital Sant Joan de Déu, Barcelona; paper, Methods). HC18 (Netherlands) contains
many **early-gestation** images (reference HC < 100 mm, about ≤ 16 weeks), and every HC18 image has black
anonymisation boxes. Both affect how often the gate accepts HC18 images (see `docs/MODEL_CARD.md`).

# Part 3: UCI Cardiotocography (CTG branch, Feature C)

## Source

D. Ayres-de-Campos, J. Bernardes, A. Garrido, J. Marques-de-Sá, L. Pereira-Leite, "SisPorto 2.0: a program for
automated analysis of cardiotocograms", *J Matern Fetal Med* 9(5):311-318, 2000 (PMID 11132590). UCI Machine Learning
Repository, dataset 193 "Cardiotocography" (CC BY 4.0), file `CTG.xls`. Not committed (`data/raw/` is
gitignored); download: `https://archive.ics.uci.edu/static/public/193/cardiotocography.zip` into
`data/raw/CTG/`.

## Contents (verified by `ml/ctg.py` and `tests/test_ctg.py`)

* 2,126 CTG records; NSP labels **Normal 1,655 / Suspect 295 / Pathological 176**, as documented by UCI.
* The 21 features are read from the **`Data`** sheet, where AC, FM, UC, DL, DS and DP are **per-second rates**
  (e.g. record CTG0002: 4 accelerations / 627 s = 0.00638). The `Raw Data` sheet holds counts; the loader checks
  that both sheets are row-aligned (columns `b`, `e`, `NSP`) and uses `SegFile` (CTG0001…) as the record id.
* No missing values. **10 groups of identical feature vectors (22 records), each group with one label**; they
  are kept together in one split so no duplicate can leak between train and test.

## Split (`data/splits/ctg_split.csv`, committed)

70/15/15 stratified by NSP, seed 42, by duplicate group: train 1,488, val 317, test 321 (class counts in
`docs/MODEL_CARD.md`). The UI's "load example" records come from the **test** split.

## Different patients

The CTG records and the ultrasound images (HC18, FETAL_PLANES_DB) come from different hospitals, countries
and patients. Nothing links a CTG record to an image; the screening summary is therefore rule-based and
illustrative (see the model card).

# Part 4: FOCUS (fetal heart: heart and thorax segmentation, cardiothoracic ratio)

## Source

S. Wu, H. Zhang, T. Ye, H. Xie, P. Zeng, Q. Sun, P. Wang, B. Huang, L. Du, G. Wu, "FOCUS: Four-chamber Ultrasound
Image Dataset for Fetal Cardiac Biometric Measurement", Zenodo record 14597550 (doi:10.5281/zenodo.14597550,
CC BY 4.0), version 1.0, 2025. File `FOCUS-dataset.zip` (61,152,682 bytes). Not committed (`data/raw/` is
gitignored). Companion paper: H. Zhang, H. Xie, T. Ye, S. Wu, "You Can Detect It: Fetal Biometric Estimation Using
Ellipse Detection", MICCAI 2025, LNCS, doi:10.1007/978-3-032-04927-8_65 (open access at papers.miccai.org,
paper 5236). Toolkit: github.com/szuboy/FOCUS-dataset (MIT licence).

## Contents (verified by `ml/focus.py` and `tests/test_focus.py`)

* 300 grayscale PNG four-chamber images (959 × 661 px for 236 of them; others 1137 × 787, 961 × 663, 740 × 448,
  640 × 392), official split `training/` 200, `validation/` 50, `testing/` 50.
* Per image: `annfiles_ellipse/NNN.txt` with one line per structure, `x y a b theta class` (centre, semi-axes in
  px, angle in degrees in OpenCV's convention, class `cardiac` or `thorax`); `annfiles_rectangle/` (rotated boxes,
  DOTA format); `annfiles_mask/NNN-cardiac.png` and `NNN-thorax.png` (RGB, 0/255).
* **Masks are exactly the filled ellipses** (Dice 1.000 for all 600 masks), one connected component each, none
  empty, the heart always inside the thorax. The loader still asserts all three (lesson from the HC18 mask bug).
* The 4th column `b` is the minor semi-axis in 563 of 600 ellipses, but the major one in 37 (35 thorax).
* **Every image is a pixel-identical copy of a FETAL_PLANES_DB "Fetal thorax" image** (the README says it is
  "sourced from public FETAL_PLANE database"), so the FETAL_PLANES_DB `Patient_num` is a real subject ID:
  300 images, 215 patients (the paper says 217).
* **4 images appear twice with two different annotations**; one of them is in both the official training and test
  sets (`training/021` = `testing/008` = `Patient00779_Plane6_1_of_3`). The CTR differences between the two
  annotations of the same image are 0.002, 0.012, 0.014 and 0.038 (a small, informal view of annotation
  repeatability).

## Measurement definition (cited)

FOCUS defines the biometric as the cardiothoracic **diameter** ratio (CTR). The paper's evaluation section states
"R = bC/bT, where bC represents the length of minor axis of the cardiac ellipse, bT represents that of the
thoracic ellipse" (citing EllipseNet, Chen et al., MICCAI 2021). The official toolkit computes `b_cardiac /
b_thoracic` straight from the 4th column. We implement the stated definition, the **minor-axis ratio**, so it is
independent of how an ellipse is parameterised (needed for ellipses fitted to predictions), and keep the toolkit
value as `ctr_official`; the two differ in 37 of 300 images (mean absolute difference over all 300: 0.005). We also report the
**area ratio** CTAR (heart ellipse area / thorax ellipse area). Brief 4 (#30): the area ratio is checked against
the ASE 2023 limit (normal < 0.34; MODEL_CARD, heart size reference); the diameter ratio is reported only.

## Split (`python -m ml.focus` → `data/splits/focus_split.csv`, committed)

Official split, then (1) keep one copy of each duplicated image (priority test > val > train, then lowest case id)
and (2) drop any image whose patient also appears in a higher-priority split (none were left after step 1).
Result: **train 196 / val 50 / test 50 images, 143 / 35 / 37 patients, no patient in two splits**; the official
test set is unchanged, so test metrics are comparable with the published baselines. Dropped: `training/021`
(same image as `testing/008`), `training/022`, `training/040`, `training/109` (duplicates inside training).
Summary: `outputs/focus_split_summary.json`.

## Overlap with the plane classifier (matters for routing, step 2 of brief 3)

The plane classifier was trained on our patient-level split of FETAL_PLANES_DB, so some FOCUS images were
**training images of the plane model**. The column `plane_model_split` records it: of the 50 FOCUS test images,
37 were in the plane model's train split, 2 in val and 11 in test. Routing accuracy on FOCUS must therefore be
measured only on images from the plane model's **test** split (123 of the 296 kept FOCUS images).

## Different patients

FOCUS patients are FETAL_PLANES_DB patients (Barcelona); HC18 (Nijmegen) and UCI CTG (Porto) are different
patients again. No record links a heart image, a head image and a CTG.

# Part 5: CTU-UHB Intrapartum Cardiotocography Database (M1: FHR analysis and acidaemia model)

## Source

V. Chudáček, J. Spilka, M. Burša, P. Janků, L. Hruban, M. Huptych, L. Lhotská, "Open access intrapartum CTG
database", *BMC Pregnancy and Childbirth* 14:16, 2014, doi:10.1186/1471-2393-14-16 (open access, PMC3898997).
PhysioNet `ctu-uhb-ctgdb` version 1.0.0, doi:10.13026/C22013, **Open Data Commons Attribution License v1.0**
(open access, no credentialing). Also cite PhysioNet as PhysioNet asks. Downloaded with
`python scripts/download_physionet.py ctu-uhb-ctgdb 1.0.0 data/raw/ctu-uhb`: 1,107 files, 39.8 MB, every file
verified against PhysioNet's `SHA256SUMS.txt`.

## Contents (verified by `python -m ml.ctu_uhb`)

* **552 recordings** (`NNNN.dat` + `.hea`), 1001-1506 and 2001-2046 (the 2xxx records are the caesarean sections).
  Two signals at **4 Hz**: FHR (bpm) and UC. Length 60.0-90.1 min (median 71.7 min).
* Header comments hold the outcomes (pH, BDecf, pCO2, BE, Apgar1, Apgar5), neonatal descriptors (gestational
  weeks 37-43, weight, sex), maternal risk factors, delivery descriptors and signal information
  (`Rec. type`, `Pos. II.st.` = sample index where the second stage starts, `Sig2Birth`).
* **Inclusion criteria (paper):** singleton, > 36 weeks, no known developmental defects, second stage ≤ 30 min,
  recording ending ≤ 90 min before delivery, umbilical artery pH available, **≤ 50 % missing signal in the
  first stage**. 46 caesarean sections, of which 16 were included because pH ≤ 7.05.
* **Recording device** (`Rec. type`): 1 = ultrasound Doppler **413**, 2 = direct scalp electrode **102**,
  12 = ultrasound then scalp electrode **35**, -1 = not recorded **2** (paper: US 412, DECG 102, US-DECG 35,
  N/A 3).

## Signal quality

* **Signal loss is encoded as FHR = 0.** 19.1 % of all 9,825,177 FHR samples are exactly 0; none are NaN. The paper
  does not state the encoding; it is read from the data. Per-record loss (whole recording, including the second
  stage): median 18.3 %, IQR 8.9-27.0 %, max 53.5 %; **5 records exceed 50 %** (allowed, because the paper's
  50 % limit applies to the first stage only).
* Artefacts remain in the non-zero values: **1,719 samples between 0 and 50 bpm** (minimum 30 bpm) and
  **76 above 240 bpm** (maximum 293 bpm). The paper reports noisy data of 12-23 % per window, worst in the
  second stage. Artefact rejection is part of M1, not of the loader.

## Outcomes and the acidaemia threshold

| Definition | Records | Source |
|---|---|---|
| pH missing | 0 | (inclusion criterion) |
| **pH ≤ 7.05 ("pathological")** | **44 (8.0 %)** | Chudáček 2014: "pH ≤7.05 [16] is used as a threshold by most studies"; [16] = Amer-Wåhlin & Maršál, *Semin Fetal Neonatal Med* 16:29-35, 2011 |
| pH < 7.05 | 40 | |
| pH < 7.10 | 56 | Chudáček 2014, refs [67, 68] |
| pH < 7.15 / ≤ 7.15 | - / 113 | Chudáček 2014, refs [69, 70] |
| pH < 7.20 | 177 | Chudáček 2014, ref [71] |
| BDecf ≥ 12 mmol/L | 18 (11 missing BDecf) | all 18 also have pH < 7.05 |
| Apgar 5 min < 7 | 19 | the paper's Table 2 prints "AS5 < 7: 50"; we count 19 from the headers (14 × 6, 1 × 5, 4 × 4) and cannot reproduce 50 |

pH range 6.85-7.47 (median 7.25, IQR 7.17-7.30). **M1b uses pH ≤ 7.05 as the positive class (44 of 552)**,
the threshold the dataset paper names as the most common one. 44 positives is small: the confidence intervals
on AUC, sensitivity and specificity will be wide and must be reported.

## Intended use and limits

Intrapartum (labour, ≥ 37 weeks) traces from one hospital (UHB Brno, 2010-2012). The FIGO analysis and the
acidaemia model are therefore validated **for labour CTG only**; antenatal CTG earlier in pregnancy is
out of the dataset's range and the UI must say so. The expert FIGO annotations are not part of v1.0.0, so
the FIGO classifier cannot be scored against clinicians on this database; it is tested against synthetic
traces with known answers instead.

# Part 6: Abdominal and Direct Fetal ECG Database (adfecgdb; M2 reference accuracy)

## Source

J. Jezewski, A. Matonia, T. Kupka, D. Roj, R. Czabanski, "Determination of the fetal heart rate from abdominal
signals: evaluation of beat-to-beat accuracy in relation to the direct fetal electrocardiogram",
*Biomed Tech (Berl)* 57(5):383-394, 2012, doi:10.1515/bmt-2011-0130. PhysioNet `adfecgdb` 1.0.0,
doi:10.13026/C2RP4B, ODC-By 1.0. 12 files, 14.6 MB, checksums verified.

## Contents (verified by `python -m ml.heartbeat_data --only adfecgdb`)

| Record | Length | Channels | Annotated fetal R-peaks | Median FHR | Intervals outside 50-240 bpm |
|---|---|---|---|---|---|
| r01 | 300 s | Direct_1 + Abdomen_1-4 | 644 | 127.7 | 0 |
| r04 | 300 s | same | 632 | 125.5 | 0 |
| r07 | 300 s | same | 627 | 126.1 | 0 |
| r08 | 300 s | same | 651 | 129.3 | 0 |
| r10 | 300 s | same | 637 | 131.6 | 4 |

* 1 kHz EDF files read with `wfdb.io.convert.read_edf`; annotations `rNN.edf.qrs` ("verified beat
  annotations", all type N). **3,191 annotated beats** in total, 5 women, 38-41 weeks (labour).
* r10 has 4 beat-to-beat intervals giving < 50 or > 240 bpm (min 12, max 1,463 bpm): a missed or doubled
  annotation; scoring must use windowed rates (not single intervals) or exclude those intervals.
* **The five records are five of the twelve labour records of Matonia et al. 2020 (Part 11)**: r01 = B2_Labour_01,
  r04 = 07, r07 = 10, r08 = 11, r10 = 02 (identical annotated beat intervals; mean difference ≤ 1.3 ms over the
  first 100 intervals, checked 8 Dec 2026). They must never be split across development and test.

## Intended use

**The only dataset with beat-level fetal reference**, so it gives M2's honest accuracy number: estimate FHR from
the abdominal channels and compare with the annotated R-peaks (bpm MAE, % within ± 5 bpm, Bland-Altman).
Five records means the method has to be signal processing with no training, or a leave-one-record-out design.

# Part 7: Shiraz University Fetal Heart Sounds Database (SUFHSDB; M2 phonocardiogram)

## Source

M. Samieinasab, R. Sameni, "Fetal phonocardiogram extraction using single channel blind source separation",
23rd Iranian Conference on Electrical Engineering, 2015, doi:10.1109/IranianCEE.2015.7146186. PhysioNet `sufhsdb`
1.0.1, doi:10.13026/42eg-8e59, ODC-By 1.0. 427 files, 827.6 MB, checksums verified (one file, `f75.wav`, failed
its checksum on the first pass and was re-downloaded).

## Contents (verified by `python -m ml.heartbeat_data --only sufhsdb`)

* **120 fetal recordings** (`fN.wav`, plus `-1` / `-2` suffixes for twins and repeats) and **92 maternal**
  recordings (`mN.wav`), JABES electronic stethoscope, WAV at **8 kHz or 16 kHz** (the page says 16 kHz and a few
  at 44.1 kHz; the files show 8 and 16 kHz). Length 28.6-133.2 s, median 90.4 s. Gestational age 26-41 weeks.
* Spreadsheet `FetalPCGSpreadsheet.xlsx`, one row per subject: gravidity, BMI, gestational weeks, sex, age, clinical
  history and **"CTG Heart-rate (BPM). Each number corresponds to the average fetal heart-rate over 10 seconds of
  the signal, whenever available. Brackets denote unreported values"** (e.g. `[]-142-130-135-136`).
* Subject IDs map to records as `F93NNN` → `fNNN`; twin rows (`17-1: right twin`) → `f17-1` (`ml.heartbeat_data.
  sufhsdb_record_name`, tested). The 4 twin "parent" rows (F93017, F93023, F93031, F93050) have no record of their
  own; their twins' recordings are listed separately.
* **104 fetal recordings have a CTG reference: 654 reported 10-s windows**, 118-183 bpm (2-9 windows per record).
  For every record, windows × 10 s ≤ recording length + 10 s, consistent with windows counted from the start of
  the recording. **That alignment is our reading, not documented**; M2 must check it (e.g. agreement of the
  first vs last window) before trusting window-level errors.

## Intended use

Real fetal heart sounds recorded with an electronic stethoscope: the closest public data to a "home or clinic
heartbeat recording". The CTG averages give a **window-level** reference (10-s mean FHR), not a beat-level one.

# Part 8: Simulated Fetal Phonocardiograms (simfpcgdb)

## Source

M. Cesarelli, M. Ruffo, M. Romano, P. Bifulco, "Simulation of foetal phonocardiographic recordings for testing of
FHR extraction algorithms", *Comput Methods Programs Biomed* 107(3):513-523, 2012. PhysioNet `simfpcgdb` 1.0.0,
doi:10.13026/C2GW25, ODC-By 1.0. 75 files, 33.7 MB, checksums verified.

## Contents (verified by `python -m ml.heartbeat_data --only simfpcg`)

* 37 records, 1 kHz, 478 s each, SNR from -26.7 to -4.4 dB (encoded in the file name).
* **No FHR reference in the files**: the headers carry no comments and there is no annotation file. The page
  refers to the paper for the simulation details.

## Intended use

**Not usable for an accuracy number.** At most a robustness check (does the estimator give a stable,
physiological rate as SNR drops?), clearly labelled as such.

# Part 9: NInFEA (non-invasive multimodal foetal ECG-Doppler dataset)

## Source

E. Sulas, M. Urru, R. Tumbarello, L. Raffo, R. Sameni, D. Pani, "A non-invasive multimodal foetal ECG-Doppler
dataset for antenatal cardiology research", *Scientific Data* 8:30, 2021, doi:10.1038/s41597-021-00811-3.
PhysioNet `ninfea` 1.0.0, doi:10.13026/393a-ky74, ODC-By 1.0. 246 files, 2,094.6 MB, checksums verified.

## Contents (WFDB headers read with `wfdb.rdheader`; women and weeks from the PhysioNet page)

* **60 records** in `wfdb_format_ecg_and_respiration/` at **2,048 Hz**, 34 channels (24 unipolar abdominal,
  3 bipolar thoracic = maternal ECG, 4 DC, maternal respiration, sawtooth, sync), 7.5-119.8 s (mean 30.5 s);
  60 pulsed-wave Doppler images in `pwd_images/`; MATLAB code for the Doppler envelope in `code/`.
* From the page: 39 women at **21-27 weeks**, healthy fetuses only. The headers carry no gestational age per record.
* **No numeric FHR or beat annotation.** A reference would have to be extracted from the Doppler images.

## Intended use

Optional. The only dataset in the mid-pregnancy range, but without a ready reference it is not used for M2's
accuracy number in this project (Phase-2: Doppler-envelope reference).

# Part 10: UCI Maternal Health Risk (M4)

## Source

M. Ahmed, M. A. Kashem, "Maternal Health Risk", UCI Machine Learning Repository dataset 863, 2020,
doi:10.24432/C5DP5D, **CC BY 4.0**. File `Maternal Health Risk Data Set.csv` (30,290 bytes,
md5 7fc69b1991ca593482f0fa6d4db2ef8b) from `https://archive.ics.uci.edu/static/public/863/maternal+health+risk.zip`.
Collected from hospitals and clinics in rural Bangladesh (UCI description).

## Contents (verified by `python -m ml.maternal_risk`)

* 1,014 rows, 6 features (Age, SystolicBP, DiastolicBP, BS mmol/L, BodyTemp °F, HeartRate bpm) → RiskLevel.
  No missing values. Labels: low 406 / mid 336 / high 272.
* **Only 452 rows are unique: 562 rows (55 %) are exact copies of another row** (866 rows sit in a duplicate
  group). Counted on unique rows the balance changes to low 234 / mid 106 / high 112. A random row split would
  put copies of the same row in train and test and inflate every metric.
* **35 feature vectors appear with two different labels** (416 unique feature vectors among 452 unique rows), so
  no model can be 100 % correct on them.
* Implausible values: HeartRate 7 bpm in 2 rows; Age 10-70 (54 rows under 15). Kept as published, reported.

## Intended use

M4 maternal context only (not a diagnosis). Split by unique feature vector (all copies and conflicting labels of
one vector in the same split), and report metrics on the de-duplicated test set.

# Part 11: Matonia et al. 2020, fetal ECG with reference heartbeats (M2 held-out test)

## Source

A. Matonia, J. Jezewski, T. Kupka et al., "Fetal electrocardiograms, direct and abdominal with reference heartbeats annotations", *Scientific Data* 7:200, 2020,
doi:10.1038/s41597-020-0538-z. Data: figshare doi:10.6084/m9.figshare.10311029, **CC0**. One zip, 195.1 MB, md5
verified. Found through the Gemini research report and checked against the paper (PMC7316827) and the files.

## Contents (verified from the files)

| Set | Records | Length | Signals | Reference |
|---|---|---|---|---|
| B1 pregnancy | 10 | 20 min (598,900 samples at 500 Hz) | 8 columns: 4 filtered abdominal leads + 4 maternal-suppressed signals | fetal R peaks at 500 Hz with a flag (1 = "correctly verified" by an expert, 0 = could not be verified) |
| B2 labour | 12 | 5 min (150,000 samples at 500 Hz) | same 8 columns + direct scalp FECG at 1 kHz | fetal R peaks of the direct FECG (1 kHz), expert verified |

* Gestational age: B1 32-42 weeks, B2 38-42 weeks (per set; not per record). KOMPOREL system, 4 abdominal electrodes
  around the navel, reference above the pubic symphysis.
* Text files use a decimal comma and tabs; the paper does not list the column order. Columns 1-4 have the large
  maternal QRS (filtered abdominal leads), 5-8 do not (maternal suppressed); M2 uses only columns 1-4.
* The paper is inconsistent about B1: the Data Records say the fetal R peaks were verified by experts, the Technical
  Validation says B1 was used "only to optimize particular parameters" because of a lack of expert verification.
  M2 uses only beats flagged 1 and treats B1 as the weaker reference.
* B2_Labour_01, 02, 07, 10, 11 are the PhysioNet adfecgdb records (Part 6).

## Intended use

M2 held-out test: B2 03, 04, 05, 06, 08, 09, 12 (labour, direct-ECG reference) and B1 01-10 (pregnancy). The
adfecgdb / B2 overlap records are the development set.

## Brief-4 usability summary

| Module | Dataset | Usable? | Reference / label | Main limitation |
|---|---|---|---|---|
| M1 FHR analysis | CTU-UHB | Yes | umbilical pH (all 552) | intrapartum only; no expert FIGO labels |
| M1 acidaemia model | CTU-UHB | Evaluated, cut | pH ≤ 7.05: 44 / 552 | signal is delivery mode / signal loss (MODEL_CARD M1b) |
| M2 heartbeat (ECG), development | adfecgdb | Yes | 3,191 verified R-peaks | 5 records; = 5 Matonia B2 records |
| M2 heartbeat (ECG), test | Matonia B1 + B2 | Yes, held-out accuracy | expert-verified R peaks | 17 records; B1 reference weaker |
| M2 heartbeat (sound) | SUFHSDB | Yes, window-level (alignment supported by the ±1-window shift check) | 10-s CTG averages | window-level reference |
| M2 robustness | simfpcgdb | No accuracy number | none | simulated, no FHR in files |
| M2 (optional) | NInFEA | Not used | Doppler images only | no numeric reference |
| M4 maternal risk | UCI 863 | Yes, split by feature vector (`data/splits/maternal_split.csv`) | low / mid / high | 55 % duplicate rows, 35 label conflicts; mid risk barely separable |
