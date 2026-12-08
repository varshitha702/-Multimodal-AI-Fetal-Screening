# data/

Datasets are **not** committed (`data/raw/` is gitignored). Download HC18 from Zenodo
(doi:10.5281/zenodo.1327317) and extract it as:

```text
data/raw/HC18/
├── training_set/                       # 999 *HC.png + *HC_Annotation.png
├── test_set/                           # 335 images, no public labels
├── training_set_pixel_size_and_HC.csv
└── test_set_pixel_size.csv
```

Check it with `python scripts/check_hc18.py`.

FETAL_PLANES_DB (standard-plane gate, Feature A): Zenodo record 3904280 (doi:10.5281/zenodo.3904280),
file `FETAL_PLANES_ZENODO.zip` (2,088,522,169 bytes). Extract it as:

```text
data/raw/FETAL_PLANES_DB/
├── FETAL_PLANES_DB_data.csv            # ';'-separated: Image_name, Patient_num, Plane, Brain_plane, ..., Train
├── FETAL_PLANES_DB_data.xlsx
└── Images/                             # 12,400 PNG images
```

`python -m ml.train_planes` caches letterboxed images in `data/processed/` (gitignored) and uses the committed
split `data/splits/fetal_planes_split.csv`.

UCI Cardiotocography (CTG branch, Feature C): download
`https://archive.ics.uci.edu/static/public/193/cardiotocography.zip` and extract `CTG.xls` to
`data/raw/CTG/CTG.xls`. `python -m ml.train_ctg` uses the committed split `data/splits/ctg_split.csv`.

FOCUS (fetal heart, brief 3): Zenodo record 14597550 (doi:10.5281/zenodo.14597550), file `FOCUS-dataset.zip`
(61,152,682 bytes). Extract it in `data/raw/FOCUS/`:

```text
data/raw/FOCUS/
├── training/   validation/   testing/        # 200 / 50 / 50 cases
│   ├── images/NNN.png
│   ├── annfiles_ellipse/NNN.txt            # x y a b theta class (cardiac, thorax)
│   ├── annfiles_rectangle/NNN.txt
│   └── annfiles_mask/NNN-cardiac.png, NNN-thorax.png
```

`python -m ml.focus` rebuilds `data/splits/focus_split.csv` (it also needs FETAL_PLANES_DB to recover patient IDs).


## Brief-4 datasets (see `docs/DATASET.md`, Parts 5-10)

The PhysioNet sets are open access (ODC-By 1.0). `scripts/download_physionet.py` downloads a project and checks
every file against PhysioNet's `SHA256SUMS.txt` (re-running skips verified files):

```text
python scripts/download_physionet.py ctu-uhb-ctgdb 1.0.0 data/raw/ctu-uhb     # 1,107 files, 39.8 MB   (M1)
python scripts/download_physionet.py adfecgdb      1.0.0 data/raw/adfecgdb    #    12 files, 14.6 MB   (M2)
python scripts/download_physionet.py sufhsdb       1.0.1 data/raw/sufhsdb     #   427 files, ~790 MB   (M2)
python scripts/download_physionet.py simfpcgdb     1.0.0 data/raw/fpcg-sim    #    75 files, 33.7 MB   (M2)
python scripts/download_physionet.py ninfea        1.0.0 data/raw/ninfea      #   246 files, ~2 GB     (optional)
```

```text
data/raw/ctu-uhb/        RECORDS, NNNN.hea + NNNN.dat (FHR + UC at 4 Hz; outcomes in the .hea comments)
data/raw/adfecgdb/       rNN.edf (1 kHz, direct + 4 abdominal ECG), rNN.edf.qrs (verified fetal R-peaks)
data/raw/sufhsdb/        fN.wav/.hea (fetal PCG), mN.wav/.hea (maternal), FetalPCGSpreadsheet.xlsx (CTG 10-s FHR)
data/raw/fpcg-sim/       fetalPCG_simulatedSNR-*.dat/.hea (1 kHz, no FHR reference)
data/raw/ninfea/         see the PhysioNet page (bin, wfdb_format_ecg_and_respiration/, pwd_images/)
data/raw/maternal-risk/  Maternal Health Risk Data Set.csv
data/raw/matonia/        records.zip -> extracted/Data Records/B1_Pregnancy_dataset/, B2_Labour_dataset/ (M2)
```

Matonia et al. 2020 fetal ECG (CC0, figshare doi:10.6084/m9.figshare.10311029): download
`https://ndownloader.figshare.com/files/18736784` to `data/raw/matonia/records.zip` (195,091,538 bytes, md5
`7a8c5402c9e100ef1b9a3f63f4b7b039`) and unzip into `data/raw/matonia/extracted/`.

UCI Maternal Health Risk (CC BY 4.0): download
`https://archive.ics.uci.edu/static/public/863/maternal+health+risk.zip` and extract the CSV into
`data/raw/maternal-risk/` (md5 `7fc69b1991ca593482f0fa6d4db2ef8b`).

Inspect: `python -m ml.ctu_uhb`, `python -m ml.heartbeat_data`, `python -m ml.maternal_risk`.

## Pregnancy timeline database (Brief 4)

`data/carmentaai.db` (SQLite, gitignored; `CARMENTAAI_DATABASE_URL` to change). Create the labelled demo patients
with `python -m backend.app.db.seed` (`--reset` to rebuild). Demo data only, built from the committed public-dataset
results; no real patient data.
