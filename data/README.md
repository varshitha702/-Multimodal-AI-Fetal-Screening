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

