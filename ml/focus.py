"""FOCUS four-chamber heart dataset: annotation parsing, cardiothoracic ratio and the leakage-safe split.

Dataset: FOCUS, "Four-chamber Ultrasound Image Dataset for Fetal Cardiac Biometric Measurement"
(Wu et al., Zenodo 10.5281/zenodo.14597550, CC BY 4.0). 300 four-chamber images with cardiac and thoracic
annotations as ellipses (``x y a b theta class``), rotated boxes and filled masks; official split 200/50/50.

What inspecting the data showed (numbers in ``outputs/focus_split_summary.json``):
* The masks are exactly the filled annotation ellipses (Dice 1.000 for all 600 masks), one component each.
* Every FOCUS image is a pixel-identical copy of a FETAL_PLANES_DB "Fetal thorax" image, so the
  FETAL_PLANES_DB patient number is a real subject ID.
* Four images occur twice with two different annotations; one of them is in both the official training and test
  sets (training/021 = testing/008 = Patient00779_Plane6_1_of_3).

Split rule (deterministic, no random seed needed): start from the official split, keep one copy of every
duplicated image (priority test > val > train, then the lowest case id), then drop any remaining image whose
patient also appears in a higher-priority split. The official test set therefore stays intact (50 images) and is
patient-disjoint from train and val.

Cardiothoracic ratio (CTR). FOCUS defines the biometric as the cardiothoracic **diameter** ratio. The paper's
evaluation text (Zhang et al., MICCAI 2025, "You Can Detect It: Fetal Biometric Estimation Using Ellipse
Detection", Sec. 3.1, citing EllipseNet, Chen et al., MICCAI 2021) states "R = bC/bT, where bC represents the
length of minor axis of the cardiac ellipse, bT represents that of the thoracic ellipse". The official toolkit
(github.com/szuboy/FOCUS-dataset, toolkit/calculate_metric_result.py) computes ``b_cardiac / b_thoracic`` from
the annotation's 4th column, which is the minor semi-axis in 98.8 % of ellipses but the major one in 37 of 600.
We use the stated definition, the **minor-axis ratio** (orientation-independent, so it also works for ellipses
fitted to a predicted mask), and keep the toolkit value as ``ctr_official`` for comparison. We also report the
cardiothoracic **area** ratio (ellipse area heart / thorax), the quantity of the clinical heart-to-chest area
ratio (Sylwestrzak & Respondek-Liberska, Prenatal Cardiology 2018, the paper's reference [19]).

Usage:  python -m ml.focus   -> writes data/splits/focus_split.csv and outputs/focus_split_summary.json
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOCUS_DIR = ROOT / "data" / "raw" / "FOCUS"
FPDB_DIR = ROOT / "data" / "raw" / "FETAL_PLANES_DB"
PLANE_SPLIT_PATH = ROOT / "data" / "splits" / "fetal_planes_split.csv"
SPLIT_PATH = ROOT / "data" / "splits" / "focus_split.csv"
SUMMARY_PATH = ROOT / "outputs" / "focus_split_summary.json"

OFFICIAL = {"training": "train", "validation": "val", "testing": "test"}
PRIORITY = {"test": 0, "val": 1, "train": 2}
CLASSES = ("cardiac", "thorax")  # names used in the annotation files; the toolkit calls the second "thoracic"


@dataclass(frozen=True)
class Ellipse:
    """FOCUS ellipse: centre (x, y) in pixels, semi-axes a and b in pixels, angle theta in degrees (OpenCV)."""

    x: float
    y: float
    a: float
    b: float
    theta: float

    @property
    def minor(self) -> float:
        return min(self.a, self.b)

    @property
    def major(self) -> float:
        return max(self.a, self.b)

    @property
    def area(self) -> float:
        return math.pi * self.a * self.b


def parse_ellipse_file(path: str | Path) -> dict[str, Ellipse]:
    """Read one ``annfiles_ellipse/NNN.txt`` file -> {"cardiac": Ellipse, "thorax": Ellipse}."""
    out: dict[str, Ellipse] = {}
    for line in Path(path).read_text().splitlines():
        items = line.split()
        if not items:
            continue
        if len(items) != 6:
            raise ValueError(f"{path}: expected 'x y a b theta class', got {line!r}")
        name = "thorax" if items[5] in ("thorax", "thoracic") else items[5]
        out[name] = Ellipse(*map(float, items[:5]))
    missing = set(CLASSES) - set(out)
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    return out


def ctr_diameter(cardiac: Ellipse, thorax: Ellipse) -> float:
    """Cardiothoracic diameter ratio: minor axis of the heart ellipse / minor axis of the thorax ellipse."""
    if thorax.minor <= 0:
        raise ValueError("thorax ellipse has no size")
    return cardiac.minor / thorax.minor


def ctr_area(cardiac: Ellipse, thorax: Ellipse) -> float:
    """Cardiothoracic area ratio: heart ellipse area / thorax ellipse area."""
    if thorax.area <= 0:
        raise ValueError("thorax ellipse has no size")
    return cardiac.area / thorax.area


def ctr_precision(pred: float, ref: float) -> float:
    """The FOCUS paper's CTR metric P = 1 - |R_true - R_pred| / R_true (higher is better)."""
    return 1.0 - abs(ref - pred) / ref


def pixel_hash(gray: np.ndarray) -> str:
    """Hash of the grayscale pixels and shape (detects identical images whatever the file encoding)."""
    h = hashlib.sha1(str(gray.shape).encode())
    h.update(np.ascontiguousarray(gray).tobytes())
    return h.hexdigest()


def _read_gray(path: Path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def load_index(focus_dir: Path = FOCUS_DIR) -> pd.DataFrame:
    """One row per FOCUS image with its official split, ellipses, CTR values and pixel hash."""
    rows = []
    for folder, split in OFFICIAL.items():
        for img in sorted((focus_dir / folder / "images").glob("*.png")):
            case = img.stem
            ell = parse_ellipse_file(focus_dir / folder / "annfiles_ellipse" / f"{case}.txt")
            c, t = ell["cardiac"], ell["thorax"]
            gray = _read_gray(img)
            rows.append({
                "image": f"{folder}/images/{img.name}", "official_split": split, "case": case,
                "width": gray.shape[1], "height": gray.shape[0], "pixel_hash": pixel_hash(gray),
                "cardiac_x": c.x, "cardiac_y": c.y, "cardiac_a": c.a, "cardiac_b": c.b, "cardiac_theta": c.theta,
                "thorax_x": t.x, "thorax_y": t.y, "thorax_a": t.a, "thorax_b": t.b, "thorax_theta": t.theta,
                "ctr": ctr_diameter(c, t), "ctr_official": c.b / t.b, "ctar": ctr_area(c, t),
            })
    if not rows:
        raise FileNotFoundError(f"No FOCUS images under {focus_dir}")
    return pd.DataFrame(rows)


def match_fetal_planes(index: pd.DataFrame, fpdb_dir: Path = FPDB_DIR) -> pd.DataFrame:
    """Add ``fpdb_image`` and ``patient`` by pixel-identical match against FETAL_PLANES_DB thorax images."""
    meta = pd.read_csv(fpdb_dir / "FETAL_PLANES_DB_data.csv", sep=";")
    meta.columns = [c.strip() for c in meta.columns]
    meta = meta.apply(lambda s: s.str.strip() if s.dtype == object else s)
    wanted = set(index["pixel_hash"])
    lookup: dict[str, tuple[str, int]] = {}
    for row in meta[meta["Plane"] == "Fetal thorax"].itertuples():
        h = pixel_hash(_read_gray(fpdb_dir / "Images" / f"{row.Image_name}.png"))
        if h in wanted:
            lookup[h] = (row.Image_name, int(row.Patient_num))
    out = index.copy()
    out["fpdb_image"] = out["pixel_hash"].map(lambda h: lookup.get(h, (None, None))[0])
    out["patient"] = out["pixel_hash"].map(lambda h: lookup.get(h, (None, None))[1]).astype("Int64")
    return out


def make_split(index: pd.DataFrame) -> pd.DataFrame:
    """Apply the official split, then remove duplicate images and cross-split patients (see module doc)."""
    df = index.copy()
    df["split"] = df["official_split"]
    df["drop_reason"] = ""
    # patients without a FETAL_PLANES_DB match get their own group (none in the real data)
    df["_group"] = df["patient"].astype("string").fillna("img:" + df["pixel_hash"])
    df["_prio"] = df["split"].map(PRIORITY)
    df = df.sort_values(["_prio", "official_split", "case"], kind="stable")

    first = ~df.duplicated("pixel_hash", keep="first")
    kept_where = df[first].set_index("pixel_hash")["image"]
    dup = ~first
    df.loc[dup, "drop_reason"] = "duplicate of " + df.loc[dup, "pixel_hash"].map(kept_where)

    live = df["drop_reason"] == ""
    best = df[live].groupby("_group")["_prio"].min()
    clash = live & (df["_prio"] > df["_group"].map(best))
    df.loc[clash, "drop_reason"] = "patient also in a higher-priority split"

    df["keep"] = df["drop_reason"] == ""
    return df.drop(columns=["_prio", "_group"]).sort_index()


def summarize(df: pd.DataFrame) -> dict:
    kept = df[df["keep"]]
    out = {
        "source": "FOCUS (Zenodo 10.5281/zenodo.14597550, CC BY 4.0), official split + leakage fixes",
        "images_total": len(df), "images_kept": len(kept),
        "matched_to_fetal_planes_db": int(df["fpdb_image"].notna().sum()),
        "patients": int(kept["patient"].nunique()),
        "dropped": df.loc[~df["keep"], ["image", "drop_reason"]].to_dict("records"),
        "duplicate_annotation_ctr_diffs": [],
        "splits": {},
    }
    for _, g in df[df.duplicated("pixel_hash", keep=False)].groupby("pixel_hash"):
        out["duplicate_annotation_ctr_diffs"].append(round(float(g["ctr"].max() - g["ctr"].min()), 4))
    for name in ("train", "val", "test"):
        part = kept[kept["split"] == name]
        entry = {"images": len(part), "patients": int(part["patient"].nunique()),
                 "ctr_mean": round(float(part["ctr"].mean()), 4), "ctr_min": round(float(part["ctr"].min()), 4),
                 "ctr_max": round(float(part["ctr"].max()), 4), "ctar_mean": round(float(part["ctar"].mean()), 4)}
        if "plane_model_split" in part:
            entry["plane_model_split"] = part["plane_model_split"].value_counts().to_dict()
        out["splits"][name] = entry
    return out


def load_split(path: Path = SPLIT_PATH, keep_only: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"case": str})
    return df[df["keep"]].reset_index(drop=True) if keep_only else df


def main() -> None:
    df = make_split(match_fetal_planes(load_index()))
    if PLANE_SPLIT_PATH.is_file():  # which split the plane classifier saw each image in (matters for routing)
        planes = pd.read_csv(PLANE_SPLIT_PATH)[["image", "split"]]
        df["plane_model_split"] = df["fpdb_image"].map(planes.set_index("image")["split"])
    cols = ["image", "case", "official_split", "split", "keep", "drop_reason", "fpdb_image", "patient",
            "plane_model_split", "width", "height", "cardiac_x", "cardiac_y", "cardiac_a", "cardiac_b",
            "cardiac_theta", "thorax_x", "thorax_y", "thorax_a", "thorax_b", "thorax_theta", "ctr",
            "ctr_official", "ctar", "pixel_hash"]
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df[[c for c in cols if c in df]].to_csv(SPLIT_PATH, index=False, float_format="%.6g")
    summary = summarize(df)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {SPLIT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
