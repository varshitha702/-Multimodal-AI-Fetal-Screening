"""Run the FIGO 2015 analysis (ml/figo.py) on every CTU-UHB record and save a feature table (Brief 4, M1a/M1b).

    python -m ml.ctu_features            # -> outputs/ctu_features.csv, outputs/ctu_features_summary.json

Two segments per record: the whole recording and the first stage of labour only (samples before `Pos. II.st.`;
FIGO's definitions are written for the first stage and CTU-UHB's second-stage signal is the noisiest, see
docs/DATASET.md Part 5). Outcomes from the headers are copied for M1b. Academic research prototype.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ml.ctu_uhb import parse_header_fields
from ml.fhr import clean_fhr
from ml.figo import analyse

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ctu-uhb"
OUT_CSV = ROOT / "outputs" / "ctu_features.csv"
OUT_SUMMARY = ROOT / "outputs" / "ctu_features_summary.json"
HEADER_KEEP = {"pH": "ph", "BDecf": "bdecf", "Apgar1": "apgar1", "Apgar5": "apgar5", "Gest. weeks": "ga_weeks",
               "Rec. type": "rec_type", "Pos. II.st.": "stage2_start_sample", "Deliv. type": "deliv_type"}


def features_for(name: str) -> list[dict]:
    import wfdb

    rec = wfdb.rdrecord(str(RAW / name))
    fhr = rec.p_signal[:, rec.sig_name.index("FHR")]
    uc = rec.p_signal[:, rec.sig_name.index("UC")]
    hdr = parse_header_fields((RAW / f"{name}.hea").read_text())
    meta = {"record": name, **{v: hdr.get(k, np.nan) for k, v in HEADER_KEEP.items()}}
    s2 = hdr.get("Pos. II.st.", np.nan)
    segments = {"full": slice(None)}
    if np.isfinite(s2) and 0 < s2 <= fhr.size:
        segments["stage1"] = slice(0, int(s2))
    rows = []
    for seg, sl in segments.items():
        r = analyse(clean_fhr(fhr[sl], rec.fs), uc=uc[sl], ga_weeks=meta["ga_weeks"])
        rows.append({**meta, "segment": seg, "figo_category": r.category or "not_assessable",
                     "figo_reasons": " | ".join(r.reasons), **r.features})
    return rows


def main() -> None:
    names = (RAW / "RECORDS").read_text().split()
    with ProcessPoolExecutor() as ex:
        rows = [row for rs in ex.map(features_for, names, chunksize=4) for row in rs]
    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    summary = {}
    for seg, g in df.groupby("segment"):
        acid = g["ph"] <= 7.05
        summary[seg] = {
            "records": len(g),
            "figo_category_counts": g["figo_category"].value_counts().to_dict(),
            "category_vs_ph_le_7_05": {c: {"n": int((g.figo_category == c).sum()),
                                           "acidaemic": int(((g.figo_category == c) & acid).sum())}
                                       for c in sorted(g.figo_category.unique())},
            **{f"{c}_quartiles": [round(float(v), 2)
                                  for v in np.nanpercentile(g[c].astype(float), [0, 25, 50, 75, 100])]
               for c in ["duration_min", "baseline_bpm", "variability_bpm", "accelerations", "decelerations",
                         "decel_prolonged", "contractions_per_10min", "signal_loss_pct", "usable_pct"]},
            "uc_usable_records": int(g["uc_usable"].sum()),
            "tachysystole_records": int(g["tachysystole"].sum()),
        }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    json.dump(summary, sys.stdout, indent=2)


if __name__ == "__main__":
    main()
