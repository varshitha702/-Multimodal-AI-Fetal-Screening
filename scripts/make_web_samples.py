"""Sample recordings for the website's new-visit flow ("Try a sample" buttons), cut from public datasets.

    python scripts/make_web_samples.py

Writes frontend/public/samples/:
* ctg_CTU-UHB_1004_stage1.csv, ctg_CTU-UHB_1007_stage1.csv: first-stage FHR + UC (4 Hz) of CTU-UHB records 1004
  and 1007 (Chudacek et al. 2014, PhysioNet, ODC-By 1.0), the same segments the demo patients use.
* frontend/src/lib/hero-trace.json: minutes 15-35 of CTU-UHB 1004 (first stage) at 1 Hz with the FIGO 2015 analysis
  of that window (ml/figo.py): the real trace the landing page opens with, and the numbers its annotations quote.
* heartbeat_Matonia_B1_05_60s.csv: first 60 s of the 4 abdominal ECG channels (500 Hz) of Matonia et al. 2020
  B1_Pregnancy_05 (CC0).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ml.ctu_uhb import parse_header_fields
from ml.evaluate_heartbeat import FS_ABDOMINAL, read_abdominal

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "frontend" / "public" / "samples"


def ctg(record: int) -> None:
    import wfdb

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        rec = wfdb.rdrecord(str(ROOT / "data" / "raw" / "ctu-uhb" / str(record)))
    hea = ROOT / "data" / "raw" / "ctu-uhb" / f"{record}.hea"
    s2 = int(parse_header_fields(hea.read_text())["Pos. II.st."])
    fhr = rec.p_signal[:s2, rec.sig_name.index("FHR")]
    uc = rec.p_signal[:s2, rec.sig_name.index("UC")]
    df = pd.DataFrame({"time_s": np.arange(fhr.size) / rec.fs, "fhr": fhr, "uc": uc})
    df.to_csv(OUT / f"ctg_CTU-UHB_{record}_stage1.csv", index=False, float_format="%.2f")
    print(record, f"{fhr.size / rec.fs / 60:.1f} min")


def hero_trace(record: int = 1004, start_min: int = 15, minutes: int = 20) -> None:
    import json

    from ml.fhr import clean_fhr
    from ml.figo import analyse

    d = pd.read_csv(OUT / f"ctg_CTU-UHB_{record}_stage1.csv")
    seg = d.fhr.to_numpy()[start_min * 240:(start_min + minutes) * 240]
    r = analyse(clean_fhr(seg, 4.0))
    per_s = seg.reshape(-1, 4)
    fhr = [None if np.all(v == 0) else round(float(v[v > 0].mean()), 1) for v in per_s]
    out = {"source": f"CTU-UHB record {record}, first stage, minutes {start_min}-{start_min + minutes}",
           "licence": "ODC-By 1.0 (Chudacek et al. 2014, PhysioNet)", "fs_hz": 1, "fhr": fhr,
           "figo_category": r.category, "baseline_bpm": round(float(r.baseline_bpm), 1),
           "variability_bpm": round(float(r.variability_bpm), 1),
           "accelerations": [{"start_s": e.start_s, "end_s": e.end_s, "peak_s": e.peak_s,
                              "amplitude_bpm": round(e.amplitude_bpm, 1)} for e in r.accelerations],
           "decelerations": len(r.decelerations)}
    (ROOT / "frontend" / "src" / "lib" / "hero-trace.json").write_text(json.dumps(out, separators=(",", ":")))
    print(out["figo_category"], out["baseline_bpm"], out["variability_bpm"], out["accelerations"])


def heartbeat() -> None:
    d = ROOT / "data" / "raw" / "matonia" / "extracted" / "Data Records" / "B1_Pregnancy_dataset" / "B1_Pregnancy_05"
    x = read_abdominal(d / "B1_abSignals_05.txt")[: int(60 * FS_ABDOMINAL)]
    pd.DataFrame(x).to_csv(OUT / "heartbeat_Matonia_B1_05_60s.csv", index=False, header=False, float_format="%.4f")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ctg(1004)
    ctg(1007)
    heartbeat()
    hero_trace()
