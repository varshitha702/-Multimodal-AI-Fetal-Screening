"""Heartbeat datasets for Brief 4, M2: inspection helpers and the reference each dataset offers.

* adfecgdb (PhysioNet, Jezewski et al. 2012): 5 × 5-min abdominal + direct fetal ECG at 1 kHz with verified fetal
  R-peak annotations (`.edf.qrs`). Reference = beat-to-beat FHR from the annotations.
* SUFHSDB (PhysioNet, Samieinasab & Sameni 2015): fetal phonocardiograms (stethoscope); the spreadsheet gives the
  CTG heart rate averaged over consecutive 10-s windows for some subjects. Reference = those CTG averages.
* simfpcgdb (PhysioNet, Cesarelli et al. 2012): simulated fetal PCGs; the files carry no FHR value, so there is no
  reference to score against without the simulator parameters.
* NInFEA (PhysioNet, Sulas et al. 2021): 27-channel fetal ECG with synchronised pulsed-wave Doppler images; no
  numeric FHR reference is provided.

Run `python -m ml.heartbeat_data` for the summary in docs/DATASET.md.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

RAW = Path("data/raw")
SUFHSDB_SHEET = RAW / "sufhsdb" / "FetalPCGSpreadsheet.xlsx"
# Plausible fetal heart rate band used only to flag annotation gaps in the inspection, not a clinical threshold.
PLAUSIBLE_BPM = (50.0, 240.0)


def parse_ctg_cell(cell) -> list[float | None]:
    """Parse a SUFHSDB CTG cell such as '[]-142-130-135' into [None, 142.0, 130.0, 135.0].

    '[]' marks an unreported 10-s window (per the spreadsheet's column title); it keeps its position so later
    windows stay aligned with the recording.
    """
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return []
    if isinstance(cell, (int, float)):
        return [float(cell)]
    out: list[float | None] = []
    for tok in str(cell).strip().split("-"):
        tok = tok.strip()
        if tok == "[]":
            out.append(None)
        elif re.fullmatch(r"\d+(\.\d+)?", tok):
            out.append(float(tok))
        elif tok:
            raise ValueError(f"unexpected CTG token {tok!r} in {cell!r}")
    return out


def sufhsdb_record_name(subject_id: str) -> str:
    """Map a spreadsheet 'Subject ID' to a record name: 'F93017' -> 'f17', '17-1: right twin' -> 'f17-1',
    'F102-1:left twin' -> 'f102-1', '105:right twin' -> 'f105'."""
    sid = str(subject_id).split(":")[0].strip().upper().lstrip("F")
    m = re.fullmatch(r"93(\d{3})", sid)
    if m:
        return f"f{int(m[1])}"
    if re.fullmatch(r"\d+(-\d+)?", sid):
        return f"f{sid}"
    raise ValueError(f"unrecognised subject id {subject_id!r}")


def snr_from_name(name: str) -> float:
    """'fetalPCG_simulatedSNR-10_2dB' -> -10.2; 'fetalPCG_simulatedSNR-20dB' -> -20.0."""
    m = re.search(r"SNR-(\d+)(?:_(\d+))?dB", name)
    if not m:
        raise ValueError(f"no SNR in {name!r}")
    return -float(f"{m[1]}.{m[2] or 0}")


def instantaneous_bpm(beat_samples: np.ndarray, fs: float) -> np.ndarray:
    """Beat-to-beat heart rate (bpm) from successive beat sample indices."""
    rr = np.diff(np.asarray(beat_samples, dtype=float)) / fs
    return 60.0 / rr


def summarise_adfecgdb(root: Path = RAW / "adfecgdb") -> dict:
    import wfdb
    from wfdb.io.convert import read_edf

    recs = {}
    for f in sorted(root.glob("*.edf")):
        rec = read_edf(str(f).replace("\\", "/"))
        ann = wfdb.rdann(str(f).replace("\\", "/"), "qrs")
        bpm = instantaneous_bpm(ann.sample, rec.fs)
        out = (bpm < PLAUSIBLE_BPM[0]) | (bpm > PLAUSIBLE_BPM[1])
        recs[f.stem] = {
            "fs": rec.fs, "seconds": rec.sig_len / rec.fs, "channels": rec.sig_name, "beats": len(ann.sample),
            "median_bpm": round(float(np.median(bpm)), 1), "intervals_outside_50_240": int(out.sum()),
        }
    return recs


def summarise_sufhsdb(root: Path = RAW / "sufhsdb") -> dict:
    import pandas as pd
    import wfdb

    df = pd.read_excel(root / SUFHSDB_SHEET.name)
    ctg_col = next(c for c in df.columns if str(c).startswith("CTG Heart-rate"))
    df = df[df["Subject ID"].notna()]
    records = set((root / "RECORDS").read_text().split())
    rows = []
    for sid, cell, ga in zip(df["Subject ID"], df[ctg_col], df["Pregnancy Term (weeks)"], strict=True):
        windows = parse_ctg_cell(cell)
        name = sufhsdb_record_name(sid)
        row = {"id": str(sid), "record": name, "on_disk": name in records, "ga": ga,
               "windows": len(windows), "reported": sum(w is not None for w in windows)}
        if name in records and (root / f"{name}.hea").exists():
            h = wfdb.rdheader(str(root / name))
            row["seconds"] = h.sig_len / h.fs
            row["fs"] = h.fs
        rows.append(row)
    with_ref = [r for r in rows if r["reported"] and r["on_disk"]]
    secs = np.array([r.get("seconds", np.nan) for r in with_ref])
    win = np.array([r["windows"] for r in with_ref])
    vals = [v for c in df[ctg_col] for v in parse_ctg_cell(c) if v is not None]
    return {
        "spreadsheet_rows": len(rows),
        "fetal_records": sum(n.startswith("f") for n in records),
        "maternal_records": sum(n.startswith("m") for n in records),
        "rows_without_record": [r["id"] for r in rows if not r["on_disk"]],
        "records_with_ctg_reference": len(with_ref),
        "reported_10s_windows": int(sum(r["reported"] for r in with_ref)),
        "ctg_bpm_range": [min(vals), max(vals)],
        "fs_values": sorted({r["fs"] for r in rows if "fs" in r}),
        "seconds_quartiles": [round(float(x), 1) for x in np.nanpercentile(secs, [0, 25, 50, 75, 100])],
        "records_where_windows_x10s_exceeds_length": int(np.sum(win * 10 > secs + 10)),
        "ga_weeks_range": [float(df["Pregnancy Term (weeks)"].min()), float(df["Pregnancy Term (weeks)"].max())],
    }


def summarise_simfpcg(root: Path = RAW / "fpcg-sim") -> dict:
    import wfdb

    names = (root / "RECORDS").read_text().split()
    h = [wfdb.rdheader(str(root / n)) for n in names]
    snr = sorted(snr_from_name(n) for n in names)
    return {"records": len(names), "fs": sorted({x.fs for x in h}),
            "seconds": sorted({round(x.sig_len / x.fs, 1) for x in h}),
            "snr_db_range": [snr[0], snr[-1]], "header_comments": sorted({c for x in h for c in x.comments})}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Summarise the Brief-4 heartbeat datasets")
    ap.add_argument("--only", choices=["adfecgdb", "sufhsdb", "simfpcg"], default=None)
    only = ap.parse_args(argv).only
    fns = {"adfecgdb": summarise_adfecgdb, "sufhsdb": summarise_sufhsdb, "simfpcg": summarise_simfpcg}
    print(json.dumps({k: f() for k, f in fns.items() if only in (None, k)}, indent=2, default=str))


if __name__ == "__main__":
    main()
