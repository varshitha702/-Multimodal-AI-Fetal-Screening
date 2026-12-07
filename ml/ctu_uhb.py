"""CTU-UHB Intrapartum CTG Database (PhysioNet ctu-uhb-ctgdb 1.0.0): header parsing and inspection.

Chudáček V. et al., "Open access intrapartum CTG database", BMC Pregnancy and Childbirth 14:16, 2014.
Data: doi:10.13026/C22013, Open Data Commons Attribution License v1.0.

Each record has two 4 Hz signals (FHR in bpm, UC) and a header with clinical outcomes (pH, BDecf, Apgar, ...).
A sample value of 0 in the FHR channel means no signal (signal loss): 19.1 % of all FHR samples are exactly 0 and
none are NaN. The paper (Chudáček 2014, Table 3) reports missing and noisy signal per window but does not state the
encoding, so this is read from the data. Non-zero samples outside 50-240 bpm also occur (artefacts; counted by
`inspect_dataset`); artefact handling belongs to the FHR analysis (M1), not to this loader.

Run `python -m ml.ctu_uhb data/raw/ctu-uhb` to print the dataset summary used in docs/DATASET.md.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

FS_HZ = 4.0

_FIELD = re.compile(r"^#\s*(?P<key>[A-Za-z].*?)\s+(?P<val>-?\d+(?:\.\d+)?|NaN)\s*$")


def parse_header_fields(text: str) -> dict[str, float]:
    """Parse the '#key value' outcome / descriptor comment lines of a CTU-UHB .hea file.

    Keys are kept as written (e.g. 'pH', 'BDecf', 'Apgar1', 'Gest. weeks'); values are floats, NaN if missing.
    """
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = _FIELD.match(line.strip())
        if m:
            out[m["key"].strip()] = float(m["val"])
    return out


def signal_loss_fraction(fhr: np.ndarray) -> float:
    """Fraction of FHR samples that carry no signal (value 0 or NaN)."""
    fhr = np.asarray(fhr, dtype=float)
    if fhr.size == 0:
        return 1.0
    return float(np.mean(~np.isfinite(fhr) | (fhr == 0)))


def inspect_dataset(root: Path) -> dict:
    """Read every record listed in RECORDS and summarise signals and outcomes."""
    import wfdb  # imported lazily: only needed when the raw data is present

    names = (root / "RECORDS").read_text().split()
    rows = []
    for name in names:
        rec = wfdb.rdrecord(str(root / name))
        idx = rec.sig_name.index("FHR")
        fhr = rec.p_signal[:, idx]
        fields = parse_header_fields((root / f"{name}.hea").read_text())
        valid = fhr[np.isfinite(fhr) & (fhr > 0)]
        rows.append({
            "record": name,
            "fs": rec.fs,
            "minutes": rec.sig_len / rec.fs / 60,
            "loss": signal_loss_fraction(fhr),
            "low_nonzero": int(np.sum((fhr > 0) & (fhr < 50))),
            "high": int(np.sum(fhr > 240)),
            "n": int(fhr.size),
            "fhr_min": float(valid.min()) if valid.size else float("nan"),
            "fhr_max": float(valid.max()) if valid.size else float("nan"),
            **fields,
        })

    def col(k: str) -> np.ndarray:
        return np.array([r.get(k, np.nan) for r in rows], dtype=float)

    ph, bdecf, apgar5, ga = col("pH"), col("BDecf"), col("Apgar5"), col("Gest. weeks")
    minutes, loss, rtype = col("minutes"), col("loss"), col("Rec. type")
    q = lambda a: [round(float(x), 3) for x in np.nanpercentile(a, [0, 25, 50, 75, 100])]  # noqa: E731
    return {
        "records": len(rows),
        "fs_hz": sorted({r["fs"] for r in rows}),
        "minutes_quartiles": q(minutes),
        "signal_loss_pct_quartiles": [round(100 * x, 1) for x in q(loss)],
        "records_loss_gt_50pct": int(np.sum(loss > 0.5)),
        "fhr_samples": int(sum(r["n"] for r in rows)),
        "nonzero_samples_below_50bpm": int(sum(r["low_nonzero"] for r in rows)),
        "samples_above_240bpm": int(sum(r["high"] for r in rows)),
        "fhr_valid_range": [float(np.nanmin(col("fhr_min"))), float(np.nanmax(col("fhr_max")))],
        "rec_type_counts": {str(int(k)): int(v) for k, v in
                            zip(*np.unique(rtype[np.isfinite(rtype)], return_counts=True), strict=True)},
        "ph_missing": int(np.sum(~np.isfinite(ph))),
        "ph_quartiles": q(ph),
        "ph_lt_7_05": int(np.sum(ph < 7.05)),
        "ph_le_7_05": int(np.sum(ph <= 7.05)),
        "ph_lt_7_10": int(np.sum(ph < 7.10)),
        "ph_le_7_15": int(np.sum(ph <= 7.15)),
        "ph_lt_7_20": int(np.sum(ph < 7.20)),
        "bdecf_missing": int(np.sum(~np.isfinite(bdecf))),
        "bdecf_ge_12": int(np.sum(bdecf >= 12)),
        "ph_lt_7_05_and_bdecf_ge_12": int(np.sum((ph < 7.05) & (bdecf >= 12))),
        "apgar5_lt_7": int(np.sum(apgar5 < 7)),
        "gest_weeks_range": [float(np.nanmin(ga)), float(np.nanmax(ga))],
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Summarise the CTU-UHB CTG database")
    ap.add_argument("root", type=Path, nargs="?", default=Path("data/raw/ctu-uhb"))
    print(json.dumps(inspect_dataset(ap.parse_args(argv).root), indent=2))


if __name__ == "__main__":
    main()
