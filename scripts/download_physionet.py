"""Download an open-access PhysioNet project and verify every file against its SHA256SUMS.txt.

Usage:
    python scripts/download_physionet.py ctu-uhb-ctgdb 1.0.0 data/raw/ctu-uhb

Files that already exist with the right checksum are skipped, so the script can be re-run after an
interruption. Only open-access projects (ODC-By, no credentialing) work without a login.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath, PureWindowsPath

BASE = "https://physionet.org/files"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sums(text: str) -> list[tuple[str, str]]:
    """Parse 'hexdigest  relative/path' lines; ignore blanks."""
    out = []
    for line in text.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            digest, name = parts
            name = name.lstrip("*")
            pw = PureWindowsPath(name)
            if ".." in pw.parts or pw.drive or pw.root or PurePosixPath(name).is_absolute():
                raise ValueError(f"unsafe path in SHA256SUMS.txt: {name!r}")
            out.append((digest.lower(), name))
    return out


def fetch(url: str, dest: Path, retries: int = 6) -> None:
    """Download url to dest atomically, retrying transient errors (PhysioNet returns 502/503 under load)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("project")
    ap.add_argument("version")
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    root = f"{BASE}/{args.project}/{args.version}"
    args.out.mkdir(parents=True, exist_ok=True)
    sums_path = args.out / "SHA256SUMS.txt"
    fetch(f"{root}/SHA256SUMS.txt", sums_path)
    entries = parse_sums(sums_path.read_text(encoding="utf-8"))

    def one(entry: tuple[str, str]) -> tuple[str, str]:
        digest, name = entry
        dest = args.out / name
        if dest.exists() and sha256(dest) == digest:
            return name, "skip"
        fetch(f"{root}/{name}", dest)
        return name, "ok" if sha256(dest) == digest else "BAD"

    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(one, entries))
    bad = [n for n, s in results if s == "BAD"]
    total = sum((args.out / n).stat().st_size for _, n in entries)
    print(f"{args.project} {args.version}: {len(entries)} files, {total / 1e6:.1f} MB, "
          f"{sum(s == 'ok' for _, s in results)} downloaded, {sum(s == 'skip' for _, s in results)} cached, "
          f"{len(bad)} checksum failures")
    for n in bad:
        print("  BAD", n)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
