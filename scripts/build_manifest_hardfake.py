"""Build a test-only manifest for hamzaboulahia/hardfakevsrealfaces."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.metrics import check_no_leakage  # noqa: E402


def build_manifest(root: Path, out_path: Path) -> pd.DataFrame:
    df = pd.read_csv(root / "data.csv")
    missing_cols = {"images_id", "label"} - set(df.columns)
    if missing_cols:
        raise ValueError(f"data.csv missing columns: {sorted(missing_cols)}")

    records: list[dict[str, str]] = []
    for row in df.itertuples(index=False):
        img_id = str(row.images_id).strip()
        label = str(row.label).strip().lower()
        if label not in {"real", "fake"}:
            raise ValueError(f"Unexpected label {label!r} for {img_id!r}")
        rel = f"{label}/{img_id}.jpg"
        if not (root / rel).exists():
            raise FileNotFoundError(f"Missing image file: {root / rel}")
        records.append({"path": rel, "label": label, "group": rel, "split": "test"})

    manifest = pd.DataFrame(records, columns=["path", "label", "group", "split"])
    check_no_leakage(manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out_path, index=False)

    print(f"total manifest rows: {len(manifest)} | unique groups: {manifest['group'].nunique()}")
    print("counts per label:")
    print(manifest["label"].value_counts().to_string())
    print("check_no_leakage: PASSED")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/hardfake")
    ap.add_argument("--out", default="data/hardfake/manifest.csv")
    args = ap.parse_args()
    build_manifest(Path(args.root), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
