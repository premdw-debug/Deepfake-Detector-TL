"""Build a leak-free val/test manifest for Sowaiba01/Deepfake from metadata.csv.

Each row in metadata.csv pairs one real image and one fake image and names
(source_identity, target_face). We form connected components over all identity
IDs so the same person can never appear on both sides of the val/test split.
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.metrics import check_no_leakage  # noqa: E402


def build_manifest(
    metadata_path: Path,
    out_path: Path,
    target_pairs: int = 1000,
    val_fraction: float = 0.30,
    seed: int = 42,
) -> pd.DataFrame:
    df = pd.read_csv(metadata_path)
    required = {"id", "fake_file", "real_file", "source_identity", "target_face"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"metadata.csv missing columns: {sorted(missing_cols)}")

    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    for row in df.itertuples(index=False):
        s = str(row.source_identity).strip()
        t = str(row.target_face).strip()
        if not s or not t or s == "nan" or t == "nan":
            raise ValueError(f"Missing identity in row id={row.id}")
        parent.setdefault(s, s)
        parent.setdefault(t, t)
        union(s, t)

    groups: dict[str, list] = defaultdict(list)
    for row in df.itertuples(index=False):
        g = f"id_{find(str(row.source_identity).strip()).removesuffix('.jpg')}"
        groups[g].append(row)

    rng = random.Random(seed)
    group_ids = sorted(groups)
    rng.shuffle(group_ids)

    selected_groups: list[str] = []
    pair_count = 0
    for gid in group_ids:
        selected_groups.append(gid)
        pair_count += len(groups[gid])
        if pair_count >= target_pairs:
            break

    rng.shuffle(selected_groups)
    n_val = round(len(selected_groups) * val_fraction)
    val_set = set(selected_groups[:n_val])

    records: list[dict[str, str]] = []
    for gid in selected_groups:
        split = "val" if gid in val_set else "test"
        for row in groups[gid]:
            real_path = str(row.real_file).strip()
            fake_path = str(row.fake_file).strip()
            if not real_path or not fake_path:
                raise ValueError(f"Missing file path in row id={row.id}")
            records.append({"path": real_path, "label": "real", "group": gid, "split": split})
            records.append({"path": fake_path, "label": "fake", "group": gid, "split": split})

    manifest = pd.DataFrame(records, columns=["path", "label", "group", "split"])
    check_no_leakage(manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out_path, index=False)

    max_group_pairs = max(len(groups[g]) for g in selected_groups)
    print(f"metadata rows: {len(df)} | total connected-component groups: {len(groups)}")
    print(f"selected groups: {len(selected_groups)} | selected pairs: {pair_count} | total manifest rows: {len(manifest)}")
    print(f"largest selected group size: {max_group_pairs} pair(s) ({max_group_pairs * 2} images)")
    print("counts per split x label:")
    print(pd.crosstab(manifest["split"], manifest["label"], margins=True).to_string())
    print("groups per split:")
    print(manifest.groupby("split")["group"].nunique().to_string())
    print("check_no_leakage: PASSED")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metadata", default="data/sowaiba/metadata.csv")
    ap.add_argument("--out", default="data/sowaiba/manifest.csv")
    ap.add_argument("--pairs", type=int, default=1000)
    ap.add_argument("--val-fraction", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    build_manifest(Path(args.metadata), Path(args.out), args.pairs, args.val_fraction, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
