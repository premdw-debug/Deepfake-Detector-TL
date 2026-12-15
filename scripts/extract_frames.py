"""Turn labelled videos into a frame-image folder plus manifest.csv, keeping every video in ONE group/split.

Input layout (split optional):   videos/<real|fake>/clip1.mp4 ...     or   videos/<val|test>/<real|fake>/clip1.mp4
Each video's frames share group=<video name>; splits are decided per VIDEO, never per frame.
If there are no split folders, use --val-fraction to assign whole videos to val/test with a fixed seed.
Example: python scripts/extract_frames.py --videos videos --out data --frames-per-video 8 --val-fraction 0.3
"""
import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from preprocessing.video_processor import VideoError, iter_sampled_frames, probe_video  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames-per-video", type=int, default=8)
    ap.add_argument("--val-fraction", type=float, default=0.0)
    ap.add_argument("--max-seconds", type=float, default=600, help="skip videos longer than this")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root, out = Path(args.videos), Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    vids = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv"):
            parts = [x.lower() for x in p.relative_to(root).parts[:-1]]
            label = next((x for x in parts if x in ("real", "fake")), None)
            split = next((x for x in parts if x in ("val", "test")), None)
            if label:
                vids.append((p, label, split))
    if not vids:
        print("No videos found under real/ or fake/ folders.")
        return 1
    rng = random.Random(args.seed)
    if args.val_fraction > 0 and all(s is None for _, _, s in vids):
        shuffled = vids[:]
        rng.shuffle(shuffled)
        n_val = int(len(shuffled) * args.val_fraction)
        assigned = {v[0]: "val" for v in shuffled[:n_val]}
        vids = [(p, lbl, assigned.get(p, "test")) for p, lbl, _ in vids]
    else:
        vids = [(p, lbl, s or "test") for p, lbl, s in vids]

    rows = []
    for p, label, split in vids:
        try:
            info = probe_video(str(p), max_seconds=args.max_seconds)
        except VideoError as exc:
            print(f"skip {p.name}: {exc}")
            continue
        idx = sorted({int(i) for i in np.linspace(0, info.frame_count - 1, min(args.frames_per_video, info.frame_count))})
        group = f"{label}_{p.stem}"
        for fi, _ts, rgb in iter_sampled_frames(str(p), idx, info.fps):
            if rgb is None:
                continue
            rel = Path("frames") / f"{group}_f{fi:06d}.jpg"
            cv2.imwrite(str(out / rel), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({"path": str(rel), "label": label, "group": group, "split": split})
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "label", "group", "split"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} frames from {len({r['group'] for r in rows})} videos -> {out}/manifest.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
