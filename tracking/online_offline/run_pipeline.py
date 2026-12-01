#!/usr/bin/env python3
"""
One-command pipeline: detect -> track+dump -> offline merge -> render
====================================================================

Runs the whole occlusion-robust tracking pipeline end to end and leaves you
with a side-by-side you can eyeball:

    <video>_tracked.mp4        Stage 1 online IDs (fragmented at occlusions)
    tracks.npz (+ .meta.json)  the per-detection store
    tracks_merged.npz          stable global IDs after offline association
    tracks_merged_render.mp4   Stage 2 IDs drawn on the video  <- the payoff

Usage:
    python run_pipeline.py --source match.mp4 --model players.pt --reid resnet50

Everything after the known flags is passed straight through to offline_merge.py,
so you can tune the merge from here too, e.g.:

    python run_pipeline.py --source match.mp4 --model players.pt \
        -- --merge-thresh 0.25 --max-gap 240
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sh(cmd):
    print("\n$ " + " ".join(str(c) for c in cmd))
    r = subprocess.run([sys.executable] + cmd)
    if r.returncode != 0:
        sys.exit(f"[error] step failed (exit {r.returncode}): {cmd[0]}")


def main():
    ap = argparse.ArgumentParser(description="End-to-end tracking pipeline.")
    ap.add_argument("--source", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--reid", choices=["auto", "resnet50"], default="resnet50")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--store", default="tracks.npz")
    ap.add_argument("--skip-track", action="store_true",
                    help="Reuse an existing --store (skip Stage 1).")
    ap.add_argument("merge_args", nargs=argparse.REMAINDER,
                    help="Args after '--' go to offline_merge.py.")
    args = ap.parse_args()

    store = args.store
    merged = str(Path(store).with_name(Path(store).stem + "_merged.npz"))
    extra = [a for a in args.merge_args if a != "--"]

    # Stage 1: online track + dump the detection store.
    if not args.skip_track:
        t = [str(HERE / "track.py"), "--source", args.source, "--model", args.model,
             "--reid", args.reid, "--device", args.device, "--conf", str(args.conf),
             "--dump", store]
        if args.imgsz:
            t += ["--imgsz", str(args.imgsz)]
        sh(t)

    # Stage 2: offline tracklet association.
    sh([str(HERE / "offline_merge.py"), "--store", store, "--out", merged] + extra)

    # Render the stable IDs.
    sh([str(HERE / "render_tracks.py"), "--store", merged, "--source", args.source])

    print("\n[pipeline] done.")
    print(f"  online IDs : {Path(args.source).stem}_tracked.mp4")
    print(f"  stable IDs : {Path(merged).with_name(Path(merged).stem + '_render.mp4')}")


if __name__ == "__main__":
    main()
