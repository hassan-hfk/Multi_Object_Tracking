#!/usr/bin/env python3
"""
One-command hybrid pipeline: BoT-SORT dump -> CoTracker glue -> fusion -> 3 videos
=================================================================================
Assumes a BoT-SORT dump (tracks.npz + tracks.meta.json) already exists — produce
it with the existing `track.py --dump tracks.npz` if you don't have one.

    python run_hybrid.py \
        --store tracks.npz --source match.mov \
        --weights ~/.cache/torch/hub/checkpoints/scaled_offline.pth \
        --outdir out --long-side 960

Outputs in --outdir:
    1_raw_botsort.mp4     raw online IDs (the "before")
    2_hybrid_points.mp4   MAIN: CoTracker points + stabilized IDs
    3_stable_ids.mp4      clean boxes with stabilized global IDs
    points.npz, tracks_merged.npz, id_map.json  (intermediate data)
"""
import argparse, subprocess, sys
from pathlib import Path

HERE = Path(__file__).parent

def run(cmd):
    print("::", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([sys.executable] + [str(c) for c in cmd], check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--long-side", type=int, default=960)
    ap.add_argument("--cotracker-repo", default="/tmp/co-tracker")
    ap.add_argument("--out-scale", type=float, default=1280/3598)
    ap.add_argument("--skip-cotracker", action="store_true",
                    help="reuse an existing points.npz in outdir")
    args = ap.parse_args()

    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    points = out / "points.npz"
    merged = out / "tracks_merged.npz"
    idmap = out / "id_map.json"

    run([HERE/"render_raw.py", "--store", args.store, "--source", args.source,
         "--output", out/"1_raw_botsort.mp4", "--scale", args.out_scale])

    if not args.skip_cotracker:
        run([HERE/"cotracker_pass.py", "--store", args.store, "--source", args.source,
             "--weights", args.weights, "--cotracker-repo", args.cotracker_repo,
             "--out", points, "--long-side", args.long_side])

    run([HERE/"fusion.py", "--store", args.store, "--points", points,
         "--out", merged, "--map-out", idmap])

    run([HERE/"render_main.py", "--merged", merged, "--points", points,
         "--id-map", idmap, "--source", args.source,
         "--output", out/"2_hybrid_points.mp4", "--scale", args.out_scale])

    run([HERE/"render_raw.py", "--store", merged, "--source", args.source,
         "--output", out/"3_stable_ids.mp4", "--scale", args.out_scale,
         "--label", "STABILIZED (hybrid)", "--idword", "stable IDs"])

    print("\n[done] 3 videos in", out)

if __name__ == "__main__":
    main()
