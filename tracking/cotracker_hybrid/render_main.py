#!/usr/bin/env python3
"""
Video 2 (MAIN) — CoTracker keypoints riding the players + stabilized IDs
========================================================================
This is the one that shows the new technique working. Every CoTracker point is
drawn as a dot coloured by the GLOBAL identity it belongs to, so you can watch a
player's point-cloud stay the same colour straight through a collision while
BoT-SORT (video 1) would have renumbered him. Stabilized boxes + global-ID
labels are overlaid so the point colour and the box ID always agree.
"""
import argparse, json, sys
from collections import defaultdict, deque
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from render_common import id_color, role_of, ROLE_TAG, draw_box, banner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True, help="fused store (global ids)")
    ap.add_argument("--points", required=True, help="points.npz")
    ap.add_argument("--id-map", required=True, help="online tid -> global id json")
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--scale", type=float, default=1280/3598)
    args = ap.parse_args()

    z = np.load(args.merged)
    frame_a, gid_a, cls_a, xyxy_a = z["frame"], z["tid"], z["cls"], z["xyxy"]
    meta = json.load(open(Path(args.merged).with_suffix(".meta.json")))
    names = {int(k): v for k, v in meta.get("names", {}).items()}
    id_map = {int(k): int(v) for k, v in json.load(open(args.id_map)).items()}

    pz = np.load(args.points)
    P, Vv, pt_tid = pz["tracks"], pz["vis"], pz["pt_tid"]
    pt_gid = np.array([id_map.get(int(t), 0) for t in pt_tid])  # global id per point

    by_frame = defaultdict(list)
    for i in range(len(frame_a)):
        by_frame[int(frame_a[i])].append(i)

    cap = cv2.VideoCapture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or meta.get("fps", 25)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = args.scale; ow, oh = int(W*s), int(H*s)
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
    seen = set(); fidx = 0
    T = P.shape[0]
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (ow, oh))
        # boxes first (thin), then points on top
        for i in by_frame.get(fidx, []):
            gid = int(gid_a[i]); seen.add(gid)
            x1, y1, x2, y2 = xyxy_a[i]*s
            draw_box(frame, x1, y1, x2, y2, id_color(gid), f"#{gid}",
                     sub=ROLE_TAG[role_of(cls_a[i], names)])
        if fidx < T:
            vis_idx = np.where(Vv[fidx] > 0)[0]
            for j in vis_idx:
                gx, gy = P[fidx, j] * s
                cv2.circle(frame, (int(gx), int(gy)), 3, id_color(int(pt_gid[j])),
                           -1, cv2.LINE_AA)
        banner(frame, f"HYBRID (BoT-SORT + CoTracker)  |  frame {fidx}  |  "
                      f"stable IDs seen {len(seen)}")
        writer.write(frame); fidx += 1
    cap.release(); writer.release()
    print(f"[main] wrote {fidx} frames, {len(seen)} stable IDs -> {args.output}")


if __name__ == "__main__":
    main()
