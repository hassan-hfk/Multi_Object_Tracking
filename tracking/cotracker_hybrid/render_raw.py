#!/usr/bin/env python3
"""Video 1 — raw BoT-SORT online IDs (the 'before': IDs swap at occlusions)."""
import argparse, json, sys
from collections import defaultdict, deque
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from render_common import id_color, role_of, ROLE_TAG, draw_box, banner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--scale", type=float, default=1280/3598, help="output downscale")
    ap.add_argument("--trail", type=int, default=25)
    ap.add_argument("--label", default="RAW BoT-SORT", help="banner prefix")
    ap.add_argument("--idword", default="online IDs", help="what the count means")
    args = ap.parse_args()

    z = np.load(args.store)
    frame_a, tid_a, cls_a, xyxy_a = z["frame"], z["tid"], z["cls"], z["xyxy"]
    meta = json.load(open(Path(args.store).with_suffix(".meta.json")))
    names = {int(k): v for k, v in meta.get("names", {}).items()}

    by_frame = defaultdict(list)
    for i in range(len(frame_a)):
        by_frame[int(frame_a[i])].append(i)

    cap = cv2.VideoCapture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or meta.get("fps", 25)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = args.scale
    ow, oh = int(W*s), int(H*s)
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
    trails = defaultdict(lambda: deque(maxlen=args.trail))
    seen = set(); fidx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (ow, oh))
        for i in by_frame.get(fidx, []):
            tid = int(tid_a[i]); seen.add(tid)
            x1, y1, x2, y2 = xyxy_a[i]*s
            color = id_color(tid)
            cx, cy = int((x1+x2)/2), int(y2)
            trails[tid].append((cx, cy))
            if len(trails[tid]) > 1:
                cv2.polylines(frame, [np.array(trails[tid], np.int32).reshape(-1,1,2)],
                              False, color, 2, cv2.LINE_AA)
            sub = ROLE_TAG[role_of(cls_a[i], names)]
            draw_box(frame, x1, y1, x2, y2, color, f"#{tid}", sub=sub)
        banner(frame, f"{args.label}  |  frame {fidx}  |  {args.idword} seen {len(seen)}")
        writer.write(frame); fidx += 1
    cap.release(); writer.release()
    print(f"[raw] wrote {fidx} frames, {len(seen)} online IDs -> {args.output}")


if __name__ == "__main__":
    main()
