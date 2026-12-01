#!/usr/bin/env python3
"""
Render a merged (or raw) detection store onto its source video
==============================================================

Draws the stable global IDs produced by offline_merge.py so you can *see*
whether identities now survive occlusion. Box colour = global ID (so a colour
that stays put through a collision means the merge worked); a small tag shows
team / role; interpolated boxes (frames bridged through an occlusion) are drawn
dashed and dimmer so you can tell them from real detections.

    python render_tracks.py --store tracks_merged.npz --source match.mp4
    python render_tracks.py --store tracks.npz --source match.mp4 --output raw.mp4
"""

import argparse
import colorsys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from tracklets import load_store


def id_color(tid: int):
    h = (int(tid) * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.72, 0.98)
    return (int(b * 255), int(g * 255), int(r * 255))


TEAM_TAG = {0: (60, 220, 60), 1: (60, 120, 255), -2: (255, 200, 0),
            -3: (0, 215, 255), -1: (180, 180, 180)}
TEAM_NAME = {0: "A", 1: "B", -2: "GK", -3: "REF", -1: "?"}


def dashed_rect(frame, p1, p2, color, thickness=2, dash=8):
    x1, y1 = p1
    x2, y2 = p2
    for (xa, ya, xb, yb) in [(x1, y1, x2, y1), (x2, y1, x2, y2),
                             (x2, y2, x1, y2), (x1, y2, x1, y1)]:
        length = int(np.hypot(xb - xa, yb - ya))
        if length == 0:
            continue
        for i in range(0, length, dash * 2):
            t0, t1 = i / length, min((i + dash) / length, 1.0)
            xa0 = int(xa + (xb - xa) * t0); ya0 = int(ya + (yb - ya) * t0)
            xa1 = int(xa + (xb - xa) * t1); ya1 = int(ya + (yb - ya) * t1)
            cv2.line(frame, (xa0, ya0), (xa1, ya1), color, thickness, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(
        description="Render a detection store onto its source video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--store", required=True, help="Store .npz (raw or merged).")
    ap.add_argument("--source", default=None,
                    help="Source video (default: 'source' recorded in meta).")
    ap.add_argument("--output", default=None,
                    help="Output video (default: <store>_render.mp4).")
    ap.add_argument("--trail-len", type=int, default=30, help="Motion-trail length per ID.")
    args = ap.parse_args()

    store, meta = load_store(args.store)
    names = meta.get("names", {})

    # Per-tracklet team, by majority of the (few) team-tagged rows we can infer.
    # Team isn't stored per-detection, so re-derive role from class for the tag.
    def role_tag(cls_idx):
        n = str(names.get(int(cls_idx), cls_idx)).lower()
        if "ref" in n:
            return -3
        if "goal" in n or "keeper" in n or n == "gk":
            return -2
        return -1  # outfield; specific team unknown at render time

    src = args.source or meta.get("source")
    if not src or not Path(src).exists():
        raise SystemExit(f"[error] source video not found: {src}\n"
                         f"        pass it explicitly with --source")
    out_path = args.output or str(Path(args.store).with_name(Path(args.store).stem + "_render.mp4"))

    # Index detections by frame.
    by_frame = defaultdict(list)
    for i in range(len(store["frame"])):
        by_frame[int(store["frame"][i])].append(i)

    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or meta.get("fps", 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    trails = defaultdict(lambda: deque_maxlen(args.trail_len))
    seen = set()
    fidx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for i in by_frame.get(fidx, []):
            tid = int(store["tid"][i])
            seen.add(tid)
            x1, y1, x2, y2 = (int(v) for v in store["xyxy"][i])
            interp = int(store["interp"][i]) == 1
            color = id_color(tid)

            cx = int((x1 + x2) / 2); cy = int(y2)
            trails[tid].append((cx, cy))
            if args.trail_len and len(trails[tid]) > 1:
                pts = np.array(trails[tid], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(frame, [pts], False, color, 2, cv2.LINE_AA)

            if interp:
                dashed_rect(frame, (x1, y1), (x2, y2),
                            tuple(int(c * 0.6) for c in color), 2)
                label = f"#{tid} (interp)"
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                label = f"#{tid}"

            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty1 = max(0, y1 - th - base - 4)
            cv2.rectangle(frame, (x1, ty1), (x1 + tw + 8, y1), color, -1)
            cv2.putText(frame, label, (x1 + 4, y1 - base - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
            tag = TEAM_TAG[role_tag(store["cls"][i])]
            cv2.circle(frame, (x1 + 6, y2 - 6), 5, tag, -1, cv2.LINE_AA)

        txt = f"frame {fidx}  |  identities seen {len(seen)}"
        (tw, th), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (0, 0), (tw + 16, th + base + 10), (0, 0, 0), -1)
        cv2.putText(frame, txt, (8, th + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(frame)
        fidx += 1

    cap.release()
    writer.release()
    print(f"[done] wrote {fidx} frames to {out_path}")
    print(f"[done] {len(seen)} distinct identities drawn "
          f"(merged store target: {meta.get('n_identities', '?')})")


def deque_maxlen(n):
    from collections import deque
    return deque(maxlen=n)


if __name__ == "__main__":
    main()
