#!/usr/bin/env python3
"""TEST-ONLY: fabricate a points.npz in CoTracker's output format so we can
exercise fusion.py + the renderers without the real weights. Points follow the
centroid of their own online track's detections (an idealized 'perfect tracker'),
plus we inject a synthetic ID-swap: half of track A's points continue onto
track B after a chosen frame, to verify fusion unions A and B."""
import json, sys
from pathlib import Path
import numpy as np

store = sys.argv[1]; out = sys.argv[2]
z = np.load(store)
frame_a, tid_a, xyxy_a = z["frame"], z["tid"], z["xyxy"]
meta = json.load(open(Path(store).with_suffix(".meta.json")))
W, H = int(meta["width"]), int(meta["height"])
T = int(frame_a.max()) + 1

# centroid per (frame, tid)
cent = {}
for i in range(len(frame_a)):
    x1, y1, x2, y2 = xyxy_a[i]
    cent[(int(frame_a[i]), int(tid_a[i]))] = ((x1+x2)/2, (y1+y2)/2)

ids = sorted(int(t) for t in np.unique(tid_a))
NPP = 8  # points per track
tracks, pt_tid, pt_t0 = [], [], []
births = {t: int(frame_a[tid_a == t].min()) for t in ids}
last = {t: int(frame_a[tid_a == t].max()) for t in ids}

# choose a swap pair: two tracks that are temporally adjacent
pair = None
s = sorted(ids, key=lambda t: births[t])
for a in s:
    for b in s:
        if a != b and births[b] > last[a] - 5 and births[b] < last[a] + 30:
            pair = (a, b); break
    if pair:
        break

pointset = []  # list of (tid_origin, per-frame xy array (T,2), vis (T,))
for t in ids:
    for k in range(NPP):
        xy = np.full((T, 2), np.nan)
        vis = np.zeros(T, np.uint8)
        for f in range(births[t], last[t]+1):
            if (f, t) in cent:
                jitter = np.array([(k%4-1.5)*6, (k//4-0.5)*10])
                xy[f] = np.array(cent[(f, t)]) + jitter
                vis[f] = 1
        # inject a REAL swap: ALL of track A(pair[0])'s points survive onto the
        # player who is relabeled as track B(pair[1]) -> they co-visit A and B.
        if pair and t == pair[0]:
            b = pair[1]
            for f in range(births[b], last[b]+1):
                if (f, b) in cent:
                    xy[f] = np.array(cent[(f, b)]); vis[f] = 1
        pointset.append((t, xy, vis))

N = len(pointset)
Tracks = np.zeros((T, N, 2), np.float32)
Vis = np.zeros((T, N), np.uint8)
for j, (t, xy, vis) in enumerate(pointset):
    Tracks[:, j] = np.nan_to_num(xy)
    Vis[:, j] = vis
    pt_tid.append(t); pt_t0.append(births[t])

np.savez_compressed(out, tracks=Tracks, vis=Vis,
                    pt_tid=np.array(pt_tid, np.int64),
                    pt_t0=np.array(pt_t0, np.int64))
json.dump({"long_side": 960, "scale": 1.0, "W": W, "H": H, "T": T,
           "n_points": N, "synthetic": True, "swap_pair": pair},
          open(Path(out).with_suffix(".meta.json"), "w"), indent=2)
print(f"[synth] {N} points, T={T}, injected swap pair {pair} -> {out}")
