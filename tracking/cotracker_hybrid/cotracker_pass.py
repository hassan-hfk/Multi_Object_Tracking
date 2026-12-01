#!/usr/bin/env python3
"""
Stage B — CoTracker3 point-carpet pass
======================================
The identity-glue stage of the hybrid tracker.

For every BoT-SORT online track, at the frame it is *born* we drop a small grid
of query points inside its box (biased to the torso, away from the box edges so
we don't seed on grass). All tracks' points are tracked jointly by one
CoTracker3 offline pass. Because CoTracker follows a point's own pixels through
occlusion, the point-set stays on the *same* player even when BoT-SORT swaps or
drops the ID — that continuity is what the fusion stage exploits to stitch
fragments of one player back into a single stable identity.

Output (`points.npz`):
    tracks   (T, N, 2)  float32  point xy per frame, FULL-RES pixel coords
    vis      (T, N)     uint8    1 = point visible/confident that frame
    pt_tid   (N,)       int64    which online track id seeded each point
    pt_t0    (N,)       int64    birth frame of each point
    meta written alongside as points.meta.json
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch


def sample_box_points(x1, y1, x2, y2, nx=4, ny=5):
    """Grid of points inside the central torso region of a detection box."""
    w, h = x2 - x1, y2 - y1
    # central 55% width, upper-middle 55% height (torso, not head/feet/edges)
    cx0, cx1 = x1 + 0.225 * w, x1 + 0.775 * w
    cy0, cy1 = y1 + 0.18 * h, y1 + 0.72 * h
    xs = np.linspace(cx0, cx1, nx)
    ys = np.linspace(cy0, cy1, ny)
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx.ravel(), gy.ravel()], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True, help="BoT-SORT dump (tracks.npz)")
    ap.add_argument("--source", required=True)
    ap.add_argument("--weights", required=True, help="cotracker3 scaled_offline.pth")
    ap.add_argument("--cotracker-repo", default="co-tracker",
                    help="path to cloned facebookresearch/co-tracker")
    ap.add_argument("--out", required=True, help="output points.npz")
    ap.add_argument("--long-side", type=int, default=960,
                    help="downscale long side for CoTracker (bigger=slower,better)")
    ap.add_argument("--nx", type=int, default=4)
    ap.add_argument("--ny", type=int, default=5)
    ap.add_argument("--min-track-len", type=int, default=4,
                    help="skip seeding online tracks shorter than this")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    sys.path.insert(0, args.cotracker_repo)
    from cotracker.predictor import CoTrackerPredictor
    import cv2

    z = np.load(args.store)
    frame_a, tid_a, xyxy_a = z["frame"], z["tid"], z["xyxy"]
    meta = json.load(open(Path(args.store).with_suffix(".meta.json")))
    W, H = int(meta["width"]), int(meta["height"])

    # ---- read video frames, downscale for CoTracker ----
    s = args.long_side / max(W, H)
    dw, dh = int(round(W * s)), int(round(H * s))
    cap = cv2.VideoCapture(args.source)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(fr, (dw, dh)))
    cap.release()
    T = len(frames)
    print(f"[cotracker] {T} frames, downscaled {W}x{H} -> {dw}x{dh} (s={s:.4f})")

    # ---- seed query points per online-track birth box ----
    queries = []          # (t, x, y) in downscaled coords
    pt_tid, pt_t0 = [], []
    for t in np.unique(tid_a):
        rows = np.where(tid_a == t)[0]
        fr = frame_a[rows]
        if len(fr) < args.min_track_len:
            continue
        b = int(np.argmin(fr))
        t0 = int(fr[b])
        x1, y1, x2, y2 = xyxy_a[rows[b]]
        pts = sample_box_points(x1, y1, x2, y2, args.nx, args.ny) * s
        pts[:, 0] = np.clip(pts[:, 0], 0, dw - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, dh - 1)
        for (x, y) in pts:
            queries.append([t0, x, y]); pt_tid.append(int(t)); pt_t0.append(t0)
    queries = np.asarray(queries, np.float32)
    pt_tid = np.asarray(pt_tid, np.int64)
    pt_t0 = np.asarray(pt_t0, np.int64)
    print(f"[cotracker] seeded {len(queries)} points across "
          f"{len(np.unique(pt_tid))} online tracks")

    # ---- run CoTracker3 offline ----
    model = CoTrackerPredictor(checkpoint=None, window_len=60, v2=False)
    sd = torch.load(args.weights, map_location="cpu")
    model.model.load_state_dict(sd)
    model = model.to(args.device).eval()

    vid = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)[None].float()
    vid = vid.to(args.device)
    q = torch.from_numpy(queries)[None].to(args.device)
    t0 = time.time()
    with torch.no_grad():
        # support grid is auto-added & auto-stripped internally when queries are given
        tracks, vis = model(vid, queries=q, backward_tracking=False)
    print(f"[cotracker] forward done in {time.time()-t0:.1f}s "
          f"on {args.device}, tracks {tuple(tracks.shape)}")

    # model appends support-grid points at the end; keep only our seeded ones
    N = len(queries)
    tracks = tracks[0, :, :N].cpu().numpy()          # (T, N, 2) downscaled
    vis = (vis[0, :, :N].cpu().numpy() > 0.5).astype(np.uint8)
    tracks[..., 0] /= s                              # back to full-res px
    tracks[..., 1] /= s

    np.savez_compressed(args.out, tracks=tracks.astype(np.float32),
                        vis=vis, pt_tid=pt_tid, pt_t0=pt_t0)
    json.dump({"long_side": args.long_side, "scale": s, "W": W, "H": H,
               "T": T, "n_points": int(N), "source": args.source,
               "nx": args.nx, "ny": args.ny},
              open(Path(args.out).with_suffix(".meta.json"), "w"), indent=2)
    print(f"[cotracker] wrote {args.out}")


if __name__ == "__main__":
    main()
