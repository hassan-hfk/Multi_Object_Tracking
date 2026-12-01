#!/usr/bin/env python3
"""
Stage 2 — offline tracklet association  (the occlusion re-ID stage)
===================================================================

This is the part that actually makes IDs survive occlusion. The online tracker
(Stage 1) inevitably breaks an identity into several fragments ("tracklets")
whenever players cross or a player is hidden. Here we stitch the fragments of
the same player back into one stable global ID.

Order of operations (from the SoccerNet / "Broadcast to Minimap" recipe):

  (a) SPLIT   — a tracklet that jumped from one player to another mid-way
                (an online ID swap) is cut at the appearance jump, so we never
                merge a contaminated fragment.
  (5) TEAM    — cluster tracklets into team A / team B by jersey colour; role
                (goalkeeper / referee) comes from the detector class. Team is a
                hard gate: we never merge two tracklets from different teams.
  (c) MERGE   — for each candidate pair build an appearance distance from BOTH
                the mean-vector cosine distance (global) and the pairwise-max
                similarity (local), then greedily link pairs that are
                close AND temporally non-overlapping AND same-team AND
                motion-plausible.
  (d) INTERP  — linear-interpolate the box across the gap between two linked
                fragments so the final track is continuous through the occlusion.

Output: a new store (`*_merged.npz`) with stable global IDs and interpolated
boxes, ready for render_tracks.py or the main app.

    python offline_merge.py --store tracks.npz
    python offline_merge.py --store tracks.npz --dry-run   # just print stats
"""

import argparse
from pathlib import Path

import numpy as np

from tracklets import (Tracklet, build_tracklets, load_store, save_store,
                       temporal_overlap)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _l2norm(x, axis=-1, eps=1e-9):
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, eps)


def feet_point(xyxy):
    """(cx, y2) — the feet are a steadier anchor than the box centre."""
    return np.array([(xyxy[0] + xyxy[2]) * 0.5, xyxy[3]], dtype=np.float32)


def role_from_name(name: str) -> str:
    n = str(name).lower()
    if "ref" in n:
        return "referee"
    if "goal" in n or "keeper" in n or n == "gk":
        return "goalkeeper"
    return "player"


# --------------------------------------------------------------------------- #
# (a) SPLIT tracklets on appearance jumps
# --------------------------------------------------------------------------- #
def split_tracklet(tl: Tracklet, emb, split_dist=0.35, min_seg=6):
    """Divisively cut a tracklet where its appearance changes identity.

    We look for the frame at which the mean embedding of everything-before is
    most dissimilar to everything-after. If that best cut exceeds `split_dist`
    (a cosine distance) and both sides are long enough, we cut and recurse.
    Handles the common online failure: one ID that hops between two players.
    """
    rows = tl.rows
    if len(rows) < 2 * min_seg:
        return [tl]

    e = _l2norm(emb[rows])                       # (n, D)
    n = len(e)
    best_k, best_d = -1, -1.0
    # Prefix / suffix means via cumulative sums (fast, and robust to noise).
    csum = np.cumsum(e, axis=0)
    total = csum[-1]
    for k in range(min_seg, n - min_seg + 1):
        left = csum[k - 1] / k
        right = (total - csum[k - 1]) / (n - k)
        d = 1.0 - float(np.dot(_l2norm(left), _l2norm(right)))
        if d > best_d:
            best_d, best_k = d, k

    if best_d < split_dist or best_k < 0:
        return [tl]

    a = Tracklet(tid=tl.tid, rows=rows[:best_k], frames=tl.frames[:best_k])
    b = Tracklet(tid=tl.tid, rows=rows[best_k:], frames=tl.frames[best_k:])
    return split_tracklet(a, emb, split_dist, min_seg) + \
           split_tracklet(b, emb, split_dist, min_seg)


def split_all(tracklets, emb, split_dist, min_seg):
    out = []
    for tl in tracklets:
        out.extend(split_tracklet(tl, emb, split_dist, min_seg))
    # Re-id the fragments so every tracklet has a unique working id.
    for i, tl in enumerate(out):
        tl.tid = i
    return out


# --------------------------------------------------------------------------- #
# (5) TEAM / ROLE assignment
# --------------------------------------------------------------------------- #
def assign_teams(tracklets, store, n_teams=2, random_state=0):
    """Role from detector class (majority vote); team from jersey colour.

    Returns team labels in a shared namespace so they can gate merges:
        0, 1   -> the two outfield teams (colour clusters)
        -2     -> goalkeeper       -3 -> referee     -1 -> unknown
    Two goalkeepers of different kits still won't wrongly merge because the
    merge stage also requires temporal non-overlap + motion plausibility.
    """
    cls = store["cls"]
    color = store["color"]
    # role per tracklet by majority class name
    for tl in tracklets:
        roles = [role_from_name(_name(store, int(cls[r]))) for r in tl.rows]
        tl.role = max(set(roles), key=roles.count)

    players = [tl for tl in tracklets if tl.role == "player"]
    # Per-tracklet colour signature = median torso feature over its detections.
    if players:
        feats = np.stack([np.median(color[tl.rows], axis=0) for tl in players])
        feats = np.nan_to_num(feats)
        labels = _kmeans_labels(feats, n_teams, random_state)
        for tl, lab in zip(players, labels):
            tl.team = int(lab)

    for tl in tracklets:
        if tl.role == "goalkeeper":
            tl.team = -2
        elif tl.role == "referee":
            tl.team = -3
    return tracklets


def _name(store, idx):
    m = store.get("_names")
    return m[idx] if m else str(idx)


def _kmeans_labels(feats, k, random_state):
    try:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=min(k, len(feats)), n_init=10,
                    random_state=random_state)
        return km.fit_predict(feats)
    except Exception:
        # Dependency-free fallback: 1-D split on the most-separating dimension.
        var = feats.var(axis=0)
        d = int(np.argmax(var))
        thr = np.median(feats[:, d])
        return (feats[:, d] > thr).astype(int)


# --------------------------------------------------------------------------- #
# (c) APPEARANCE MERGE
# --------------------------------------------------------------------------- #
def tracklet_pair_distance(a: Tracklet, b: Tracklet, emb,
                           alpha=0.5, topk=3, max_pairs=400):
    """Appearance distance combining a global and a local cue:

        alpha * (mean-vector cosine distance)          # global average look
      + (1-alpha) * (1 - mean of top-k crop-pair sims)  # best local matches

    The local term rescues links where a player was motion-blurred for most of
    one fragment but clearly recognisable in a few crops; the global term stops
    a single lucky crop pair from forcing a bad merge.
    """
    ea = _l2norm(emb[a.rows]); eb = _l2norm(emb[b.rows])
    mean_d = 1.0 - float(np.dot(_l2norm(ea.mean(0)), _l2norm(eb.mean(0))))

    # Subsample crops so the pairwise block stays cheap on long tracklets.
    if len(ea) * len(eb) > max_pairs:
        ia = np.linspace(0, len(ea) - 1, int(np.sqrt(max_pairs))).astype(int)
        ib = np.linspace(0, len(eb) - 1, int(np.sqrt(max_pairs))).astype(int)
        ea, eb = ea[ia], eb[ib]
    sims = ea @ eb.T
    k = min(topk, sims.size)
    local_sim = float(np.mean(np.sort(sims, axis=None)[-k:]))
    local_d = 1.0 - local_sim

    return alpha * mean_d + (1.0 - alpha) * local_d


def _exit_velocity(tl: Tracklet, store, k=6):
    """Feet-point velocity (px/frame) estimated from a tracklet's last k boxes."""
    rows = tl.rows[-k:]
    if len(rows) < 2:
        return np.zeros(2, dtype=np.float32)
    fr = store["frame"][rows].astype(np.float32)
    pts = np.stack([feet_point(store["xyxy"][r]) for r in rows])
    dt = fr[-1] - fr[0]
    if dt <= 0:
        return np.zeros(2, dtype=np.float32)
    return (pts[-1] - pts[0]) / dt


def motion_plausible(a: Tracklet, b: Tracklet, store,
                     max_speed=90.0, max_jump=None, tol=40.0, width=3598):
    """Could ONE player bridge the gap between fragments A and B?

    Two guards, both required (returns (ok, prediction_error)):

    1. Absolute jump cap. The naive `speed * gap` allowance grows without
       bound, so across a long gap it would happily link two players on
       opposite touchlines. We also cap the raw displacement at `max_jump`
       pixels (default ~12% of frame width) — a player simply is not somewhere
       else entirely, however long the gap.
    2. Velocity prediction. We extrapolate A's exit velocity to B's start
       frame and require B to appear near that prediction. This is the cue
       that actually separates same-kit players: appearance can't tell them
       apart, but their trajectories can.
    """
    if a.start > b.start:
        a, b = b, a
    gap = b.start - a.end
    if gap <= 0:
        return False, 1e9
    pa = feet_point(store["xyxy"][a.rows[-1]])
    pb = feet_point(store["xyxy"][b.rows[0]])
    raw = float(np.linalg.norm(pa - pb))

    if max_jump is None:
        max_jump = 0.12 * width
    allow = min(max_speed * gap, max_jump) + tol
    if raw > allow:
        return False, raw

    v = _exit_velocity(a, store)
    pred = pa + v * gap
    err = float(np.linalg.norm(pred - pb))
    # Prediction may be off during camera pans, so allow a generous cone that
    # still rejects a full-pitch teleport.
    if err > allow + 0.5 * max_jump:
        return False, err
    return True, err


def merge_tracklets(tracklets, store, merge_thresh=0.22, alpha=0.5,
                    max_gap=60, max_speed=90.0, max_jump=None, width=3598,
                    verbose=True):
    """Greedy constrained linking. Returns a label per tracklet (the global id).

    Candidate pairs are every pair that is same-team, temporally
    non-overlapping, within `max_gap` frames and motion-plausible. We score
    each by appearance distance blended with the motion-prediction error, sort
    ascending, and union them with a union-find as long as the union stays
    temporally consistent. Motion is now a hard gate AND part of the cost, so
    the merge prefers the trajectory-consistent partner among same-kit players.
    """
    emb = store["emb"]
    N = len(tracklets)
    fsets = [tl.frame_set() for tl in tracklets]
    if max_jump is None:
        max_jump = 0.12 * width

    cands = []
    for i in range(N):
        for j in range(i + 1, N):
            ti, tj = tracklets[i], tracklets[j]
            if ti.team != tj.team:                       # hard team gate
                continue
            if temporal_overlap(fsets[i], fsets[j]) > 0:  # must not coexist
                continue
            gap = tj.start - ti.end if tj.start >= ti.end else ti.start - tj.end
            if gap > max_gap:                            # don't span huge gaps
                continue
            ok, err = motion_plausible(ti, tj, store, max_speed, max_jump,
                                       width=width)
            if not ok:                                    # hard motion gate
                continue
            d = tracklet_pair_distance(ti, tj, emb, alpha=alpha)
            if d <= merge_thresh:
                # Blend appearance with normalized motion error so the
                # trajectory-consistent candidate wins ties between same-kit players.
                cost = d + 0.15 * (err / max_jump)
                cands.append((cost, i, j))

    cands.sort(key=lambda x: x[0])

    parent = list(range(N))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    cluster_frames = [set(f) for f in fsets]
    n_merges = 0
    for d, i, j in cands:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        # Only merge if the two clusters never share a frame (keeps one body
        # per frame per identity even across chained links).
        if cluster_frames[ri] & cluster_frames[rj]:
            continue
        parent[rj] = ri
        cluster_frames[ri] |= cluster_frames[rj]
        n_merges += 1

    labels = np.array([find(i) for i in range(N)])
    # compact labels -> 0..K-1
    uniq = {v: k for k, v in enumerate(sorted(set(labels.tolist())))}
    labels = np.array([uniq[v] for v in labels])
    if verbose:
        print(f"[merge] {N} tracklets -> {len(uniq)} identities "
              f"({n_merges} links, {len(cands)} candidate pairs)")
    return labels


# --------------------------------------------------------------------------- #
# (d) INTERPOLATE gaps within each merged identity
# --------------------------------------------------------------------------- #
def interpolate_identity(rows_sorted, store, max_interp_gap=180):
    """Yield synthetic (frame, xyxy) rows filling gaps inside one identity."""
    frames = store["frame"][rows_sorted]
    boxes = store["xyxy"][rows_sorted]
    extra = []
    for a, b in zip(range(len(frames) - 1), range(1, len(frames))):
        f0, f1 = int(frames[a]), int(frames[b])
        gap = f1 - f0
        if 1 < gap <= max_interp_gap:
            for f in range(f0 + 1, f1):
                t = (f - f0) / gap
                box = (1 - t) * boxes[a] + t * boxes[b]
                extra.append((f, box.astype(np.float32)))
    return extra


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(store, meta, split_dist=0.35, min_seg=6, merge_thresh=0.22,
        alpha=0.5, max_gap=60, max_speed=90.0, max_jump=None, n_teams=2,
        max_interp_gap=60, verbose=True):
    # Attach class-name lookup for role detection.
    names = meta.get("names", {})
    store["_names"] = {int(k): v for k, v in names.items()} if names else None
    width = int(meta.get("width", 3598))

    raw = build_tracklets(store)
    if verbose:
        print(f"[load]  {len(store['frame'])} detections, "
              f"{len(raw)} online tracklets")

    frags = split_all(raw, store["emb"], split_dist, min_seg)
    if verbose:
        print(f"[split] {len(raw)} -> {len(frags)} fragments "
              f"(cut {len(frags) - len(raw)} appearance jumps)")

    frags = assign_teams(frags, store, n_teams=n_teams)
    if verbose:
        from collections import Counter
        c = Counter(tl.team for tl in frags)
        print(f"[team]  fragment team/role counts: {dict(c)}  "
              f"(0/1=teams, -2=GK, -3=ref)")

    labels = merge_tracklets(frags, store, merge_thresh=merge_thresh,
                             alpha=alpha, max_gap=max_gap,
                             max_speed=max_speed, max_jump=max_jump,
                             width=width, verbose=verbose)

    # Build the merged store: original rows get their new global id, plus
    # interpolated rows to bridge occlusion gaps.
    N = len(store["frame"])
    gid_per_row = np.full(N, -1, dtype=np.int64)
    for tl, lab in zip(frags, labels):
        gid_per_row[tl.rows] = lab

    # Assemble output arrays.
    out = dict(frame=[], tid=[], cls=[], conf=[], xyxy=[], emb=[], color=[], interp=[])
    D = store["emb"].shape[1]
    C = store["color"].shape[1]

    n_interp = 0
    for lab in np.unique(labels):
        rows = np.where(gid_per_row == lab)[0]
        order = np.argsort(store["frame"][rows])
        rows = rows[order]
        # real detections
        for r in rows:
            out["frame"].append(int(store["frame"][r]))
            out["tid"].append(int(lab))
            out["cls"].append(int(store["cls"][r]))
            out["conf"].append(float(store["conf"][r]))
            out["xyxy"].append(store["xyxy"][r])
            out["emb"].append(store["emb"][r])
            out["color"].append(store["color"][r])
            out["interp"].append(0)
        # interpolated bridge rows
        # majority class for the synthetic rows
        maj_cls = int(np.bincount(store["cls"][rows]).argmax())
        for f, box in interpolate_identity(rows, store, max_interp_gap):
            out["frame"].append(int(f))
            out["tid"].append(int(lab))
            out["cls"].append(maj_cls)
            out["conf"].append(0.0)
            out["xyxy"].append(box)
            out["emb"].append(np.full(D, np.nan, dtype=np.float32))
            out["color"].append(np.full(C, np.nan, dtype=np.float32))
            out["interp"].append(1)
            n_interp += 1

    if verbose:
        print(f"[interp] added {n_interp} interpolated boxes across gaps")
        print(f"[done]  {len(raw)} online IDs -> {len(np.unique(labels))} "
              f"stable identities")

    meta_out = dict(meta)
    meta_out.pop("_names", None)
    meta_out["n_detections"] = len(out["frame"])
    meta_out["n_identities"] = int(len(np.unique(labels)))
    return out, meta_out


def main():
    ap = argparse.ArgumentParser(
        description="Offline tracklet association (occlusion re-ID).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--store", required=True, help="Stage-1 store (.npz from track.py --dump).")
    ap.add_argument("--out", default=None, help="Merged store (default: <store>_merged.npz).")
    ap.add_argument("--split-dist", type=float, default=0.35,
                    help="Cosine distance above which a tracklet is cut (identity jump).")
    ap.add_argument("--min-seg", type=int, default=6, help="Min detections per split segment.")
    ap.add_argument("--merge-thresh", type=float, default=0.22,
                    help="Max appearance distance to link two tracklets. "
                         "Tune on your footage (use --dry-run to see the spread). "
                         "Lower = safer (fewer wrong merges / swaps).")
    ap.add_argument("--alpha", type=float, default=0.5,
                    help="Weight of global mean-vector vs local pairwise term (0..1).")
    ap.add_argument("--max-gap", type=int, default=60,
                    help="Max frame gap a single link may bridge. Small = precision.")
    ap.add_argument("--max-speed", type=float, default=90.0,
                    help="Max plausible feet-point speed (pixels/frame) for a link.")
    ap.add_argument("--max-jump", type=float, default=None,
                    help="Absolute cap (px) on how far a player may be across a gap, "
                         "regardless of gap length. Default ~12%% of frame width. "
                         "This is what stops full-pitch teleport merges.")
    ap.add_argument("--teams", type=int, default=2, help="Number of outfield teams to cluster.")
    ap.add_argument("--max-interp-gap", type=int, default=60,
                    help="Longest gap (frames) to linearly interpolate.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Run split+team+scoring and print the candidate-distance "
                         "distribution, but don't write a merged store.")
    args = ap.parse_args()

    store, meta = load_store(args.store)

    if args.dry_run:
        _dry_run(store, meta, args)
        return

    out, meta_out = run(
        store, meta, split_dist=args.split_dist, min_seg=args.min_seg,
        merge_thresh=args.merge_thresh, alpha=args.alpha, max_gap=args.max_gap,
        max_speed=args.max_speed, max_jump=args.max_jump, n_teams=args.teams,
        max_interp_gap=args.max_interp_gap)

    out_path = args.out or str(Path(args.store).with_name(Path(args.store).stem + "_merged.npz"))
    sp, mp = save_store(out_path, out["frame"], out["tid"], out["cls"],
                        out["conf"], out["xyxy"], out["emb"], out["color"],
                        out["interp"], meta_out)
    print(f"[write] merged store -> {sp}  (+ {mp.name})")
    print(f"[next]  render:  python render_tracks.py --store {out_path} --source <video>")


def _dry_run(store, meta, args):
    """Print the distribution of candidate-pair distances to help pick a
    --merge-thresh, without committing any merges."""
    names = meta.get("names", {})
    store["_names"] = {int(k): v for k, v in names.items()} if names else None
    width = int(meta.get("width", 3598))
    raw = build_tracklets(store)
    frags = split_all(raw, store["emb"], args.split_dist, args.min_seg)
    frags = assign_teams(frags, store, n_teams=args.teams)
    fsets = [tl.frame_set() for tl in frags]
    ds = []
    for i in range(len(frags)):
        for j in range(i + 1, len(frags)):
            if frags[i].team != frags[j].team:
                continue
            if temporal_overlap(fsets[i], fsets[j]) > 0:
                continue
            gap = abs(frags[i].start - frags[j].start)
            if gap > args.max_gap:
                continue
            ok, _ = motion_plausible(frags[i], frags[j], store, args.max_speed,
                                     args.max_jump, width=width)
            if not ok:
                continue
            ds.append(tracklet_pair_distance(frags[i], frags[j], store["emb"], args.alpha))
    ds = np.array(ds)
    print(f"[dry-run] {len(raw)} online -> {len(frags)} fragments")
    if len(ds):
        qs = np.percentile(ds, [5, 10, 25, 50, 75, 90])
        print("[dry-run] candidate-pair appearance distances (same-team, "
              "non-overlapping, motion-ok):")
        print(f"          count={len(ds)}  min={ds.min():.3f}  max={ds.max():.3f}")
        print(f"          pct  5/10/25/50/75/90 = "
              f"{qs[0]:.3f}/{qs[1]:.3f}/{qs[2]:.3f}/{qs[3]:.3f}/{qs[4]:.3f}/{qs[5]:.3f}")
        print(f"          -> a --merge-thresh near the {qs[1]:.2f}-{qs[2]:.2f} "
              f"range links the clearest same-player pairs.")
    else:
        print("[dry-run] no valid candidate pairs (check team/motion gates).")


if __name__ == "__main__":
    main()
