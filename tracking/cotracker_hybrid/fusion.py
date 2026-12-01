#!/usr/bin/env python3
"""
Stage C — Fusion: point-continuity linking (+ ReID re-entry fallback)
====================================================================
Turns BoT-SORT online tracks into stable GLOBAL identities.

The design mirrors the two scenarios we discussed:

  Scenario 1 (player stays IN frame, BoT-SORT swaps/drops the ID at a
  collision):  CoTracker points seeded on the player ride through the
  occlusion and land inside whatever online box the player wears afterwards.
  So if points born on online-track A keep occupying online-track B's boxes,
  A and B are the same player -> union them. Per-box PLURALITY voting +
  visibility + a coverage threshold reject the odd point that gets captured
  by an occluder (the wrong votes stay a minority).

  Scenario 2 (player leaves frame, comes back elsewhere): points die off-frame,
  so point-linking can't help. For fragments that (a) never share points and
  (b) are separated by a temporal gap, fall back to ReID-embedding cosine +
  same-team + motion plausibility — i.e. classic re-identification, but only
  fired at the handful of re-entry events instead of every frame.

Writes a merged store (tracklets.save_store format, tid = global id) and a
`id_map.json` (online tid -> global id) used by the renderers.
"""
import argparse, json, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np


# --------------------------------------------------------------------------- #
class UF:
    def __init__(self, ids):
        self.p = {i: i for i in ids}
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)   # keep smaller id as root


def point_in_box(px, py, box):
    x1, y1, x2, y2 = box
    return (px >= x1) & (px <= x2) & (py >= y1) & (py <= y2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--points", required=True)
    ap.add_argument("--out", required=True, help="merged store .npz")
    ap.add_argument("--map-out", default=None)
    # scenario-1 co-visit linking
    ap.add_argument("--min-support", type=int, default=3,
                    help="min #points that must co-visit two tracks to merge them "
                         "(higher = more robust to occluder-captured points)")
    ap.add_argument("--max-coexist", type=int, default=5,
                    help="if two tracks overlap in more than this many frames they "
                         "are simultaneous players -> never merged")
    # scenario-2 reid fallback
    ap.add_argument("--reid-fallback", action="store_true", default=True)
    ap.add_argument("--no-reid-fallback", dest="reid_fallback", action="store_false")
    ap.add_argument("--reid-cos", type=float, default=0.62,
                    help="min mean-embedding cosine to link across a gap")
    ap.add_argument("--reid-max-gap", type=int, default=200, help="frames")
    ap.add_argument("--reid-max-jump-frac", type=float, default=0.35,
                    help="max centre jump as frac of frame width across the gap")
    args = ap.parse_args()

    here = Path(__file__).parent
    # tracklets.py lives next to this file (shipped alongside) or in the parent
    # Tracking folder; make both importable.
    for p in [str(here), str(here.parent)]:
        if p not in sys.path:
            sys.path.insert(0, p)
    from tracklets import save_store

    z = np.load(args.store)
    frame_a = z["frame"]; tid_a = z["tid"]; cls_a = z["cls"]
    conf_a = z["conf"]; xyxy_a = z["xyxy"]; emb_a = z["emb"]
    color_a = z["color"]; interp_a = z["interp"]
    meta = json.load(open(Path(args.store).with_suffix(".meta.json")))
    W = int(meta["width"])
    names = {int(k): v for k, v in meta.get("names", {}).items()}

    pz = np.load(args.points)
    P = pz["tracks"]; V = pz["vis"]; pt_tid = pz["pt_tid"]   # (T,N,2),(T,N),(N,)
    T = P.shape[0]

    online_ids = sorted(int(t) for t in np.unique(tid_a))
    uf = UF(online_ids)

    # index detections by frame
    by_frame = defaultdict(list)
    for i in range(len(frame_a)):
        by_frame[int(frame_a[i])].append(i)

    # ---- Scenario 1: co-visitation linking ----
    # Each CoTracker point rides ONE real player. As the player's online ID gets
    # swapped/renumbered, that single point falls inside the boxes of every
    # online-track fragment the player wears in turn. So each point "visits" a
    # set of online-tracks; the fragments it co-visits are pieces of one player.
    # We union a pair (A,B) only when ENOUGH independent points co-visit both
    # (min_support) -> a lone point captured by an occluder can't force a merge.
    # Per frame a point is assigned to the single containing box whose centre is
    # nearest it (handles overlapping boxes when players are close).
    home = -np.ones((T, len(pt_tid)), np.int64)      # point -> online tid / frame
    for f in range(T):
        vis_idx = np.where(V[f] > 0)[0]
        dets = by_frame.get(f, [])
        if len(vis_idx) == 0 or not dets:
            continue
        boxes = xyxy_a[dets]; dtid = tid_a[dets]
        bcx = (boxes[:, 0] + boxes[:, 2]) / 2
        bcy = (boxes[:, 1] + boxes[:, 3]) / 2
        for j in vis_idx:
            px, py = P[f, j]
            inside = ((px >= boxes[:, 0]) & (px <= boxes[:, 2]) &
                      (py >= boxes[:, 1]) & (py <= boxes[:, 3]))
            cand = np.where(inside)[0]
            if len(cand) == 0:
                continue
            if len(cand) > 1:
                d = (bcx[cand] - px) ** 2 + (bcy[cand] - py) ** 2
                cand = [cand[int(np.argmin(d))]]
            home[f, j] = int(dtid[cand[0]])

    # frame span per online track (to forbid merging tracks that truly coexist)
    span = {}
    for b in online_ids:
        fr = frame_a[tid_a == b]
        span[b] = (int(fr.min()), int(fr.max()))

    def coexist(a, b):
        a0, a1 = span[a]; b0, b1 = span[b]
        return max(0, min(a1, b1) - max(a0, b0))   # overlapping-frame count

    covisit = defaultdict(int)                       # (A,B) -> #points visiting both
    for j in range(len(pt_tid)):
        visited = np.unique(home[:, j])
        visited = [int(v) for v in visited if v >= 0]
        for ii in range(len(visited)):
            for jj in range(ii + 1, len(visited)):
                a, b = sorted((visited[ii], visited[jj]))
                covisit[(a, b)] += 1

    linked_pairs = 0
    for (a, b), c in sorted(covisit.items(), key=lambda kv: -kv[1]):
        if a == b or c < args.min_support:
            continue
        if coexist(a, b) > args.max_coexist:         # two simultaneous players
            continue
        if uf.find(a) != uf.find(b):
            uf.union(a, b); linked_pairs += 1

    n_after_pts = len(set(uf.find(t) for t in online_ids))
    print(f"[fusion] co-visit linking: {linked_pairs} pairs merged, "
          f"{len(online_ids)} online -> {n_after_pts} identities")

    # ---- Scenario 2: ReID re-entry fallback on residual fragments ----
    if args.reid_fallback:
        # per online-track: frame span, mean emb, entry/exit centre, team(color)
        span, memb, c_start, c_end = {}, {}, {}, {}
        for b in online_ids:
            rows = np.where(tid_a == b)[0]
            fr = frame_a[rows]; order = np.argsort(fr)
            rows = rows[order]; fr = fr[order]
            span[b] = (int(fr[0]), int(fr[-1]))
            e = emb_a[rows]
            e = e[~np.isnan(e).any(1)]
            memb[b] = e.mean(0) / (np.linalg.norm(e.mean(0)) + 1e-9) if len(e) else None
            box0 = xyxy_a[rows[0]]; box1 = xyxy_a[rows[-1]]
            c_start[b] = ((box0[0]+box0[2])/2, box0[3])
            c_end[b] = ((box1[0]+box1[2])/2, box1[3])

        # team by 2-means on torso colour among 'player' class (gk/ref excluded)
        team = teams_by_colour(tid_a, cls_a, color_a, names, online_ids)

        roots = sorted(set(uf.find(t) for t in online_ids))
        # candidate links: root A ends, root B starts later, non-overlap, gap ok
        def root_span(r):
            xs = [span[b] for b in online_ids if uf.find(b) == r]
            return min(s for s, _ in xs), max(e for _, e in xs)
        cand = []
        for ra in roots:
            a_s, a_e = root_span(ra)
            for rb in roots:
                if rb <= ra:
                    continue
                b_s, b_e = root_span(rb)
                # order so first ends before second starts (a gap)
                if a_e < b_s:
                    first, second, gap = ra, rb, b_s - a_e
                elif b_e < a_s:
                    first, second, gap = rb, ra, a_s - b_e
                else:
                    continue
                if gap > args.reid_max_gap:
                    continue
                ea = _root_emb(first, uf, online_ids, memb)
                eb = _root_emb(second, uf, online_ids, memb)
                if ea is None or eb is None:
                    continue
                if team.get(first, -1) != team.get(second, -1):
                    continue
                cos = float(ea @ eb)
                # motion: exit centre of `first` vs entry centre of `second`
                jump = np.hypot(*(np.subtract(_root_c_end(first, uf, online_ids, c_end),
                                              _root_c_start(second, uf, online_ids, c_start))))
                if cos >= args.reid_cos and jump <= args.reid_max_jump_frac * W:
                    cand.append((cos, first, second))
        cand.sort(reverse=True)
        linked = 0
        for cos, a, b in cand:
            if uf.find(a) != uf.find(b):
                uf.union(a, b); linked += 1
        print(f"[fusion] reid fallback linked {linked} gap pairs")

    # ---- emit global ids ----
    root2gid, nxt = {}, 1
    gid_a = np.empty(len(frame_a), np.int64)
    for i in range(len(frame_a)):
        r = uf.find(int(tid_a[i]))
        if r not in root2gid:
            root2gid[r] = nxt; nxt += 1
        gid_a[i] = root2gid[r]
    id_map = {int(t): root2gid[uf.find(int(t))] for t in online_ids}

    n_global = len(set(id_map.values()))
    print(f"[fusion] FINAL: {len(online_ids)} online -> {n_global} global identities")

    meta2 = dict(meta); meta2["n_identities"] = n_global
    save_store(args.out, frame_a, gid_a, cls_a, conf_a, xyxy_a,
               emb_a, color_a, interp_a, meta2)
    mp = args.map_out or str(Path(args.out).with_name("id_map.json"))
    json.dump({str(k): int(v) for k, v in id_map.items()}, open(mp, "w"), indent=2)
    print(f"[fusion] wrote {args.out} and {mp}")


def _root_emb(r, uf, ids, memb):
    es = [memb[b] for b in ids if uf.find(b) == r and memb[b] is not None]
    if not es:
        return None
    m = np.mean(es, 0)
    return m / (np.linalg.norm(m) + 1e-9)

def _root_c_end(r, uf, ids, c_end):
    xs = [(b, c_end[b]) for b in ids if uf.find(b) == r]
    return c_end[max(b for b, _ in xs)]

def _root_c_start(r, uf, ids, c_start):
    xs = [(b, c_start[b]) for b in ids if uf.find(b) == r]
    return c_start[min(b for b, _ in xs)]


def teams_by_colour(tid_a, cls_a, color_a, names, online_ids):
    """2-means on mean torso colour among outfield players; gk=-2, ref=-3."""
    from sklearn.cluster import KMeans
    def role(c):
        n = str(names.get(int(c), c)).lower()
        if "ref" in n: return "ref"
        if "goal" in n or "keeper" in n: return "gk"
        return "player"
    feats, ids = [], []
    role_of_track = {}
    for b in online_ids:
        rows = np.where(tid_a == b)[0]
        rc = Counter(role(c) for c in cls_a[rows]).most_common(1)[0][0]
        role_of_track[b] = rc
        if rc == "player":
            feats.append(color_a[rows].mean(0)); ids.append(b)
    team = {}
    for b, r in role_of_track.items():
        team[b] = -2 if r == "gk" else (-3 if r == "ref" else -1)
    if len(feats) >= 2:
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(np.array(feats))
        for b, lab in zip(ids, km.labels_):
            team[b] = int(lab)
    return team


if __name__ == "__main__":
    main()
