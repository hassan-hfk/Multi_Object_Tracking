"""
bench_eval.py: scores for one clip x variant.

  * TrackEval (HOTA, DetA, AssA, IDF1, IDSW, Frag, MOTA), overall (all people,
    class-agnostic, the SoccerNet protocol minus the ball) and per class
    (GT player / goalkeeper / referee against predictions of that kind).
    GT "other" people are distractors: a prediction matched to one is
    removed, as MOTChallenge does. The ball is not evaluated.
  * Per-frame GT <-> prediction matching (IoU >= 0.5, CLEAR-style: an existing
    match is kept when still valid) -> each GT player's predicted-ID sequence.
  * Collision score: every GT pair whose boxes overlap; does each player keep
    one predicted ID from 1 s before to 1 s after the contact?
  * ID-change events: every time a GT player's predicted ID changes, with
    the cause.
"""
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from bench_common import ROLE_CODE, ROLE_NAME, iou_matrix

KIND_CODE = {"goalkeeper": 0, "player": 1, "referee": 2}
PERSON = (ROLE_CODE["player"], ROLE_CODE["goalkeeper"], ROLE_CODE["referee"])
OTHER = ROLE_CODE["other"]


def _trackeval():
    import numpy as _np
    for name, typ in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(_np, name):        # TrackEval still uses the old aliases
            setattr(_np, name, typ)
    import trackeval
    return trackeval


# ── inputs ───────────────────────────────────────────────────────────────────
def preds_from_frames(frames):
    """Final frames_data -> per-frame float arrays [id x1 y1 x2 y2 kind team conf]."""
    out = []
    for f in frames:
        rows = []
        for p in f["players"]:
            b = p["bbox"]
            team = p.get("team")
            rows.append([p["id"], b[0], b[1], b[2], b[3], KIND_CODE.get(p["kind"], 1),
                         -1 if team is None else team, p.get("conf", 1.0)])
        out.append(np.asarray(rows, np.float64).reshape(-1, 8))
    return out


def gt_frames(gt, n):
    """gt rows [frame0 id x1 y1 x2 y2 role side] -> per-frame arrays (people + other)."""
    out = [np.zeros((0, 8)) for _ in range(n)]
    keep = gt[np.isin(gt[:, 6].astype(int), PERSON + (OTHER,))]
    for i in range(n):
        out[i] = keep[keep[:, 0].astype(int) == i]
    return out


def remove_distractors(G, P, thr=0.5):
    """Drop predictions matched (IoU >= thr, Hungarian) to GT 'other' people."""
    out = []
    for g, p in zip(G, P):
        if len(p) == 0 or not np.any(g[:, 6].astype(int) == OTHER):
            out.append(p)
            continue
        S = iou_matrix(g[:, 2:6], p[:, 1:5])
        S[S < thr - 1e-9] = 0
        r, c = linear_sum_assignment(-S)
        drop = {cc for rr, cc in zip(r, c) if S[rr, cc] > 0 and int(g[rr, 6]) == OTHER}
        out.append(p[[k for k in range(len(p)) if k not in drop]])
    return out


# ── TrackEval ────────────────────────────────────────────────────────────────
def _te_data(G, P):
    gt_map, tr_map = {}, {}
    gt_ids, tr_ids, sims = [], [], []
    n_gt = n_tr = 0
    for g, p in zip(G, P):
        gi = np.array([gt_map.setdefault(int(t), len(gt_map)) for t in g[:, 1]], int)
        ti = np.array([tr_map.setdefault(int(t), len(tr_map)) for t in p[:, 0]], int)
        gt_ids.append(gi)
        tr_ids.append(ti)
        sims.append(iou_matrix(g[:, 2:6], p[:, 1:5]))
        n_gt += len(gi)
        n_tr += len(ti)
    return {"gt_ids": gt_ids, "tracker_ids": tr_ids, "similarity_scores": sims,
            "num_gt_dets": n_gt, "num_tracker_dets": n_tr,
            "num_gt_ids": len(gt_map), "num_tracker_ids": len(tr_map),
            "num_timesteps": len(G)}


def trackeval_raw(G, P):
    te = _trackeval()
    data = _te_data(G, P)
    mets = {"HOTA": te.metrics.HOTA(), "CLEAR": te.metrics.CLEAR({"PRINT_CONFIG": False}),
            "Identity": te.metrics.Identity({"PRINT_CONFIG": False})}
    return {k: m.eval_sequence(data) for k, m in mets.items()}


def summarize_raw(raw):
    h, c, i = raw["HOTA"], raw["CLEAR"], raw["Identity"]
    return {"HOTA": 100 * float(np.mean(h["HOTA"])), "DetA": 100 * float(np.mean(h["DetA"])),
            "AssA": 100 * float(np.mean(h["AssA"])), "LocA": 100 * float(np.mean(h["LocA"])),
            "IDF1": 100 * float(i["IDF1"]), "IDP": 100 * float(i["IDP"]), "IDR": 100 * float(i["IDR"]),
            "MOTA": 100 * float(c["MOTA"]), "IDSW": int(c["IDSW"]), "Frag": int(c["Frag"]),
            "CLR_TP": int(c["CLR_TP"]), "CLR_FN": int(c["CLR_FN"]), "CLR_FP": int(c["CLR_FP"])}


def combine_raw(raws):
    """Combine per-clip raw TrackEval results (dict clip -> raw) like TrackEval does."""
    te = _trackeval()
    mets = {"HOTA": te.metrics.HOTA(), "CLEAR": te.metrics.CLEAR({"PRINT_CONFIG": False}),
            "Identity": te.metrics.Identity({"PRINT_CONFIG": False})}
    return {k: m.combine_sequences({c: r[k] for c, r in raws.items()}) for k, m in mets.items()}


def score_tracks(G, P):
    """Overall + per-class raw TrackEval results."""
    Gp = [g[np.isin(g[:, 6].astype(int), PERSON)] for g in G]
    raws = {"all": trackeval_raw(Gp, P)}
    for cname in ("player", "goalkeeper", "referee"):
        rc = ROLE_CODE[cname]
        kc = KIND_CODE[cname]
        raws[cname] = trackeval_raw([g[g[:, 6].astype(int) == rc] for g in Gp],
                                    [p[p[:, 5].astype(int) == kc] for p in P])
    return raws


# ── per-frame matching ───────────────────────────────────────────────────────
def match_sequences(G, P, thr=0.5):
    """CLEAR-style matching per frame. Returns {gt_id: {frame: (pred_id, row)}}
    and {pred_id: {frame: gt_id}}."""
    seq = defaultdict(dict)
    owner = defaultdict(dict)
    prev = {}
    for i, (g, p) in enumerate(zip(G, P)):
        gpe = g[np.isin(g[:, 6].astype(int), PERSON)]
        if len(gpe) == 0 or len(p) == 0:
            continue
        S = iou_matrix(gpe[:, 2:6], p[:, 1:5])
        ok = S >= thr - 1e-9
        bonus = np.zeros_like(S)
        for a, gid in enumerate(gpe[:, 1].astype(int)):
            if gid in prev:
                bonus[a] = (p[:, 0].astype(int) == prev[gid]) * 1000.0
        score = np.where(ok, S + bonus, 0.0)
        r, c = linear_sum_assignment(-score)
        for a, b in zip(r, c):
            if score[a, b] <= 0:
                continue
            gid, pid = int(gpe[a, 1]), int(p[b, 0])
            seq[gid][i] = (pid, b)
            owner[pid][i] = gid
            prev[gid] = pid
    return seq, owner


def _mode(xs):
    xs = [x for x in xs if x is not None]
    return Counter(xs).most_common(1)[0][0] if xs else None


def kept_id(seq_g, a, b, W, min_frames=3):
    """Does a GT player keep one predicted ID from W frames before frame a
    to W frames after frame b? Returns (pre_id, post_id, outcome-ish)."""
    pre = [seq_g[f][0] for f in range(a - W, a) if f in seq_g]
    post = [seq_g[f][0] for f in range(b + 1, b + 1 + W) if f in seq_g]
    pre_id = _mode(pre) if len(pre) >= min_frames else None
    post_id = _mode(post) if len(post) >= min_frames else None
    return pre_id, post_id


# ── collisions ───────────────────────────────────────────────────────────────
def contact_episodes(G, min_iou, max_gap=3):
    """GT person pairs whose boxes overlap -> episodes (g1, g2, start, end, max_iou)."""
    live = {}
    eps = []
    for i, g in enumerate(G):
        gpe = g[np.isin(g[:, 6].astype(int), PERSON)]
        if len(gpe) < 2:
            continue
        S = iou_matrix(gpe[:, 2:6], gpe[:, 2:6])
        ids = gpe[:, 1].astype(int)
        a, b = np.where(np.triu(S, 1) >= max(min_iou, 1e-9))
        for x, y in zip(a, b):
            key = (min(ids[x], ids[y]), max(ids[x], ids[y]))
            e = live.get(key)
            if e is not None and i - e[3] <= max_gap + 1:
                e[3] = i
                e[4] = max(e[4], S[x, y])
            else:
                if e is not None:
                    eps.append(tuple(e))
                live[key] = [key[0], key[1], i, i, float(S[x, y])]
    eps.extend(tuple(e) for e in live.values())
    return sorted(eps, key=lambda e: (e[2], e[0], e[1]))


def gt_track_info(gt, meta):
    info = {}
    for t in np.unique(gt[:, 1].astype(int)):
        r = gt[gt[:, 1].astype(int) == t][0]
        m = meta["tracks"].get(int(t), {})
        info[int(t)] = {"role": ROLE_NAME.get(int(r[6]), "other"), "side": int(r[7]),
                        "jersey": m.get("jersey", ""), "raw": m.get("raw", "")}
    return info


def pair_category(i1, i2):
    r1, r2 = i1["role"], i2["role"]
    if "referee" in (r1, r2):
        return "with_referee"
    if i1["side"] >= 0 and i1["side"] == i2["side"]:
        return "same_team"
    if i1["side"] >= 0 and i2["side"] >= 0:
        return "other_team"
    return "unknown_team"


def collisions(G, seqs, info, fps, cfg, event_type):
    """One row per (episode, player, variant)."""
    W = int(round(cfg.get("COLLISION_WINDOW_S", 1.0) * fps))
    eps = contact_episodes(G, cfg.get("COLLISION_MIN_IOU", 0.1))
    present = defaultdict(set)          # GT id -> frames where its box exists
    for i, g in enumerate(G):
        for gid in g[:, 1].astype(int):
            present[int(gid)].add(i)
    n = len(G)
    rows = []
    for k, (g1, g2, s, e, miou) in enumerate(eps):
        i1, i2 = info.get(g1), info.get(g2)
        if i1 is None or i2 is None:
            continue
        cat = pair_category(i1, i2)
        gk = "goalkeeper" in (i1["role"], i2["role"])
        for me, other, im in ((g1, g2, i1), (g2, g1, i2)):
            for v, (seq, _owner) in seqs.items():
                sm, so = seq.get(me, {}), seq.get(other, {})
                pre, post = kept_id(sm, s, e, W)
                pre_o, _ = kept_id(so, s, e, W)
                ids_window = {sm[f][0] for f in range(s - W, e + W + 1) if f in sm}
                gt_pre = sum(1 for f in range(s - W, s) if f in present[me])
                gt_post = sum(1 for f in range(e + 1, e + 1 + W) if f in present[me])
                if gt_pre < 3 or gt_post < 3:
                    # the clip starts/ends, or the player is out of the picture,
                    # within 1 s of the contact: nothing to judge (left out of the rates)
                    out = "not_scorable"
                elif pre is None:
                    out = "no_id_before"
                elif post is None:
                    out = "lost"
                elif post == pre:
                    out = "kept"
                elif pre_o is not None and post == pre_o:
                    out = "swapped"
                else:
                    out = "switched"
                rows.append({"episode": k, "start": s, "end": e, "frames": e - s + 1,
                             "max_iou": round(miou, 3), "gt_id": me, "other_gt_id": other,
                             "role": im["role"], "side": im["side"], "category": cat,
                             "involves_gk": gk, "event_type": event_type, "variant": v,
                             "pre_id": pre, "post_id": post, "outcome": out,
                             "gt_frames_before": gt_pre, "gt_frames_after": gt_post,
                             "clean": out == "kept" and len(ids_window) == 1,
                             "n_ids_in_window": len(ids_window)})
    return rows


# ── ID-change events ─────────────────────────────────────────────────────────
def _nearest(g_frame, gid, box, H):
    """Distance from this GT player to the nearest other GT person: in box
    heights (image) and metres (through the homography, when there is one)."""
    others = g_frame[(g_frame[:, 1].astype(int) != gid) & np.isin(g_frame[:, 6].astype(int), PERSON)]
    if len(others) == 0:
        return None, None, None
    c = np.array([(box[0] + box[2]) / 2, box[3]])
    h = max(box[3] - box[1], 1.0)
    oc = np.column_stack([(others[:, 2] + others[:, 4]) / 2, others[:, 5]])
    d = np.hypot(*(oc - c).T)
    j = int(np.argmin(d))
    dm = None
    if H is not None and np.all(np.isfinite(H)):
        import cv2
        pts = np.array([[c], [oc[j]]], np.float32)
        q = cv2.perspectiveTransform(pts, H.astype(np.float64)).reshape(-1, 2)
        dm = float(np.hypot(*(q[0] - q[1])))
    return float(d[j] / h), dm, int(others[j, 1])


def id_events(variant, G, P, seq, owner, info, raw_dets, cuts, H, fresh, img_wh, cfg):
    """One row per change of the predicted ID on a GT player."""
    W_look = int(cfg.get("EVENT_CONTEXT_FRAMES", 10))
    contact_iou = cfg.get("EVENT_CONTACT_IOU", 0.05)
    edge = cfg.get("EDGE_MARGIN_PX", 8)
    cuts = sorted(int(c) for c in cuts)
    rows = []
    n = len(G)
    gt_by = [{int(r[1]): r for r in g} for g in G]
    pred_frames = defaultdict(list)
    for i, p in enumerate(P):
        for r in p:
            pred_frames[int(r[0])].append(i)
    for gid, s in seq.items():
        frames = sorted(s)
        last_id, last_f = None, None
        for f in frames:
            pid = s[f][0]
            if last_id is not None and pid != last_id:
                rows.append(_describe(variant, gid, last_f, f, last_id, pid, G, P, seq, owner, info,
                                      raw_dets, cuts, H, fresh, img_wh, gt_by, pred_frames,
                                      W_look, contact_iou, edge, n))
            last_id, last_f = pid, f
    return rows


def _describe(variant, gid, a, b, old, new, G, P, seq, owner, info, raw_dets, cuts, H, fresh,
              img_wh, gt_by, pred_frames, W, contact_iou, edge, n):
    me = info.get(gid, {"role": "?", "side": -1, "jersey": ""})
    gap = b - a - 1
    absent = [f for f in range(a + 1, b) if gid not in gt_by[f]]
    present_gap = [f for f in range(a + 1, b) if gid in gt_by[f]]
    # detector: frames in the gap where no raw detection covers the player
    miss = hidden = 0
    if raw_dets is not None:
        for f in present_gap:
            g = gt_by[f][gid]
            d = raw_dets[f]
            if len(d) == 0:
                miss += 1
                continue
            S = iou_matrix(g[None, 2:6], d[:, :4])[0]
            if not np.any(S >= 0.5):
                miss += 1
            elif not np.any((S >= 0.5) & (d[:, 4] >= 0.35)):
                hidden += 1
    # contact with another GT person around the change
    lo, hi = max(0, a - W), min(n - 1, b + W)
    best = (0.0, 0.0, None)
    for f in range(lo, hi + 1):
        g = gt_by[f].get(gid)
        if g is None:
            continue
        for oid, o in gt_by[f].items():
            if oid == gid or int(o[6]) not in PERSON:
                continue
            S = iou_matrix(g[None, 2:6], o[None, 2:6])[0, 0]
            if S <= 0:
                continue
            ix = max(0, min(g[4], o[4]) - max(g[2], o[2])) * max(0, min(g[5], o[5]) - max(g[3], o[3]))
            ioa = ix / max((g[4] - g[2]) * (g[5] - g[3]), 1e-9)
            if S > best[0]:
                best = (float(S), float(ioa), oid)
    # two predicted boxes on this player around the change
    dup = False
    for f in range(max(0, a - 2), min(n - 1, b + 2) + 1):
        g = gt_by[f].get(gid)
        if g is None or len(P[f]) < 2:
            continue
        S = iou_matrix(g[None, 2:6], P[f][:, 1:5])[0]
        if np.sum(S >= 0.5) >= 2:
            dup = True
            break
    cut = any(a < c <= b for c in cuts)
    g_at = gt_by[b].get(gid)
    w, h = img_wh
    near_edge = False
    for f in (a, b):
        g = gt_by[f].get(gid)
        if g is not None and (g[2] <= edge or g[3] <= edge or g[4] >= w - edge or g[5] >= h - edge):
            near_edge = True
    # who had the new ID before, who got the old ID after
    took_from = None
    for f in range(b - 1, max(-1, b - 50), -1):
        o = owner.get(new, {}).get(f)
        if o is not None and o != gid:
            took_from = o
            break
    old_went = None
    for f in range(b, min(n, b + 50)):
        o = owner.get(old, {}).get(f)
        if o is not None and o != gid:
            old_went = o
            break
    old_alive = any(abs(f - b) <= 5 for f in pred_frames.get(old, []))
    contact_rel = None
    if best[2] is not None:
        oi = info.get(best[2], {"role": "?", "side": -1})
        contact_rel = ("referee" if "referee" in (me["role"], oi["role"]) else
                       "same_team" if me["side"] >= 0 and me["side"] == oi["side"] else
                       "other_team" if me["side"] >= 0 and oi["side"] >= 0 else "unknown")
    if cut:
        cause = "camera cut"
    elif dup:
        cause = "duplicate box"
    elif absent or (near_edge and gap > 0):
        cause = "left frame and came back"
    elif best[2] is not None and best[1] >= 0.5:
        cause = "occlusion"
    elif best[2] is not None and best[0] >= contact_iou:
        cause = {"same_team": "same-team contact", "other_team": "other-team contact",
                 "referee": "other-team contact"}.get(contact_rel, "other-team contact")
    elif miss > 0:
        cause = "detector miss"
    else:
        cause = "unexplained"
    dist_bh = dist_m = near_id = None
    if g_at is not None:
        Hb = H[b] if fresh[b] else None
        dist_bh, dist_m, near_id = _nearest(G[b], gid, g_at[2:6], Hb)
    kind = ("swap" if took_from is not None and old_went == took_from else
            "id_taken" if took_from is not None else
            "id_switch" if old_alive else "new_id")
    return {"variant": variant, "frame": int(b), "last_frame_old_id": int(a), "gap_frames": int(gap),
            "gt_id": int(gid), "role": me["role"], "team_side": me["side"], "jersey": me.get("jersey", ""),
            "pred_before": int(old), "pred_after": int(new), "kind": kind,
            "new_id_was_on_gt": took_from, "old_id_went_to_gt": old_went, "cause": cause,
            "contact_gt": best[2], "contact_rel": contact_rel, "contact_iou": round(best[0], 3),
            "contact_ioa": round(best[1], 3), "gap_frames_gt_absent": len(absent),
            "gap_frames_detector_miss": miss, "gap_frames_hidden_lowconf": hidden,
            "near_edge": near_edge, "camera_cut": cut,
            "nearest_other_gt": near_id,
            "nearest_dist_boxh": None if dist_bh is None else round(dist_bh, 3),
            "nearest_dist_m": None if dist_m is None else round(dist_m, 2)}