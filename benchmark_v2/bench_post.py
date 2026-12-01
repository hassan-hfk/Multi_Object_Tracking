"""
bench_post.py: the CPU pass for one (recording, clip) (needs only recording.npz).

App-kind variants (baseline, fix_v2): replay the tracker, rebuild the app's
frames, run the hindsight pass when the variant has one, run the app's
finalize. Raw-kind variants (prt, prt_link, prt_link2): PRTreID BoT-SORT
replay, optional linker, tracker rows scored directly (as batch 1 did).
Then score every variant and write the clip's result files.
"""
import gzip
import json
import os
import pickle
import time

import numpy as np
import pandas as pd

import bench_eval as E
import bench_replay as R
from bench_common import (GT_REC, ROLE_CODE, variants_of_recording, atomic_df_csv, atomic_write_json,
                          atomic_write_text, box_key, load_gt_meta, log, setup_app_import)

PERSON_GT = (ROLE_CODE["player"], ROLE_CODE["goalkeeper"], ROLE_CODE["referee"])
GT_CLS = {ROLE_CODE["player"]: 1, ROLE_CODE["goalkeeper"]: 0, ROLE_CODE["referee"]: 2}


def _per_frame(rows, n, ncol):
    return R.split_frames(rows, n, ncol)


def _feats_per_frame(dets, feats):
    out, k = [], 0
    for d in dets:
        m = len(d)
        out.append(feats[k:k + m] if m else None)
        k += m
    if k != len(feats):
        raise RuntimeError(f"feature rows {len(feats)} != boxes {k}")
    return out


def load_recording(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def _filter_conf(D, F, min_conf):
    """keep detections with conf >= min_conf (and their feature rows)"""
    if min_conf is None:
        return D, F
    D2, F2 = [], []
    for d, f in zip(D, F):
        k = d[:, 4] > min_conf      # ultralytics keeps conf > conf_thres
        D2.append(d[k])
        F2.append(f[k] if f is not None and len(d) else (None if not k.any() else f))
    return D2, F2


def post_clip(cfg, clip, rec_name, out_dir, variants=None):
    """CPU part for one (recording, clip): every variant of this recording
    (and the GT-box variants on the old recording), scores, events, patterns."""
    import bench_link as L
    import bench_patterns as BP
    t0 = time.time()
    pipeline, team_parity, team_assign = setup_app_import(cfg["APP_DIR"], cfg["LAB_DIR"], cfg["APP_ENV"])
    import pitch_filter
    import pnl_homography
    import lab_fixes
    rec = load_recording(os.path.join(out_dir, "recording.npz"))
    with open(os.path.join(out_dir, "team_model.pkl"), "rb") as fh:
        team_model = pickle.load(fh)
    meta_rec = json.load(open(os.path.join(out_dir, "record_meta.json")))
    gt = np.load(clip["gt_npy"])
    gmeta = load_gt_meta(clip)
    n = len(rec["fresh"])
    fps = float(meta_rec.get("fps") or clip["fps"])
    W, Hh = clip["width"], clip["height"]
    yaml_path = os.path.join(cfg["APP_DIR"], pipeline.TRACKER_CFG)
    cuts = [int(i) for i in np.flatnonzero(rec["cut_dist"] > lab_fixes.SHOT_CUT_BHATTA)]

    det = {"pc": _per_frame(rec["det_pc"], n, 6), "ag": _per_frame(rec["det_ag"], n, 6)}
    feat = {"pc": _feats_per_frame(det["pc"], rec["feat_pc"]),
            "ag": _feats_per_frame(det["ag"], rec["feat_ag"])}
    gt_person = gt[np.isin(gt[:, 6].astype(int), PERSON_GT)]
    gtd = []
    for i in range(n):
        g = gt_person[gt_person[:, 0].astype(int) == i]
        cls = np.array([GT_CLS[int(c)] for c in g[:, 6]], np.float32)
        gtd.append(np.column_stack([g[:, 2:6], np.ones(len(g)), cls]).astype(np.float32).reshape(-1, 6))
    det["gt"] = gtd
    feat["gt"] = _feats_per_frame(gtd, rec["gt_feat"])

    # box tables
    index = {box_key(int(b[0]), b[1:5]): j for j, b in enumerate(rec["box"])}
    emb, crop_ok = rec["box_emb"], rec["box_crop_ok"]
    col, col_ok = rec["box_col"], rec["box_col_ok"]
    rec_view = {"box_emb": emb, "box_ok": crop_ok, "H": rec["H"], "fresh": rec["fresh"]}
    team_for_link = R.ReplayTeam(team_model, team_parity).t
    classify = team_for_link._classify if team_for_link.centroids is not None else None

    allv = variants_of_recording(rec_name, rec_name == GT_REC)
    skip, skip_s = set(cfg.get("SKIP_METHODS", [])), set(cfg.get("SKIP_SETTINGS", []))
    variants = variants or [v for v, sp in allv.items() if sp["method"] not in skip and sp["setting"] not in skip_s]
    results, fixes, P_raw, dets_of = {}, {}, {}, {}
    prt_cache = {}
    timing = {}
    for v in variants:
        tv = time.time()
        spec = allv[v]
        src = "gt" if spec["boxes"] == "gt" else spec["nms"]
        D, F = _filter_conf(det[src], feat[src], spec["min_conf"])
        dets_of[v] = None if spec["boxes"] == "gt" else D
        if spec["kind"] == "app":
            tracked = R.replay_tracker(spec["tracker"], yaml_path, D, F, rec["gmc"], (Hh, W), cuts)

            def index_of(fi, bbox, didx, D=D):
                j = index.get(box_key(fi, bbox))
                if j is None and didx is not None and 0 <= didx < len(D[fi]):
                    j = index.get(box_key(fi, D[fi][int(didx)][:4]))
                return j

            def lookup(fi, bbox, didx, index_of=index_of):
                j = index_of(fi, bbox, didx)
                if j is None:
                    return None
                return bool(crop_ok[j]), emb[j]

            team = R.ReplayTeam(team_model, team_parity)
            frames = R.build_frames(pipeline, pitch_filter, pnl_homography, tracked,
                                    rec["H"], rec["fresh"], fps, team, lookup)
            st = {"team_lookup_misses": team.misses}
            if spec["hindsight"]:
                color = {}
                if spec["hindsight"] == "v2":
                    for fi, rows in enumerate(tracked):
                        for r in rows:
                            if r[4] < 0:
                                continue
                            j = index_of(fi, r[:4], int(r[7]))
                            if j is not None and col_ok[j]:
                                color[(fi, int(r[4]))] = col[j]
                st.update(R.run_hindsight(spec["hindsight"], frames, team.t, fps,
                                          team.embeddings_for_b(), color, cuts))
            res, fin_log = R.finalize(pipeline, frames, team.t, n, fps, W, Hh)
            R.strip_private(res["frames"])
            st["finalize_log"] = fin_log
            results[v] = res["frames"]
            _write_tracks(out_dir, v, res["frames"])
        else:
            key = (spec["setting"], src)
            if key not in prt_cache:
                ns = L.make_cfg(yaml_path, **L.PRT_TRACKER)
                Fp = L.prt_feats(index, emb, crop_ok, D)
                prt_cache[key] = L.run_tracker(ns, D, Fp, rec["gmc"], (Hh, W), cuts)
            o = prt_cache[key]
            st = {"tracker": dict(L.PRT_TRACKER), "camera_cuts": cuts, "min_conf_output": L.MIN_CONF}
            if spec["link"] is None:
                Pv = L.to_preds(o)
            elif spec["link"] == "v1":
                Pv, info_l = L.link_v1(o, rec_view, D, index, fps)
                st.update({"linker": "v1", "settings": dict(L.LINK_V1), **info_l})
            else:
                Pv, info_l = L.link_v2(o, rec_view, D, index, fps, classify)
                st.update({"linker": "v2 (new, untested)", "settings": dict(L.LINK_V1),
                           "w_motion": L.W_MOTION, "motion_gap_s": L.MOTION_GAP_S,
                           "team_min_votes": L.TEAM_MIN_VOTES, "team_min_share": L.TEAM_MIN_SHARE, **info_l})
            P_raw[v] = Pv
            _write_tracks_raw(out_dir, v, Pv)
        timing[v] = round(time.time() - tv, 1)
        st["seconds"] = timing[v]
        fixes[v] = st
        atomic_write_json(os.path.join(out_dir, f"fixes_{v}.json"), _jsonable(st))
    # parity of the replayed baseline with the app's own result (unfiltered settings only)
    parity = None
    base_v = next((v for v in variants if allv[v]["method"] == "baseline" and allv[v]["boxes"] == "det"
                   and allv[v]["min_conf"] is None), None)
    if base_v in results and os.path.exists(os.path.join(out_dir, "app_result.json.gz")):
        with gzip.open(os.path.join(out_dir, "app_result.json.gz"), "rt") as fh:
            app = json.load(fh)
        parity = result_parity(app["frames"], results[base_v])
        parity["variant"] = base_v
        log(f"  [post] {clip['id']}/{rec_name}: replayed {base_v} vs app result: "
            f"{parity['entries_identical']}/{parity['entries_app']} entries identical "
            f"(ids {parity['ids_equal']}, teams {parity['teams_equal']}, pitch {parity['pitch_equal']})")

    # ── scoring ──────────────────────────────────────────────────────────────
    G = E.gt_frames(gt, n)
    info = E.gt_track_info(gt, gmeta)
    event_type = gmeta["event"]
    P, seqs, raws, summ = {}, {}, {}, {}
    for v in variants:
        pred = E.preds_from_frames(results[v]) if v in results else P_raw[v]
        p = E.remove_distractors(G, pred)
        P[v] = p
        seqs[v] = E.match_sequences(G, p)
        raws[v] = E.score_tracks(G, p)
        summ[v] = {c: E.summarize_raw(r) for c, r in raws[v].items()}
        summ[v]["all"]["n_pred_ids"] = int(len({int(x) for f in p for x in f[:, 0]}))
    summ["_gt"] = {"n_gt_ids": int(len(info)),
                   "n_gt_person_ids": int(sum(1 for i in info.values() if i["role"] in ("player", "goalkeeper", "referee")))}
    coll = pd.DataFrame(E.collisions(G, seqs, info, fps, cfg, event_type))
    ev_rows = []
    for v in variants:
        seq, owner = seqs[v]
        ev_rows += E.id_events(v, G, P[v], seq, owner, info, dets_of[v], cuts, rec["H"],
                               rec["fresh"], (W, Hh), cfg)
    ev = pd.DataFrame(ev_rows)
    if len(ev):
        ev.insert(0, "clip", clip["id"])
        ev.insert(1, "event_type", event_type)
        Wk = int(round(cfg.get("COLLISION_WINDOW_S", 1.0) * fps))
        # was each change fixed by the other variants? (same GT player keeps
        # one ID from 1 s before the old ID's last frame to 1 s after the change)
        for other in variants:
            colname = f"kept_in_{other}"
            vals = []
            for _, r in ev.iterrows():
                pre, post = E.kept_id(seqs[other][0].get(int(r["gt_id"]), {}),
                                      int(r["last_frame_old_id"]), int(r["frame"]), Wk)
                vals.append(None if pre is None or post is None else bool(pre == post))
            ev[colname] = vals
        ev.insert(2, "event_id", [f"{clip['id']}_{r.variant}_{k:04d}" for k, r in enumerate(ev.itertuples())])
    if len(coll):
        coll.insert(0, "clip", clip["id"])
    # batch 1 report patterns (lasting breaks P1/P2/P3)
    tp = time.time()
    pats = []
    for v in variants:
        d = BP.analyse(clip["id"], v, P[v], dets_of[v], G, info)
        if d is not None and len(d):
            pats.append(BP.patterns(d))
    pat = pd.concat(pats, ignore_index=True) if pats else pd.DataFrame()
    atomic_df_csv(pat, os.path.join(out_dir, "patterns.csv"))
    atomic_df_csv(coll, os.path.join(out_dir, "collisions.csv"))
    atomic_df_csv(ev, os.path.join(out_dir, "events.csv"))
    tmp = os.path.join(out_dir, f"trackeval_raw.pkl.tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        pickle.dump(raws, fh)
    os.replace(tmp, os.path.join(out_dir, "trackeval_raw.pkl"))
    for v in variants:
        c = coll[(coll["variant"] == v) & (~coll["outcome"].isin(["no_id_before", "not_scorable"]))] if len(coll) else coll
        summ[v]["collisions"] = {"n": int(len(c)),
                                 "kept": int((c["outcome"] == "kept").sum()) if len(c) else 0,
                                 "survival": float((c["outcome"] == "kept").mean()) if len(c) else None}
        e = ev[ev["variant"] == v] if len(ev) else ev
        summ[v]["id_changes"] = int(len(e))
        summ[v]["id_change_causes"] = e["cause"].value_counts().to_dict() if len(e) else {}
        pv = pat[pat["variant"] == v] if len(pat) else pat
        summ[v]["lasting_breaks"] = int(pv["lasting"].sum()) if len(pv) else 0
    scores = {"clip": clip["id"], "recording": rec_name, "event_type": event_type, "n_frames": n, "fps": fps,
              "shot_cuts": cuts, "variants": summ, "baseline_parity_with_app": parity,
              "tracker_parity_with_app": meta_rec.get("tracker_parity"),
              "imported_from": meta_rec.get("imported_from"),
              "seconds_variants": timing, "seconds_patterns": round(time.time() - tp, 1),
              "seconds_post": round(time.time() - t0, 1)}
    atomic_write_json(os.path.join(out_dir, "scores.json"), scores)
    Pv = {v: P[v] for v in variants}
    return scores, Pv, ev, rec, cuts


def _write_tracks_raw(out_dir, v, P):
    """tracks of a raw (tracker-row) variant: [id x1 y1 x2 y2 kind team conf] per frame"""
    lines, rows = [], []
    kinds = {0: "goalkeeper", 1: "player", 2: "referee"}
    for i, p in enumerate(P):
        fr = i + 1
        for r in p:
            x1, y1, x2, y2 = (float(x) for x in r[1:5])
            lines.append(f"{fr},{int(r[0])},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{float(r[7]):.3f},-1,-1,-1\n")
            rows.append({"frame": fr, "id": int(r[0]), "x1": round(x1, 1), "y1": round(y1, 1),
                         "x2": round(x2, 1), "y2": round(y2, 1), "conf": round(float(r[7]), 3),
                         "kind": kinds.get(int(r[5]), "player")})
    atomic_write_text(os.path.join(out_dir, f"tracks_{v}.txt"), "".join(lines))
    atomic_df_csv(pd.DataFrame(rows), os.path.join(out_dir, f"tracks_{v}.csv"))


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(x) for x in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def _write_tracks(out_dir, v, frames):
    lines, rows = [], []
    for f in frames:
        fr = f["frame_idx"]
        for p in f["players"]:
            x1, y1, x2, y2 = p["bbox"]
            lines.append(f"{fr},{p['id']},{x1},{y1},{x2 - x1},{y2 - y1},{p.get('conf', 1.0)},-1,-1,-1\n")
            pp = p.get("pitch_pos") or [None, None]
            rows.append({"frame": fr, "id": p["id"], "tracker_id": p.get("track_id", p["id"]),
                         "x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": p.get("conf"),
                         "kind": p["kind"], "team": p.get("team"),
                         "pitch_x": pp[0], "pitch_y": pp[1]})
    atomic_write_text(os.path.join(out_dir, f"tracks_{v}.txt"), "".join(lines))
    atomic_df_csv(pd.DataFrame(rows), os.path.join(out_dir, f"tracks_{v}.csv"))


def result_parity(app_frames, rep_frames):
    n_app = n_same = ids = teams = pitch = 0
    diffs = []
    for i, (a, r) in enumerate(zip(app_frames, rep_frames)):
        A, Rr = a["players"], r["players"]
        n_app += len(A)
        if len(A) != len(Rr):
            diffs.append((i, "count", len(A), len(Rr)))
            continue
        for x, y in zip(A, Rr):
            same_box = x["bbox"] == y["bbox"] and x["kind"] == y["kind"]
            i_ok = same_box and x["id"] == y["id"]
            t_ok = x.get("team") == y.get("team")
            p_ok = x.get("pitch_pos") == y.get("pitch_pos")
            ids += i_ok
            teams += t_ok
            pitch += p_ok
            if i_ok and t_ok and p_ok:
                n_same += 1
            elif len(diffs) < 30:
                diffs.append((i, x["id"], y["id"], x.get("team"), y.get("team"),
                              x.get("pitch_pos"), y.get("pitch_pos")))
    return {"entries_app": n_app, "entries_identical": n_same, "ids_equal": ids,
            "teams_equal": teams, "pitch_equal": pitch, "first_diffs": diffs}