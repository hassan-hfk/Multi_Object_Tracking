"""
bench_post.py: the CPU pass for one clip (needs only recording.npz).

For every variant: replay the tracker, rebuild the app's frames, run the
hindsight pass when the variant has one, run the app's finalize, then score
it and write the clip's result files.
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
from bench_common import (ROLE_CODE, VARIANTS, atomic_df_csv, atomic_write_json,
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


def post_clip(cfg, clip, out_dir, variants=None):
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
    gtd, gtf_rows = [], []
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

    variants = variants or cfg.get("VARIANTS_RUN") or list(VARIANTS)
    results, fixes, stats = {}, {}, {}
    for v in variants:
        spec = VARIANTS[v]
        src = "gt" if spec["boxes"] == "gt" else ("pc" if spec["tracker"] == "none" else "ag")
        D, F = det[src], feat[src]
        tracked = R.replay_tracker(spec["tracker"], yaml_path, D, F, rec["gmc"], (Hh, W), cuts)

        def index_of(fi, bbox, didx, D=D):
            j = index.get(box_key(fi, bbox))
            if j is None and didx is not None and 0 <= didx < len(D[fi]):
                j = index.get(box_key(fi, D[fi][int(didx)][:4]))
            return j

        def lookup(fi, bbox, didx):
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
        fixes[v] = st
        _write_tracks(out_dir, v, res["frames"])
        atomic_write_json(os.path.join(out_dir, f"fixes_{v}.json"), _jsonable(st))
    # parity of the replayed baseline with the app's own result
    parity = None
    if "baseline" in results and os.path.exists(os.path.join(out_dir, "app_result.json.gz")):
        with gzip.open(os.path.join(out_dir, "app_result.json.gz"), "rt") as fh:
            app = json.load(fh)
        parity = result_parity(app["frames"], results["baseline"])
        log(f"  [post] {clip['id']}: replayed baseline vs app result: "
            f"{parity['entries_identical']}/{parity['entries_app']} entries identical "
            f"(ids {parity['ids_equal']}, teams {parity['teams_equal']}, pitch {parity['pitch_equal']})")

    # ── scoring ──────────────────────────────────────────────────────────────
    G = E.gt_frames(gt, n)
    info = E.gt_track_info(gt, gmeta)
    event_type = gmeta["event"]
    P, seqs, raws, summ = {}, {}, {}, {}
    for v, frames in results.items():
        p = E.remove_distractors(G, E.preds_from_frames(frames))
        P[v] = p
        seqs[v] = E.match_sequences(G, p)
        raws[v] = E.score_tracks(G, p)
        summ[v] = {c: E.summarize_raw(r) for c, r in raws[v].items()}
        summ[v]["all"]["n_pred_ids"] = int(len({int(x) for f in p for x in f[:, 0]}))
    summ["_gt"] = {"n_gt_ids": int(len(info)),
                   "n_gt_person_ids": int(sum(1 for i in info.values() if i["role"] in ("player", "goalkeeper", "referee")))}
    coll = pd.DataFrame(E.collisions(G, seqs, info, fps, cfg, event_type))
    ev_rows = []
    raw_for = {v: (det["pc"] if VARIANTS[v]["tracker"] == "none" else det["ag"])
               if VARIANTS[v]["boxes"] == "det" else None for v in results}
    for v in results:
        seq, owner = seqs[v]
        ev_rows += E.id_events(v, G, P[v], seq, owner, info, raw_for[v], cuts, rec["H"],
                               rec["fresh"], (W, Hh), cfg)
    ev = pd.DataFrame(ev_rows)
    if len(ev):
        ev.insert(0, "clip", clip["id"])
        ev.insert(1, "event_type", event_type)
        Wk = int(round(cfg.get("COLLISION_WINDOW_S", 1.0) * fps))
        # was each change fixed by the other variants? (same GT player keeps
        # one ID from 1 s before the old ID's last frame to 1 s after the change)
        for other in results:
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
    atomic_df_csv(coll, os.path.join(out_dir, "collisions.csv"))
    atomic_df_csv(ev, os.path.join(out_dir, "events.csv"))
    tmp = os.path.join(out_dir, f"trackeval_raw.pkl.tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        pickle.dump(raws, fh)
    os.replace(tmp, os.path.join(out_dir, "trackeval_raw.pkl"))
    # collision survival per variant for scores.json
    for v in results:
        c = coll[(coll["variant"] == v) & (~coll["outcome"].isin(["no_id_before", "not_scorable"]))] if len(coll) else coll
        summ[v]["collisions"] = {"n": int(len(c)),
                                 "kept": int((c["outcome"] == "kept").sum()) if len(c) else 0,
                                 "survival": float((c["outcome"] == "kept").mean()) if len(c) else None}
        e = ev[ev["variant"] == v] if len(ev) else ev
        summ[v]["id_changes"] = int(len(e))
        summ[v]["id_change_causes"] = e["cause"].value_counts().to_dict() if len(e) else {}
    scores = {"clip": clip["id"], "event_type": event_type, "n_frames": n, "fps": fps,
              "shot_cuts": cuts, "variants": summ, "baseline_parity_with_app": parity,
              "tracker_parity_with_app": meta_rec.get("tracker_parity"),
              "seconds_post": round(time.time() - t0, 1)}
    atomic_write_json(os.path.join(out_dir, "scores.json"), scores)
    return scores, results, P, seqs, ev, rec, cuts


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