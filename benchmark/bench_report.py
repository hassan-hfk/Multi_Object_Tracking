"""
bench_report.py: results/summary/ from every finished clip.

    scores_overall.csv      one row per variant x class (TrackEval combined over clips
                            the way TrackEval combines sequences) + collision survival
    scores_per_clip.csv     one row per clip x variant x class
    collisions_summary.csv  survival rates by category x variant
    events_all.csv          every ID-change event, all clips
    report.md               headline table, worst clips, cause counts
"""
import json
import os
import pickle

import numpy as np
import pandas as pd

import bench_eval as E
from bench_common import VARIANTS, atomic_df_csv, atomic_write_text, event_group

HEAD = ["baseline", "fix_v1", "fix_v2", "fix_v2_A", "gtboxes_baseline", "gtboxes_fix_v1", "gtboxes_fix_v2"]


def _order(vs):
    return [v for v in HEAD if v in vs] + sorted(v for v in vs if v not in HEAD)


def _rate(df):
    df = df[~df["outcome"].isin(["no_id_before", "not_scorable"])]
    n = len(df)
    c = df["outcome"].value_counts()
    return {"n": n, "kept": int(c.get("kept", 0)), "swapped": int(c.get("swapped", 0)),
            "switched": int(c.get("switched", 0)), "lost": int(c.get("lost", 0)),
            "survival": round(c.get("kept", 0) / n, 4) if n else None,
            "clean_rate": round(float(df["clean"].mean()), 4) if n else None}


def build(cfg, results_dirs=None, out_dir=None, title=None):
    """results_dirs: several batches' results folders to combine (default: this
    run's RESULTS); out_dir: where summary files go (default RESULTS/summary)."""
    R = cfg["RESULTS"]
    dirs = results_dirs or [R]
    clips = []
    for rd in dirs:
        cl = json.load(open(os.path.join(rd, "clip_list.json")))
        for c in cl["clips"]:
            clips.append(dict(c, _dir=os.path.join(rd, "clips", c["id"]), _batch=cl.get("batch", 1)))
    raws, per_clip, colls, evs, parity, timing = {}, [], [], [], [], []
    for c in clips:
        d = c["_dir"]
        if not os.path.exists(os.path.join(d, "done.json")):
            continue
        sc = json.load(open(os.path.join(d, "scores.json")))
        raws[c["id"]] = pickle.load(open(os.path.join(d, "trackeval_raw.pkl"), "rb"))
        for v, s in sc["variants"].items():
            if v.startswith("_"):
                continue
            for cl in ("all", "player", "goalkeeper", "referee"):
                row = {"clip": c["id"], "batch": c["_batch"], "event_type": sc["event_type"],
                       "event_group": event_group(sc["event_type"]), "variant": v, "class": cl}
                row.update({k: (round(x, 3) if isinstance(x, float) else x) for k, x in s[cl].items()})
                if cl == "all":
                    row["collision_n"] = s["collisions"]["n"]
                    row["collision_survival"] = s["collisions"]["survival"]
                    row["id_changes"] = s["id_changes"]
                per_clip.append(row)
        for name, lst in (("collisions.csv", colls), ("events.csv", evs)):
            p = os.path.join(d, name)
            if os.path.exists(p) and os.path.getsize(p) > 5:
                try:
                    lst.append(pd.read_csv(p))
                except pd.errors.EmptyDataError:
                    pass
        bp, tp = sc.get("baseline_parity_with_app") or {}, sc.get("tracker_parity_with_app") or {}
        rm = json.load(open(os.path.join(d, "record_meta.json")))
        parity.append({"clip": c["id"], "tracker_rows_identical": tp.get("rows_equal"),
                       "tracker_rows": tp.get("rows_app"),
                       "entries_identical": bp.get("entries_identical"), "entries": bp.get("entries_app"),
                       "ids_equal": bp.get("ids_equal"), "teams_equal": bp.get("teams_equal"),
                       "pitch_equal": bp.get("pitch_equal")})
        dn = json.load(open(os.path.join(d, "done.json")))
        timing.append({"clip": c["id"], "frames": rm["n_frames"], "app_s": rm["seconds_app"],
                       "record_s": rm["seconds_total"], "post_s": dn.get("seconds_post"),
                       "render_s": dn.get("seconds_render"), "gpu": rm.get("gpu")})
    S = out_dir or os.path.join(R, "summary")
    os.makedirs(S, exist_ok=True)
    if not raws:
        atomic_write_text(os.path.join(S, "report.md"), "# No finished clips yet\n")
        return None
    pc = pd.DataFrame(per_clip)
    coll = pd.concat(colls, ignore_index=True) if colls else pd.DataFrame()
    ev = pd.concat(evs, ignore_index=True) if evs else pd.DataFrame()
    variants = _order({v for r in raws.values() for v in r})
    overall = []
    for v in variants:
        have = {c: r[v] for c, r in raws.items() if v in r}
        for cl in ("all", "player", "goalkeeper", "referee"):
            comb = E.combine_raw({c: r[cl] for c, r in have.items()})
            row = {"variant": v, "class": cl, "n_clips": len(have)}
            row.update({k: (round(x, 3) if isinstance(x, float) else x) for k, x in E.summarize_raw(comb).items()})
            if cl == "all":
                if len(coll):
                    cr = _rate(coll[coll["variant"] == v])
                    row.update({"collision_n": cr["n"], "collision_survival": cr["survival"],
                                "collision_clean": cr["clean_rate"], "collision_swapped": cr["swapped"]})
                    for cat in ("same_team", "other_team", "with_referee"):
                        row[f"survival_{cat}"] = _rate(coll[(coll["variant"] == v) & (coll["category"] == cat)])["survival"]
                row["id_changes"] = int((ev["variant"] == v).sum()) if len(ev) else 0
                row["id_swaps"] = int(((ev["variant"] == v) & (ev["kind"] == "swap")).sum()) if len(ev) else 0
            overall.append(row)
    ov = pd.DataFrame(overall)
    atomic_df_csv(ov, os.path.join(S, "scores_overall.csv"))
    atomic_df_csv(pc, os.path.join(S, "scores_per_clip.csv"))
    atomic_df_csv(ev, os.path.join(S, "events_all.csv"))
    # collisions by category
    cs = []
    if len(coll):
        coll = coll.copy()
        coll["event_group"] = coll["event_type"].map(event_group)
        coll["iou_bin"] = pd.cut(coll["max_iou"], [0, 0.2, 0.4, 0.6, 1.01],
                                 labels=["<0.2", "0.2-0.4", "0.4-0.6", ">=0.6"]).astype(str)
        for v in variants:
            sub = coll[coll["variant"] == v]
            cs.append({"variant": v, "dimension": "all", "value": "all", **_rate(sub)})
            for dim in ("category", "involves_gk", "role", "event_group", "iou_bin"):
                for val, g in sub.groupby(dim):
                    cs.append({"variant": v, "dimension": dim, "value": val, **_rate(g)})
        atomic_df_csv(coll, os.path.join(S, "collisions_all.csv"))
    csum = pd.DataFrame(cs)
    atomic_df_csv(csum, os.path.join(S, "collisions_summary.csv"))
    par = pd.DataFrame(parity)
    tim = pd.DataFrame(timing)
    atomic_df_csv(par, os.path.join(S, "parity_with_app.csv"))
    atomic_df_csv(tim, os.path.join(S, "timing.csv"))
    atomic_write_text(os.path.join(S, "report.md"), _report(cfg, ov, pc, csum, ev, par, tim, len(raws), len(clips),
                                                            title, sorted({c["_batch"] for c in clips})))
    return ov


def _md(df):
    if df is None or not len(df):
        return "_none_\n"
    cols = list(df.columns)
    out = "| " + " | ".join(map(str, cols)) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        out += "| " + " | ".join("" if (isinstance(x, float) and np.isnan(x)) else
                                 (f"{x:.3f}" if isinstance(x, float) else str(x)) for x in r) + " |\n"
    return out


def _report(cfg, ov, pc, csum, ev, par, tim, n_done, n_all, title=None, batches=(1,)):
    s = f"# {title or 'SoccerNet-Tracking collision benchmark'}\n\n{n_done} of {n_all} clips finished " \
        f"({cfg.get('SPLIT', 'train')} split, seed {cfg.get('SEED')}, " \
        f"batch{'es' if len(batches) > 1 else ''} {', '.join(map(str, batches))}).\n\n"
    s += "## Headline (all people, combined over clips)\n\n"
    cols = ["variant", "HOTA", "AssA", "DetA", "IDF1", "IDSW", "Frag", "MOTA", "collision_survival",
            "survival_same_team", "survival_other_team", "survival_with_referee", "id_changes", "id_swaps"]
    a = ov[ov["class"] == "all"]
    s += _md(a[[c for c in cols if c in a.columns]])
    s += "\nHOTA/AssA/DetA/IDF1/MOTA in %. Collision survival = share of GT players in a contact " \
         "(GT boxes overlap) who keep one predicted ID from 1 s before to 1 s after it. " \
         "Outcomes: `kept`, `swapped` (took the other player's ID), `switched` (another ID), `lost` " \
         "(no ID after although visible); left out of the rate: `no_id_before` (not tracked before " \
         "the contact) and `not_scorable` (clip start/end or player out of view within 1 s). " \
         "`gtboxes_*` = the same ID logic fed the GT boxes (association only).\n\n"
    s += "## Per class (combined)\n\n"
    b = ov[ov["class"] != "all"][["variant", "class", "HOTA", "AssA", "IDF1", "IDSW"]]
    s += _md(b)
    if len(csum):
        s += "\n## Collision survival by category\n\n"
        t = csum[csum["dimension"].isin(["category", "event_group"])].pivot_table(
            index=["dimension", "value"], columns="variant", values="survival")
        t = t[[v for v in _order(t.columns)]].reset_index()
        s += _md(t)
    if len(pc):
        s += "\n## Worst clips for fix_v2 (lowest IDF1)\n\n"
        w = pc[(pc["variant"] == "fix_v2") & (pc["class"] == "all")].sort_values("IDF1").head(8)
        base = pc[(pc["variant"] == "baseline") & (pc["class"] == "all")].set_index("clip")
        w = w[["clip", "event_type", "HOTA", "IDF1", "IDSW", "collision_survival", "id_changes"]].copy()
        w["baseline_IDF1"] = [base["IDF1"].get(c) for c in w["clip"]]
        s += _md(w)
    if len(ev):
        s += "\n## ID-change causes (count per variant)\n\n"
        t = ev.pivot_table(index="cause", columns="variant", values="frame", aggfunc="count", fill_value=0)
        t = t[[v for v in _order(t.columns)]].reset_index()
        s += _md(t)
        s += "\n## ID-change kinds\n\n"
        t = ev.pivot_table(index="kind", columns="variant", values="frame", aggfunc="count", fill_value=0)
        t = t[[v for v in _order(t.columns)]].reset_index()
        s += _md(t)
        s += "\n`swap` = the two players exchanged IDs; `id_taken` = the new ID was on another player " \
             "just before; `id_switch` = the old ID lived on elsewhere; `new_id` = a fresh ID after the old " \
             "one ended (fragmentation).\n\nFrame numbers in `events.csv`, `collisions.csv` and the picture " \
             "strips are 0-based (frame 0 = the clip's first image, `000001.jpg`); `tracks_*.txt` use MOT's 1-based numbering.\n"
        b = ev[ev["variant"] == "baseline"]
        if len(b) and "kept_in_fix_v2" in b.columns:
            s += "\n## Baseline ID changes fixed by the variants\n\n"
            rows = []
            for v in _order([c[len("kept_in_"):] for c in b.columns if c.startswith("kept_in_")]):
                col = b[f"kept_in_{v}"]
                rows.append({"variant": v, "baseline_events": len(b),
                             "kept_one_id": int((col == True).sum()),  # noqa: E712
                             "share": round(float((col == True).mean()), 3)})  # noqa: E712
            s += _md(pd.DataFrame(rows))
    s += "\n## Replay parity with the app\n\n"
    s += "The variants are replayed on CPU from the GPU recording. The replayed baseline is checked " \
         "against the app's own result for every clip (tracker rows, then final entries: id, box, team, pitch position).\n\n"
    s += _md(par)
    s += "\n## Timing\n\n" + _md(tim)
    return s