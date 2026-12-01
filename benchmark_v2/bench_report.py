"""
bench_report.py: results/summary/ from every finished (recording, clip).

    report.md                   start here: headline, batch 1 comparison, reference check, patterns
    comparison_vs_batch1.csv    method x detector setting (HOTA / IDF1) next to the batch 1 numbers
    reference_check.csv         replayed old-detector variants vs the batch 1 reference numbers
    scores_overall.csv          one row per variant x class (TrackEval combined over clips)
    scores_per_clip.csv         one row per clip x variant x class
    lasting_breaks_by_pattern.csv  the batch 1 report's P1/P2/P3 table, per variant
    patterns_all.csv            every ID change with its pattern (batch 1 analysis logic)
    collisions_summary.csv / collisions_all.csv / events_all.csv
    parity_with_app.csv / timing.csv
"""
import json
import os
import pickle

import numpy as np
import pandas as pd

import bench_eval as E
from bench_common import (METHOD_LABEL, METHODS, RECORDINGS, REFERENCE, SETTINGS, GT_METHODS,
                          atomic_df_csv, atomic_write_text, event_group, variant_name)

SET_ORDER = ["new25", "new15", "old", "gtboxes"]
CLASSES = ("all", "player", "goalkeeper", "referee")


def _order(vs):
    head = [variant_name(s if s != "gtboxes" else "gt", m) for s in SET_ORDER for m in METHODS]
    return [v for v in head if v in vs] + sorted(v for v in vs if v not in head)


def _rate(df):
    df = df[~df["outcome"].isin(["no_id_before", "not_scorable"])]
    n = len(df)
    c = df["outcome"].value_counts()
    return {"n": n, "kept": int(c.get("kept", 0)), "swapped": int(c.get("swapped", 0)),
            "switched": int(c.get("switched", 0)), "lost": int(c.get("lost", 0)),
            "survival": round(c.get("kept", 0) / n, 4) if n else None,
            "clean_rate": round(float(df["clean"].mean()), 4) if n else None}


def _split(v):
    s, _, m = v.partition("_")
    return s, m


def _read_csv(p):
    if os.path.exists(p) and os.path.getsize(p) > 5:
        try:
            return pd.read_csv(p, low_memory=False)
        except pd.errors.EmptyDataError:
            return None
    return None


def build(cfg, out_dir=None):
    R = cfg["RESULTS"]
    cl = json.load(open(os.path.join(R, "clip_list.json")))
    clips = cl["clips"]
    raws, per_clip, colls, evs, pats, parity, timing = {}, [], [], [], [], [], []
    imported = {}
    for c in clips:
        for rec in RECORDINGS:
            d = os.path.join(R, "clips", rec, c["id"])
            if not os.path.exists(os.path.join(d, "done.json")):
                continue
            sc = json.load(open(os.path.join(d, "scores.json")))
            rw = pickle.load(open(os.path.join(d, "trackeval_raw.pkl"), "rb"))
            raws.setdefault(c["id"], {}).update(rw)
            for v, s in sc["variants"].items():
                if v.startswith("_"):
                    continue
                for k in CLASSES:
                    row = {"clip": c["id"], "recording": rec, "event_type": sc["event_type"],
                           "event_group": event_group(sc["event_type"]), "variant": v, "class": k}
                    row.update({kk: (round(x, 3) if isinstance(x, float) else x) for kk, x in s[k].items()})
                    if k == "all":
                        row["collision_n"] = s["collisions"]["n"]
                        row["collision_survival"] = s["collisions"]["survival"]
                        row["id_changes"] = s["id_changes"]
                        row["lasting_breaks"] = s.get("lasting_breaks")
                    per_clip.append(row)
            for name, lst in (("collisions.csv", colls), ("events.csv", evs), ("patterns.csv", pats)):
                x = _read_csv(os.path.join(d, name))
                if x is not None:
                    lst.append(x)
            bp, tp = sc.get("baseline_parity_with_app") or {}, sc.get("tracker_parity_with_app") or {}
            rm = json.load(open(os.path.join(d, "record_meta.json")))
            if rec == "old":
                imported[c["id"]] = bool(sc.get("imported_from") or rm.get("imported_from"))
            parity.append({"clip": c["id"], "recording": rec, "variant": bp.get("variant"),
                           "tracker_rows_identical": tp.get("rows_equal"), "tracker_rows": tp.get("rows_app"),
                           "entries_identical": bp.get("entries_identical"), "entries": bp.get("entries_app"),
                           "ids_equal": bp.get("ids_equal"), "teams_equal": bp.get("teams_equal"),
                           "pitch_equal": bp.get("pitch_equal"),
                           "imported_from_batch1": bool(rm.get("imported_from"))})
            dn = json.load(open(os.path.join(d, "done.json")))
            timing.append({"clip": c["id"], "recording": rec, "frames": rm["n_frames"],
                           "app_s": rm.get("seconds_app"), "record_s": rm.get("seconds_total"),
                           "post_s": dn.get("seconds_post"), "render_s": dn.get("seconds_render"),
                           "gpu": rm.get("gpu"), "imported": bool(rm.get("imported_from"))})
    S = out_dir or os.path.join(R, "summary")
    os.makedirs(S, exist_ok=True)
    if not raws:
        atomic_write_text(os.path.join(S, "report.md"), "# No finished clips yet\n")
        return None
    pc = pd.DataFrame(per_clip)
    coll = pd.concat(colls, ignore_index=True) if colls else pd.DataFrame()
    ev = pd.concat(evs, ignore_index=True) if evs else pd.DataFrame()
    pat = pd.concat(pats, ignore_index=True) if pats else pd.DataFrame()
    variants = _order({v for r in raws.values() for v in r})
    n_all = len(clips)
    overall = []
    for v in variants:
        have = {c: r[v] for c, r in raws.items() if v in r}
        for k in CLASSES:
            comb = E.combine_raw({c: r[k] for c, r in have.items()})
            row = {"variant": v, "class": k, "n_clips": len(have)}
            row.update({kk: (round(x, 3) if isinstance(x, float) else x) for kk, x in E.summarize_raw(comb).items()})
            if k == "all":
                if len(coll):
                    cr = _rate(coll[coll["variant"] == v])
                    row.update({"collision_n": cr["n"], "collision_survival": cr["survival"],
                                "collision_clean": cr["clean_rate"], "collision_swapped": cr["swapped"]})
                    for cat in ("same_team", "other_team", "with_referee"):
                        row[f"survival_{cat}"] = _rate(coll[(coll["variant"] == v) & (coll["category"] == cat)])["survival"]
                row["id_changes"] = int((ev["variant"] == v).sum()) if len(ev) else 0
                row["id_swaps"] = int(((ev["variant"] == v) & (ev["kind"] == "swap")).sum()) if len(ev) else 0
                row["lasting_breaks"] = int(pat.loc[pat["variant"] == v, "lasting"].sum()) if len(pat) else 0
                row["pred_ids"] = int(pc.loc[(pc["variant"] == v) & (pc["class"] == "all"), "n_pred_ids"].sum()) \
                    if "n_pred_ids" in pc.columns else None
            overall.append(row)
    ov = pd.DataFrame(overall)
    a = ov[ov["class"] == "all"].set_index("variant")

    # comparison with batch 1 (method x setting)
    comp = []
    for m in METHODS:
        r = {"method": METHOD_LABEL[m]}
        ref = REFERENCE.get(f"old_{m}")
        r["batch1_HOTA"] = ref["HOTA"] if ref else None
        r["batch1_IDF1"] = ref["IDF1"] if ref else None
        for s in ("old", "new25", "new15", "gt"):
            v = variant_name(s, m)
            lab = "gtboxes" if s == "gt" else s
            r[f"{lab}_HOTA"] = round(a.loc[v, "HOTA"], 2) if v in a.index else None
            r[f"{lab}_IDF1"] = round(a.loc[v, "IDF1"], 2) if v in a.index else None
        if r.get("new25_HOTA") is not None and r["batch1_HOTA"] is not None:
            r["new25_minus_batch1_HOTA"] = round(r["new25_HOTA"] - r["batch1_HOTA"], 2)
        comp.append(r)
    comp = pd.DataFrame(comp)

    # reference check (old detector replays must give batch 1's numbers)
    n_imp = sum(imported.values())
    chk = []
    for v, ref in REFERENCE.items():
        if v not in a.index:
            chk.append({"variant": v, "ref_HOTA": ref["HOTA"], "ref_IDF1": ref["IDF1"], "status": "not run"})
            continue
        nc = int(a.loc[v, "n_clips"])
        hh, ii = float(a.loc[v, "HOTA"]), float(a.loc[v, "IDF1"])
        dp = max(len(str(ref["HOTA"]).split(".")[-1]), len(str(ref["IDF1"]).split(".")[-1]))
        tol = 0.05 if dp <= 1 else 0.006
        ok = abs(hh - ref["HOTA"]) <= tol and abs(ii - ref["IDF1"]) <= tol
        status = ("MATCH" if ok else "DIFFERS") if nc == 20 else f"partial ({nc}/20 clips)"
        chk.append({"variant": v, "ref_HOTA": ref["HOTA"], "HOTA": round(hh, 2), "ref_IDF1": ref["IDF1"],
                    "IDF1": round(ii, 2), "dHOTA": round(hh - ref["HOTA"], 2), "dIDF1": round(ii - ref["IDF1"], 2),
                    "n_clips": nc, "status": status, "source": ref["src"]})
    chk = pd.DataFrame(chk)

    # lasting breaks by pattern
    lp = pd.DataFrame()
    if len(pat):
        L = pat[pat["lasting"].astype(bool)]
        if len(L):
            lp = L.pivot_table(index="pattern", columns="variant", values="frame", aggfunc="count", fill_value=0)
            lp = lp[[v for v in _order(lp.columns)]]
            lp.loc["total lasting breaks"] = lp.sum()
            lp = lp.reset_index()

    atomic_df_csv(ov, os.path.join(S, "scores_overall.csv"))
    atomic_df_csv(pc, os.path.join(S, "scores_per_clip.csv"))
    atomic_df_csv(comp, os.path.join(S, "comparison_vs_batch1.csv"))
    atomic_df_csv(chk, os.path.join(S, "reference_check.csv"))
    atomic_df_csv(ev, os.path.join(S, "events_all.csv"))
    atomic_df_csv(pat, os.path.join(S, "patterns_all.csv"))
    atomic_df_csv(lp, os.path.join(S, "lasting_breaks_by_pattern.csv"))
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
    n_done = {rec: int(sum(1 for t in timing if t["recording"] == rec)) for rec in RECORDINGS}
    atomic_write_text(os.path.join(S, "report.md"),
                      _report(cfg, ov, pc, comp, chk, lp, csum, ev, par, tim, n_done, n_all, n_imp))
    return {"overall": ov, "comparison": comp, "reference_check": chk, "lasting": lp}


INT_COLS = ("pred_ids", "id_changes", "lasting_breaks", "id_swaps", "IDSW", "Frag", "n_clips", "collision_n",
            "n", "kept", "swapped", "switched", "lost", "tracker_rows_identical", "tracker_rows",
            "entries_identical", "entries", "ids_equal", "teams_equal", "pitch_equal", "frames")


def _fmt(x, col=""):
    if x is None or x is pd.NA or (isinstance(x, float) and np.isnan(x)):
        return ""
    if isinstance(x, (float, np.floating)):
        if col in INT_COLS:
            return str(int(round(x)))
        if any(k in str(col) for k in ("survival", "clean", "share", "rate")):
            return f"{x:.3f}"
        return f"{x:.2f}"
    return str(x)


def _md(df, index=False):
    if df is None or not len(df):
        return "_none_\n"
    if index:
        df = df.reset_index()
    cols = list(df.columns)
    out = "| " + " | ".join(map(str, cols)) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        out += "| " + " | ".join(_fmt(x, c) for x, c in zip(r, cols)) + " |\n"
    return out


def _report(cfg, ov, pc, comp, chk, lp, csum, ev, par, tim, n_done, n_all, n_imp):
    s = "# Tracking benchmark v2: new detector + PRTreID tracker + global linker\n\n"
    s += (f"SoccerNet-Tracking 2023 train, batch 1 = the 20 clips held out from the detector fine-tune "
          f"(seed {cfg.get('SEED')}). Finished: new detector {n_done.get('new', 0)}/{n_all} clips, "
          f"old detector {n_done.get('old', 0)}/{n_all} clips "
          f"({n_imp} old recordings taken from the attached batch 1 outputs, the rest recorded in this run).\n\n")
    if min(n_done.values() or [0]) < n_all:
        s += "**Not every clip is finished: combined numbers below cover only the finished clips (`n_clips`).**\n\n"
    s += "## 1. Comparison with batch 1 (all people, HOTA / IDF1 in %)\n\n"
    s += _md(comp)
    s += ("\n`batch1_*` = the numbers in the batch 1 report. `old_*` = this run's replay of the old "
          "detector (must equal batch 1, see section 2). `new25_*` = fine-tuned detector at conf 0.25 "
          "(recommended), `new15_*` = the same at the app's current 0.15. `gtboxes_*` = SoccerNet GT boxes "
          "fed to the same ID logic (association ceiling, detector-free).\n\n")
    s += "## 2. Reproduction check (old detector vs the batch 1 numbers)\n\n"
    s += _md(chk)
    s += ("\nMATCH = within rounding of the published number. With the batch 1 recordings attached the "
          "replays are deterministic, so every row should be MATCH. Re-recorded clips (no batch 1 "
          "recording attached) can differ slightly because the GPU run is not bit-identical.\n\n")
    s += "## 3. All variants (all people, combined over clips)\n\n"
    cols = ["variant", "n_clips", "HOTA", "DetA", "AssA", "IDF1", "IDSW", "Frag", "MOTA", "pred_ids",
            "collision_survival", "survival_same_team", "survival_other_team", "survival_with_referee",
            "id_changes", "lasting_breaks", "id_swaps"]
    a = ov[ov["class"] == "all"]
    s += _md(a[[c for c in cols if c in a.columns]])
    s += ("\nCollision survival = share of GT players in a contact (GT boxes overlap, IoU >= "
          f"{cfg.get('COLLISION_MIN_IOU', 0.1)}) who keep one predicted ID from 1 s before to 1 s after it "
          "(batch 1 definition). `lasting_breaks` = ID changes where the new ID holds >= 1 s and is not a "
          "flicker (batch 1 report definition).\n\n")
    s += "## 4. Lasting ID breaks by pattern (batch 1 report table)\n\n"
    s += _md(lp)
    s += ("\nP1 = player left the picture and came back with a new ID; P2 = contact where the detector "
          "missed, merged or added a box; P3 = contact with clean boxes where the tracker picked the "
          "wrong person. Same classification code as the batch 1 analysis.\n\n")
    s += "## 5. Per class (combined)\n\n"
    b = ov[ov["class"] != "all"][["variant", "class", "HOTA", "DetA", "AssA", "IDF1", "IDSW"]]
    s += _md(b)
    if len(pc):
        s += "\n## 6. HOTA per clip\n\n"
        keyv = [v for v in ("old_baseline", "old_fix_v2", "old_prt_link", "new25_baseline", "new25_fix_v2",
                            "new25_prt", "new25_prt_link", "new25_prt_link2", "new15_prt_link")
                if v in set(pc["variant"])]
        t = pc[(pc["class"] == "all") & pc["variant"].isin(keyv)].pivot_table(
            index=["clip", "event_type"], columns="variant", values="HOTA")
        s += _md(t[[v for v in keyv if v in t.columns]].round(2), index=True)
    if len(csum):
        s += "\n## 7. Collision survival by category\n\n"
        t = csum[csum["dimension"].isin(["category", "event_group"])].pivot_table(
            index=["dimension", "value"], columns="variant", values="survival")
        t = t[[v for v in _order(t.columns)]].reset_index()
        s += _md(t)
    if len(ev):
        s += "\n## 8. ID-change causes (count per variant)\n\n"
        t = ev.pivot_table(index="cause", columns="variant", values="frame", aggfunc="count", fill_value=0)
        t = t[[v for v in _order(t.columns)]].reset_index()
        s += _md(t)
        s += "\n## ID-change kinds\n\n"
        t = ev.pivot_table(index="kind", columns="variant", values="frame", aggfunc="count", fill_value=0)
        t = t[[v for v in _order(t.columns)]].reset_index()
        s += _md(t)
        s += ("\n`swap` = the two players exchanged IDs; `id_taken` = the new ID was on another player just "
              "before; `id_switch` = the old ID lived on elsewhere; `new_id` = a fresh ID after the old one "
              "ended. Frame numbers in the CSVs and strips are 0-based; `tracks_*.txt` are 1-based (MOT).\n")
    s += "\n## 9. How the variants were run (read before comparing)\n\n"
    s += ("* **No threshold was tuned on these clips in this run.** The linker settings (cut at contact IoU 0.3, "
          "PRTreID distance < 0.3, min 1 embedding, 9 m/s, no time overlap, referee/non-referee rule) and the "
          "PRTreID tracker setting (appearance 0.25, proximity 0.2) were chosen on these same 20 clips in batch 1, "
          "with a 2-fold held-out check (tuned on 10 clips, scored on the other 10: +6.1 to +9.7 HOTA, same "
          "settings in every fold). The old-detector linker numbers are therefore slightly optimistic; the "
          "new-detector numbers were never seen during tuning, but the settings were not re-checked for it.\n"
          "* The new detector never saw these 20 clips: it was trained on the other 37 train clips only.\n"
          "* `new25` = the new detector's recording (made by the app at DET_CONF 0.15) with only "
          "detections of conf >= 0.25 kept. This equals running at 0.25 (NMS keeps a box only if no "
          "higher-scoring box suppressed it); the notebook checked this on real frames before the run.\n"
          "* baseline and fix_v2 go through the app's own frame building and finalize (as in batch 1). "
          "prt / prt_link / prt_link2 are scored on the tracker rows with conf >= 0.35, exactly as the batch 1 "
          "analysis scored them (baseline gives the same 52.0 either way).\n"
          "* Camera-cut reset in prt*: tracks are cleared at a cut, IDs keep counting. Batch 1 clips have no "
          "cut, so it changes nothing here.\n"
          "* `prt_link2` (linker v2: team rule + motion at short gaps) is **new and untested**: written for this "
          "run, never checked on real data, parameters not tuned. Treat it as a first look only.\n"
          "* GT-box variants are replayed from the old recording (PRTreID embeddings of the GT boxes, the "
          "old detector's native features for baseline / fix_v2), as in batch 1.\n")
    s += "\n## 10. Replay parity with the app\n\n"
    s += ("The replayed baseline (`old_baseline`, `new15_baseline`) is compared with the app's own run on every "
          "clip: tracker rows, then final entries (id, box, team, pitch position).\n\n")
    s += _md(par)
    s += "\n## 11. Timing\n\n" + _md(tim)
    return s