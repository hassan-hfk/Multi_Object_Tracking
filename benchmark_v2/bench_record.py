"""
bench_record.py: the GPU pass for one clip.

Runs the app's pipeline.process_video() exactly as main.py does (TRACK_FIX
"none", pose off) on the clip, and records on the side everything the tracking
logic needs, so every variant can later be replayed on CPU:

  per analysis frame
    H, fresh            pitch homography (pitch_homo.get_homography)
    gmc                 BoT-SORT camera-motion warp (GMC.apply)
    det_pc / feat_pc    detector boxes after the app's per-class NMS + native ReID features
    det_ag / feat_ag    the same forward pass with class-agnostic NMS (fix A1)
    gt_feat             native detector feature at the anchor that best covers each GT box
    app_trk             the boxes the app's tracker returned (for the parity check)
    cut_dist            colour-histogram distance to the previous frame (camera cuts)
  per box (every box a variant can output, every detection, every GT box)
    box_emb             PRTreID embedding (the app's own, captured from its
                        team clustering, when the app embedded that exact box)
    box_crop_ok         team_assign._crop_for_embed gave a crop
    box_col             lab_fixes.color_desc kit-colour descriptor
  per clip
    team_model.pkl      the fitted reducer + kit centroids (ParityTeamAssigner)
    app_result.json.gz  the app's own result (direct run, used as the parity reference)

Nothing here changes a value the app computes: every hook calls the app's
function first and returns its result untouched.
"""
import gzip
import json
import os
import pickle
import sys
import time

import cv2
import numpy as np

from bench_common import (ROLE_CODE, atomic_savez, atomic_write_json, box_key,
                          iou_matrix, log, setup_app_import)
import bench_replay as R

PERSON_GT = (ROLE_CODE["player"], ROLE_CODE["goalkeeper"], ROLE_CODE["referee"])


class _State:
    def __init__(self):
        self.reset(None)

    def reset(self, gt_by_frame):
        self.in_analysis = False
        self.frames = []          # per analysis frame dict
        self.gt_by_frame = gt_by_frame
        self.team = None
        self.app_emb = {}         # box_key -> embedding the app computed
        self.app_crop = {}        # box_key -> crop ok
        self.last_X = None
        self.capture = False
        self.n_total = 0
        self.t_start = time.time()

    @property
    def cur(self):
        return self.frames[-1] if self.frames else None


S = _State()
_INSTALLED = [False]


def _called_from_analyze(depth=1, max_up=8):
    f = sys._getframe(depth + 1)
    for _ in range(max_up):
        if f is None:
            return False
        if f.f_code.co_name == "_analyze_frame":
            return True
        f = f.f_back
    return False


def install_hooks(pipeline, team_parity, team_assign, models):
    """Observation-only hooks (installed once per worker process)."""
    import torch
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from ultralytics.trackers.utils.gmc import GMC
    from ultralytics.utils import ops
    model, pitch_homo = models[0], models[1]

    # homography: opens the frame record (_analyze_frame calls it first)
    orig_h = getattr(pitch_homo, "_bench_orig_h", None) or pitch_homo.get_homography
    pitch_homo._bench_orig_h = orig_h

    def get_homography(frame):
        out = orig_h(frame)
        if _called_from_analyze():
            H, fresh, _ = out
            S.frames.append({"H": None if H is None else np.array(H, np.float64),
                             "fresh": bool(fresh), "gmc": np.eye(2, 3)})
            k = len(S.frames)
            if k % 100 == 0 and S.n_total:      # progress to the worker log (stdout is the app log)
                el = time.time() - S.t_start
                print(time.strftime("%H:%M:%S"), f"  [record] frame {k}/{S.n_total}  {k / max(el, 1e-6):.2f} fps"
                      f"  ETA {(S.n_total - k) / max(k / max(el, 1e-6), 1e-6) / 60:.1f} min",
                      file=sys.__stdout__, flush=True)
        return out
    pitch_homo.get_homography = get_homography

    # detector.track: flags the analysis pass and records the app's tracked boxes
    orig_t = getattr(model, "_bench_orig_track", None) or model.track
    model._bench_orig_track = orig_t

    def track(*args, **kwargs):
        on = _called_from_analyze()
        S.in_analysis = on
        try:
            res = orig_t(*args, **kwargs)
        finally:
            S.in_analysis = False
        if on and S.cur is not None:
            b = res[0].boxes
            if b is None or len(b) == 0:
                S.cur["app_trk"] = np.zeros((0, 7))
            else:
                xyxy = b.xyxy.detach().cpu().numpy().astype(np.float64)
                conf = b.conf.detach().cpu().numpy().astype(np.float64)
                cls = b.cls.detach().cpu().numpy().astype(np.float64)
                tid = (b.id.detach().cpu().numpy().astype(np.float64)
                       if b.id is not None else -np.ones(len(conf)))
                S.cur["app_trk"] = np.column_stack([xyxy, tid, conf, cls])
        return res
    model.track = track

    if _INSTALLED[0]:
        return
    _INSTALLED[0] = True

    # detector postprocess: per-class (app) + agnostic NMS + GT anchor features
    orig_pp = DetectionPredictor.postprocess

    def postprocess(self, preds, img, orig_imgs, **kwargs):
        res = orig_pp(self, preds, img, orig_imgs, **kwargs)
        if not S.in_analysis or S.cur is None:
            return res
        try:
            _capture_dets(self, preds, img, orig_imgs, res, kwargs, orig_pp, torch, ops)
        except Exception as e:      # never break the app run
            S.cur["capture_error"] = repr(e)
            log("  [record] detector capture failed:", repr(e))
        return res
    DetectionPredictor.postprocess = postprocess

    # GMC warp of the app's tracker
    orig_gmc = GMC.apply

    def gmc_apply(self, raw_frame, detections=None):
        H = orig_gmc(self, raw_frame, detections)
        if S.in_analysis and S.cur is not None:
            S.cur["gmc"] = np.array(H, np.float64)
        return H
    GMC.apply = gmc_apply

    # team clustering: keep the team object and the app's own embeddings
    orig_build = pipeline._build_team_assigner

    def _build_team_assigner(video_path, player_model):
        t = orig_build(video_path, player_model)
        S.team = t
        return t
    pipeline._build_team_assigner = _build_team_assigner

    orig_be = team_parity._build_embedder

    def _build_embedder():
        emb, name = orig_be()
        orig_embed = emb.embed

        def embed(crops):
            X = orig_embed(crops)
            if S.capture:
                S.last_X = X
            return X
        emb.embed = embed
        return emb, name
    team_parity._build_embedder = _build_embedder

    cls = team_parity.ParityTeamAssigner
    orig_ob = cls.observe_batch

    def observe_batch(self_, observations, frame, proc_idx=0):
        S.last_X, S.capture = None, True
        try:
            out = orig_ob(self_, observations, frame, proc_idx)
        finally:
            S.capture = False
        fi = len(S.frames) - 1
        X = S.last_X
        items = []
        for tid, kind, bbox, _px in observations:
            if kind not in ("player", "goalkeeper"):
                continue
            ok = team_assign._crop_for_embed(frame, bbox) is not None
            S.app_crop[box_key(fi, bbox)] = ok
            if ok:
                items.append(bbox)
        if X is not None and len(X) == len(items):
            for bbox, x in zip(items, X):
                S.app_emb[box_key(fi, bbox)] = np.asarray(x, np.float32)
        return out
    cls.observe_batch = observe_batch


def _capture_dets(pred, preds, img, orig_imgs, res, kwargs, orig_pp, torch, ops):
    cur = S.cur
    r0 = res[0]
    cur["det_pc"] = r0.boxes.data.detach().cpu().numpy().astype(np.float32)[:, :6]
    f = getattr(r0, "feats", None)
    cur["feat_pc"] = (np.asarray(f.detach().cpu().numpy(), np.float32)
                      if f is not None and hasattr(f, "detach") and len(f) else None)
    # same forward pass, class-agnostic NMS (what fix A1 asks the detector for)
    old = pred.args.agnostic_nms
    pred.args.agnostic_nms = True
    try:
        res_ag = orig_pp(pred, preds, img, orig_imgs, **dict(kwargs))
    finally:
        pred.args.agnostic_nms = old
    ra = res_ag[0]
    cur["det_ag"] = ra.boxes.data.detach().cpu().numpy().astype(np.float32)[:, :6]
    fa = getattr(ra, "feats", None)
    cur["feat_ag"] = (np.asarray(fa.detach().cpu().numpy(), np.float32)
                      if fa is not None and hasattr(fa, "detach") and len(fa) else None)
    # GT boxes: the detector's native feature at the anchor whose predicted box
    # covers the GT box best (so GT-box variants get the same kind of ReID cue)
    fi = len(S.frames) - 1
    gt = S.gt_by_frame.get(fi) if S.gt_by_frame else None
    feats_maps = getattr(pred, "_feats", None)
    if gt is not None and len(gt) and feats_maps is not None:
        p = preds[0] if isinstance(preds, (list, tuple)) else preds
        p = p[0]                                   # (4 + nc, N)
        nc = len(pred.model.names)
        xywh = p[:4].T.float()
        scores = p[4:4 + nc].amax(0).float()
        xyxy = torch.cat([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
        xyxy = ops.scale_boxes(img.shape[2:], xyxy.clone(), r0.orig_img.shape)
        g = torch.as_tensor(gt[:, 2:6], dtype=xyxy.dtype, device=xyxy.device)
        x1 = torch.maximum(g[:, None, 0], xyxy[None, :, 0]); y1 = torch.maximum(g[:, None, 1], xyxy[None, :, 1])
        x2 = torch.minimum(g[:, None, 2], xyxy[None, :, 2]); y2 = torch.minimum(g[:, None, 3], xyxy[None, :, 3])
        inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        ag = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
        ab = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        iou = inter / (ag[:, None] + ab[None, :] - inter + 1e-9)
        best = (iou + 1e-3 * scores[None, :]).argmax(1)
        of = pred.get_obj_feats(feats_maps, [best])[0]
        cur["gt_feat"] = np.asarray(of.detach().cpu().numpy(), np.float32)
        cur["gt_feat_iou"] = iou.gather(1, best[:, None])[:, 0].detach().cpu().numpy().astype(np.float32)


def _stack_rows(per_frame, ncol, dtype=np.float32):
    rows = []
    for i, a in enumerate(per_frame):
        if a is None or len(a) == 0:
            continue
        a = np.asarray(a).reshape(len(a), -1)
        rows.append(np.concatenate([np.full((len(a), 1), i, a.dtype if a.dtype.kind == "f" else np.float64), a], 1))
    return np.concatenate(rows).astype(dtype) if rows else np.zeros((0, ncol + 1), dtype)


def _stack_feats(per_frame, dim):
    rows = [np.asarray(a, np.float32) for a in per_frame if a is not None and len(a)]
    return np.concatenate(rows) if rows else np.zeros((0, dim), np.float32)


def record_clip(cfg, clip, out_dir, rec_name):
    """clip: dict from the clip list (id, avi, gt npy, fps, w, h, n_frames);
    rec_name: which detector ("new" / "old", cfg["DETECTORS"])."""
    t_start = time.time()
    os.makedirs(out_dir, exist_ok=True)
    pipeline, team_parity, team_assign = setup_app_import(cfg["APP_DIR"], cfg["LAB_DIR"], cfg["APP_ENV"])
    pipeline.ENABLE_POSE = False
    # the detector of this recording (the app's code is unchanged: it loads
    # whatever file these two settings point at; one detector per process)
    det_path = cfg["DETECTORS"][rec_name]["path"]
    pipeline.PLAYER_MODEL_PATH = det_path
    pipeline.PLAYER_MODEL_ONNX = det_path
    import pitch_filter
    import pnl_homography
    import lab_fixes
    models = pipeline.get_models()
    install_hooks(pipeline, team_parity, team_assign, models)

    gt = np.load(clip["gt_npy"])
    gt_person = gt[np.isin(gt[:, 6].astype(int), PERSON_GT)]
    gt_by_frame = {}
    for r in gt_person:
        gt_by_frame.setdefault(int(r[0]), []).append(r)
    gt_by_frame = {k: np.asarray(v) for k, v in gt_by_frame.items()}
    S.reset(gt_by_frame)
    S.n_total = int(clip["n_frames"])

    # ── 1. the app, exactly as main.py calls it ──────────────────────────────
    log(f"  [record] {clip['id']}: app pipeline (TRACK_FIX none, pose off)")
    t0 = time.time()
    logbuf = os.path.join(out_dir, "logs_app_pipeline.txt")
    S.t_start = time.time()
    with open(logbuf, "w", buffering=1) as fh:
        old = sys.stdout
        sys.stdout = fh
        try:
            result = pipeline.process_video(clip["avi"])
        finally:
            sys.stdout = old
    t_app = time.time() - t0
    n = len(S.frames)
    log(f"  [record] {clip['id']}: app done in {t_app:.0f}s ({n / max(t_app, 1e-6):.2f} fps), {n} frames")
    team = S.team
    if team is None or getattr(team, "_backend", None) is None:
        raise RuntimeError("team assigner was not captured")
    backend = team._backend
    if cfg.get("REQUIRE_PRTREID", True) and backend != "prtreid":
        raise RuntimeError(f"team embedder is '{backend}', not prtreid: PRTreID failed to load "
                           f"(see {logbuf}); refusing to record with a different embedder")
    assert len(result["frames"]) == n, (len(result["frames"]), n)

    H = np.full((n, 3, 3), np.nan)
    fresh = np.zeros(n, bool)
    gmc = np.zeros((n, 2, 3))
    for i, f in enumerate(S.frames):
        if f["H"] is not None:
            H[i] = f["H"]
        fresh[i] = f["fresh"]
        gmc[i] = f["gmc"]
    det_pc = [f.get("det_pc", np.zeros((0, 6), np.float32)) for f in S.frames]
    det_ag = [f.get("det_ag", np.zeros((0, 6), np.float32)) for f in S.frames]
    feat_pc = [f.get("feat_pc") for f in S.frames]
    feat_ag = [f.get("feat_ag") for f in S.frames]
    dim = next((x.shape[1] for x in feat_pc + feat_ag if x is not None and len(x)), 0)
    for i in range(n):        # every frame with boxes must have features
        for d, ff, name in ((det_pc, feat_pc, "pc"), (det_ag, feat_ag, "ag")):
            if len(d[i]) and (ff[i] is None or len(ff[i]) != len(d[i])):
                raise RuntimeError(f"frame {i}: {len(d[i])} {name} boxes but features "
                                   f"{None if ff[i] is None else len(ff[i])}")
    gt_feat = []
    for i in range(n):
        g = gt_by_frame.get(i)
        ff = S.frames[i].get("gt_feat")
        if g is not None and len(g):
            if ff is None or len(ff) != len(g):
                raise RuntimeError(f"frame {i}: GT anchor features missing")
            gt_feat.append(ff)
    app_trk = [f.get("app_trk", np.zeros((0, 7))) for f in S.frames]
    errs = [f["capture_error"] for f in S.frames if "capture_error" in f]
    if errs:
        raise RuntimeError(f"detector capture failed on {len(errs)} frames: {errs[0]}")

    # ── 2. camera cuts (lab_fixes.frame_hist, same as fix A3) ────────────────
    cap = cv2.VideoCapture(clip["avi"])
    cut_dist = np.zeros(n, np.float32)
    prev = None
    frames_cache = None
    for i in range(n):
        ok, fr = cap.read()
        if not ok:
            raise RuntimeError(f"could not re-read frame {i}")
        h = lab_fixes.frame_hist(fr)
        if prev is not None:
            cut_dist[i] = cv2.compareHist(prev, h, cv2.HISTCMP_BHATTACHARYYA)
        prev = h
    cap.release()
    cuts = [int(i) for i in np.flatnonzero(cut_dist > lab_fixes.SHOT_CUT_BHATTA)]

    # ── 3. tracker replays: parity check + the boxes each variant will output ─
    yaml_path = os.path.join(cfg["APP_DIR"], pipeline.TRACKER_CFG)
    shape = (clip["height"], clip["width"])
    outs = {}
    for mode, D, F in (("none", det_pc, feat_pc), ("A_v1", det_ag, feat_ag), ("A_v2", det_ag, feat_ag)):
        outs[mode] = R.replay_tracker(mode, yaml_path, D, F, gmc, shape, cuts)
    gt_dets, gt_feats = [], []
    gi = 0
    for i in range(n):
        g = gt_by_frame.get(i)
        if g is None or len(g) == 0:
            gt_dets.append(np.zeros((0, 6), np.float32)); gt_feats.append(None)
            continue
        cls = np.array([{ROLE_CODE["player"]: 1, ROLE_CODE["goalkeeper"]: 0,
                         ROLE_CODE["referee"]: 2}[int(c)] for c in g[:, 6]], np.float32)
        gt_dets.append(np.column_stack([g[:, 2:6], np.ones(len(g)), cls]).astype(np.float32))
        gt_feats.append(gt_feat[gi]); gi += 1
    for mode in ("none", "A_v1", "A_v2"):
        outs["gt_" + mode] = R.replay_tracker(mode, yaml_path, gt_dets, gt_feats, gmc, shape, cuts)
    parity = tracker_parity(app_trk, outs["none"])
    log(f"  [record] {clip['id']}: tracker replay vs app: {parity['rows_equal']}/{parity['rows_app']} "
        f"rows identical, max box diff {parity['max_box_diff']:.2e} px")

    # ── 4. PRTreID + kit colour for every box a variant can use ──────────────
    t1 = time.time()
    min_conf = pipeline.PERSON_MIN_CONF
    need = [dict() for _ in range(n)]       # key -> (box, want_emb)
    def add(i, box, want_emb):
        k = box_key(i, box)
        old = need[i].get(k)
        need[i][k] = (tuple(float(v) for v in box[:4]), want_emb or (old[1] if old else False))
    for i in range(n):
        for D in (det_pc[i], det_ag[i]):
            for r in D:
                add(i, r[:4], r[4] >= min_conf and int(r[5]) in (0, 1))
        for mode, O in outs.items():
            for r in O[i]:
                add(i, r[:4], r[5] >= min_conf and int(r[6]) in (0, 1))
        for r in app_trk[i]:
            add(i, r[:4], r[5] >= min_conf and int(r[6]) in (0, 1))
        g = gt_by_frame.get(i)
        if g is not None:
            for r in g:
                add(i, r[2:6], True)
    embedder = team._embedder
    keys, boxes_out, embs, crop_ok, cols, col_ok = [], [], [], [], [], []
    pend_crops, pend_idx = [], []
    batch = int(cfg.get("EMBED_BATCH", 64))

    def flush():
        if not pend_crops:
            return
        X = embedder.embed(pend_crops)
        for j, x in zip(pend_idx, X):
            embs[j] = np.asarray(x, np.float32)
        pend_crops.clear(); pend_idx.clear()

    cap = cv2.VideoCapture(clip["avi"])
    n_app_reused = 0
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"could not re-read frame {i}")
        for k, (box, want) in need[i].items():
            j = len(keys)
            keys.append(k)
            boxes_out.append((i,) + box)
            d = lab_fixes.color_desc(frame, box)
            col_ok.append(d is not None)
            cols.append(d if d is not None else np.zeros(144, np.float32))
            embs.append(None)
            if not want:
                crop_ok.append(False)
                continue
            if k in S.app_emb:
                embs[j] = S.app_emb[k]; crop_ok.append(True); n_app_reused += 1
                continue
            c = team_assign._crop_for_embed(frame, list(box))
            crop_ok.append(c is not None)
            if c is not None:
                pend_crops.append(c); pend_idx.append(j)
                if len(pend_crops) >= batch:
                    flush()
    flush()
    cap.release()
    edim = next((e.shape[0] for e in embs if e is not None), 256)
    E = np.zeros((len(keys), edim), np.float32)
    has = np.zeros(len(keys), bool)
    for j, e in enumerate(embs):
        if e is not None:
            E[j] = e; has[j] = True
    crop_ok = np.asarray(crop_ok, bool) & has
    t_emb = time.time() - t1
    log(f"  [record] {clip['id']}: {len(keys)} boxes, {int(has.sum())} embedded "
        f"({n_app_reused} reused from the app) in {t_emb:.0f}s")

    # ── 5. save ───────────────────────────────────────────────────────────────
    arrays = dict(
        H=H, fresh=fresh, gmc=gmc, cut_dist=cut_dist,
        det_pc=_stack_rows(det_pc, 6), feat_pc=_stack_feats(feat_pc, dim),
        det_ag=_stack_rows(det_ag, 6), feat_ag=_stack_feats(feat_ag, dim),
        gt_feat=_stack_feats(gt_feat, dim),
        app_trk=_stack_rows(app_trk, 7, np.float64),
        box=np.asarray(boxes_out, np.float64).reshape(-1, 5),
        box_emb=E, box_crop_ok=crop_ok,
        box_col=np.asarray(cols, np.float32).reshape(-1, 144),
        box_col_ok=np.asarray(col_ok, bool),
    )
    tm = {"reducer": _reducer_state(team._reducer), "centroids": np.asarray(team.centroids),
          "team_colors": [np.asarray(c, float) for c in (team.team_colors or [])],
          "backend": backend, "n_fit": getattr(team, "_n_fit", None)}
    tmp = os.path.join(out_dir, f"team_model.pkl.tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        pickle.dump(tm, fh)
    os.replace(tmp, os.path.join(out_dir, "team_model.pkl"))
    tmp = os.path.join(out_dir, f"app_result.json.gz.tmp{os.getpid()}")
    with gzip.open(tmp, "wt") as fh:
        json.dump(result, fh)
    os.replace(tmp, os.path.join(out_dir, "app_result.json.gz"))
    # last: recording.npz marks the GPU part as finished (the worker skips to the CPU part)
    atomic_savez(os.path.join(out_dir, "recording.npz"), **arrays)
    import torch
    import ultralytics
    meta = {"clip": clip["id"], "recording": rec_name, "detector": det_path,
            "detector_bytes": os.path.getsize(det_path), "det_conf": pipeline.DET_CONF, "n_frames": n, "fps": result["metadata"]["fps"],
            "seconds_app": round(t_app, 1), "seconds_embed": round(t_emb, 1),
            "seconds_total": round(time.time() - t_start, 1),
            "team_backend": backend, "feat_dim": int(dim), "emb_dim": int(edim),
            "n_boxes": len(keys), "n_app_embeddings_reused": n_app_reused,
            "shot_cuts": cuts, "tracker_parity": parity,
            "device": str(pipeline.DEVICE), "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")}
    atomic_write_json(os.path.join(out_dir, "record_meta.json"), meta)
    return meta


def _reducer_state(r):
    """The app's reducer wrapper keeps a reference to the umap module, which
    pickle refuses; store its class name + attributes without modules."""
    import types
    return {"cls": type(r).__name__,
            "state": {k: v for k, v in r.__dict__.items() if not isinstance(v, types.ModuleType)}}


def tracker_parity(app_trk, replay):
    """Compare the app's tracker output with the CPU replay, frame by frame."""
    n_app = sum(len(a) for a in app_trk)
    eq, maxd, frames_bad = 0, 0.0, []
    for i, (a, r) in enumerate(zip(app_trk, replay)):
        if len(a) != len(r):
            frames_bad.append(i)
            continue
        if len(a) == 0:
            continue
        same_id = np.all(a[:, 4] == r[:, 4]) and np.all(a[:, 6] == r[:, 6])
        d = float(np.abs(a[:, :4] - r[:, :4]).max())
        maxd = max(maxd, d)
        if same_id and d < 1e-3:
            eq += len(a)
        else:
            frames_bad.append(i)
    return {"rows_app": int(n_app), "rows_equal": int(eq), "max_box_diff": maxd,
            "frames_differ": frames_bad[:50], "n_frames_differ": len(frames_bad)}