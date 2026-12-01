"""
bench_replay.py: replay the app's tracking logic on a clip's recording, on CPU.

Three layers, each a faithful copy of what runs inside the app:

1. replay_tracker(): Ultralytics BoT-SORT (or the lab's RecoverBOTSORT) fed the
   recorded detector boxes + native ReID features, with the recorded GMC
   camera-motion warps. Reproduces the app's tracker output box for box.
   Tracker modes:
     "none"  the app's BOTSORT on per-class-NMS boxes
     "A_v1"  fix_v1 tracker: agnostic-NMS boxes + lost-track recovery
     "A_v2"  fix_v2 tracker: as A_v1 + tracker reset at camera cuts (ID counter kept)

2. build_frames(): pipeline._analyze_frame minus the models: conf filter,
   pitch position (pitch_homo.pixel_to_pitch, PitchJumpGate, PitchKalman,
   PitchSmoothing from the app), and ParityTeamAssigner's 15-frame team vote
   on the recorded PRTreID embeddings (classified with the fitted reducer, one
   batch per frame exactly as the app does).

3. run_variant(): optional hindsight pass (lab_fixes_v1 / lab_fixes, verbatim)
   and then the app's own pipeline._finalize_result.
"""
import contextlib
import copy
import io
from collections import Counter, deque

import numpy as np

from bench_common import KIND_OF_CLS, box_key

DUMMY_IMG = np.zeros((2, 2, 3), np.uint8)


class ReplayGMC:
    """Stands in for ultralytics GMC: returns the warp the app's tracker
    computed for this frame, and identity on the first frame after a reset
    (that is what sparseOptFlow does when it has no previous frame)."""
    method = "sparseOptFlow"

    def __init__(self, warps):
        self.warps = warps
        self.i = 0
        self.initializedFirstFrame = False

    def apply(self, raw_frame, detections=None):
        if not self.initializedFirstFrame:
            self.initializedFirstFrame = True
            return np.eye(2, 3)
        return np.array(self.warps[self.i], np.float64)

    def reset_params(self):
        self.initializedFirstFrame = False


def _tracker_class(mode):
    from ultralytics.trackers.bot_sort import BOTSORT
    if mode == "none":
        return BOTSORT
    if mode == "A_v1":
        import lab_fixes_v1 as lf
    else:
        import lab_fixes as lf
    lf._IN_ANALYSIS[0] = True          # recovery stage on (analysis pass)
    _base, rec = lf._make_recover_class()
    return rec


def make_tracker(mode, tracker_yaml, warps):
    from ultralytics.utils import YAML, IterableSimpleNamespace
    cfg = IterableSimpleNamespace(**YAML.load(tracker_yaml))
    cfg.device = "cpu"
    tr = _tracker_class(mode)(args=cfg)
    tr.gmc = ReplayGMC(warps)
    return tr


def split_frames(rows, n_frames, ncol):
    """rows with frame index in column 0 -> list of per-frame arrays (without it)."""
    out = [np.zeros((0, ncol), rows.dtype if len(rows) else np.float32)
           for _ in range(n_frames)]
    if len(rows) == 0:
        return out
    f = rows[:, 0].astype(int)
    order = np.argsort(f, kind="stable")
    rows, f = rows[order], f[order]
    bounds = np.searchsorted(f, np.arange(n_frames + 1))
    for i in range(n_frames):
        out[i] = rows[bounds[i]:bounds[i + 1], 1:]
    return out


def replay_tracker(mode, tracker_yaml, dets, feats, warps, img_shape, cuts=()):
    """dets: per-frame float32 (n, 6) [x1 y1 x2 y2 conf cls]; feats: per-frame
    float32 (n, D) or None. Returns per-frame float64 (m, 8) rows
    [x1 y1 x2 y2 id conf cls det_idx] exactly as the app's result boxes
    (id -1 for the frames where Ultralytics passes raw boxes through)."""
    from ultralytics.engine.results import Boxes
    tr = make_tracker(mode, tracker_yaml, warps)
    cut_set = set(int(c) for c in cuts) if mode == "A_v2" else set()
    outs = []
    for i, d in enumerate(dets):
        if i in cut_set:
            ids = getattr(tr, "_ids", None)
            tr.reset()
            if ids is not None:
                tr._ids = ids
        tr.gmc.i = i
        d = np.asarray(d, np.float32).reshape(-1, 6)
        det = Boxes(d, img_shape)
        f = feats[i] if feats is not None and len(d) else None
        out = tr.update(det, DUMMY_IMG, feats=f)
        if len(out) == 0:
            if any(not t.is_activated for t in tr.tracked_stracks) or len(d) == 0:
                outs.append(np.zeros((0, 8)))
            else:   # ultralytics keeps the raw detections (no ids) on this frame
                outs.append(np.concatenate(
                    [d[:, :4], -np.ones((len(d), 1)), d[:, 4:6],
                     np.arange(len(d))[:, None]], 1).astype(np.float64))
            continue
        outs.append(np.asarray(out, np.float64).reshape(-1, 8))
    # the app reads the tracker output through Results.update(), which clips
    # the boxes to the image (ops.clip_boxes); do the same, in float32 like it
    H, W = img_shape
    for o in outs:
        if len(o):
            b = o[:, :4].astype(np.float32)
            b[:, [0, 2]] = b[:, [0, 2]].clip(0, W)
            b[:, [1, 3]] = b[:, [1, 3]].clip(0, H)
            o[:, :4] = b
    return outs


# ── team clustering replica (ParityTeamAssigner.observe_batch) ───────────────
def load_reducer(saved):
    """Rebuild the app's reducer wrapper (team_assign._UmapReducer / _PcaReducer)
    from bench_record._reducer_state."""
    import team_assign
    if not (isinstance(saved, dict) and "cls" in saved):
        return saved
    cls = getattr(team_assign, saved["cls"])
    r = cls.__new__(cls)
    r.__dict__.update(saved["state"])
    if saved["cls"] == "_UmapReducer":
        import umap
        r._umap = umap
    return r


class ReplayTeam:
    """Holds the fitted reducer + centroids; per-track 15-frame vote exactly
    like ParityTeamAssigner, but on recorded embeddings."""

    def __init__(self, team_model, team_parity):
        t = team_parity.ParityTeamAssigner(pitch_length=105.0)
        t._reducer = load_reducer(team_model["reducer"])
        t.centroids = team_model["centroids"]
        t.team_colors = team_model.get("team_colors")
        t._cluster_color = {0: t.team_colors[0], 1: t.team_colors[1]} if t.team_colors else {}
        self.t = t
        self.window = team_parity.SMOOTH_WINDOW
        self.emb_rows = {}       # (frame index, tracker id) -> float16 embedding (lab Recorder)
        self.misses = 0

    def observe(self, observations, fi, lookup):
        t = self.t
        out = {}
        if t.centroids is None:
            return out
        items, X = [], []
        for tid, kind, bbox, _px, didx in observations:
            if kind not in ("player", "goalkeeper"):
                continue
            rec = lookup(fi, bbox, didx)
            if rec is None:
                self.misses += 1
                out[tid] = t.team_at(tid)
                continue
            ok, emb = rec
            if not ok:
                out[tid] = t.team_at(tid)
                continue
            items.append((tid, kind))
            X.append(emb)
        if not X:
            return out
        labels = t._classify(np.stack(X).astype(np.float32))
        t._n_classified += len(labels)
        for (tid, kind), x, j in zip(items, X, labels):
            j = int(j)
            if tid < 0:
                out[tid] = j
            else:
                w = t._win.setdefault(tid, deque(maxlen=self.window))
                w.append(j)
                v = t._locked[tid] if tid in t._locked else Counter(w).most_common(1)[0][0]
                t._team[tid] = v
                out[tid] = v
            self.emb_rows[(fi, int(tid))] = np.asarray(x, np.float16)
        return out

    def embeddings_for_b(self):
        """lab_fixes.recorder_embeddings: unit float32 of the float16 copies."""
        out = {}
        for k, v in self.emb_rows.items():
            v = np.asarray(v, np.float32)
            n = float(np.linalg.norm(v))
            if n > 0:
                out[k] = v / n
        return out


# ── _analyze_frame replica ───────────────────────────────────────────────────
def build_frames(pipeline, pitch_filter, pnl, tracked, H, fresh, fps, team, lookup):
    """frames_data as pipeline._analyze_frame builds it (pose / ball off)."""
    P = pipeline
    kalman = pitch_filter.PitchKalman(fps / P.PROCESS_EVERY_N)
    jump_gate = P.PitchJumpGate()
    smoother = P.PitchSmoothing()
    to_pitch = pnl.PnLHomography.pixel_to_pitch
    frames = []
    for i, rows in enumerate(tracked):
        proc_idx = i + 1
        raw_frame_num = i + 1
        Hi = H[i] if fresh[i] else None
        fr = bool(fresh[i])
        raw_by_tid, reject = {}, set()
        if fr and len(rows):
            raw_meas = []
            for r in rows:
                cls, tid, conf = int(r[6]), int(r[4]), float(r[5])
                if cls not in P.PERSON_CLASSES or tid < 0 or conf < P.PERSON_MIN_CONF:
                    continue
                x1, y1, x2, y2 = map(float, r[:4])
                px, py = to_pitch(None, (x1 + x2) / 2.0, y2, Hi)
                if px is None:
                    continue
                if not (-10 <= px <= P.PITCH_LENGTH + 10 and -10 <= py <= P.PITCH_WIDTH + 10):
                    continue
                raw_by_tid[tid] = (px, py)
                raw_meas.append((tid, px, py))
            with contextlib.redirect_stdout(io.StringIO()):
                reject = jump_gate.evaluate(raw_meas, proc_idx)
        players, obs = [], []
        for r in rows:
            cls = int(r[6])
            if cls not in P.KIND:
                continue
            x1, y1, x2, y2 = map(float, r[:4])
            tid, conf = int(r[4]), float(r[5])
            if conf < P.PERSON_MIN_CONF:
                continue
            pitch_pos, snap = None, False
            if fr and tid not in reject:
                raw = raw_by_tid.get(tid)
                if raw is not None:
                    sx, sy, snap = kalman.update(tid, raw[0], raw[1], proc_idx)
                    sx, sy = smoother.smooth(tid, sx, sy, proc_idx)
                    pitch_pos = [round(sx, 2), round(sy, 2)]
            kind = P.KIND[cls]
            if kind in ("player", "goalkeeper"):
                obs.append((tid, kind, [x1, y1, x2, y2],
                            pitch_pos[0] if pitch_pos else None, int(r[7])))
            entry = {"id": tid, "cls": cls, "kind": kind, "conf": round(conf, 3),
                     "bbox": [round(x1), round(y1), round(x2), round(y2)],
                     "pitch_pos": pitch_pos, "kpts": None}
            if snap:
                entry["snap"] = True
            entry["_box"] = (x1, y1, x2, y2)
            players.append(entry)
        frame_teams = team.observe(obs, i, lookup) if obs else {}
        for e in players:
            if e["kind"] == "referee":
                e["team"] = None
            elif e["id"] in frame_teams:
                e["team"] = frame_teams[e["id"]]
            else:
                e["team"] = team.t.team_of(e["id"])
        frames.append({"frame_idx": raw_frame_num,
                       "timestamp": round(raw_frame_num / fps, 3) if fps else 0.0,
                       "homography_available": fr, "pitch_keypoints": [],
                       "pitch_lines": [], "players": players, "ball": None,
                       "ball_candidates": []})
    return frames


def run_hindsight(version, frames, team, fps, emb, color, cuts):
    """The lab's hindsight pass, verbatim, with its STATS returned."""
    if version == "v1":
        import lab_fixes_v1 as lf
        lf.STATS.clear()
        lf.STATS.update({"mode": "A+B", "version": "v1"})
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            lf.hindsight_pass(frames, team, fps or 30.0, emb=emb)
    else:
        import lab_fixes as lf
        lf.STATS.clear()
        lf.STATS.update({"mode": "A+B", "version": "v2"})
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            lf.hindsight_pass(frames, team, fps or 30.0, emb=emb, color=color,
                              shot_cuts=list(cuts))
    st = copy.deepcopy(dict(lf.STATS))
    st["log"] = buf.getvalue()
    return st


def finalize(pipeline, frames, team, n_frames, fps, width, height):
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        res = pipeline._finalize_result(frames, team, n_frames, fps, width, height)
    return res, buf.getvalue()


def strip_private(frames):
    for f in frames:
        for p in f["players"]:
            p.pop("_box", None)
    return frames