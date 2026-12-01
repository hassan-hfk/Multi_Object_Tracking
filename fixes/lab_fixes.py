"""
lab_fixes.py: candidate ID-stability fixes, switched on by TRACK_FIX.

    TRACK_FIX = "none"  -> the app exactly as it is (baseline)
    TRACK_FIX = "A"     -> tracker-level fixes
    TRACK_FIX = "A+B"   -> tracker-level fixes + hindsight pass

Nothing here edits the app's files. install() swaps behaviour in at runtime
and puts everything back when TRACK_FIX is "none", so a baseline run in the
same session is still the untouched app.

A · inside the tracker (analysis pass only: the team-fit pre-pass, which
    also calls model.track, runs exactly as in the app)
  A1  class-agnostic NMS on the detector call. Per-class NMS lets one person
      keep a "player" box AND a "referee"/"goalkeeper" box (IoU 0.84-0.99);
      each twin starts its own track (ghost IDs, takeovers).
  A2  lost-track recovery. BoT-SORT only re-finds a lost track when its
      predicted box still overlaps the new box (IoU x conf >= 0.2). After a
      few hidden frames the player reappears 0.3-1.5 box heights away, IoU 0,
      new ID. After BoT-SORT's own matching, leftover boxes may take a LOST
      track whose predicted centre is within
          REC_GATE_BASE + REC_GATE_PER_FRAME * frames_lost  (<= REC_GATE_MAX)
      box heights, with a similar box height.

B · after tracking, before the app's finalize (it has the whole clip)
  B1  split an ID where its role (referee vs not) or its team changes and
      stays changed: a swap moved the ID to another person. With PRTreID
      embeddings a team change only counts when the person also looks
      different either side (SPLIT_MAX_SIM), and a team change must sit
      next to a contact with another player or a lost moment, so a run of
      wrong team votes on one player does not cut his ID.
      Handover (needs PRTreID embeddings): when a new ID B is born next to an
      ID A, and A stops looking like itself at that moment while B looks like
      A did before, the tracker moved A's ID onto the other player and gave
      A's player a new ID. A's ID goes back to its player (B's boxes), and
      A's boxes from the cut on become their own track.
  B2  drop short tracks that sit on top of a longer one (duplicates).
  B3  relink: a new ID continues an ID that ended up to RELINK_MAX_GAP_S
      earlier when the team/role matches and the distance on the pitch is
      reachable at RELINK_VMAX m/s. Solved jointly (Hungarian) for all IDs.
      With PRTreID embeddings, the two must also look alike (RELINK_MIN_SIM);
      this stops a goalkeeper the detector calls "player" from being linked
      to an outfield player of the other team.

The app computes the PRTreID embeddings anyway (team clustering); the lab
reads them from its recorder (recorder_embeddings). After a run with B the
tracker's own IDs no longer match the result's, so remap_ids() translates
the recorder's arrays to the final IDs for the diagnostics and videos.
"""

import numpy as np

# ── A2 recovery gate (units: box heights) ───────────────────────────────────
REC_GATE_BASE = 0.6
REC_GATE_PER_FRAME = 0.06
REC_GATE_MAX = 2.0
REC_HEIGHT_RATIO = (0.65, 1.5)

# ── B parameters ────────────────────────────────────────────────────────────
SPLIT_MIN_RUN_ROLE = 25     # frames; detector role dropouts are <= ~23 frames
SPLIT_MIN_RUN_TEAM = 30     # frames of player-kind detections (team votes can be wrong for ~20)
DUP_MAX_LEN = 8             # frames
DUP_IOU = 0.5
TWIN_MAX_OVERLAP = 12      # frames two twin tracks may share before the ID moves
RELINK_MAX_GAP_S = 2.0
RELINK_VMAX = 8.5           # m/s
RELINK_SLACK_M = 2.0
RELINK_MIN_SIM = 0.80       # PRTreID cosine: same player 0.85-0.98, other team <= ~0.88 (median 0.72)
RELINK_APP_WEIGHT = 2.0
RELINK_APP_FRAMES = 10
SPLIT_MAX_SIM = 0.80        # no split when the ID looks like the same person either side
SPLIT_APP_FRAMES = 15
SPLIT_CONTACT_FRAMES = 15   # a team-change cut needs a contact / lost moment this close
SPLIT_CONTACT_IOU = 0.1
HANDOVER_FRAMES = 12        # frames compared either side of A's switch
HANDOVER_LOOKBACK = 45      # A's ID may have moved this many frames before B was born
SPLIT_SEARCH_BACK = 30      # how far before a label change the real switch may be
ROLE_SPLIT_MAX_BC = 0.85    # kit-colour likeness (Bhattacharyya coeff.) of the two label runs above which
                            # a role change is the same person (referee vs player: 95% < 0.76)
SHOT_CUT_BHATTA = 0.35      # frame-to-frame colour-histogram distance that marks a camera cut
HANDOVER_MIN_FRAMES = 6
HANDOVER_NEAR = 1.5         # box heights between A and B at B's birth
HANDOVER_MIN_SIM = 0.85     # B must look like A before the birth
HANDOVER_MARGIN = 0.10      # ... clearly more than A after the birth does

STATS = {}
COLOR = {}       # (frame index, tracker ID) -> unit kit-colour descriptor (all roles)
SHOT_CUTS = []   # analysis frame indices where a new camera shot starts
_FRAME = [-1]
_PREV_HIST = [None]
_IN_ANALYSIS = [False]   # A is only active in the analysis pass, so the team
                         # fit pre-pass (which also calls model.track) sees
                         # exactly the baseline detections and tracks
ID_MAP = {}     # (frame index, tracker ID) -> final ID, filled by hindsight_pass


# ═════════════════════════════════════════════════════════════════════════════
# A · tracker
# ═════════════════════════════════════════════════════════════════════════════
def color_desc(frame, box):
    """Unit HS histogram of the torso (sqrt, so a dot product is the
    Bhattacharyya coefficient). Works for referees too, unlike PRTreID here."""
    import cv2
    x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
    h, w = y2 - y1, x2 - x1
    if h < 8 or w < 4:
        return None
    t = frame[max(0, y1 + int(.15 * h)):max(0, y1 + int(.55 * h)),
              max(0, x1 + int(.2 * w)):max(0, x2 - int(.2 * w))]
    if t.size == 0:
        return None
    hsv = cv2.cvtColor(t, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).ravel()
    hist = np.sqrt(hist / max(hist.sum(), 1e-9)).astype(np.float32)
    n = float(np.linalg.norm(hist))
    return hist / n if n > 0 else None


def frame_hist(frame):
    import cv2
    small = cv2.resize(frame, (160, 90))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    return h / max(float(h.sum()), 1e-9)


def is_shot_cut(frame):
    """True when this frame starts a new camera shot (hard cut)."""
    import cv2
    h = frame_hist(frame)
    prev, _PREV_HIST[0] = _PREV_HIST[0], h
    if prev is None:
        return False
    return cv2.compareHist(prev, h, cv2.HISTCMP_BHATTACHARYYA) > SHOT_CUT_BHATTA


def reset_trackers_keep_ids(model):
    """Clear BoT-SORT's tracks (new shot) without restarting the ID counter."""
    from ultralytics.trackers.basetrack import BaseTrack
    pred = getattr(model, "predictor", None)
    trackers = getattr(pred, "trackers", None) if pred is not None else None
    if not trackers:
        return
    count = BaseTrack._count
    for t in trackers:
        ids = getattr(t, "_ids", None)   # newer ultralytics: per-tracker counter
        t.reset()
        if ids is not None:
            t._ids = ids
    BaseTrack._count = count


def _make_recover_class():
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.utils import matching

    class RecoverBOTSORT(BOTSORT):
        """BoT-SORT plus a distance-gated recovery stage for lost tracks."""

        def _post_first_association(self, strack_pool, detections, u_track,
                                    u_detection, activated, refind):
            if not _IN_ANALYSIS[0]:
                return super()._post_first_association(
                    strack_pool, detections, u_track, u_detection, activated, refind)
            u_track, u_detection = list(u_track), list(u_detection)
            lost = [i for i in u_track
                    if strack_pool[i].state == TrackState.Lost]
            if not lost or not u_detection:
                return u_track, u_detection
            C = np.full((len(lost), len(u_detection)), 1e3)
            lo, hi = REC_HEIGHT_RATIO
            for r, i in enumerate(lost):
                t = strack_pool[i]
                tx, ty, _tw, th = t.xywh
                n_lost = max(1, self.frame_id - t.end_frame)
                gate = min(REC_GATE_BASE + REC_GATE_PER_FRAME * n_lost,
                           REC_GATE_MAX)
                for c, j in enumerate(u_detection):
                    dx, dy, _dw, dh = detections[j].xywh
                    if not (lo <= dh / max(th, 1e-6) <= hi):
                        continue
                    dist = np.hypot(dx - tx, dy - ty) / max(th, 1e-6)
                    if dist <= gate:
                        C[r, c] = dist / gate
            matches, _, _ = matching.linear_assignment(C, thresh=999)
            used_t, used_d = set(), set()
            for r, c in matches:
                i, j = lost[r], u_detection[c]
                self._apply_match(strack_pool[i], detections[j], activated,
                                  refind)
                used_t.add(i)
                used_d.add(j)
            STATS["recovered"] = STATS.get("recovered", 0) + len(used_t)
            return ([i for i in u_track if i not in used_t],
                    [j for j in u_detection if j not in used_d])

    return BOTSORT, RecoverBOTSORT


def install(pipeline, model, mode, emb_source=None):
    """Switch the fixes for `mode` on (or everything off for "none").

    Call BEFORE Recorder.attach_detector so the recorder still sees the app's
    own caller (it identifies _analyze_frame by stack depth). `emb_source` is
    a callable returning {(frame index, tracker ID): embedding}, read when the
    hindsight pass runs (after every frame was analysed)."""
    import sys
    import ultralytics
    from ultralytics.trackers import track as ul_track
    mode = (mode or "none").upper().replace(" ", "")
    use_a = mode in ("A", "A+B")
    use_b = mode == "A+B"
    STATS.clear()
    STATS["mode"] = mode
    STATS["version"] = "v2"
    STATS["ultralytics"] = ultralytics.__version__
    ID_MAP.clear()
    COLOR.clear()
    SHOT_CUTS.clear()
    _FRAME[0] = -1
    _PREV_HIST[0] = None

    # A1: agnostic NMS, layered under the recorder's hook
    base = (getattr(model, "_lab_fix_base_track", None)
            or getattr(model, "_lab_orig_track", None) or model.track)
    model._lab_fix_base_track = base
    if use_a:
        def track(*args, **kwargs):
            f, on = sys._getframe(1), False
            for _ in range(8):
                if f is None:
                    break
                if f.f_code.co_name == "_analyze_frame":
                    on = True
                    break
                f = f.f_back
            _IN_ANALYSIS[0] = on
            kwargs.setdefault("agnostic_nms", on)
            frame = args[0] if args else kwargs.get("source")
            if on and isinstance(frame, np.ndarray):
                _FRAME[0] += 1
                # A3: a camera cut starts a new shot: no ID carries across it
                if is_shot_cut(frame):
                    SHOT_CUTS.append(_FRAME[0])
                    reset_trackers_keep_ids(model)
            res = base(*args, **kwargs)
            if on and isinstance(frame, np.ndarray):
                try:
                    b = res[0].boxes
                    if b is not None and b.id is not None:
                        for xyxy, tid in zip(b.xyxy.cpu().numpy(), b.id.cpu().numpy()):
                            d = color_desc(frame, xyxy)
                            if d is not None:
                                COLOR[(_FRAME[0], int(tid))] = d
                except Exception:
                    pass
            return res
    else:
        track = base
    model.track = track
    model._lab_orig_track = track

    # A2: tracker class (TRACKER_MAP is global, so always set it explicitly)
    BOTSORT, RecoverBOTSORT = _make_recover_class()
    ul_track.TRACKER_MAP["botsort"] = RecoverBOTSORT if use_a else BOTSORT
    _IN_ANALYSIS[0] = False
    if use_a and not hasattr(BOTSORT, "_post_first_association"):
        print(f"[fix] WARNING: ultralytics {ultralytics.__version__} has no "
              "_post_first_association hook; lost-track recovery is OFF. "
              "Set ULTRALYTICS_VERSION = 8.4.175 in cell 1.")
        STATS["recovery_hook_missing"] = True
    if getattr(model, "predictor", None) is not None:
        model.predictor = None          # rebuild trackers with the right class

    # B: hindsight pass in front of the app's finalize
    orig_fin = (getattr(pipeline, "_lab_orig_finalize", None)
                or pipeline._finalize_result)
    pipeline._lab_orig_finalize = orig_fin
    if use_b:
        def _finalize_result(frames_data, team, total_frames, fps, *a, **k):
            emb = None
            if emb_source is not None:
                try:
                    emb = emb_source()
                except Exception as e:
                    print("[fix] embeddings unavailable:", e)
            hindsight_pass(frames_data, team, fps or 30.0, emb=emb,
                           color=COLOR, shot_cuts=list(SHOT_CUTS))
            return orig_fin(frames_data, team, total_frames, fps, *a, **k)
        pipeline._finalize_result = _finalize_result
    else:
        pipeline._finalize_result = orig_fin

    print(f"[fix] TRACK_FIX={mode}: agnostic NMS {'on' if use_a else 'off'}, "
          f"lost-track recovery {'on' if use_a else 'off'}, "
          f"hindsight pass {'on' if use_b else 'off'}")


# ═════════════════════════════════════════════════════════════════════════════
# B · hindsight pass on the app's frames_data
# ═════════════════════════════════════════════════════════════════════════════
def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _tracks(frames_data):
    T = {}
    for i, f in enumerate(frames_data):
        for p in f["players"]:
            if p.get("id", -1) is not None and p["id"] >= 0:
                T.setdefault(p["id"], []).append((i, p))
    return T


def _runs(labels, min_run):
    """Majority-filtered label runs of at least min_run; labels may hold None.
    Returns [(label, first_idx, last_idx)] in index space of `labels`."""
    from collections import Counter
    idx = [k for k, x in enumerate(labels) if x is not None]
    lab = [labels[k] for k in idx]
    if not lab:
        return []
    sm = [Counter(lab[max(0, i - 4):i + 5]).most_common(1)[0][0]
          for i in range(len(lab))]
    runs = []
    for i, v in enumerate(sm):
        if runs and runs[-1][0] == v:
            runs[-1][2] = i
        else:
            runs.append([v, i, i])
    keep = [r for r in runs if r[2] - r[1] + 1 >= min_run]
    out = []
    for r in keep:
        if out and out[-1][0] == r[0]:
            out[-1][2] = r[2]
        else:
            out.append(list(r))
    return [(v, idx[a], idx[b]) for v, a, b in out]


def _cut_point(entries, i0, i1, frames_data):
    """Where the ID moved to the other person, between the last entry of one
    label run (i0) and the first of the next (i1). Labels lag the real event
    (the detector re-labels a merged two-player box early, the team vote late),
    so look a little either side for, in order:
      1. the largest time gap: the ID was lost, then re-attached elsewhere
      2. the sharpest width collapse (< 0.8x): a two-player box shrinking to
         one player as they separate
      3. the frame with the most overlap with another box (the contact)"""
    n = len(entries)
    lo, hi = max(1, i0 - 12), min(n - 1, i1 + 15)
    fis = [entries[k][0] for k in range(n)]
    gaps = [(fis[k] - fis[k - 1], k) for k in range(lo, hi + 1)]
    g, k = max(gaps)
    if g > 1:
        return k
    best_r, best_k = 0.8, None
    for k in range(lo, hi + 1):
        wa = entries[k - 1][1]["bbox"][2] - entries[k - 1][1]["bbox"][0]
        wb = entries[k][1]["bbox"][2] - entries[k][1]["bbox"][0]
        r = wb / max(wa, 1e-6)
        if r < best_r:
            best_r, best_k = r, k
    if best_k is not None:
        return best_k
    best, best_k = 0.0, i0 + 1
    for k in range(i0 + 1, i1 + 1):
        fi, p = entries[k]
        for q in frames_data[fi]["players"]:
            if q is p:
                continue
            v = _iou(p["bbox"], q["bbox"])
            if v > best:
                best, best_k = v, k
    return best_k


def _desc(entries, k, emb, color):
    """PRTreID embedding of entry k when there is one, else its kit colour."""
    fi, p = entries[k]
    key = (fi, p.get("track_id", p["id"]))
    if emb and key in emb:
        return "e", emb[key]
    if color and key in color:
        return "c", color[key]
    return None, None


def _mean_desc(entries, sel, emb, color, kind):
    vs = []
    for k in sel:
        t, v = _desc(entries, k, emb if kind == "e" else None,
                     color if kind == "c" else None)
        if v is not None:
            vs.append(v)
    if len(vs) < 5:
        return None
    m = np.mean(np.asarray(vs, np.float32), 0)
    n = float(np.linalg.norm(m))
    return m / n if n > 0 else None


def _desc_cut(entries, i0, i1, emb, color, kind, back=None):
    """The index where the track's look changes most, searching from
    `back` entries before the old label run ended (i0) to a little after the
    new one started (i1). Labels lag the real switch (team votes by up to
    ~30 frames), so the label change itself is a poor cut point. Returns
    (index, similarity of the two sides) or (None, None)."""
    n, W = len(entries), SPLIT_APP_FRAMES
    back = SPLIT_SEARCH_BACK if back is None else back
    lo, hi = max(6, i0 - back), min(n - 6, i1 + 15)
    best = (None, None)
    for c in range(lo, hi + 1):
        a = _mean_desc(entries, range(max(0, c - W), max(0, c - 1)), emb, color, kind)
        b = _mean_desc(entries, range(min(n, c + 1), min(n, c + W)), emb, color, kind)
        if a is None or b is None:
            continue
        s = float(a @ b)
        if best[1] is None or s < best[1]:
            best = (c, s)
    return best


def _look_kind(emb, color):
    return "e" if emb else ("c" if color else None)


def _role(p):
    return {"referee": "R", "goalkeeper": "G"}.get(p["kind"], "N")


def _looks_same(entries, c, emb):
    """PRTreID similarity of a track before and after index c (frames right
    at the cut are skipped: the box there often covers both players).
    None when there are no embeddings."""
    n = len(entries)
    head = list(range(max(0, c - SPLIT_APP_FRAMES - 4), max(0, c - 4))) \
        or list(range(max(0, c - SPLIT_APP_FRAMES), c))
    tail = list(range(min(n, c + 2), min(n, c + 2 + SPLIT_APP_FRAMES))) \
        or list(range(c, min(n, c + SPLIT_APP_FRAMES)))
    if not emb:
        return None
    key = lambda k: (entries[k][0], entries[k][1].get("track_id", entries[k][1]["id"]))
    head = [k for k in head if key(k) in emb]
    tail = [k for k in tail if key(k) in emb]
    if len(head) < 5 or len(tail) < 5:
        return None
    a, b = _mean_emb(entries, head, emb), _mean_emb(entries, tail, emb)
    return float(a @ b)


def _contact_near(entries, c, frames_data):
    """True when the track has a time gap, or overlaps another box
    (IoU >= SPLIT_CONTACT_IOU), within SPLIT_CONTACT_FRAMES of index c."""
    lo = max(0, c - SPLIT_CONTACT_FRAMES)
    hi = min(len(entries), c + SPLIT_CONTACT_FRAMES + 1)
    for k in range(lo, hi):
        fi, p = entries[k]
        if k > lo and fi - entries[k - 1][0] > 1:
            return True
        for q in frames_data[fi]["players"]:
            if q is not p and _iou(p["bbox"], q["bbox"]) >= SPLIT_CONTACT_IOU:
                return True
    return False


def _split(frames_data, next_id, emb=None, color=None):
    T = _tracks(frames_data)
    n_split = 0
    for tid, entries in T.items():
        cuts = set()
        role = [_role(p) for _, p in entries]
        runs = _runs(role, SPLIT_MIN_RUN_ROLE)
        for a, b in zip(runs, runs[1:]):
            if a[0] != b[0]:
                c = _cut_point(entries, a[2], b[1], frames_data)
                # the detector can call one person "referee" and then
                # "player" for a long stretch; when the kit colour is the
                # same either side it is the same person (v2)
                if color:
                    ha = _mean_desc(entries, range(max(a[1], a[2] - 60), a[2] + 1),
                                    None, color, "c")
                    tb = _mean_desc(entries, range(b[1], min(b[2] + 1, b[1] + 61)),
                                    None, color, "c")
                    bc = None if ha is None or tb is None else float(ha @ tb)
                    if bc is not None and bc >= ROLE_SPLIT_MAX_BC:
                        STATS.setdefault("split_vetoes", []).append(
                            (int(tid), int(entries[c][0]), "same kit %.3f" % bc))
                        continue
                cuts.add(c)
        team = [p.get("team") if p["kind"] == "player" else None
                for _, p in entries]
        runs = _runs(team, SPLIT_MIN_RUN_TEAM)
        for a, b in zip(runs, runs[1:]):
            if a[0] != b[0]:
                c = _cut_point(entries, a[2], b[1], frames_data)
                # v2: team votes lag the switch; cut where the look changes
                # most (PRTreID, else kit colour), searching further back
                if emb or color:
                    cd, sd = _desc_cut(entries, a[2], b[1], emb, color,
                                       _look_kind(emb, color))
                    if cd is not None:
                        c = cd
                # with embeddings, a team-vote change alone is not enough:
                # the person must also look different (a run of wrong votes
                # on the same player keeps his PRTreID look).
                sim = _looks_same(entries, c, emb)
                if sim is not None and sim >= SPLIT_MAX_SIM:
                    STATS.setdefault("split_vetoes", []).append(
                        (int(tid), int(entries[c][0]), round(sim, 3)))
                    continue
                # an ID only moves to another player when the two meet (or
                # the ID was lost for a moment); a team change on a player
                # nobody came near is a run of wrong votes
                if not _contact_near(entries, c, frames_data):
                    STATS.setdefault("split_vetoes", []).append(
                        (int(tid), int(entries[c][0]), "no contact"))
                    continue
                cuts.add(c)
        if not cuts:
            continue
        bounds = sorted(cuts)
        for k, start in enumerate(bounds):
            end = bounds[k + 1] if k + 1 < len(bounds) else len(entries)
            for _, p in entries[start:end]:
                p["id"] = next_id
            _PIECE_OF[next_id] = (tid, entries[start][0])
            STATS.setdefault("splits", []).append((tid, next_id,
                                                   entries[start][0]))
            next_id += 1
            n_split += 1
    return next_id, n_split


def _centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), b[3] - b[1]


_TEAM_UNKNOWN = set()
_PIECE_OF = {}   # split-piece id -> (ID it was cut from, first frame)


def _handover(frames_data, next_id, emb):
    """B1 handover check (see module doc). Needs per-frame embeddings."""
    if not emb:
        return next_id
    T = _tracks(frames_data)
    H = HANDOVER_FRAMES
    done = set()
    for b in sorted(T, key=lambda t: T[t][0][0]):
        eb = T[b]
        s = eb[0][0]
        if s == 0 or len(eb) < HANDOVER_MIN_FRAMES or b in done:
            continue
        cb, hb = _centre(eb[0][1]["bbox"])
        nb = _mean_emb(eb, range(min(H, len(eb))), emb)
        if nb is None:
            continue
        best = None
        for a, ea in T.items():
            if a == b or a in done:
                continue
            fis = [fi for fi, _ in ea]
            post0 = [k for k, fi in enumerate(fis) if s <= fi < s + H]
            if len(post0) < HANDOVER_MIN_FRAMES // 2:
                continue
            ca, _ = _centre(ea[post0[0]][1]["bbox"])
            if np.hypot(*(ca - cb)) > HANDOVER_NEAR * hb:
                continue
            # v2: A's ID may have moved to the other player up to
            # HANDOVER_LOOKBACK frames before B was born; try every switch
            # point in that window
            for c in [k for k, fi in enumerate(fis) if s - HANDOVER_LOOKBACK <= fi <= s]:
                pre = [k for k in range(c) if fis[c] - H <= fis[k] < fis[c]]
                post = [k for k in range(c, len(fis)) if fis[k] < fis[c] + H]
                if len(pre) < HANDOVER_MIN_FRAMES or len(post) < HANDOVER_MIN_FRAMES // 2:
                    continue
                head = _mean_emb(ea, pre, emb)
                tail = _mean_emb(ea, post, emb)
                if head is None or tail is None:
                    continue
                s_new, s_old = float(head @ nb), float(head @ tail)
                if (s_new >= HANDOVER_MIN_SIM and s_old < RELINK_MIN_SIM
                        and s_new - s_old >= HANDOVER_MARGIN):
                    if best is None or s_new - s_old > best[0]:
                        best = (s_new - s_old, a, c, s_new, s_old)
        if best is None:
            continue
        _, a, cut, s_new, s_old = best
        ea = T[a]
        for _, p in ea[cut:]:
            p["id"] = next_id
        # its team votes still describe the player it left for a while
        _TEAM_UNKNOWN.add(next_id)
        _PIECE_OF[next_id] = (a, ea[cut][0])
        for _, p in eb:
            p["id"] = a
        STATS.setdefault("handovers", []).append(
            (int(a), int(b), int(ea[cut][0]), round(s_new, 3), round(s_old, 3)))
        done.update((a, b))
        next_id += 1
    return next_id


def _drop_duplicates(frames_data):
    T = _tracks(frames_data)
    length = {t: len(e) for t, e in T.items()}
    drop = set()
    for t, entries in T.items():
        if length[t] > DUP_MAX_LEN:
            continue
        hits = 0
        for fi, p in entries:
            for q in frames_data[fi]["players"]:
                if (q is not p and q["id"] in length
                        and length[q["id"]] > length[t]
                        and _iou(p["bbox"], q["bbox"]) >= DUP_IOU):
                    hits += 1
                    break
        if hits >= 0.5 * len(entries):
            drop.add(t)
    for f in frames_data:
        f["players"] = [p for p in f["players"] if p["id"] not in drop]
    STATS["dropped_duplicates"] = sorted(drop)
    return drop


def _mean_emb(entries, sel, emb):
    if not emb:
        return None
    vs = [emb.get((entries[k][0], entries[k][1].get("track_id", entries[k][1]["id"])))
          for k in sel]
    vs = [v for v in vs if v is not None]
    if not vs:
        return None
    m = np.mean(np.asarray(vs, np.float32), 0)
    n = float(np.linalg.norm(m))
    return m / n if n > 0 else None


def _track_summary(entries, emb=None):
    from collections import Counter
    role = Counter(_role(p) for _, p in entries).most_common(1)[0][0]
    teams = Counter(p.get("team") for _, p in entries
                    if p["kind"] == "player" and p.get("team") is not None)
    team = teams.most_common(1)[0][0] if teams else None

    def pos(sel):
        ps = [entries[k][1]["pitch_pos"] for k in sel
              if entries[k][1].get("pitch_pos") is not None]
        return np.mean(np.asarray(ps, float), 0) if ps else None
    n = len(entries)
    k = RELINK_APP_FRAMES
    return {"s": entries[0][0], "e": entries[-1][0],
            "role": role, "team": team,
            "p0": pos(range(min(3, n))), "p1": pos(range(max(0, n - 3), n)),
            "a0": _mean_emb(entries, range(min(k, n)), emb),
            "a1": _mean_emb(entries, range(max(0, n - k), n), emb)}


def _twin_overlap(ea, eb, s, e):
    """Mean IoU of two tracks' boxes over the frames [s, e] where both exist."""
    ba = {fi: p["bbox"] for fi, p in ea if s <= fi <= e}
    v = [_iou(ba[fi], p["bbox"]) for fi, p in eb if fi in ba]
    return float(np.mean(v)) if v else 0.0


def _relink(frames_data, fps, emb=None, shot_cuts=None):
    """B3. Candidate links A -> B (B continues A):
      * gap 1..max_gap frames, same role, same team when both are known, and
        B's first position reachable from A's last at RELINK_VMAX m/s
      * or a short overlap (<= TWIN_MAX_OVERLAP frames) where A and B are twin
        boxes on the same person (mean IoU >= DUP_IOU) and A ends first: the
        person's ID moved from A to its twin B
    A B that starts as a twin of some other track is not a re-appearing
    player, so it only gets the twin link."""
    from scipy.optimize import linear_sum_assignment
    T = _tracks(frames_data)
    S = {t: _track_summary(e, emb) for t, e in T.items()}
    ids = sorted(T)
    # which tracks start on top of another, concurrent track
    starts_as_twin = set()
    for b in ids:
        fi0, p0 = T[b][0]
        for q in frames_data[fi0]["players"]:
            if q is not p0 and q["id"] != b and _iou(p0["bbox"], q["bbox"]) >= DUP_IOU:
                starts_as_twin.add(b)
                break
    A = [a for a in ids if S[a]["p1"] is not None]
    B = [b for b in ids if S[b]["s"] > 0 and S[b]["p0"] is not None]
    max_gap = int(round(RELINK_MAX_GAP_S * fps))
    C = np.full((len(A), len(B)), 1e6)
    twin = {}
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            sa, sb = S[a], S[b]
            if a == b:
                continue
            gap = sb["s"] - sa["e"]
            if gap < 1:
                if (-gap + 1 <= TWIN_MAX_OVERLAP and sa["e"] < sb["e"]
                        and sa["s"] < sb["s"]
                        and _twin_overlap(T[a], T[b], sb["s"], sa["e"]) >= DUP_IOU):
                    C[i, j] = 0.1
                    twin[(a, b)] = sa["e"]
                continue
            if gap > max_gap or b in starts_as_twin:
                continue
            # v2: a player does not carry over into another camera shot
            if shot_cuts and any(sa["e"] < c <= sb["s"] for c in shot_cuts):
                continue
            if sa["role"] != sb["role"]:
                continue
            if (sa["team"] is not None and sb["team"] is not None
                    and sa["team"] != sb["team"]
                    and not ({a, b} & _TEAM_UNKNOWN)):
                continue
            lim = RELINK_SLACK_M + RELINK_VMAX * gap / fps
            d = float(np.hypot(*(sa["p1"] - sb["p0"])))
            if d > lim:
                continue
            cost = d / lim + 0.005 * gap
            if sa["a1"] is not None and sb["a0"] is not None:
                sim = float(sa["a1"] @ sb["a0"])
                if sim < RELINK_MIN_SIM:
                    STATS.setdefault("app_vetoes", []).append((int(b), int(a), round(sim, 3)))
                    continue
                cost += RELINK_APP_WEIGHT * (1.0 - sim)
            C[i, j] = cost
    links = {}
    if C.size:
        r, c = linear_sum_assignment(C)
        links = {B[j]: A[i] for i, j in zip(r, c) if C[i, j] < 1e5}

    # twin links: B's boxes during the overlap duplicate A's, drop them
    for b, a in links.items():
        if (a, b) in twin:
            last = twin[(a, b)]
            for fi, p in T[b]:
                if fi <= last:
                    frames_data[fi]["players"] = [
                        q for q in frames_data[fi]["players"] if q is not p]

    def root(t):
        while t in links:
            t = links[t]
        return t
    for f in frames_data:
        for p in f["players"]:
            if p["id"] in links:
                p["id"] = root(p["id"])
    STATS["relinks"] = sorted((int(b), int(a)) for b, a in links.items())
    STATS["twin_links"] = sorted((int(b), int(a)) for b, a in links.items()
                                 if (a, b) in twin)
    return links


def hindsight_pass(frames_data, team=None, fps=30.0, emb=None, color=None,
                   shot_cuts=None):
    """B1 split + handover -> B2 drop duplicates -> B3 relink. Edits
    frames_data in place. Every entry keeps its tracker ID in `track_id`.
    `emb` maps (frame index, tracker ID) -> unit PRTreID embedding; without
    it the handover check is skipped and relinks use team + distance only."""
    for f in frames_data:
        for p in f["players"]:
            p.setdefault("track_id", p["id"])
            # B1 moves entries to new ids; keep the app's per-track team
            # fallback tied to the tracker id it was computed for
            if (team is not None and p["kind"] != "referee"
                    and p.get("team") is None and p["id"] >= 0):
                try:
                    p["team"] = team.team_of(p["id"])
                except Exception:
                    pass
    n_before = len(_tracks(frames_data))
    max_tracker_id = max([p["track_id"] for f in frames_data
                          for p in f["players"]] + [0])
    next_id = 1 + max([p["id"] for f in frames_data for p in f["players"]]
                      + [0])
    next_id = max(next_id, 100000)
    _PIECE_OF.clear()
    next_id, n_split = _split(frames_data, next_id, emb, color)
    _TEAM_UNKNOWN.clear()
    next_id = _handover(frames_data, next_id, emb)
    dropped = _drop_duplicates(frames_data)
    links = _relink(frames_data, fps, emb, shot_cuts)
    # renumber split pieces that were not relinked to something readable,
    # above every tracker ID (the app's team.team_of() fallback is keyed by
    # tracker ID, so a reused number would pick up another track's team)
    T = _tracks(frames_data)
    nxt = 1 + max([t for t in T if t < 100000] + [max_tracker_id])
    remap = {}
    for t in sorted(t for t in T if t >= 100000):
        remap[t] = nxt
        nxt += 1
    for f in frames_data:
        for p in f["players"]:
            if p["id"] in remap:
                p["id"] = remap[p["id"]]
    n_after = len(_tracks(frames_data))
    ID_MAP.clear()
    for i, f in enumerate(frames_data):
        for p in f["players"]:
            ID_MAP[(i, p["track_id"])] = p["id"]
    STATS["n_embeddings"] = len(emb or {})
    STATS["shot_cuts"] = [int(c) for c in (shot_cuts or [])]
    STATS.update({"ids_before": n_before, "ids_after": n_after,
                  "split_pieces": n_split, "n_relinks": len(links),
                  "n_dropped": len(dropped)})
    def name(t):
        if t < 100000:
            return f"#{t}"
        src, fi = _PIECE_OF.get(t, ("?", "?"))
        return f"#{src} from frame {fi} on"
    STATS["relinks_named"] = [(name(b), name(a)) for b, a in STATS["relinks"]]
    print(f"[fix] hindsight pass: {n_before} IDs -> {n_after} "
          f"({n_split} split piece(s), {len(dropped)} duplicate track(s) "
          f"dropped, {len(links)} relink(s))")
    for a, b, fi, s_new, s_old in STATS.get("handovers", []):
        print(f"      handover: #{a} had moved to another player at frame {fi}; "
              f"#{a} given back to its player (was #{b})")
    for (b, a), (bn, an) in zip(STATS["relinks"], STATS["relinks_named"]):
        print(f"      relink: {bn} continues {an}")
    return frames_data


# ═════════════════════════════════════════════════════════════════════════════
# lab plumbing
# ═════════════════════════════════════════════════════════════════════════════
def recorder_embeddings(rec):
    """{(frame index, tracker ID): unit embedding} from lab_instrument.Recorder."""
    out = {}
    for (fi, tid, *_), v in zip(rec.emb_rows, rec.emb_vecs):
        v = np.asarray(v, np.float32)
        n = float(np.linalg.norm(v))
        if n > 0:
            out[(int(fi), int(tid))] = v / n
    return out


def remap_ids(frames, tids):
    """Translate tracker IDs (as the recorder saw them) to the result's IDs.
    Boxes the app did not output (hidden, conf < 0.35) take the ID of the
    same tracker ID's nearest output frame. Returns (ids, keep): keep is
    False for boxes of tracks the hindsight pass dropped as duplicates."""
    frames = np.asarray(frames).astype(int)
    tids = np.asarray(tids).astype(int)
    if not ID_MAP:
        return tids.copy(), np.ones(len(tids), bool)
    by_t = {}
    for (fi, t), new in ID_MAP.items():
        by_t.setdefault(int(t), []).append((int(fi), int(new)))
    for v in by_t.values():
        v.sort()
    ids, keep = tids.copy(), np.ones(len(tids), bool)
    for k, (fi, t) in enumerate(zip(frames, tids)):
        new = ID_MAP.get((int(fi), int(t)))
        if new is not None:
            ids[k] = new
            continue
        seq = by_t.get(int(t))
        if not seq:
            keep[k] = False          # whole track dropped
            continue
        j = int(np.argmin([abs(f - fi) for f, _ in seq]))
        ids[k] = seq[j][1]
    return ids, keep


def remap_recorder_arrays(arr):
    """Rewrite the recorder's tracked boxes and embedding rows to final IDs
    (the tracker's own IDs are kept as tracked_tracker_id / emb_tracker_tid)."""
    if not ID_MAP:
        return arr
    arr = dict(arr)
    tr = arr.get("tracked")
    if tr is not None and len(tr):
        ids, keep = remap_ids(tr[:, 0], tr[:, 7])
        arr["tracked_tracker_id"] = tr[:, 7].astype(np.int32)
        tr = tr.copy()
        tr[:, 7] = ids
        arr["tracked"] = tr[keep]
        arr["tracked_tracker_id"] = arr["tracked_tracker_id"][keep]
    if "emb_tid" in arr:
        ids, _ = remap_ids(arr["emb_frame"], arr["emb_tid"])
        arr["emb_tracker_tid"] = arr["emb_tid"]
        arr["emb_tid"] = ids.astype(np.int32)
    return arr