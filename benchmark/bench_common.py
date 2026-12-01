"""
bench_common.py: shared paths, config, atomic file helpers and the SoccerNet
clip metadata parser for the Kaggle collision benchmark.

Everything the benchmark writes goes under RESULTS (results/ in the brief):
    results/run_config.json
    results/summary/...
    results/clips/<clip_id>/...
    results/logs/...
"""
import json
import os
import re
import sys
import time
import configparser

import numpy as np

# Role codes used in every array the benchmark writes
ROLE_CODE = {"player": 1, "goalkeeper": 0, "referee": 2, "ball": 3, "other": 4}
ROLE_NAME = {v: k for k, v in ROLE_CODE.items()}
PERSON_ROLES = ("player", "goalkeeper", "referee")
# the app detector's classes: 0 goalkeeper, 1 player, 2 referee (pipeline.KIND)
KIND_OF_CLS = {0: "goalkeeper", 1: "player", 2: "referee"}
CLS_OF_ROLE = {"goalkeeper": 0, "player": 1, "referee": 2}

# Variants: tracker mode ("none" = the app's BoT-SORT, "A_v1" / "A_v2" = the
# fix_v1 / fix_v2 tracker fixes), hindsight pass (None / "v1" / "v2") and the
# boxes the tracker sees ("det" = our detector, "gt" = SoccerNet GT boxes).
VARIANTS = {
    "baseline":         {"tracker": "none", "hindsight": None, "boxes": "det"},
    "fix_v1":           {"tracker": "A_v1", "hindsight": "v1", "boxes": "det"},
    "fix_v2":           {"tracker": "A_v2", "hindsight": "v2", "boxes": "det"},
    "fix_v2_A":         {"tracker": "A_v2", "hindsight": None, "boxes": "det"},
    "gtboxes_baseline": {"tracker": "none", "hindsight": None, "boxes": "gt"},
    "gtboxes_fix_v1":   {"tracker": "A_v1", "hindsight": "v1", "boxes": "gt"},
    "gtboxes_fix_v2":   {"tracker": "A_v2", "hindsight": "v2", "boxes": "gt"},
}


def log(*a, **k):
    print(time.strftime("%H:%M:%S"), *a, **k, flush=True)


# ── config ───────────────────────────────────────────────────────────────────
def load_config(path):
    with open(path) as fh:
        return json.load(fh)


def clip_dir(cfg, clip_id):
    return os.path.join(cfg["RESULTS"], "clips", clip_id)


# ── atomic writes (a session can stop at any moment) ─────────────────────────
def _tmp(path):
    return f"{path}.tmp{os.getpid()}"


def atomic_write_text(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = _tmp(path)
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=1, default=_json_default))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def atomic_savez(path, **arrays):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = _tmp(path) + ".npz"          # np.savez appends .npz otherwise
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def atomic_df_csv(df, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = _tmp(path)
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


# ── SoccerNet clip metadata ──────────────────────────────────────────────────
def _read_ini(text):
    cp = configparser.ConfigParser(strict=False, interpolation=None)
    cp.optionxform = str
    try:
        cp.read_string(text)
    except configparser.MissingSectionHeaderError:
        cp.read_string("[Sequence]\n" + text)
    out = {}
    for s in cp.sections():
        for k, v in cp.items(s):
            out[k.strip()] = v.strip()
    return out


def parse_seqinfo(text):
    d = _read_ini(text)
    low = {k.lower(): v for k, v in d.items()}

    def num(key, default):
        try:
            return type(default)(float(low.get(key.lower(), default)))
        except Exception:
            return default
    return {"name": low.get("name", ""), "fps": num("frameRate", 25.0),
            "n_frames": num("seqLength", 0), "width": num("imWidth", 1920),
            "height": num("imHeight", 1080), "im_dir": low.get("imdir", "img1"),
            "im_ext": low.get("imext", ".jpg")}


def parse_tracklet(desc):
    """'player team left;7' -> (role, team side, jersey). Unknown text -> other."""
    s = desc.strip().lower()
    main, _, extra = s.partition(";")
    if "ball" in main:
        role = "ball"
    elif "goalkeeper" in main or "goal keeper" in main or "keeper" in main:
        role = "goalkeeper"
    elif "referee" in main or "official" in main or "linesman" in main:
        role = "referee"
    elif "player" in main:
        role = "player"
    else:
        role = "other"
    side = "left" if "left" in main else ("right" if "right" in main else "")
    jersey = extra.strip()
    if role == "referee" and jersey and not jersey.isdigit():
        jersey = jersey          # "main", "side top", ... kept as text
    return role, side, jersey


def parse_gameinfo(text):
    """Event type + {gt track id: (role, side, jersey, raw)} from gameinfo.ini."""
    d = _read_ini(text)
    event = "unknown"
    for k, v in d.items():
        kl = k.lower()
        if "action" in kl and "class" in kl and v:
            event = v.strip()
            break
    tracks = {}
    for k, v in d.items():
        m = re.match(r"tracklet\s*id[_\s]*(\d+)$", k.strip(), re.I)
        if m:
            role, side, jersey = parse_tracklet(v)
            tracks[int(m.group(1))] = {"role": role, "side": side,
                                       "jersey": jersey, "raw": v.strip()}
    return {"event": event, "tracks": tracks,
            "game_id": d.get("gameID", d.get("gameid", "")),
            "visibility": d.get("visibility", "")}


def event_group(event):
    """Coarse event bucket for stratification and reports."""
    e = (event or "unknown").lower()
    if "corner" in e:
        return "corner"
    if "penalty" in e:
        return "penalty"
    if "free" in e and "kick" in e or "free-kick" in e:
        return "free-kick"
    if "goal" in e and "kick" not in e:
        return "goal"
    if "throw" in e:
        return "throw-in"
    if "kick-off" in e or "kickoff" in e:
        return "kick-off"
    return e.replace(" ", "-") or "unknown"


def load_gt(seq_dir, meta):
    """gt/gt.txt -> float array rows [frame0, gt_id, x1, y1, x2, y2, role, side]
    with frame0 0-based (img1/000001.jpg -> 0). side: 0 left, 1 right, -1 none."""
    p = os.path.join(seq_dir, "gt", "gt.txt")
    rows = []
    with open(p) as fh:
        for line in fh:
            v = line.strip().split(",")
            if len(v) < 6:
                continue
            f, t = int(float(v[0])), int(float(v[1]))
            x, y, w, h = map(float, v[2:6])
            info = meta["tracks"].get(t, {"role": "other", "side": ""})
            rows.append([f - 1, t, x, y, x + w, y + h, ROLE_CODE[info["role"]],
                         {"left": 0, "right": 1}.get(info["side"], -1)])
    return np.asarray(rows, np.float64).reshape(-1, 8)


def iou_matrix(a, b):
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


def box_key(frame, box):
    """Lookup key of a box: frame + coordinates rounded to 1/1000 px."""
    return (int(frame),) + tuple(int(round(float(v) * 1000)) for v in box[:4])


def file_hash(paths):
    import hashlib
    h = hashlib.sha1()
    for p in sorted(paths):
        with open(p, "rb") as fh:
            h.update(os.path.basename(p).encode())
            h.update(fh.read())
    return h.hexdigest()[:12]


def setup_app_import(app_dir, lab_dir, env):
    """Import the app the way main.py runs it (cwd = app/, env flags first)."""
    for k, v in env.items():
        os.environ[k] = str(v)
    os.chdir(app_dir)
    for d in (lab_dir, app_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    # prtreid still calls matplotlib.cm.get_cmap (removed in matplotlib 3.9)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.cm as _cm
    if not hasattr(_cm, "get_cmap"):
        _cm.get_cmap = lambda name=None, lut=None: (
            matplotlib.colormaps.get_cmap(name) if lut is None
            else matplotlib.colormaps.get_cmap(name).resampled(lut))
    import pipeline
    import team_assign
    import team_parity
    if os.environ.get("BENCH_TEST_SHIM"):       # local container tests only
        import bench_testshim
        bench_testshim.apply(team_parity)
    return pipeline, team_parity, team_assign


def load_gt_meta(clip):
    with open(clip["gameinfo"]) as fh:
        return parse_gameinfo(fh.read())