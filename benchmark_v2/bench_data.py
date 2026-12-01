"""
bench_data.py: SoccerNet-Tracking 2023 download, deterministic clip choice,
extraction and the per-clip video the app reads.

The app reads a video file (cv2.VideoCapture), so each clip's JPEG frames are
wrapped, without re-encoding, in an MJPEG .avi at the clip's frame rate (no
quality loss; OpenCV's video reader decodes them). Every later step that needs
pixels (embeddings, cuts) reads the same .avi, so all of them see the frames
the app saw.
"""
import glob
import json
import os
import random
import shutil
import subprocess
import time
import zipfile
from collections import defaultdict

import numpy as np

from bench_common import (RECORDINGS, atomic_write_json, event_group, load_gt, log,
                          parse_gameinfo, parse_seqinfo)


def clip_finished(cfg, cid):
    """v2: a clip is finished when every recording's CPU part is done"""
    return all(os.path.isfile(os.path.join(cfg["RESULTS"], "clips", r, cid, "done.json"))
               for r in cfg.get("RECORDINGS_RUN", RECORDINGS))

PRIORITY_GROUPS = ("corner", "free-kick", "goal", "penalty")


# ── download ─────────────────────────────────────────────────────────────────
def find_local_sequences(roots):
    """Already-extracted SoccerNet sequences (e.g. a Kaggle dataset you attached)."""
    seqs = {}
    for root in roots:
        if not os.path.isdir(root):
            continue
        for p in glob.glob(os.path.join(root, "**", "seqinfo.ini"), recursive=True):
            d = os.path.dirname(p)
            if os.path.isfile(os.path.join(d, "gt", "gt.txt")) and os.path.isdir(os.path.join(d, "img1")):
                seqs.setdefault(os.path.basename(d), d)
    return seqs


def find_zip(data_root, split):
    for p in glob.glob(os.path.join(data_root, "**", f"{split}.zip"), recursive=True):
        if zipfile.is_zipfile(p):
            return p
    return None


def download_split(data_root, split="train", tries=4):
    """SoccerNet pip package (Hugging Face SoccerNet/SN-Tracking-2023, public),
    falling back to huggingface_hub directly. Resumable: re-running continues."""
    z = find_zip(data_root, split)
    if z:
        log(f"have {z} ({os.path.getsize(z) / 1e9:.1f} GB)")
        return z
    last = None
    for attempt in range(tries):
        try:
            from SoccerNet.Downloader import SoccerNetDownloader
            log(f"SoccerNetDownloader: tracking-2023 {split} -> {data_root} (attempt {attempt + 1})")
            SoccerNetDownloader(LocalDirectory=data_root).downloadDataTask(task="tracking-2023", split=[split])
            z = find_zip(data_root, split)
            if z:
                return z
        except Exception as e:
            last = e
            log("  SoccerNet downloader failed:", repr(e)[:300])
        try:
            from huggingface_hub import hf_hub_download, list_repo_files
            files = list_repo_files("SoccerNet/SN-Tracking-2023", repo_type="dataset")
            cand = [f for f in files if os.path.basename(f) == f"{split}.zip"]
            log(f"huggingface_hub: {cand}")
            for f in cand:
                p = hf_hub_download("SoccerNet/SN-Tracking-2023", f, repo_type="dataset",
                                    local_dir=os.path.join(data_root, "tracking-2023"))
                if zipfile.is_zipfile(p):
                    return p
        except Exception as e:
            last = e
            log("  huggingface_hub failed:", repr(e)[:300])
        if attempt >= 1:
            try:     # SoccerNet's older mirror (KAUST drive), still served for tracking-2023
                from SoccerNet.Downloader import SoccerNetDownloader
                log("SoccerNetDownloader: trying the EXRCSDrive mirror")
                SoccerNetDownloader(LocalDirectory=data_root).downloadDataTask(
                    task="tracking-2023", split=[split], source="EXRCSDrive")
                z = find_zip(data_root, split)
                if z and zipfile.is_zipfile(z):
                    return z
            except Exception as e:
                last = e
                log("  EXRCSDrive failed:", repr(e)[:300])
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"could not download SoccerNet tracking-2023 {split}: {last!r}. "
                       "Check that Internet is ON in the notebook settings.")


def sequences_in_zip(zpath):
    """{seq name: prefix inside the zip} plus their gameinfo/seqinfo text."""
    out = {}
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
        for nme in names:
            if nme.endswith("seqinfo.ini"):
                prefix = nme[: -len("seqinfo.ini")]
                seq = os.path.basename(prefix.rstrip("/"))
                gi = prefix + "gameinfo.ini"
                out[seq] = {"prefix": prefix,
                            "seqinfo": zf.read(nme).decode("utf-8", "replace"),
                            "gameinfo": zf.read(gi).decode("utf-8", "replace") if gi in names else ""}
    return out


# ── selection ────────────────────────────────────────────────────────────────
def select_clips(seq_meta, n, seed, priority=PRIORITY_GROUPS, picks_priority=2):
    """Deterministic stratified choice: round robin over event groups, set
    pieces and goals first and twice per round, other groups once."""
    groups = defaultdict(list)
    for seq in sorted(seq_meta):
        groups[event_group(seq_meta[seq]["event"])].append(seq)
    sizes = {g: len(v) for g, v in groups.items()}
    rng = random.Random(seed)
    for g in sorted(groups):
        rng.shuffle(groups[g])
    order = [g for g in priority if g in groups] + sorted(
        (g for g in groups if g not in priority), key=lambda g: (-len(groups[g]), g))
    picked = []
    while len(picked) < n and any(groups[g] for g in order):
        for g in order:
            for _ in range(picks_priority if g in priority else 1):
                if groups[g] and len(picked) < n:
                    picked.append(groups[g].pop())
    return picked, sizes


# ── per clip ─────────────────────────────────────────────────────────────────
def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def make_avi(seq_dir, info, out_path):
    """JPEG frames -> MJPEG .avi, stream copy (no re-encode)."""
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 1000:
        return out_path
    exe = ffmpeg_exe()
    if exe is None:
        raise RuntimeError("ffmpeg not found (pip install imageio-ffmpeg)")
    pattern = os.path.join(seq_dir, info["im_dir"], "%06d" + info["im_ext"])
    tmp = out_path + ".tmp.avi"
    cmd = [exe, "-v", "error", "-y", "-framerate", str(info["fps"]), "-start_number", "1",
           "-i", pattern, "-c:v", "copy", "-an", tmp]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ffmpeg failed for {seq_dir}: {r.stderr[-800:]}")
    os.replace(tmp, out_path)
    return out_path


def prepare_clip(seq, seq_dir, work_dir):
    """Clip record the workers use: frames, GT array, video, metadata."""
    os.makedirs(work_dir, exist_ok=True)
    info = parse_seqinfo(open(os.path.join(seq_dir, "seqinfo.ini")).read())
    gi_path = os.path.join(seq_dir, "gameinfo.ini")
    gtext = open(gi_path).read() if os.path.isfile(gi_path) else ""
    meta = parse_gameinfo(gtext)
    if not gtext:
        gi_path = os.path.join(work_dir, "gameinfo.ini")
        open(gi_path, "w").write("[Sequence]\n")
    imgs = sorted(glob.glob(os.path.join(seq_dir, info["im_dir"], "*" + info["im_ext"])))
    n = len(imgs)
    if info["n_frames"] and n != info["n_frames"]:
        log(f"  {seq}: seqinfo says {info['n_frames']} frames, found {n} images")
    gt = load_gt(seq_dir, meta)
    gt = gt[(gt[:, 0] >= 0) & (gt[:, 0] < n)]
    gt_npy = os.path.join(work_dir, "gt.npy")
    np.save(gt_npy, gt)
    avi = make_avi(seq_dir, info, os.path.join(work_dir, f"{seq}.avi"))
    roles = {}
    for t in meta["tracks"].values():
        roles[t["role"]] = roles.get(t["role"], 0) + 1
    return {"id": seq, "seq_dir": seq_dir, "avi": avi, "gt_npy": gt_npy, "gameinfo": gi_path,
            "fps": float(info["fps"]), "width": int(info["width"]), "height": int(info["height"]),
            "n_frames": n, "img_pattern": os.path.join(seq_dir, info["im_dir"], "%06d" + info["im_ext"]),
            "event": meta["event"], "event_group": event_group(meta["event"]),
            "n_gt_tracks": len(meta["tracks"]), "gt_roles": roles}


def extract(zpath, prefix_map, seqs, dest):
    """Extract only the chosen sequences."""
    out = {}
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
        for seq in seqs:
            pre = prefix_map[seq]
            target = os.path.join(dest, seq)
            done = os.path.join(target, ".extracted")
            if not os.path.exists(done):
                members = [m for m in names if m.startswith(pre) and not m.endswith("/")]
                for m in members:
                    rel = m[len(pre):]
                    p = os.path.join(target, rel)
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    with zf.open(m) as src, open(p, "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
                open(done, "w").write("ok")
            out[seq] = target
    return out


def prepare_dataset(cfg):
    """Download (or find), choose the clips, extract, build per-clip inputs.
    Writes results/clip_list.json and returns the clip list."""
    data_root = cfg["DATA_ROOT"]
    os.makedirs(data_root, exist_ok=True)
    split = cfg.get("SPLIT", "train")
    batch = int(cfg.get("BATCH", 1))
    bsize = int(cfg.get("BATCH_SIZE", cfg.get("N_CLIPS", 20)))
    if batch < 1 or bsize < 1:
        raise ValueError(f"BATCH and BATCH_SIZE must be 1 or more (got {batch}, {bsize})")
    # resume: keep the clip list of an earlier run with the same settings, and
    # skip the download when every clip of it is already finished
    prev_path = os.path.join(cfg["RESULTS"], "clip_list.json")
    prev = None
    if os.path.isfile(prev_path):
        try:
            prev = json.load(open(prev_path))
        except Exception:
            prev = None
    if prev and prev.get("seed") == cfg["SEED"] and prev.get("split") == split \
            and prev.get("batch", 1) == batch and prev.get("batch_size", len(prev.get("clips", []))) == bsize \
            and not cfg.get("CLIP_IDS"):
        todo = [c for c in prev["clips"] if not clip_finished(cfg, c["id"])]
        if not todo:
            log(f"all {len(prev['clips'])} clips of the earlier run are finished: no download needed")
            return prev["clips"]
        if all(os.path.isfile(c.get("avi", "")) and os.path.isfile(c.get("gt_npy", "")) for c in todo):
            log(f"{len(todo)} unfinished clips are already prepared on disk: no download needed")
            return prev["clips"]
        cfg = dict(cfg, CLIP_IDS=[c["id"] for c in prev["clips"]])
        log(f"resuming the earlier clip list: {len(todo)} of {len(prev['clips'])} clips still to do")
    local = find_local_sequences(cfg.get("LOCAL_DATA_ROOTS", []))
    if local and cfg.get("USE_ATTACHED_DATA", True):
        log(f"using {len(local)} already-extracted SoccerNet sequences found under {cfg.get('LOCAL_DATA_ROOTS')}")
        seq_meta = {}
        for s, d in local.items():
            gi = os.path.join(d, "gameinfo.ini")
            seq_meta[s] = {"event": parse_gameinfo(open(gi).read())["event"] if os.path.isfile(gi) else "unknown",
                           "dir": d}
        zpath = None
    else:
        zpath = download_split(data_root, split)
        log(f"reading the clip list from {zpath}")
        inzip = sequences_in_zip(zpath)
        seq_meta = {s: {"event": parse_gameinfo(v["gameinfo"])["event"], "prefix": v["prefix"]}
                    for s, v in inzip.items()}
    if not seq_meta:
        raise RuntimeError("no SoccerNet sequences found")
    # one fixed order of every clip (stratified by event type); batch k = clips
    # (k-1)*BATCH_SIZE+1 .. k*BATCH_SIZE of it, so batches never overlap
    full_order, group_sizes = select_clips(seq_meta, len(seq_meta), int(cfg["SEED"]))
    n_batches = -(-len(full_order) // bsize)
    chosen = full_order[(batch - 1) * bsize: batch * bsize]
    if cfg.get("CLIP_IDS"):
        chosen = [c for c in cfg["CLIP_IDS"] if c in seq_meta]
    if not chosen:
        raise ValueError(f"BATCH = {batch} is past the end: {split} has {len(full_order)} clips, "
                         f"so with BATCH_SIZE = {bsize} there are {n_batches} batches (1-{n_batches})")
    log(f"{len(seq_meta)} sequences in {split}; event groups {group_sizes}")
    log(f"batch {batch} of {n_batches}: clips {(batch - 1) * bsize + 1}-{(batch - 1) * bsize + len(chosen)} "
        f"of the fixed order")
    log(f"chosen ({len(chosen)}): " + ", ".join(f"{s} [{seq_meta[s]['event']}]" for s in chosen))
    prev_rec = {c["id"]: c for c in (prev or {}).get("clips", [])}
    finished = {s for s in chosen if s in prev_rec and clip_finished(cfg, s)}
    todo = [s for s in chosen if s not in finished]
    if zpath:
        dirs = extract(zpath, {s: seq_meta[s]["prefix"] for s in todo}, todo,
                       os.path.join(data_root, "extracted", split))
    else:
        dirs = {s: seq_meta[s]["dir"] for s in todo}
    clips = []
    for s in chosen:
        if s in finished:
            c = dict(prev_rec[s])
            c["selection_rank"] = len(clips)
            clips.append(c)
            log(f"  {s}: finished in an earlier run")
            continue
        c = prepare_clip(s, dirs[s], os.path.join(data_root, "work", s))
        c["selection_rank"] = len(clips)
        clips.append(c)
        log(f"  {s}: {c['n_frames']} frames {c['width']}x{c['height']} @ {c['fps']} fps, "
            f"{c['n_gt_tracks']} GT tracks {c['gt_roles']}, event {c['event']}")
    if zpath and not cfg.get("KEEP_ZIP", False):
        try:
            os.remove(zpath)
            log(f"deleted {zpath} (KEEP_ZIP = False) to free disk")
        except OSError:
            pass
    sel = {"split": split, "seed": cfg["SEED"], "batch": batch, "batch_size": bsize,
           "n_batches": n_batches, "full_order": full_order, "n_available": len(seq_meta),
           "event_group_sizes": group_sizes,
           "all_sequences": {s: m["event"] for s, m in sorted(seq_meta.items())},
           "clips": clips}
    atomic_write_json(os.path.join(cfg["RESULTS"], "clip_list.json"), sel)
    return clips