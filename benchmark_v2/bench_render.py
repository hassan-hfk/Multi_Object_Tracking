"""
bench_render.py: evidence images for ID-change events.

  events/<event_id>.jpg   a strip of crops before / at / after the change:
                          GT boxes thin white ("GT 7 #10 L"), predicted boxes
                          coloured by ID; the GT player of the event in
                          yellow, the ID before in green, the ID after in red.
  videos/<event_id>.mp4   a short annotated clip, for the worst events only.
"""
import os
import shutil
import subprocess

import cv2
import numpy as np

from bench_common import ROLE_NAME

KIND_ORDER = {"swap": 0, "id_taken": 1, "id_switch": 2, "new_id": 3}
SIDE = {0: "L", 1: "R", -1: ""}


def _color(i):
    rng = np.random.RandomState(int(i) * 7919 % (2 ** 31))
    c = rng.randint(60, 255, 3)
    return int(c[0]), int(c[1]), int(c[2])


def _frame(clip, f, cache):
    if f in cache:
        return cache[f]
    p = clip["img_pattern"] % (f + 1)
    im = cv2.imread(p)
    if im is None:          # fall back to the video
        cap = cv2.VideoCapture(clip["avi"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        cap.release()
        im = im if ok else np.zeros((clip["height"], clip["width"], 3), np.uint8)
    if len(cache) > 64:
        cache.clear()
    cache[f] = im
    return im


def _label(im, x, y, text, color, scale=0.45):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(max(0, x)), int(max(th + 2, y))
    cv2.rectangle(im, (x, y - th - 3), (x + tw + 2, y + 1), (0, 0, 0), -1)
    cv2.putText(im, text, (x + 1, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _draw(im, f, G, P, info, ev, scale_txt=0.45):
    g = G[f]
    for r in g:
        role = ROLE_NAME.get(int(r[6]), "?")
        if role not in ("player", "goalkeeper", "referee"):
            continue
        gid = int(r[1])
        meta = info.get(gid, {})
        x1, y1, x2, y2 = map(int, r[2:6])
        me = gid == ev["gt_id"]
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 255) if me else (235, 235, 235), 3 if me else 1)
        tag = f"GT{gid}" + (f" #{meta.get('jersey')}" if str(meta.get("jersey", "")).isdigit() else "") \
            + (" " + SIDE.get(meta.get("side", -1), "") if role != "referee" else " ref")
        _label(im, x1, y2 + 14, tag, (0, 255, 255) if me else (235, 235, 235), scale_txt)
    for r in P[f]:
        pid = int(r[0])
        x1, y1, x2, y2 = map(int, r[1:5])
        if pid == ev["pred_before"]:
            col, th = (60, 220, 60), 3
        elif pid == ev["pred_after"]:
            col, th = (40, 40, 255), 3
        else:
            col, th = _color(pid), 1
        cv2.rectangle(im, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), col, th)
        _label(im, x1, y1 - 3, f"ID {pid}", col, scale_txt)


def _crop_box(G, ev, frames, W, H, min_w=260):
    xs, ys = [], []
    for f in frames:
        for r in G[f]:
            if int(r[1]) in (ev["gt_id"], ev.get("contact_gt") or -1, ev.get("nearest_other_gt") or -1):
                xs += [r[2], r[4]]
                ys += [r[3], r[5]]
    if not xs:
        cx, cy, w, h = W / 2, H / 2, W / 3, H / 3
    else:
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        bh = max(y2 - y1, 40)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w = max(x2 - x1 + 1.2 * bh, min_w)
        h = max(y2 - y1 + 0.8 * bh, w * 0.75)
        w = max(w, h * 0.75)
    x1 = int(np.clip(cx - w / 2, 0, max(0, W - w)))
    y1 = int(np.clip(cy - h / 2, 0, max(0, H - h)))
    return x1, y1, int(min(W, x1 + w)), int(min(H, y1 + h))


def event_strip(clip, ev, G, P, info, out_path, tile_h=300):
    n = len(G)
    a, b = int(ev["last_frame_old_id"]), int(ev["frame"])
    picks = [a - 12, a, (a + b) // 2 if b - a > 2 else None, b, b + 6, b + 18]
    picks = sorted({int(np.clip(f, 0, n - 1)) for f in picks if f is not None})
    W, H = clip["width"], clip["height"]
    x1, y1, x2, y2 = _crop_box(G, ev, picks, W, H)
    cache, tiles = {}, []
    for f in picks:
        im = _frame(clip, f, cache).copy()
        _draw(im, f, G, P, info, ev)
        crop = im[y1:y2, x1:x2]
        s = tile_h / max(crop.shape[0], 1)
        t = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), tile_h), interpolation=cv2.INTER_AREA)
        tag = "before" if f < a else ("last old" if f == a else ("CHANGE" if f == b else ("gap" if f < b else "after")))
        _label(t, 4, 18, f"f{f} {tag}", (255, 255, 255), 0.55)
        tiles.append(t)
        tiles.append(np.full((tile_h, 4, 3), 30, np.uint8))
    strip = np.hstack(tiles[:-1])
    head = np.full((48, strip.shape[1], 3), 25, np.uint8)
    txt1 = (f"{ev['event_id']}  {ev['variant']}  GT{ev['gt_id']} ({ev['role']}"
            f"{' #' + str(ev['jersey']) if str(ev.get('jersey', '')).isdigit() else ''})"
            f"  ID {ev['pred_before']} -> {ev['pred_after']}  [{ev['kind']}]")
    txt2 = (f"cause: {ev['cause']}   gap {ev['gap_frames']} fr   contact IoU {ev['contact_iou']}"
            f"   nearest {ev['nearest_dist_m'] if ev['nearest_dist_m'] is not None else '?'} m"
            f"   green = ID before, red = ID after, yellow = GT player")
    _label(head, 6, 20, txt1, (255, 255, 255), 0.5)
    _label(head, 6, 42, txt2, (200, 200, 200), 0.45)
    out = np.vstack([head, strip])
    if out.shape[1] > 2400:
        s = 2400 / out.shape[1]
        out = cv2.resize(out, (2400, int(out.shape[0] * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(out_path, out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out_path


def event_video(clip, ev, G, P, info, out_path, pad=25, max_w=960):
    n = len(G)
    a, b = int(ev["last_frame_old_id"]), int(ev["frame"])
    frames = list(range(max(0, a - pad), min(n, b + pad + 1)))
    W, H = clip["width"], clip["height"]
    x1, y1, x2, y2 = _crop_box(G, ev, frames[:: max(1, len(frames) // 8)], W, H, min_w=480)
    w, h = x2 - x1, y2 - y1
    s = min(1.0, max_w / max(w, 1))
    ow, oh = int(w * s) // 2 * 2, int(h * s) // 2 * 2
    exe = shutil.which("ffmpeg")
    if exe is None:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = None
    cache = {}
    if exe:
        p = subprocess.Popen([exe, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                              "-s", f"{ow}x{oh}", "-r", str(clip["fps"]), "-i", "-",
                              "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                              "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path],
                             stdin=subprocess.PIPE)
        write = lambda im: p.stdin.write(im.tobytes())
    else:
        vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), clip["fps"], (ow, oh))
        write = vw.write
    for f in frames:
        im = _frame(clip, f, cache).copy()
        _draw(im, f, G, P, info, ev, 0.6)
        crop = cv2.resize(im[y1:y2, x1:x2], (ow, oh), interpolation=cv2.INTER_AREA)
        tag = "CHANGE" if f == b else ""
        _label(crop, 6, 22, f"{ev['variant']} f{f} {tag}", (255, 255, 255), 0.6)
        write(crop)
    if exe:
        p.stdin.close()
        p.wait()
    else:
        vw.release()
    return out_path


def render_clip(cfg, clip, out_dir, ev, G, Pv, info):
    """Strips for the first EVENT_STRIPS_PER_CLIP events of each STRIP_VARIANTS
    variant (swaps first), videos for the WORST_VIDEOS_PER_CLIP worst ones."""
    import pandas as pd
    if ev is None or len(ev) == 0:
        return {"strips": 0, "videos": 0}
    ev_dir = os.path.join(out_dir, "events")
    vid_dir = os.path.join(out_dir, "videos")
    os.makedirs(ev_dir, exist_ok=True)
    n_s = n_v = 0
    cap = int(cfg.get("EVENT_STRIPS_PER_CLIP", 30))
    for v in cfg.get("STRIP_VARIANTS", []):
        if v not in Pv:
            continue
        sub = ev[ev["variant"] == v].copy()
        if not len(sub):
            continue
        sub["_k"] = sub["kind"].map(KIND_ORDER).fillna(9)
        sub = sub.sort_values(["_k", "frame"])
        for _, r in sub.head(cap).iterrows():
            try:
                event_strip(clip, r.to_dict(), G, Pv[v], info, os.path.join(ev_dir, f"{r['event_id']}.jpg"))
                n_s += 1
            except Exception as e:
                print("strip failed", r["event_id"], repr(e))
    nv = int(cfg.get("WORST_VIDEOS_PER_CLIP", 3))
    for v in (cfg.get("VIDEO_VARIANTS", []) if nv > 0 else []):
        sub = ev[ev["variant"] == v].copy() if v in Pv else ev.iloc[:0]
        if len(sub):
            os.makedirs(vid_dir, exist_ok=True)
            sub["_k"] = sub["kind"].map(KIND_ORDER).fillna(9)
            sub = sub.sort_values(["_k", "gap_frames", "frame"])
            for _, r in sub.head(nv).iterrows():
                try:
                    event_video(clip, r.to_dict(), G, Pv[v], info, os.path.join(vid_dir, f"{r['event_id']}.mp4"))
                    n_v += 1
                except Exception as e:
                    print("video failed", r["event_id"], repr(e))
    return {"strips": n_s, "videos": n_v}