#!/usr/bin/env python3
"""
Standalone football player tracking pipeline
============================================

Detection (Ultralytics YOLO)  ->  BoT-SORT  ->  ReID (appearance matching)

Goal: stable track IDs that survive occlusions and player-to-player
collisions. This is a self-contained test harness -- point it at a video and
your detector weights and it writes an annotated output video with a bounding
box + persistent ID for every player / referee / goalkeeper.

Usage
-----
    python track.py --source match.mp4 --model players.pt

    python track.py --source match.mp4 --model players.pt \
        --output out.mp4 --conf 0.25 --imgsz 1280 --device cpu

Once you're happy with the behaviour here, the same YOLO.track(...) call and
the botsort_reid.yaml config drop straight into the main app.
"""

import argparse
import colorsys
import sys
import tempfile
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import yaml


# --------------------------------------------------------------------------- #
# Tracker config resolution
# --------------------------------------------------------------------------- #
def prepare_tracker_cfg(cfg_path: Path, script_dir: Path) -> str:
    """Load the tracker YAML and, if it references a relative ReID model file
    that exists next to this script, rewrite that path to an absolute one in a
    temp copy. This means `model: reid_resnet50.torchscript` resolves no matter
    which directory you launch from.
    """
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    model = cfg.get("model")
    if model and model != "auto":
        p = Path(model)
        if not p.is_absolute():
            cand = script_dir / model
            if cand.exists():
                cfg["model"] = str(cand.resolve())
            else:
                sys.exit(
                    f"[error] tracker config wants ReID model '{model}' but it was not found.\n"
                    f"        Expected here: {cand}\n"
                    f"        Create it with:  python export_reid.py"
                )
        elif not p.exists():
            sys.exit(f"[error] ReID model not found: {p}")

    tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(cfg, tmp)
    tmp.close()
    return tmp.name


# --------------------------------------------------------------------------- #
# Colours
# --------------------------------------------------------------------------- #
def id_color(track_id: int):
    """A stable, well-spread BGR colour for a given track ID.

    Colouring the box by *ID* (not class) makes ID switches jump out visually:
    if a box suddenly changes colour, the tracker lost that identity.
    """
    h = (int(track_id) * 0.61803398875) % 1.0  # golden-ratio hue hopping
    r, g, b = colorsys.hsv_to_rgb(h, 0.72, 0.98)
    return (int(b * 255), int(g * 255), int(r * 255))  # OpenCV is BGR


def class_tag_color(name: str):
    """A fixed accent colour per role, drawn as a small tag on the label."""
    n = name.lower()
    if "ref" in n:
        return (0, 215, 255)          # amber   -> referee
    if "goal" in n or n == "gk" or "keeper" in n:
        return (255, 200, 0)          # cyan-ish -> goalkeeper
    return (120, 220, 120)            # green    -> outfield player


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def draw_box(frame, xyxy, track_id, label, conf, trail=None):
    x1, y1, x2, y2 = (int(v) for v in xyxy)
    color = id_color(track_id)

    # motion trail (helps you see continuity through an occlusion)
    if trail and len(trail) > 1:
        pts = np.array(trail, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], isClosed=False, color=color,
                      thickness=2, lineType=cv2.LINE_AA)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)

    text = f"#{track_id} {label} {conf:.2f}"
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    ty1 = max(0, y1 - th - base - 4)
    cv2.rectangle(frame, (x1, ty1), (x1 + tw + 8, y1), color, -1)
    cv2.putText(frame, text, (x1 + 4, y1 - base - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)

    # small role tag on the bottom-left of the box
    tag = class_tag_color(label)
    cv2.circle(frame, (x1 + 6, y2 - 6), 5, tag, -1, lineType=cv2.LINE_AA)


def draw_hud(frame, frame_idx, n_tracks, n_unique, fps_now):
    txt = f"frame {frame_idx}  |  tracks {n_tracks}  |  unique IDs {n_unique}  |  {fps_now:4.1f} FPS"
    (tw, th), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (0, 0), (tw + 16, th + base + 10), (0, 0, 0), -1)
    cv2.putText(frame, txt, (8, th + 4), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(
        description="Football detection + BoT-SORT + ReID tracking",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--source", required=True, help="Path to the input video.")
    p.add_argument("--model", required=True, help="Path to the YOLO detector .pt.")
    p.add_argument("--output", default=None,
                   help="Output video path (default: <source>_tracked.mp4).")
    p.add_argument("--reid", choices=["auto", "resnet50"], default="auto",
                   help="Appearance model: 'auto' = YOLO's own features (baseline); "
                        "'resnet50' = ResNet-50 embeddings (run export_reid.py first).")
    p.add_argument("--tracker", default=None,
                   help="Explicit tracker YAML. Overrides --reid. "
                        "(Default picks botsort_reid.yaml or botsort_resnet50.yaml.)")
    p.add_argument("--conf", type=float, default=0.25,
                   help="Detection confidence threshold.")
    p.add_argument("--iou", type=float, default=0.7,
                   help="NMS IoU threshold.")
    p.add_argument("--imgsz", type=int, default=None,
                   help="Inference size. 1280 helps distant players but is slow on CPU; "
                        "leave unset to use the model default (usually 640).")
    p.add_argument("--device", default="cpu",
                   help="'cpu', '0' for CUDA GPU 0, etc.")
    p.add_argument("--classes", type=int, nargs="+", default=None,
                   help="Restrict to these class indices (e.g. --classes 0 1 2).")
    p.add_argument("--vid-stride", type=int, default=1,
                   help="Process every Nth frame. Keep at 1 for best tracking.")
    p.add_argument("--trail-len", type=int, default=30,
                   help="Length of the motion trail per ID (0 to disable).")
    p.add_argument("--show", action="store_true",
                   help="Also display frames in a live window.")
    p.add_argument("--dump", default=None,
                   help="Also write a per-detection store (.npz) with ReID "
                        "embeddings + torso colour, for the offline merge stage "
                        "(offline_merge.py). e.g. --dump tracks.npz")
    p.add_argument("--reid-model", default=None,
                   help="ReID TorchScript used for the --dump embeddings "
                        "(default: reid_resnet50.torchscript next to this script).")
    return p.parse_args()


def main():
    args = parse_args()

    script_dir = Path(__file__).resolve().parent
    if args.tracker:
        base_cfg = Path(args.tracker)
    else:
        name = "botsort_resnet50.yaml" if args.reid == "resnet50" else "botsort_reid.yaml"
        base_cfg = script_dir / name

    src = Path(args.source)
    if not src.exists():
        sys.exit(f"[error] source video not found: {src}")
    if not Path(args.model).exists():
        sys.exit(f"[error] model weights not found: {args.model}")
    if not base_cfg.exists():
        sys.exit(f"[error] tracker config not found: {base_cfg}")

    # Resolve any relative ReID model path to absolute (writes a temp yaml).
    tracker_cfg = prepare_tracker_cfg(base_cfg, script_dir)

    out_path = args.output or str(src.with_name(src.stem + "_tracked.mp4"))

    # Import here so --help works without the (heavy) ultralytics import.
    from ultralytics import YOLO

    print(f"[info] loading detector : {args.model}")
    model = YOLO(args.model)
    names = model.names  # {idx: name}
    print(f"[info] classes          : {names}")
    print(f"[info] tracker config   : {base_cfg.name}  (reid={args.reid})")
    print(f"[info] device           : {args.device}")

    # Probe the source for fps / size so the writer matches the input.
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()
    out_fps = fps / max(1, args.vid_stride)

    # --- optional detection store for the offline merge stage --------------- #
    embedder = None
    dump_rows = None
    if args.dump:
        from reid_embedder import ReIDEmbedder, torso_color_feature, crop_box, COLOR_DIM
        reid_path = Path(args.reid_model) if args.reid_model else script_dir / "reid_resnet50.torchscript"
        print(f"[info] dump store       : {args.dump}  (embedder: {reid_path.name})")
        embedder = ReIDEmbedder(reid_path, device=args.device)
        dump_rows = dict(frame=[], tid=[], cls=[], conf=[], xyxy=[], emb=[], color=[])

    writer = None
    trails = defaultdict(lambda: deque(maxlen=args.trail_len)) if args.trail_len > 0 else None
    seen_ids = set()
    t0 = time.time()
    frame_idx = 0
    last_t = t0

    track_kwargs = dict(
        source=str(src),
        tracker=tracker_cfg,
        persist=True,          # keep tracker state across the streamed frames
        stream=True,           # generator -> constant memory on long videos
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        classes=args.classes,
        vid_stride=args.vid_stride,
        verbose=False,
    )
    if args.imgsz:
        track_kwargs["imgsz"] = args.imgsz

    print(f"[info] tracking {total or '?'} frames ...")
    try:
        for result in model.track(**track_kwargs):
            frame = result.orig_img.copy()
            h, w = frame.shape[:2]

            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(out_path, fourcc, out_fps, (w, h))
                if not writer.isOpened():
                    sys.exit(f"[error] could not open VideoWriter for {out_path}")

            boxes = result.boxes
            n_tracks = 0
            if boxes is not None and boxes.id is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                ids = boxes.id.int().cpu().numpy()
                clss = boxes.cls.int().cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                n_tracks = len(ids)

                for box, tid, cl, cf in zip(xyxy, ids, clss, confs):
                    tid = int(tid)
                    seen_ids.add(tid)
                    label = names.get(int(cl), str(int(cl))) if isinstance(names, dict) else names[int(cl)]
                    trail = None
                    if trails is not None:
                        cx = int((box[0] + box[2]) / 2)
                        cy = int(box[3])  # feet point tracks nicer than centre
                        trails[tid].append((cx, cy))
                        trail = trails[tid]
                    draw_box(frame, box, tid, label, float(cf), trail)

                # Accumulate the detection store (batched ReID per frame).
                if embedder is not None:
                    crops, keep = [], []
                    for j, box in enumerate(xyxy):
                        c = crop_box(result.orig_img, box)
                        if c is not None:
                            crops.append(c)
                            keep.append(j)
                    if crops:
                        embs = embedder.embed_crops(crops)
                        for k, j in enumerate(keep):
                            dump_rows["frame"].append(frame_idx)
                            dump_rows["tid"].append(int(ids[j]))
                            dump_rows["cls"].append(int(clss[j]))
                            dump_rows["conf"].append(float(confs[j]))
                            dump_rows["xyxy"].append(xyxy[j].astype(np.float32))
                            dump_rows["emb"].append(embs[k])
                            dump_rows["color"].append(torso_color_feature(crops[k]))

            # instantaneous FPS
            now = time.time()
            fps_now = 1.0 / max(1e-6, (now - last_t))
            last_t = now

            draw_hud(frame, frame_idx, n_tracks, len(seen_ids), fps_now)
            writer.write(frame)

            if args.show:
                cv2.imshow("tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[info] quit requested")
                    break

            frame_idx += 1
            if total and frame_idx % 50 == 0:
                pct = 100.0 * frame_idx / max(1, total // args.vid_stride)
                print(f"    {frame_idx} frames  ({pct:4.1f}%)  unique IDs so far: {len(seen_ids)}")
    finally:
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    # Persist the detection store for Stage 2 (offline_merge.py).
    if dump_rows is not None and dump_rows["frame"]:
        from tracklets import save_store
        names_map = {int(k): v for k, v in names.items()} if isinstance(names, dict) \
            else {i: n for i, n in enumerate(names)}
        n = len(dump_rows["frame"])
        meta = dict(fps=out_fps, width=w, height=h, names=names_map,
                    source=str(src), n_detections=n, reid_dim=int(embedder.dim))
        interp = np.zeros(n, dtype=np.uint8)
        store_path, meta_path = save_store(
            args.dump, dump_rows["frame"], dump_rows["tid"], dump_rows["cls"],
            dump_rows["conf"], dump_rows["xyxy"], dump_rows["emb"],
            dump_rows["color"], interp, meta)
        print(f"[dump] wrote {n} detections to {store_path}  (+ {meta_path.name})")

    dt = time.time() - t0
    print("-" * 60)
    print(f"[done] wrote {frame_idx} frames to {out_path}")
    print(f"[done] elapsed {dt:.1f}s  ({frame_idx / max(1e-6, dt):.2f} FPS avg)")
    print(f"[done] total distinct IDs created: {len(seen_ids)}")
    print("        (for a fixed set of players, fewer distinct IDs = fewer")
    print("         ID switches = better tracking.)")
    if dump_rows is not None:
        print(f"[next] offline merge:  python offline_merge.py --store {args.dump}")


if __name__ == "__main__":
    main()