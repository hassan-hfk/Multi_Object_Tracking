#!/usr/bin/env python3
"""
Tracklet store: the shared data format between Stage 1 and Stage 2
=================================================================

Stage 1 (`track.py --dump`) writes a per-detection store; Stage 2
(`offline_merge.py`) reads it, rewrites the track IDs, and writes a merged
store; `render_tracks.py` reads either one back to draw a video.

Store = one `.npz` (arrays) + one `meta.json` (fps / size / class names).

Per-detection columns (row i is one detected box in one frame):
    frame  (N,)      int32   frame index
    tid    (N,)      int64   track id (online id in the raw store,
                             stable global id in the merged store)
    cls    (N,)      int32   detector class index
    conf   (N,)      float32 detection confidence (0.0 for interpolated rows)
    xyxy   (N,4)     float32 box in pixels
    emb    (N,D)     float32 L2-normalized ReID embedding (NaN if interpolated)
    color  (N,C)     float32 torso colour feature
    interp (N,)      uint8   1 if this row was created by gap interpolation
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- #
# Store IO
# --------------------------------------------------------------------------- #
def save_store(path, frame, tid, cls, conf, xyxy, emb, color, interp, meta):
    path = Path(path)
    np.savez_compressed(
        path,
        frame=np.asarray(frame, dtype=np.int32),
        tid=np.asarray(tid, dtype=np.int64),
        cls=np.asarray(cls, dtype=np.int32),
        conf=np.asarray(conf, dtype=np.float32),
        xyxy=np.asarray(xyxy, dtype=np.float32).reshape(-1, 4),
        emb=np.asarray(emb, dtype=np.float32),
        color=np.asarray(color, dtype=np.float32),
        interp=np.asarray(interp, dtype=np.uint8),
    )
    meta_path = path.with_suffix(".meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return path, meta_path


def load_store(path):
    path = Path(path)
    z = np.load(path, allow_pickle=False)
    store = {k: z[k] for k in z.files}
    meta_path = path.with_suffix(".meta.json")
    meta = {}
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        # JSON keys are strings; normalize the class-name map back to int keys.
        if "names" in meta and isinstance(meta["names"], dict):
            meta["names"] = {int(k): v for k, v in meta["names"].items()}
    return store, meta


# --------------------------------------------------------------------------- #
# Tracklet objects
# --------------------------------------------------------------------------- #
@dataclass
class Tracklet:
    """A contiguous fragment: all detections that shared one track id
    (possibly a sub-fragment after splitting). `rows` indexes into the store
    arrays, sorted by frame."""
    tid: int
    rows: np.ndarray                      # int indices into the store arrays
    frames: np.ndarray                    # frame index per row (sorted)
    team: int = -1                        # filled in by team clustering
    role: str = "player"                  # player / goalkeeper / referee

    @property
    def start(self) -> int:
        return int(self.frames[0])

    @property
    def end(self) -> int:
        return int(self.frames[-1])

    @property
    def n(self) -> int:
        return len(self.rows)

    def frame_set(self) -> set:
        return set(int(f) for f in self.frames)


def build_tracklets(store):
    """Group the store into one Tracklet per track id, rows sorted by frame."""
    tid = store["tid"]
    frame = store["frame"]
    out = []
    for t in np.unique(tid):
        rows = np.where(tid == t)[0]
        order = np.argsort(frame[rows])
        rows = rows[order]
        out.append(Tracklet(tid=int(t), rows=rows, frames=frame[rows]))
    return out


def temporal_overlap(a_frames: set, b_frames: set) -> int:
    """Number of shared frames between two frame sets (0 => never coexist)."""
    return len(a_frames & b_frames)
