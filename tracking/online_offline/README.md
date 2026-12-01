# Football tracking — occlusion-robust player IDs

A standalone, two-stage tracking harness. The point of the second stage is the
thing the blueprint calls out: **online-tracker tuning alone will not keep IDs
through occlusion — you need offline tracklet association.** This repo now has
both stages.

```
 Stage 1  (online)                         Stage 2  (offline)
 ────────────────────────                  ──────────────────────────────────
 YOLO detect                               (a) split contaminated tracklets
   → BoT-SORT + ResNet-50 ReID             (5) cluster teams (jersey colour)
   → short tracklets (break at occlusion)  (c) merge fragments of same player
   → dump per-detection store              (d) interpolate across the gap
                                           → stable global IDs
```

## Install

```bash
pip install -r requirements.txt
python export_reid.py          # builds reid_resnet50.torchscript (needs internet once)
```

## Run the whole thing

```bash
python run_pipeline.py --source match.mp4 --model football_player_detection_yolov26l.pt --reid resnet50
```

That produces:

| file | what it is |
|------|------------|
| `match_tracked.mp4`        | Stage 1 online IDs — watch them **break** at occlusions |
| `tracks.npz` (+`.meta.json`)| per-detection store (boxes, embeddings, colour) |
| `tracks_merged.npz`        | stable global IDs after offline association |
| `tracks_merged_render.mp4` | Stage 2 IDs on the video — the payoff |

Compare the two videos: a box colour that now **stays with the player through a
collision** is an ID the offline stage recovered.

## Run the stages by hand

```bash
# Stage 1 — track and dump the store (add --dump to the tracker you already had)
python track.py --source match.mp4 --model football_player_detection_yolov26l.pt \
    --reid resnet50 --dump tracks.npz

# Stage 2 — offline association
python offline_merge.py --store tracks.npz            # writes tracks_merged.npz
python render_tracks.py --store tracks_merged.npz --source match.mp4
```

## Tuning the merge (important)

Appearance thresholds depend on your footage and ReID weights, so **measure
before you set them**:

```bash
python offline_merge.py --store tracks.npz --dry-run
```

This prints the distribution of candidate-pair distances. You want a
`--merge-thresh` sitting in the valley between the "same player" cluster (low)
and the "different player" cluster (high).

> **Important reality check for same-kit teams.** With ImageNet ResNet-50
> embeddings, same-team players are *not* separable by appearance — the
> candidate-distance histogram is one flat blob with no valley (verified on the
> test clip: same-team pair distances were 0.12–0.29 whether same or different
> player). When that's the case, appearance cannot drive the merge, so the
> defaults are deliberately **precision-first**: a tight `--merge-thresh`, a
> short `--max-gap`, and above all a hard **absolute** `--max-jump` cap so two
> distant same-kit players are never glued into one ID (which is what reads as a
> "swap"). Motion, not appearance, is doing the discriminating here.

```bash
# precision-first defaults already applied; loosen only if you UNDER-merge
python offline_merge.py --store tracks.npz
```

Key knobs (all have `--help`):

- `--merge-thresh`  max appearance distance to link two fragments. Lower = stricter (fewer wrong merges / swaps, more leftover fragments). Default 0.22.
- `--max-jump`      **absolute** cap (px) on how far a player may be across a gap, regardless of gap length. This is what kills full-pitch teleport merges. Default ≈12% of frame width.
- `--max-gap`       longest gap (frames) a single link may bridge. Default 60. Raise for long off-ball occlusions (but risk wrong merges).
- `--max-speed`     feet-point speed cap (px/frame) for a plausible link. Default 90. Raise for heavy camera pans.
- `--split-dist`    cosine distance at which a single tracklet is cut because it jumped identity. Lower = split more aggressively.
- `--alpha`         blend of global mean-vector vs local pairwise-max similarity (0..1).

**If you still see swaps** they are almost certainly same-team players swapped
*by the online tracker at the moment they cross* — appearance-based offline
merge cannot undo those (identical kits). The real fixes are jersey-number OCR
(step b, the strongest same-kit cue) and/or pitch-homography motion constraints.
See "Not in this MVP" below.

## Why the two stages

The online tracker is deliberately left free to fragment (that's cheap and
robust). The offline stage is where identity is recovered, using three cues in
priority order:

1. **Team gate** — tracklets are clustered into team A / B by jersey colour
   (goalkeeper and referee come from the detector class). Cross-team merges are
   *forbidden*. This alone kills a large class of ID swaps and is the cheapest win.
2. **Appearance** — a fragment pair is scored by both its mean-embedding cosine
   distance (global) and its best crop-pair similarities (local), so a player who
   was blurry for most of one fragment can still be recognised from a few clear crops.
3. **Space/time plausibility** — two fragments may only be merged if they never
   share a frame and a player could physically move from one to the other in the gap.

## Files

| file | role |
|------|------|
| `track.py`           | Stage 1: YOLO → BoT-SORT → ReID, annotated video, `--dump` store |
| `export_reid.py`     | builds the ResNet-50 embedder (`reid_resnet50.torchscript`) |
| `reid_embedder.py`   | crop → 2048-d embedding + torso colour feature (used by `--dump`) |
| `tracklets.py`       | the per-detection store format + Tracklet objects |
| `offline_merge.py`   | Stage 2: split → team → merge → interpolate |
| `render_tracks.py`   | draw a store (raw or merged) onto its source video |
| `run_pipeline.py`    | one command: track → merge → render |
| `botsort_resnet50.yaml` / `botsort_reid.yaml` | tuned tracker configs |

## Not in this MVP (next wins, per the blueprint)

- **Jersey-number OCR** (PARSeq / EasyOCR) — the strongest identity cue for
  same-kit teammates; merge two fragments with the same confident number. Biggest
  remaining accuracy gain, most work.
- **Pitch homography + real-world motion constraints** — tighter, pan-invariant
  motion gating than the pixel-speed cap used here.
