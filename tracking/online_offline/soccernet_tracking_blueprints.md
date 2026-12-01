# Blueprint: Replicate SoccerNet-style Tracking (occlusion-robust ID re-assignment)

Goal: stable player IDs that survive occlusion/collision. Detector = existing YOLO (player/ref/gk).
Runtime baseline so far: CPU (slow); GPU strongly preferred for ReID + OCR.

## Core principle
SoccerNet-winning tracking = **two stages**:
1. **Online tracking** → produces short tracklets (IDs still break at occlusions — expected).
2. **Offline tracklet association** → stitches fragments of the same player back together.
Stage 2 is what delivers occlusion re-ID. It took SoccerNet GSR from ~43 → ~64 GS-HOTA
(~90% reduction in tracklet count). Do NOT expect online-tracker tuning alone to fix this.

## Pipeline to build (fresh, standalone)

### 1. Detection
- Ultralytics YOLO `.pt` (player / referee / goalkeeper). Already have this.

### 2. Online tracker → tracklets
- BoT-SORT or StrongSORT with ReID embeddings (boxmot, or custom).
- Output per detection: frame_idx, bbox, track_id, appearance embedding, conf, class.
- A "tracklet" = all detections sharing a track_id (a contiguous fragment).
- Keep track_buffer modest; don't over-tune. Fragmentation here is OK.

### 3. ReID model (appearance embeddings)
- ResNet-50 or OSNet trained with **triplet loss** on person/player crops
  (torchreid market1501/msmt17 weights, or PRTReID from sn-gamestate).
- Crop preprocessing: 256x128, ImageNet normalization. L2-normalize embeddings.
- Store one embedding per detection; also compute a per-tracklet **mean** embedding.

### 4. Offline tracklet association  ← the key stage
Order matters:
  a. **Split** tracklets that contain >1 identity (detect big appearance jumps within a tracklet).
  b. **Jersey-number merge**: OCR each player crop (PARSeq / MMOCR / EasyOCR). Merge two
     tracklets with the same confident jersey number if temporally non-overlapping and
     spatially plausible. Strongest cue for same-kit teammates — appearance alone cannot
     separate identical kits.
  c. **ReID appearance merge** for tracklets lacking jersey: build cosine-similarity matrix
     between tracklets using BOTH:
       - mean-vector cosine distance (global), and
       - pairwise max similarity across all crop pairs (local).
     Merge when above threshold AND temporally non-overlapping AND motion-plausible.
     (SoccerNet used hierarchical clustering, cut threshold ~0.15 on distance.)
  d. **Interpolate** short gaps (linear) so the merged track is continuous through occlusion.

### 5. Team / role assignment
- Cluster tracklet embeddings (k-means or DBSCAN) → team A, team B, GK-left, GK-right, referee.
- Voting across frames for stability.
- **Forbid merges across different teams** — cheap, kills many ID swaps.

### 6. (Optional) Pitch coordinates + motion constraints
- Homography (calibration) → real-world pitch coords.
- Motion constraint: a player can't reverse 180° in one frame; caps implausible matches.
- Not required for a first occlusion-ID test; adds a lot of complexity (HRNet calibration).

## Minimal viable version (do this first)
Detector → online tracker w/ ResNet-50 ReID → offline merge steps (a) split, (c) ReID
mean+pairwise merge, (d) interpolate, + (5) team clustering to gate merges.
Add jersey OCR (b) second — it's the biggest additional win but more work.

## Suggested tech
- boxmot (BoT-SORT/StrongSORT) OR custom tracker for stage 2.
- torchreid ResNet-50 (triplet) for embeddings.
- PARSeq or EasyOCR for jersey numbers.
- Custom Python for the offline merge (pandas over the tracklet table + cosine matrices).

## Key references
- From Broadcast to Minimap (CVPR 2025 SOTA GSR): https://arxiv.org/html/2504.06357v1  (the merge recipe)
- SoccerNet 2023 MOT4MOT report (Buffer-IoU, cascaded matching, offline linking): https://www.amazon.science/publications/soccernet-2023-tracking-challenge-mot4mot-team-technical-report
- Deep-EIoU (best online sports tracker): https://arxiv.org/abs/2306.13074
- sn-gamestate (reference impl; heavy): https://github.com/SoccerNet/sn-gamestate

## MVP BUILT (2026-08-17) — two-stage pipeline is in place
Stage 2 (the occlusion re-ID stage) now exists. Files added to this folder:
- `reid_embedder.py`  — crop → ResNet-50 2048-d embedding + torso-colour feature.
- `track.py --dump tracks.npz`  — Stage 1 now also writes a per-detection store
  (frame, tid, cls, conf, xyxy, embedding, colour) for offline processing.
- `tracklets.py`  — the store format (.npz + .meta.json) + Tracklet objects.
- `offline_merge.py`  — Stage 2: (a) split contaminated tracklets on appearance
  jumps, (5) team clustering by jersey colour + role-by-class, (c) ReID merge using
  BOTH mean-vector cosine distance and pairwise-max similarity, gated by temporal
  non-overlap + same-team + motion plausibility, (d) linear interpolation across gaps.
  Has a `--dry-run` that prints the candidate-distance distribution to pick a threshold.
- `render_tracks.py`  — draws stable global IDs (team-tagged; interpolated boxes dashed).
- `run_pipeline.py`  — one command: track → merge → render.

Verified on synthetic data (no video needed): split cuts identity-jump tracklets,
4 occlusion-broken players re-link into one ID each with gaps interpolated, and the
temporal/motion gates correctly REFUSE unsafe merges. Not yet benchmarked on a real
clip — thresholds (`--merge-thresh`, `--split-dist`, `--max-gap`, `--max-speed`) need
tuning on the user's footage via `--dry-run`. Jersey-number OCR (step b) still deferred
as the next-biggest win.

## sn-gamestate test attempt (earlier session) — status
Tried running the baseline on a custom clip in Colab. Got past model load + "Starting tracking"
but hit config/module-dependency snags (corrupted nbjw_calib calibration download;
eval_set 'valid'→'val'; team module needs 'role' from tracklet_agg). Working minimal command
was heading toward: dataset=youtube, dataset.eval_set=val,
pipeline=[bbox_detector,reid,track], visualization.colors.default.prediction=track_id,
eval_tracking=False, MPLBACKEND=Agg. User chose to stop and build their own instead.
