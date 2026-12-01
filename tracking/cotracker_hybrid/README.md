# Hybrid tracker — BoT-SORT + CoTracker3 identity glue

Stabilizes player track IDs through occlusions/collisions by using CoTracker3
point tracking as the identity authority and BoT-SORT as the detector.

## Idea (the two scenarios)
1. **In-shot occlusion** (BoT-SORT swaps/drops an ID while the player is still
   visible): CoTracker points seeded on the player at his first frame ride
   through the collision and keep landing in whatever online box he wears after.
   Online tracks whose boxes are occupied by the same seeded points are unioned
   into one **global ID** → the ID never shifts.
2. **Out-of-frame re-entry** (player leaves frame, comes back): points die
   off-screen, so we fall back to ReID-embedding cosine + same-team + motion
   plausibility — classic re-identification, fired only at re-entry events.

## Files
- `cotracker_pass.py` — seed grid points in each online track's birth box, run
  CoTracker3 offline over the (downscaled) clip → `points.npz` (per-frame point
  xy + visibility + which online track seeded each point).
- `fusion.py` — per-box plurality point-voting → union online tracks into global
  IDs (scenario 1); conservative ReID+motion gap-linking (scenario 2). Writes a
  merged store (same `.npz` format as `track.py --dump`) + `id_map.json`.
- `render_raw.py` — draw any store's IDs on the video (used for video 1 raw and
  video 3 stabilized).
- `render_main.py` — video 2: CoTracker points coloured by global ID + boxes.
- `render_common.py` — shared drawing helpers.
- `run_hybrid.py` — one command for all three videos.

## Run (needs a GPU + internet for the weights the first time)
```bash
# 0) you need a BoT-SORT dump (already have it): tracks.npz + tracks.meta.json
#    regenerate with your existing script if needed:
#    python track.py --source match.mov --dump tracks.npz --reid resnet50

# 1) get CoTracker3 source once
git clone https://github.com/facebookresearch/co-tracker /tmp/co-tracker
pip install -e /tmp/co-tracker

# 2) run everything (weights auto-download from HuggingFace on first run)
python run_hybrid.py \
  --store tracks.npz \
  --source match_clip.mp4 \
  --weights ~/.cache/torch/hub/checkpoints/scaled_offline.pth \
  --outdir out --long-side 960
```
If you don't have the weights file yet, either let torch.hub fetch it:
```python
import torch; torch.hub.load('facebookresearch/co-tracker','cotracker3_offline')
```
or download `scaled_offline.pth` from
`https://huggingface.co/facebook/cotracker3` and pass its path to `--weights`.

## Outputs (in `out/`)
- `1_raw_botsort.mp4` — raw online IDs (the "before")
- `2_hybrid_points.mp4` — **main**: CoTracker points + stabilized IDs
- `3_stable_ids.mp4` — clean boxes with stabilized global IDs

## Key knobs
- `--long-side` (cotracker_pass): working resolution. Players are ~200px tall in
  the 3598px frame; 960 keeps them ~53px (trackable). Lower = faster, less
  accurate. On CPU this pass is the bottleneck (~30–40 min at 960); on GPU it's
  seconds–minutes.
- `fusion.py --min-support` (default 3) — how many independent CoTracker points
  must co-visit two online tracks before they're merged into one identity.
  Higher = more robust to a point captured by an occluder, but may miss a
  short/occluded fragment; lower = more merging. This is the main precision knob.
- `fusion.py --max-coexist` (default 5) — two tracks overlapping in more than
  this many frames are treated as simultaneous players and never merged.
- `fusion.py --reid-cos / --reid-max-gap / --reid-max-jump-frac` — scenario-2
  (out-of-frame re-entry) gates; `--no-reid-fallback` disables it. Uses the ReID
  embeddings already in the store — swap in PRTReID embeddings for stronger
  same-kit separation. Note: ImageNet ResNet-50 embeddings are weak on same-kit
  players, so keep these gates strict (high cos, small gap/jump).

## Validate without the weights first
`_make_synth_points.py` fabricates a `points.npz` in CoTracker's exact output
format (points that follow each detection, plus an injected ID-swap) so you can
smoke-test `fusion.py` + both renderers before committing to the ~30-40 min CPU
CoTracker pass:
```bash
python _make_synth_points.py tracks.npz out/points.npz
python fusion.py --store tracks.npz --points out/points.npz \
    --out out/tracks_merged.npz --map-out out/id_map.json --no-reid-fallback
```
The injected swap pair should come out sharing one global ID.
