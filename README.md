# Multi-Object Tracking: keeping player IDs through collisions

**A reproducible benchmark and two ID-repair layers for football player tracking on SoccerNet-Tracking 2023. They lift HOTA from 52.0 to 56.0 and IDF1 from 60.0 to 66.7, and cut ID switches by 32 %. Results ship with an interactive dashboard.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO26%20%7C%20BoT--SORT-111F68)
![TrackEval](https://img.shields.io/badge/metrics-TrackEval%20(HOTA%2C%20IDF1)-informational)
![License](https://img.shields.io/badge/license-MIT-green)

![Dashboard](docs/images/dashboard_hero.jpg)

*Static dashboard (`docs/index.html`, GitHub Pages ready): baseline vs fix_v1 vs fix_v2 on 20 SoccerNet clips.*

---

## At a glance

**The problem.** Broadcast football is a worst case for multi-object tracking:
- 22 players in two identical kits
- constant occlusions at corners and free kicks
- camera cuts and fast pans

An online tracker such as BoT-SORT keeps a player's ID only until the next collision. Tactical analysis built on those IDs (heat maps, distances, pass networks) then silently mixes players up.

**What I built:**
1. A **benchmark harness** that records the full tracking pipeline once per clip on GPU (detections, ReID features, homography, team labels). It then **replays tracker variants on CPU in seconds**, so every change is scored on the same 20 clips with TrackEval, a collision metric and a per-event log.
2. **fix_v1 / fix_v2: two ID-repair layers.**
   - Inside the tracker: class-agnostic NMS, lost-track recovery, reset at camera cuts.
   - After tracking: hindsight passes that split swapped IDs, undo ID handovers, drop duplicate tracks, and relink fragments with Hungarian matching that never crosses a camera cut.
3. A **detector fine-tune** of YOLO26l on SoccerNet, with an acceptance test on 3,000 held-out frames.
4. A **two-stage tracker** (online BoT-SORT + ReID, then offline tracklet repair) and a **CoTracker3 hybrid** that uses point tracks as identity glue.
5. A **static dashboard** over all the results.

**Key results** (20 SoccerNet-Tracking 2023 train clips, all classes; TrackEval):

| Variant | HOTA | AssA | IDF1 | MOTA | ID switches | Collision survival |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (YOLO26l + BoT-SORT/ReID) | 52.0 | 41.1 | 60.0 | 82.2 | 2,704 | 61.7 % |
| fix_v1 (tracker fixes + hindsight pass) | 55.7 | 46.4 | 66.1 | 84.3 | 1,810 | 69.7 % |
| **fix_v2** (+ camera-cut reset, PRTreID split/handover) | **56.0** | **46.7** | **66.7** | **84.3** | **1,842** | **70.2 %** |
| Same ID logic on ground-truth boxes (association ceiling) | 84.5 | 74.5 | 82.5 | 99.3 | 561 | 91.3 % |

**Detector fine-tune** (YOLO26l, 3,000 held-out frames never trained on):

| Class | mAP50-95 before | mAP50-95 after | mAP50, crowded boxes before | mAP50, crowded boxes after |
|---|---:|---:|---:|---:|
| Player | 0.456 | **0.614** | 0.675 | **0.923** |
| Goalkeeper | 0.303 | **0.572** | 0.251 | **0.653** |
| Referee | 0.422 | **0.609** | 0.709 | **0.970** |

**Role.** Built by Hassan Farooq Khan: harness, fixes, fine-tune, dashboard and analysis.

---

## How it works

```mermaid
flowchart LR
  subgraph GPU["Record once per clip (GPU, Kaggle 2x T4)"]
    V[SoccerNet clip<br/>750 frames, 1080p] --> D[YOLO26l detector]
    D --> R[(Recording<br/>boxes, conf, class,<br/>native ReID features,<br/>GMC warps, PRTreID<br/>embeddings, homography)]
  end
  subgraph CPU["Replay variants (CPU, seconds)"]
    R --> B[baseline<br/>BoT-SORT]
    R --> F1[fix_v1<br/>A + hindsight]
    R --> F2[fix_v2<br/>A + cut reset + B]
    R --> G[gtboxes_*<br/>ID logic on GT boxes]
  end
  B & F1 & F2 & G --> E[TrackEval<br/>HOTA / IDF1 / IDSW]
  B & F1 & F2 & G --> C[Collision scorer<br/>1 s before/after contact]
  B & F1 & F2 & G --> L[ID-change event log<br/>cause per change]
  E & C & L --> DB[CSV + report.md<br/>-> dashboard]
```

### Pipeline stages
1. **Data** (`benchmark/bench_data.py`):
   - Downloads SoccerNet-Tracking 2023 (MOT format, 1080p, 25 fps).
   - Picks 20 train clips deterministically (seed 2026), stratified by the clip's event type: corners, free kicks, goals and so on, since that is where switches cluster.
   - The 49 test clips are held back.
2. **Record** (`bench_record.py`, `bench_worker.py`):
   - One worker process per GPU.
   - Saves everything the tracking logic consumes, so variants can be replayed without re-running models.
   - Resumable per clip, atomic writes.
3. **Replay** (`bench_replay.py`): Ultralytics BoT-SORT is fed the recorded boxes, ReID features and camera-motion warps.
   - **Faithfulness check:** the replayed baseline reproduces the live app output **row for row on all 20 clips** (`results/soccernet_batch1/parity_with_app.csv`: 100 % of tracker rows, IDs, teams and pitch positions identical).
4. **Fixes** (`fixes/lab_fixes_v1.py` = fix_v1, `fixes/lab_fixes.py` = fix_v2):
   - **A1 class-agnostic NMS:** per-class NMS let one person carry a player box *and* a referee box (IoU 0.84–0.99), which spawned ghost IDs.
   - **A2 lost-track recovery:** a gated re-match by predicted centre distance, which grows with frames lost. BoT-SORT's IoU gate misses players who reappear 0.3–1.5 box heights away.
   - **A3 tracker reset at camera cuts**, keeping the ID counter (fix_v2).
   - **B1 split / handover:** split an ID where its team or role changes next to a contact. With PRTreID embeddings, detect when the tracker moved A's ID onto another player and give it back.
   - **B2** drop short duplicate tracks.
   - **B3 relink:** Hungarian matching of ended → born IDs, gated by team, role, pitch distance and a maximum speed, never across a cut.
5. **Score** (`bench_eval.py`, `bench_post.py`, `bench_report.py`):
   - TrackEval HOTA/DetA/AssA/IDF1/IDSW/Frag per class; the ball is excluded.
   - Collision survival: every GT player pair whose boxes overlap; does each player keep one predicted ID from 1 s before to 1 s after? Split by same team / other team / referee and by event type.
   - One row per ID change with an inferred cause.
6. **Report and dashboard**:
   - `scripts/build_dashboard_data.py` turns the CSVs into `docs/data/dashboard.json`.
   - `docs/index.html` is Chart.js on a single page with no build step.

### Models and training setup

| Component | Model | Notes |
|---|---|---|
| Detector | YOLO26l, 3 person classes (player, goalkeeper, referee; ball handled separately) | fine-tuned on 37 SoccerNet clips (1 frame in 3, 9,250 images), imgsz 1280, 2x T4, early stop at epoch 19 (best 14), 242 min |
| Tracker | Ultralytics BoT-SORT + native ReID (`botsort_reid.yaml`) | GMC camera-motion compensation |
| Team / role embeddings | PRTreID (part-based ReID) | used by fix_v2's split and handover |
| Offline stage (`tracking/online_offline`) | ResNet-50 ReID (TorchScript) + jersey colour | split, cluster, merge, interpolate |
| Hybrid (`tracking/cotracker_hybrid`) | CoTracker3 point tracking | union online tracks that carry the same seeded points |

---

## Deep dive

### What the numbers say
- **Association, not detection, is the bottleneck.** With perfect boxes the same ID logic reaches HOTA 84.5. With real detections it reaches 56.0. DetA barely moves between variants (66.1 → 67.3), while AssA rises by 5.6 points.
- **Where IDs break** (`events_all.csv`, baseline vs fix_v2):
  - duplicate boxes: 1,070 → 507
  - occlusions: 909 → 810
  - players leaving the frame and coming back: 286 → 269
  - unexplained: 113 → 28
  The fixes remove most duplicate-box and unexplained switches. **Occlusion is now the dominant cause**, and appearance alone cannot solve it: teammates look identical.
- **Same-team contacts are hardest:** 58.7 % → 65.9 % survival, against 80.2 % → 88.5 % for contacts with a referee, who wears a different kit.
- **fix_v2_A (tracker fixes only, no hindsight pass)** gets only a third of the gain: HOTA 53.5 vs 56.0. Most of the improvement needs the whole clip (offline reasoning).
- By event type, free kicks are worst (61 % survival under fix_v2, with walls of players), and clearances and kick-offs are best.

### Failure cases

![Occlusion swap](docs/images/evidence_SNMOT-154_baseline_0011.jpg)

*Baseline, SNMOT-154 (corner), cause occlusion: GT player #10 swaps ID 92 → 115 when two players cross (contact IoU 0.56). Green = ID before, red = ID after, yellow = GT player.*

![Duplicate box](docs/images/evidence_SNMOT-101_fix_v2_0103.jpg)

*fix_v2, SNMOT-101 (goal), cause duplicate box: a referee briefly gets a second box and a new ID. Duplicates fell by half, but not to zero.*

![Remaining switch](docs/images/evidence_SNMOT-154_fix_v2_0318.jpg)

*fix_v2, SNMOT-154: a remaining switch in a crowded corner.*

### Lessons
- **Replay beats re-running.** A live run costs about 40 GPU-minutes per clip on a T4 (`timing.csv`). Recording once and replaying on CPU takes seconds per variant, so every idea was tested on 20 clips instead of the 2–3 videos used before.
- **Verify the harness first.** The row-for-row parity check against the live app is what makes the comparison trustworthy.
- **Per-class NMS is a silent ID killer** in sports, where classes (player / goalkeeper / referee) are roles of the same kind of object.
- **Online tuning has a ceiling.** The remaining gap needs offline tracklet association: jersey numbers, team-aware linking over long gaps. `benchmark_v2/` adds a global tracklet linker and failure-pattern mining as the next iteration.

### Limitations
- 20 train clips were used for tuning. The 49 test clips have not been scored yet, so treat the numbers as dev-set results.
- Fine-tuning used SoccerNet train clips other than the 20 benchmark clips. The detector acceptance test uses frames from the 20 held-out benchmark clips only.
- Causes in the event log are inferred by rules (overlap, gap length, frame edge, cut detection), not hand-labelled.

---

## Results

![Full dashboard](docs/images/dashboard_full.jpg)

| Detector fine-tune: training curves | Normalised confusion matrix |
|---|---|
| ![curves](docs/images/finetune_training_curves.jpg) | ![cm](docs/images/finetune_confusion_matrix.jpg) |

![val predictions](docs/images/finetune_val_predictions.jpg)

*Validation predictions of the fine-tuned YOLO26l on SoccerNet frames.*

All aggregated outputs are in `results/`:
- `soccernet_batch1/scores_overall.csv`, `scores_per_clip.csv`: TrackEval per variant, clip and class
- `soccernet_batch1/collisions_summary.csv`, `collisions_all.csv`: every scored contact
- `soccernet_batch1/events_all.csv`: every ID change with its cause
- `soccernet_batch1/report.md`: full tables
- `detector_finetune/acceptance.md`: before/after per class, full set and crowded subset

---

## Quickstart

```bash
# 1. Look at the results: open the dashboard (no server needed)
xdg-open docs/index.html            # or publish /docs with GitHub Pages

# 2. Rebuild the dashboard data from the CSVs
python scripts/build_dashboard_data.py

# 3. Two-stage tracker on your own clip
cd tracking/online_offline
pip install -r requirements.txt
python export_reid.py
python run_pipeline.py --source match.mp4 --model <your_yolo_weights.pt> --reid resnet50

# 4. Re-run the benchmark: open notebooks/collision_benchmark_kaggle.ipynb on Kaggle
#    (2x T4, internet on). It downloads SoccerNet-Tracking 2023 from Hugging Face.
```

The benchmark notebook replays the detection → tracking → team pipeline of the football analysis app [Football_3D_Tactics_Tool](https://github.com/hassan-hfk/Football_3D_Tactics_Tool). Point `APP_DIR` at a checkout of it. The vendored CoTracker is not included: clone [facebookresearch/co-tracker](https://github.com/facebookresearch/co-tracker) next to `tracking/cotracker_hybrid/`.

## Repository structure

```
benchmark/            record / replay / evaluate harness used for the results (batch 1)
benchmark_v2/         next iteration: global tracklet linker + failure-pattern mining
fixes/                lab_fixes_v1.py (fix_v1), lab_fixes.py (fix_v2): ID-repair layers
detector_finetune/    YOLO26l fine-tune on SoccerNet + acceptance evaluation
tracking/
  online_offline/     2-stage tracker: YOLO + BoT-SORT/ReID -> offline tracklet repair
  cotracker_hybrid/   BoT-SORT + CoTracker3 identity glue
notebooks/            Kaggle notebooks (benchmark, v2, fine-tune), outputs cleared
results/              aggregated CSV / JSON / Markdown results
scripts/              build_dashboard_data.py
docs/                 index.html dashboard (GitHub Pages), data/, images/
```

## Credits and licences
- **SoccerNet-Tracking 2023**: Cioppa et al., *SoccerNet-Tracking: Multiple Object Tracking Dataset and Benchmark in Soccer Videos*, CVPRW 2022. Data used under SoccerNet's terms. No SoccerNet video is redistributed here; the evidence strips are small excerpts for illustration.
- [TrackEval](https://github.com/JonathonLuiten/TrackEval) (HOTA, Luiten et al., IJCV 2021), [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0), [PRTreID](https://github.com/VlSomers/prtreid), [CoTracker3](https://github.com/facebookresearch/co-tracker).
- Code in this repository: MIT (see `LICENSE`). Fine-tuned detector weights are available on request.
