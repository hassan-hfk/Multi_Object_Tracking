# Detector fine-tune: acceptance on the 20 held-out clips: **PASS**

No class got worse on mAP50, mAP50-95 (tolerance 0.0), on the full set or the crowded subset.

- Old model: `football_player_detection_yolov26l.pt`; new model: `football_player_detection_yolov26l_soccernet_ft.pt`
- Held-out images: 3000 (1 frame in 5 of the 20 benchmark clips, never trained on)
- Same settings for both: imgsz 1280, conf floor 0.001, NMS IoU 0.7, max 300 boxes, half precision True
- P and R are at the app's confidence threshold (0.15), IoU 0.5. mAP50 / mAP50-95 are average precision over all confidences (Ultralytics' ap_per_class), on the boxes the app gets (one class per box).
- Crowded subset = GT boxes with IoU >= 0.3 with another non-ball box; a prediction counts as a false positive there only if it overlaps a crowded box (IoU >= 0.1).
- Training set: 37 clips, 1 frame in 3 = 9250 images

- Training: early stopped (no improvement); 19 epochs, best epoch 14, batch 8, device 0,1, 242 min

## All held-out boxes

| class | GT boxes | P old | P new | R old | R new | mAP50 old | mAP50 new | Δ | mAP50-95 old | mAP50-95 new | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| player | 44,110 | 0.877 | 0.843 | 0.908 | 0.969 | 0.898 | 0.974 | +0.076 | 0.456 | 0.614 | +0.157 |
| goalkeeper | 1,751 | 0.486 | 0.750 | 0.752 | 0.920 | 0.610 | 0.922 | +0.312 | 0.303 | 0.572 | +0.269 |
| referee | 4,252 | 0.707 | 0.802 | 0.910 | 0.964 | 0.864 | 0.974 | +0.109 | 0.422 | 0.609 | +0.186 |

## Crowded subset (IoU >= 0.3 with another person)

| class | GT boxes | P old | P new | R old | R new | mAP50 old | mAP50 new | Δ | mAP50-95 old | mAP50-95 new | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| player | 4,995 | 0.736 | 0.774 | 0.655 | 0.907 | 0.675 | 0.923 | +0.248 | 0.276 | 0.483 | +0.207 |
| goalkeeper | 117 | 0.242 | 0.522 | 0.444 | 0.701 | 0.251 | 0.653 | +0.403 | 0.098 | 0.279 | +0.181 |
| referee | 146 | 0.621 | 0.839 | 0.719 | 0.966 | 0.709 | 0.970 | +0.261 | 0.356 | 0.600 | +0.243 |

## Cross-check: Ultralytics `model.val()` on the same held-out images

Ultralytics reports P and R at its own best-F1 confidence, so only its mAP columns compare with the tables above.

| class | mAP50 old | mAP50 new | mAP50-95 old | mAP50-95 new |
|---|---:|---:|---:|---:|
| Goalkeeper | 0.636 | 0.945 | 0.315 | 0.585 |
| Player | 0.908 | 0.974 | 0.461 | 0.615 |
| Referee | 0.867 | 0.969 | 0.424 | 0.608 |
| all | 0.804 | 0.963 | 0.400 | 0.603 |
