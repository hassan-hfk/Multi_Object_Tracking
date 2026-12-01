# SoccerNet-Tracking collision benchmark

20 of 20 clips finished (train split, seed 2026, batch 1).

## Headline (all people, combined over clips)

| variant | HOTA | AssA | DetA | IDF1 | IDSW | Frag | MOTA | collision_survival | survival_same_team | survival_other_team | survival_with_referee | id_changes | id_swaps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 52.015 | 41.143 | 66.067 | 60.007 | 2704 | 5142 | 82.243 | 0.617 | 0.587 | 0.608 | 0.802 | 2550.000 | 201.000 |
| fix_v1 | 55.696 | 46.382 | 67.160 | 66.116 | 1810 | 4659 | 84.293 | 0.697 | 0.653 | 0.698 | 0.885 | 1704.000 | 227.000 |
| fix_v2 | 55.981 | 46.746 | 67.308 | 66.690 | 1842 | 4664 | 84.285 | 0.702 | 0.659 | 0.702 | 0.885 | 1728.000 | 232.000 |
| fix_v2_A | 53.499 | 42.978 | 66.893 | 62.786 | 1899 | 4656 | 84.194 | 0.649 | 0.615 | 0.639 | 0.858 | 1785.000 | 287.000 |
| gtboxes_baseline | 81.753 | 69.907 | 95.625 | 79.089 | 675 | 504 | 99.276 | 0.901 | 0.898 | 0.892 | 0.982 | 671.000 | 136.000 |
| gtboxes_fix_v1 | 84.007 | 73.625 | 95.867 | 81.964 | 562 | 531 | 99.331 | 0.913 | 0.906 | 0.908 | 0.979 | 558.000 | 126.000 |
| gtboxes_fix_v2 | 84.464 | 74.455 | 95.834 | 82.465 | 561 | 534 | 99.324 | 0.913 | 0.903 | 0.911 | 0.974 | 557.000 | 115.000 |

HOTA/AssA/DetA/IDF1/MOTA in %. Collision survival = share of GT players in a contact (GT boxes overlap) who keep one predicted ID from 1 s before to 1 s after it. Outcomes: `kept`, `swapped` (took the other player's ID), `switched` (another ID), `lost` (no ID after although visible); left out of the rate: `no_id_before` (not tracked before the contact) and `not_scorable` (clip start/end or player out of view within 1 s). `gtboxes_*` = the same ID logic fed the GT boxes (association only).

## Per class (combined)

| variant | class | HOTA | AssA | IDF1 | IDSW |
|---|---|---|---|---|---|
| baseline | player | 51.189 | 40.106 | 59.022 | 2201 |
| baseline | goalkeeper | 43.778 | 46.777 | 52.788 | 97 |
| baseline | referee | 54.453 | 48.716 | 64.511 | 75 |
| fix_v1 | player | 54.873 | 45.824 | 65.333 | 1646 |
| fix_v1 | goalkeeper | 48.807 | 54.543 | 61.718 | 17 |
| fix_v1 | referee | 58.342 | 54.136 | 70.928 | 33 |
| fix_v2 | player | 54.691 | 45.341 | 65.152 | 1718 |
| fix_v2 | goalkeeper | 49.420 | 55.331 | 62.479 | 16 |
| fix_v2 | referee | 58.510 | 54.110 | 71.091 | 33 |
| fix_v2_A | player | 52.102 | 41.492 | 61.034 | 1753 |
| fix_v2_A | goalkeeper | 48.450 | 54.016 | 60.826 | 26 |
| fix_v2_A | referee | 57.283 | 52.119 | 69.218 | 36 |
| gtboxes_baseline | player | 81.796 | 70.025 | 79.282 | 601 |
| gtboxes_baseline | goalkeeper | 84.163 | 74.118 | 80.487 | 18 |
| gtboxes_baseline | referee | 81.373 | 69.070 | 77.068 | 54 |
| gtboxes_fix_v1 | player | 83.883 | 73.412 | 81.923 | 520 |
| gtboxes_fix_v1 | goalkeeper | 86.875 | 78.590 | 84.276 | 10 |
| gtboxes_fix_v1 | referee | 84.083 | 73.795 | 81.435 | 24 |
| gtboxes_fix_v2 | player | 84.442 | 74.423 | 82.537 | 517 |
| gtboxes_fix_v2 | goalkeeper | 86.592 | 78.299 | 84.110 | 10 |
| gtboxes_fix_v2 | referee | 84.083 | 73.795 | 81.435 | 24 |

## Collision survival by category

| dimension | value | baseline | fix_v1 | fix_v2 | fix_v2_A | gtboxes_baseline | gtboxes_fix_v1 | gtboxes_fix_v2 |
|---|---|---|---|---|---|---|---|---|
| category | other_team | 0.608 | 0.698 | 0.702 | 0.639 | 0.892 | 0.908 | 0.911 |
| category | same_team | 0.587 | 0.653 | 0.659 | 0.615 | 0.898 | 0.906 | 0.903 |
| category | with_referee | 0.802 | 0.885 | 0.885 | 0.858 | 0.982 | 0.979 | 0.974 |
| event_group | clearance | 0.818 | 0.879 | 0.924 | 0.849 | 0.909 | 0.939 | 0.955 |
| event_group | corner | 0.609 | 0.726 | 0.727 | 0.664 | 0.860 | 0.873 | 0.861 |
| event_group | foul | 0.733 | 0.800 | 0.833 | 0.800 | 0.933 | 0.933 | 0.933 |
| event_group | free-kick | 0.557 | 0.615 | 0.612 | 0.574 | 0.869 | 0.882 | 0.894 |
| event_group | goal | 0.626 | 0.714 | 0.730 | 0.662 | 0.944 | 0.956 | 0.951 |
| event_group | kick-off | 0.875 | 0.950 | 0.900 | 0.875 | 0.950 | 1.000 | 0.975 |
| event_group | offside | 0.808 | 0.900 | 0.892 | 0.831 | 1.000 | 1.000 | 1.000 |
| event_group | shots-off-target | 0.625 | 0.605 | 0.628 | 0.581 | 0.988 | 0.992 | 0.992 |
| event_group | shots-on-target | 0.755 | 0.840 | 0.862 | 0.808 | 0.979 | 0.979 | 0.990 |
| event_group | substitution | 0.742 | 0.871 | 0.871 | 0.839 | 0.935 | 0.935 | 0.935 |
| event_group | yellow-card | 0.705 | 0.854 | 0.832 | 0.809 | 0.977 | 0.989 | 0.989 |

## Worst clips for fix_v2 (lowest IDF1)

| clip | event_type | HOTA | IDF1 | IDSW | collision_survival | id_changes | baseline_IDF1 |
|---|---|---|---|---|---|---|---|
| SNMOT-154 | Corner | 46.163 | 49.040 | 131 | 0.747 | 119.000 | 41.560 |
| SNMOT-064 | Shots off target | 48.333 | 55.484 | 148 | 0.628 | 134.000 | 47.550 |
| SNMOT-071 | Direct free-kick | 46.244 | 55.634 | 200 | 0.594 | 192.000 | 50.545 |
| SNMOT-162 | Direct free-kick | 54.420 | 58.556 | 117 | 0.667 | 111.000 | 51.171 |
| SNMOT-167 | Corner | 50.538 | 60.398 | 107 | 0.759 | 95.000 | 51.892 |
| SNMOT-110 | Corner | 51.651 | 61.222 | 140 | 0.698 | 126.000 | 53.213 |
| SNMOT-106 | Goal | 54.620 | 63.311 | 107 | 0.749 | 96.000 | 50.238 |
| SNMOT-066 | Direct free-kick | 50.170 | 63.345 | 134 | 0.557 | 127.000 | 58.104 |

## ID-change causes (count per variant)

| cause | baseline | fix_v1 | fix_v2 | fix_v2_A | gtboxes_baseline | gtboxes_fix_v1 | gtboxes_fix_v2 |
|---|---|---|---|---|---|---|---|
| detector miss | 12 | 8 | 7 | 8 | 0 | 0 | 0 |
| duplicate box | 1070 | 501 | 507 | 548 | 182 | 198 | 194 |
| left frame and came back | 286 | 270 | 269 | 286 | 302 | 257 | 257 |
| occlusion | 909 | 752 | 810 | 802 | 70 | 69 | 72 |
| other-team contact | 92 | 71 | 66 | 70 | 25 | 11 | 11 |
| same-team contact | 68 | 46 | 41 | 44 | 17 | 5 | 5 |
| unexplained | 113 | 56 | 28 | 27 | 75 | 18 | 18 |

## ID-change kinds

| kind | baseline | fix_v1 | fix_v2 | fix_v2_A | gtboxes_baseline | gtboxes_fix_v1 | gtboxes_fix_v2 |
|---|---|---|---|---|---|---|---|
| id_switch | 1391 | 618 | 610 | 609 | 194 | 98 | 102 |
| id_taken | 487 | 574 | 611 | 580 | 63 | 102 | 107 |
| new_id | 471 | 285 | 275 | 309 | 278 | 232 | 233 |
| swap | 201 | 227 | 232 | 287 | 136 | 126 | 115 |

`swap` = the two players exchanged IDs; `id_taken` = the new ID was on another player just before; `id_switch` = the old ID lived on elsewhere; `new_id` = a fresh ID after the old one ended (fragmentation).

Frame numbers in `events.csv`, `collisions.csv` and the picture strips are 0-based (frame 0 = the clip's first image, `000001.jpg`); `tracks_*.txt` use MOT's 1-based numbering.

## Baseline ID changes fixed by the variants

| variant | baseline_events | kept_one_id | share |
|---|---|---|---|
| baseline | 2550 | 975 | 0.382 |
| fix_v1 | 2550 | 1341 | 0.526 |
| fix_v2 | 2550 | 1382 | 0.542 |
| fix_v2_A | 2550 | 1216 | 0.477 |
| gtboxes_baseline | 2550 | 2031 | 0.796 |
| gtboxes_fix_v1 | 2550 | 2099 | 0.823 |
| gtboxes_fix_v2 | 2550 | 2102 | 0.824 |

## Replay parity with the app

The variants are replayed on CPU from the GPU recording. The replayed baseline is checked against the app's own result for every clip (tracker rows, then final entries: id, box, team, pitch position).

| clip | tracker_rows_identical | tracker_rows | entries_identical | entries | ids_equal | teams_equal | pitch_equal |
|---|---|---|---|---|---|---|---|
| SNMOT-154 | 11962 | 11962 | 11792 | 11792 | 11792 | 11792 | 11792 |
| SNMOT-167 | 11827 | 11827 | 11604 | 11604 | 11604 | 11604 | 11604 |
| SNMOT-066 | 14892 | 14892 | 14718 | 14718 | 14718 | 14718 | 14718 |
| SNMOT-100 | 12381 | 12381 | 12093 | 12093 | 12093 | 12093 | 12093 |
| SNMOT-153 | 9237 | 9237 | 9108 | 9108 | 9108 | 9108 | 9108 |
| SNMOT-106 | 11242 | 11242 | 11012 | 11012 | 11012 | 11012 | 11012 |
| SNMOT-065 | 13091 | 13091 | 12969 | 12969 | 12969 | 12969 | 12969 |
| SNMOT-102 | 12536 | 12536 | 12409 | 12409 | 12409 | 12409 | 12409 |
| SNMOT-064 | 15165 | 15165 | 14977 | 14977 | 14977 | 14977 | 14977 |
| SNMOT-070 | 10488 | 10488 | 10379 | 10379 | 10379 | 10379 | 10379 |
| SNMOT-077 | 15350 | 15350 | 14907 | 14907 | 14907 | 14907 | 14907 |
| SNMOT-111 | 10765 | 10765 | 10606 | 10606 | 10606 | 10606 | 10606 |
| SNMOT-163 | 9775 | 9775 | 9667 | 9667 | 9667 | 9667 | 9667 |
| SNMOT-113 | 19009 | 19009 | 18207 | 18207 | 18207 | 18207 | 18207 |
| SNMOT-110 | 11837 | 11837 | 11559 | 11559 | 11559 | 11559 | 11559 |
| SNMOT-103 | 14222 | 14222 | 14039 | 14039 | 14039 | 14039 | 14039 |
| SNMOT-162 | 13016 | 13016 | 12787 | 12787 | 12787 | 12787 | 12787 |
| SNMOT-071 | 14024 | 14024 | 13587 | 13587 | 13587 | 13587 | 13587 |
| SNMOT-101 | 8188 | 8188 | 8056 | 8056 | 8056 | 8056 | 8056 |
| SNMOT-104 | 13807 | 13807 | 13523 | 13523 | 13523 | 13523 | 13523 |

## Timing

| clip | frames | app_s | record_s | post_s | render_s | gpu |
|---|---|---|---|---|---|---|
| SNMOT-154 | 750 | 964.000 | 1242.400 | 373.300 | 26.800 | Tesla T4 |
| SNMOT-167 | 750 | 971.900 | 1252.200 | 375.600 | 26.400 | Tesla T4 |
| SNMOT-066 | 750 | 1002.900 | 1355.400 | 427.800 | 21.400 | Tesla T4 |
| SNMOT-100 | 750 | 943.800 | 1219.200 | 344.700 | 25.100 | Tesla T4 |
| SNMOT-153 | 750 | 951.800 | 1166.800 | 194.300 | 19.800 | Tesla T4 |
| SNMOT-106 | 750 | 1005.400 | 1331.400 | 296.600 | 19.900 | Tesla T4 |
| SNMOT-065 | 750 | 913.200 | 1199.400 | 285.400 | 18.600 | Tesla T4 |
| SNMOT-102 | 750 | 945.300 | 1287.300 | 322.700 | 22.100 | Tesla T4 |
| SNMOT-064 | 750 | 1005.500 | 1347.000 | 391.900 | 25.800 | Tesla T4 |
| SNMOT-070 | 750 | 940.900 | 1251.400 | 264.900 | 20.900 | Tesla T4 |
| SNMOT-077 | 750 | 1037.400 | 1343.300 | 394.300 | 25.200 | Tesla T4 |
| SNMOT-111 | 750 | 962.700 | 1242.500 | 297.900 | 19.100 | Tesla T4 |
| SNMOT-163 | 750 | 978.400 | 1203.100 | 208.300 | 18.300 | Tesla T4 |
| SNMOT-113 | 750 | 1017.200 | 1424.200 | 502.500 | 22.500 | Tesla T4 |
| SNMOT-110 | 750 | 994.500 | 1275.300 | 291.100 | 17.600 | Tesla T4 |
| SNMOT-103 | 750 | 1048.500 | 1411.100 | 385.000 | 21.900 | Tesla T4 |
| SNMOT-162 | 750 | 1028.100 | 1328.600 | 319.000 | 20.700 | Tesla T4 |
| SNMOT-071 | 750 | 1085.200 | 1444.900 | 373.500 | 18.700 | Tesla T4 |
| SNMOT-101 | 750 | 954.400 | 1167.400 | 138.400 | 16.000 | Tesla T4 |
| SNMOT-104 | 750 | 941.600 | 1240.700 | 201.000 | 11.600 | Tesla T4 |
