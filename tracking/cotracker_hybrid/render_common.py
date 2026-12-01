#!/usr/bin/env python3
"""Shared rendering helpers for the hybrid BoT-SORT + CoTracker pipeline."""
import colorsys
from collections import defaultdict, deque
import cv2
import numpy as np


def id_color(tid: int):
    """Deterministic bright BGR colour per identity (golden-ratio hue hop)."""
    h = (int(tid) * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.72, 0.98)
    return (int(b * 255), int(g * 255), int(r * 255))


ROLE_TAG = {"gk": (60, 220, 60), "ref": (0, 215, 255), "player": (180, 180, 180)}


def role_of(cls_idx, names):
    n = str(names.get(int(cls_idx), cls_idx)).lower()
    if "ref" in n:
        return "ref"
    if "goal" in n or "keeper" in n or n == "gk":
        return "gk"
    return "player"


def draw_box(frame, x1, y1, x2, y2, color, label, sub=None, dashed=False, sc=1.0):
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    if dashed:
        _dashed_rect(frame, (x1, y1), (x2, y2), color, 2)
    else:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    fs = 0.5 * sc
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    ty1 = max(0, y1 - th - base - 4)
    cv2.rectangle(frame, (x1, ty1), (x1 + tw + 8, y1), color, -1)
    cv2.putText(frame, label, (x1 + 4, y1 - base - 2),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), 1, cv2.LINE_AA)
    if sub:
        cv2.circle(frame, (x1 + 6, y2 - 6), 5, sub, -1, cv2.LINE_AA)


def _dashed_rect(frame, p1, p2, color, thickness=2, dash=8):
    x1, y1 = p1
    x2, y2 = p2
    for (xa, ya, xb, yb) in [(x1, y1, x2, y1), (x2, y1, x2, y2),
                             (x2, y2, x1, y2), (x1, y2, x1, y1)]:
        length = int(np.hypot(xb - xa, yb - ya))
        if length == 0:
            continue
        for i in range(0, length, dash * 2):
            t0, t1 = i / length, min((i + dash) / length, 1.0)
            xa0 = int(xa + (xb - xa) * t0); ya0 = int(ya + (yb - ya) * t0)
            xa1 = int(xa + (xb - xa) * t1); ya1 = int(ya + (yb - ya) * t1)
            cv2.line(frame, (xa0, ya0), (xa1, ya1), color, thickness, cv2.LINE_AA)


def banner(frame, text):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(frame, (0, 0), (tw + 16, th + base + 10), (0, 0, 0), -1)
    cv2.putText(frame, text, (8, th + 4), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1, cv2.LINE_AA)
