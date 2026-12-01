# Player-ID stability: analysis of the remaining ID swaps

*Measured on a broadcast test clip — 8.6 s, 3598×2024, ~39 fps, 5,783 player/ref/GK
detections, ~17 players visible per frame.*

## What the swaps actually are

There are **two different identity problems**, and they are not equally hard:

1. **Team identity** — which team a player belongs to. Easy: jersey colour is a
   strong, separable signal. This is already handled (colour clustering + a hard
   rule that forbids merging across teams).
2. **Player identity within a team** — which of ~11 identically-dressed teammates
   this is. **This is the hard problem, and every one of the observed ID swaps is
   of this type** (a player's ID jumps to a *teammate*, never to an opponent).

## Why appearance/ReID cannot close it (measured, not asserted)

Using the actual ReID embeddings from the clip, we compared the appearance
distance of:

- the **same player** across frames, vs
- **two different players on the same team**.

**57% of different-same-team player pairs look at least as similar as one player
looks to itself across frames.** The two distributions overlap so heavily that no
appearance threshold can separate them: tighten it and you fail to re-link a player
after occlusion; loosen it and you merge two different teammates into one ID (which
*is* a swap). Appearance ReID is a *moderate* cue (it safely recovers ~40% of
cleanly-broken tracks), but at the decisive moment — two teammates crossing — the
appearance difference is buried inside normal frame-to-frame variation.

This is a known, published result: the SoccerNet state-of-the-art systems do **not**
rely on appearance for same-team identity — they add a jersey-number cue and pitch
geometry. Appearance alone plateaus here by design, not because of a bug.

## The three fixes on the table — with the numbers

| Idea | Verdict | Evidence from this clip |
|------|---------|-------------------------|
| **Kit / colour detection** | Separates **teams**, *not* teammates. Cannot fix the observed swaps (all within-team). Already implemented as a team gate. | diff-team appearance distance (0.41) ≈ same-team (0.38): colour only helps across teams. |
| **Jersey-number detection (OCR)** | **The right fix.** This is the one cue that is unique per player and survives identical kits. | Number region ≈ **29 px** tall; **93%** of players are ≥20 px — readable **when the back faces the camera**. Works as a per-tracklet vote over many frames, not every frame. |
| **Face detection / recognition** | **Not viable** at this camera distance. | Face ≈ **13 px** tall; **0%** of players reach the ~40 px a face model needs. |

Separately: **detection coverage is ~79%** (≈17 of ~22 on-screen targets per frame),
not 50%. Pushing it toward ~95% (higher input resolution / lower confidence floor
on far players) reduces track fragmentation and is worth doing — but note it will
not by itself remove crossing-swaps, because at a crossing **both** players are
already detected; the ambiguity is *identity*, not detection.

## Recommended path (in priority order)

1. **Jersey-number OCR** as a tracklet-level identity vote (aggregate the number
   over all frames of a fragment; use it to gate/relink). Biggest single win; the
   jersey-number intuition is correct. Realistic ceiling: it resolves players whose number
   is seen clearly at least once — not 100%, because of orientation/occlusion.
2. **Trajectory / pitch-geometry model** through the occlusion (homography +
   constant-velocity prediction) to resolve crossings where the number is never
   visible.
3. **Higher detection coverage** to cut fragmentation upstream.

Appearance-based tracking (what has been built so far) is a correct and necessary
foundation — it just cannot, on its own, tell two identically-dressed teammates
apart. The next stage adds the per-player cue that can.
