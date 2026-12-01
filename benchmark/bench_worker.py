"""
bench_worker.py: one worker per GPU.

    python bench_worker.py --config results/run_config.json --worker 0 --session <id>
        loops over the clip list; for each unfinished clip it claims, records
        it on its GPU (CUDA_VISIBLE_DEVICES is set by the notebook), then hands
        the CPU part to a child process (--post) and records the next clip
        while that runs.

    python bench_worker.py --config ... --post <clip_id>
        CPU part of one clip: variants, scores, evidence images, done.json.

Resumable: a clip is finished when clips/<id>/done.json exists; the
recording (recording.npz) is reused when only the CPU part is missing.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from bench_common import atomic_write_json, clip_dir, load_config, log  # noqa: E402


def clips_of(cfg):
    with open(os.path.join(cfg["RESULTS"], "clip_list.json")) as fh:
        return json.load(fh)["clips"]


def claim(d, session, worker):
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f".claim_{session}")
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(worker).encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def run_post(cfg, clip):
    import numpy as np
    import bench_eval as E
    import bench_post
    import bench_render
    from bench_common import load_gt_meta
    d = clip_dir(cfg, clip["id"])
    t0 = time.time()
    scores, results, P, seqs, ev, rec, cuts = bench_post.post_clip(cfg, clip, d)
    gt = np.load(clip["gt_npy"])
    G = E.gt_frames(gt, len(rec["fresh"]))
    info = E.gt_track_info(gt, load_gt_meta(clip))
    t1 = time.time()
    rendered = bench_render.render_clip(cfg, clip, d, ev, G, P, info)
    done = {"clip": clip["id"], "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds_post": round(t1 - t0, 1), "seconds_render": round(time.time() - t1, 1),
            "rendered": rendered,
            "variants": {v: {"HOTA": round(s["all"]["HOTA"], 2), "IDF1": round(s["all"]["IDF1"], 2),
                             "IDSW": s["all"]["IDSW"],
                             "collision_survival": s["collisions"]["survival"]}
                         for v, s in scores["variants"].items() if not v.startswith("_")}}
    atomic_write_json(os.path.join(d, "done.json"), done)
    log(f"[post] {clip['id']} done: " + ", ".join(
        f"{v} HOTA {x['HOTA']} IDF1 {x['IDF1']}" for v, x in done["variants"].items()
        if v in ("baseline", "fix_v1", "fix_v2")))
    return done


def post_main(cfg, clip_id):
    clip = next(c for c in clips_of(cfg) if c["id"] == clip_id)
    d = clip_dir(cfg, clip_id)
    try:
        run_post(cfg, clip)
        err = os.path.join(d, "post_error.txt")
        if os.path.exists(err):
            os.remove(err)
        return 0
    except Exception:
        tb = traceback.format_exc()
        log(f"[post] {clip_id} FAILED\n{tb}")
        with open(os.path.join(d, "post_error.txt"), "w") as fh:
            fh.write(tb)
        return 1


def spawn_post(cfg_path, clip_id, log_path):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""          # CPU only: leave the GPU to the recorder
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[k] = "1"
    fh = open(log_path, "a")
    return subprocess.Popen([sys.executable, os.path.abspath(__file__), "--config", cfg_path,
                             "--post", clip_id], stdout=fh, stderr=subprocess.STDOUT, env=env)


def worker_main(cfg_path, cfg, worker, session):
    from bench_record import record_clip
    logs = os.path.join(cfg["RESULTS"], "logs")
    os.makedirs(logs, exist_ok=True)
    pending = None
    n_done = 0
    for clip in clips_of(cfg):
        d = clip_dir(cfg, clip["id"])
        if os.path.exists(os.path.join(d, "done.json")):
            continue
        if not claim(d, session, worker):
            continue
        try:
            if not os.path.exists(os.path.join(d, "recording.npz")):
                log(f"[worker {worker}] recording {clip['id']} ({clip['event']})")
                meta = record_clip(cfg, clip, d)
                log(f"[worker {worker}] recorded {clip['id']} in {meta['seconds_total']:.0f}s "
                    f"(app {meta['seconds_app']:.0f}s, {meta['n_frames'] / max(meta['seconds_app'], 1):.2f} fps)")
            else:
                log(f"[worker {worker}] {clip['id']}: recording exists, only the CPU part is left")
            err = os.path.join(d, "record_error.txt")
            if os.path.exists(err):
                os.remove(err)
        except Exception:
            tb = traceback.format_exc()
            log(f"[worker {worker}] {clip['id']} RECORD FAILED\n{tb}")
            with open(os.path.join(d, "record_error.txt"), "w") as fh:
                fh.write(tb)
            continue
        if pending is not None:
            pending.wait()
        if cfg.get("POST_IN_BACKGROUND", True):
            pending = spawn_post(cfg_path, clip["id"], os.path.join(logs, f"post_{clip['id']}.log"))
        else:
            post_main(cfg, clip["id"])
        n_done += 1
    if pending is not None:
        pending.wait()
    log(f"[worker {worker}] finished ({n_done} clips this session)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--session", default="s0")
    ap.add_argument("--post", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    for d in (cfg["BENCH_DIR"],):
        if d not in sys.path:
            sys.path.insert(0, d)
    if a.post:
        sys.exit(post_main(cfg, a.post))
    worker_main(a.config, cfg, a.worker, a.session)


if __name__ == "__main__":
    main()