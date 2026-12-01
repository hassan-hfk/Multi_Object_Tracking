"""
bench_worker.py: one worker per GPU.

    python bench_worker.py --config results/run_config.json --worker 0 --session <id>
        loops over the (recording, clip) jobs; for each unfinished one it
        claims, records it on its GPU in a child process (--record; one
        detector per process), then hands the CPU part to another child
        (--post, up to MAX_POSTS_PER_WORKER at once) and moves on.

    python bench_worker.py --config ... --record <clip_id> --rec new|old
    python bench_worker.py --config ... --post <clip_id> --rec new|old

Resumable: a job is finished when clips/<rec>/<id>/done.json exists; the
recording (recording.npz) is reused when only the CPU part is missing
(this is also how attached batch 1 recordings skip the GPU).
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

from bench_common import RECORDINGS, atomic_write_json, clip_dir, load_config, log  # noqa: E402


def clips_of(cfg):
    with open(os.path.join(cfg["RESULTS"], "clip_list.json")) as fh:
        return json.load(fh)["clips"]


def jobs_of(cfg):
    """(recording, clip) jobs: new and old interleaved per clip, so the CPU
    part of an imported old recording runs while the GPU records a new one."""
    recs = [r for r in RECORDINGS if r in cfg.get("RECORDINGS_RUN", RECORDINGS)]
    return [(r, c) for c in clips_of(cfg) for r in recs]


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


def run_post(cfg, clip, rec_name):
    import numpy as np
    import bench_eval as E
    import bench_post
    import bench_render
    from bench_common import load_gt_meta
    d = clip_dir(cfg, clip["id"], rec_name)
    t0 = time.time()
    scores, P, ev, rec, cuts = bench_post.post_clip(cfg, clip, rec_name, d)
    gt = np.load(clip["gt_npy"])
    G = E.gt_frames(gt, len(rec["fresh"]))
    info = E.gt_track_info(gt, load_gt_meta(clip))
    t1 = time.time()
    rendered = bench_render.render_clip(cfg, clip, d, ev, G, P, info)
    done = {"clip": clip["id"], "recording": rec_name, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds_post": round(t1 - t0, 1), "seconds_render": round(time.time() - t1, 1),
            "rendered": rendered,
            "variants": {v: {"HOTA": round(s["all"]["HOTA"], 2), "IDF1": round(s["all"]["IDF1"], 2),
                             "IDSW": s["all"]["IDSW"],
                             "collision_survival": s["collisions"]["survival"]}
                         for v, s in scores["variants"].items() if not v.startswith("_")}}
    atomic_write_json(os.path.join(d, "done.json"), done)
    log(f"[post] {clip['id']}/{rec_name} done: " + ", ".join(
        f"{v} HOTA {x['HOTA']} IDF1 {x['IDF1']}" for v, x in done["variants"].items()
        if v.endswith(("_baseline", "_prt_link"))))
    return done


def post_main(cfg, clip_id, rec_name):
    clip = next(c for c in clips_of(cfg) if c["id"] == clip_id)
    d = clip_dir(cfg, clip_id, rec_name)
    try:
        run_post(cfg, clip, rec_name)
        err = os.path.join(d, "post_error.txt")
        if os.path.exists(err):
            os.remove(err)
        return 0
    except Exception:
        tb = traceback.format_exc()
        log(f"[post] {clip_id}/{rec_name} FAILED\n{tb}")
        with open(os.path.join(d, "post_error.txt"), "w") as fh:
            fh.write(tb)
        return 1


def record_main(cfg, clip_id, rec_name):
    """GPU part in its own process (one detector per process: the app caches its model)."""
    from bench_record import record_clip
    clip = next(c for c in clips_of(cfg) if c["id"] == clip_id)
    d = clip_dir(cfg, clip_id, rec_name)
    try:
        meta = record_clip(cfg, clip, d, rec_name)
        log(f"  recorded {clip_id}/{rec_name} in {meta['seconds_total']:.0f}s "
            f"(app {meta['seconds_app']:.0f}s, {meta['n_frames'] / max(meta['seconds_app'], 1):.2f} fps)")
        err = os.path.join(d, "record_error.txt")
        if os.path.exists(err):
            os.remove(err)
        return 0
    except Exception:
        tb = traceback.format_exc()
        log(f"  {clip_id}/{rec_name} RECORD FAILED\n{tb}")
        with open(os.path.join(d, "record_error.txt"), "w") as fh:
            fh.write(tb)
        return 1


def _child(cfg_path, args, log_path, cpu_only):
    env = dict(os.environ)
    if cpu_only:
        env["CUDA_VISIBLE_DEVICES"] = ""          # CPU only: leave the GPU to the recorder
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
            env[k] = "1"
    fh = open(log_path, "a")
    return subprocess.Popen([sys.executable, os.path.abspath(__file__), "--config", cfg_path] + args,
                            stdout=fh, stderr=subprocess.STDOUT, env=env)


def worker_main(cfg_path, cfg, worker, session):
    logs = os.path.join(cfg["RESULTS"], "logs")
    os.makedirs(logs, exist_ok=True)
    max_posts = max(1, int(cfg.get("MAX_POSTS_PER_WORKER", 2)))
    pending = []
    n_done = 0
    for rec_name, clip in jobs_of(cfg):
        d = clip_dir(cfg, clip["id"], rec_name)
        if os.path.exists(os.path.join(d, "done.json")):
            continue
        if not claim(d, session, worker):
            continue
        if not os.path.exists(os.path.join(d, "recording.npz")):
            log(f"[worker {worker}] recording {clip['id']}/{rec_name} ({clip['event']})")
            p = _child(cfg_path, ["--record", clip["id"], "--rec", rec_name],
                       os.path.join(logs, f"worker{worker}_{session}.log"), cpu_only=False)
            # the record child writes to this same log; wait for it
            if p.wait() != 0 or not os.path.exists(os.path.join(d, "recording.npz")):
                log(f"[worker {worker}] {clip['id']}/{rec_name}: RECORD FAILED (see record_error.txt)")
                continue
        else:
            log(f"[worker {worker}] {clip['id']}/{rec_name}: recording exists, only the CPU part is left")
        while len([q for q in pending if q.poll() is None]) >= max_posts:
            time.sleep(5)
        if cfg.get("POST_IN_BACKGROUND", True):
            pending.append(_child(cfg_path, ["--post", clip["id"], "--rec", rec_name],
                                  os.path.join(logs, f"post_{rec_name}_{clip['id']}.log"), cpu_only=True))
        else:
            post_main(cfg, clip["id"], rec_name)
        n_done += 1
    for q in pending:
        q.wait()
    log(f"[worker {worker}] finished ({n_done} jobs this session)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--session", default="s0")
    ap.add_argument("--post", default=None)
    ap.add_argument("--record", default=None)
    ap.add_argument("--rec", default="new")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for d in (cfg["BENCH_DIR"],):
        if d not in sys.path:
            sys.path.insert(0, d)
    if a.post:
        sys.exit(post_main(cfg, a.post, a.rec))
    if a.record:
        sys.exit(record_main(cfg, a.record, a.rec))
    worker_main(a.config, cfg, a.worker, a.session)


if __name__ == "__main__":
    main()