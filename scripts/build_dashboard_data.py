"""Aggregate the benchmark CSVs in results/soccernet_batch1 into docs/data/dashboard.json (+ .js)
for the static dashboard (docs/index.html). Usage: python scripts/build_dashboard_data.py"""
import csv, json, collections, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "soccernet_batch1"
OUT = ROOT / "docs" / "data" / "dashboard.json"
OUT_JS = OUT.with_suffix(".js")  # same data as a script, so docs/index.html also works from file://
NUM = lambda v: None if v in ("", None) else float(v)


def rows(name):
    with open(RES / name, newline="") as f:
        return list(csv.DictReader(f))


overall = [{k: (v if k in ("variant", "class") else NUM(v)) for k, v in r.items()} for r in rows("scores_overall.csv")]
per_clip = [
    {k: (v if k in ("clip", "event_type", "event_group", "variant", "class") else NUM(v)) for k, v in r.items()}
    for r in rows("scores_per_clip.csv") if r["class"] == "all"
]
collisions = [{k: (v if k in ("variant", "dimension", "value") else NUM(v)) for k, v in r.items()} for r in rows("collisions_summary.csv")]
causes = collections.Counter((r["variant"], r["cause"]) for r in rows("events_all.csv"))
cause_table = collections.defaultdict(dict)
for (variant, cause), n in causes.items():
    cause_table[cause][variant] = n

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({
    "overall": overall, "per_clip": per_clip, "collisions": collisions,
    "causes": cause_table, "timing": rows("timing.csv"),
}, indent=1))
OUT_JS.write_text("window.DASHBOARD_DATA = " + OUT.read_text() + ";\n")
print("wrote", OUT, OUT.stat().st_size // 1024, "KB")
