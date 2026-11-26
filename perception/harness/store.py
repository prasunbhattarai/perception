"""Result store: each run is saved to harness_results/<run_id>/ with
config.json, rows.jsonl (one row per episode), events.npz and meta.json (git commit, time, summary).
A global index harness_results/index.jsonl lists every run for analysis."""
import datetime as dt
import json
import hashlib
import numpy as np

from ..paths import RESULTS_DIR
from .runner import summarize, git_commit


def run_id(cfg):
    h = hashlib.sha1(cfg.to_json().encode()).hexdigest()[:10]
    return f"{cfg.name}__{h}"


def save(cfg, rows, events):
    rid = run_id(cfg)
    d = RESULTS_DIR / rid
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(cfg.to_json())
    with open(d / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if events:
        np.savez_compressed(d / "events.npz", **{f"{e}_{k}": v for e, ev in events.items() for k, v in ev.items()})
    meta = dict(run_id=rid, time=dt.datetime.now().isoformat(timespec="seconds"), git=git_commit(),
                summary=summarize(rows))
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    with open(RESULTS_DIR / "index.jsonl", "a") as f:
        f.write(json.dumps(dict(run_id=rid, name=cfg.name, **meta["summary"])) + "\n")
    return rid


def load_rows(rid):
    with open(RESULTS_DIR / rid / "rows.jsonl") as f:
        return [json.loads(l) for l in f]


def load_events(rid):
    p = RESULTS_DIR / rid / "events.npz"
    if not p.exists():
        return {}
    z = np.load(p)
    out = {}
    for k in z.files:
        e, field = k.split("_", 1)
        out.setdefault(int(e), {})[field] = z[k]
    return out


def is_cached(cfg):
    return (RESULTS_DIR / run_id(cfg) / "meta.json").exists()
