"""Command line: python -I -m perception.harness.run <config.json> [<config.json> ...]

Runs each configuration (skipping runs already stored with an identical configuration),
saves the results and prints the summary.
"""
import json
import sys

from .config import Config
from .runner import run, summarize
from . import store


def main(paths):
    for p in paths:
        cfgs = json.load(open(p))
        for c in (cfgs if isinstance(cfgs, list) else [cfgs]):
            cfg = Config.from_dict(c)
            if store.is_cached(cfg):
                print(f"[cached] {cfg.name}: {store.run_id(cfg)}")
                continue
            rows, events = run(cfg)
            rid = store.save(cfg, rows, events)
            s = summarize(rows)
            print(f"{cfg.name}: hid={s['err_hidden']:.4f} haus={s['haus_hidden']:.3f} NEES/3={s['nees_hidden']:.2f} "
                  f"cov95={s['cover95']:.2f} n={s['n_episodes']} -> {rid}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
