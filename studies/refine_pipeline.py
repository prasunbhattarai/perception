"""Learned-refiner pipeline driver (3 Dec 2026). Runs every step in order, each one resumable and skipped when its
output exists, so after any interruption just run this again:  python -I studies/refine_pipeline.py
At most two heavy jobs at once (machine RAM limit). Log: studies/refine_pipeline_log.txt
  1. out-of-fold motion models (refine_folds.py 0 / 1, in parallel)
  2. filter logs on the training garments (refine_data.py fold k mid|start), two at a time
  3. filter logs on dev (refine_data.py dev sim|real mid|start), two at a time
  4. train the refiner (refine_train.py train), then score it on dev (refine_train.py eval)
"""
import os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
LOG = os.path.join(ROOT, "studies", "refine_pipeline_log.txt")


def pairs(jobs):
    for i in range(0, len(jobs), 2):
        ps = [subprocess.Popen([PY, "-I"] + j, cwd=ROOT, stdout=open(LOG, "a"), stderr=subprocess.STDOUT) for j in jobs[i:i + 2]]
        codes = [p.wait() for p in ps]
        if any(codes):
            print(f"FAILED: {jobs[i:i + 2]} exit {codes}", flush=True); sys.exit(1)


if __name__ == "__main__":
    t0 = time.time()
    with open(LOG, "a") as f:
        f.write(f"\n=== pipeline start {time.ctime()} ===\n")
    pairs([["studies/refine_folds.py", "0"], ["studies/refine_folds.py", "1"]])
    pairs([["studies/refine_data.py", "fold", "0", "mid"], ["studies/refine_data.py", "fold", "1", "mid"],
           ["studies/refine_data.py", "fold", "0", "start"], ["studies/refine_data.py", "fold", "1", "start"]])
    pairs([["studies/refine_data.py", "dev", "sim", "mid"], ["studies/refine_data.py", "dev", "real", "mid"],
           ["studies/refine_data.py", "dev", "sim", "start"], ["studies/refine_data.py", "dev", "real", "start"]])
    pairs([["studies/refine_train.py", "train"]])
    pairs([["studies/refine_train.py", "eval"]])
    print(f"pipeline done in {(time.time() - t0) / 60:.0f} min", flush=True)
