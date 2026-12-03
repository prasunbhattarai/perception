"""SDK refactor check (3 Dec 2026): with PyTorch deterministic algorithms, are repeat runs bit-identical, and does the
refactored code (enkf.run_iter + runner.episode_iter) give exactly the stored numbers of the code it replaced?
Usage: CUBLAS_WORKSPACE_CONFIG=:4096:8 python -I studies/sdk_determinism_check.py <tag>   (prints err_hidden, eps 0 and 2)"""
import os, sys, json, dataclasses
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "studies")]
import torch
torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
import step4_layers as S4
from perception.harness.runner import run
ref = S4.configs()[("vr_mid", "simulated tracker")]
rows, _ = run(dataclasses.replace(ref, episodes=[0, 2]))[:2]
print(sys.argv[1], json.dumps({r["episode"]: repr(r["err_hidden"]) for r in rows}), flush=True)
