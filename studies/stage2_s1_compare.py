"""Fair motion-model-only comparison of the stage 2 spread model (S1) with A / B / C (user request, 5 Dec 2026).

All models on the same VR validation windows (experiments/vr/val.npz, stride 2, 5-step unroll, as in training):
  A, B, C (deterministic)   mean 5-step error of their single prediction (the 'val_err' used in training logs)
  S1                        error of ONE sample; error of the MEAN of 16 samples; per-particle spread of the samples;
                            and the energy score of the 16 samples (lower = better calibrated range)
S1 samples are seeded (torch seed 0) so the numbers are repeatable.
Usage: python -I studies/stage2_s1_compare.py      Output: studies/results/stage2_s1_compare.json
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "studies"), os.path.join(ROOT, "experiments")):
    sys.path.insert(0, p)
import numpy as np
import torch
from vrf_pipeline import windows_vr, load_vr
from perception.models.particleformer import load, DEV
import rev2_train as R2
import stage2_spread as S2

OUT = os.path.join(ROOT, "studies", "results", "stage2_s1_compare.json")
NS, BS = 16, 128

if __name__ == "__main__":
    va = windows_vr(load_vr(os.path.join(ROOT, "experiments", "vr", "val.npz")), 2)
    keys = ("Pv", "C", "EE", "GF", "Y"); res = {}
    with torch.no_grad():
        for arm, path in (("A", R2.MODEL["A"]), ("B", R2.MODEL["B"]), ("C", R2.MODEL["C"])):
            m = load("pfs", path, use_vel=True); e = []
            for j in range(0, len(va["C"]), BS):
                b = [va[k][j:j + BS].to(DEV) for k in keys]
                e.append((m.rollout(*b[:4], k=5) - b[4]).norm(dim=-1).mean().item() * len(b[1]))
            res[arm] = dict(err=sum(e) / len(va["C"]))
            print(f"{arm}: 5-step error {res[arm]['err']:.4f}", flush=True)
        m = load("pfs", S2.MODEL["S1"], use_vel=True); torch.manual_seed(0)
        one, mean16, spread, es = [], [], [], []
        for j in range(0, len(va["C"]), BS):
            b = [va[k][j:j + BS].to(DEV) for k in keys]; n = len(b[1])
            S = torch.stack([m.rollout(*b[:4], k=5) for _ in range(NS)])            # (NS, B, k, N, 3)
            d = (S - b[4][None]).norm(dim=-1)                                          # (NS, B, k, N)
            one.append(d[0].mean().item() * n)
            mean16.append((S.mean(0) - b[4]).norm(dim=-1).mean().item() * n)
            spread.append((S - S.mean(0, keepdim=True)).norm(dim=-1).mean().item() * n)
            pair = (S[:, None] - S[None]).norm(dim=-1).mean().item()                   # mean |X - X'| over all pairs (incl. self)
            pair = pair * NS / (NS - 1)                                                # exclude self-pairs (which are 0)
            es.append((d.mean().item() - 0.5 * pair) * n)
        N = len(va["C"])
        res["S1"] = dict(err_one_sample=sum(one) / N, err_mean16=sum(mean16) / N, spread=sum(spread) / N, energy16=sum(es) / N)
    print(f"S1: one sample {res['S1']['err_one_sample']:.4f} | mean of {NS} samples {res['S1']['err_mean16']:.4f} | "
          f"spread {res['S1']['spread']:.4f} | energy score {res['S1']['energy16']:.4f}")
    for arm in ("A", "B", "C"):
        print(f"S1 mean-of-{NS} vs {arm}: {res['S1']['err_mean16'] / res[arm]['err'] - 1:+.1%}")
    json.dump(res, open(OUT, "w"), indent=1)
    print("COMPARE COMPLETE")
