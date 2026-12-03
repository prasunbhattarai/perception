"""Learned refiner, step 2 (3 Dec 2026): log filter outputs for refiner training / evaluation.
Per episode and frame (after the analysis): member mean m (Q,3), member std s (Q,3), the FILTER's visible flags
(what it observed; not the truth), truth X (Q,3) and truth visibility, gripper positions/flags, frames since the
filter last observed each particle, and the mean at that moment. Saved to studies/results/refine/<tag>.npz as
flattened frame arrays plus episode/frame indices.
Resumable: one file per episode in refine/<tag>_parts/, merged into <tag>.npz at the end; reruns skip done work.
Usage: python -I studies/refine_data.py fold <k> <protocol mid|start>   (training data, out-of-fold model, sim tracker)
       python -I studies/refine_data.py dev <sim|real> <mid|start>      (evaluation: today's reference configs)
"""
import dataclasses, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies"), os.path.join(ROOT, "experiments")]
import numpy as np
from perception.data import vr
from perception.harness.runner import run
import step4_layers as S4

OUT = os.path.join(ROOT, "studies", "results", "refine")


def obj(lst):
    """1-D object array of per-frame arrays (works whether or not their shapes agree)."""
    a = np.empty(len(lst), dtype=object)
    for i, x in enumerate(lst):
        a[i] = np.asarray(x, dtype=np.float32)
    return a


def collect(cfg, d, episodes, tag):
    orig = vr.build; buf = {k: [] for k in ("m", "s", "vf", "X", "V", "g", "gf", "since", "last", "ep", "t", "t0", "L")}

    def build(dd, e, protocol, rng):
        ep = orig(dd, e, protocol, rng)
        if ep is None:
            return None
        st = {"since": np.zeros(ep.Q), "last": None}

        def inspect(t, ens, vis):
            m = ens.mean(0); s = ens.std(0)
            if st["last"] is None:
                st["last"] = m.copy()
            st["since"] = np.where(vis, 0, st["since"] + 1); st["last"] = np.where(vis[:, None], m, st["last"])
            for k, v in (("m", m), ("s", s), ("vf", vis), ("X", ep.X[t]), ("V", ep.V[t]), ("g", ep.g[t]), ("gf", ep.gf[t]),
                         ("since", st["since"].copy()), ("last", st["last"].copy())):
                buf[k].append(np.asarray(v, np.float32))
            buf["ep"].append(e); buf["t"].append(t); buf["t0"].append(ep.t0); buf["L"].append(ep.L)
        ep.meta["inspect"] = inspect; ep.meta["inspect_vis"] = True
        return ep
    vr.build = build
    final = os.path.join(OUT, f"{tag}.npz")
    if os.path.exists(final):
        print(f"{tag} exists, skipping", flush=True); vr.build = orig; return
    part = os.path.join(OUT, f"{tag}_parts"); os.makedirs(part, exist_ok=True)
    OBJ = ("m", "s", "vf", "X", "V", "since", "last")
    try:
        for e in episodes:                                   # resumable: one file per episode
            f = os.path.join(part, f"{e:04d}.npz")
            if os.path.exists(f):
                continue
            for v in buf.values():
                v.clear()
            run(dataclasses.replace(cfg, name=f"refdata_{tag}", episodes=[e]), data=d)
            np.savez(f + ".tmp.npz", **{k: obj(v) if k in OBJ else np.array(v) for k, v in buf.items()})
            os.replace(f + ".tmp.npz", f)
            if e % 25 == 0:
                print(f"  {tag}: episode {e}", flush=True)
    finally:
        vr.build = orig
    # merge (ragged Q per episode -> per-frame object arrays)
    allb = {k: [] for k in buf}
    for f in sorted(os.listdir(part)):
        if not f.endswith(".npz") or ".tmp" in f:
            continue
        z = np.load(os.path.join(part, f), allow_pickle=True)
        for k in allb:
            allb[k] += list(z[k])
    np.savez_compressed(final + ".tmp.npz", **{k: obj(v) if k in OBJ else np.array(v) for k, v in allb.items()})
    os.replace(final + ".tmp.npz", final)
    print(f"saved {tag}: {len(allb['t'])} frames", flush=True)


def main():
    mode = sys.argv[1]
    if mode == "fold":
        k, prot = int(sys.argv[2]), sys.argv[3]
        from refine_folds import fold_data
        d, sel = fold_data(k, train_on_other=False)
        sim = S4.configs()[(f"vr_{prot}", "simulated tracker")]
        cfg = dataclasses.replace(sim, split="train", model_path=f"experiments/results/pfvr_fold{k}.pt")
        collect(cfg, d, range(len(sel)), f"fold{k}_{prot}")
    else:
        trk, prot = sys.argv[2], sys.argv[3]
        cfg = S4.configs()[(f"vr_{prot}", "simulated tracker" if trk == "sim" else "TAPNext++ + sceptical")]
        collect(cfg, vr.load("dev"), range(70), f"dev_{trk}_{prot}")


if __name__ == "__main__":
    main()
