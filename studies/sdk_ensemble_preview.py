"""Preview of the paired ensemble test from the per-garment files written so far (no rerun)."""
import json, glob, os
import numpy as np
from scipy.stats import wilcoxon
for ds in ("vr_mid", "vr_start"):
    def rows(tag):
        out = {}
        for f in glob.glob(f"harness_results/sdkens_{tag}_test_{ds}__*/ep/*.json"):
            r = json.load(open(f)).get("row")
            if r:
                out[os.path.basename(f)] = r["err_hidden"]
        return out
    B, M = rows("base"), rows("mix3")
    k = sorted(set(B) & set(M))
    if len(k) < 10:
        print(ds, "only", len(k), "paired garments so far"); continue
    a = np.array([M[x] for x in k]); r = np.array([B[x] for x in k])
    print(f"{ds}: n {len(k)}  3-model {np.median(a):.3f}  single {np.median(r):.3f}  change {100*(np.median(a)/np.median(r)-1):+.1f}%  "
          f"better on {100*np.mean(a < r):.0f}%  p {wilcoxon(a, r).pvalue:.1e}")
