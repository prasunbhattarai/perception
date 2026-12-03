"""Diagnostic for Step 4 option 1 (not a candidate): held particle chosen from the TRUE positions instead of the
ensemble mean, VR-mid, real tracker. Separates 'the input hurts in the filter' from 'the filter picks the wrong
held particle'. Usage: python -I studies/step4_held_oracle.py"""
import dataclasses, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "studies"), os.path.join(ROOT, "experiments")]
import numpy as np
from perception.filters import transitions
import step4_held as S
orig = transitions.PFTransition.__init__
def init(self, *a, **k):
    orig(self, *a, **k); self.held_oracle = True
transitions.PFTransition.__init__ = init
from perception.harness.runner import run
from perception.data import vr
d = vr.load("dev")
for ds, tag, ref, new in S.configs():
    if ds == "vr_mid" and tag.startswith("TAPN"):
        rows, _ = run(dataclasses.replace(new, name="s4h_oracle_vr_mid"), data=d)[:2]
        print("oracle held, VR-mid real tracker: median hidden", round(float(np.median([r["err_hidden"] for r in rows])), 4),
              "(filter-chosen 0.6993, reference 0.6722)", flush=True)
