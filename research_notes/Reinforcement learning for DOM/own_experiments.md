# Own experiments for the RL research (4 Dec 2026)

Dev 70 T-shirts, real TAPNext++ output on patterned cloth, current noise; headline metric (median over garments).
Today's gate = "sceptical" GRF (reject > 3 sd from the ensemble or > 0.5 in front).

## R1 — How much could ANY learned decision about tracker observations gain? (`studies/rl_oracle_gate.py`)
| Gate | VR-mid (change; better on) | VR start (change; better on) |
|---|---|---|
| today's GRF | 0.672 | 0.640 |
| O2: GRF + also reject the bad ones it keeps (oracle) | 0.666 (−0.9%; 54%) | 0.626 (−2.3%; 73%) |
| **O1: accept exactly the correct ones (oracle)** | **0.624 (−7.1%; 76%; p 1e-6)** | **0.598 (−6.6%; 90%; p 3e-12)** |
| simulated tracker (80% re-ID; reference) | 0.670 (−0.3%) | 0.589 (−8.0%) |
Prediction (O1 within 1% on mid; 0.61–0.63 on start): mid WRONG (headroom is 7%), start held. Reading: the headroom is
in ACCEPTING correct observations that GRF wrongly rejects, not in catching more bad ones.

## R2 — Learned gate, supervised (`studies/rl_learned_gate.py`; MLP on 9 features, 5-fold CV by garment)
Classifier on held-out garments: AUC 0.93–0.96 vs 0.86–0.92 for GRF's distance statistic; accepts 91–94% with
precision 94–95%. In the filter (accept iff p >= 0.5, no hand rules):
| | VR-mid | VR start |
|---|---|---|
| learned gate | 0.676 (**+0.6%**; better on 41%; p 0.02) | 0.669 (**+4.6%**; 44%; p 0.04) |
Prediction (−2% to −4%) WRONG. Pass rule (>= 3% better on mid, start not worse): **FAILED**.

Diagnosis (`studies/rl_gate_diagnose.py`, decisions recomputed on the logged claims): VR-mid good observations wrongly
rejected 5.6% -> 2.9% of claims, but bad ones accepted 4.9% -> 5.5%. The observations the learned gate additionally
accepts (4.2% of claims) are only 75% correct (VR start 70%) and sit ~0.9 spacings from the ensemble: one bad
acceptance there costs more than one good one gains. 7.5% of claims are rejected by both gates though 32% of them are
correct (part of the oracle's gain no gate reaches yet).
Next (not run): soft trust (observation noise scaled by the classifier's confidence instead of accept/reject),
cost-sensitive training (bad acceptances weighted more), threshold sweep, retraining under the new gate (DAgger), then
REINFORCE fine-tuning through the filter (NG-RANSAC recipe) only if those leave a gap.
