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

## R3 — Soft trust and cost-weighted training (`studies/rl_learned_gate.py` variants soft2 / soft4 / cs3)
Same folds and features; vs today's gate (GRF), dev 70:
| Variant | VR-mid (change; better on; p) | VR start (change; better on; p) |
|---|---|---|
| hard (R2) | +0.6%; 41%; 0.02 | +4.6%; 44%; 0.04 |
| soft2: noise x (1/p)^2, reject p < 0.2 | −2.6%; 56%; 0.69 | +4.3%; 41%; 0.04 |
| soft4: noise x (1/p)^4, reject p < 0.2 | −1.2%; 51%; 0.94 | +2.3%; 41%; 0.24 |
| cs3: wrong observations weighted 3x, hard gate | +16.8%; 7%; 1e-12 | +8.4%; 40%; 7e-4 |
Predictions (soft −1 to −4%, cs3 −0 to −2%) WRONG. Pass rule FAILED; "positive sign" (better than GRF on both protocols)
NOT met by any variant. The cost-weighted classifier is offline MORE precise (96–98%) at GRF-like acceptance yet much worse
in the filter. Offline it rejects more correct re-found points (88% kept vs GRF 93%), but that is ~0.5% of all claims and
cannot explain +17%; the hard gate keeps more re-found points than GRF and is still worse. Leading explanation (untested):
distribution shift — all classifier numbers are computed on observations logged under GRF; under a different gate the
filter state and the features change. Not yet measured: what each gate actually accepts during its own run.
Implication for RL: a per-observation correctness label does not capture an observation's value to the filter; training
on the downstream error (DAgger-style retraining under the new gate, or REINFORCE through the filter, NG-RANSAC recipe)
is the principled next step, but only after measuring in-run acceptance.

## R4 — What does each gate do in its OWN run? (`studies/rl_gate_inrun.py`; fold 0 = 14 dev garments)
| Gate | VR-mid: hidden / used / precision / correct dropped / spread | VR start: same |
|---|---|---|
| GRF (today) | 0.616 / 88.7% / 94.8% / 5.5% / 0.195 | 0.608 / 91.3% / 96.1% / 4.3% / 0.145 |
| hard | 0.633 / 92.8% / 94.2% / 2.2% / 0.194 | 0.610 / 95.4% / 95.3% / 1.1% / 0.144 |
| soft2 | 0.650 / 98.8% / 90.7% / 0.0% / 0.197 | 0.607 / 99.4% / 92.6% / 0.0% / 0.145 |
| cs3 | 0.769 / 73.5% / 99.5% / 16.5% / 0.199 | 0.665 / 84.5% / 99.3% / 8.1% / 0.146 |
Prediction (spread +10% or more under learned gates; more wrong used in-run than offline): WRONG. Spread is unchanged
and the hard gate accepts in-run what it accepted offline (92.8% vs 91.5%). Distribution shift is NOT the general
explanation (only cs3 shifts: in-run it drops 16.5% of correct observations vs fewer offline).

Correctness vs the gate statistic z (distance to the ensemble mean in sd; logged claims): z 0–1: 72–75% of claims, 97–98%
correct; 1–2: 81–82%; 2–3: 65–67%; **3–6: 5–6% of claims, 47% correct, median distance 1.4 spacings**; > 6: 18–20%.
Reading (to be confirmed by an attribution oracle): the oracle's ~7% comes from correct observations that DISAGREE with
the forecast (they correct the largest drifts); judged against the forecast they are indistinguishable from wrong ones
(coin flip at z 3–6). No gate built on forecast-agreement features — supervised, DAgger or RL — can recover them; it needs
evidence independent of the forecast (visual re-identification of the tracked patch, tracker confidence, neighbour
motion). RL through the filter is not justified until such evidence is in the inputs.

## R5 — Which correct observations carry the oracle's gain? (`studies/rl_oracle_gate.py` O3far / O3near; dev 70)
| Today's gate (GRF) + … | VR-mid (change; better on) | VR start (change; better on) |
|---|---|---|
| O1 accept exactly the correct ones | −7.1%; 76% | −6.6%; 90% |
| **O3far: rescue correct rejected with z > 3** | **−3.5%; 74%** | **−3.0%; 89%** |
| O3near: rescue correct rejected with z <= 3 | −4.4%; 60% | +0.4%; 49% |
| O2: drop the wrong ones GRF keeps | −0.9%; 54% | −2.3%; 73% |
Prediction (O3far >= 60% of O1's gain; O3near <= −2%): WRONG in size — far carries ~45–50% of the gain, but it is the
only component that holds on BOTH protocols (74–89% of garments better). Near rescue matters on VR-mid only; dropping
GRF's wrongly kept observations matters on VR start. Reading: (1) correct-but-surprising observations (z > 3, coin-flip
correctness against the forecast) are a consistent ~3% that no forecast-based gate can recover; (2) in the near zone the
learned gates did rescue correct observations but also admitted wrong ones, which cost more. Both point to the same
missing input: evidence independent of the forecast (visual re-identification of the tracked patch). RL through the
filter is not indicated before that input exists.

## R6 (4 Dec 2026): visual re-identification features for the gate: FAILED

Appearance features (studies/rl_reid_features.py: 11x11 RGB NCC vs query patch and vs previous report, best over +-2 px) on the
rendered pattern videos, all 70 dev garments. Separation (studies/results/rl_reid_check.json), AUC image vs forecast:
z 1-3: 0.81 vs 0.63 (mid), 0.84 vs 0.65 (start); z 3-6: 0.62 vs 0.58 (mid), 0.72 vs 0.58 (start) -> far-band rule (>=0.75) not met.
Learned gate with the 2 extra features (5-fold CV, classifier AUC 0.96-0.97 vs 0.87-0.92 forecast stat), full filter vs GRF:
  reid        VR-mid +4.9% (worse, p 0.0007)   VR start +4.5% (worse, p 0.066)
  reid_soft2  VR-mid -0.3% (n.s., p 0.37)      VR start +4.5% (worse, p 0.31)
Verdict: fails the pass rule; prediction (-1% to -3%) wrong. A much better per-observation classifier again gives a worse
filter: the filter's error is not driven by per-claim correctness ranking. Observation-trust thread closed; RL not indicated.
