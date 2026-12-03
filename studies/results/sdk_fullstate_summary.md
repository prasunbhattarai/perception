# SDK step 1 result: whole-garment filter state in the FULL 48-member EnKF (dev 70, simulated tracker)

Project metric restricted to the originally tracked particles (checked against the harness on base: medians 0.6682 vs
0.6680 VR-mid, 0.58764 vs 0.58763 VR start).

| Variant | VR-mid median (change; better on; p) | VR start median (change; better on; p) |
|---|---|---|
| base (today: tracked particles only) | 0.668 | 0.588 |
| full, start positions = truth at t0 (VR start: = flat template, realistic; VR-mid: oracle) | 0.620 (−7.2%; 73%; 1.4e-6) | **0.569 (−3.2%; 73%; 8.5e-5)** |
| full_prior, VR-mid, realistic start (flat template rigidly aligned to tracked points) | **1.002 (+50.0%; 10%; 2.7e-12)** | — |

Prediction: full VR start −4 to −8% (got −3.2%, below range); full_prior VR-mid −2 to +3% (got +50%: WRONG);
full oracle VR-mid −8 to −15% (got −7.2%). Pre-registered pass rule (VR start ≥ 3% AND full_prior VR-mid not worse
than +1%): **FAILED** (second clause). Decision: whole-object state is an OPT-IN SDK option for sessions whose template
matches the object's first-frame shape (e.g. a flat garment); default stays off, because a template that does not match
an already-folded object makes the estimate 50% worse. The single-model rollout (N7) overstated the gain
(−6.7% → −3.2% VR start inside the full filter).
