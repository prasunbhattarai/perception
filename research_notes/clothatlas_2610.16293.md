# ClothAtlas (arXiv 2610.16293, Oct 2026) — notes (2 Dec 2026)

Partial read (HTML cut off in Section V-B); numbers below are from the abstract and the method/Q1 sections.

- **Input:** segmented partial point cloud from ONE calibrated depth camera (no RGB). Library of 221 flat canonical
  garment meshes (1.8–2.0k vertices; dresses, tops, trousers).
- **Model:** conditional flow matching (graph transformer conditioned on PointNet++ features) samples the FULL vertex
  configuration per candidate mesh (30 Euler steps, 4 samples). Candidates are scored by point-to-surface fit,
  accumulated over frames, and pruned to the top 5 after 3 frames.
- **Identity:** per-vertex identity comes from the chosen canonical mesh, not a tracker, so it survives folds by
  construction.
- **Training:** simulation only (DexGarmentLab, 1,800 episodes, garment-disjoint split).

| Result | Number |
|---|---|
| Occluded-region Chamfer, correct mesh given (sim) | 12.0 mm median |
| Vertex p90 vs a deterministic network (sim) | 25.6 vs 36.1 mm |
| Identification from one self-occluded view | 15/22 vs 8/22 |
| Real robot grasp-target error | 15.4 → 6.4 cm (occluded targets 17.0 → 8.3 cm) |

- **Code/model:** not found (project page clothatlas.github.io not checked). Runtime and limitations not read.

**Relevance to us:**
- A learned full-shape prior from depth only, which is what our "never seen at the first frame" particles lack
  (plan §2.4).
- Its mesh-fit identity could re-anchor TAPNext++ labels after folds.
- Needs: code or weights, a canonical mesh of our garment, and per-frame segmented depth (we have it for RGBench).
- Revisit if code appears; not actionable now.
