# Competitors and substitutes for a cloth 3-D state-estimation / tracking product

Researched 4 Dec 2026. About 15 tool calls. Licences were checked by reading the LICENSE files or README licence sections on GitHub directly where possible (raw.githubusercontent.com / GitHub API). Items marked **[unverified]** come from background knowledge and were not confirmed with a source in this round.

## 1. Open-source research systems usable as substitutes (licence, maturity, occlusion, uncertainty)

### Takeaway
No open-source project does the whole job: tracking a full garment (hidden parts included) from RGB-D, frame by frame, with calibrated uncertainty and a licence that allows commercial use. Cloth-specific systems (GarmentTracking, GarmentNets, ClothPose, MEDOR, cloth-funnels) are research code. Most have no licence file, which by default means no commercial rights, and none of them reports calibrated uncertainty. The components with the most permissive licences are exactly the ones this product uses: TAPNext (Apache-2.0, weights included), PhysTwin (MIT) and Warp (Apache-2.0). The strongest general 3-D/4-D trackers (CoTracker, SpatialTracker, MonST3R, DUSt3R) are non-commercial.

### Cited Findings
**Cloth-specific trackers and state estimators**
- GarmentTracking (CVPR 2023, category-level garment pose tracking, VR-Folding dataset). The repo has no LICENSE file (GitHub API returns no licence, and /LICENSE returns 404). It has 53 stars and the last push was Apr 2024, so it is dormant. — [GitHub](https://github.com/xiaoxiaoxh/GarmentTracking), [arXiv 2303.13913](https://arxiv.org/abs/2303.13913)
- The VR-Folding dataset is MIT-licensed on Hugging Face. This is separate from the code licence. — [HF dataset](https://huggingface.co/datasets/robotflow/vr-folding)
- GarmentNets (Columbia). The repo now redirects, and no LICENSE file was found at the expected path (404). Licence not established. — [GitHub](https://github.com/columbia-ai-robotics/garmentnets)
- cloth-funnels (Stanford): MIT licence, 50 stars, last push Aug 2025. It is a manipulation pipeline (canonicalisation and folding), not a tracker. — [GitHub](https://github.com/real-stanford/cloth-funnels)
- ClothPose: a repo dwxrycb123/ClothPose with an MIT licence and 8 stars turned up in search. I did not confirm it is the official code of the ClothPose paper. — [GitHub](https://github.com/dwxrycb123/ClothPose)
- UniGarmentManip: luhr2003/UniGarmentManip (56 stars) has no LICENSE file (404). It is a dense-correspondence manipulation method, not a tracker. — [GitHub](https://github.com/luhr2003/UniGarmentManip)
- MEDOR (mesh-based dynamics with occlusion reasoning, 2022): reasons about occluded cloth from single views. No official repo was found through GitHub search. — [arXiv 2206.02881](https://arxiv.org/pdf/2206.02881)
- ParticleFormer: GitHub search finds only a project-page repo (suninghuang19/particleformer_page, no licence). No released code or licence was found. — [GitHub search result](https://github.com/suninghuang19/particleformer_page)
- TrackDeform3D (IROS 2026): open-source markerless 3-D keypoint tracking for rope-like objects, branched rope-like objects and cloth, posed as a constrained optimisation. No LICENSE file was found (404), and it has 10 stars. — [arXiv 2603.17068](https://arxiv.org/pdf/2603.17068), [GitHub](https://github.com/roahmlab/trackDeform3D-core-tracking)
- CDCPD / CDCPD2 (UM-ARM-Lab): point-cloud tracker with geometric constraints that handles partial occlusion, mainly for ropes. The repo reports no licence and has 34 stars. — [GitHub](https://github.com/UM-ARM-Lab/cdcpd)
- RaggeDi (2024): diffusion-based state estimation of rags, sheets, towels and blankets from one RGB-D image. — [arXiv 2409.11831](https://arxiv.org/pdf/2409.11831)
- Diffusion dynamics with generative state estimation (2025): reports reconstructing crumpled cloth under heavy self-occlusion. — [arXiv 2503.11999](https://arxiv.org/pdf/2503.11999)
- Cloth-Splatting (2025): 3-D cloth state from RGB supervision. The search summary says it is slow and needs an occlusion-free view to initialise. — [arXiv 2501.01715](https://arxiv.org/pdf/2501.01715)

**Newest direct academic competitors (Oct–Nov 2026)**
- ClothAtlas (arXiv 2610.16293, 12 Oct 2026). It identifies the garment and estimates its complete configuration together, from partial point clouds plus a library of canonical meshes. It uses graph-conditioned flow matching. New garments are added from canonical meshes without retraining. Evaluation used 221 candidate meshes and 22 held-out DexGarmentLab garments. Real-garment grasp-target error was 6.4 cm vs 15.4 cm for dense descriptor matching (8.3 cm vs 17.0 cm on occluded targets). Speed and calibrated uncertainty are not reported, and no code licence is stated. — [arXiv](https://arxiv.org/abs/2610.16293)
- ClothCode (arXiv 2610.14200, Oct 2026). One generative model does both full-garment state estimation from a partial point cloud and action-conditioned dynamics. It reports 78.9% task success on a Baxter robot with one ZED 2i camera. — [arXiv](https://arxiv.org/pdf/2610.14200)
- ClothCast (arXiv 2611.29369): "generative cloth world modelling under partial observability". Only the title was retrieved. — [arXiv](https://arxiv.org/pdf/2611.29369)

**Physics / Gaussian digital twins**
- PhysTwin (ICCV 2025): spring-mass physics plus Gaussians, built from videos. MIT licence, 497 stars, last push Aug 2026, so actively maintained. The interactive playground runs at about 37 FPS on an RTX 4090. The follow-up Boba (ECCV 2026) runs batched rollouts at 3,310 FPS aggregate on a 4090. Both are for simulation and real-to-sim, not online tracking with uncertainty. — [GitHub/README](https://github.com/Jianghanxiao/PhysTwin), [arXiv 2503.17973](https://arxiv.org/abs/2503.17973)
- Dynamic 3D Gaussians: repo code is MIT, but it depends on a CUDA rasteriser and external.py code under other (Inria-derived) licences. It is dormant (last push Dec 2023) and needs a multi-camera capture. — [LICENSE.md](https://github.com/JonathonLuiten/Dynamic3DGaussians/blob/main/LICENSE.md)

**General point trackers and 4-D foundation models**
- TAPNet family (TAPIR, BootsTAPIR, TAPNext, TAPNext++, TRAJAN): code under Apache-2.0, and the README says all released checkpoints, including TAPNext and TAPNext++, are also Apache-2.0. TAPNext++ claims 40x longer stable tracking, tracking through occlusion and re-detection. The repo is active (pushed Nov 2026). — [README licence section](https://github.com/google-deepmind/tapnet)
- CoTracker / CoTracker3 (Meta): the LICENSE.md is Attribution-NonCommercial 4.0 (CC BY-NC), so it is not usable commercially. 5.2k stars. — [LICENSE.md](https://github.com/facebookresearch/co-tracker/blob/main/LICENSE.md), [HF model card](https://huggingface.co/facebook/cotracker3)
- SpatialTracker (v1): the LICENSE is CC BY-NC 4.0. SpatialTrackerV2: no LICENSE at the expected path, and GitHub reports "NOASSERTION". — [SpaTracker](https://github.com/henry123-boy/SpaTracker), [SpaTrackerV2](https://github.com/henry123-boy/SpaTrackerV2)
- MonST3R: CC BY-NC-SA 4.0. DUSt3R: CC BY-NC-SA 4.0. Both are non-commercial. — [MonST3R LICENSE](https://github.com/Junyi42/monst3r/blob/main/LICENSE), [DUSt3R LICENSE](https://github.com/naver/dust3r/blob/main/LICENSE)
- VGGT (Meta): the licence was changed in July 2025 to allow commercial use (military excluded), but only the gated VGGT-1B-Commercial checkpoint. The original checkpoint stays non-commercial. — [VGGT README](https://github.com/facebookresearch/vggt)
- St4RTrack: no LICENSE file found (404). 158 stars. — [GitHub](https://github.com/HavenFeng/St4RTrack)

### Inferences
- An open-source substitute would have to be assembled from parts: a point tracker, a depth or 4-D model, a template-fitting step and a physics prior. That is the same assembly work this product has already done. Of the commercially usable parts, TAPNext (Apache), PhysTwin (MIT), Warp (Apache) and Isaac Lab (BSD-3) are the ones that matter. This means the product's own stack can probably be licensed cleanly, provided its ParticleFormer-style dynamics is its own code. It is worth auditing for any CoTracker / MonST3R / SpatialTracker dependency, because those are non-commercial.
- The biggest academic threat is the 2026 wave of generative full-garment estimators: ClothAtlas, ClothCode and ClothCast. Like this product, they infer hidden parts and support many meshes. ClothAtlas already addresses the "template must be known" weakness by picking the garment from a library. None of them reports calibrated uncertainty or frame-rate tracking, based on the abstracts read.
- Most cloth repos have no licence file. Legally, that means no rights are granted, so companies cannot simply ship them. This is an opening for a licensed, supported SDK.

### Gaps
- I could not confirm official code or licences for ClothPose, MEDOR, GarmentNets (the repo has moved), ParticleFormer, ClothFormer or Spring-Gaussian.
- I did not read the full papers for real-time speed or uncertainty metrics of ClothCode, ClothCast or SpatialTrackerV2.
- I did not check whether ClothAtlas or ClothCode will release code.

## 2. Commercial products (vision-based soft-body / cloth tracking, digital garment tools, simulators, physical-AI companies)

### Takeaway
I found no commercial product that sells cloth or garment 3-D state estimation from video as an SDK or API. Commercial players fall into four groups, none of which is a direct substitute:
- (a) Human markerless mocap (Move.ai, Wonder Dynamics/Autodesk). These track bodies, not cloth.
- (b) Garment design and simulation tools (CLO3D, Browzwear). These simulate cloth but do no perception.
- (c) Simulators (NVIDIA Isaac Lab / Newton / Warp). These are free, offer cloth simulation and could be used for synthetic data, but do no perception.
- (d) Vertically integrated laundry and textile robot companies (sewts, Weave, Dyna, Sunday, Syncere). Each builds its own perception in-house and does not sell it.

### Cited Findings
- Move.ai: the pricing page lists a "Pro" tier with custom pricing plus an enterprise option, and API access is usage-based. Third-party figures (e.g. "$16/mo") conflict with each other and are unverified. It is human-motion capture, not cloth. — [move.ai/pricing](https://www.move.ai/pricing), [Move docs](https://docs.move.ai/knowledge/move-ai-pricing-plans-credits); conflicting aggregator figure: [BityClips](https://bityclips.com/tool/move-ai/pricing)
- NVIDIA Isaac Lab 3.0 / Newton 1.0 (announced GTC 2026): cloth is a surface deformable simulated with the VBD (Vertex Block Descent) solver. Cloth self-contact is off by default. There is no perception pipeline. — [Isaac Lab deformables docs](https://isaac-sim.github.io/IsaacLab/main/source/concepts/deformables.html), [VBD solver](https://docs.nvidia.com/isaaclab/isaac-lab/how-to-guides/vbd-solver)
- Isaac Lab licence: BSD-3-Clause. NVIDIA Warp licence: Apache-2.0. — [IsaacLab LICENSE](https://github.com/isaac-sim/IsaacLab/blob/main/LICENSE), [Warp](https://github.com/NVIDIA/warp)
- The GAUGE benchmark (2026) found that even the best deformable simulations in Isaac Sim, Genesis and Newton have errors about one order of magnitude above real-world baselines. It names fast cloth motion as a main sim-to-real error source. — [arXiv 2608.05948](https://arxiv.org/pdf/2608.05948)
- sewts (Germany): sells the VELUM system, which feeds towels up to 1x2 m into industrial folding machines using in-house AI perception. It uses Dassault 3DEXPERIENCE for a development twin and FEM. It raised $7.6M. — [3DS lab page](https://3dexperiencelab.3ds.com/projects/lifestyle/sewts-gmbh), [The Robot Report](https://www.therobotreport.com/sewts-brings-in-7-6m-to-automate-the-textile-industry/)
- Weave Robotics: Isaac 1 laundry robot at $7,999 or $449/month. It still relies on teleoperators to correct failures. — [eWeek](https://www.eweek.com/news/weave-8k-laundry-robot-needs-humans/), [New Atlas](https://newatlas.com/robotics/weave-robot-isaac1-laundry-bed/)
- Dyna Robotics: showed laundry folding at CES 2026 and claims over 99% success in internal tests. It raised $120M in Sep 2025. — [heise](https://heise.de/-11133562)
- Sunday Robotics: claims 99.1% folding success in unfamiliar homes. A >$1B raise is reported only as speculation. — [Mike Kalil blog](https://mikekalil.com/blog/sunday-robotics-act-2/)
- Syncere (LUME lamp robot, from $2,699): raised an $11M pre-seed. — [TNW](https://thenextweb.com/news/syncere-lume-robot-lamp-11m-a16z)
- Covariant RFM-1 (Mar 2024): an 8B-parameter robotics foundation model trained on warehouse picking data. No public perception API was found. — [BusinessWire](https://businesswire.com/news/home/20240311948570/en), [IEEE Spectrum](https://spectrum.ieee.org/covariant-foundation-model)
- Physical Intelligence openpi: open code and weights for pi0, an action model rather than a state estimator. Licence not confirmed in this round. — [GitHub](https://github.com/Physical-Intelligence/openpi)

### Inferences
- The likely buyers (laundry and folding robot companies, textile automation firms) currently build perception in-house. Several (Dyna, Sunday) use end-to-end learned policies that may not need an explicit 3-D garment state at all. That is a substitute in the form of "don't estimate state". The product's pitch has to be the cases where explicit state helps: verification, safety and honesty reporting, planning, data labelling and evaluation, and debugging policies.
- Weave's dependence on teleoperation suggests unsolved robustness gaps that an uncertainty/coverage report could address, for example by flagging when to ask for human help. This is speculative.
- Simulators are complements: sources of synthetic training data and physics priors.

### Gaps
- CLO3D / Browzwear pricing and features were not checked this round. **[unverified]** Both are garment design and simulation tools with no video-based tracking.
- Wonder Dynamics / Autodesk Flow Studio pricing was not retrieved. **[unverified]** It was acquired by Autodesk in 2024 and tracks humans for VFX, not cloth.
- **[unverified]** Amazon hired Covariant's founders and licensed its models in 2024. Not re-checked here.
- I found no commercial perception API from a physical-AI foundation-model company that outputs deformable state.

## 3. Medical soft-tissue and other deformable domains (templates for a commercial SDK)

### Takeaway
Soft-tissue tracking in surgery has a closely matching research lineage but no off-the-shelf commercial SDK was found. The SuPer family (Yip lab, UCSD) combines model-based tool tracking with model-free deformable tissue tracking, and the STIR challenge benchmarks it. Rope and cable tracking (CDCPD, TrackDeform3D) is also research code. Across deformable domains, perception is sold only inside products such as robots, not as a separate SDK.

### Cited Findings
- SuPer is a surgical perception framework that combines tool tracking with deformable tissue tracking. Its successor SuPerPM adds learned non-rigid point matching trained on physically constrained simulation data. The authors call large deformation, occlusion and poor lighting unsolved. — [arXiv 1909.05405](https://arxiv.org/pdf/1909.05405v2.pdf), [SuPerPM arXiv 2309.13863](https://arxiv.org/html/2309.13863v3)
- The STIR challenge (2024) benchmarks point tracking in endoscopic deformable tissue. — [arXiv 2503.24306](https://arxiv.org/pdf/2503.24306)
- A 2025 preprint says deformable endoscopic SLAM/SfM still cannot handle large deformation and is not robust to occlusion by surgical tools. — [arXiv 2506.19388](https://arxiv.org/html/2506.19388v1)
- Deform360 (ECCV 2026): 198 deformable objects, 41 cameras, tactile grippers, 215 hours. It could serve as an evaluation set for generalisation beyond T-shirts. — [Pebblous blog](https://blog.pebblous.ai/blog/deform360-visuotactile-deformable-dataset/en/)
- A 2026 perspective paper on open challenges in deformable object manipulation exists and may help frame the gaps. — [arXiv 2602.22998](https://arxiv.org/pdf/2602.22998)

### Inferences
- The surgical setting is structurally the same as this product: template or model plus physics plus point tracking under occlusion. It suggests a validation template (a STIR-like benchmark with public metrics) more than a commercial competitor. Medical device regulation makes it a poor first market.
- Cable and rope (wire harness) tracking is a nearby market where the same filtering approach (template plus physics plus EnKF) carries over.

### Gaps
- I did not search specific surgical companies (Activ Surgical, Proprio, Medtronic Touch Surgery etc.) for deformable-tracking SDKs. Food handling and cable vendors (e.g. wire-harness automation) were also not checked.

## 4. Differentiators that matter, and where this product is weak

### Takeaway
Based on the sources, the product's defensible differences are:
1. Calibrated uncertainty plus an "honesty" coverage report. No competitor found reports this.
2. Online, frame-rate tracking (about 11 fps on a laptop GPU), where the newest academic competitors report no speed.
3. A commercially clean component stack (Apache/MIT/BSD).
4. No markers needed.

Its weaknesses against the 2026 field:
1. It needs a known template. ClothAtlas instead picks from a 221-mesh library.
2. It is validated only on T-shirts. Competitors evaluate on held-out garment sets.
3. Its training is mostly in simulation, and simulators are about 10x off real deformable behaviour (GAUGE).
4. End-to-end robot policies may avoid explicit state estimation altogether.

### Cited Findings
- ClothAtlas handles meshes of different topology and adds garments without retraining. It identified the correct mesh for 22/22 garments from a flat view and 15/22 from a self-occluded view. — [arXiv 2610.16293](https://arxiv.org/abs/2610.16293)
- ClothCode reports full-garment estimation from a partial point cloud plus dynamics in one model, with 78.9% robot task success. — [arXiv 2610.14200](https://arxiv.org/pdf/2610.14200)
- Cloth-Splatting needs an occlusion-free initial view and is slow. — [arXiv 2501.01715](https://arxiv.org/pdf/2501.01715)
- TAPNext++ explicitly claims tracking through occlusion and re-detection under Apache-2.0. Anyone can use the same occlusion-capable 2-D tracking layer, so it is not a moat. — [tapnet README](https://github.com/google-deepmind/tapnet)
- Sim-to-real gap: deformable simulations are about an order of magnitude off real measurements. — [GAUGE arXiv 2608.05948](https://arxiv.org/pdf/2608.05948)
- End-to-end folding robots claim around 99% success (Dyna, Sunday), and these are company claims. — [heise](https://heise.de/-11133562), [Mike Kalil](https://mikekalil.com/blog/sunday-robotics-act-2/)

### Inferences
- Calibrated uncertainty and an honesty report are the clearest gaps in the field. None of the cloth papers or products reviewed reports calibration (ECE or coverage). This should be the headline, backed by public numbers.
- Template dependence is the biggest competitive risk. Adding mesh-library identification, ClothAtlas-style, or category-level templates would close it.
- The T-shirt-only validation needs to grow to other categories (trousers, towels; Deform360 or VR-Folding categories) before any claim of generality.
- The 2-D tracker, physics engines and depth models are all commodities. The value lies in the fusion layer, calibration and reliability reporting.

### Gaps
- No public head-to-head numbers exist between this product and GarmentTracking, ClothAtlas or ClothCode on a common benchmark. VR-Folding is MIT-licensed and could be the neutral benchmark.
- I could not verify whether any company advertises cloth-state "confidence" outputs in a product.
