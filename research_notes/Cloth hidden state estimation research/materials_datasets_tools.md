# Fabric/Soft-Material Science for Identification, and the DOM Datasets / Benchmarks / Tools Landscape

Scope: (A) fabric mechanics, measurement (KES/FAST/drape/friction), mapping to simulator parameters, material identification from vision/touch/sound, e-textiles; (B) DOM and cloth datasets, benchmarks, simulators, surveys, SDKs.

Source-verification note: items marked **[verified]** were fetched or confirmed in search results this session. Items marked **[prior knowledge]** are well-known papers whose URLs I am confident of but did not re-fetch this session. The report writer should treat [prior knowledge] numbers with more caution.

---

## Q1. Which datasets provide ground truth for hidden/occluded parts, and how was it obtained?

### Takeaway
Full ground truth for hidden cloth comes almost only from simulation (VR-Folding, Cloth3D/ClothesNet/GarmentLab-type sims), where the whole mesh is known. Real-world datasets get partial ground truth in four ways: (1) motion-capture markers on keypoints (Coltraro et al. IJRR 2025), (2) invisible UV/IR markers seen by extra cameras (DOT, and STIR in surgery), (3) multi-view merged point clouds (RGBench, the sim-to-real cloth benchmark, the GarmentTracking real set), and (4) manual keypoint or polyline labels (SurgT, TrackDLO, the event-camera DLO set). None of the real datasets I found gives a dense, per-vertex ground-truth mesh of the hidden side of a crumpled garment.

### Cited Findings
**Simulation-based, full hidden-state ground truth**
- **VR-Folding / GarmentTracking.** Xue et al., "GarmentTracking: Category-Level Garment Pose Tracking", CVPR 2023. The dataset has 9,767 videos and about 790K multi-view RGB-D frames over 4 CLOTH3D categories (Shirt, Pants, Top, Skirt). Flattening is 5,871 videos (585K frames) and folding is 3,896 videos (204K frames). Volunteers wore an HTC Vive Pro and Noitom Hi5 gloves and manipulated garments in Unity with Obi cloth physics. The authors then re-rendered 4-view RGB-D at 10 FPS, masks, the full deformed mesh and NOCS labels, so the occluded geometry is known exactly from the simulator. There is no separate visibility/occlusion flag. The inputs are masked partial point clouds and the method is meant to reconstruct the occluded parts. **[verified]** — [arXiv 2303.13913](https://arxiv.org/html/2303.13913v2); [CVPR paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Xue_GarmentTracking_Category-Level_Garment_Pose_Tracking_CVPR_2023_paper.pdf)
- The VR-Folding release on Hugging Face is in zarr format. Per-frame fields include the cloth mesh (vertices and faces), a NOCS point cloud and grasp vertex IDs. **[verified]** — [HF robotflow/vr-folding](https://huggingface.co/datasets/robotflow/vr-folding)
- GarmentTracking real-world data: 4 Intel RealSense L515 cameras (640x480, 30 FPS, downsampled to 7.5 FPS), with the garment segmented manually from merged point clouds. Real results are **qualitative only**, with no real-world quantitative metrics. **[verified]** — [arXiv 2303.13913](https://arxiv.org/html/2303.13913v2)
- **ClothesNet** (Zhou et al., ICCV 2023): about 4,400 garment models in 11 categories, annotated with features, boundary lines and keypoints. It includes simulated environments for rearranging, folding, hanging and dressing. **[verified]** — [ICCV paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhou_ClothesNet_An_Information_Rich_3D_Garment_Model_Repository_with_Simulated_Clothes_ICCV_2023_paper.pdf); [arXiv 2308.09987](https://arxiv.org/pdf/2308.09987)
- **CLOTH3D** is the synthetic clothed-human dataset behind the garment meshes in GarmentNets and VR-Folding. **[verified]** that it is the mesh source — [GarmentTracking](https://arxiv.org/html/2303.13913v2). CLOTH3D itself is Bertiche, Madadi & Escalera, ECCV 2020. **[prior knowledge]** — [arXiv 1912.02792](https://arxiv.org/abs/1912.02792)

**Real-world, marker or multi-camera ground truth**
- **DOT (Textureless Deformable Object Tracking / "Textureless Deformable Surface Reconstruction with Invisible Markers")**: about 200 real deformable motions of rope, paper, cloth and hands. Invisible markers are imaged by **33 UV cameras**, and the authors claim accurate 3D reconstruction and correspondences "even in case of heavy occlusion". The cloth is white silk with a drawn grid, filmed swinging, shaking, blowing and stretching. One excerpt said the data would be released on publication, so public availability is unconfirmed. **[verified]** — [arXiv 2308.13678](https://arxiv.org/html/2308.13678v2)
- **Coltraro et al., "A Dataset/Benchmark for Cloth Sim-to-Real (dynamic cloth with MoCap)", IJRR 2025**: 120 recordings of 4 fabrics (cotton, denim, wool, polyester) in 2 sizes at several speeds. A motion-capture system tracks keypoints on the cloth surface, and the paper defines a metric for the sim-to-real gap of any cloth simulator. Data: Zenodo doi 10.5281/zenodo.14644526. **[verified via search summary]** — [IRI-UPC publication page](https://www.iri.upc.edu/publications/show/2996)
- **RGBench (Real Garment Benchmark)**, AAAI 2026: more than 6,000 garment meshes, a new simulator ("GarmentDynamics"), and real point clouds of 9 garments during grasp, fold and fling as ground truth. It uses a Piper bimanual robot and a RealSense D455, gives about 100 evaluation samples, and is CC-BY 4.0. The authors claim 20% lower sim error and about 3x speed over existing cloth sims. That is their own claim. **[verified]** — [arXiv 2511.06434](https://arxiv.org/pdf/2511.06434); [HF dataset](https://huggingface.co/datasets/RGBench/RGBench-Cloth-Sim2Real-v1)
- **Benchmarking the Sim-to-Real Gap in Cloth Manipulation** (Blanco-Mulero et al., 2023/RA-L 2024): real RGB-D point clouds of 3 cloths plus camera intrinsics and extrinsics relative to the manipulators. **[verified]** — [arXiv 2310.09543](https://arxiv.org/pdf/2310.09543)
- **ClothPose** (Xu et al., ICCV 2023): a real-world garment-pose benchmark built on a 600-garment repository in 10 categories, which tests robustness to occlusion. I did not get details on how its ground truth was obtained. **[verified existence]** — [ICCV paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Xu_ClothPose_A_Real-world_Benchmark_for_Visual_Analysis_of_Garment_Pose_ICCV_2023_paper.pdf)
- **4D-DRESS** (CVPR 2024): a real 4D human-clothing dataset of 64 outfits, 520 motion sequences and 78k textured scans. It covers garments on bodies, not manipulation. **[verified via search summary]** — [RGBench search context; project: arXiv 2404.18630](https://arxiv.org/abs/2404.18630v1)

**Surgical soft tissue (an analog for occluded or deforming surfaces)**
- **STIR, "Surgical Tattoos in Infrared"** (Schmidt et al., IEEE TMI): tissue is tattooed with ICG, an IR dye that visible-light algorithms cannot see. The labels appear only in the IR spectrum. The dataset has hundreds of stereo clips, in-vivo and ex-vivo, with more than 3,000 labelled points. Only start and end points are labelled, so the labels are not temporally dense. Data: doi 10.21227/w8g4-g548. There were STIR challenges in 2024 (held-out STIRC2024) and 2025 (Zenodo). **[verified]** — [arXiv 2309.16782](https://arxiv.org/html/2309.16782v1); [STIR 2024 challenge, arXiv 2503.24306](https://arxiv.org/html/2503.24306v1); [Zenodo 2025 set](https://zenodo.org/records/20191078)
- **SurgT** (Cartucho et al.): 157 stereo videos from 20 clinical cases, with camera calibration. Ground truth is **manual** per-frame annotation of visibly salient points. **[verified]** — [arXiv 2302.03022](https://arxiv.org/pdf/2302.03022)
- The invisible-marker trick (IR dye in STIR, UV ink in DOT) is the cleanest known way to get real ground truth that does not leak into the RGB input. **[verified for both]** — [STIR](https://arxiv.org/html/2309.16782v1); [DOT](https://arxiv.org/html/2308.13678v2)

**Rope / DLO**
- **TrackDLO data** (Xiang et al., Illinois): raw RGB-D for tip occlusion, mid-section occlusion and self-occlusion, released CC-BY on the Illinois Data Bank. Ground truth is built from keypoint/marker centroids. Code: github.com/RMDLO/trackdlo. **[verified]** — [Illinois Data Bank](https://experts.illinois.edu/en/datasets/data-for-trackdlo-tracking-deformable-linear-objects-under-occlus/); [ICRA'24 workshop poster](https://deformable-workshop.github.io/icra2024/spotlight/02_07_wdo_xiang_trackdlo.pdf)
- **CDCPD** (Chi & Berenson) was evaluated on Blender-simulated rope with simulator ground truth, using mean vertex-to-GT distance as the error. **[verified via search summary]** — [arXiv 2101.00733](https://arxiv.org/pdf/2101.00733); [arXiv 2011.00627](https://arxiv.org/pdf/2011.00627)
- **Event-camera DLO dataset** (FAU, Zenodo, June 2026): event plus frame camera, 2,300 frames and 5.5 GB of events, with per-frame ground-truth polylines. Companion paper: MotionDLO. **[verified]** — [Zenodo 20509480](https://zenodo.org/records/20509480); [MotionDLO arXiv 2608.22398](https://arxiv.org/pdf/2608.22398)
- No shared standard DLO benchmark exists. Each paper uses its own data and ground truth, so numbers are not comparable across papers. **[verified as synthesis of search]** — [UniStateDLO arXiv 2512.17764](https://arxiv.org/pdf/2512.17764)

**Material-property ground truth (not geometry)**
- Bouman et al. 2013 dataset: videos of **30 real fabrics** blowing in unknown wind, with measured stiffness, density and area weight. **[verified]** — [dataset page](https://people.csail.mit.edu/klbouman/pw/projects/materialproperties/dataset.html)
- Wang, O'Brien, Ramamoorthi 2011 database: 10 fabrics with raw images, fitted parameters and textures. See Q3. **[verified]** — [project page](https://wanghmin.github.io/publication/wang-2011-dde)

### Inferences
- For a DOM testing SDK, a practical ground-truth stack is: simulation for full hidden state; the Coltraro MoCap set and RGBench for real dynamics and sim-to-real; and DOT/STIR-style invisible markers when you build your own real rig. UV ink plus an extra UV-lit camera is the cheapest route to real hidden-side ground truth.
- An under-table or second-side camera, like DOT's 33 cameras, only gives ground truth for what *some* camera sees. Folded inner layers still need simulation or marker interpolation.

### Gaps
- I found no real dataset with a dense ground-truth mesh of fully self-occluded (folded or crumpled) garment layers.
- I could not confirm DOT's public release or ClothPose's ground-truth method.
- I did not verify FlingBot or Cloth Funnels data releases this session. Both are simulation-based (SoftGym/PyFleX) with real-robot evals. **[prior knowledge]** — [FlingBot arXiv 2105.03655](https://arxiv.org/abs/2105.03655); [Cloth Funnels arXiv 2210.09347](https://arxiv.org/abs/2210.09347)

---

## Q2. What standard metrics are used for cloth state estimation, and what are the leading numbers?

### Takeaway
The de-facto metrics come from the GarmentNets/GarmentTracking line. They are Chamfer distance in cm, **correspondence distance D_corr** (per-vertex L2 in cm, matched via NOCS), the threshold accuracies **A_3cm / A_5cm / A_10cm** (fraction of frames with D_corr under a threshold), and NOCS error. On VR-Folding, the best per-frame D_corr is about 3.3–4.6 cm for folding and about 8.6–16 cm for flattening. Rope uses node-to-curve error. Surgery uses point-tracking error and survival. Sim-to-real benchmarks use point-cloud distance between sim and real.

### Cited Findings
- GarmentTracking metric definitions: D_nocs is the point-wise L2 between predicted and GT NOCS. D_chamf is the Chamfer distance in cm between reconstructed and GT mesh points. D_corr is the point-wise L2 in cm between corresponding vertices, matched through NOCS. A_d is the fraction of frames with D_corr < d (3, 5, 10 cm). **[verified]** — [arXiv 2303.13913](https://arxiv.org/html/2303.13913v2)
- VR-Folding results (Table 1). Folding is reported as A3cm / A5cm / D_corr (cm) and flattening as A5cm / A10cm / D_corr. **[verified]** — [arXiv 2303.13913](https://arxiv.org/html/2303.13913v2)
  - Shirt: GarmentNets folding 0.8% / 21.5% / 6.40, flattening 13.2% / 59.4% / 10.54. GarmentTracking folding 29.8% / 85.8% / 3.88, flattening 30.7% / 83.4% / 8.63.
  - Pants: GarmentNets folding 16.2% / 69.5% / 4.43, flattening 1.5% / 42.4% / 12.54. GarmentTracking folding 47.3% / 94.0% / 3.26, flattening 31.3% / 78.2% / 8.97.
  - Top: GarmentNets folding 10.3% / 53.8% / 5.19, flattening 21.6% / 57.6% / 9.98. GarmentTracking folding 37.9% / 85.9% / 3.75, flattening 36.5% / 69.0% / 9.41.
  - Skirt: GarmentNets folding 1.1% / 30.3% / 6.95, flattening 0.1% / 7.9% / 18.48. GarmentTracking folding 23.5% / 71.3% / 4.61, flattening 5.4% / 39.4% / 16.09.
  - Starting from a perturbed first-frame pose instead of the GT pose costs little, for example 37.9% to 36.6% A3cm on Top folding.
- Wang et al. 2011 report fitting error as the weighted mean distance from simulated to labelled feature points: **0.89–3.24 mm** on 400x400 mm samples, typically 1–3 mm. **[verified]** — [Wang 2011 PDF](https://wanghmin.github.io/publication/wang-2011-dde/Wang-2011-DDE.pdf)
- For DLOs, TrackDLO reports node-to-piecewise-linear-curve frame error and claims the lowest error versus CDCPD, CDCPD2 and GLTP. UniStateDLO reports that CDCPD2's error drifts upward over a sequence, and that TrackDLO is better but still well above UniStateDLO's own error. **[verified via search summary]** — [TrackDLO poster](https://deformable-workshop.github.io/icra2024/spotlight/02_07_wdo_xiang_trackdlo.pdf); [UniStateDLO](https://arxiv.org/pdf/2512.17764)
- STIR is scored as endpoint error between tracked start and end IR-labelled points. SurgT is scored per frame. **[verified]** — [STIR challenge 2024](https://arxiv.org/html/2503.24306v1); [SurgT](https://arxiv.org/pdf/2302.03022)
- Coltraro et al. define a sim-to-real gap metric over MoCap keypoints. **[verified via search summary]** — [IRI-UPC](https://www.iri.upc.edu/publications/show/2996)
- The ShapeSense e-textile sleeve reports shape-reconstruction error from 3.11 mm down to 0.08 mm when angle sensing is added. That is a different setting: small, worn textile shapes. **[verified via search summary]** — [Sussex figshare HASCA 2021](https://sussex.figshare.com/articles/conference_contribution/Inferring_complex_textile_shape_from_an_integrated_carbon_black-infused_ecoflex-based_bend_and_stretch_sensor_array/23483288)

### Inferences
- A reasonable SDK metric set is Chamfer (cm), per-vertex correspondence error (cm), A_3/A_5/A_10, plus a **hidden-only** variant of D_corr that GarmentTracking does not report.
- The current state of the art leaves 15–75% of frames above 3 cm error on folding, so there is a lot of headroom.

### Gaps
- I found no source that reports per-vertex error separately for occluded versus visible vertices.
- I did not collect newer (2024–2026) VR-Folding leaderboards beyond GarmentTracking. Later methods probably exist but are unverified here.

---

## Q3. What parameter ranges do real fabrics span (priors for online material estimation)?

### Takeaway
Real apparel fabrics are **nonlinear, anisotropic and hysteretic**. Area density is about 0.11–0.33 kg/m² for common garments. KES bending rigidity B for light knits is about 0.002–0.05 gf·cm²/cm, while shirtings, wovens and denim are higher. KES shear stiffness G is about 0.3–1.2 gf/(cm·deg) for knits. Skin-fabric friction is about 0.27–0.78. Units and protocols vary across sources, so priors should be wide and log-scaled, and set per category (knit vs woven vs denim).

### Cited Findings
**Behaviour**
- Most real cloth shows nonlinear, anisotropic stretching and bending. Standard sims use linear isotropic models with hand-picked stiffness. Wang et al. fit a piecewise-linear anisotropic model using 6 data points and samples cut at 0°, 45° and 90° bias angles. More data points overfit. **[verified]** — [Wang, O'Brien, Ramamoorthi, "Data-Driven Elastic Models for Cloth: Modeling and Measurement", ACM TOG 30(4):71, SIGGRAPH 2011](https://wanghmin.github.io/publication/wang-2011-dde)
- The same paper names cloth "memory" (hysteresis/plasticity) as the probable cause of clustered local minima, with a 5–10% gap between local and global minima. It also notes that edge-curling (Navy Sparkle Sweat) is not captured by the model. **[verified]** — [Wang 2011 PDF](https://wanghmin.github.io/publication/wang-2011-dde/Wang-2011-DDE.pdf)
- Measurement method: stretching was measured on 400x400 mm samples under weights, with an unbalanced biaxial validation test (200 g and 400 g weights). Bending was measured as a **cantilever** of 4 cm-wide strips at 0°, 45° and 90° that are progressively advanced from a clamp, imaged from the side. Each material took about 24 h, 19 h of it optimization. **[verified]** — [Wang 2011 PDF](https://wanghmin.github.io/publication/wang-2011-dde/Wang-2011-DDE.pdf)
- **Area densities measured by Wang et al. (kg/m²)**: Ivory Rib Knit 0.276, Pink Ribbon Brown 0.228, White Dots on Black 0.128, Navy Sparkle Sweat 0.224, Camel Ponte Roma 0.284, Gray Interlock 0.187, 11oz Black Denim 0.324, White Swim Solid 0.204, Tango Red Jet Set 0.113, Royal Target 0.220. The full stiffness parameter sets are in the supplemental material. **[verified]** — [Wang 2011 PDF](https://wanghmin.github.io/publication/wang-2011-dde/Wang-2011-DDE.pdf)
- Real fabrics often have complicated nonlinear, anisotropic bending. Feng et al. estimate bending parameters from multi-view depth of a **Cusick drape test** with a learned regressor, holding stretch parameters fixed. **[verified]** — [Feng, Huang, Xu, Wang, "Learning-Based Bending Stiffness Parameter Estimation by a Drape Tester", ACM TOG 41(6), SIGGRAPH Asia 2022](https://wanghmin.github.io/publication/feng-2022-lbb)
- Clyde, Teran & Tamstorf propose an orthotropic hyperelastic model for woven fabrics, fitted to commercially available tests by inverse thin-shell FEM (Kirchhoff-Love, Catmull-Clark). The PDF was too large to fetch, so I have no numeric values. **[verified]** — [SCA 2017 paper PDF](https://www.math.ucdavis.edu/~jteran/papers/CTT17.pdf); [Disney page](https://disneyanimation.com/publications/modeling-and-data-driven-parameter-estimation-for-woven-fabrics)
- Miguel et al. (EG 2012), "Data-Driven Estimation of Cloth Simulation Models", is a follow-up measurement line. **[verified existence]** — [EG2012 PDF](https://cdfg.mit.edu/assets/files/DataDrivenCloth-EG2012.pdf)

**KES / FAST**
- KES-FB2 measures pure bending between curvatures K = ±2.5 cm⁻¹. B is the mean slope of moment versus curvature, in gf·cm²/cm. Some protocols use the slope between 0.5 and 1.5 cm⁻¹ averaged over MD and CD. 1 gf ≈ 0.981 cN. **[verified]** — [NCSU TPACC KES page](https://textiles.ncsu.edu/tpacc/comfort-performance/kawabata-evaluation-system); [Luible thesis, Univ. Geneva 2008](https://access.archive-ouverte.unige.ch/access/metadata/e0a58cdb-3438-450e-91c6-9ac6a2eea71d/download)
- Example ranges for cotton knits from a patent claim, not a general reference: B 0.002–0.050 gf·cm²/cm and G 0.30–1.20 gf/(cm·deg). Lower G means better drape. EMT is percent extensibility in the warp and weft directions. **[verified]** — [USPTO patent 5427156](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/5427156)
- Luible's 2008 thesis evaluates how accurately FAST- and KES-F-derived parameters work for static and dynamic virtual garment simulation, and proposes new methods where the standard ones fall short. This is the key reference for mapping KES to simulators. **[verified]** — [Luible thesis](https://access.archive-ouverte.unige.ch/access/metadata/e0a58cdb-3438-450e-91c6-9ac6a2eea71d/download)
- KES shear, tensile and bending values have been measured and plugged into mass-spring clothing simulation, including dynamic bending damping. **[verified]** — [Kim, KoreaScience](https://koreascience.kr/article/JAKO201111436237534.pdf)
- KES and FAST relationships to drape are studied in Cassidy's work (White Rose). **[verified existence]** — [Cassidy, Fabric Objective Measurement and Drape](https://eprints.whiterose.ac.uk/93388/7/CassidyFabric%20Objective%20Measurement%20and%20Drape.pdf)
- Bending units vary across sources (µN·m, gf·cm²/cm, 10⁻⁴ N·m²/m), so normalise before building priors. **[verified]** — [search compilation incl. Wang Y PhD 2016](https://etheses.whiterose.ac.uk/id/eprint/16070/1/Wang_Y_Design_PhD_2016.pdf)

**Friction**
- Skin–textile friction coefficient: one study reports means of 0.27–0.71, with large differences between subjects. A Japanese study reports 0.69–0.78, which it says is more than 2x fiber–fiber and several times fabric–fabric friction. Moisture roughly doubles skin–textile friction, and results depend on probe shape and sliding direction. **[verified via search summary]** — [Tribology Letters 2021](https://link.springer.com/article/10.1007/s11249-021-01560-5); [J. Japan Res. Assoc. Textile End-Uses](https://www.jstage.jst.go.jp/article/senshoshi1960/22/1/22_1_38/_article/-char/en)
- Fabric–fabric friction depends on yarn density and crimp height. One Tribology Letters method adapts a Kawabata instrument to measure it. I found no numeric cloth–cloth range. **[verified]** — [Tribology Letters](https://link.springer.com/10.1007/s11249-021-01502-1)

### Inferences
- Priors for online estimation could be: area density uniform on roughly [0.08, 0.40] kg/m², bracketing Wang's 0.113–0.324; bending log-uniform across about 2 orders of magnitude, separately for warp and weft; a shear prior; and friction about [0.2, 0.8]. Hysteresis and "memory" argue for a damping/plasticity parameter, or for tolerating a residual error floor of about 1–3 mm in fits.
- Each simulator's stiffness parameters are in its own units, so the KES-to-sim mapping must be calibrated per simulator. The drape-test approach (Feng 2022) and the cantilever approach (Wang 2011) are cheap to reproduce for calibration.

### Gaps
- I could not get the numeric stiffness tables from Wang 2011 (supplemental), Clyde 2017 (PDF too large), or a standard KES reference table for wovens and denim.
- I found no numeric range for cloth-on-cloth friction.

---

## Q3b. Estimating fabric type and material from images, video, touch or sound; e-textiles

### Takeaway
Vision-from-motion (Bouman 2013), drape-depth regression (Feng 2022) and tactile GelSight classification (Yuan 2017/2018) are the main established methods. E-textile strain/bend arrays can reconstruct textile shape at mm level, but only for small instrumented pieces. I found no strong audio-based fabric-identification source in this session.

### Cited Findings
- **Bouman, Xiao, Battaglia, Freeman, "Estimating the Material Properties of Fabric from Video", ICCV 2013.** Optical-flow motion statistics from masked video of cloth in unknown wind feed a regressor that predicts stiffness and area weight. The dataset has 30 fabrics, and the paper includes a human perceptual study. Predictions correlate with both the measured properties and human judgements. **[verified]** — [paper](https://people.csail.mit.edu/klbouman/pw/papers_and_presentations/iccv2013_bouman.pdf); [project](https://people.csail.mit.edu/klbouman/materialproperties.html)
- **Yuan, Mo, Wang, Adelson, "Active Clothing Material Perception using Tactile Sensing and Deep Learning", ICRA 2018.** A robot guided by Kinect squeezes clothes with GelSight and recognises 11 properties, including thickness, fuzziness, softness, durability, wearing season and washing method. Data: 153 garments and 6,616 explorations. CNNs process both the tactile data and the depth data used to choose where to explore. **[verified]** — [arXiv 1711.00574](https://arxiv.org/pdf/1711.00574); [project page](https://people.csail.mit.edu/yuan_wz/clothing-perception.htm)
- **Yuan et al., "Connecting Look and Feel"**: 118 fabrics, GelSight "flat" and "fold" data, with a public download (GelFabric). **[verified]** — [arXiv 1704.03822](https://arxiv.org/pdf/1704.03822)
- A physics-similarity network learns fabric and garment physics properties. **[verified existence]** — [arXiv 2112.10727](https://arxiv.org/pdf/2112.10727)
- **PhysGS** (2025): Bayesian Gaussian splatting for physical-property estimation. **[verified existence]** — [arXiv 2511.18570](https://arxiv.org/pdf/2511.18570)
- **E-textiles.** Sussex sleeve with carbon-black/Ecoflex bend+stretch sensors: optimisation-based shape inference, 3.11 mm error reduced to 0.08 mm by adding angle sensing. The earlier ShapeSense3D reported 0.44 mm error on a cone radius. **[verified via search summary]** — [figshare HASCA 2021](https://sussex.figshare.com/articles/conference_contribution/Inferring_complex_textile_shape_from_an_integrated_carbon_black-infused_ecoflex-based_bend_and_stretch_sensor_array/23483288)
- **E-textiles.** Fabric pressure/strain sensing for interaction (Columbia, UbiComp 2019) and distributed strain sensing along single fibres for smart clothing (2024). **[verified existence]** — [Columbia UbiComp19 PDF](https://www.cs.columbia.edu/~xia/publication/ubicomp19-fabric/ubicomp19-fabric.pdf); [PubMed 38507488](https://pubmed.ncbi.nlm.nih.gov/38507488/)

### Inferences
- A sensorised cloth, for example a strain-sensor grid sewn onto a test towel, could give *proprioceptive* ground truth for hidden regions in real tests. Current work covers only small sleeves and would need scaling and calibration against MoCap.

### Gaps
- I did not search audio-based fabric identification or recent video-based physical-parameter inference (e.g., differentiable-sim system ID such as DiffCloth). Those need follow-up.

---

## Q4. Surveys, benchmarks, simulators and SDKs: is there an existing DOM perception/testing system, and what does it lack?

### Takeaway
Many **simulation benchmarks** focus on manipulation policies: SoftGym, DaXBench, PlasticineLab, GarmentLab, DexGarmentLab, ClothesNet-env, RGBench. A few **sim-to-real fidelity benchmarks** exist (Coltraro MoCap, Blanco-Mulero, RGBench). Trackers such as TrackDLO and CDCPD are released as code. I found **no SDK that packages hidden-state cloth perception with standardised hidden-vs-visible metrics, real ground-truth rigs, and online material estimation**. That gap is what this project fills.

### Cited Findings
**Surveys**
- Longhini et al., "Unfolding the Literature: A Review of Robotic Cloth Manipulation", arXiv 2407.01361 (2024; Annual Review of Control, Robotics, and Autonomous Systems). It emphasises how variation in physical properties affects generalisation. **[verified]** — [arXiv 2407.01361](https://arxiv.org/html/2407.01361v2)
- Gu et al., "A Survey on Robotic Manipulation of Deformable Objects: Recent Advances, Open Challenges and New Frontiers", arXiv 2312.10419 (Dec 2023). Covers more than 150 studies on perception, modelling and manipulation. **[verified]** — [arXiv 2312.10419](https://arxiv.org/pdf/2312.10419)
- McKenna & Oyekan, "Open Challenges in Deformable Object Manipulation", arXiv 2602.22998 (2026). Focuses on task specification and scalability. **[verified]** — [arXiv 2602.22998](https://arxiv.org/html/2602.22998v1)
- Kadi & Terzić, "Data-Driven Robotic Manipulation of Cloth-like Deformable Objects", Sensors 2023. **[verified]** — [PMC10007406](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10007406/)
- Sanchez, Corrales, Bouzgarrou, Mezouar, "Robotic manipulation and sensing of deformable objects in domestic and industrial applications: a survey", IJRR 37(7), 2018. **[prior knowledge]** — [DOI 10.1177/0278364918779698](https://doi.org/10.1177/0278364918779698)
- Zhu et al., "Challenges and Outlook in Robotic Manipulation of Deformable Objects", IEEE RAM 2022. **[prior knowledge]** — [arXiv 2105.01767](https://arxiv.org/abs/2105.01767)
- Yin, Varava, Kragic, "Modeling, learning, perception, and control methods for deformable object manipulation", Science Robotics 6(54), 2021. **[prior knowledge]** — [DOI 10.1126/scirobotics.abd8803](https://doi.org/10.1126/scirobotics.abd8803)

**Simulators and benchmarks**
- **GarmentLab** (NeurIPS 2024): built on Isaac Sim, with PBD and FEM physics and 20 tasks in 5 groups. **DexGarmentLab** (2025) adds dexterous hands. **[verified]** — [arXiv 2411.01200](https://arxiv.org/html/2411.01200v3); [arXiv 2505.11032](https://arxiv.org/html/2505.11032v3)
- **DaXBench** (ICLR 2023): a differentiable JAX framework covering multiple deformable types, whereas SoftGym covers a single type per its comparison table. **[verified]** — [arXiv 2210.13066](https://www.arxiv.org/pdf/2210.13066)
- **SoftGym** (Lin et al., CoRL 2020): built on NVIDIA FleX (PyFleX), with cloth, rope and fluid tasks. **[prior knowledge for details; verified as a listed benchmark]** — [arXiv 2011.07215](https://arxiv.org/abs/2011.07215); [RGBench comparison](https://arxiv.org/html/2511.06434)
- **PlasticineLab** (Huang et al., ICLR 2021): a differentiable MPM benchmark for elastoplastic objects in Taichi. **[prior knowledge]** — [arXiv 2104.03311](https://arxiv.org/abs/2104.03311)
- **RGBench / GarmentDynamics** (AAAI 2026): a real-garment fidelity protocol plus simulator. **[verified]** — [arXiv 2511.06434](https://arxiv.org/pdf/2511.06434)
- No independent head-to-head comparison of these simulators exists. The comparison tables come from each paper's own authors. **[verified as search finding]** — [RGBench](https://arxiv.org/html/2511.06434); [DexGarmentLab](https://arxiv.org/html/2505.11032v1)

**Open-source perception code**
- TrackDLO (github.com/RMDLO/trackdlo) and CDCPD/CDCPD2 for DLOs. DLOFTBs is a B-spline DLO tracker. **[verified]** — [TrackDLO poster](https://deformable-workshop.github.io/icra2024/spotlight/02_07_wdo_xiang_trackdlo.pdf); [DLOFTBs arXiv 2302.13694](https://arxiv.org/pdf/2302.13694)
- GarmentNets and GarmentTracking code (category-level NOCS garment pose). **[verified as papers; code repos not checked]** — [GarmentTracking](https://arxiv.org/abs/2303.13913)

### Inferences
- What existing tools lack, relative to a DOM perception/testing SDK:
  1. There is no **hidden-region metric**. Evaluations use whole-mesh or visible-point error.
  2. There are no **real ground-truth harnesses**: no UV/IR invisible markers, MoCap or sensorised cloth packaged as reusable tooling.
  3. Material identification (Bouman, Feng, Yuan) and state estimation (GarmentTracking) are separate, and none couples **online material estimation with state tracking**.
  4. Sim benchmarks are policy-centric and measured against each paper's own simulator, with no cross-simulator fidelity standard. Coltraro and RGBench start to address this.
  5. Each DLO paper uses its own dataset, so there is no common leaderboard.

### Gaps
- I did not inventory 2025–2026 SDK-style frameworks such as Genesis, Isaac Lab deformables, MuJoCo flex or NVIDIA Warp cloth this session. The claim that no such SDK exists is based on the benchmarks found and should be double-checked against those.
- I did not verify a cloth-specific "Papers with Code" leaderboard.
