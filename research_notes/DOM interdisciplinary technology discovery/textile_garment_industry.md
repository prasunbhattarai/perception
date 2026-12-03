# Textile engineering, materials science, garment and laundry industries as knowledge/technology sources for a complete DOM system

Researcher notes, 3 Dec 2026. Scope: fabric mechanics standards and data; garment CAD/pattern data; garment manufacturing automation; industrial laundry automation and consumer/2024–2026 folding robots; textile-recycling NIR sorting as material ID; smart textiles. Every number below carries a source link; DERIVED numbers show their calculation; ASSUMED inputs are labelled. Vendor figures are vendor claims unless stated otherwise.

Search budget note: ~30 tool calls. Several primary pages failed to load (Jensen Evolution Spider product page: HTTP 404/500; MDPI *Recycling* 6(1):11 NIR paper: HTTP 500), so some details come from search-result snippets of those pages and are flagged.

---

## Q1. Fabric mechanics measurement standards and data: can fabric-class parameters be looked up from a label instead of estimated online? How does fabric structure change bending, shear, friction, edge curl, wrinkle recovery?

### Takeaway
The textile field has mature bending-measurement standards (ASTM D1388 cantilever/heart-loop; KES-F; CAD-vendor "fabric kits"). But the inputs a label gives you, fibre content alone, do not determine bending or friction: construction (yarn count, sett, weave/knit) matters more. About 37–41% of labels are wrong anyway. The most useful material fact for this project is a DERIVED one. Typical apparel bending lengths (~0.8–1.7 cm) are smaller than the spacing of our 225-point template (~3–5 cm). So at our mesh resolution bending stiffness hardly constrains where buried cloth is. A material prior can therefore help only through other parameters (inextensibility, cloth-on-cloth friction, edge curl), not bending.

### Cited Findings

**Technology block 1: ASTM D1388 bending length / flexural rigidity (cantilever and heart-loop)**
- *Name/source:* ASTM D1388 "Standard Test Method for Stiffness of Fabrics", current edition D1388-23 — [ASTM store](https://store.astm.org/d1388-23.html); older text [D1388-14 at iTeh](https://standards.iteh.ai/catalog/standards/astm/3483d6c7-8505-4756-9b11-6af1c3ed7bf6/astm-d1388-14).
- *Original problem/field:* QC of fabric stiffness (textile testing).
- *Principle:* A fabric strip is pushed over the edge of a bench until it bends under its own weight to 41.5°. Half the overhang length is the bending length c. Flexural rigidity is G = W·c³ (W = weight per area). "Bending length is measured and flexural rigidity is calculated. Two procedures are provided" — [ASTM D1388](https://store.astm.org/standards/d1388). BIS definition: "half of the length of rectangular strip of fabric that will bend under its own weight to an angle of 41.5°" — [BIS draft](https://services.bis.gov.in/tmp/WCTXD5826246_01092024_1.pdf).
- *Knit caveat (PUBLISHED):* the heart-loop option is "suitable for fabrics that show a tendency to curl or twist". Some editions say the procedures suit woven better than knit fabrics. A 2.5 cm strip is satisfactory only "for fabrics having only a slight tendency to curl" — [ASTM D1388 listings](https://store.astm.org/d1388-14.html). So the standard itself flags single-jersey-type curl as a measurement problem.
- *Maturity:* class 3 (industrial QC). Bending parameters are used in DOM simulators, but not from standardised label lookups.
- *DOM problem:* material prior for the motion model (bending/drape), fold-radius prior.
- *Typical values:* no open table of typical bending lengths per fabric class was found (the ASTM text is paywalled). See the KES data below.

**Technology block 2: Kawabata Evaluation System (KES-F / KES-FB1..4)**
- *Name/source:* KES-F (Kawabata, Japan). Overview at [NC State TPACC](https://textiles.ncsu.edu/tpacc/comfort-performance/kawabata-evaluation-system).
- *Principle:* separate low-strain instruments for tensile/shear (FB1), pure bending (FB2), compression (FB3) and surface friction/roughness (FB4). B is the bending rigidity per unit width (gf·cm²/cm), taken as the mean of face-out and back-out slopes. One patent describes the slope as measured between curvature 0.5 and 1.5 cm⁻¹ — [search summary of USPTO 6861093 and KES literature](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6861093).
- *Published values (PUBLISHED, one study, cotton fabrics):* B = 0.0066, 0.0162, 0.0270, 0.1249 for four cotton apparel fabrics (knitted innerwear 100% cotton; knitted outerwear 95/5 cotton/PU; woven shirting 100% cotton; woven bottom-weight 100% cotton) — [fibre2fashion study PDF](https://static.fibre2fashion.com/articleresources/PdfFiles/60/5963.pdf). Caveat: in the snippet, the mapping of each value to each sample is only partly labelled. Outerwear knit = 0.0162 and woven shirting = 0.0270 are labelled. Innerwear knit = 0.0066 and bottom-weight = 0.1249 are inferred from the order. Units presumed gf·cm²/cm.
- *KES as simulator input:* "Fabric bending rigidity is the main input parameter in virtual garment simulation software, which uses KES-F mechanical properties" — [search summary, Taylor & Francis topic page](https://taylorandfrancis.com/knowledge/Engineering_and_technology/Materials_science/Kawabata_Evaluation_System).
- *Maturity:* class 3.
- *Cost:* KES instrument cost not found.

**DERIVED: bending length vs. our particle spacing**
- Peirce relation: c = (B / W)^(1/3), with B in gf·cm²/cm and W in gf/cm².
  - Woven cotton shirting: B = 0.0270 (PUBLISHED, above); W = 120 g/m² = 0.012 g/cm² (ASSUMED, typical shirting weight). c = (0.0270/0.012)^(1/3) = 2.25^(1/3) ≈ **1.3 cm**.
  - Knit innerwear: B = 0.0066 (PUBLISHED, mapping inferred); W = 150 g/m² = 0.015 g/cm² (ASSUMED). c = (0.44)^(1/3) ≈ **0.76 cm**.
  - Woven bottom-weight: B = 0.1249; W = 250 g/m² = 0.025 g/cm² (ASSUMED). c = (5.0)^(1/3) ≈ **1.7 cm**.
- Template spacing: 225 points = 15 × 15 grid (from the brief). For a garment panel spanning 50–70 cm (ASSUMED), spacing ≈ 50/14 to 70/14 ≈ **3.6–5.0 cm**.
- Ratio: bending length / spacing ≈ 0.15–0.5. On our grid, the bending energy of a fold has its curvature concentrated within one edge between grid points. So the cloth behaves almost like an inextensible sheet with near-zero bending resistance. This matches the brief's finding that hidden error is random scatter, not something a stiffness parameter could fix.

**Technology block 3: CAD-vendor fabric measurement kits (CLO Fabric Kit, Style3D bending tester)**
- *Name/source:* CLO Fabric Kit — [CLO manual](https://support.clo3d.com/hc/en-us/articles/360041074334-Fabric-Kit-Manual). Style3D automatic bending tester (laser sensors). Both are described in the [search summary of CLO/academic pages](https://jtatm.textiles.ncsu.edu/index.php/JTATM/article/download/20717/9716/75965).
- *Principle:* weigh the swatch, measure thickness, a cantilever-style bending test ("Contact Distance" against a ruler), and a stretch force-vs-length test. Swatches are 220 mm × 30 mm, cut in warp, weft and bias. Values go into the CLO "Emulator" to fit simulator parameters — [CLO Fabric Kit manual](https://support.clo3d.com/hc/en-us/articles/360041074334-Fabric-Kit-Manual).
- *Published accuracy:* CLO support says emulated fabrics are "about 90% accurate" — vendor claim, metric undefined ([CLO support](https://support.clo3d.com/hc/en-us/articles/115013660747/comments/360000452287)). Independent papers disagree. One says "the CLO fabric kit is a simple test, so accurate test results cannot be obtained". A comparison study found "the conversion from objective fabric measurement data to the required virtual simulation parameters varied significantly" between CAD systems. Manual measurement takes ~20 min per fabric — all from the [search summary of PMC12349057 / JTATM / Salford papers](https://pmc.ncbi.nlm.nih.gov/articles/PMC12349057/).
- *Negative evidence:* the same physical test maps to different parameters in different simulators. So even a measured fabric does not give one portable "true" simulator parameter set.

**Can parameters be looked up from fibre content? Evidence**
- Studies that predict KES bending/shear from construction find that construction variables dominate. In one plain-woven blend study, bending rigidity rose with lower polyester share, coarser yarn and higher sett, and "yarn count was the most important factor" — [core.ac.uk 297998452](https://core.ac.uk/download/297998452.pdf). A cotton-woven neural-network study ranked fabric weight as the top input, ahead of thickness and cover — [IIT Delhi thesis](https://ir.iitd.ac.in/bitstreams/2971a27e-9e76-4457-81e4-abbe6c9a5af1/download). No source reported R²/RMSE for predicting B from fibre content + weight + construction (negative result of search).
- Label reliability (PUBLISHED):
  - EU JACOP 2025 market-surveillance testing found 37% of tested clothing items (49 of 132) had non-compliant fibre labels. Blends were worst, with 64% failing for natural/artificial blends — [Intertek bulletin 2026](https://www.intertek.com/products-retail/insight-bulletins/2026/1547-eu-market-surveillance-finds-high-non-compliance-fibre-composition-labels/); [EU Transition Pathways](https://transition-pathways.europa.eu/textiles/library-and-support-resources/eu-testing-highlights-widespread-inaccuracies-clothing-fibre).
  - Circle Economy (2019, NL) scanned >10,000 garments with Fibersort: in 41% the composition label did not match — [FashionUnited](https://fashionunited.com/news/business/whatsinmyclothes-the-truth-behind-the-label/2020042333247).
  - Tomra/Siptex staff likewise said labels cannot be used as ground truth — [Tomra Sysav case](https://www.tomra.com/waste-metal-recycling/media-center/customer-stories/sysav-industri-ab).

**Fabric structure effects (knit edge curl)**
- Curl in plain (stockinette/single-jersey) knits arises from the 3-D geometry and elasticity of individual loops. Changing the horizontal/vertical knitting counts gives three regimes: side curl, top/bottom curl, and double curl. Modelled with B-spline yarn centrelines and force/moment balance, including contact — Tajiri, Murakami, Kobayashi, Tarumi, Sano, [arXiv:2410.13307](https://arxiv.org/abs/2410.13307) (Oct 2024; Keio press release [here](https://www.keio.ac.jp/en/press-release/20250307-1)).
- Measures in the literature (from snippets; not opened in full):
  - curling distance, de-curling force and de-curling energy — [Textile Research/JTI DOI 10.1080/00405000.2010.511802](https://informahealthcare.com/doi/abs/10.1080/00405000.2010.511802);
  - curl largest toward the middle of an edge in CVC single jersey — [vjol.info.vn](https://vjol.info.vn/index.php/dhcnhn/article/view/49066);
  - regression prediction of curl distance from fabric/yarn parameters; top/bottom curl smaller than side curl — [J-STAGE JTE 46(4)](https://www.jstage.jst.go.jp/article/jte2000/46/4/46_4_118/_article/-char/en);
  - tuck stitches reduce curl and yarn twist direction affects it — [IUT](https://people.iut.ac.ir/en/hasani/content/investigation-effect-fabric-structure-and-yarn-twist-direction-curling-behavior-single).
  - No standardised edge-curl test was found.
- DOM relevance: cut edges of jersey (T-shirt hems are usually stitched, but raw edges and the free edges of some knit pieces are not) roll up by themselves. That changes the visible silhouette and the corner/edge features a grasp planner targets. It is a structure-driven, not fibre-driven, effect.

**Wrinkle recovery, shear, friction class, Cusick drape, FAST**
- Not covered by sources opened in this round. I did not retrieve published numbers for Cusick drape coefficients, FAST (CSIRO) values, KES-FB4 friction (MIU) ranges per fabric class, AATCC/ISO wrinkle-recovery results, or ASTM fabric-on-fabric friction tests. See Gaps.

### Inferences
- A "look up material from the label" pipeline is the wrong tool for our main bottleneck. Labels are wrong 37–41% of the time. Fibre content does not set bending (construction does). And bending at our mesh resolution is sub-grid anyway (DERIVED above).
- The material property most likely to matter for the project's identified error ("in-plane drift of carried buried cloth", previous report) is **cloth-on-cloth friction** (does the buried layer slide with the top layer or stay?). It is measured by KES-FB4 / friction standards, not given by labels. A coarse friction class (e.g. smooth filament polyester vs. brushed cotton vs. jersey) is plausible as a prior, but I found no published per-class friction table in this round.
- **Knit vs woven** is a structure class that is cheap to detect (visually, or by its stretch when pulled) and changes several behaviours at once: edge curl, extensibility (knits stretch much more, which breaks the inextensibility assumption) and bending. A 2–3-class structure flag is likely more useful than a fibre lookup.
- Measured fabric → simulator parameters is not portable across simulators (CLO vs. others). So "calibrating our ParticleFormer motion model with KES data" would need our own mapping and validation, not a lookup.

### Gaps
- No open table of typical bending length / KES B / KES MIU per fabric class was found. The W values in the DERIVED calculation are ASSUMED.
- No quantitative R²/RMSE for predicting B from label-level data was found.
- Cusick drape, FAST, wrinkle-recovery (AATCC 66/128, ISO 2313/9867) and cloth-on-cloth friction tests: not retrieved. Their typical values remain unverified.
- Whether cloth-on-cloth friction class actually predicts buried-layer drift in our data is untested (it could be tested in simulation by varying friction and measuring the hidden-error scatter).

---

## Q2. Garment CAD and digital pattern data (CLO3D/Marvelous, Browzwear, Style3D, DXF-AAMA, EU Digital Product Passport): could a garment's sewing pattern serve as the template mesh and material prior?

### Takeaway
Technically yes, and research already does it at scale. GarmentCode/GarmentCodeData provides 115,000 parametric sewing patterns with 3-D drapes. Factory pipelines already parse DXF pattern files into robot trajectories (2026 denim-sewing deployment). But the EU Digital Product Passport is not expected before a delegated act planned for Q4 2027, and its public tier will carry fibre composition and care data, not mechanical parameters or patterns. So for an arbitrary garment, the pattern must still be inferred, not read.

### Cited Findings

**Technology block 4: Parametric sewing-pattern datasets (GarmentCode / GarmentCodeData, ETH Zurich)**
- *Source:* Korosteleva et al., GarmentCodeData, ECCV 2024, [arXiv:2405.17609](https://arxiv.org/abs/2405.17609v3); code at github.com/maria-korosteleva/GarmentCode (as reported in the [arXiv HTML](https://arxiv.org/html/2405.17609v3)).
- *Principle:* garments are programs that generate 2-D panels plus stitch correspondences. These are draped on parametric bodies with XPBD simulation.
- *Published specs:* 115,000 design samples, each with ground-truth sewing pattern, 3-D draped mesh, segmentation labels, UV maps, body measurements and design parameters. Tops, shirts, dresses, jumpsuits, skirts, pants. Bodies from a CAESAR-based statistical model. **Three** textile materials. The earlier Korosteleva & Lee dataset had 23,500 designs — [arXiv:2405.17609](https://arxiv.org/pdf/2405.17609).
- *Maturity:* class 1/4 (used in garment reconstruction research; using it as a DOM state template is not standard).
- *DOM problem:* template mesh with semantic panels and seams; a prior over garment shape families. Stitch lines give known non-stretch/double-layer regions (hems, seams), which are stiffer and visually distinct features.
- *Limitations:* only three materials, so it is not a material prior. Shape varies with body, not with laundry-state wear.

**Technology block 5: DXF pattern files as the digital thread to a robot cell (Siemens/Sewbo team, 2026)**
- *Source:* Narayanan, Ajith, Zornow, Calle, Herrero Lugo, Susa Rincon, Wen, Solowjow, "A Deployment Case Study in Robotic Apparel Automation: Digital Twin Integration, Interoperability, and Workforce Enablement", [arXiv:2606.16078](https://arxiv.org/abs/2606.16078) (15 Jun 2026, ICRA 2026 workshop, 4 pp.). Jonathan Zornow is the Sewbo founder ([Wikipedia: Sewbo](https://en.wikipedia.org/wiki/Sewbo)). A search snippet attributes the authors to Siemens, Sewbo and Levi's and mentions Siemens Plant Simulation / Process Simulate, but the arXiv abstract page fetched does not list affiliations.
- *What it does (PUBLISHED, abstract):* a "digital thread" parses DXF production drawings into process parameters and robot trajectories. A digital twin validates reach, layout and cycle time. A cobot is integrated with sewing equipment, welding and suction fixtures. Runtime seam monitoring and collision checking. Two staged factory deployments on denim shorts (2-D pocket operations; 3-D garment-shaping seams).
- *Published numbers:* **none** (no cycle time, success rate or cost in the abstract) — negative evidence on maturity.
- *Inference for DOM:* in manufacturing, the pattern file *is* the state template, because the cloth is a known flat cut panel held by suction fixtures. Perception reduces to small registration corrections.

**Technology block 6: EU Digital Product Passport (ESPR) for textiles**
- *Source:* [European Commission DPP textile page](https://single-market-economy.ec.europa.eu/single-market/digital-product-passport/textile-apparel_en): "Q4 2027: Planned adoption of the ESPR Delegated Act for textiles". Fibre composition is listed "as required under the Textile Labelling Regulation".
- JRC study (May 2026) proposals as summarised by SGS: basic info (fibre composition, identifiers, care instructions, a robustness score) publicly available. Scope ≥80% textile fibre by weight; excludes fabrics, yarns and e-textiles — [SGS SafeGuardS 09126](https://www.sgs.com/en/news/2026/07/safeguards-09126-eu-espr-jrc-study-proposes-dpp-content-requirements-for-textile-apparel) (secondary source). Also [Bureau Veritas summary](https://www.cps.bureauveritas.com/newsroom/eu-digital-product-passport-jrc-study-content-textile-apparel).
- EPRS proposed a phased rollout: a simplified DPP in 2027 and a "full circular DPP" by ~2033 — [EPRS STOA study](https://www.europarl.europa.eu/cmsdata/281452/05.1.a.%20EPRS_STOA_STUD_757808_DPP_textile_DraftPanel.pdf).
- *Maturity:* class 5 for DOM use (regulation not yet adopted).
- *Information it would give:* garment identity, fibre composition (which can still be wrong; see Q1 mislabelling) and care. **Not** sewing patterns or mechanical parameters in any proposal found.

**CLO3D / Browzwear / Style3D**
- The vendors' fabric digitisation is covered in block 3 (CLO Fabric Kit; Style3D laser bending tester). No open per-garment pattern + material database usable as a DOM prior was found. Vendor fabric libraries exist but their parameters are simulator-specific (see the cross-CAD conversion finding in Q1).

### Inferences
- For a research DOM system, **a pattern-based template is a better template than a generic grid**. Panels, seams, hems and plackets are physically different (double layers, stiffer, visually distinct). Seams are natural, re-identifiable landmarks, which may help the 35–44% re-identification problem. A GarmentCode-style parametric family could be fitted to the first, unfolded observation.
- The pattern does not make buried motion observable. It constrains topology and rest lengths (inextensibility), which our template already partly encodes. Expected gain is on the tracking/re-identification side, not the 98%-unobservable directions.
- Reading patterns/materials from a passport is not realistic before ~2028 and, per current proposals, will not include mechanics.

### Gaps
- DXF-AAMA / ASTM D6673 pattern exchange format details were not retrieved this round (format specifics unverified here).
- No public dataset pairing real garments' patterns with measured mechanics was found.
- Browzwear VStitcher / Style3D material-database access terms not checked.

---

## Q3. Garment and textile manufacturing automation: what do they do to avoid perception problems?

### Takeaway
Every successful manufacturing system removes the deformable-object problem rather than solving it. Sewbo makes fabric rigid (PVA stiffener, <10¢ per shirt). Softwear Automation keeps panels flat on vacuum/roller tables and tracks individual threads with >1,000 fps cameras. Jeanologia handles whole jeans only for laser marking, with fixed tooling. The 2026 Siemens/Sewbo deployment uses suction fixtures and DXF-driven trajectories. Softwear did not die: it paused orders until July 2022 and raised $20 M in Aug 2025. But after ~8 years, no published per-shirt production metric beyond 2018 targets was found.

### Cited Findings

**Technology block 7: Sewbo — temporary stiffening of fabric**
- *Source:* [Wikipedia: Sewbo](https://en.wikipedia.org/wiki/Sewbo); [TechXplore 2016](https://techxplore.com/news/2016-09-sewbo-robot-t-shirt-stiffened-fabric.amp); [CNN Money 2016](https://money.cnn.com/2016/10/11/technology/robots-garment-manufacturing-sewbo/index.html); ARM Institute funding noted in [arXiv:2503.00249](https://arxiv.org/pdf/2503.00249).
- *Principle:* impregnate cut panels with water-soluble polyvinyl alcohol so they become rigid sheets. An off-the-shelf UR5 manipulates them like sheet metal. Edges are temporarily joined by ultrasonic welding. A hot-water rinse removes the stiffener, which can be recovered.
- *Specs (PUBLISHED, 2016 coverage):* stiffener cost "less than 10 cents" per shirt (founder estimate). Not suitable for leather or waterproof materials. Patents pending in 10 countries.
- *Maturity:* class 3 (manufacturing); used in 2026 denim deployment work (block 5).
- *DOM relevance:* the extreme version of "change the object, not the perception". Not applicable to laundry/household garments.

**Technology block 8: Softwear Automation Sewbot**
- *Source:* Guizzo, "Your Next T-Shirt Will Be Made by a Robot", [IEEE Spectrum, 5 Jan 2018](https://spectrum.ieee.org/your-next-tshirt-will-be-made-by-a-robot).
- *Principle (PUBLISHED):* tracks individual threads rather than overall fabric outline, with cameras at ">1,000 frames per second". A 4-axis arm with a vacuum gripper does pick/place. Micromanipulators with linear actuators guide cloth through the sewing head at "submillimeter precision". A 360° conveyor with spherical rollers slides and rotates flat panels.
- *Throughput (PUBLISHED, planned):* Tianyuan Garments: one T-shirt "every 22 seconds" when fully operational; 21 lines; 23 million T-shirts/year target for Adidas; expected cost 33 US cents per shirt.
- *Fate:*
  - Paused new Sewbot orders until July 2022 ([search summary of 2021 robohub/IIT coverage](https://robohub.org/sewing-a-mechanical-future/)).
  - Aug 2025: $20 M Series B1 led by Bestseller, to "accelerate the completion of the robotics technology dedicated to t-shirt production" — [Textile World, Aug 2025](https://www.textileworld.com/textile-world/knitting-apparel/2025/08/softwear-automation-secures-20-million-in-series-b1-funding-round-led-by-strategic-partnership-with-bestseller/); [Bestseller](https://bestseller.com/news/bestseller-invests-in-automated-sewing-robots).
  - So in 2025 the T-shirt technology was still described as not complete, 7 years after the 22 s/shirt plan.
  - A 2021 aspiration of "1 billion t-shirts – 1,600–2,000 Sewbots" is a target, not a result ([Innovation in Textiles](https://www.innovationintextiles.com/the-return-of-the-sewbot)).
- *Negative evidence:* no published verification that the Tianyuan line reached 22 s/shirt was found.
- *DOM relevance:* high-frame-rate thread-level tracking of flat, single-ply fabric. This is texture-level re-identification under no occlusion. Transferable only to visible, flat cloth.

**Technology block 9: Jeanologia laser finishing + Handman robot cabins (Levi's F.L.X.)**
- *Source:* [Jeanologia laser page](https://jeanologia.com/garment/laser); [Fortune, 27 Feb 2018](https://fortune.com/2018/02/27/levi-strauss-tablets-lasers-market-jeans-model/); [designboom 2018](https://www.designboom.com/technology/levis-robot-laser-finishes-jeans-chemicals-03-02-2018/).
- *Specs:*
  - finishing time from 20–30 min to 90 s per pair (Levi's, via press — [search summary](https://www.business-standard.com/amp/article/technology/laser-worn-levi-s-are-the-start-of-something-big-118030400737_1.html));
  - Handman: two lasers and one robot per cabin; "two humans working with two robots can produce 10,000 vintage jeans in 24 hours" (vendor claim, [Jeanologia Handman](https://www.jeanologia.com/?p=13279)).
- *Principle for DOM:* garments are loaded onto fixed forms/fixtures so the laser sees a known geometry; the robot handles a fixture-constrained garment.
- 2025–26 status: not found.

**Manufacturing cutting/ply picking**
- Automated cutting (e.g. Gerber/Lectra) and ply-picking grippers were not researched in depth this round. I found no primary numbers for them (gap).

### Inferences
Manufacturing principles that make it work:
1. **Single ply, flat, on a table** (vacuum tables, roller conveyors). No hidden cloth.
2. **Fixtures/suction/stiffening** remove degrees of freedom.
3. **Known geometry from CAD/DXF**, so perception is only registration.
4. **Tiny, controlled motions** (micromanipulators) instead of large carries; drift stays small.

Implication for our system: the previous finding that hidden error is ~14% of the carried distance argues for the manufacturing idea of short, constrained moves. Examples: sliding on a surface, pinning the buried layer, or using a second contact to hold the lower layer during a fold. These reduce how far buried cloth drifts rather than trying to estimate it.

Even well-funded garment-manufacturing robotics took >7 years without a public production metric (Softwear). Full-garment handling remains unsolved in industry too.

### Gaps
- No independent production data for Softwear Sewbot lines.
- No numbers for automated ply separation (e.g. needle/electroadhesion grippers) were collected this round.
- arXiv:2606.16078 has no numeric results in its abstract; the full PDF was not read.

---

## Q4. Industrial laundry automation, consumer folding products and their fate, 2024–2026 laundry robots

### Takeaway
Industrial laundries reach 500–3,600 pieces/h by doing three things. They **hang or clamp items so gravity presents an edge or corner**. They **standardise the items** (towels, sheets, uniforms). They **keep a human at the hardest step** (feeding/spreading, ~600 sheets/h per operator). Robot cells now do the separation and corner-finding (Inwatec THOR 1,200–1,500 pcs/h; Sewts VELUM 500–700 towels/h). Consumer folders failed. Laundroid went bankrupt in 2019 with ~US$20 M debt; FoldiMate ceased in Aug 2021, and its machine needed pre-oriented garments. 2025–26 home robots are either teleop-assisted (Weave, 30–90 min/load) or demonstrated on one standard item (Dyna, napkins, 99.4%, 60% of human speed).

### Cited Findings

**Technology block 10: JENSEN feeders / separators (flatwork)**
- *Source:* Jenfeed Express brochure [PDF](https://jensen-group.com/files/Pictures/Produktmodul/Produkte/Jenfeed_Express/Jenfeed_Express_EN.pdf); [Express Plus](https://jensen-group.com/products/product-detail/express-plus.html); Evolution Spider ([product page](https://jensen-group.com/products/product-detail/evolution-spider.html), which failed to load at fetch time; the figures are from its search snippet).
- *Throughput (PUBLISHED, vendor):*
  - Jenfeed Express ~600 single hospital sheets/h per operator; Trio (3 stations) up to 1,800 sheets/h.
  - Express Plus: up to 600 single sheets or 400 king-size sheets/h per operator.
  - Evolution Spider separates/aligns towels and feeds a folder at "up to 600 towels per hour depending on type and size".
- *Principle:* an operator (or separator) places two corners into feed clamps. The machine then spreads the item by gravity hanging plus clamp travel and vacuum/brush spreading. Once two corners are known, the rest of a rectangle's state is determined. The Spider's exact mechanism could not be confirmed (page unavailable).
- *Maturity:* class 3.
- *Towel folder rate:* JENSEN folder rates were not found on pages opened.

**Technology block 11: Kannegiesser FA-X garment folding robots**
- *Source:* [FA-X 900](https://www.kannegiesser.com/es/en/products/detail/products/garment/fa-x-900.html); [FA-X 700](https://www.kannegiesser.com/fr/en/products/detail/products/garment/fa-x-700.html); [FA-X 1200 Servo](https://www.kannegiesser.com/es/en/products/detail/model-fa-x-1200-servo.html).
- *Throughput (PUBLISHED, vendor):* FA-X 700: 700 items/h ("reverse-belt folding principle"). FA-X 900: 900 items/h, "fully automatic", "automatic recognition and treatment of items". FA-X 1200 Servo: 1,200 items/h.
- *Principle:* garments arrive already hanging on hangers/conveyors from the tunnel finisher (a garment on a hanger is a canonical state). Belts and blades fold at fixed geometry. The feeding mechanism and recognition sensors are not described on the pages fetched (gap).
- *DOM implication:* the canonicalisation (hanging) is done upstream by the process.

**Technology block 12: Inwatec THOR robot separator (soiled-linen singulation) + RFID/X-ray**
- *Source:* [Inwatec THOR product page](https://inwatec.dk/products/thor-robot-separator); [Van der Kleij case](https://inwatec.dk/growing-piece-by-piece-how-wasserij-van-der-kleij-engineered-the-blueprint-for-scalable-laundry-automation/).
- *Throughput:*
  - THOR 1,200–1,500 pieces/h depending on item size (vendor).
  - Van der Kleij: 1,200–1,400 pcs/h with one robot (2020); ≥2,000 pcs/h with two (2021).
  - A Danish hospital laundry reported ~1,400 units/h, followed by chip reader, X-ray and 8-way sort.
  - X-ray unit up to 2,200 items/h.
  - THOR.Home 100–150 pcs/h.
  - (all from the [search summary of Inwatec pages](https://inwatec.dk/product/thor-robot-separator-2/))
- *Principle:* pick one item from a pile, lift it so it hangs (singulation by gravity), and identify it by RFID/camera. No state estimation of the pile is attempted.
- Also reported: Thielen T-Sorter (AI + RFID, up to 3,600 items/h) — single snippet, unverified.

**Technology block 13: Sewts VELUM (AI towel feeding, FANUC)**
- *Source:* [IFR case study](https://ifr.org/case-studies/intelligent-robots-for-commercial-laundries); [FANUC / Wäscherei Aschenbrenner](https://www.fanuc.eu/ad-en/node/2390).
- *Specs (PUBLISHED):* average 500–600 textiles/h (IFR); up to 700 towels/h (FANUC case, two cells). Two FANUC M-10iD robots per cell (12 kg payload, 1,400 mm reach). In use at Greif Textile Mietsysteme since Nov 2022. Payback 1.5–2.5 years.
- *Principle:* a vision system finds the grip point (texture, seams, corners). A "deformable materials model" predicts behaviour when gripped. The robot then hands the corners to a conventional feeder/folder.
- *Maturity:* class 1/3 (DOM in production).
- *Fit:* robot replaces the human corner-finding step; the rest is classic gravity/clamp handling. Sewts reportedly targets e-commerce returns next (IFR).

**Technology block 14: Laundroid (Seven Dreamers) — negative evidence**
- *Sources:* [TechCrunch, 23 Apr 2019](https://techcrunch.com/2019/04/23/the-company-behind-laundroid-files-for-bankruptcy/); [Japan Times](https://www.japantimes.co.jp/news/2019/04/24/business/corporate-business/tokyo-based-developer-laundry-folding-robot-files-bankruptcy); [IEEE Spectrum, Ackerman, 29 Apr 2019](https://spectrum.ieee.org/is-there-a-future-for-laundry-folding-robots).
- *Facts:*
  - Filed for bankruptcy at Tokyo District Court, 23 Apr 2019, citing insufficient funds.
  - Liabilities reported as ~US$20 M to ~200 creditors (Teikoku Databank), or ¥2.25 bn (German report). Not reconciled.
  - Planned price ~$16,000, with a hoped-for $2,000.
  - Reported folding speeds: "a load in a couple of hours" and "each shirt up to 10 minutes" — from the [search summary](https://www.ubergizmo.com/2019/04/company-that-made-16000-laundry-folding-robot-goes-bankrupt/).
  - IEEE Spectrum: the robot "didn't work all the time", "would likely have been absurdly expensive", and the scaled-down folding-only machine (2018) was "too complex to save the company".

**Technology block 15: FoldiMate — negative evidence**
- *Sources:* [Wikipedia: FoldiMate](https://en.wikipedia.org/wiki/FoldiMate); [IEEE Spectrum 2019](https://spectrum.ieee.org/is-there-a-future-for-laundry-folding-robots).
- *Facts:*
  - Price ~$1,000.
  - Pants had to be oriented and folded in half lengthwise before feeding; shirts had to be fed correctly; a person had to stay engaged throughout (IEEE Spectrum).
  - In Aug 2021 it told deposit-paying customers it was going out of business and arranged refunds (Wikipedia via search).
  - Difficulty bringing the complex product to mass production (Dealroom, secondary).
  - No official cause statement found. Current "FoldiMate" sales websites are reported as scams.

**Technology block 16: 2024–2026 laundry/folding robots**
- **Weave Robotics Isaac 0:**
  - 30–90 min per load; T-shirts, hoodies, pants, towels, undergarments; not large blankets ([Interesting Engineering](https://interestingengineering.com/ai-robotics/video-laundry-folding-home-robot); [New Atlas](https://newatlas.com/robotics/weave-robotics-isaac-robot-fold-laundry-teleoperation)).
  - $7,999 or $450/month; shipping in the Bay Area from Feb 2026.
  - "Blend of autonomy and teleoperation": a remote specialist takes over for 5–10 s corrections when the system detects it is stuck ([eWeek, 13 Feb 2026](https://www.eweek.com/news/weave-8k-laundry-robot-needs-humans/); [A3](https://www.automate.org/vision/industry-insights/in-the-fold-weave-takes-first-steps-into-the-home-with-laundry-folding-robot/anc)).
  - No published autonomy rate.
- **Dyna Robotics DYNA-1 (Apr 2025):**
  - 24-h napkin-folding run with 99.4% success and no human intervention, at 60% of human throughput.
  - Napkin count reported as >700, >800 or >850 depending on outlet — [Robotics & Automation News](https://roboticsandautomationnews.com/2025/05/01/dyna-robotics-unveils-breakthrough-in-robust-real-world-embodied-ai/90152); [RoboticsTomorrow press release](https://roboticstomorrow.com/news/2025/04/30/dyna-robotics-unveils-dyna-1-the-first-commercial-ready-robot-foundation-model-offering-fully-autonomous-round-the-clock-dexterity/24675); [Assembly Magazine](https://www.assemblymag.com/articles/99363-a-robot-learns-how-to-fold-napkins).
  - DERIVED rate: 700–850 napkins / 24 h ≈ 29–35 napkins/h.
  - Napkins are a single standardised, square item, and the metric is company-reported.
- **Research reference:** SpeedFolding (Berkeley, 2022) 30–40 folds/h vs 3–6 for earlier methods — [CITRIS](https://citris-uc.org/goldbergs-autolab-develops-speedfolding-method/); [arXiv:2208.10552](https://arxiv.org/pdf/2208.10552).

### Inferences
- **Industrial throughput comparison (DERIVED from the above):** feeders/folders 600–1,200 items/h, separators 1,200–2,000 pcs/h, AI towel cells 500–700/h, Dyna ~30/h, research ~30–40/h, Weave 30–90 min per load. That is a 15–40× gap between AI general manipulation and process-designed machines on standard items.
- Why the industry is reliable:
  1. **Standardised items** (rectangular linen, a fixed uniform catalogue).
  2. **Gravity singulation and hanging**: pick any point, lift, and the item hangs. A hanging item has no buried layers except near the gripper.
  3. **Find two corners, then clamps take over.** After that the geometry is mechanically determined.
  4. **Identity by RFID**, not vision.
  5. **A human at the hardest step**, with a robot only replacing the corner-finding.
  6. **Rejection paths:** X-ray rejects foreign objects; items that fail go back to a manual station.
- Consumer failures (Laundroid, FoldiMate) were cost and reliability failures with complex mechanisms. FoldiMate dealt with variability by pushing canonicalisation onto the user. Weave pushes failure recovery onto remote humans. All three confirm that hidden/ambiguous state is avoided, not estimated.
- For our SDK:
  - The evaluation harness should report **throughput and intervention rate** alongside VR-mid, as industry and Dyna do.
  - A "canonicalise by hanging/lifting" action family (lift by one point → hanging state → re-grasp the lowest point/corner) is the industry-proven way to reset the buried state to observable. It is an ACTION that reveals cloth, which the brief identifies as one of only three remedies.

### Gaps
- No pieces/h figure for JENSEN towel folders on the pages fetched. The Evolution Spider mechanism is unconfirmed (page down).
- Kannegiesser FA-X feeding/recognition mechanism not documented on public pages.
- Weave's autonomy/intervention rate, and Dyna's success on varied garments (not napkins): not published.
- Chicago Dryer and Girbau product throughputs were not collected this round.

---

## Q5. Textile recycling NIR/hyperspectral sorting as a material-ID technology

### Takeaway
NIR sorting is a production technology: Fibersort ~1 piece/s (~900–1,080 kg/h); Siptex/Tomra plant 4.5 t/h. It identifies fibre composition, including blends, from one surface scan. Its errors come from coatings, thin fabrics (light passes through), ageing and multi-layer items. The Centexbel validation of Fibersort shows sorted fractions often missing their target composition (e.g. a "100% polyamide" fraction measured 61% polyamide). It gives fibre class, which we argued (Q1) is a weak predictor of mechanics. As a DOM sensor it is a material-ID add-on, not a remedy for buried-cloth unobservability.

### Cited Findings

**Technology block 17: Fibersort (Valvan Baling Systems / Circle Economy, Interreg NWE)**
- *Source:* [Fibersort fact sheet (accuracy), Interreg NWE](https://vb.nweurope.eu/media/9160/wp-t1-extra-fibersort-fact-sheet-accuracy-final-copy.pdf) (PDF text extracted locally); [Innovation in Textiles launch](https://www.innovationintextiles.com/fibersort-launches-to-revolutionise-recycling-of-postconsumer-textiles).
- *Principle:* an NIR spectrometer scans each garment on a conveyor. Valvan algorithms "predict the fibre concentration in each textile ... including fibre blends", with optional colour sorting.
- *Capacity (PUBLISHED):* "Up to 1 piece per second. At 90% machine efficiency a throughput of 1080 kg/h can be obtained (3 garments in average per kg). An automated feed-in system is currently being developed." Launch coverage: ~900 kg/h. That means feeding was still manual, one garment laid flat at a time.
- *Accuracy (PUBLISHED, Centexbel, Mar 2019):* measured composition of each sorted fraction, versus the fraction threshold:

| Target fraction | Threshold | Measured composition |
|---|---|---|
| Cotton 100 | >95 | 98.5 |
| Co 65/PES 35 | >55/>20 | 74/26 |
| Co 50/PES 50 | >40/>40 | 54/46 |
| Co 35/PES 65 | >20/>55 | 44/56 |
| Co 50/Acrylic 50 | >40/>40 | 52/48 |
| Acrylic 100 | >95 | 97 |
| Wool 50/Acr 50 | >40/>40 | 42/58 |
| Wool 30/Acr 70 | >20/>60 | 27/73 |
| Wool 70/PA 30 | >70/>10 | 51/49 |
| Polyamide 100 | >80 | 61 |
| Viscose 80/PA 20 | >60/>10 | 72/28 |
| Viscose 100 | >95 | 90 |
| Polyester 100 | >95 | 82 |

  - The sheet itself says the technology "needs further adjustment to increase reliability on polyamide and viscose" and that figures are "indicative".
  - DERIVED reading: 4 of 13 fractions miss their own threshold (Wool70/PA30, PA100, Viscose100, Polyester100). (Note: search engines summarise these as "61% accuracy"; strictly, these are fraction purities, not per-item accuracy.)
- *Maturity:* class 3.
- *DOM problem:* material ID (fibre class) of a garment presented flat. Not through occlusion; it is a single-surface measurement.

**Technology block 18: TOMRA AUTOSORT textile line (Siptex, Sweden)**
- *Source:* [TOMRA textiles](https://tomra.com/en/solutions/waste-metal-recycling/applications/textiles); [Sysav/Siptex case](https://www.tomra.com/waste-metal-recycling/media-center/customer-stories/sysav-industri-ab); [IVL Siptex summary](https://www.ivl.se/download/18.19b39e311838a550c3c980c/1665655237207/Siptex_summary_221013.pdf).
- *Specs (PUBLISHED):* four NIR/VIS units; 4.5 t/h, ~24,000 t/yr on three shifts (IVL). NIR + VIS for fibre and colour; an electromagnetic sensor for metal (TOMRA, via search).
- *Accuracy:* no numeric purity found in TOMRA materials (negative).
- *Failure causes (PUBLISHED, LAB UAS study, via search summary):* coatings/finishes change readings depending on which side faces the sensor; very thin fabrics transmit NIR; ageing (especially cotton) causes misidentification — [MDPI Recycling 6(1):11](https://mdpi.com/2313-4321/6/1/11) (page returned HTTP 500 on fetch; details from snippet); [core.ac.uk 401911045](https://core.ac.uk/download/401911045.pdf).
- Siemens provides automation for Valvan Fibersort ([Siemens insight page](https://www.siemens.com/en-gb/company/insights/valvan-fibersort/), title only seen).

### Inferences
- Handheld/benchtop NIR could tell a DOM system "cotton vs polyester vs wool vs blend" at ~1 s per measurement. Since labels are wrong 37–41% of the time, measuring beats reading the label.
- **But fibre class has weak links to the quantities that matter.** Bending is construction-driven (Q1), and buried-layer drift is plausibly friction/structure-driven. A knit/woven flag (vision or a tug test) is likely more useful per dollar than NIR fibre ID.
- Black/dark fabrics are a well-known NIR-sorting problem in the recycling literature, but I did not retrieve a source in this round (gap).

### Gaps
- Cost of Fibersort/TOMRA units, and of handheld NIR devices, not found.
- Per-item (not per-fraction) identification accuracy not found.
- The dark-dye (carbon black) limitation was not sourced this round.

---

## Q6. Smart/functional textiles that could make garments easier to manipulate or self-reporting

### Takeaway
The deployed "smart" technology in textile handling is RFID identity tags (decades in industrial laundry; Datamars LaundryChip since 1990; UHF portals reading up to 500 tags in motion). It reports *which* item, not its shape. Knitted conductive-yarn strain sensors exist, but with low gauge factors (e.g. GF 3.5 over 10–40% strain) and hysteresis. No source was found for garment self-reporting of fold state for robotics.

### Cited Findings

**Technology block 19: UHF/HF RFID laundry tags**
- *Sources:*
  - Datamars LaundryChip (invented 1990); UHF Portal Plus reads up to 500 tags on textiles at walking speed; ML software filters stray reads ([RFID Journal](https://www.rfidjournal.com/machine-learning-aids-rfid-tag-reading-of-textiles); [RFID Journal portal article](https://www.rfidjournal.com/?p=67971)).
  - Xerafy TEX TRAK: up to 10 m read range, 200-cycle warranty (vendor) ([Atlas RFID](https://www.atlasrfidstore.com/xerafy-tex-trak-uhf-rfid-laundry-tag-70-mm-x-15-mm-m830/)).
  - "Close to 99–100%" read rate claimed by UBI Solutions/Fenotag (vendor claim) ([RFID Journal](https://www.rfidjournal.com/?p=69580)).
  - No independent field read rates found.
- *Maturity:* class 3; used in laundry sorting pipelines (Inwatec, block 12).
- *DOM use:* garment identity → retrieve that garment's pattern/material record (link to Q2). Several tags per garment panel could in principle give coarse panel localisation (speculative, class 5). RFID localisation through stacked cloth was not researched.

**Technology block 20: Knitted / capacitive textile strain sensors**
- *Sources:*
  - Knitted sensors work through changing contact between conductive loops; some show high hysteresis and low gauge factor. An interlock with conductive yarn gave GF 3.5 over 10–40% strain. Silver-coated nylon is preferred over steel yarn because of noise — [PMC7767045](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7767045/) and [TU Delft Sensors 20:7236](https://pure.tudelft.nl/ws/portalfiles/portal/86402312/sensors_20_07236_v2.pdf) (via search summary).
  - Capacitive knit + silicone interdigital sensor — [PMC search results](https://pmc.ncbi.nlm.nih.gov/articles/PMC9572287).
- *Maturity:* class 3 (wearables); class 5 for DOM.
- *DOM use:* an instrumented "test garment" whose seams carry strain/fold sensors could serve as **ground truth for buried-layer state in a benchmark**, not as a product feature. This would directly address the brief's point that no simulator has been validated on real stacked cloth.
- *Limitations:* strain sensors read stretch, while folding is mostly bending at near-zero strain. Bending/contact sensing (capacitive layer-on-layer contact) would be needed. Washability and wiring add stiffness and change the cloth.

### Inferences
- Garments will not self-report for household use (cost, washing, regulation: the DPP scope excludes e-textiles per the SGS summary).
- The most valuable smart-textile idea for *this research project* is an **instrumented calibration garment** that measures hidden state, used to validate simulators and estimators. Possible tech: printed markers on both faces, embedded capacitive contact sensors, RFID per panel. This attacks the "physics unknown / unvalidated on stacked cloth" problem rather than the deployed system.

### Gaps
- No paper found on garments that sense their own fold/contact state for robots (search returned only wearable strain sensing).
- RFID localisation accuracy through cloth stacks: not researched.

---

## Q7 (synthesis). Which industrial principles make cloth handling reliable, and can material knowledge reduce state-estimation difficulty?

### Takeaway
Industry gets reliability by **design of the process, not estimation**:
- constrain the cloth (fixtures, suction, stiffening, clamps, gravity hanging);
- standardise the items;
- reveal before acting (singulate, hang, find two corners);
- identify by tag;
- keep a human or a reject path at the hardest step.

Material knowledge helps only modestly with state estimation. Bending is sub-grid at our resolution (DERIVED), labels are 37–41% wrong, and fibre class is not construction. The best material priors to test are a knit/woven structure flag (extensibility, edge curl) and a cloth-on-cloth friction class (buried-layer drift).

### Cited Findings
- Constraint/stiffening: Sewbo PVA ([Wikipedia](https://en.wikipedia.org/wiki/Sewbo)); vacuum + roller conveyor + micromanipulators ([IEEE Spectrum 2018](https://spectrum.ieee.org/your-next-tshirt-will-be-made-by-a-robot)); suction fixtures + DXF-driven trajectories ([arXiv:2606.16078](https://arxiv.org/abs/2606.16078)).
- Singulation/hanging + RFID: Inwatec THOR 1,200–1,500 pcs/h ([Inwatec](https://inwatec.dk/products/thor-robot-separator)); clamp-fed spreaders ~600 items/h per operator ([JENSEN Jenfeed Express](https://jensen-group.com/files/Pictures/Produktmodul/Produkte/Jenfeed_Express/Jenfeed_Express_EN.pdf)).
- AI only at the corner-finding step: Sewts VELUM 500–700/h ([IFR](https://ifr.org/case-studies/intelligent-robots-for-commercial-laundries)).
- User/teleop canonicalisation in consumer products: FoldiMate pre-orientation ([IEEE Spectrum 2019](https://spectrum.ieee.org/is-there-a-future-for-laundry-folding-robots)); Weave remote correction ([eWeek](https://www.eweek.com/news/weave-8k-laundry-robot-needs-humans/)).
- Label unreliability: 37% ([Intertek](https://www.intertek.com/products-retail/insight-bulletins/2026/1547-eu-market-surveillance-finds-high-non-compliance-fibre-composition-labels/)); 41% ([FashionUnited](https://fashionunited.com/news/business/whatsinmyclothes-the-truth-behind-the-label/2020042333247)).

### Inferences
Concrete implications for the research DOM system (ranked by fit with the brief's measured facts):
1. **Action-side borrowing (attacks the real bottleneck):** add an industrial "reset" primitive: lift one point → hang → grasp the lowest point or two corners → lay flat. It makes the state observable and resets the ensemble's hidden uncertainty. This mirrors THOR/Spider/VELUM. Cost: requires a robot (none in hand), but it can be evaluated in simulation now.
2. **Short-carry / pinned-layer folding (attacks buried drift):** manufacturing keeps motions small and constrained. Since hidden error scales with carried distance (~14%), fold strategies that slide rather than carry, or that hold the lower layer, should cut hidden scatter. This is testable in VR-Folding simulation without hardware.
3. **Pattern-aware template (secondary; tracking/re-ID):** GarmentCode-style panels and seams as template structure and re-identifiable landmarks.
4. **Material prior (secondary):** knit/woven flag and friction class as conditioning inputs to the motion model. **Do not** expect bending parameters to help, given the DERIVED c ≈ 0.8–1.7 cm vs 3.6–5.0 cm spacing. Fibre ID via NIR or label is low value.
5. **Evaluation borrowing:** report throughput (items/h), intervention rate and success over long unattended runs (Dyna 24 h, Weave interventions), as well as VR-mid.
6. **Benchmark ground truth:** an instrumented or two-sided-marker calibration garment to validate simulators on stacked cloth (speculative, class 5).

### Gaps
- No published industrial machine attempts to estimate buried layers. Absence of evidence is consistent with "industry avoids hidden state", but this is inference, not a cited statement.
- The friction-class → buried-drift hypothesis is untested. Suggested check: in simulation, vary cloth-cloth friction across a realistic range and measure the hidden-error scatter per cm carried. The realistic range itself was not sourced this round.
