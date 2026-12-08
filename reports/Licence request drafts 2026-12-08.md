# Licence request drafts (8 Dec 2026)

These are for the user to send. Claude has not contacted anyone.

## Why these are needed
- Both SDK models are trained on **VR-Folding** (Hugging Face card: MIT).
- VR-Folding's garments were "selected from the CLOTH3D dataset" (GarmentTracking paper, CVPR 2023).
- The ChaLearn challenge built on CLOTH3D says the data "cannot be used for commercial purposes".

Sources:
- https://huggingface.co/datasets/robotflow/vr-folding
- https://arxiv.org/abs/2303.13913
- https://chalearnlap.cvc.uab.cat/challenge/40/description/
- https://arxiv.org/abs/1912.02792

**Two questions to settle:**
1. Does CLOTH3D's licence allow commercial use of models trained on data derived from it?
2. Did the VR-Folding authors' MIT licence intend to cover the garment meshes?

## Draft 1: to the CLOTH3D authors (Bertiche, Madadi, Escalera; Universitat de Barcelona / Computer Vision Center)

Subject: CLOTH3D - commercial licence for models trained on derived data

Dear Dr. Escalera, Dr. Madadi and Dr. Bertiche,

I am developing software that estimates the hidden state of deformable objects, such as garments, for robot manipulation. I trained small neural models on the VR-Folding dataset (Xue et al., CVPR 2023), whose garment meshes were selected from CLOTH3D. I do not redistribute any CLOTH3D meshes; only the trained model weights would ship.

Could you tell me whether CLOTH3D's licence allows commercial use of models trained on CLOTH3D-derived data? If it does not, is a commercial licence available, and on what terms?

Thank you for creating and sharing CLOTH3D.

Best regards,
[name, company, contact]

## Draft 2: to the VR-Folding / GarmentTracking authors (Xue et al., Shanghai Jiao Tong University; robotflow on Hugging Face)

Subject: VR-Folding - licence scope for the garment meshes

Dear authors,

Thank you for VR-Folding and GarmentTracking. I trained a garment hidden-state model on VR-Folding for a robot-perception product.

The Hugging Face card lists VR-Folding as MIT. The paper notes that the garments come from CLOTH3D, whose challenge terms exclude commercial use. Could you confirm whether the MIT licence covers the garment meshes and simulated vertex data, and whether you have permission from the CLOTH3D authors for that? If commercial use is not covered, I would be grateful for any guidance.

Best regards,
[name, company, contact]

## If permission is not granted: the clean-data route
Retrain on garment meshes with a commercial licence. Options:
- our own procedurally generated T-shirt patterns;
- purchased commercial 3D garment assets with a training-data clause;
- own scans.

Pair them with:
- simulated motion: Newton, Apache-2.0, and the now-fixed garment simulator;
- own real recordings, with depth camera and hands.

Then re-run the pre-set tests. Note: the 7 Dec experiments showed sim-only training (C) transfers poorly, so a clean replacement probably needs real recordings or VR-quality motion, not just simulation.
