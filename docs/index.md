# From Close-Up to Field: Do Transformers or CNNs Hold Up Better When a Scouting Robot Looks at Rice?

**Research Project — Computer Vision & Perceptive AI, Vietnamese-German University (VGU)**  
**Lecturer:** Thanh-Sach Le  
**Milestone:** G1 — Research Proposal (24 December 2026)  
**Status:** Proposed topic, awaiting lecturer approval. No experiment has been run yet; experimental results will be published starting at Milestone G4 (17 February 2027).

- **Live Project Page:** https://loctrinhcs.github.io/ai-rice-field-perception/
- **Repository:** https://github.com/LocTrinhCS/ai-rice-field-perception

---

## 1. Team

1. **Trịnh Đức Lộc**
2. **Trần Đăng Tư**
3. **Nguyễn Tiến Khoa**
4. **Võ Tự Đức**

---

## 2. Problem & Scope

A field-scouting robot or drone photographs rice plants under cluttered backgrounds, changing daylight, and motion blur. Public training datasets, however, often contain tightly cropped and centered lesions.

Mohanty et al. [1] reported **99.35%** accuracy on held-out images from the same collection, but only **31.4%** on images taken under different conditions. For a scouting robot, that drop means spraying healthy plants or missing infected ones.

- **Task:** Single-label classification of four rice leaf diseases: bacterial leaf blight, blast, brown spot, and tungro.
- **Scope:** Perception module only. We do not build or drive a robot; we evaluate classifiers under domain shift and conditions a field robot encounters.

---

## 3. Research Gap

Two recent preprints reach opposite conclusions on whether Vision Transformers transfer better than CNNs—because model size or training procedure differed across families:

| Study | Published Finding | Why the Question Stays Open |
|---|---|---|
| Benabbas et al., 2025 [2] | Trained on PlantVillage potato images and tested on field images: ViT-B/16 reached 61.41% macro-F1 vs. 30.15% for ResNet-50. | Model size and architecture are mixed: ViT-B/16 has 86M parameters vs. 25.5M for ResNet-50, while Swin-T (28M) reached only 35.19%. |
| Paul, 2026 [3] | Across three Bangladeshi rice datasets, a DINOv2 ViT collapsed as much as CNNs under cross-dataset shift. | Training method differed: the ViT was a frozen feature extractor with a linear classifier, whereas the CNNs were fine-tuned. |

We propose to compare CNNs and Vision Transformers on rice **with matched parameter counts and one shared fine-tuning protocol**.

---

## 4. Draft Research Questions & Hypothesis

*(Drafts to be refined and fixed at Milestone G3.)*

- **Draft RQ1.** With matched parameter count and one shared training protocol, does a transformer lose less macro-F1 than a CNN when moving from cropped close-ups to whole-field photos of rice?
- **Draft H1.** The transformer's domain drop is smaller than the CNN's in each of three random seeds. If not, H1 is not supported—and a negative answer is equally useful, agreeing with [3] under a fairer comparison.
- **Draft RQ2.** Does stronger data augmentation reduce the cross-domain drop more than changing the architecture family does?

---

## 5. Datasets & Known Risks

| Dataset | Role | Details |
|---|---|---|
| **Rice Leaf Disease Image Samples** (Sethy et al., 2020) [4] | Source domain (close-ups) | 5,932 images, 4 classes, Odisha, India; 300×300 patches of the diseased region cut from larger photos. |
| **Paddy Doctor** (Petchiammal et al., 2023) [5] | Target domain (field photos) & reproduction benchmark | 16,225 smartphone images from real paddy fields in Tamil Nadu, India; diseases plus healthy leaves. |

All four source classes exist directly in Paddy Doctor.

**Known Risks:**
- *Near-duplicate patches:* Patches cut from the same original photo may be near-duplicates; we plan to group visually similar images before splitting to avoid leakage.
- *Combined shift factors:* The two datasets differ in crop, camera, location, and season at the same time, so we measure the total cross-domain drop without isolating a single cause.

---

## 6. Planned Experiments

1. **Reproduce:** Fine-tune an ImageNet-pretrained ResNet-34 on Paddy Doctor and compare with the published **97.50% F1** [5], reporting both weighted-F1 and macro-F1.
2. **Compare:** Train matched pairs on close-ups and test on both domains:
   - ResNet-34 vs. DeiT-S (~22M parameters each, required);
   - ConvNeXt-T vs. Swin-T (~28M parameters each, if compute allows).
3. **Probe:** Repeat with stronger augmentation (RQ2), and evaluate under simulated **motion blur**, **low light**, and **partial occlusion**.

**Planned Measures:** Macro-F1 (main), weighted-F1, per-class recall, confusion matrix, domain drop (Δ Macro-F1), parameter count, and inference time across three random seeds (mean ± std).

---

## 7. Project Schedule

| Date | Milestone |
|---|---|
| 24 December 2026 | **G1** — Group registration & research proposal (this page) |
| 14 January 2027 | **G2** — Literature review (8–12 papers; close reading of ≥3) |
| 21 January 2027 | **G3** — Final research questions & locked experimental design |
| 17 February 2027 | **G4** — Reproduction run & first cross-domain results |
| 2 March 2027 | **G5** — Full report, PDF, reproducible code, and demonstration video |
| 3–4 March 2027 | **G6** — Final class presentation and project defense |

---

## 8. Relation to the Deep Learning Course Project

A separate rice leaf project in the Deep Learning course builds a multi-task U-Net from scratch for lesion segmentation and severity estimation. This project compares published pretrained classifiers under domain shift. The research question, models, experiments, and report are separate; both lecturers will be asked to confirm that sharing the application area and a source dataset is acceptable.

---

## 9. References

1. S. P. Mohanty, D. Hughes, M. Salathé. *Using Deep Learning for Image-Based Plant Disease Detection.* 2016. [arXiv:1604.03169](https://arxiv.org/abs/1604.03169)
2. W. Benabbas, M. Brahimi, S. Akhrouf, B. Fortas. *Rethinking Plant Disease Diagnosis: Bridging the Academic-Practical Gap with Vision Transformers and Zero-Shot Learning.* Preprint, 2025. [arXiv:2511.18989](https://arxiv.org/abs/2511.18989)
3. A. Paul. *Cross-Dataset Generalization of Bangladeshi Rice Leaf Disease Classifiers: Benchmark, Diagnosis, and Mitigation.* Preprint, 2026. [arXiv:2609.31709](https://arxiv.org/abs/2609.31709)
4. P. K. Sethy, N. K. Barpanda, A. K. Rath, S. K. Behera. *Deep feature based rice leaf disease identification using support vector machine.* Computers and Electronics in Agriculture 175, 105527, 2020. [doi:10.1016/j.compag.2020.105527](https://doi.org/10.1016/j.compag.2020.105527). Data: [Mendeley Data](https://data.mendeley.com/datasets/fwcj7stb8r)
5. Petchiammal A, Briskline Kiruba S, D. Murugan, Pandarasamy A. *Paddy Doctor: A Visual Image Dataset for Automated Paddy Disease Classification and Benchmarking.* CODS-COMAD 2023, 203–207. [arXiv:2205.11108](https://arxiv.org/abs/2205.11108). Data: [IEEE DataPort](https://ieee-dataport.org/node/10108)

---

## 10. AI Disclosure Statement

AI assistants (Claude / Gemini) were used to search for literature, check bibliographic details against arXiv and Crossref, help refine the proposal text, and scaffold the webpage/codebase. The team is responsible for reviewing all content and will update this statement at every milestone. No experimental results are reported here.
