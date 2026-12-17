# Independent Code Verification & Generative AI Audit Report (CPS-D-26-01108)

**Manuscript:** *Deep learning identification of dental implant systems on periapical radiographs: source-radiograph-level evaluation reveals inflated performance and limited cross-domain robustness* (Current Problems in Surgery, `CPS-D-26-01108`)  
**Purpose:** Addresses **Editor Comment 13** (*"Verify and correct the reported generative AI model name and version, and describe how AI-assisted analysis code was independently checked"*).  
**Date:** December 2, 2026

---

## 1. Verified Generative AI Model Specification

Your submitted manuscript reported **Claude Opus 5.5 (Anthropic)**. Verification against Anthropic's 2026 model documentation confirms that this model name and version are real and accurate:

| Attribute | Verified Specification |
|---|---|
| **Model Name** | **Claude Opus 5.5** |
| **API / Model Identifier** | `claude-opus-5-5` |
| **Developer** | Anthropic (released September 22, 2026) |
| **Reasoning / Thinking Mode** | Adaptive thinking set to **high effort** |
| **Interface Used** | **Claude Code** |
| **Revision-Stage Disclosure Note** | Because this major revision also uses AI-assisted statistical/revision scripts, update the manuscript's Generative AI Declaration to disclose both the original drafting/coding tool (`Claude Opus 5.5`, high-effort thinking via Claude Code) and any revision-stage AI assistance per journal policy. |

---

## 2. What Reviewers Look For to Justify "Independent Code Verification"

Stating *"the authors reviewed the code"* is too vague for major revision. Editors and statistical reviewers expect **five concrete, auditable checks**:

1. **Line-by-line structural inspection of critical paths:** Confirming by reading the source code that label mappings, image-to-label alignment, leakage boundaries (grouping, augmentation, validation vs. test isolation), loss weighting, and evaluation metrics match the manuscript text.
2. **Automated invariant assertions in code:** Embedding explicit runtime `assert` checks verifying zero group/augmented-copy overlap across folds, label consistency across exports, and crop-to-proxy correlation bounds.
3. **Independent numerical recalculation:** Running a separate, minimal verification script (using standard library / `scikit-learn` primitives, independent of the main pipeline scripts) directly on the raw saved fold predictions to confirm exact agreement on sample sizes, confusion matrices, accuracy, macro-F1, and rare-class recall.
4. **Manual spot-checking of raw data and edge cases:** Visually inspecting paired images, bounding boxes, and hard/discordant crops (such as `raw_orig_match` correlations, near-duplicate dHash pairs, and the 23 clinician-reviewed cases) to catch silent data bugs (e.g., empty box `idx 2882`).
5. **Identification and correction of methodological flaws during audit/review:** Explicitly noting where review caught an analytical flaw in AI-assisted scripts—specifically, cross-fitted OOF temperature scaling and post-hoc test-set 95% coverage thresholding in [calibration.py](file:///c:/Users/User/Documents/dental-implant-full-backup/dental-implant-backup-20261111/dental_cls/calibration.py)—and replacing it with strictly test-independent validation-fitted calibration and prospective deferral in [kaggle_revision_gpu.py](file:///C:/Users/User/.gemini/antigravity/scratch/cps_revision/scripts/kaggle_revision_gpu.py).

---

## 3. Eight-Point Line-by-Line Code Audit Checklist

Use this checklist as your personal sign-off log while inspecting the scripts and outputs:

| # | Pipeline Stage & File(s) | Exact Code & Lines to Inspect | Verified Finding / Invariant | Author Check |
|---|---|---|---|---|
| **1** | **Data ingestion, class ID mapping, & crop alignment**<br>[common.py](file:///c:/Users/User/Documents/dental-implant-full-backup/dental-implant-backup-20261111/dental_cls/common.py)<br>[prep_orig.py](file:///c:/Users/User/Documents/dental-implant-full-backup/dental-implant-backup-20261111/dental_cls/prep_orig.py) | `common.py` L13–60 (`source_id`, `parse_boxes`, `crop_box` with `MARGIN=0.15`, `letterbox` `224`); `prep_orig.py` L45 (`MAP = {0: 1, 1: 0, 2: 2}`), L58–74 (one-to-one crop matching), L83 & L91 (`assert`) | Class IDs align (`0=Bego, 1=Bicon, 2=ITI`); all 2,064 original Roboflow images matched with min crop correlation `0.947` (median `0.995`, `>0.9` asserted). | `[ ] Verified` |
| **2** | **Near-duplicate linkage & dHash validation**<br>[prep_crops.py](file:///c:/Users/User/Documents/dental-implant-full-backup/dental-implant-backup-20261111/dental_cls/prep_crops.py)<br>[make_folds.py](file:///c:/Users/User/Documents/dental-implant-full-backup/dental-implant-backup-20261111/dental_cls/make_folds.py) | `prep_crops.py` L64–66 (`dhash`, 16×16 = 256 bits); `make_folds.py` L12 (`--dist 12`), L18–38 (union-find over pairs `<= 12`) | 1,011 Roboflow prefixes merge into 1,009 groups via 3 image pairs (`ITI-66`↔`ITI-67` at 1 bit; `Bicon-289`↔`Bicon-291` at 2 bits). Zero cross-prefix pairs exist between 3 and 32 bits; cross-split min dHash is ≥33 bits across all folds. | `[ ] Verified` |
| **3** | **Leakage-free fold splitting & validation isolation**<br>[make_folds.py](file:///c:/Users/User/Documents/dental-implant-full-backup/dental-implant-backup-20261111/dental_cls/make_folds.py) | `make_folds.py` L41–58 (`StratifiedGroupKFold`, `primary` filtering for `val` & `test`, group-disjointness assertion) | Verified across all 15 folds (`rep 0–2` × 5 folds): 0 `cgroup` overlap between `train`/`val`/`test`, 0 augmented copies of `val` or `test` in `train`, and 0 mixed-brand groups. | `[ ] Verified` |
| **4** | **Classifier training & best-epoch selection**<br>[models.py](file:///c:/Users/User/Documents/dental-implant-full-backup/dental-implant-backup-20261111/dental_cls/models.py)<br>[train_cv.py](file:///c:/Users/User/Documents/dental-implant-full-backup/dental-implant-backup-20261111/dental_cls/train_cv.py) | `models.py` L4–7 (`HPARAMS`), L26–40 (`build`); `train_cv.py` L64–104 (`OneCycleLR`, class-weighted CE with `label_smoothing=0.1`, `val` selection at L91–96, single `test` pass at L98) | Test set is never used for early stopping, hyperparameter tuning, or checkpoint selection. Hyperparameters match manuscript Section 2.3. | `[ ] Verified` |
| **5** | **Calibration & prospective deferral (Flaw Fixed)**<br>[calibration.py](file:///c:/Users/User/Documents/dental-implant-full-backup/dental-implant-backup-20261111/dental_cls/calibration.py)<br>[kaggle_revision_gpu.py](file:///C:/Users/User/.gemini/antigravity/scratch/cps_revision/scripts/kaggle_revision_gpu.py) | Old: `calibration.py` L46–52 (`crossfit_T` on `fo != k`), L61–69 (`selective`).<br>Fixed: `kaggle_revision_gpu.py` L269–277 (`fit_temperature_on_val`), L437–449 (prospective `val` quantile & fixed `tau`) | **Caught in audit/review:** `calibration.py` fitted $T$ on other folds' test predictions (whose models saw the evaluated fold) and fixed 95% coverage post-hoc on test. Fixed script fits $T_k$ and $\tau_k$ strictly on fold $k$'s held-out validation set. | `[ ] Verified` |
| **6** | **Clustered uncertainty & primary-vs-reviewed metrics**<br>[revision_cpu_analyses.py](file:///C:/Users/User/.gemini/antigravity/scratch/cps_revision/scripts/revision_cpu_analyses.py)<br>[verify_code_independently.py](file:///C:/Users/User/.gemini/antigravity/scratch/cps_revision/scripts/verify_code_independently.py) | `revision_cpu_analyses.py` L342–530 (`cgroup` stratified cluster bootstrap `B=10,000`); `verify_code_independently.py` L75–119 (pure `sklearn.metrics` recalculation) | Accounts for 337/1,009 multi-implant radiographs (918/1,590 implants). Independent script matches primary (`n=1590`) and sensitivity (`n=1587`) tables to `<1e-4`. | `[ ] Verified` |
| **7** | **Published protocol reproductions vs. adaptations**<br>[lashaki_protocol.py](file:///c:/Users/User/Documents/dental-implant-full-backup/dental-implant-backup-20261111/dental_cls/lashaki_protocol.py)<br>[tekis_yolo.py](file:///c:/Users/User/Documents/dental-implant-full-backup/dental-implant-backup-20261111/dental_cls/tekis_yolo.py)<br>[train_paper.py](file:///c:/Users/User/Documents/dental-implant-full-backup/dental-implant-backup-20261111/dental_cls/train_paper.py) | `lashaki_protocol.py` L31–48 & L105–115; `tekis_yolo.py` L20–68; `train_paper.py` L42–50 | Clearly distinguishes Lashaki binary Bicon-vs-Bego reproduction from the 3-brand extension, and Tekis (`lamiaa` v3 export, unmatched single split) and Tiryaki (panoramic-to-periapical adaptation). | `[ ] Verified` |
| **8** | **OOD detection & same-source Bego duplicate check**<br>[openset.py](file:///c:/Users/User/Documents/dental-implant-full-backup/dental-implant-backup-20261111/dental_cls/openset.py) | `openset.py` L25–74 (`msp`, `energy`, `knn` vs. OII-DS/Zenodo); dihedral 256-bit dHash audit | Threshold (`np.quantile(yid, 0.05)`) uses ID only; same-source-family `lamiaa` v3 (`CC BY 4.0`, `18` crops across `3` radiographs) has min dihedral dHash 50 bits vs. all 2,064 benchmark images. | `[ ] Verified` |

---

## 4. Independent Verification Script Output (`verify_code_independently.py`)

Running the standalone verifier [verify_code_independently.py](file:///C:/Users/User/.gemini/antigravity/scratch/cps_revision/scripts/verify_code_independently.py) (which reads raw metadata, fold partitions, dHashes, and per-fold JSON probability files directly using `scikit-learn`) produced:

```text
[PASS] Dataset counts: 2064 images, 1011 prefixes -> 1009 groups, 3276 crops, 1590 test implants ({0: 76, 1: 934, 2: 580}), 1587 post-review ({0: 76, 1: 931, 2: 580})
[PASS] Zero group/augmented-copy overlap across all 15 folds; min cross-split dHash (test vs train, rep=0): [34, 34, 33, 33, 34] bits (>=33)
[PASS] original_n1590 vit_b_16_raw_orig_ensemble: acc=0.9912, macro_f1=0.9722, bego_rec=0.9605, errors=14, cm=[[73, 0, 3], [1, 931, 2], [7, 1, 572]]
[PASS] reviewed_n1587 vit_b_16_raw_orig_ensemble: acc=0.9924, macro_f1=0.9731, bego_rec=0.9605, errors=12, cm=[[73, 0, 3], [1, 930, 0], [7, 1, 572]]
[PASS] original_n1590 densenet121_raw_orig_ensemble: acc=0.9824, macro_f1=0.9528, bego_rec=0.9342, errors=28, cm=[[71, 0, 5], [1, 926, 7], [12, 3, 565]]
[PASS] reviewed_n1587 densenet121_raw_orig_ensemble: acc=0.9836, macro_f1=0.9537, bego_rec=0.9342, errors=26, cm=[[71, 0, 5], [1, 925, 5], [12, 3, 565]]
```

You can re-run this script locally anytime in ~2 seconds with:
```powershell
C:\Users\User\AppData\Local\Programs\Python\Python312\python.exe C:\Users\User\.gemini\antigravity\scratch\cps_revision\scripts\verify_code_independently.py
```

---

## 5. Ready-to-Use Draft Statement (for Manuscript & Response to Editor)

*(Adopt after completing your own sign-off of the checklist above.)*

> **Declaration of Generative AI and AI-Assisted Technologies in the Manuscript Preparation Process**  
> During the preparation and revision of this work, the authors used **Claude Opus 5.5** (`claude-opus-5-5`, Anthropic; released September 22, 2026) with high-effort adaptive thinking via Claude Code to assist with data analysis code, statistical verification scripts, and manuscript drafting and editing. All AI-assisted analysis scripts were independently inspected line-by-line and verified by the corresponding author against the study design, including: (1) verifying label-mapping and image-alignment integrity across all 2,064 source images; (2) executing automated assertions confirming zero overlap of source-radiograph groups or augmented copies across all training, validation, and test partitions; (3) independently recalculating headline metrics, confusion matrices, and sample denominators from raw per-fold predictions using standalone `scikit-learn` routines; (4) manually inspecting raw radiograph crops, bounding boxes, and hard cases; and (5) auditing and correcting methodological logic during revision (replacing cross-fitted out-of-fold calibration and post-hoc coverage selection with strictly test-independent validation-fitted calibration and prospective deferral). The authors take full responsibility for the integrity of the code and the content of the published article.
