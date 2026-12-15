# Source-radiograph-level benchmark: dental implant brand identification (Bego / Bicon / ITI)

A fixed, **source-radiograph-level** evaluation protocol for the public Roboflow dataset
[`dental-implant-nyw2h/-dental-implant`](https://universe.roboflow.com/dental-implant-nyw2h/-dental-implant) (version 1, CC BY 4.0),
used by several 2023–2025 studies. Published results on it range from 98 to 99%, but random image/crop splits allow augmented copies of the same radiograph to appear in both training and test sets. Because patient identifiers are unavailable in this public export, this benchmark groups all augmented copies and near-duplicates by source radiograph, eliminating copy leakage across folds (while noting that patient-level independence across distinct radiographs cannot be verified without patient IDs).

**Data on Hugging Face:** [emad2001/dental-implant-brand-benchmark](https://huggingface.co/datasets/emad2001/dental-implant-brand-benchmark) (crops as PNG + `metadata.csv`, `folds.json`, `crops.npy`, baselines) and [emad2001/dental-implant-brand-classification](https://huggingface.co/datasets/emad2001/dental-implant-brand-classification) (full revision GPU/audit archive).

## The data
* 2,064 radiographs (640 × 640 px, mostly periapical with some panoramic-derived images; modality unannotated) from **1,011 Roboflow source prefixes**; Roboflow stores 1–3 augmented copies of many radiographs.
* 3,276 implant crops: **Bego 171, Bicon 1,879, ITI 1,226**. Each crop = reference bounding box + 15% margin per side, letterboxed to 224 × 224 px, grayscale. Note: ITI denotes Straumann Tissue Level / Bone Level systems manufactured by Institut Straumann AG, labeled `"ITI"` in the source export.
* Near-duplicate linkage (`dHash ≤ 12` of 256 bits across 2,127,590 distinct-prefix pairs) merges 3 pairs differing by ≤2 bits into **1,009 source-radiograph groups** (identical across all thresholds from 4 to 32 bits; 0 mixed-brand groups).

## The protocol
* **5 folds, grouped by source radiograph** (`benchmark/folds.json`, rep 0; scikit-learn `StratifiedGroupKFold`, stratified by brand).
  All augmented copies and near-duplicates of a radiograph stay in the same fold (minimum cross-split dHash distance across all 5 primary folds ≥33 bits; 0 overlap across all 15 partitions in reps 0–2).
* Fold k: train on `train`, select epochs / calibration temperatures / deferral thresholds strictly on `val` (primary crops of ~1/6 of the training groups, with validation groups and their augmented copies excluded from training), test on `test`.
* **Primary Test Set (`n = 1,590`) = one primary crop per implant of each test radiograph** (76 Bego, 934 Bicon, 580 ITI across 1,009 groups, of which 337 groups [33.4%] contain ≥2 implants totaling 918/1,590 [57.7%] implants). Every primary implant is tested once over the 5 folds. *(In exploratory unblinded clinical review, 3 flagged Bicon entries—1 confirmed empty 1-px annotation box and 2 morphologically suspected mislabels—yield an exploratory `n = 1,587` sensitivity set; `n = 1,590` remains primary.)*
* Because implants cluster within radiographs, report **stratified source-radiograph-cluster bootstrap 95% CIs** (`B = 10,000` resamples) as the primary comparison for accuracy, macro-F1, Bego recall, and between-model differences (`revision_v1.1/scripts/revision_cpu_analyses.py`), with radiograph-level paired tests as complementary sensitivity analyses.
* Do not use reference bounding boxes at test time for anything except cropping (a box-derived mask leaks the label location). End-to-end automated workflows must also account for localization (YOLO11n / RF-DETR).

## Files (`benchmark/`)
| file | content |
|---|---|
| `crops.csv` | one row per crop: `idx`, `brand` (0 Bego, 1 Bicon, 2 ITI), `brand_name`, `source_group`, `primary`, `test_fold`, `original_file` (Roboflow v1 file name), `roboflow_split`, `box_idx`, box `cx, cy, w, h` (normalised, full precision) |
| `folds.json` | the folds: `folds[i]` with `rep`, `fold`, `train`, `val`, `test` (crop indices). Use `rep` 0. |
| `build_crops.py` | rebuilds all crops from the Roboflow v1 export (reproduces the published crops; 4 crops may differ by one grey level in one pixel between OpenCV versions) |
| `evaluate.py` | scores a predictions CSV (`idx, p_Bego, p_Bicon, p_ITI` or `idx, pred`) per fold and pooled |
| `baselines/` | out-of-fold probabilities of DenseNet121 and ViT-B/16 (3 seeds each + 3-seed ensembles) in the evaluation format |

See [`revision_v1.1/`](revision_v1.1/) for cluster-bootstrap CIs, strictly validation-fitted calibration/deferral evaluations (`n = 1,590`), and standalone verification checks.

## Reference results on this benchmark (grouped folds, primary `n = 1,590` implants)

| method | input | accuracy (95% CI) | macro-F1 (95% CI) | Bego recall (95% CI) | notes |
|---|---|---|---|---|---|
| **ViT-B/16, 3-seed ensemble** (original) | crops 224 | **0.991** (`0.986–0.996`) | **0.972** (`0.957–0.986`) | **0.961** (`0.914–1.000`) | probabilities averaged over 3 seeds (14 errors) |
| **ViT-B/16, 3-seed mean** (original) | crops 224 | 0.986 (`0.982–0.991`) | 0.956 (`0.941–0.971`) | 0.912 (`0.859–0.960`) | mean across 3 seeds × 5 folds |
| **DenseNet121, 3-seed ensemble** (original) | crops 224 | 0.982 (`0.974–0.990`) | 0.953 (`0.930–0.973`) | 0.934 (`0.863–0.987`) | probabilities averaged over 3 seeds (28 errors) |
| DenseNet121, 3-seed mean (original) | crops 224 | 0.976 (`0.969–0.983`) | 0.935 (`0.915–0.954`) | 0.930 (`0.866–0.982`) | mean across 3 seeds × 5 folds |
| ViT-B/16 (retrained w/ val deferral) | crops 224 | 0.993 accepted | 0.976 accepted | 0.944 accepted | retrospective `val q(0.95)`: 93.6% cov (`102/1590` def, 41.2% of 17 err cut; all 4 Bego err confident) |
| DenseNet121 (retrained w/ val deferral) | crops 224 | 0.992 accepted | 0.973 accepted | 0.957 accepted | retrospective `val q(0.95)`: 92.9% cov (`113/1590` def, 53.8% of 26 err cut; 3/6 Bego err deferred) |
| Tiryaki et al. adaptation (5-CNN vote) | tight crops 224 | 0.967 (`0.955–0.977`) | 0.918 (`0.888–0.945`) | 0.750 (`0.641–0.851`) | panoramic-to-periapical adaptation |
| Lashaki et al. 3-brand extension (VGG-16) | whole image 128 | 0.841 | 0.753 | 0.488 | 3-brand extension absent from original study (vs `0.978` on faithful binary Bicon vs Bego) |

Automated localization (`n = 1,590`, single seed): one-stage `YOLO11n` accuracy `0.964` / macro-F1 `0.903` / Bego recall `0.697`; one-stage `RF-DETR Small` `0.969` / `0.915` / `0.750`; two-stage `YOLO11n → DenseNet121 (384 px)` **`0.977 / 0.950 / 0.961`**; `RF-DETR Small → DenseNet121` **`0.974 / 0.944 / 0.961`**.

## Citation
See `CITATION.cff` (version `1.2`). Please also credit the source dataset: Roboflow Universe, "Dental implant" (`dental-implant-nyw2h`), CC BY 4.0.
