# Dental implant brand identification – a source-radiograph-level benchmark (v1.1)

Code, revision statistical audits, validation-fitted reliability runs, and a reusable evaluation protocol for identifying manufacturer implant brands (**Bego, Bicon, ITI/Straumann**) on periapical radiographs of the public Roboflow dataset [`dental-implant-nyw2h/-dental-implant`](https://universe.roboflow.com/dental-implant-nyw2h/-dental-implant) (CC BY 4.0). Because patient identifiers are unavailable in the public export, evaluation folds are grouped strictly at the **source-radiograph level** (`1,011` filename prefixes merged to `1,009` groups via `dHash ≤ 12` bits), which eliminates duplicate and augmented-copy leakage across folds while noting that patient-level independence cannot be established without patient IDs.

* **Benchmark** – fixed source-radiograph-grouped folds, crop table, crop builder, evaluator, and baseline predictions: [`BENCHMARK.md`](BENCHMARK.md), [`benchmark/`](benchmark/)
* **Revision v1.1 Audits & Verification** – cluster-bootstrap CIs, dHash threshold sweeps, validation-fitted calibration/deferral tables, and standalone verification script: [`revision_v1.1/`](revision_v1.1/)
* **Benchmark Crops Data** – [Hugging Face: `emad2001/dental-implant-brand-benchmark`](https://huggingface.co/datasets/emad2001/dental-implant-brand-benchmark)
* **Full Archive & GPU Calibration Logs** – [Hugging Face: `emad2001/dental-implant-brand-classification`](https://huggingface.co/datasets/emad2001/dental-implant-brand-classification) ([`doi:10.57967/hf/11331`](https://doi.org/10.57967/hf/11331))
* **Historical Working Summaries** – [`FINAL_SUMMARY.md`](FINAL_SUMMARY.md) (see `revision_v1.1/` for the updated primary `n = 1,590` manuscript tables)

## Key findings (Revised Primary Dataset, `n = 1,590` Implants Across `1,009` Source Groups)
* **Primary reference-box crop classification (`n = 1,590`):** ViT-B/16 3-seed ensemble achieves **0.991** accuracy (95% radiograph-cluster bootstrap CI, `0.986–0.996`), macro-F1 **0.972** (`0.957–0.986`), and Bego recall **0.961** (`0.914–1.000`) versus **0.982** accuracy (`0.974–0.990`) and **0.953** macro-F1 for DenseNet121 (cluster-bootstrap `P = 0.0124`). Excluding 3 invalid Bicon cases in exploratory unblinded sensitivity analysis (`n = 1,587`) shifts ViT-B/16 accuracy from `0.9912` to `0.9924`.
* **Faithful protocol reproductions vs. adaptations:** Under faithful binary Bicon-vs-Bego Lashaki reproduction, source-radiograph grouping reduced accuracy by **1.5 points** (`0.993 → 0.978`, Bego recall `0.955 → 0.838`); in the 3-brand Lashaki extension (absent from the original paper), grouping lowered accuracy by **5.7 points** (`0.898 → 0.841`, Bego recall `0.848 → 0.488`). Automated one-stage detectors had lower Bego recall (`0.697–0.750`), whereas two-stage localization → DenseNet121 restored Bego recall to **0.961** (`macro-F1 0.944–0.950`).
* **Image enhancement & synthesis:** Handcrafted sharpening/CLAHE enhancement degraded ViT-B/16 macro-F1 (`−0.033`, `P = 0.0004`), and diffusion-synthesized training crops reduced Bego recall ([`RESULTS_SEEDS.md`](RESULTS_SEEDS.md), [`RESULTS_SYNTHETIC.md`](RESULTS_SYNTHETIC.md)).
* **Validation-fitted calibration, prospective deferral & cross-modality OOD:** Across 30 retrained runs logging held-out validation logits, strictly fold-independent Jeffreys-smoothed temperature scaling lowered ViT-B/16 ECE from `0.264` to **`0.005`** (`0.255 → 0.009` DenseNet121). Under prospective validation 95%-quantile deferral, ViT-B/16 removed **41.2%** (`7/17`) of errors (`93.6%` coverage, though all 4 Bego errors remained confident) and DenseNet121 removed **53.8%** (`14/26`, including 3 of 6 Bego errors). `kNN` feature distance detected general cross-modality distribution shift against unlabeled CBCT/CT (`OII-DS`) and panoramic (`Zenodo`) sets (`AUROC 0.945–0.987`), whereas softmax confidence failed.
* **Single-brand external Bego boundary:** Recall remained **100%** (`18/18`; `95% CI, 81.5%–100.0%`) on same-source `lamiaa` v3 crops, but dropped to **37.5%** (`6/16`; `15.2%–64.6%`; 10 radiographs) on external periapicals and **3.8%** (`1/26`; `0.1%–19.6%`; 3 radiographs) on external panoramics. Clinically, 3-brand classification provides preliminary manufacturer screening rather than model/connection identification.

## Repository layout
* `revision_v1.1/` – Major-revision `v1.1` audit scripts (`revision_cpu_analyses.py`, `kaggle_revision_gpu.py`, `finalize_val_calibration_tables.py`, `verify_code_independently.py`), cluster-bootstrap CSV/JSON tables, validation-fitted calibration outputs, and `Code_Verification_Audit_Report`
* `benchmark/` – the fixed benchmark (crops metadata, source-radiograph folds, crop builder, evaluator, and baselines)
* `dental_cls/` – experiment code (classification, detection, protocols, open-set, calibration, synthesis)
* `backup/` – result files and logs of initial experiments
* `RESULTS_*.md` – chronological experiment write-ups; `HANDOFF.md` – reproducibility overview

## Environment & Licence
Primary revision statistical verification ran on Python 3.12 (`PyTorch`, `torchvision`, `scikit-learn 1.9`, `NumPy 2.5`, `SciPy 1.18`, `statsmodels 0.15`).  
Code: MIT (`LICENSE`). Data: derived from the Roboflow dataset above, CC BY 4.0 – credit the original dataset when using it.
