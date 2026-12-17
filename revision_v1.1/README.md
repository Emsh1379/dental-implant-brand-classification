# Revisions v1.1–v1.3 — Audits, Cluster-Bootstrap Inference & Validation-Fitted Reliability

This directory archives the reproducibility scripts, statistical audit tables, independent code-verification report, and validation-fitted calibration/deferral summaries supporting **v1.1–v1.3** (`CPS-D-26-01108R2` → `R3` Revision).

## Scripts (`scripts/`)
1. `revision_cpu_analyses.py` — Perceptual-hash (`256-bit dHash`) threshold sensitivity sweep (`4–32` bits), cross-split duplication audits across all 15 partitions (`3 reps × 5 folds`), multi-implant clustering diagnostics (`337 / 1,009` groups), `10,000`-resample stratified source-radiograph-cluster bootstrap CIs and paired differences on primary (`n = 1,590`) and exploratory sensitivity (`n = 1,587`) labels, protocol separation (Lashaki binary reproduction vs. 3-brand extension, Tekis `lamiaa v3`, Tiryaki), and Clopper-Pearson 95% CIs for same-source-family `lamiaa v3` Bego crops (`18/18` across `3` radiographs, `CC BY 4.0`).
2. `kaggle_revision_gpu.py` — Retraining of all 30 primary jobs (`ViT-B/16` and `DenseNet121` × `3 seeds × 5 folds`) logging strictly held-out validation logits and probabilities alongside test outputs (archived in [`emad2001/dental-implant-brand-classification/cps_revision_gpu/`](https://huggingface.co/datasets/emad2001/dental-implant-brand-classification)).
3. `finalize_val_calibration_tables.py` — Computes strictly fold-independent validation-fitted temperature scaling (Jeffreys-smoothed NLL `ε = 0.5/n` and unregularized sensitivity), prospective validation-quantile deferral (`95%` and `90%` coverage quantiles plus fixed `≥0.90` threshold), post-hoc `95%` benchmark, and class-specific coverage / deferred error rates / residual errors.
4. `verify_code_independently.py` — Standalone verification script independently checking class-ID mapping across all `2,064` images, zero source-group or augmented-copy leakage across all 15 splits, and recomputing headline metrics and confusion matrices from raw per-fold predictions via `scikit-learn`.

## Outputs (`outputs/`)
* **Split & Near-Duplicate Audits:** `audit_dhash.json`, `audit_dhash_thresholds.csv`, `audit_fold_counts.csv`, `audit_fold_verification.json`
* **Cluster-Bootstrap Metrics & Differences:** `audit_clustered_metrics.csv`, `audit_clustered_diffs.csv`, `audit_clustering_diagnostics.json`
* **Protocol Separation & External Bego Subgroups:** `audit_protocols_separated.json`, `audit_external_bego.json`, `audit_selective_oof_diagnostic.csv`
* **Validation-Fitted Calibration & Prospective Deferral:** `final_retrained_ensemble_metrics.csv`, `final_val_calibration.csv`, `final_val_deferral.csv`, `final_val_deferral_by_class.csv`
* **Independent Code Verification Report:** `Code_Verification_Audit_Report.md`, `Code_Verification_Audit_Report.pdf`

## Software Environment
Verified on `Python 3.12` with `PyTorch`, `torchvision`, `scikit-learn 1.9`, `NumPy 2.5`, `SciPy 1.18`, and `statsmodels 0.15`.
