#!/usr/bin/env python3
"""CPU-only revision audits for manuscript CPS-D-26-01108 (Current Problems in Surgery).

Computes and saves structured verification artifacts in outputs/:
  1. Comment 2: Near-duplicate linkage, dHash threshold sweep, and cross-split distance audit.
  2. Comment 3: Validation-group exclusion verification across all reps/folds & fold-by-brand table.
  3. Comments 6, 8, 11: Source-radiograph-clustered (cgroup) bootstrap 95% CIs (B=10,000),
     cluster-adjusted paired model comparisons, within-radiograph error clustering, and
     Original (n=1590) vs Reviewed (n=1587) label sensitivity analysis (incl. two-stage vs GT).
  4. Comment 5 (diagnostic OOF baseline): Class-specific deferral & residual errors at 95%/90%
     observed coverage on existing OOF predictions (for contrast with validation-fitted rules).
  5. Comment 7: Protocol reproductions vs adaptations summary & Tiryaki 5-CNN cluster CIs.
  6. Comment 10: 60 external Bego crops provenance, clustering, and exact Clopper-Pearson/Wilson CIs.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.contingency_tables import mcnemar


def fast_roc_ovr(y: np.ndarray, p: np.ndarray) -> float:
    aucs = []
    for c in (0, 1, 2):
        yb = y == c
        n1 = int(yb.sum())
        n0 = len(y) - n1
        r = rankdata(p[:, c], method="average")
        aucs.append((r[yb].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
    return float(sum(aucs) / 3.0)


def fast_pr_auc(yb: np.ndarray, sc: np.ndarray) -> float:
    o = np.argsort(-sc, kind="mergesort")
    y_sorted = yb[o]
    sc_sorted = sc[o]
    tp = np.cumsum(y_sorted)
    distinct = np.r_[np.diff(sc_sorted) != 0, True]
    tp = tp[distinct]
    fp = np.arange(1, len(y_sorted) + 1)[distinct] - tp
    rec = tp / tp[-1]
    prec = tp / (tp + fp)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))

ROOT = Path(r"C:\Users\User\.gemini\antigravity\scratch\cps_revision")
DATA = ROOT / "data"
BACKUP = DATA / "backup"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

NAMES = ["Bego", "Bicon", "ITI"]
# 3 excluded crops from clinical review (Table 4 / S3):
#   2872 = Bicon-285 (case 2, mislabel), 2950 = Bicon-553 (case 15, mislabel), 2882 = Bicon-305 (case 23, empty box)
EXCLUDED_IDX = {2872, 2950, 2882}


def cm_metrics_vec(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Compute vectorised metrics from confusion matrices of shape (..., 3, 3)."""
    total = cm.sum(axis=(-2, -1))
    diag = np.diagonal(cm, axis1=-2, axis2=-1)  # (..., 3)
    tp_sum = diag.sum(axis=-1)
    acc = tp_sum / np.maximum(total, 1)

    support = cm.sum(axis=-1)  # true counts (..., 3)
    pred_cnt = cm.sum(axis=-2)  # pred counts (..., 3)

    rec = np.where(support > 0, diag / np.maximum(support, 1), np.nan)
    prec = np.where(pred_cnt > 0, diag / np.maximum(pred_cnt, 1), 0.0)
    denom = prec + rec
    f1 = np.where(denom > 0, 2.0 * prec * rec / np.maximum(denom, 1e-12), 0.0)

    bal_acc = np.nanmean(rec, axis=-1)
    macro_f1 = np.nanmean(f1, axis=-1)
    n_err = total - tp_sum
    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "bego_recall": rec[..., 0],
        "bego_precision": prec[..., 0],
        "bego_f1": f1[..., 0],
        "bicon_recall": rec[..., 1],
        "iti_recall": rec[..., 2],
        "n_errors": n_err,
    }


def make_cluster_bootstrap_indices(clusters: np.ndarray, cluster_brands: np.ndarray, B: int = 10000, seed: int = 2026) -> np.ndarray:
    """Stratified cluster bootstrap indices of shape (B, n_clusters), preserving brand counts per radiograph."""
    rng = np.random.default_rng(seed)
    parts = []
    for b in (0, 1, 2):
        idx_b = np.where(cluster_brands == b)[0]
        draws = rng.choice(idx_b, size=(B, len(idx_b)), replace=True)
        parts.append(draws)
    return np.concatenate(parts, axis=1)


def audit_dhash_and_folds(meta: pd.DataFrame, folds_all: list[dict]) -> None:
    print("=== 1. dHash & Fold Verification ===")
    dh = np.unpackbits(np.load(BACKUP / "crops" / "dhash.npy"), axis=1)
    imgs = meta.drop_duplicates("image").copy()
    pos = imgs.index.values
    H = dh[pos].astype(np.int8)
    D = (H[:, None, :] != H[None, :, :]).sum(-1).astype(np.int16)

    iu0, iu1 = np.triu_indices(len(pos), k=1)
    d_upper = D[iu0, iu1]
    g = imgs["group"].values
    cg = imgs["cgroup"].values
    im_names = imgs["image"].values
    brands = imgs["brand"].values
    splits = imgs["split"].values

    same_g = g[iu0] == g[iu1]
    diff_g = ~same_g
    diff_cg = cg[iu0] != cg[iu1]

    d_same = d_upper[same_g]
    d_diff = d_upper[diff_g]

    # Map each cgroup to its rep=0 test fold
    rep0 = sorted([f for f in folds_all if f["rep"] == 0], key=lambda f: f["fold"])
    cg_to_fold = {}
    for f in rep0:
        for idx in f["test"]:
            cg_to_fold[meta.loc[idx, "cgroup"]] = f["fold"]

    # Threshold sweep on diff-prefix image pairs
    thr_rows = []
    unique_groups = meta["group"].unique()
    for thr in (0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48):
        m = d_diff <= thr
        # Union-find to count resulting merged groups
        parent = {x: x for x in unique_groups}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        i_sel, j_sel = iu0[diff_g][m], iu1[diff_g][m]
        for ii, jj in zip(i_sel, j_sel):
            parent[find(g[ii])] = find(g[jj])
        n_merged_groups = len({find(x) for x in unique_groups})
        # Check cross-fold pairs at this threshold under rep=0
        cross_fold_pairs = sum(cg_to_fold[cg[ii]] != cg_to_fold[cg[jj]] for ii, jj in zip(i_sel, j_sel))
        thr_rows.append({
            "hamming_threshold": thr,
            "diff_prefix_image_pairs": int(m.sum()),
            "resulting_source_groups": n_merged_groups,
            "groups_merged": len(unique_groups) - n_merged_groups,
            "cross_fold_pairs_under_rep0": int(cross_fold_pairs),
        })
    pd.DataFrame(thr_rows).to_csv(OUT / "audit_dhash_thresholds.csv", index=False)

    # Closest 25 diff-prefix image pairs
    order = np.argsort(d_diff)[:25]
    closest_pairs = []
    for k in order:
        ii, jj = iu0[diff_g][k], iu1[diff_g][k]
        closest_pairs.append({
            "dist_bits": int(d_diff[k]),
            "image_1": im_names[ii],
            "image_2": im_names[jj],
            "group_1": g[ii],
            "group_2": g[jj],
            "cgroup_1": cg[ii],
            "cgroup_2": cg[jj],
            "brand_1": NAMES[int(brands[ii])],
            "brand_2": NAMES[int(brands[jj])],
            "rf_split_1": splits[ii],
            "rf_split_2": splits[jj],
            "rep0_fold_1": cg_to_fold[cg[ii]],
            "rep0_fold_2": cg_to_fold[cg[jj]],
            "merged_at_12": bool(cg[ii] == cg[jj]),
        })

    # Per-fold cross-split residual dHash check (rep 0)
    cross_fold_checks = []
    for f in rep0:
        tr_cg = set(meta.loc[f["train"], "cgroup"])
        va_cg = set(meta.loc[f["val"], "cgroup"])
        te_cg = set(meta.loc[f["test"], "cgroup"])
        tr_m = np.isin(cg, list(tr_cg))
        va_m = np.isin(cg, list(va_cg))
        te_m = np.isin(cg, list(te_cg))
        d_te_tr = D[np.ix_(te_m, tr_m)]
        d_te_va = D[np.ix_(te_m, va_m)]
        d_va_tr = D[np.ix_(va_m, tr_m)]
        cross_fold_checks.append({
            "fold": f["fold"],
            "min_dist_test_train": int(d_te_tr.min()),
            "min_dist_test_val": int(d_te_va.min()),
            "min_dist_val_train": int(d_va_tr.min()),
            "pairs_test_train_le12": int((d_te_tr <= 12).sum()),
            "pairs_test_train_le16": int((d_te_tr <= 16).sum()),
            "pairs_test_train_le24": int((d_te_tr <= 24).sum()),
            "pairs_test_train_le32": int((d_te_tr <= 32).sum()),
        })

    dhash_summary = {
        "n_unique_images": int(len(pos)),
        "n_roboflow_prefixes": int(meta["group"].nunique()),
        "n_merged_source_groups": int(meta["cgroup"].nunique()),
        "same_prefix_pairs": {
            "count": int(same_g.sum()),
            "min": int(d_same.min()),
            "q25": float(np.percentile(d_same, 25)),
            "median": float(np.median(d_same)),
            "q75": float(np.percentile(d_same, 75)),
            "p95": float(np.percentile(d_same, 95)),
            "max": int(d_same.max()),
        },
        "diff_prefix_pairs": {
            "count": int(diff_g.sum()),
            "min": int(d_diff.min()),
            "p001": float(np.percentile(d_diff, 0.01)),
            "p01": float(np.percentile(d_diff, 0.1)),
            "p1": float(np.percentile(d_diff, 1)),
            "median": float(np.median(d_diff)),
            "max": int(d_diff.max()),
        },
        "closest_25_diff_prefix_pairs": closest_pairs,
        "rep0_cross_split_dhash_checks": cross_fold_checks,
    }
    json.dump(dhash_summary, open(OUT / "audit_dhash.json", "w"), indent=2)
    print(f"  Merged groups: {meta['group'].nunique()} -> {meta['cgroup'].nunique()}; "
          f"min cross-split dHash (test vs train) across folds: {[x['min_dist_test_train'] for x in cross_fold_checks]}")

    # Comment 3: Fold verification across ALL reps & folds, plus fold-by-brand table for rep 0
    mixed_brand_cgroups = int((meta.groupby("cgroup")["brand"].nunique() > 1).sum())
    assert mixed_brand_cgroups == 0
    rep_checks = []
    for f in folds_all:
        tr_idx, va_idx, te_idx = set(f["train"]), set(f["val"]), set(f["test"])
        tr_cg = set(meta.loc[f["train"], "cgroup"])
        va_cg = set(meta.loc[f["val"], "cgroup"])
        te_cg = set(meta.loc[f["test"], "cgroup"])
        va_all_idx = set(meta.index[meta["cgroup"].isin(va_cg)])
        te_all_idx = set(meta.index[meta["cgroup"].isin(te_cg)])
        chk = {
            "rep": f["rep"],
            "fold": f["fold"],
            "train_groups": len(tr_cg),
            "val_groups": len(va_cg),
            "test_groups": len(te_cg),
            "overlap_groups_tr_va": len(tr_cg & va_cg),
            "overlap_groups_tr_te": len(tr_cg & te_cg),
            "overlap_groups_va_te": len(va_cg & te_cg),
            "val_aug_copies_in_train": len(va_all_idx & tr_idx),
            "test_aug_copies_in_train": len(te_all_idx & tr_idx),
            "val_only_primary": bool(meta.loc[f["val"], "primary"].all()),
            "test_only_primary": bool(meta.loc[f["test"], "primary"].all()),
        }
        assert chk["overlap_groups_tr_va"] == 0 and chk["overlap_groups_tr_te"] == 0 and chk["overlap_groups_va_te"] == 0
        assert chk["val_aug_copies_in_train"] == 0 and chk["test_aug_copies_in_train"] == 0
        rep_checks.append(chk)

    prim = meta[meta["primary"]].copy()
    impl_per_cg = prim.groupby("cgroup").size()
    cg_brand = prim.groupby("cgroup")["brand"].first()
    multi_by_brand = {}
    for b, bn in enumerate(NAMES):
        s = impl_per_cg[cg_brand == b]
        multi_by_brand[bn] = {
            "n_groups": int(len(s)),
            "n_implants": int(s.sum()),
            "groups_with_ge2_implants": int((s > 1).sum()),
            "implants_in_multi_groups": int(s[s > 1].sum()),
            "max_implants_in_group": int(s.max()),
            "dist": {int(k): int(v) for k, v in s.value_counts().sort_index().items()},
        }

    fold_rows = []
    for f in rep0:
        row = {"fold": f["fold"]}
        for sp in ("train", "val", "test"):
            sub_idx = f[sp]
            sub = meta.loc[sub_idx]
            # source groups in split
            sub_prim = prim[prim["cgroup"].isin(sub["cgroup"].unique())]
            c_grp = sub_prim.groupby("cgroup")["brand"].first().value_counts().to_dict()
            c_imp = sub_prim["brand"].value_counts().to_dict()
            c_all = sub["brand"].value_counts().to_dict()
            for b, bn in enumerate(NAMES):
                row[f"{sp}_groups_{bn}"] = int(c_grp.get(b, 0))
                row[f"{sp}_implants_{bn}"] = int(c_imp.get(b, 0))
                if sp == "train":
                    row[f"train_all_crops_{bn}"] = int(c_all.get(b, 0))
            row[f"{sp}_groups_total"] = int(sub["cgroup"].nunique())
            row[f"{sp}_implants_total"] = int(len(sub_prim))
            if sp == "train":
                row["train_all_crops_total"] = int(len(sub))
            if sp == "test":
                sub_rev = sub.drop(index=[i for i in EXCLUDED_IDX if i in sub.index])
                c_rev = sub_rev["brand"].value_counts().to_dict()
                for b, bn in enumerate(NAMES):
                    row[f"test_reviewed_implants_{bn}"] = int(c_rev.get(b, 0))
                row["test_reviewed_implants_total"] = int(len(sub_rev))
        fold_rows.append(row)

    df_folds = pd.DataFrame(fold_rows)
    # Add summary/total row note: train and val are averaged across folds, test sums to full benchmark
    tot = {"fold": "Total (pooled test)"}
    for col in df_folds.columns[1:]:
        if col.startswith("test_"):
            tot[col] = int(df_folds[col].sum())
        else:
            tot[col] = round(float(df_folds[col].mean()), 1)
    df_folds = pd.concat([df_folds, pd.DataFrame([tot])], ignore_index=True)
    df_folds.to_csv(OUT / "audit_fold_counts.csv", index=False)

    fold_verif = {
        "mixed_brand_cgroups": mixed_brand_cgroups,
        "all_reps_leakage_checks": rep_checks,
        "implants_per_source_group_overall": {
            "n_groups": int(len(impl_per_cg)),
            "n_primary_implants": int(len(prim)),
            "groups_with_ge2_implants": int((impl_per_cg > 1).sum()),
            "pct_groups_ge2_implants": float((impl_per_cg > 1).mean() * 100),
            "implants_in_multi_groups": int(impl_per_cg[impl_per_cg > 1].sum()),
            "pct_implants_in_multi_groups": float(impl_per_cg[impl_per_cg > 1].sum() / len(prim) * 100),
            "max_implants_in_group": int(impl_per_cg.max()),
            "distribution": {int(k): int(v) for k, v in impl_per_cg.value_counts().sort_index().items()},
        },
        "implants_per_source_group_by_brand": multi_by_brand,
    }
    json.dump(fold_verif, open(OUT / "audit_fold_verification.json", "w"), indent=2)
    print(f"  Verified 0 group/aug overlap across all {len(rep_checks)} folds. "
          f"Multi-implant groups: {fold_verif['implants_per_source_group_overall']['groups_with_ge2_implants']}/1009 "
          f"({fold_verif['implants_per_source_group_overall']['pct_groups_ge2_implants']:.1f}%) containing "
          f"{fold_verif['implants_per_source_group_overall']['implants_in_multi_groups']}/1590 implants.")


def load_clf_oof(folder: Path, model: str, version: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (test_idx, y, probs, fold_id) sorted by test_idx."""
    idx, y, p, fo = [], [], [], []
    for k in range(5):
        fp = folder / f"r0_f{k}_{version}_{model}.json"
        r = json.load(open(fp))
        idx += r["test_idx"]
        y += r["y"]
        p += r["probs"]
        fo += [k] * len(r["y"])
    o = np.argsort(idx)
    return np.array(idx)[o], np.array(y)[o], np.array(p, dtype=np.float64)[o], np.array(fo)[o]


def eval_single_set_clustered(
    name: str,
    model_sets: dict[str, tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray]],
    meta: pd.DataFrame,
    keep_mask_fn,
    label_set_name: str,
    B: int = 10000,
    B_auc: int = 2000,
) -> tuple[list[dict], list[dict], dict]:
    """Evaluate all configurations and paired comparisons on a given index mask with cluster bootstrap."""
    # Establish common reference order from first model
    first_key = next(iter(model_sets))
    ref_idx, ref_y, _, _ = model_sets[first_key]
    mask = keep_mask_fn(ref_idx)
    idx_eval = ref_idx[mask]
    y_eval = ref_y[mask]
    cgroups_eval = meta.loc[idx_eval, "cgroup"].values

    uniq_cg, cg_inv = np.unique(cgroups_eval, return_inverse=True)
    C = len(uniq_cg)
    cg_brands = np.array([y_eval[cg_inv == c][0] for c in range(C)])
    pos_by_cluster = [np.where(cg_inv == c)[0] for c in range(C)]

    boot_clusters = make_cluster_bootstrap_indices(uniq_cg, cg_brands, B=B, seed=2026)
    sel_list_auc = [np.concatenate([pos_by_cluster[c] for c in boot_clusters[b]]) for b in range(B_auc)]

    # Precompute cluster confusion matrices & store per-implant preds for every config
    metric_rows = []
    boot_stores = {}  # config_name -> dict of bootstrap metric arrays + per-implant preds
    err_clustering = {}

    for cfg, (m_idx, m_y, prob_list, _) in model_sets.items():
        assert np.array_equal(m_idx, ref_idx) and np.array_equal(m_y, ref_y), f"Alignment mismatch in {cfg}"
        probs_masked = [p[mask] for p in prob_list]
        is_multi = len(probs_masked) > 1

        # Evaluate ensemble if multi-seed, or individual if single
        if is_multi:
            p_ens = np.mean(probs_masked, axis=0)
            eval_items = [(f"{cfg}_ensemble", [p_ens], False), (f"{cfg}_seed_mean", probs_masked, True)]
        else:
            eval_items = [(cfg, probs_masked, False)]

        for sub_name, p_items, is_seed_mean in eval_items:
            # Point estimates and bootstrap arrays across the p_items (1 for single/ens, 3 for seed_mean)
            boot_acc_list = []
            boot_f1_list = []
            boot_bal_list = []
            boot_brec_list = []
            boot_bprec_list = []
            boot_bf1_list = []
            boot_crec_list = []
            boot_irec_list = []
            boot_nerr_list = []
            pt_metrics_list = []

            for p_arr in p_items:
                pred = p_arr.argmax(1)
                cm_c = np.zeros((C, 3, 3), dtype=np.int32)
                for c in range(C):
                    pos = pos_by_cluster[c]
                    for t, pr in zip(y_eval[pos], pred[pos]):
                        cm_c[c, t, pr] += 1
                cm_pt = cm_c.sum(axis=0)
                pt_m = cm_metrics_vec(cm_pt)
                pt_metrics_list.append(pt_m)

                cm_b = cm_c[boot_clusters].sum(axis=1)  # (B, 3, 3)
                bm = cm_metrics_vec(cm_b)
                boot_acc_list.append(bm["accuracy"])
                boot_f1_list.append(bm["macro_f1"])
                boot_bal_list.append(bm["balanced_accuracy"])
                boot_brec_list.append(bm["bego_recall"])
                boot_bprec_list.append(bm["bego_precision"])
                boot_bf1_list.append(bm["bego_f1"])
                boot_crec_list.append(bm["bicon_recall"])
                boot_irec_list.append(bm["iti_recall"])
                boot_nerr_list.append(bm["n_errors"])

            def avg_dict_val(lst, key):
                return float(np.mean([d[key] for d in lst]))

            boot_dict = {
                "accuracy": np.mean(boot_acc_list, axis=0),
                "macro_f1": np.mean(boot_f1_list, axis=0),
                "balanced_accuracy": np.mean(boot_bal_list, axis=0),
                "bego_recall": np.mean(boot_brec_list, axis=0),
                "bego_precision": np.mean(boot_bprec_list, axis=0),
                "bego_f1": np.mean(boot_bf1_list, axis=0),
                "bicon_recall": np.mean(boot_crec_list, axis=0),
                "iti_recall": np.mean(boot_irec_list, axis=0),
                "n_errors": np.mean(boot_nerr_list, axis=0),
            }

            # AUC metrics (only for single probability matrix configurations, excluding discrete detector/two-stage dummies)
            roc_pt, roc_lo, roc_hi = np.nan, np.nan, np.nan
            pr_pt, pr_lo, pr_hi = np.nan, np.nan, np.nan
            if not is_seed_mean and not sub_name.startswith("ts_"):
                p_arr = p_items[0]
                # Normalise probs in case of rounding
                p_norm = p_arr / np.maximum(p_arr.sum(1, keepdims=True), 1e-12)
                roc_pt = float(roc_auc_score(y_eval, p_norm, multi_class="ovr"))
                pr_pt = float(average_precision_score((y_eval == 0).astype(int), p_norm[:, 0]))
                assert abs(roc_pt - fast_roc_ovr(y_eval, p_norm)) < 1e-10
                assert abs(pr_pt - fast_pr_auc((y_eval == 0).astype(int), p_norm[:, 0])) < 1e-10
                y_bego = (y_eval == 0).astype(int)
                roc_b = [fast_roc_ovr(y_eval[sel], p_norm[sel]) for sel in sel_list_auc]
                pr_b = [fast_pr_auc(y_bego[sel], p_norm[sel, 0]) for sel in sel_list_auc]
                roc_lo, roc_hi = float(np.percentile(roc_b, 2.5)), float(np.percentile(roc_b, 97.5))
                pr_lo, pr_hi = float(np.percentile(pr_b, 2.5)), float(np.percentile(pr_b, 97.5))
                print(f"    [{label_set_name}] {sub_name}: acc={pt_metrics_list[0]['accuracy']:.4f}, macro_f1={pt_metrics_list[0]['macro_f1']:.4f}", flush=True)

                # Error clustering per radiograph
                pred = p_arr.argmax(1)
                err_vec = (pred != y_eval).astype(int)
                err_per_cg = np.array([err_vec[pos].sum() for pos in pos_by_cluster])
                err_clustering[sub_name] = {
                    "total_errors": int(err_vec.sum()),
                    "radiographs_with_0_errors": int((err_per_cg == 0).sum()),
                    "radiographs_with_1_error": int((err_per_cg == 1).sum()),
                    "radiographs_with_ge2_errors": int((err_per_cg >= 2).sum()),
                    "max_errors_in_one_radiograph": int(err_per_cg.max()),
                }

            row = {
                "label_set": label_set_name,
                "n_implants": int(len(y_eval)),
                "n_radiographs": int(C),
                "config": sub_name,
                "n_errors": round(avg_dict_val(pt_metrics_list, "n_errors"), 2),
            }
            for k_m in ("accuracy", "macro_f1", "balanced_accuracy", "bego_recall", "bego_precision", "bego_f1", "bicon_recall", "iti_recall"):
                pt_v = avg_dict_val(pt_metrics_list, k_m)
                lo, hi = np.percentile(boot_dict[k_m], [2.5, 97.5])
                row[k_m] = round(pt_v, 4)
                row[f"{k_m}_ci95_lo"] = round(float(lo), 4)
                row[f"{k_m}_ci95_hi"] = round(float(hi), 4)
            row["macro_roc_auc"] = round(roc_pt, 4) if not np.isnan(roc_pt) else np.nan
            row["macro_roc_auc_ci95_lo"] = round(roc_lo, 4) if not np.isnan(roc_lo) else np.nan
            row["macro_roc_auc_ci95_hi"] = round(roc_hi, 4) if not np.isnan(roc_hi) else np.nan
            row["bego_pr_auc"] = round(pr_pt, 4) if not np.isnan(pr_pt) else np.nan
            row["bego_pr_auc_ci95_lo"] = round(pr_lo, 4) if not np.isnan(pr_lo) else np.nan
            row["bego_pr_auc_ci95_hi"] = round(pr_hi, 4) if not np.isnan(pr_hi) else np.nan
            metric_rows.append(row)

            boot_stores[sub_name] = {
                "pt": {k_m: avg_dict_val(pt_metrics_list, k_m) for k_m in ("accuracy", "macro_f1", "bego_recall")},
                "boot": boot_dict,
                "pred": None if is_seed_mean else p_items[0].argmax(1),
            }

    # Paired between-model comparisons using exact same cluster bootstrap draws
    pairs_to_test = [
        ("vit_b_16_raw_orig_ensemble", "densenet121_raw_orig_ensemble"),
        ("vit_b_16_raw_orig_ensemble", "vit_b_16_pipeline_orig_ensemble"),
        ("vit_b_16_raw_orig_seed_mean", "vit_b_16_pipeline_orig_seed_mean"),
        ("densenet121_raw_orig_ensemble", "densenet121_pipeline_orig_ensemble"),
        ("densenet121_raw_orig_seed_mean", "densenet121_pipeline_orig_seed_mean"),
        ("vit_b_16_raw_orig_ensemble", "vit_b_16_hat_ensemble"),
        ("densenet121_raw_orig_ensemble", "densenet121_hat_ensemble"),
        ("densenet121_raw384_seed_mean", "densenet121_raw_seed_mean"),
        ("ts_rfdetr_twostage", "ts_gt_densenet121_raw384"),
        ("ts_yolo11n_twostage", "ts_gt_densenet121_raw384"),
        ("ts_rfdetr_twostage", "ts_rfdetr_onestage"),
        ("ts_yolo11n_twostage", "ts_yolo11n_onestage"),
    ]
    diff_rows = []
    for a, b in pairs_to_test:
        if a not in boot_stores or b not in boot_stores:
            continue
        sa, sb = boot_stores[a], boot_stores[b]
        for mname in ("accuracy", "macro_f1", "bego_recall"):
            delta_pt = sa["pt"][mname] - sb["pt"][mname]
            delta_boot = sa["boot"][mname] - sb["boot"][mname]
            lo, hi = np.percentile(delta_boot, [2.5, 97.5])
            p_boot = float(2.0 * min(np.mean(delta_boot <= 0), np.mean(delta_boot >= 0)))
            p_boot = min(p_boot, 1.0)
            row = {
                "label_set": label_set_name,
                "model_a": a,
                "model_b": b,
                "metric": mname,
                "a_val": round(sa["pt"][mname], 4),
                "b_val": round(sb["pt"][mname], 4),
                "delta_a_minus_b": round(delta_pt, 4),
                "ci95_lo": round(float(lo), 4),
                "ci95_hi": round(float(hi), 4),
                "cluster_boot_p": round(p_boot, 5),
                "radiograph_paired_t_p": np.nan,
                "radiograph_wilcoxon_p": np.nan,
                "naive_mcnemar_p": np.nan,
                "a_only_right": np.nan,
                "b_only_right": np.nan,
            }
            if mname == "accuracy" and sa["pred"] is not None and sb["pred"] is not None:
                ca = (sa["pred"] == y_eval).astype(float)
                cb = (sb["pred"] == y_eval).astype(float)
                # Per-radiograph accuracy difference
                rad_diff = np.array([ca[pos].mean() - cb[pos].mean() for pos in pos_by_cluster])
                nz = rad_diff[rad_diff != 0]
                row["radiograph_paired_t_p"] = round(float(stats.ttest_1samp(rad_diff, 0).pvalue), 5)
                row["radiograph_wilcoxon_p"] = round(float(stats.wilcoxon(nz).pvalue), 5) if len(nz) > 0 else 1.0
                n10 = int(((ca == 1) & (cb == 0)).sum())
                n01 = int(((ca == 0) & (cb == 1)).sum())
                row["a_only_right"] = n10
                row["b_only_right"] = n01
                row["naive_mcnemar_p"] = round(float(mcnemar([[0, n10], [n01, 0]], exact=True).pvalue), 5)
            diff_rows.append(row)

    return metric_rows, diff_rows, {"err_clustering": err_clustering, "n_clusters": int(C)}


def audit_classifiers_and_twostage(meta: pd.DataFrame) -> None:
    print("=== 2. Clustered Bootstrap & Original vs Reviewed Labels ===")
    model_sets = {}

    # Load original-image 3-seed classifiers
    for m in ("vit_b_16", "densenet121"):
        for v in ("raw_orig", "pipeline_orig"):
            plist = []
            for s in (0, 1, 2):
                idx, y, p, fo = load_clf_oof(BACKUP / "results_orig" / f"s{s}", m, v, s)
                model_sets[f"{m}_{v}_seed{s}"] = (idx, y, [p], fo)
                plist.append(p)
            model_sets[f"{m}_{v}"] = (idx, y, plist, fo)

    # Load HAT and proxy raw 3-seed classifiers (results, results2, results_seeds)
    for m in ("vit_b_16", "densenet121"):
        for v in ("raw", "hat"):
            plist = []
            for s, folder in ((0, BACKUP / "results"), (1, BACKUP / "results_seeds" / "s1"), (2, BACKUP / "results_seeds" / "s2")):
                idx, y, p, fo = load_clf_oof(folder, m, v, s)
                plist.append(p)
            model_sets[f"{m}_{v}"] = (idx, y, plist, fo)
    # DenseNet121 raw384 (3 seeds: results2 + results_seeds)
    plist_384 = []
    for s, folder in ((0, BACKUP / "results2"), (1, BACKUP / "results_seeds" / "s1"), (2, BACKUP / "results_seeds" / "s2")):
        idx, y, p, fo = load_clf_oof(folder, "densenet121", "raw384", s)
        plist_384.append(p)
    model_sets["densenet121_raw384"] = (idx, y, plist_384, fo)

    # Load Two-stage & One-stage detector vs GT-box DenseNet121 raw384 (Comment 11)
    for det_name in ("rfdetr_small", "yolo11n"):
        idx_l, y_l, p_ts_l, p_one_l, fo_l = [], [], [], [], []
        p_gt_l = []
        for k in range(5):
            r = json.load(open(BACKUP / "ts_results" / f"two_stage_{det_name}_f{k}.json"))
            for imp in r["implants"]:
                idx_l.append(imp["idx"])
                y_l.append(imp["y"])
                fo_l.append(k)
                if isinstance(imp.get("probs"), list) and len(imp["probs"]) == 3:
                    p_ts_l.append(imp["probs"])
                else:
                    wrong = (imp["y"] + 1) % 3
                    oh_ts = [0.0, 0.0, 0.0]
                    oh_ts[wrong] = 1.0
                    p_ts_l.append(oh_ts)
                # one-stage: det == -1 means missed implant -> assign wrong one-hot class so argmax != y
                if imp["det"] in (0, 1, 2):
                    oh = [0.0, 0.0, 0.0]
                    oh[imp["det"]] = 1.0
                    p_one_l.append(oh)
                else:
                    wrong = (imp["y"] + 1) % 3
                    oh = [0.0, 0.0, 0.0]
                    oh[wrong] = 1.0
                    p_one_l.append(oh)
        o = np.argsort(idx_l)
        short = "rfdetr" if det_name == "rfdetr_small" else "yolo11n"
        model_sets[f"ts_{short}_twostage"] = (np.array(idx_l)[o], np.array(y_l)[o], [np.array(p_ts_l)[o]], np.array(fo_l)[o])
        model_sets[f"ts_{short}_onestage"] = (np.array(idx_l)[o], np.array(y_l)[o], [np.array(p_one_l)[o]], np.array(fo_l)[o])

    # Load GT-box retrained DenseNet121 raw384 from ts_results/jitter_f*.json
    idx_g, y_g, p_g, fo_g = [], [], [], []
    for k in range(5):
        r = json.load(open(BACKUP / "ts_results" / f"jitter_f{k}.json"))
        idx_g += r["test_idx"]
        y_g += r["y"]
        p_g += r["gt_probs"]
        fo_g += [k] * len(r["y"])
    og = np.argsort(idx_g)
    model_sets["ts_gt_densenet121_raw384"] = (np.array(idx_g)[og], np.array(y_g)[og], [np.array(p_g)[og]], np.array(fo_g)[og])

    m_orig, d_orig, diag_orig = eval_single_set_clustered(
        "orig", model_sets, meta, lambda ix: np.ones(len(ix), dtype=bool), "original_n1590", B=10000, B_auc=2000
    )
    m_rev, d_rev, diag_rev = eval_single_set_clustered(
        "rev", model_sets, meta, lambda ix: ~np.isin(ix, list(EXCLUDED_IDX)), "reviewed_n1587", B=10000, B_auc=2000
    )

    df_m = pd.DataFrame(m_orig + m_rev)
    df_d = pd.DataFrame(d_orig + d_rev)
    df_m.to_csv(OUT / "audit_clustered_metrics.csv", index=False)
    df_d.to_csv(OUT / "audit_clustered_diffs.csv", index=False)
    json.dump({"original_n1590": diag_orig, "reviewed_n1587": diag_rev}, open(OUT / "audit_clustering_diagnostics.json", "w"), indent=2)

    # Verify Table 2 reproduction on reviewed_n1587
    v_ens = df_m[(df_m.label_set == "reviewed_n1587") & (df_m.config == "vit_b_16_raw_orig_ensemble")].iloc[0]
    d_ens = df_m[(df_m.label_set == "reviewed_n1587") & (df_m.config == "densenet121_raw_orig_ensemble")].iloc[0]
    print(f"  Verify n=1587 ViT-B/16 ens: acc={v_ens.accuracy:.3f} (CI {v_ens.accuracy_ci95_lo:.3f}-{v_ens.accuracy_ci95_hi:.3f}), "
          f"F1={v_ens.macro_f1:.3f}, Bego_rec={v_ens.bego_recall:.3f}, err={int(v_ens.n_errors)}")
    print(f"  Verify n=1587 DenseNet ens: acc={d_ens.accuracy:.3f} (CI {d_ens.accuracy_ci95_lo:.3f}-{d_ens.accuracy_ci95_hi:.3f}), "
          f"F1={d_ens.macro_f1:.3f}, Bego_rec={d_ens.bego_recall:.3f}, err={int(d_ens.n_errors)}")

    # Comment 5 diagnostic baseline on existing OOF predictions (class-specific deferral at observed 95%/90% coverage)
    from scipy.optimize import minimize_scalar
    def temp(p, t):
        q = np.exp(np.log(np.clip(p, 1e-7, 1.0)) / t)
        return q / q.sum(1, keepdims=True)
    def crossfit_T(y, p, fo):
        out = np.zeros_like(p)
        for k in np.unique(fo):
            tr = fo != k
            T = minimize_scalar(lambda t: -np.log(temp(p[tr], t)[np.arange(tr.sum()), y[tr]]).mean(), bounds=(0.05, 10), method="bounded").x
            out[fo == k] = temp(p[fo == k], T)
        return out

    sel_rows = []
    for label_name, keep_fn in (("original_n1590", lambda ix: np.ones(len(ix), dtype=bool)),
                                ("reviewed_n1587", lambda ix: ~np.isin(ix, list(EXCLUDED_IDX)))):
        for m in ("vit_b_16", "densenet121"):
            idx_l, y_l, plist, fo = model_sets[f"{m}_raw_orig"]
            mask = keep_fn(idx_l)
            y_e = y_l[mask]
            fo_e = fo[mask]
            p_ens = np.mean([p[mask] for p in plist], axis=0)
            pt = crossfit_T(y_e, p_ens, fo_e)
            conf = pt.max(1)
            pred = pt.argmax(1)
            order = np.argsort(-conf)
            for cov in (1.0, 0.95, 0.90):
                n_keep = int(round(cov * len(y_e)))
                kept = np.zeros(len(y_e), dtype=bool)
                kept[order[:n_keep]] = True
                for b, bn in enumerate(NAMES):
                    bm = y_e == b
                    n_cls = int(bm.sum())
                    n_kept_cls = int((bm & kept).sum())
                    n_def_cls = n_cls - n_kept_cls
                    err_all_cls = int((bm & (pred != y_e)).sum())
                    err_kept_cls = int((bm & kept & (pred != y_e)).sum())
                    sel_rows.append({
                        "label_set": label_name,
                        "model": f"{m}_3seed_ensemble_oof_crossfit",
                        "target_observed_coverage": cov,
                        "class": bn,
                        "n_total": n_cls,
                        "n_accepted": n_kept_cls,
                        "n_deferred": n_def_cls,
                        "class_coverage": round(n_kept_cls / max(n_cls, 1), 4),
                        "total_errors_at_100pct": err_all_cls,
                        "residual_errors_accepted": err_kept_cls,
                        "errors_deferred_removed": err_all_cls - err_kept_cls,
                        "accepted_recall": round(int((bm & kept & (pred == y_e)).sum()) / max(n_kept_cls, 1), 4) if n_kept_cls else np.nan,
                    })
    pd.DataFrame(sel_rows).to_csv(OUT / "audit_selective_oof_diagnostic.csv", index=False)


def audit_protocols(meta: pd.DataFrame) -> None:
    print("=== 3. Protocols Separation & Tiryaki Cluster CIs ===")
    lashaki_sum = pd.read_csv(BACKUP / "report_protocols" / "lashaki_summary.csv")
    lashaki_folds = pd.read_csv(BACKUP / "report_protocols" / "lashaki_per_fold.csv")
    tekis_rf = json.load(open(BACKUP / "report_protocols" / "tekis_rf.json"))
    tekis_gr = json.load(open(BACKUP / "report_protocols" / "tekis_grouped.json"))

    # Tiryaki 5-CNN majority vote on grouped split (results_paper_pipeline)
    models = ["googlenet", "resnet50", "resnet101", "vgg16", "vgg19"]
    per_model_oof = {}
    for mod in models:
        idx, y, p, fo = [], [], [], []
        for k in range(5):
            r = json.load(open(BACKUP / "results_paper_pipeline" / f"cls_group_f{k}_{mod}.json"))
            idx += r["test_idx"]
            y += r["y"]
            p += r["probs"]
            fo += [k] * len(r["y"])
        o = np.argsort(idx)
        per_model_oof[mod] = (np.array(idx)[o], np.array(y)[o], np.array(p)[o], np.array(fo)[o])

    ref_idx, ref_y, _, ref_fo = per_model_oof[models[0]]
    preds = np.stack([per_model_oof[m][2].argmax(1) for m in models], axis=0)  # (5, N)
    # Majority vote per implant (tie-break by mean probability)
    mean_probs = np.mean([per_model_oof[m][2] for m in models], axis=0)
    vote_pred = np.zeros(len(ref_y), dtype=int)
    for i in range(len(ref_y)):
        cnt = np.bincount(preds[:, i], minlength=3)
        mx = cnt.max()
        tied = np.where(cnt == mx)[0]
        if len(tied) == 1:
            vote_pred[i] = int(tied[0])
        else:
            vote_pred[i] = int(tied[np.argmax(mean_probs[i, tied])])

    # Cluster bootstrap CIs for Tiryaki majority vote on n=1590 and n=1587
    tiryaki_stats = {}
    for lname, keep in (("original_n1590", np.ones(len(ref_y), dtype=bool)),
                        ("reviewed_n1587", ~np.isin(ref_idx, list(EXCLUDED_IDX)))):
        yk, pk, ik = ref_y[keep], vote_pred[keep], ref_idx[keep]
        cg = meta.loc[ik, "cgroup"].values
        uniq_cg, cg_inv = np.unique(cg, return_inverse=True)
        C = len(uniq_cg)
        cg_brands = np.array([yk[cg_inv == c][0] for c in range(C)])
        cm_c = np.zeros((C, 3, 3), dtype=np.int32)
        for c in range(C):
            pos = np.where(cg_inv == c)[0]
            for t, pr in zip(yk[pos], pk[pos]):
                cm_c[c, t, pr] += 1
        pt = cm_metrics_vec(cm_c.sum(axis=0))
        boot_c = make_cluster_bootstrap_indices(uniq_cg, cg_brands, B=10000, seed=2026)
        bm = cm_metrics_vec(cm_c[boot_c].sum(axis=1))
        tiryaki_stats[lname] = {
            m_k: {
                "point": round(float(pt[m_k]), 4),
                "ci95": [round(float(x), 4) for x in np.percentile(bm[m_k], [2.5, 97.5])],
            }
            for m_k in ("accuracy", "macro_f1", "bego_recall", "bicon_recall", "iti_recall")
        }

    # Lashaki paired fold comparisons separated into faithful reproduction vs 3-brand extension
    lashaki_paired = {}
    for task in ("bicon_bego", "3class"):
        sub = lashaki_folds[lashaki_folds.task == task]
        piv_acc = sub.pivot(index="fold", columns="protocol", values="acc")
        piv_f1 = sub.pivot(index="fold", columns="protocol", values="macro_f1")
        piv_rec = sub.pivot(index="fold", columns="protocol", values="bego_recall")
        d_acc = (piv_acc["grouped"] - piv_acc["leaky"]).values
        d_f1 = (piv_f1["grouped"] - piv_f1["leaky"]).values
        d_rec = (piv_rec["grouped"] - piv_rec["leaky"]).values
        lashaki_paired[task] = {
            "classification": "faithful_reproduction" if task == "bicon_bego" else "extension_adaptation_3brand",
            "delta_acc_mean": round(float(d_acc.mean()), 4),
            "delta_acc_p": round(float(stats.ttest_1samp(d_acc, 0).pvalue), 4),
            "delta_f1_mean": round(float(d_f1.mean()), 4),
            "delta_f1_p": round(float(stats.ttest_1samp(d_f1, 0).pvalue), 4),
            "delta_bego_recall_mean": round(float(d_rec.mean()), 4),
            "delta_bego_recall_p": round(float(stats.ttest_1samp(d_rec, 0).pvalue), 4),
        }

    out_proto = {
        "lashaki_summary": lashaki_sum.to_dict(orient="records"),
        "lashaki_paired_fold_tests": lashaki_paired,
        "tekis_rf_vs_grouped": {
            "note": "Adaptation: uses lamiaa/implant-recognition v3 (2,778 images, 515 sources), single unmatched test split (116 vs 125 images).",
            "rf_split": tekis_rf,
            "grouped_split": tekis_gr,
        },
        "tiryaki_grouped_5cnn_majority_vote": tiryaki_stats,
    }
    json.dump(out_proto, open(OUT / "audit_protocols_separated.json", "w"), indent=2)
    print("  Tiryaki 5-CNN vote (n=1590):", tiryaki_stats["original_n1590"])


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def audit_external_bego() -> None:
    print("=== 4. 60 External Bego Crops Audit ===")
    subgroups = {}
    # 1. lamiaa
    lam_files = sorted(glob.glob(str(BACKUP / "extra_labels" / "lamiaa" / "labels" / "*.txt")))
    lam_sources = sorted({Path(f).name.split("_jpg.rf.")[0] for f in lam_files})
    lam_boxes = sum(len([l for l in open(f).read().splitlines() if l.strip()]) for f in lam_files)
    subgroups["lamiaa_same_source_family"] = {
        "n_radiographs": len(lam_sources),
        "n_augmented_images": len(lam_files),
        "n_crops": lam_boxes,
        "radiograph_ids": lam_sources,
    }
    # 2. user_periapical & user_panoramic
    for name in ("user_periapical", "user_panoramic"):
        files = sorted(glob.glob(str(BACKUP / "extra_labels" / name / "labels" / "*.txt")))
        per_rad = {Path(f).stem: len([l for l in open(f).read().splitlines() if l.strip()]) for f in files}
        subgroups[name] = {
            "n_radiographs": len(files),
            "n_crops": sum(per_rad.values()),
            "crops_per_radiograph": per_rad,
        }

    # Exact binomial CIs for reported subgroup numerators/denominators (from S2 Experiment Reports)
    reported = [
        ("lamiaa_same_source_family", "standard_seed0_mean5folds", 18, 18, 3),
        ("user_periapical", "standard_seed0_mean5folds", 6, 16, 10),
        ("user_periapical", "rescale_seed0", 7, 16, 10),
        ("user_periapical", "rescale_seed1", 6, 16, 10),
        ("user_periapical", "rescale_seed2", 7, 16, 10),
        ("user_panoramic", "standard_seed0_mean5folds", 1, 26, 3),
        ("user_panoramic", "rescale_seed0", 7, 26, 3),
        ("user_panoramic", "rescale_seed1", 3, 26, 3),
        ("user_panoramic", "rescale_seed2", 3, 26, 3),
    ]
    ci_rows = []
    for sg, model_arm, k, n, n_rad in reported:
        cp_lo, cp_hi = clopper_pearson(k, n)
        w_lo, w_hi = wilson_ci(k, n)
        ci_rows.append({
            "subgroup": sg,
            "model_arm": model_arm,
            "correct": k,
            "total_crops": n,
            "n_radiographs": n_rad,
            "recall": round(k / n, 4),
            "clopper_pearson_95_lo": round(cp_lo, 4),
            "clopper_pearson_95_hi": round(cp_hi, 4),
            "wilson_95_lo": round(w_lo, 4),
            "wilson_95_hi": round(w_hi, 4),
            "clustering_note": f"Crops clustered within {n_rad} radiographs; crop-level binomial CIs underestimate radiograph-level uncertainty.",
        })
    json.dump({"subgroups": subgroups, "reported_subgroup_cis": ci_rows}, open(OUT / "audit_external_bego.json", "w"), indent=2)
    for r in ci_rows:
        if r["model_arm"] == "standard_seed0_mean5folds":
            print(f"  {r['subgroup']}: {r['correct']}/{r['total_crops']} ({r['recall']:.3f}, CP 95% CI [{r['clopper_pearson_95_lo']:.3f}, {r['clopper_pearson_95_hi']:.3f}], {r['n_radiographs']} radiographs)")


if __name__ == "__main__":
    meta = pd.read_csv(BACKUP / "crops" / "meta_groups.csv", index_col="idx")
    folds_all = json.load(open(BACKUP / "crops" / "folds.json"))["folds"]
    audit_dhash_and_folds(meta, folds_all)
    audit_classifiers_and_twostage(meta)
    audit_protocols(meta)
    audit_external_bego()
    print("ALL CPU AUDITS COMPLETE ->", OUT)
