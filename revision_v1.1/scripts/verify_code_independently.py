#!/usr/bin/env python3
"""Standalone independent verification script for CPS-D-26-01108.

Independently checks dataset counts, zero-leakage assertions across all 15 folds,
cross-split dHash distances, and primary classifier metrics (using pure sklearn.metrics)
directly against raw saved per-fold JSON predictions in data/backup/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

ROOT = Path(r"C:\Users\User\.gemini\antigravity\scratch\cps_revision")
BACKUP = ROOT / "data" / "backup"
OUT = ROOT / "outputs"
EXCLUDED_IDX = {2872, 2950, 2882}


def main():
    meta = pd.read_csv(BACKUP / "crops" / "meta_groups.csv", index_col="idx")
    folds = json.load(open(BACKUP / "crops" / "folds.json"))["folds"]
    dh = np.unpackbits(np.load(BACKUP / "crops" / "dhash.npy"), axis=1).astype(np.int8)

    # 1. Verify dataset totals
    n_images = int(meta["image"].nunique())
    n_prefixes = int(meta["group"].nunique())
    n_groups = int(meta["cgroup"].nunique())
    n_crops = int(len(meta))
    prim = meta[meta["primary"]]
    n_prim = int(len(prim))
    prim_counts = prim["brand"].value_counts().sort_index().to_dict()
    assert n_images == 2064 and n_prefixes == 1011 and n_groups == 1009 and n_crops == 3276
    assert n_prim == 1590 and prim_counts == {0: 76, 1: 934, 2: 580}

    prim_rev = prim.drop(index=list(EXCLUDED_IDX))
    rev_counts = prim_rev["brand"].value_counts().sort_index().to_dict()
    assert len(prim_rev) == 1587 and rev_counts == {0: 76, 1: 931, 2: 580}
    print(f"[PASS] Dataset counts: {n_images} images, {n_prefixes} prefixes -> {n_groups} groups, "
          f"{n_crops} crops, {n_prim} test implants ({prim_counts}), {len(prim_rev)} post-review ({rev_counts})")

    # 2. Verify zero leakage across all 15 folds (rep=0,1,2 x 5 folds)
    assert int((meta.groupby("cgroup")["brand"].nunique() > 1).sum()) == 0
    for f in folds:
        tr, va, te = set(f["train"]), set(f["val"]), set(f["test"])
        tr_g = set(meta.loc[f["train"], "cgroup"])
        va_g = set(meta.loc[f["val"], "cgroup"])
        te_g = set(meta.loc[f["test"], "cgroup"])
        assert not (tr_g & va_g) and not (tr_g & te_g) and not (va_g & te_g)
        va_all = set(meta.index[meta["cgroup"].isin(va_g)])
        te_all = set(meta.index[meta["cgroup"].isin(te_g)])
        assert not (va_all & tr) and not (te_all & tr)
        assert bool(meta.loc[f["val"], "primary"].all()) and bool(meta.loc[f["test"], "primary"].all())

    # Minimum cross-split dHash distance on rep=0
    imgs = meta.drop_duplicates("image")
    H = dh[imgs.index.values]
    D = (H[:, None, :] != H[None, :, :]).sum(-1)
    cg = imgs["cgroup"].values
    rep0 = sorted([f for f in folds if f["rep"] == 0], key=lambda x: x["fold"])
    min_cross = []
    for f in rep0:
        tr_m = np.isin(cg, list(set(meta.loc[f["train"], "cgroup"])))
        te_m = np.isin(cg, list(set(meta.loc[f["test"], "cgroup"])))
        dmin = int(D[np.ix_(te_m, tr_m)].min())
        assert dmin >= 33
        min_cross.append(dmin)
    print(f"[PASS] Zero group/augmented-copy overlap across all {len(folds)} folds; "
          f"min cross-split dHash (test vs train, rep=0): {min_cross} bits (>=33)")

    # 3. Independent recalculation of ViT-B/16 and DenseNet121 (raw_orig) vs audit_clustered_metrics.csv
    audit_df = pd.read_csv(OUT / "audit_clustered_metrics.csv")
    for model in ("vit_b_16", "densenet121"):
        seed_probs = {}
        ref_idx = ref_y = None
        for seed in (0, 1, 2):
            idx_l, y_l, p_l = [], [], []
            for k in range(5):
                r = json.load(open(BACKUP / "results_orig" / f"s{seed}" / f"r0_f{k}_raw_orig_{model}.json"))
                idx_l += r["test_idx"]
                y_l += r["y"]
                p_l += r["probs"]
            o = np.argsort(idx_l)
            idx_s, y_s, p_s = np.array(idx_l)[o], np.array(y_l)[o], np.array(p_l)[o]
            if ref_idx is None:
                ref_idx, ref_y = idx_s, y_s
            else:
                assert np.array_equal(idx_s, ref_idx) and np.array_equal(y_s, ref_y)
            seed_probs[seed] = p_s

        ens_probs = np.mean([seed_probs[s] for s in (0, 1, 2)], axis=0)
        for label_set, keep_mask in (
            ("original_n1590", np.ones(len(ref_idx), dtype=bool)),
            ("reviewed_n1587", ~np.isin(ref_idx, list(EXCLUDED_IDX))),
        ):
            yk = ref_y[keep_mask]
            for tag, p_arr in [("ensemble", ens_probs)] + [(f"seed{s}", seed_probs[s]) for s in (0, 1, 2)]:
                pred = p_arr[keep_mask].argmax(axis=1)
                acc = float(accuracy_score(yk, pred))
                bal = float(balanced_accuracy_score(yk, pred))
                mf1 = float(f1_score(yk, pred, average="macro"))
                cm = confusion_matrix(yk, pred, labels=[0, 1, 2])
                bego_rec = float(cm[0, 0] / cm[0].sum())
                n_err = int((pred != yk).sum())

                cfg_name = f"{model}_raw_orig_{tag}"
                row = audit_df[(audit_df.label_set == label_set) & (audit_df.config == cfg_name)].iloc[0]
                assert abs(acc - row["accuracy"]) < 1e-4, (cfg_name, acc, row["accuracy"])
                assert abs(bal - row["balanced_accuracy"]) < 1e-4
                assert abs(mf1 - row["macro_f1"]) < 1e-4
                assert abs(bego_rec - row["bego_recall"]) < 1e-4
                assert n_err == int(round(row["n_errors"]))
                if tag == "ensemble":
                    print(f"[PASS] {label_set} {cfg_name}: acc={acc:.4f}, macro_f1={mf1:.4f}, "
                          f"bego_rec={bego_rec:.4f}, errors={n_err}, cm={cm.tolist()}")


if __name__ == "__main__":
    main()
