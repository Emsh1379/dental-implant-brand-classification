#!/usr/bin/env python3
"""Finalize strictly test-independent validation-fitted calibration & prospective deferral tables.

Reads:
  - outputs/cps_revision_gpu_outputs.zip (30 JSONs with val_probs/val_logits + test_probs/test_logits)
  - data/backup/crops/meta_groups.csv

Writes:
  - outputs/final_val_calibration.csv
  - outputs/final_val_deferral.csv
  - outputs/final_val_deferral_by_class.csv
  - outputs/final_retrained_ensemble_metrics.csv
"""
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import balanced_accuracy_score, f1_score

ROOT = Path(r"C:\Users\User\.gemini\antigravity\scratch\cps_revision")
OUT = ROOT / "outputs"
BACKUP = ROOT / "data" / "backup"
ZIP_IN = OUT / "cps_revision_gpu_outputs.zip"

MODELS = ["vit_b_16", "densenet121"]
SEEDS = [0, 1, 2]
FOLDS = [0, 1, 2, 3, 4]
NAMES = ["Bego", "Bicon", "ITI"]
EXCLUDED_IDX = {2872, 2950, 2882}


def ts_probs(p: np.ndarray, T: float) -> np.ndarray:
    q = np.exp(np.log(np.clip(p, 1e-7, 1.0)) / T)
    return q / q.sum(axis=1, keepdims=True)


def fit_T_val(val_p: np.ndarray, val_y: np.ndarray, jeffreys_eps: float) -> float:
    n_v = len(val_y)
    if jeffreys_eps == 0.0:
        res = minimize_scalar(
            lambda t: -np.log(np.clip(ts_probs(val_p, t)[np.arange(n_v), val_y], 1e-12, 1.0)).mean(),
            bounds=(0.05, 10.0),
            method="bounded",
        )
    else:
        e = jeffreys_eps / n_v
        y_sm = np.full((n_v, 3), e / 2.0)
        y_sm[np.arange(n_v), val_y] = 1.0 - e
        res = minimize_scalar(
            lambda t: -(y_sm * np.log(np.clip(ts_probs(val_p, t), 1e-12, 1.0))).sum(1).mean(),
            bounds=(0.05, 10.0),
            method="bounded",
        )
    return float(res.x)


def calc_ece(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    conf, pred = p.max(1), p.argmax(1)
    e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += float(m.mean()) * abs(float((pred[m] == y[m]).mean()) - float(conf[m].mean()))
    return float(e)


def calc_cw_ece(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    return float(np.mean([calc_ece((y == c).astype(int), np.stack([1.0 - p[:, c], p[:, c]], 1), bins) for c in range(3)]))


def precompute_cluster_boot(cgroups: np.ndarray, y: np.ndarray, B: int = 2000, seed: int = 2026):
    uniq_cg, cg_inv = np.unique(cgroups, return_inverse=True)
    C = len(uniq_cg)
    cg_brands = np.array([y[cg_inv == c][0] for c in range(C)])
    pos_by_c = [np.where(cg_inv == c)[0] for c in range(C)]
    rng = np.random.default_rng(seed)
    draws = np.concatenate(
        [rng.choice(np.where(cg_brands == b)[0], size=(B, int((cg_brands == b).sum())), replace=True) for b in (0, 1, 2)],
        axis=1,
    )
    return [np.concatenate([pos_by_c[c] for c in draws[b]]) for b in range(B)]


def ci_boot(sel_list, fn, *arrays):
    vals = np.fromiter((fn(*(a[sel] for a in arrays)) for sel in sel_list), dtype=float, count=len(sel_list))
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def main():
    meta = pd.read_csv(BACKUP / "crops" / "meta_groups.csv", index_col="idx")
    z = zipfile.ZipFile(ZIP_IN)
    runs = {}
    for m in MODELS:
        for s in SEEDS:
            for f in FOLDS:
                name = f"results_val_test/s{s}_r0_f{f}_raw_orig_{m}.json"
                runs[(m, s, f)] = json.loads(z.read(name))
    assert len(runs) == 30

    # Verify ref_idx across all jobs
    ref_idx = np.sort(np.concatenate([np.array(runs[(MODELS[0], 0, k)]["test_idx"]) for k in FOLDS]))
    ref_y = meta.loc[ref_idx, "brand"].values
    boot_cache = {}
    for lname, keep_fn in (
        ("original_n1590", lambda ix: np.ones(len(ix), dtype=bool)),
        ("reviewed_n1587", lambda ix: ~np.isin(ix, list(EXCLUDED_IDX))),
    ):
        mk = keep_fn(ref_idx)
        boot_cache[lname] = precompute_cluster_boot(meta.loc[ref_idx[mk], "cgroup"].values, ref_y[mk], B=2000, seed=2026)

    cal_rows, def_rows, def_cls_rows, full_rows = [], [], [], []

    for m in MODELS:
        configs = [(f"seed_{s}", [s]) for s in SEEDS] + [("3seed_prob_ensemble", SEEDS)]
        for cfg_name, seed_list in configs:
            # Gather fold validation and test raw probabilities
            val_by_f, te_idx_l, te_y_l, te_raw_l, te_fo_l = {}, [], [], [], []
            for k in FOLDS:
                r0 = runs[(m, seed_list[0], k)]
                vy = np.array(r0["val_y"], dtype=int)
                vp = np.mean([np.array(runs[(m, s, k)]["val_probs"], dtype=float) for s in seed_list], axis=0)
                ty = np.array(r0["test_y"], dtype=int)
                tp = np.mean([np.array(runs[(m, s, k)]["test_probs"], dtype=float) for s in seed_list], axis=0)
                val_by_f[k] = (vp, vy)
                te_idx_l += r0["test_idx"]
                te_y_l.append(ty)
                te_raw_l.append(tp)
                te_fo_l.append(np.full(len(ty), k))

            te_idx_all = np.array(te_idx_l)
            o = np.argsort(te_idx_all)
            te_idx_all = te_idx_all[o]
            te_y_all = np.concatenate(te_y_l)[o]
            te_raw_all = np.concatenate(te_raw_l)[o]
            te_fo_all = np.concatenate(te_fo_l)[o]
            assert np.array_equal(te_idx_all, ref_idx) and np.array_equal(te_y_all, ref_y)

            # Calibration methods: raw, val_temp_jeffreys (primary), val_temp_unreg (sensitivity)
            cal_variants = {"raw": (te_raw_all, [], {})}
            for tag_cal, eps_val in (("val_temp_jeffreys", 0.5), ("val_temp_unreg", 0.0)):
                p_cal = np.zeros_like(te_raw_all)
                Ts = []
                val_cal_by_f = {}
                for k in FOLDS:
                    vp, vy = val_by_f[k]
                    T_k = fit_T_val(vp, vy, eps_val)
                    Ts.append(T_k)
                    val_cal_by_f[k] = ts_probs(vp, T_k)
                    mk = te_fo_all == k
                    p_cal[mk] = ts_probs(te_raw_all[mk], T_k)
                cal_variants[tag_cal] = (p_cal, Ts, val_cal_by_f)

            for label_set, keep_fn in (
                ("original_n1590", lambda ix: np.ones(len(ix), dtype=bool)),
                ("reviewed_n1587", lambda ix: ~np.isin(ix, list(EXCLUDED_IDX))),
            ):
                mask = keep_fn(te_idx_all)
                y = te_y_all[mask]
                fo = te_fo_all[mask]
                sel_list = boot_cache[label_set]

                # Full 100%-coverage performance with cluster 95% CIs
                pred_raw = te_raw_all[mask].argmax(1)
                acc_pt = float((pred_raw == y).mean())
                mf1_pt = float(f1_score(y, pred_raw, average="macro"))
                bal_pt = float(balanced_accuracy_score(y, pred_raw))
                brec_pt = float((pred_raw[y == 0] == 0).mean())
                crec_pt = float((pred_raw[y == 1] == 1).mean())
                irec_pt = float((pred_raw[y == 2] == 2).mean())
                acc_lo, acc_hi = ci_boot(sel_list, lambda yy, pp: float((pp == yy).mean()), y, pred_raw)
                f1_lo, f1_hi = ci_boot(sel_list, lambda yy, pp: float(f1_score(yy, pp, average="macro")), y, pred_raw)
                br_lo, br_hi = ci_boot(sel_list, lambda yy, pp: float((pp[yy == 0] == 0).mean()), y, pred_raw)
                full_rows.append(
                    dict(
                        label_set=label_set,
                        model=m,
                        config=cfg_name,
                        n_implants=len(y),
                        accuracy=round(acc_pt, 4),
                        acc_ci95_lo=round(acc_lo, 4),
                        acc_ci95_hi=round(acc_hi, 4),
                        macro_f1=round(mf1_pt, 4),
                        macro_f1_ci95_lo=round(f1_lo, 4),
                        macro_f1_ci95_hi=round(f1_hi, 4),
                        balanced_accuracy=round(bal_pt, 4),
                        bego_recall=round(brec_pt, 4),
                        bego_recall_ci95_lo=round(br_lo, 4),
                        bego_recall_ci95_hi=round(br_hi, 4),
                        bicon_recall=round(crec_pt, 4),
                        iti_recall=round(irec_pt, 4),
                        n_errors=int((pred_raw != y).sum()),
                    )
                )

                for cal_tag, (p_full, Ts, _) in cal_variants.items():
                    q = np.clip(p_full[mask], 1e-7, 1.0)
                    ece_pt = calc_ece(y, q)
                    cw_pt = calc_cw_ece(y, q)
                    brier_pt = float(((q - np.eye(3)[y]) ** 2).sum(1).mean())
                    nll_pt = float(-np.log(q[np.arange(len(y)), y]).mean())
                    ece_lo, ece_hi = ci_boot(sel_list, calc_ece, y, q)
                    cw_lo, cw_hi = ci_boot(sel_list, calc_cw_ece, y, q)
                    brr_lo, brr_hi = ci_boot(sel_list, lambda yy, pp: float(((pp - np.eye(3)[yy]) ** 2).sum(1).mean()), y, q)
                    nll_lo, nll_hi = ci_boot(sel_list, lambda yy, pp: float(-np.log(pp[np.arange(len(yy)), yy]).mean()), y, q)
                    cal_rows.append(
                        dict(
                            label_set=label_set,
                            model=m,
                            config=cfg_name,
                            calibration=cal_tag,
                            T_mean=round(float(np.mean(Ts)), 4) if Ts else 1.0,
                            T_sd=round(float(np.std(Ts, ddof=1)), 4) if Ts else 0.0,
                            T_per_fold=json.dumps([round(t, 4) for t in Ts]),
                            ece=round(ece_pt, 4),
                            ece_ci95_lo=round(ece_lo, 4),
                            ece_ci95_hi=round(ece_hi, 4),
                            classwise_ece=round(cw_pt, 4),
                            cw_ece_ci95_lo=round(cw_lo, 4),
                            cw_ece_ci95_hi=round(cw_hi, 4),
                            brier=round(brier_pt, 4),
                            brier_ci95_lo=round(brr_lo, 4),
                            brier_ci95_hi=round(brr_hi, 4),
                            nll=round(nll_pt, 4),
                            nll_ci95_lo=round(nll_lo, 4),
                            nll_ci95_hi=round(nll_hi, 4),
                            mean_conf=round(float(q.max(1).mean()), 4),
                            acc=round(float((q.argmax(1) == y).mean()), 4),
                        )
                    )

                # Deferral rules using primary Jeffreys-calibrated probabilities & non-saturated raw val quantiles
                p_jeff = cal_variants["val_temp_jeffreys"][0][mask]
                p_raw_m = te_raw_all[mask]
                conf_raw = p_raw_m.max(1)
                conf_jeff = p_jeff.max(1)
                pred = p_jeff.argmax(1)  # identical argmax to raw
                ord_raw = np.argsort(-conf_raw)
                aurc = float((np.cumsum((pred != y)[ord_raw]) / np.arange(1, len(y) + 1)).mean())

                rules = []
                # (1) Prospective fold-specific validation quantile on non-saturated validation confidence
                for tgt in (0.95, 0.90):
                    kv = np.zeros(len(y), dtype=bool)
                    taus_raw, taus_jeff = [], []
                    Ts_j = cal_variants["val_temp_jeffreys"][1]
                    for k in FOLDS:
                        vp_k, _ = val_by_f[k]
                        tau_r = float(np.quantile(vp_k.max(1), 1.0 - tgt))
                        tau_j = float(np.quantile(ts_probs(vp_k, Ts_j[k]).max(1), 1.0 - tgt))
                        taus_raw.append(round(tau_r, 4))
                        taus_jeff.append(round(tau_j, 4))
                        mk = fo == k
                        kv[mk] = conf_raw[mk] >= tau_r
                    rules.append((f"prospective_val_quantile_{int(tgt*100)}pct", kv, taus_raw, taus_jeff))

                # (2) Prospective fixed prespecified calibrated confidence thresholds (Jeffreys-scaled)
                for tau_fix in (0.85, 0.90, 0.95):
                    rules.append((f"prospective_fixed_jeffreys_conf_{tau_fix:.2f}", conf_jeff >= tau_fix, [], [tau_fix] * 5))

                # (3) Post-hoc observed test coverage (explicit comparison benchmark only)
                for obs_cov in (0.95, 0.90):
                    n_k = int(round(obs_cov * len(y)))
                    kv = np.zeros(len(y), dtype=bool)
                    kv[ord_raw[:n_k]] = True
                    rules.append((f"posthoc_observed_test_{int(obs_cov*100)}pct", kv, [round(float(conf_raw[ord_raw[n_k - 1]]), 4)],
                                  [round(float(conf_jeff[ord_raw[n_k - 1]]), 4)]))

                total_err_100 = int((pred != y).sum())
                for rule_name, kv, taus_raw, taus_jeff in rules:
                    n_acc = int(kv.sum())
                    n_def = int(len(y) - n_acc)
                    ya, pa = y[kv], pred[kv]
                    err_rem = int((pa != ya).sum())
                    cov_lo, cov_hi = ci_boot(sel_list, lambda x: float(x.mean()), kv)
                    acc_lo, acc_hi = ci_boot(sel_list, lambda yy, pp, x: float((pp[x] == yy[x]).mean()) if x.any() else np.nan, y, pred, kv)
                    f1_lo, f1_hi = ci_boot(sel_list, lambda yy, pp, x: float(f1_score(yy[x], pp[x], average="macro")) if x.any() else np.nan, y, pred, kv)
                    br_lo, br_hi = ci_boot(
                        sel_list,
                        lambda yy, pp, x: float((pp[x & (yy == 0)] == 0).mean()) if (x & (yy == 0)).any() else np.nan,
                        y,
                        pred,
                        kv,
                    )
                    def_rows.append(
                        dict(
                            label_set=label_set,
                            model=m,
                            config=cfg_name,
                            rule=rule_name,
                            taus_raw=json.dumps(taus_raw),
                            taus_jeffreys=json.dumps(taus_jeff),
                            aurc=round(aurc, 5),
                            n_total=len(y),
                            n_accepted=n_acc,
                            n_deferred=n_def,
                            coverage=round(float(kv.mean()), 4),
                            coverage_ci95_lo=round(cov_lo, 4),
                            coverage_ci95_hi=round(cov_hi, 4),
                            accepted_acc=round(float((pa == ya).mean()), 4),
                            accepted_acc_ci95_lo=round(acc_lo, 4),
                            accepted_acc_ci95_hi=round(acc_hi, 4),
                            accepted_macro_f1=round(float(f1_score(ya, pa, average="macro")), 4),
                            accepted_macro_f1_ci95_lo=round(f1_lo, 4),
                            accepted_macro_f1_ci95_hi=round(f1_hi, 4),
                            accepted_bego_recall=round(float((pa[ya == 0] == 0).mean()), 4),
                            accepted_bego_recall_ci95_lo=round(br_lo, 4),
                            accepted_bego_recall_ci95_hi=round(br_hi, 4),
                            errors_at_100pct=total_err_100,
                            residual_errors_accepted=err_rem,
                            errors_removed=total_err_100 - err_rem,
                            errors_removed_share=round(float(1.0 - err_rem / max(total_err_100, 1)), 4),
                        )
                    )
                    for b, bn in enumerate(NAMES):
                        bm = y == b
                        n_c, n_c_acc = int(bm.sum()), int((bm & kv).sum())
                        err_c_100 = int((bm & (pred != y)).sum())
                        err_c_rem = int((bm & kv & (pred != y)).sum())
                        def_cls_rows.append(
                            dict(
                                label_set=label_set,
                                model=m,
                                config=cfg_name,
                                rule=rule_name,
                                brand=bn,
                                n_total=n_c,
                                n_accepted=n_c_acc,
                                n_deferred=n_c - n_c_acc,
                                class_coverage=round(n_c_acc / max(n_c, 1), 4),
                                errors_at_100pct=err_c_100,
                                residual_errors_accepted=err_c_rem,
                                errors_deferred=err_c_100 - err_c_rem,
                                accepted_recall=round(int((bm & kv & (pred == y)).sum()) / max(n_c_acc, 1), 4) if n_c_acc else np.nan,
                            )
                        )

    df_cal = pd.DataFrame(cal_rows)
    df_def = pd.DataFrame(def_rows)
    df_cls = pd.DataFrame(def_cls_rows)
    df_full = pd.DataFrame(full_rows)
    df_cal.to_csv(OUT / "final_val_calibration.csv", index=False)
    df_def.to_csv(OUT / "final_val_deferral.csv", index=False)
    df_cls.to_csv(OUT / "final_val_deferral_by_class.csv", index=False)
    df_full.to_csv(OUT / "final_retrained_ensemble_metrics.csv", index=False)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    print("=== RETRAINED FULL METRICS ===")
    print(df_full[df_full.config == "3seed_prob_ensemble"].to_string(index=False))
    print("\n=== FINAL CALIBRATION (3seed_prob_ensemble) ===")
    print(df_cal[df_cal.config == "3seed_prob_ensemble"][["label_set","model","calibration","T_mean","ece","ece_ci95_lo","ece_ci95_hi","brier","brier_ci95_lo","brier_ci95_hi","nll","mean_conf"]].to_string(index=False))
    print("\n=== FINAL DEFERRAL (original_n1590, 3seed_prob_ensemble) ===")
    print(df_def[(df_def.label_set == "original_n1590") & (df_def.config == "3seed_prob_ensemble")][["model","rule","coverage","n_deferred","accepted_acc","accepted_macro_f1","accepted_bego_recall","residual_errors_accepted","errors_removed_share","aurc"]].to_string(index=False))
    print("\n=== FINAL CLASS DEFERRAL (original_n1590, 3seed_prob_ensemble) ===")
    print(df_cls[(df_cls.label_set == "original_n1590") & (df_cls.config == "3seed_prob_ensemble") & (df_cls.rule.isin(["prospective_val_quantile_95pct","prospective_fixed_jeffreys_conf_0.90","posthoc_observed_test_95pct"]))].to_string(index=False))


if __name__ == "__main__":
    main()
