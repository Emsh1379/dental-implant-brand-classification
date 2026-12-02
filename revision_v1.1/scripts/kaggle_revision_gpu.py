#!/usr/bin/env python3
"""Self-contained Kaggle GPU script for CPS-D-26-01108 Major Revision (Comments 4 & 5).

Downloads public benchmark files (`crops.npy`, `metadata.csv`, `folds.json`) from Hugging Face
(`emad2001/dental-implant-brand-benchmark`), retrains ViT-B/16 and DenseNet121 across
5 source-radiograph-grouped folds x 3 seeds = 30 jobs with the exact manuscript training recipe,
saves BOTH validation and test logits/probabilities, evaluates strictly test-independent
validation-fitted temperature scaling and prospective deferral rules, packages outputs into
`/kaggle/working/cps_revision_gpu_outputs.zip`, and uploads all outputs to
`emad2001/dental-implant-brand-classification/cps_revision_gpu/`.
"""
import json
import os
import shutil
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from scipy.optimize import minimize_scalar
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from torchvision import models as tvm

HF_PUBLIC_REPO = "emad2001/dental-implant-brand-benchmark"
HF_UPLOAD_REPO = "emad2001/dental-implant-brand-classification"
HF_PREFIX = "cps_revision_gpu"

WORK_DIR = Path("/tmp/cps_rev_gpu")
OUT_JSON_DIR = WORK_DIR / "results_val_test"
REPORT_DIR = WORK_DIR / "report_val_cal"
KAGGLE_OUT = Path("/kaggle/working")
ZIP_OUT = KAGGLE_OUT / "cps_revision_gpu_outputs.zip"

MODELS = ["vit_b_16", "densenet121"]
SEEDS = [0, 1, 2]
FOLDS = [0, 1, 2, 3, 4]
NAMES = ["Bego", "Bicon", "ITI"]
EXCLUDED_IDX = {2872, 2950, 2882}  # Bicon-285, Bicon-553, Bicon-305 (empty box)

HPARAMS = {
    "densenet121": (12, 2e-4, 1e-3),
    "vit_b_16": (12, 5e-5, 5e-4),
}


def verify_hf_auth() -> HfApi:
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        raise RuntimeError("HF_TOKEN missing from environment. Attach HF_TOKEN in Kaggle Secrets.")
    api = HfApi(token=token)
    who = api.whoami()
    print(f"HF authenticated as: {who.get('name')} -> will upload to {HF_UPLOAD_REPO}/{HF_PREFIX}/", flush=True)
    return api


def ensure_data_and_weights():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for fname in ("crops.npy", "metadata.csv", "folds.json"):
        local_p = WORK_DIR / fname
        if not local_p.exists():
            print(f"Downloading {fname} from {HF_PUBLIC_REPO}...", flush=True)
            dl = hf_hub_download(repo_id=HF_PUBLIC_REPO, filename=fname, repo_type="dataset")
            os.symlink(dl, local_p)
    print("Pre-caching torchvision ImageNet weights...", flush=True)
    tvm.vit_b_16(weights="DEFAULT")
    tvm.densenet121(weights="DEFAULT")


def build_model(name: str, n: int = 3):
    if name == "densenet121":
        m = tvm.densenet121(weights="DEFAULT")
        m.classifier = nn.Linear(1024, n)
        return m, m.classifier
    if name == "vit_b_16":
        m = tvm.vit_b_16(weights="DEFAULT")
        m.heads.head = nn.Linear(768, n)
        return m, m.heads.head
    raise ValueError(name)


def prep_batch(x: torch.Tensor, dev: torch.device, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    x = x.to(dev).float().div(255.0)
    if x.ndim == 3:
        x = x.unsqueeze(1).expand(-1, 3, -1, -1)
    return (x - mean) / std


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    B = x.shape[0]
    dev = x.device
    ang = (torch.rand(B, device=dev) - 0.5) * 2.0 * np.deg2rad(10.0)
    sc = 1.0 + (torch.rand(B, device=dev) - 0.5) * 0.2
    tx, ty = [(torch.rand(B, device=dev) - 0.5) * 0.1 for _ in range(2)]
    flip = (torch.rand(B, device=dev) < 0.5).float() * 2.0 - 1.0
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack(
        [torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1
    )
    x = F.grid_sample(
        x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="border", align_corners=False
    )
    c = 1.0 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.4
    b = (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.4
    return x * c + b


@torch.no_grad()
def predict_logits(model, X_tensor: torch.Tensor, idx: np.ndarray, dev: torch.device, mean: torch.Tensor, std: torch.Tensor, bs: int = 64):
    model.eval()
    logits_list = []
    for i in range(0, len(idx), bs):
        xb = prep_batch(X_tensor[idx[i : i + bs]], dev, mean, std)
        with torch.autocast("cuda", dtype=torch.float16):
            logits_list.append(model(xb).float().cpu())
    logits = torch.cat(logits_list, dim=0)
    probs = F.softmax(logits, dim=1)
    return logits.numpy(), probs.numpy()


def cls_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    pred = p.argmax(1)
    f1s = f1_score(y, pred, average=None, labels=[0, 1, 2], zero_division=0)
    rec = np.diag(confusion_matrix(y, pred, labels=[0, 1, 2])) / np.maximum(np.bincount(y, minlength=3), 1)
    return dict(
        acc=float((pred == y).mean()),
        bal_acc=float(balanced_accuracy_score(y, pred)),
        macro_f1=float(f1s.mean()),
        f1=f1s.tolist(),
        recall=rec.tolist(),
    )


def run_shard(gpu_id: int, jobs: list):
    """Run a shard of (seed, fold, model) jobs on one GPU."""
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    torch.backends.cudnn.benchmark = True

    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    X = torch.from_numpy(np.load(WORK_DIR / "crops.npy"))
    meta = pd.read_csv(WORK_DIR / "metadata.csv").set_index("idx").sort_index()
    folds = {f["fold"]: f for f in json.load(open(WORK_DIR / "folds.json"))["folds"] if f["rep"] == 0}
    y_all = torch.tensor(meta["brand"].values, dtype=torch.long)

    for seed, fold, name in jobs:
        tag = f"s{seed}_r0_f{fold}_raw_orig_{name}"
        out_path = OUT_JSON_DIR / f"{tag}.json"
        if out_path.exists():
            print(f"[GPU {gpu_id}] skip {tag}", flush=True)
            continue

        fd = folds[fold]
        tr = np.array(fd["train"], dtype=np.int64)
        va = np.array(fd["val"], dtype=np.int64)
        te = np.array(fd["test"], dtype=np.int64)
        assert len(set(va.tolist()) & set(te.tolist())) == 0
        assert len(set(tr.tolist()) & set(va.tolist())) == 0
        assert len(set(tr.tolist()) & set(te.tolist())) == 0

        torch.manual_seed(fold + 100000 * seed)
        np.random.seed(fold + 100000 * seed)
        epochs, lr_b, lr_h = HPARAMS[name]
        model, head = build_model(name, n=3)
        model = model.to(dev).to(memory_format=torch.channels_last)
        hp = {id(p) for p in head.parameters()}
        opt = torch.optim.AdamW(
            [
                {"params": [p for p in model.parameters() if id(p) not in hp], "lr": lr_b},
                {"params": head.parameters(), "lr": lr_h},
            ],
            weight_decay=1e-2,
        )
        bs = 32
        steps = epochs * int(np.ceil(len(tr) / bs))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr_b, lr_h], total_steps=steps, pct_start=0.15)
        cnt = np.bincount(meta.loc[tr, "brand"].values, minlength=3)
        w = torch.tensor(len(tr) / (3.0 * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
        crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
        scaler = (
            torch.amp.GradScaler("cuda")
            if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
            else torch.cuda.amp.GradScaler()
        )

        best_score, best_ep, best_state, t0 = -1.0, 0, None, time.time()
        for ep in range(epochs):
            model.train()
            perm = np.random.permutation(tr)
            for i in range(0, len(perm) - bs + 1, bs):
                b = perm[i : i + bs]
                xb = augment_batch(prep_batch(X[b], dev, mean, std))
                yb = y_all[b].to(dev)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = crit(model(xb), yb)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
            _, pv = predict_logits(model, X, va, dev, mean, std)
            mv = cls_metrics(y_all[va].numpy(), pv)
            score = mv["macro_f1"] + 1e-3 * mv["acc"]
            if score > best_score:
                best_score = score
                best_ep = ep + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        val_logits, val_probs = predict_logits(model, X, va, dev, mean, std)
        test_logits, test_probs = predict_logits(model, X, te, dev, mean, std)
        vm = cls_metrics(y_all[va].numpy(), val_probs)
        tm = cls_metrics(y_all[te].numpy(), test_probs)
        res = {
            "job": tag,
            "seed": seed,
            "fold": fold,
            "model": name,
            "best_epoch": best_ep,
            "seconds": round(time.time() - t0, 2),
            "val_idx": va.tolist(),
            "val_y": y_all[va].tolist(),
            "val_logits": np.round(val_logits, 5).tolist(),
            "val_probs": np.round(val_probs, 6).tolist(),
            "val_metrics": vm,
            "test_idx": te.tolist(),
            "test_y": y_all[te].tolist(),
            "test_logits": np.round(test_logits, 5).tolist(),
            "test_probs": np.round(test_probs, 6).tolist(),
            "test_metrics": tm,
        }
        json.dump(res, open(out_path, "w"))
        print(
            f"[GPU {gpu_id}] {tag}: val_f1={vm['macro_f1']:.3f} test_acc={tm['acc']:.3f} "
            f"test_f1={tm['macro_f1']:.3f} bego_rec={tm['recall'][0]:.3f} ({res['seconds']:.0f}s)",
            flush=True,
        )
        del model, opt, best_state
        torch.cuda.empty_cache()


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def temp_scale_logits(logits: np.ndarray, T: float) -> np.ndarray:
    return softmax_np(logits / T)


def temp_scale_probs(probs: np.ndarray, T: float) -> np.ndarray:
    p = np.clip(probs, 1e-7, 1.0)
    q = np.exp(np.log(p) / T)
    return q / q.sum(axis=1, keepdims=True)


def fit_temperature_on_val(val_scores: np.ndarray, val_y: np.ndarray, is_logits: bool) -> float:
    fn = temp_scale_logits if is_logits else temp_scale_probs
    res = minimize_scalar(
        lambda t: -np.log(np.clip(fn(val_scores, t)[np.arange(len(val_y)), val_y], 1e-12, 1.0)).mean(),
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


def cal_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-7, 1.0)
    return {
        "acc": float((p.argmax(1) == y).mean()),
        "ece": calc_ece(y, p),
        "classwise_ece": calc_cw_ece(y, p),
        "brier": float(((p - np.eye(3)[y]) ** 2).sum(1).mean()),
        "nll": float(-np.log(p[np.arange(len(y)), y]).mean()),
        "mean_conf": float(p.max(1).mean()),
    }


def precompute_cluster_boot_sels(cgroups: np.ndarray, y: np.ndarray, B: int = 2000, seed: int = 2026):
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


def cluster_ci_fast(sel_list, fn, *arrays):
    vals = np.fromiter((fn(*(a[sel] for a in arrays)) for sel in sel_list), dtype=float, count=len(sel_list))
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def evaluate_all_calibration_and_deferral():
    meta = pd.read_csv(WORK_DIR / "metadata.csv").set_index("idx")
    runs = {}
    for m in MODELS:
        for s in SEEDS:
            for f in FOLDS:
                runs[(m, s, f)] = json.load(open(OUT_JSON_DIR / f"s{s}_r0_f{f}_raw_orig_{m}.json"))

    ref_idx = np.sort(np.concatenate([np.array(runs[(MODELS[0], 0, k)]["test_idx"]) for k in FOLDS]))
    ref_y = meta.loc[ref_idx, "brand"].values
    cg_col = "source_group" if "source_group" in meta.columns else "cgroup"
    boot_cache = {}
    for label_set, keep_fn in (
        ("original_n1590", lambda ix: np.ones(len(ix), dtype=bool)),
        ("reviewed_n1587", lambda ix: ~np.isin(ix, list(EXCLUDED_IDX))),
    ):
        mk = keep_fn(ref_idx)
        boot_cache[label_set] = precompute_cluster_boot_sels(meta.loc[ref_idx[mk], cg_col].values, ref_y[mk], B=2000, seed=2026)

    cal_rows, def_rows, def_cls_rows = [], [], []
    for m in MODELS:
        configs = [(f"seed_{s}", [s], "probs") for s in SEEDS] + [
            ("3seed_prob_ensemble", SEEDS, "probs"),
            ("3seed_logit_ensemble", SEEDS, "logits"),
        ]
        for cfg_name, seed_list, space in configs:
            fold_Ts, fold_data = [], []
            for k in FOLDS:
                r0 = runs[(m, seed_list[0], k)]
                val_y, te_idx, te_y = np.array(r0["val_y"]), np.array(r0["test_idx"]), np.array(r0["test_y"])
                if space == "probs":
                    val_sc = np.mean([np.array(runs[(m, s, k)]["val_probs"]) for s in seed_list], axis=0)
                    te_sc = np.mean([np.array(runs[(m, s, k)]["test_probs"]) for s in seed_list], axis=0)
                    is_log, te_raw_p = False, te_sc
                else:
                    val_sc = np.mean([np.array(runs[(m, s, k)]["val_logits"]) for s in seed_list], axis=0)
                    te_sc = np.mean([np.array(runs[(m, s, k)]["test_logits"]) for s in seed_list], axis=0)
                    is_log, te_raw_p = True, softmax_np(te_sc)

                T_k = fit_temperature_on_val(val_sc, val_y, is_logits=is_log)
                val_cal_p = temp_scale_logits(val_sc, T_k) if is_log else temp_scale_probs(val_sc, T_k)
                te_cal_p = temp_scale_logits(te_sc, T_k) if is_log else temp_scale_probs(te_sc, T_k)
                fold_Ts.append(T_k)
                fold_data.append(dict(fold=k, val_cal_p=val_cal_p, te_idx=te_idx, te_y=te_y, te_raw_p=te_raw_p, te_cal_p=te_cal_p))

            te_idx_all = np.concatenate([d["te_idx"] for d in fold_data])
            o = np.argsort(te_idx_all)
            te_idx_all = te_idx_all[o]
            te_y_all = np.concatenate([d["te_y"] for d in fold_data])[o]
            te_raw_all = np.concatenate([d["te_raw_p"] for d in fold_data])[o]
            te_cal_all = np.concatenate([d["te_cal_p"] for d in fold_data])[o]
            te_fold_all = np.concatenate([[d["fold"]] * len(d["te_y"]) for d in fold_data])[o]

            for label_set, keep_fn in (
                ("original_n1590", lambda ix: np.ones(len(ix), dtype=bool)),
                ("reviewed_n1587", lambda ix: ~np.isin(ix, list(EXCLUDED_IDX))),
            ):
                mask = keep_fn(te_idx_all)
                y, p_raw, p_cal, fo = te_y_all[mask], te_raw_all[mask], te_cal_all[mask], te_fold_all[mask]
                sel_list = boot_cache[label_set]

                for tag_p, q in (("raw", p_raw), ("val_temp_scaled", p_cal)):
                    cm = cal_metrics(y, q)
                    ece_lo, ece_hi = cluster_ci_fast(sel_list, calc_ece, y, q)
                    brier_lo, brier_hi = cluster_ci_fast(
                        sel_list, lambda yy, pp: float(((pp - np.eye(3)[yy]) ** 2).sum(1).mean()), y, q
                    )
                    cal_rows.append(
                        dict(
                            label_set=label_set,
                            model=m,
                            config=cfg_name,
                            probs=tag_p,
                            T_mean=round(float(np.mean(fold_Ts)), 4) if tag_p != "raw" else 1.0,
                            T_sd=round(float(np.std(fold_Ts, ddof=1)), 4) if tag_p != "raw" else 0.0,
                            T_per_fold=json.dumps([round(t, 4) for t in fold_Ts]) if tag_p != "raw" else "[]",
                            ece=round(cm["ece"], 4),
                            ece_ci95_lo=round(ece_lo, 4),
                            ece_ci95_hi=round(ece_hi, 4),
                            classwise_ece=round(cm["classwise_ece"], 4),
                            brier=round(cm["brier"], 4),
                            brier_ci95_lo=round(brier_lo, 4),
                            brier_ci95_hi=round(brier_hi, 4),
                            nll=round(cm["nll"], 4),
                            mean_conf=round(cm["mean_conf"], 4),
                            acc=round(cm["acc"], 4),
                        )
                    )

                conf_all, pred_all = p_cal.max(1), p_cal.argmax(1)
                ord_all = np.argsort(-conf_all)
                aurc = float((np.cumsum((pred_all != y)[ord_all]) / np.arange(1, len(y) + 1)).mean())

                rules = []
                for tgt in (0.95, 0.90, 0.85):
                    kv, taus = np.zeros(len(y), dtype=bool), []
                    for d in fold_data:
                        tau_k = float(np.quantile(d["val_cal_p"].max(1), 1.0 - tgt))
                        taus.append(tau_k)
                        kv[fo == d["fold"]] = conf_all[fo == d["fold"]] >= tau_k
                    rules.append((f"prospective_val_quantile_{int(tgt*100)}pct", f"val_q({tgt:.2f})", kv, taus))

                for tau_fix in (0.85, 0.90, 0.95):
                    rules.append((f"prospective_fixed_conf_{tau_fix:.2f}", f"tau>={tau_fix:.2f}", conf_all >= tau_fix, [tau_fix] * 5))

                for obs_cov in (0.95, 0.90):
                    n_k = int(round(obs_cov * len(y)))
                    kv = np.zeros(len(y), dtype=bool)
                    kv[ord_all[:n_k]] = True
                    rules.append((f"posthoc_observed_test_{int(obs_cov*100)}pct", f"posthoc_top{int(obs_cov*100)}%", kv, [float(conf_all[ord_all[n_k - 1]])]))

                total_err_100 = int((pred_all != y).sum())
                for rule_name, rule_desc, kv, taus in rules:
                    n_acc, n_def = int(kv.sum()), int(len(y) - kv.sum())
                    ya, pa = y[kv], pred_all[kv]
                    err_rem = int((pa != ya).sum())
                    cov_lo, cov_hi = cluster_ci_fast(sel_list, lambda x: float(x.mean()), kv)
                    acc_lo, acc_hi = cluster_ci_fast(
                        sel_list, lambda yy, pp, x: float((pp[x] == yy[x]).mean()) if x.any() else np.nan, y, pred_all, kv
                    )
                    brec_lo, brec_hi = cluster_ci_fast(
                        sel_list,
                        lambda yy, pp, x: float((pp[x & (yy == 0)] == 0).mean()) if (x & (yy == 0)).any() else np.nan,
                        y,
                        pred_all,
                        kv,
                    )
                    def_rows.append(
                        dict(
                            label_set=label_set,
                            model=m,
                            config=cfg_name,
                            rule=rule_name,
                            rule_desc=rule_desc,
                            taus_per_fold=json.dumps([round(t, 4) for t in taus]),
                            aurc=round(aurc, 5),
                            n_total=len(y),
                            n_accepted=n_acc,
                            n_deferred=n_def,
                            coverage=round(float(kv.mean()), 4),
                            coverage_ci95_lo=round(cov_lo, 4),
                            coverage_ci95_hi=round(cov_hi, 4),
                            accepted_acc=round(float((pa == ya).mean()), 4) if n_acc else np.nan,
                            accepted_acc_ci95_lo=round(acc_lo, 4),
                            accepted_acc_ci95_hi=round(acc_hi, 4),
                            accepted_macro_f1=round(float(f1_score(ya, pa, average="macro")), 4) if n_acc else np.nan,
                            accepted_bego_recall=round(float((pa[ya == 0] == 0).mean()), 4) if (ya == 0).any() else np.nan,
                            accepted_bego_recall_ci95_lo=round(brec_lo, 4),
                            accepted_bego_recall_ci95_hi=round(brec_hi, 4),
                            errors_at_100pct=total_err_100,
                            residual_errors_accepted=err_rem,
                            errors_removed=total_err_100 - err_rem,
                            errors_removed_share=round(float(1.0 - err_rem / max(total_err_100, 1)), 4),
                        )
                    )
                    for b, bn in enumerate(NAMES):
                        bm = y == b
                        n_c, n_c_acc = int(bm.sum()), int((bm & kv).sum())
                        err_c_100, err_c_rem = int((bm & (pred_all != y)).sum()), int((bm & kv & (pred_all != y)).sum())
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
                                accepted_recall=round(int((bm & kv & (pred_all == y)).sum()) / max(n_c_acc, 1), 4)
                                if n_c_acc
                                else np.nan,
                            )
                        )

    pd.DataFrame(cal_rows).to_csv(REPORT_DIR / "val_calibration_summary.csv", index=False)
    pd.DataFrame(def_rows).to_csv(REPORT_DIR / "val_prospective_deferral.csv", index=False)
    pd.DataFrame(def_cls_rows).to_csv(REPORT_DIR / "val_prospective_deferral_by_class.csv", index=False)
    KAGGLE_OUT.mkdir(parents=True, exist_ok=True)
    for p in REPORT_DIR.glob("*.csv"):
        shutil.copy(p, KAGGLE_OUT / p.name)

    print("\n=== VALIDATION-FITTED CALIBRATION (original_n1590, 3seed_prob_ensemble) ===", flush=True)
    c_df = pd.DataFrame(cal_rows)
    print(c_df[(c_df.label_set == "original_n1590") & (c_df.config == "3seed_prob_ensemble")].to_string(index=False), flush=True)
    print("\n=== PROSPECTIVE DEFERRAL (original_n1590, 3seed_prob_ensemble) ===", flush=True)
    d_df = pd.DataFrame(def_rows)
    print(
        d_df[(d_df.label_set == "original_n1590") & (d_df.config == "3seed_prob_ensemble")][
            ["model", "rule", "coverage", "n_deferred", "accepted_acc", "accepted_bego_recall", "residual_errors_accepted", "errors_removed_share"]
        ].to_string(index=False),
        flush=True,
    )
    print("\n=== CLASS-SPECIFIC DEFERRAL (original_n1590, 3seed_prob_ensemble) ===", flush=True)
    dc_df = pd.DataFrame(def_cls_rows)
    print(
        dc_df[
            (dc_df.label_set == "original_n1590")
            & (dc_df.config == "3seed_prob_ensemble")
            & (dc_df.rule.isin(["prospective_val_quantile_95pct", "prospective_fixed_conf_0.90", "posthoc_observed_test_95pct"]))
        ].to_string(index=False),
        flush=True,
    )


def package_outputs():
    KAGGLE_OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(REPORT_DIR.glob("*.csv")):
            z.write(p, f"report_val_cal/{p.name}")
        for p in sorted(OUT_JSON_DIR.glob("*.json")):
            z.write(p, f"results_val_test/{p.name}")
    print(f"PACKAGED -> {ZIP_OUT} ({ZIP_OUT.stat().st_size / 1e6:.2f} MB)", flush=True)


def upload_to_hf(api: HfApi):
    print(f"\nUploading outputs to Hugging Face: {HF_UPLOAD_REPO}/{HF_PREFIX}/ ...", flush=True)
    api.upload_file(
        path_or_fileobj=str(ZIP_OUT),
        path_in_repo=f"{HF_PREFIX}/cps_revision_gpu_outputs.zip",
        repo_id=HF_UPLOAD_REPO,
        repo_type="dataset",
        commit_message="Add CPS-D-26-01108 revision validation-fitted calibration & prospective deferral outputs",
    )
    api.upload_folder(
        folder_path=str(REPORT_DIR),
        path_in_repo=f"{HF_PREFIX}/report_val_cal",
        repo_id=HF_UPLOAD_REPO,
        repo_type="dataset",
        commit_message="Add CPS-D-26-01108 revision calibration/deferral CSV reports",
    )
    print(f"UPLOAD COMPLETE -> https://huggingface.co/datasets/{HF_UPLOAD_REPO}/tree/main/{HF_PREFIX}", flush=True)


def main():
    api = verify_hf_auth()
    ensure_data_and_weights()
    all_jobs = [(s, f, m) for m in MODELS for s in SEEDS for f in FOLDS]
    n_gpus = torch.cuda.device_count()
    print(f"Detected {n_gpus} CUDA GPU(s). Running {len(all_jobs)} jobs...", flush=True)
    if n_gpus >= 2:
        shards = [all_jobs[0::2], all_jobs[1::2]]
        ctx = torch.multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
            for fut in [ex.submit(run_shard, g, shards[g]) for g in range(2)]:
                fut.result()
    elif n_gpus == 1:
        run_shard(0, all_jobs)
    else:
        raise RuntimeError("No CUDA GPU detected! Turn on GPU T4 x2 in Kaggle Notebook options.")
    evaluate_all_calibration_and_deferral()
    package_outputs()
    upload_to_hf(api)


if __name__ == "__main__":
    main()
