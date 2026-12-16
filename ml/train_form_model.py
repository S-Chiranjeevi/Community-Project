"""Train, cross-validate, and export RehabFormNet (Multi-Dataset Exercise + Form Correction Model).

Trains on unified 3D pose sequences from UI-PRMD (Vicon 3D), IntelliRehabDS (3D),
REHAB24-6 (3D), and MM-Fit (3D), using strict subject-disjoint 5-fold cross-validation.
Exports:
  - public/models/rehab_form_model.onnx (5-fold ensemble ONNX graph for browser inference)
  - public/models/form_reference.json (per-exercise biomechanical percentiles)
  - ml/artifacts/rehab_form_model.pt (PyTorch ensemble checkpoint)
  - ml/artifacts/form_model_metrics.json (subject-disjoint 5-fold OOF metrics)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
from features import (
    FAULT_NAMES,
    augment_canon,
    build_fault_targets,
    compute_biomechanical_metrics,
    compute_sequence_features,
)
from prepare_datasets import build_cache

torch.set_num_threads(min(6, os.cpu_count() or 4))


class SEBlock1D(nn.Module):
    def __init__(self, ch: int, r: int = 4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(ch, ch // r),
            nn.GELU(),
            nn.Linear(ch // r, ch),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x.mean(dim=-1)).unsqueeze(-1)


class ResTCNBlock(nn.Module):
    def __init__(self, ch: int, dilation: int = 1, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(ch),
            SEBlock1D(ch),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class RehabFormNet(nn.Module):
    def __init__(self, in_dim: int, num_ex: int, num_faults: int = len(FAULT_NAMES), hidden: int = 96):
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(1, 1, in_dim))
        self.register_buffer("feat_std", torch.ones(1, 1, in_dim))
        self.in_proj = nn.Sequential(
            nn.Conv1d(in_dim, hidden, kernel_size=1),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )
        self.tcn = nn.Sequential(
            ResTCNBlock(hidden, dilation=1, dropout=0.25),
            ResTCNBlock(hidden, dilation=2, dropout=0.25),
            ResTCNBlock(hidden, dilation=4, dropout=0.25),
        )
        self.attn_heads = nn.Conv1d(hidden, 4, kernel_size=1)
        self.bio_mlp = nn.Sequential(
            nn.Linear(16 * 5, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        pooled_dim = hidden * 4 + hidden + 64
        self.ex_head = nn.Sequential(
            nn.Linear(pooled_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_ex),
        )
        self.ex_emb = nn.Linear(num_ex, 32, bias=False)
        self.form_trunk = nn.Sequential(
            nn.Linear(pooled_dim + 32, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        self.ok_head = nn.Linear(128, 2)
        self.fault_head = nn.Linear(128, num_faults)

    def forward(self, x):
        xn = (x - self.feat_mean) / self.feat_std
        bio = xn[:, :, 45:61]
        b_min = bio.min(1).values
        b_max = bio.max(1).values
        # Use unbiased=False std for clean ONNX export
        b_mean = bio.mean(1, keepdim=True)
        b_std = torch.sqrt(((bio - b_mean) ** 2).mean(1) + 1e-6)
        bio_stats = torch.cat([b_min, b_max, b_max - b_min, b_mean.squeeze(1), b_std], dim=-1)
        bio_emb = self.bio_mlp(bio_stats)

        h = self.in_proj(xn.transpose(1, 2))
        h = self.tcn(h)
        w = torch.softmax(self.attn_heads(h), dim=-1)
        glimpses = torch.bmm(w, h.transpose(1, 2)).reshape(x.shape[0], -1)
        p_max = h.max(dim=-1).values
        fused = torch.cat([glimpses, p_max, bio_emb], dim=-1)

        ex_logits = self.ex_head(fused)
        ex_ctx = self.ex_emb(torch.softmax(ex_logits, dim=-1))
        form_h = self.form_trunk(torch.cat([fused, ex_ctx], dim=-1))
        return ex_logits, self.ok_head(form_h), self.fault_head(form_h)


class EnsembleRehabFormNet(nn.Module):
    """Averages logits across 5 subject-disjoint fold models for calibrated deployment."""

    def __init__(self, models: list[RehabFormNet]):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x):
        ex_sum = None
        ok_sum = None
        ft_sum = None
        for m in self.models:
            ex_l, ok_l, ft_l = m(x)
            ex_sum = ex_l if ex_sum is None else ex_sum + ex_l
            ok_sum = ok_l if ok_sum is None else ok_sum + ok_l
            ft_sum = ft_l if ft_sum is None else ft_sum + ft_l
        n = float(len(self.models))
        return ex_sum / n, ok_sum / n, ft_sum / n


def make_5folds(subjects: np.ndarray, sources: np.ndarray, seed: int = 42) -> list[set[str]]:
    rng = random.Random(seed)
    ui = sorted(set(subjects[sources == "UI-PRMD"].tolist()))
    rh = sorted(set(s for s in subjects[sources == "REHAB24-6"].tolist() if s != "rehab:10"))
    i2 = sorted(set(s for s in subjects[sources == "IRDS"].tolist() if s.startswith("irds:2")))
    iok = sorted(set(s for s in subjects[sources == "IRDS"].tolist() if not s.startswith("irds:2")))
    mm = sorted(set(subjects[sources == "MM-Fit"].tolist()))
    for lst in (ui, rh, i2, iok):
        rng.shuffle(lst)
    folds = [set(ui[k::5]) | set(rh[k::5]) | set(i2[k::5]) | set(iok[k::5]) for k in range(5)]
    for k, msub in enumerate(mm):
        folds[k % 5].add(msub)
    return folds


def train_and_export(data_dir: Path, epochs: int = 30, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cache_path = data_dir / "cache_canon_3d.npz"
    if not cache_path.exists():
        build_cache(data_dir, cache_path)

    d = np.load(cache_path)
    seqs = d["seqs"]
    ex_ids = d["ex_ids"]
    ok_y = d["ok_y"]
    has_ok_label = d["has_ok_label"] if "has_ok_label" in d else np.ones(len(seqs), dtype=np.int64)
    sources = d["sources"]
    subjects = d["subjects"]
    ex_names = d["exercises"].tolist()
    num_ex = len(ex_names)
    in_dim = 122

    t0 = time.time()
    X_base = compute_sequence_features(seqs)
    bio_metrics = compute_biomechanical_metrics(seqs)
    print(f"Prepared {len(seqs)} 3D clips across {num_ex} exercises in {time.time() - t0:.1f}s", flush=True)

    folds = make_5folds(subjects, sources, seed=seed)
    rng_np = np.random.default_rng(seed)

    oof_ex, oof_ok, oof_has_ok, oof_src, oof_sub = [], [], [], [], []
    oof_ep, oof_op, oof_op_prob, oof_fp, oof_fp_prob, oof_ft = [], [], [], [], [], []
    fold_models: list[RehabFormNet] = []

    for fold in range(5):
        ft0 = time.time()
        te_set = folds[fold]
        va_set = folds[(fold + 1) % 5]
        te = np.array([s in te_set for s in subjects])
        va = np.array([s in va_set for s in subjects])
        tr = ~(te | va)

        fault_targets, _ = build_fault_targets(bio_metrics, ex_ids, ok_y, ex_names, tr)

        aug1 = compute_sequence_features(augment_canon(seqs[tr], ex_ids[tr], ex_names, rng_np))
        aug2 = compute_sequence_features(augment_canon(seqs[tr], ex_ids[tr], ex_names, rng_np))
        X_tr = np.concatenate([X_base[tr], aug1, aug2], axis=0)
        ex_tr = np.tile(ex_ids[tr], 3)
        ok_tr = np.tile(ok_y[tr], 3)
        hok_tr = np.tile(has_ok_label[tr], 3)
        ft_tr = np.tile(fault_targets[tr], (3, 1))
        src_tr = np.tile(sources[tr], 3)

        mean = X_tr.mean(axis=(0, 1), keepdims=True)
        std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-5

        model = RehabFormNet(in_dim=in_dim, num_ex=num_ex, hidden=96)
        model.feat_mean.copy_(torch.from_numpy(mean))
        model.feat_std.copy_(torch.from_numpy(std))

        bucket_keys = list(zip(src_tr.tolist(), ex_tr.tolist(), ok_tr.tolist()))
        bucket_cnt = Counter(bucket_keys)
        sample_w = torch.tensor([1.0 / (bucket_cnt[k] ** 0.88) for k in bucket_keys], dtype=torch.double)
        n_epoch_samples = min(int(tr.sum()), 5600)
        batch_size = 192

        X_tr_t = torch.from_numpy(X_tr)
        ex_tr_t = torch.from_numpy(ex_tr)
        ok_tr_t = torch.from_numpy(ok_tr)
        hok_tr_t = torch.from_numpy(hok_tr)
        ft_tr_t = torch.from_numpy(ft_tr)

        loss_ex = nn.CrossEntropyLoss(label_smoothing=0.05)
        loss_ok = nn.CrossEntropyLoss()
        clin_mask = hok_tr == 1
        pos = ft_tr[clin_mask].sum(axis=0)
        neg = int(clin_mask.sum()) - pos
        pos_w = torch.tensor(np.clip(neg / np.maximum(pos, 1.0), 1.0, 10.0), dtype=torch.float32)
        loss_ft = nn.BCEWithLogitsLoss(pos_weight=pos_w)

        opt = torch.optim.AdamW(model.parameters(), lr=3.2e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_score, best_state = -1.0, None
        X_va_t = torch.from_numpy(X_base[va])
        clin_va = has_ok_label[va] == 1
        for ep in range(epochs):
            model.train()
            epoch_idx = torch.multinomial(sample_w, n_epoch_samples, replacement=True)
            for s in range(0, n_epoch_samples, batch_size):
                bi = epoch_idx[s:s + batch_size]
                bx, bex, bok, bhok, bft = X_tr_t[bi], ex_tr_t[bi], ok_tr_t[bi], hok_tr_t[bi], ft_tr_t[bi]
                opt.zero_grad()
                el, ol, fl = model(bx)
                l_ex = loss_ex(el, bex)
                cm = bhok == 1
                if cm.any():
                    l_form = 1.4 * loss_ok(ol[cm], bok[cm]) + 0.7 * loss_ft(fl[cm], bft[cm])
                else:
                    l_form = 0.0
                loss = l_ex + l_form
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            if ep >= 4 or ep == epochs - 1:
                model.eval()
                with torch.no_grad():
                    el, ol, _ = model(X_va_t)
                    ep_v = el.argmax(1).numpy()
                    op_v = ol.argmax(1).numpy()
                    src_ex = [
                        accuracy_score(ex_ids[va][sources[va] == s], ep_v[sources[va] == s])
                        for s in ["UI-PRMD", "IRDS", "REHAB24-6", "MM-Fit"]
                        if (sources[va] == s).any()
                    ]
                    src_bacc = [
                        balanced_accuracy_score(ok_y[va][(sources[va] == s) & clin_va], op_v[(sources[va] == s) & clin_va])
                        for s in ["UI-PRMD", "IRDS", "REHAB24-6"]
                        if ((sources[va] == s) & clin_va).any()
                    ]
                    sc = 0.45 * float(np.mean(src_ex)) + 0.55 * float(np.mean(src_bacc))
                    if sc > best_score:
                        best_score = sc
                        best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if ep == 0 or (ep + 1) % 5 == 0 or ep == epochs - 1:
                print(f"  fold {fold} ep {ep + 1:02d}/{epochs} ({time.time() - ft0:.1f}s)", flush=True)

        model.load_state_dict(best_state)
        model.eval()
        fold_models.append(model)

        with torch.no_grad():
            el, ol, fl = model(torch.from_numpy(X_base[te]))
            ep_t = el.argmax(1).numpy()
            op_prob = torch.softmax(ol, dim=-1)[:, 1].numpy()
            op_t = (op_prob >= 0.5).astype(np.int64)
            fp_prob = torch.sigmoid(fl).numpy()
            fp_t = (fp_prob >= 0.5).astype(np.float32)

        clin_te = has_ok_label[te] == 1
        msg = [
            f"Fold {fold} TEST ({time.time() - ft0:.1f}s): Ex={accuracy_score(ex_ids[te], ep_t):.3f} "
            f"OkBAcc={balanced_accuracy_score(ok_y[te][clin_te], op_t[clin_te]):.3f}"
        ]
        for s in ["UI-PRMD", "IRDS", "REHAB24-6", "MM-Fit"]:
            m = sources[te] == s
            if not m.any():
                continue
            mc = m & clin_te
            if mc.any():
                msg.append(f"{s}(ex={accuracy_score(ex_ids[te][m], ep_t[m]):.3f},ok={balanced_accuracy_score(ok_y[te][mc], op_t[mc]):.3f})")
            else:
                msg.append(f"{s}(ex={accuracy_score(ex_ids[te][m], ep_t[m]):.3f})")
        print(" | ".join(msg), flush=True)

        oof_ex.append(ex_ids[te]); oof_ok.append(ok_y[te]); oof_has_ok.append(has_ok_label[te])
        oof_src.append(sources[te]); oof_sub.append(subjects[te])
        oof_ep.append(ep_t); oof_op.append(op_t); oof_op_prob.append(op_prob)
        oof_fp.append(fp_t); oof_fp_prob.append(fp_prob); oof_ft.append(fault_targets[te])

    ex_a = np.concatenate(oof_ex); ok_a = np.concatenate(oof_ok); hok_a = np.concatenate(oof_has_ok)
    src_a = np.concatenate(oof_src); sub_a = np.concatenate(oof_sub)
    ep_a = np.concatenate(oof_ep); op_a = np.concatenate(oof_op); op_pa = np.concatenate(oof_op_prob)
    fp_a = np.concatenate(oof_fp); fp_pa = np.concatenate(oof_fp_prob); ft_a = np.concatenate(oof_ft)
    clin_a = hok_a == 1

    per_source = {}
    for s in ["UI-PRMD", "IRDS", "REHAB24-6", "MM-Fit"]:
        m = src_a == s
        mc = m & clin_a
        entry = {
            "n": int(m.sum()),
            "exercise_accuracy": float(accuracy_score(ex_a[m], ep_a[m])),
        }
        if mc.any():
            entry["correctness_accuracy"] = float(accuracy_score(ok_a[mc], op_a[mc]))
            entry["correctness_balanced_accuracy"] = float(balanced_accuracy_score(ok_a[mc], op_a[mc]))
            entry["correctness_roc_auc"] = float(roc_auc_score(ok_a[mc], op_pa[mc]))
        per_source[s] = entry
    m2 = np.array([sub.startswith("irds:2") for sub in sub_a])
    per_source["IRDS_2xx_patients"] = {
        "n": int(m2.sum()),
        "exercise_accuracy": float(accuracy_score(ex_a[m2], ep_a[m2])),
        "correctness_balanced_accuracy": float(balanced_accuracy_score(ok_a[m2], op_a[m2])),
        "correctness_roc_auc": float(roc_auc_score(ok_a[m2], op_pa[m2])),
    }

    per_exercise = {}
    for eid, name in enumerate(ex_names):
        em = ex_a == eid
        emc = em & clin_a
        per_exercise[name] = {
            "n": int(em.sum()),
            "exercise_recall": float(accuracy_score(ex_a[em], ep_a[em])),
            "correctness_balanced_accuracy": float(balanced_accuracy_score(ok_a[emc], op_a[emc])) if emc.any() and len(set(ok_a[emc].tolist())) == 2 else None,
        }

    inc_m = clin_a & (ok_a == 0)
    fault_metrics = {
        fname: {
            "balanced_accuracy": float(balanced_accuracy_score(ft_a[inc_m, fi], fp_a[inc_m, fi])),
            "roc_auc": float(roc_auc_score(ft_a[inc_m, fi], fp_pa[inc_m, fi])),
        }
        for fi, fname in enumerate(FAULT_NAMES)
    }

    report = {
        "model": "EnsembleRehabFormNet (5-fold Dilated ResTCN + SqueezeExcite + 4-Head Attention + Biomechanical Branch)",
        "datasets": ["REHAB24-6 (3D)", "IntelliRehabDS (3D)", "UI-PRMD (Vicon 3D)", "MM-Fit (3D)"],
        "exercises": ex_names,
        "faults": FAULT_NAMES,
        "sequence_frames": 60,
        "features_per_frame": in_dim,
        "usable_samples": int(len(seqs)),
        "clinical_correctness_labeled_samples": int(clin_a.sum()),
        "evaluation_protocol": "5-fold strict subject-disjoint out-of-fold evaluation",
        "overall": {
            "exercise_accuracy": float(accuracy_score(ex_a, ep_a)),
            "correctness_accuracy": float(accuracy_score(ok_a[clin_a], op_a[clin_a])),
            "correctness_balanced_accuracy": float(balanced_accuracy_score(ok_a[clin_a], op_a[clin_a])),
            "correctness_roc_auc": float(roc_auc_score(ok_a[clin_a], op_pa[clin_a])),
        },
        "per_source": per_source,
        "per_exercise": per_exercise,
        "fault_metrics_on_incorrect_reps": fault_metrics,
    }

    out_art = ROOT / "ml" / "artifacts"
    out_pub = ROOT / "public" / "models"
    out_art.mkdir(parents=True, exist_ok=True)
    out_pub.mkdir(parents=True, exist_ok=True)

    ensemble = EnsembleRehabFormNet(fold_models).eval()
    torch.save(ensemble.state_dict(), out_art / "rehab_form_model.pt")
    (out_art / "form_model_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Reference biomechanical bounds from all correct clips for live coaching
    _, ref_stats = build_fault_targets(bio_metrics, ex_ids, ok_y, ex_names, np.ones(len(seqs), dtype=bool))
    (out_pub / "form_reference.json").write_text(
        json.dumps({"exercises": ex_names, "faults": FAULT_NAMES, "reference": ref_stats}, indent=2),
        encoding="utf-8",
    )

    dummy = torch.zeros(1, 60, in_dim, dtype=torch.float32)
    torch.onnx.export(
        ensemble,
        dummy,
        out_pub / "rehab_form_model.onnx",
        input_names=["pose_sequence"],
        output_names=["exercise_logits", "correctness_logits", "fault_logits"],
        dynamic_axes={
            "pose_sequence": {0: "batch"},
            "exercise_logits": {0: "batch"},
            "correctness_logits": {0: "batch"},
            "fault_logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    print("\n" + json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / ".training-data")
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_and_export(args.data_dir, epochs=args.epochs, seed=args.seed)
