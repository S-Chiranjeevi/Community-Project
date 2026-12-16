"""Train a compact REHAB24-6 movement/correctness LSTM.

Dataset is academic/non-commercial research use only. See the dataset record
and license before reuse. This script expects 2D joints and Segmentation.csv
from https://zenodo.org/records/13305826.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / ".training-data"
OUT = ROOT / "ml" / "artifacts"
SEQ_LEN = 60
FEATURES = 26 * 2
EXERCISES = ["arm_abduction", "arm_vw", "table_push_up", "leg_abduction", "leg_lunge", "squat"]


def normalize_pose(sequence: np.ndarray) -> np.ndarray:
    """Hip-center and torso-scale the dataset's [frames, 26, xy] skeleton."""
    seq = np.asarray(sequence, dtype=np.float32)
    if seq.ndim != 3 or seq.shape[1] < 26 or seq.shape[2] < 2:
        raise ValueError(f"Expected [frames, 26, >=2], got {seq.shape}")
    seq = seq[:, :26, :2]
    # Spine joint 1 is stable and present across all six exercises.
    center = seq[:, 1:2, :]
    torso = np.linalg.norm(seq[:, 3, :] - seq[:, 0, :], axis=1)
    valid = torso[np.isfinite(torso) & (torso > 1e-5)]
    scale = float(np.median(valid)) if len(valid) else 1.0
    seq = (seq - center) / scale
    seq[~np.isfinite(seq)] = 0
    positions = np.linspace(0, max(0, len(seq) - 1), SEQ_LEN)
    lo = positions.astype(np.int64)
    hi = np.minimum(lo + 1, len(seq) - 1)
    alpha = (positions - lo)[:, None, None]
    return (seq[lo] * (1 - alpha) + seq[hi] * alpha).reshape(SEQ_LEN, FEATURES).astype(np.float32)


def load_samples(joints_zip: Path, segments_csv: Path):
    rows = list(csv.DictReader(segments_csv.open(encoding="utf-8-sig"), delimiter=";"))
    samples, exercise_y, correct_y, groups = [], [], [], []
    missing = 0
    with zipfile.ZipFile(joints_zip) as archive:
        names = set(archive.namelist())
        for row in rows:
            exercise = int(row["exercise_id"])
            if not 1 <= exercise <= len(EXERCISES) or row["mocap_erroneous"] == "1":
                continue
            # Use the horizontal RGB camera's 30 FPS skeleton, matching frame
            # indices in Segmentation.csv and the webcam's 2D landmark input.
            key = f"Ex{exercise}/{row['video_id']}-c17-30fps.npy"
            if key not in names:
                missing += 1
                continue
            with archive.open(key) as file:
                frames = np.load(io.BytesIO(file.read()), allow_pickle=False)
            start, end = int(row["first_frame"]), int(row["last_frame"])
            clip = frames[max(0, start):min(len(frames), end + 1)]
            if len(clip) < 4:
                continue
            samples.append(normalize_pose(clip))
            exercise_y.append(exercise - 1)
            correct_y.append(int(row["correctness"]))
            groups.append(int(row["person_id"]))
    if not samples:
        raise RuntimeError("No usable clips found. Check the dataset layout and segmentation frame indexing.")
    return (np.stack(samples), np.asarray(exercise_y), np.asarray(correct_y),
            np.asarray(groups), missing)


class RehabLSTM(nn.Module):
    def __init__(self, features: int = FEATURES, num_exercises: int = len(EXERCISES)):
        super().__init__()
        self.features = features
        self.num_exercises = num_exercises
        self.lstm = nn.LSTM(features, 64, num_layers=2, batch_first=True, dropout=0.25)
        self.shared = nn.Sequential(nn.Linear(64, 48), nn.ReLU(), nn.Dropout(0.25))
        self.exercise = nn.Linear(48, num_exercises)
        self.correctness = nn.Linear(48, 2)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        shared = self.shared(hidden[-1])
        return self.exercise(shared), self.correctness(shared)


def metrics(model, x, ex_y, ok_y, device):
    model.eval()
    with torch.no_grad():
        ex_logits, ok_logits = model(torch.as_tensor(x, device=device))
        ex_pred = ex_logits.argmax(1).cpu().numpy()
        ok_pred = ok_logits.argmax(1).cpu().numpy()
    return {
        "exercise_accuracy": float((ex_pred == ex_y).mean()),
        "correctness_accuracy": float((ok_pred == ok_y).mean()),
        "correctness_per_class_recall": {
            label: float(((ok_pred == label) & (ok_y == label)).sum() / max(1, (ok_y == label).sum()))
            for label in (0, 1)
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    x, ex_y, ok_y, groups, missing = load_samples(args.data_dir / "2d_joints.zip", args.data_dir / "Segmentation.csv")

    # Subject-disjoint split: no participant contributes repetitions to more
    # than one split. Fixed IDs make runs reproducible.
    people = sorted(set(groups.tolist()))
    if len(people) < 5:
        raise RuntimeError(f"Need at least five distinct participants; found {len(people)}")
    random.Random(args.seed).shuffle(people)
    n_test = max(1, round(len(people) * 0.2))
    n_val = max(1, round(len(people) * 0.2))
    test_people = set(people[:n_test])
    val_people = set(people[n_test:n_test + n_val])
    train_people = set(people[n_test + n_val:])
    train_idx = np.flatnonzero(np.isin(groups, list(train_people)))
    val_idx = np.flatnonzero(np.isin(groups, list(val_people)))
    test_idx = np.flatnonzero(np.isin(groups, list(test_people)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RehabLSTM().to(device)
    train_data = TensorDataset(torch.from_numpy(x[train_idx]), torch.from_numpy(ex_y[train_idx]), torch.from_numpy(ok_y[train_idx]))
    loader = DataLoader(train_data, batch_size=32, shuffle=True)
    ex_weights = torch.tensor(1 / np.maximum(np.bincount(ex_y[train_idx], minlength=6), 1), dtype=torch.float32, device=device)
    ok_weights = torch.tensor(1 / np.maximum(np.bincount(ok_y[train_idx], minlength=2), 1), dtype=torch.float32, device=device)
    loss_ex = nn.CrossEntropyLoss(weight=ex_weights / ex_weights.mean())
    loss_ok = nn.CrossEntropyLoss(weight=ok_weights / ok_weights.mean())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0005)
    best_val = -1
    OUT.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        for bx, bex, bok in loader:
            bx, bex, bok = bx.to(device), bex.to(device), bok.to(device)
            optimizer.zero_grad()
            ex_logits, ok_logits = model(bx)
            loss = loss_ex(ex_logits, bex) + loss_ok(ok_logits, bok)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        val = metrics(model, x[val_idx], ex_y[val_idx], ok_y[val_idx], device)
        score = (val["exercise_accuracy"] + val["correctness_accuracy"]) / 2
        if score > best_val:
            best_val = score
            torch.save(model.cpu().state_dict(), OUT / "rehab_lstm.pt")
            model.to(device)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"epoch {epoch + 1:03d}/{args.epochs}: val={val}", flush=True)

    model.load_state_dict(torch.load(OUT / "rehab_lstm.pt", map_location=device, weights_only=True))
    report = {
        "dataset": "REHAB24-6",
        "dataset_doi": "10.5281/zenodo.13305826",
        "task": "exercise recognition plus repetition-level binary correctness classification",
        "exercises": EXERCISES,
        "sequence_frames": SEQ_LEN,
        "features_per_frame": FEATURES,
        "usable_samples": int(len(x)),
        "missing_recordings": int(missing),
        "class_counts": {"correct": int((ok_y == 1).sum()), "incorrect": int((ok_y == 0).sum())},
        "participants": {"train": sorted(train_people), "validation": sorted(val_people), "test": sorted(test_people)},
        "validation": metrics(model, x[val_idx], ex_y[val_idx], ok_y[val_idx], device),
        "test": metrics(model, x[test_idx], ex_y[test_idx], ok_y[test_idx], device),
        "limitations": "Small dataset (10 participants, six exercises); this is a research demo model, not clinical guidance.",
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    dummy = torch.zeros(1, SEQ_LEN, FEATURES, device=device)
    model.eval()
    torch.onnx.export(model, dummy, OUT / "rehab_lstm.onnx", input_names=["pose_sequence"],
                      output_names=["exercise_logits", "correctness_logits"],
                      dynamic_axes={"pose_sequence": {0: "batch"}, "exercise_logits": {0: "batch"}, "correctness_logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
