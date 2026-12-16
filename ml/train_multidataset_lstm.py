"""Train/evaluate an experimental LSTM across three rehab pose datasets.

Data sources (download yourself; licenses differ):
  REHAB24-6: .training-data/2d_joints.zip + Segmentation.csv
  IRDS:      .training-data/IRDS_SkeletonData.zip
  UI-PRMD:   .training-data/UI_PRMD_Segmented.zip + UI_PRMD_Incorrect_Segmented.zip

Both inputs are mapped to 25 common Kinect-style joints and normalized per clip.
This is still a research benchmark, not a clinical feedback system.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / ".training-data"
OUT = ROOT / "ml" / "artifacts"
SEQ_LEN = 60
JOINTS = 25
FEATURES = JOINTS * 2

REHAB_EXERCISES = ["arm_abduction", "arm_vw", "table_push_up", "leg_abduction", "leg_lunge", "squat"]
IRDS_EXERCISES = ["elbow_flexion_left", "elbow_flexion_right", "shoulder_flexion_left", "shoulder_flexion_right",
                  "shoulder_abduction_left", "shoulder_abduction_right", "shoulder_forward_elevation",
                  "side_tap_left", "side_tap_right"]
UI_EXERCISES = ["deep_squat", "hurdle_step", "inline_lunge", "side_lunge", "sit_to_stand",
                "straight_leg_raise", "shoulder_abduction", "shoulder_extension", "shoulder_internal_external_rotation", "shoulder_scaption"]
EXERCISES = ([f"REHAB24-6:{name}" for name in REHAB_EXERCISES]
             + [f"IRDS:{name}" for name in IRDS_EXERCISES]
             + [f"UI-PRMD:{name}" for name in UI_EXERCISES])

# REHAB24-6's 26-joint skeleton mapped to the 25-joint order published by IRDS.
REHAB_TO_COMMON = [0, 1, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 18,
                   21, 22, 23, 23, 2, 10, 10, 15, 15]
UI_TO_COMMON = [0, 1, 3, 4, 7, 8, 9, 9, 11, 12, 13, 13, 14, 15, 16, 16, 18, 19, 20, 20, 2, 9, 9, 13, 13]
UI_PARENTS = [-1, 0, 1, 2, 3, 4, 2, 6, 7, 8, 2, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20]


class MultiDomainLSTM(nn.Module):
    """Shared pose encoder with source-specific correctness heads."""
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(FEATURES, 64, num_layers=2, batch_first=True, dropout=0.25)
        self.shared = nn.Sequential(nn.Linear(64, 48), nn.ReLU(), nn.Dropout(0.25))
        self.exercise = nn.Linear(48, len(EXERCISES))
        self.correctness_heads = nn.ModuleList([nn.Linear(48, 2) for _ in range(3)])

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        shared = self.shared(hidden[-1])
        return self.exercise(shared), *[head(shared) for head in self.correctness_heads]


def normalize_pose(sequence: np.ndarray, y_axis_up: bool) -> np.ndarray:
    seq = np.asarray(sequence, dtype=np.float32)[:, :JOINTS, :2].copy()
    if y_axis_up:
        seq[:, :, 1] *= -1
    center = seq[:, 1:2, :]
    torso = np.linalg.norm(seq[:, 2, :] - seq[:, 0, :], axis=1)
    good = torso[np.isfinite(torso) & (torso > 1e-5)]
    scale = float(np.median(good)) if len(good) else 1.0
    seq = (seq - center) / scale
    seq[~np.isfinite(seq)] = 0
    pos = np.linspace(0, max(0, len(seq) - 1), SEQ_LEN)
    lo = pos.astype(np.int64); hi = np.minimum(lo + 1, len(seq) - 1)
    alpha = (pos - lo)[:, None, None]
    return ((seq[lo] * (1 - alpha) + seq[hi] * alpha).reshape(SEQ_LEN, FEATURES)).astype(np.float32)


def load_rehab24(data_dir: Path):
    rows = list(csv.DictReader((data_dir / "Segmentation.csv").open(encoding="utf-8-sig"), delimiter=";"))
    xs, ex, ok, people, sources = [], [], [], [], []
    with zipfile.ZipFile(data_dir / "2d_joints.zip") as archive:
        names = set(archive.namelist())
        for row in rows:
            eid = int(row["exercise_id"])
            if not 1 <= eid <= len(REHAB_EXERCISES) or row["mocap_erroneous"] == "1":
                continue
            key = f"Ex{eid}/{row['video_id']}-c17-30fps.npy"
            if key not in names:
                continue
            frames = np.load(io.BytesIO(archive.read(key)), allow_pickle=False)
            start, end = int(row["first_frame"]), int(row["last_frame"])
            clip = frames[max(0, start):min(len(frames), end + 1)]
            if len(clip) < 4:
                continue
            common = clip[:, REHAB_TO_COMMON, :2].copy()
            xs.append(normalize_pose(common, y_axis_up=False))
            ex.append(eid - 1)
            ok.append(int(row["correctness"]))
            people.append(f"rehab24:{row['person_id']}")
            sources.append("REHAB24-6")
    return xs, ex, ok, people, sources


def load_irds(data_dir: Path):
    xs, ex, ok, people, sources = [], [], [], [], []
    name_pattern = re.compile(r"^(\d+)_\d+_(\d+)_(\d+)_(\d+)_([^.]*)\.txt$")
    with zipfile.ZipFile(data_dir / "IRDS_SkeletonData.zip") as archive:
        for name in archive.namelist():
            if "/Simplified/" not in name or not name.endswith(".txt"):
                continue
            match = name_pattern.match(Path(name).name)
            if not match:
                continue
            person, gesture, _, correctness, _position = match.groups()
            gesture = int(gesture); correctness = int(correctness)
            if not 0 <= gesture < len(IRDS_EXERCISES) or correctness not in (1, 2):
                continue
            try:
                raw = np.loadtxt(io.BytesIO(archive.read(name)), delimiter=",")
            except (ValueError, OSError):
                continue
            if raw.ndim == 1:
                raw = raw[None, :]
            if raw.shape[1] != 75 or len(raw) < 4:
                continue
            joints3d = raw.reshape(-1, JOINTS, 3)
            xs.append(normalize_pose(joints3d, y_axis_up=True))
            ex.append(len(REHAB_EXERCISES) + gesture)
            # IRDS uses 1=correct, 2=incorrect; model target uses 1=correct.
            ok.append(1 if correctness == 1 else 0)
            people.append(f"irds:{person}")
            sources.append("IntelliRehabDS")
    return xs, ex, ok, people, sources


def load_ui_prmd(data_dir: Path):
    """Reconstruct UI-PRMD global joint coordinates from parent-relative pose+rotation."""
    xs, ex, ok, people, sources = [], [], [], [], []
    pattern = re.compile(r"^m(\d+)_s(\d+)_e\d+_positions(_inc)?\.txt$")
    archives = [(data_dir / "UI_PRMD_Segmented.zip", 1),
                (data_dir / "UI_PRMD_Incorrect_Segmented.zip", 0)]
    for archive_path, is_correct in archives:
        root = ("Segmented Movements/Kinect/Positions/" if is_correct
                else "Incorrect Segmented Movements/Kinect/Positions/")
        angle_root = ("Segmented Movements/Kinect/Angles/" if is_correct
                      else "Incorrect Segmented Movements/Kinect/Angles/")
        with zipfile.ZipFile(archive_path) as archive:
            for name in archive.namelist():
                if not name.startswith(root) or not name.endswith(".txt"):
                    continue
                match = pattern.match(Path(name).name)
                if not match:
                    continue
                movement, subject, incorrect_suffix = match.groups()
                if (incorrect_suffix is not None) == bool(is_correct):
                    continue
                movement, subject = int(movement), int(subject)
                if not 1 <= movement <= len(UI_EXERCISES):
                    continue
                raw = np.loadtxt(io.BytesIO(archive.read(name)), delimiter=",")
                if raw.ndim == 1:
                    raw = raw[None, :]
                if raw.shape[1] != 66 or len(raw) < 4:
                    continue
                relative = raw.reshape(-1, 22, 3).astype(np.float32)
                angle_name = name.replace(root, angle_root).replace("_positions", "_angles")
                angles = np.loadtxt(io.BytesIO(archive.read(angle_name)), delimiter=",")
                if angles.ndim == 1:
                    angles = angles[None, :]
                if angles.shape != raw.shape:
                    continue
                angles = angles.reshape(-1, 22, 3)
                local_rot = [Rotation.from_euler("YXZ", angles[:, joint], degrees=True) for joint in range(22)]
                absolute = np.zeros_like(relative)
                global_rot = [None] * 22
                for joint, parent in enumerate(UI_PARENTS):
                    if parent < 0:
                        absolute[:, joint] = relative[:, joint]
                        global_rot[joint] = local_rot[joint]
                    else:
                        absolute[:, joint] = absolute[:, parent] + global_rot[parent].apply(relative[:, joint])
                        global_rot[joint] = global_rot[parent] * local_rot[joint]
                canonical = absolute[:, UI_TO_COMMON, :2]
                xs.append(normalize_pose(canonical, y_axis_up=True))
                ex.append(len(REHAB_EXERCISES) + len(IRDS_EXERCISES) + movement - 1)
                ok.append(is_correct)
                people.append(f"uiprmd:{subject}")
                sources.append("UI-PRMD")
    return xs, ex, ok, people, sources


def balanced_accuracy(pred, truth):
    return float(np.mean([np.mean(pred[truth == c] == c) for c in (0, 1) if np.any(truth == c)]))


def metrics(model, x, ex_y, ok_y, source_y, device):
    model.eval()
    with torch.no_grad():
        outputs = model(torch.as_tensor(x, dtype=torch.float32, device=device))
        ex_logits, source_logits = outputs[0], outputs[1:]
        ex_pred = ex_logits.argmax(1).cpu().numpy()
        source_to_head = {"REHAB24-6": 0, "IntelliRehabDS": 1, "UI-PRMD": 2}
        head_predictions = [logits.argmax(1).cpu().numpy() for logits in source_logits]
        ok_pred = np.asarray([head_predictions[source_to_head[source]][i] for i, source in enumerate(source_y)])
    result = {"exercise_accuracy": float((ex_pred == ex_y).mean()),
              "correctness_accuracy": float((ok_pred == ok_y).mean()),
              "correctness_balanced_accuracy": balanced_accuracy(ok_pred, ok_y),
              "per_source": {}}
    for source in sorted(set(source_y.tolist())):
        idx = source_y == source
        result["per_source"][source] = {
            "n": int(idx.sum()),
            "exercise_accuracy": float((ex_pred[idx] == ex_y[idx]).mean()),
            "correctness_accuracy": float((ok_pred[idx] == ok_y[idx]).mean()),
            "correctness_balanced_accuracy": balanced_accuracy(ok_pred[idx], ok_y[idx]),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=29)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    combined = [load_rehab24(args.data_dir), load_irds(args.data_dir), load_ui_prmd(args.data_dir)]
    xs = sum((d[0] for d in combined), [])
    ex_y = np.asarray(sum((d[1] for d in combined), []), dtype=np.int64)
    ok_y = np.asarray(sum((d[2] for d in combined), []), dtype=np.int64)
    people = np.asarray(sum((d[3] for d in combined), []))
    source_y = np.asarray(sum((d[4] for d in combined), []))
    x = np.stack(xs).astype(np.float32)

    # Split participant identities within each source; no frames/reps from a
    # person are shared between train, validation, and test.
    rng = random.Random(args.seed)
    split = np.full(len(x), "train", dtype=object)
    for source in sorted(set(source_y.tolist())):
        unique = sorted(set(p for p, s in zip(people, source_y) if s == source))
        rng.shuffle(unique)
        nt = max(1, round(len(unique) * 0.2)); nv = max(1, round(len(unique) * 0.2))
        test_people, val_people = set(unique[:nt]), set(unique[nt:nt + nv])
        for i, (p, s) in enumerate(zip(people, source_y)):
            if s != source: continue
            if p in test_people: split[i] = "test"
            elif p in val_people: split[i] = "validation"
    tr, va, te = (np.flatnonzero(split == part) for part in ("train", "validation", "test"))
    if len(tr) < 20 or len(va) < 10 or len(te) < 10:
        raise RuntimeError(f"Too few usable examples: train={len(tr)}, val={len(va)}, test={len(te)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiDomainLSTM().to(device)
    source_to_head = {"REHAB24-6": 0, "IntelliRehabDS": 1, "UI-PRMD": 2}
    source_ids = np.asarray([source_to_head[source] for source in source_y], dtype=np.int64)
    train_data = TensorDataset(torch.from_numpy(x[tr]), torch.from_numpy(ex_y[tr]), torch.from_numpy(ok_y[tr]), torch.from_numpy(source_ids[tr]))
    source_counts = Counter(source_y[tr].tolist())
    sample_weights = torch.tensor([1.0 / source_counts[s] for s in source_y[tr]], dtype=torch.double)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(tr), replacement=True)
    loader = DataLoader(train_data, batch_size=32, sampler=sampler)
    ex_counts = np.bincount(ex_y[tr], minlength=len(EXERCISES))
    ok_counts = np.bincount(ok_y[tr], minlength=2)
    loss_ex = nn.CrossEntropyLoss(weight=torch.tensor(1 / np.maximum(ex_counts, 1), dtype=torch.float32, device=device))
    loss_ok_by_source = {
        source_id: nn.CrossEntropyLoss(weight=torch.tensor(
            1 / np.maximum(np.bincount(ok_y[tr][source_ids[tr] == source_id], minlength=2), 1),
            dtype=torch.float32, device=device))
        for source_id in (0, 1, 2)
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)

    OUT.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    for epoch in range(args.epochs):
        model.train()
        for bx, bex, bok, bsource in loader:
            bx, bex, bok, bsource = bx.to(device), bex.to(device), bok.to(device), bsource.to(device)
            optimizer.zero_grad()
            outputs = model(bx)
            ex_logits, correctness_logits = outputs[0], outputs[1:]
            loss = loss_ex(ex_logits, bex)
            for source_id, logits in enumerate(correctness_logits):
                mask = bsource == source_id
                if mask.any():
                    loss = loss + loss_ok_by_source[source_id](logits[mask], bok[mask])
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        val = metrics(model, x[va], ex_y[va], ok_y[va], source_y[va], device)
        score = float(np.mean([
            0.5 * (source_metrics["exercise_accuracy"] + source_metrics["correctness_balanced_accuracy"])
            for source_metrics in val["per_source"].values()
        ]))
        if score > best_score:
            best_score = score
            torch.save(model.cpu().state_dict(), OUT / "multidataset_lstm.pt")
            model.to(device)
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"epoch {epoch + 1:03d}/{args.epochs}: {val}", flush=True)

    model.load_state_dict(torch.load(OUT / "multidataset_lstm.pt", map_location=device, weights_only=True))
    report = {
        "task": "exercise recognition and repetition correctness classification",
        "datasets": ["REHAB24-6", "IntelliRehabDS", "UI-PRMD"],
        "exercises": EXERCISES,
        "usable_samples": int(len(x)),
        "correctness_counts": {"incorrect": int((ok_y == 0).sum()), "correct": int((ok_y == 1).sum())},
        "split_counts": {part: int((split == part).sum()) for part in ("train", "validation", "test")},
        "validation": metrics(model, x[va], ex_y[va], ok_y[va], source_y[va], device),
        "test": metrics(model, x[te], ex_y[te], ok_y[te], source_y[te], device),
        "split_policy": "subject-disjoint within each dataset; 60/20/20 per source",
        "limitations": "25 dataset-specific exercise labels across three datasets; different sensors and label definitions; not validated for every exercise or for this website's camera pipeline.",
    }
    (OUT / "multidataset_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    model.eval()
    torch.onnx.export(model, torch.zeros(1, SEQ_LEN, FEATURES, device=device), OUT / "multidataset_lstm.onnx",
                      input_names=["pose_sequence"], output_names=["exercise_logits", "rehab_correctness_logits", "irds_correctness_logits", "uiprmd_correctness_logits"],
                      dynamic_axes={"pose_sequence": {0: "batch"}, "exercise_logits": {0: "batch"},
                                    "rehab_correctness_logits": {0: "batch"}, "irds_correctness_logits": {0: "batch"},
                                    "uiprmd_correctness_logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
