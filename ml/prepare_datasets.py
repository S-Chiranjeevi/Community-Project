"""Prepare and cache unified 3D canonical skeletons across REHAB24-6, IntelliRehabDS, UI-PRMD, and MM-Fit.

All four datasets are mapped into a common 16-joint 3D anatomical skeleton
aligned with MediaPipe Pose worldLandmarks (converted via [x, -y, -z]):
  +X = Person's anatomical left
  +Y = Up (against gravity)
  +Z = Forward (facing direction / toward camera)

Joint order (16 joints):
  0: pelvis      1: spine_mid    2: neck (shoulder center)   3: head
  4: l_shoulder  5: l_elbow      6: l_wrist
  7: r_shoulder  8: r_elbow      9: r_wrist
 10: l_hip      11: l_knee      12: l_ankle
 13: r_hip      14: r_knee      15: r_ankle
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / ".training-data"
SEQ_LEN = 60

EXERCISES = [
    "squat",                  # 0: REHAB Ex6 + UI m01 + MM-Fit squats
    "forward_lunge",          # 1: REHAB Ex5 + UI m03 + MM-Fit lunges
    "side_lunge",             # 2: UI m04
    "push_up",                # 3: REHAB Ex3 (table) + MM-Fit pushups (floor)
    "shoulder_abduction",     # 4: REHAB Ex1 + IRDS G4,G5 + UI m07 + MM-Fit lateral_shoulder_raises
    "shoulder_flexion",       # 5: IRDS G2,G3 (unilateral front arm raise)
    "bilateral_front_raise",  # 6: IRDS G6 (both-arm front raise)
    "shoulder_scaption",      # 7: UI m10
    "elbow_flexion",          # 8: IRDS G0,G1 + MM-Fit bicep_curls (unilateral + bilateral)
    "arm_vw",                 # 9: REHAB Ex2
    "shoulder_extension",     # 10: UI m08
    "shoulder_rotation",      # 11: UI m09
    "shoulder_press",         # 12: MM-Fit dumbbell_shoulder_press
    "tricep_extensions",      # 13: MM-Fit tricep_extensions
    "dumbbell_rows",          # 14: MM-Fit dumbbell_rows
    "situps",                 # 15: MM-Fit situps
    "jumping_jacks",          # 16: MM-Fit jumping_jacks
    "leg_abduction",          # 17: REHAB Ex4
    "side_tap",               # 18: IRDS G7,G8
    "high_knee_march",        # 19: UI m02 (hurdle step / march)
    "sit_to_stand",           # 20: UI m05
    "straight_leg_raise",     # 21: UI m06
    "resting_idle",           # 22: MM-Fit low-motion rest intervals
]
EX_TO_ID = {name: i for i, name in enumerate(EXERCISES)}

UI_MAP = {
    1: "squat",
    2: "high_knee_march",
    3: "forward_lunge",
    4: "side_lunge",
    5: "sit_to_stand",
    6: "straight_leg_raise",
    7: "shoulder_abduction",
    8: "shoulder_extension",
    9: "shoulder_rotation",
    10: "shoulder_scaption",
}

IRDS_MAP = {
    0: "elbow_flexion",
    1: "elbow_flexion",
    2: "shoulder_flexion",
    3: "shoulder_flexion",
    4: "shoulder_abduction",
    5: "shoulder_abduction",
    6: "bilateral_front_raise",
    7: "side_tap",
    8: "side_tap",
}

REHAB_MAP = {
    1: "shoulder_abduction",
    2: "arm_vw",
    3: "push_up",
    4: "leg_abduction",
    5: "forward_lunge",
    6: "squat",
}

MMFIT_MAP = {
    "squats": "squat",
    "lunges": "forward_lunge",
    "pushups": "push_up",
    "lateral_shoulder_raises": "shoulder_abduction",
    "bicep_curls": "elbow_flexion",
    "dumbbell_shoulder_press": "shoulder_press",
    "tricep_extensions": "tricep_extensions",
    "dumbbell_rows": "dumbbell_rows",
    "situps": "situps",
    "jumping_jacks": "jumping_jacks",
}

# Group MM-Fit workouts by official unseen/val/train subject splits + anthropometry
MMFIT_SUBJECT_COHORT = {
    "w00": "mmfit:g0", "w05": "mmfit:g0", "w12": "mmfit:g0",
    "w13": "mmfit:g1", "w20": "mmfit:g1", "w14": "mmfit:g1",
    "w15": "mmfit:g2", "w19": "mmfit:g2", "w01": "mmfit:g2", "w18": "mmfit:g2",
    "w02": "mmfit:g3", "w03": "mmfit:g3", "w06": "mmfit:g3", "w16": "mmfit:g3",
    "w04": "mmfit:g4", "w07": "mmfit:g4", "w08": "mmfit:g4", "w09": "mmfit:g4",
    "w10": "mmfit:g4", "w11": "mmfit:g4", "w17": "mmfit:g4",
}


def resample_sequence(seq: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    n = len(seq)
    pos = np.linspace(0, max(0, n - 1), seq_len)
    lo = pos.astype(np.int64)
    hi = np.minimum(lo + 1, n - 1)
    alpha = (pos - lo)[:, None, None]
    return (seq[lo] * (1.0 - alpha) + seq[hi] * alpha).astype(np.float32)


def is_valid_clip(canon: np.ndarray) -> bool:
    if canon.ndim != 3 or canon.shape[1:] != (16, 3) or len(canon) < 4:
        return False
    if not np.all(np.isfinite(canon)):
        return False
    torso = np.linalg.norm(canon[:, 2] - canon[:, 0], axis=-1)
    return float(np.median(torso)) > 1e-4


def load_ui_prmd_vicon(data_dir: Path):
    seqs, ex_ids, ok_y, sources, subjects, positions, raw_frames = [], [], [], [], [], [], []
    archives = [
        (data_dir / "UI_PRMD_Segmented.zip", 1, "Segmented Movements"),
        (data_dir / "UI_PRMD_Incorrect_Segmented.zip", 0, "Incorrect Segmented Movements"),
    ]
    pat = re.compile(r"^m(\d+)_s(\d+)_e\d+_positions")
    for zpath, ok, prefix in archives:
        with zipfile.ZipFile(zpath) as z:
            for name in sorted(z.namelist()):
                if not name.startswith(f"{prefix}/Vicon/Positions/") or not name.endswith(".txt"):
                    continue
                m = pat.match(Path(name).name)
                if not m:
                    continue
                mov, sub = int(m.group(1)), int(m.group(2))
                if mov not in UI_MAP:
                    continue
                txt = z.read(name).decode("utf-8", errors="ignore").strip().replace("\n", ",")
                raw = np.fromstring(txt, sep=",")
                if raw.size % 117 != 0 or raw.size // 117 < 4:
                    continue
                arr = raw.reshape(-1, 39, 3).astype(np.float32) / 1000.0  # mm -> meters
                # Vicon axes: (+X=Fwd, +Y=Left, +Z=Up) -> (+X=Left, +Y=Up, +Z=Fwd)
                p = np.stack([arr[:, :, 1], arr[:, :, 2], arr[:, :, 0]], axis=-1)
                pelvis = 0.25 * (p[:, 23] + p[:, 24] + p[:, 25] + p[:, 26])
                neck = 0.5 * (p[:, 4] + p[:, 6])
                spine = 0.5 * (pelvis + neck)
                head = 0.25 * (p[:, 0] + p[:, 1] + p[:, 2] + p[:, 3])
                l_sh, l_el, l_wr = p[:, 9], p[:, 11], 0.5 * (p[:, 13] + p[:, 14])
                r_sh, r_el, r_wr = p[:, 16], p[:, 18], 0.5 * (p[:, 20] + p[:, 21])
                l_hp, l_kn, l_an = 0.65 * p[:, 23] + 0.35 * p[:, 25], p[:, 28], p[:, 30]
                r_hp, r_kn, r_an = 0.65 * p[:, 24] + 0.35 * p[:, 26], p[:, 34], p[:, 36]
                canon = np.stack([
                    pelvis, spine, neck, head,
                    l_sh, l_el, l_wr, r_sh, r_el, r_wr,
                    l_hp, l_kn, l_an, r_hp, r_kn, r_an,
                ], axis=1)
                if not is_valid_clip(canon):
                    continue
                seqs.append(resample_sequence(canon))
                ex_ids.append(EX_TO_ID[UI_MAP[mov]])
                ok_y.append(ok)
                sources.append("UI-PRMD")
                subjects.append(f"ui:{sub:02d}")
                positions.append("stand")
                raw_frames.append(len(arr))
    return seqs, ex_ids, ok_y, sources, subjects, positions, raw_frames


def load_irds_3d(data_dir: Path):
    seqs, ex_ids, ok_y, sources, subjects, positions, raw_frames = [], [], [], [], [], [], []
    pat = re.compile(r"^(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_([^.]*)\.txt$")
    with zipfile.ZipFile(data_dir / "IRDS_SkeletonData.zip") as z:
        for name in sorted(z.namelist()):
            if "/Simplified/" not in name or not name.endswith(".txt"):
                continue
            m = pat.match(Path(name).name)
            if not m:
                continue
            person, _date, gesture, _rep, corr, pos = m.groups()
            gesture, corr = int(gesture), int(corr)
            if gesture not in IRDS_MAP or corr not in (1, 2):
                continue
            txt = z.read(name).decode("utf-8", errors="ignore").strip().replace("\n", ",")
            try:
                raw = np.fromstring(txt, sep=",")
            except ValueError:
                continue
            if raw.size % 75 != 0 or raw.size // 75 < 4:
                continue
            arr = raw.reshape(-1, 25, 3).astype(np.float32)
            # Kinect Simplified: +X=PersonLeft (I8..11 side), +Y=Up, -Z=Forward toward camera
            arr[:, :, 2] *= -1.0
            pelvis = 0.5 * (arr[:, 16] + arr[:, 12])
            neck = 0.5 * (arr[:, 8] + arr[:, 4])
            spine = 0.5 * (pelvis + neck)
            head = arr[:, 3]
            canon = np.stack([
                pelvis, spine, neck, head,
                arr[:, 8], arr[:, 9], arr[:, 10], arr[:, 4], arr[:, 5], arr[:, 6],
                arr[:, 16], arr[:, 17], arr[:, 18], arr[:, 12], arr[:, 13], arr[:, 14],
            ], axis=1)
            if not is_valid_clip(canon):
                continue
            seqs.append(resample_sequence(canon))
            ex_ids.append(EX_TO_ID[IRDS_MAP[gesture]])
            ok_y.append(1 if corr == 1 else 0)
            sources.append("IRDS")
            subjects.append(f"irds:{person}")
            positions.append(pos.lower())
            raw_frames.append(len(arr))
    return seqs, ex_ids, ok_y, sources, subjects, positions, raw_frames


def load_rehab24_3d(data_dir: Path):
    seqs, ex_ids, ok_y, sources, subjects, positions, raw_frames = [], [], [], [], [], [], []
    rows = list(csv.DictReader((data_dir / "Segmentation.csv").open(encoding="utf-8-sig"), delimiter=";"))
    vid_cache: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(data_dir / "3d_joints.zip") as z:
        names = set(z.namelist())
        for r in rows:
            if r["mocap_erroneous"] == "1":
                continue
            eid = int(r["exercise_id"])
            if eid not in REHAB_MAP:
                continue
            key = f"Ex{eid}/{r['video_id']}-30fps.npy"
            if key not in names:
                continue
            if key not in vid_cache:
                vid_cache[key] = np.load(io.BytesIO(z.read(key)), allow_pickle=False)
            frames = vid_cache[key]
            start, end = int(r["first_frame"]), int(r["last_frame"])
            clip = frames[max(0, start):min(len(frames), end + 1), :, :3].astype(np.float32)
            if len(clip) < 4:
                continue
            # REHAB24-6 3D joints (meters):
            # 0:Hips, 4:Head, 7:LeftArm(Sh), 8:LeftForeArm(El), 9:LeftHand(Wr)
            # 12:RightArm(Sh), 13:RightForeArm(El), 14:RightHand(Wr)
            # 16:LeftUpLeg(Hip), 17:LeftLeg(Knee), 18:LeftFoot(Ankle)
            # 21:RightUpLeg(Hip), 22:RightLeg(Knee), 23:RightFoot(Ankle)
            pelvis = 0.5 * (clip[:, 16] + clip[:, 21])
            neck = 0.5 * (clip[:, 7] + clip[:, 12])
            spine = 0.5 * (pelvis + neck)
            head = clip[:, 4]
            canon = np.stack([
                pelvis, spine, neck, head,
                clip[:, 7], clip[:, 8], clip[:, 9],
                clip[:, 12], clip[:, 13], clip[:, 14],
                clip[:, 16], clip[:, 17], clip[:, 18],
                clip[:, 21], clip[:, 22], clip[:, 23],
            ], axis=1)
            if not is_valid_clip(canon):
                continue
            seqs.append(resample_sequence(canon))
            ex_ids.append(EX_TO_ID[REHAB_MAP[eid]])
            ok_y.append(int(r["correctness"]))
            sources.append("REHAB24-6")
            subjects.append(f"rehab:{int(r['person_id']):02d}")
            positions.append("stand" if eid != 3 else "table")
            raw_frames.append(len(clip))
    return seqs, ex_ids, ok_y, sources, subjects, positions, raw_frames


def _ang3_vec(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1, axis=-1, keepdims=True) + 1e-6
    n2 = np.linalg.norm(v2, axis=-1, keepdims=True) + 1e-6
    return np.degrees(np.arccos(np.clip(np.sum((v1 / n1) * (v2 / n2), axis=-1), -1.0, 1.0)))


def _mmfit_rep_signal(canon: np.ndarray, act: str) -> np.ndarray:
    if act == "squats":
        s = -canon[:, 0, 1]
    elif act == "lunges":
        s = np.linalg.norm(canon[:, 12] - canon[:, 15], axis=-1) - 0.5 * canon[:, 0, 1]
    elif act == "pushups":
        s = -0.5 * (canon[:, 2, 1] + canon[:, 0, 1])
    elif act in ("dumbbell_shoulder_press", "lateral_shoulder_raises", "jumping_jacks"):
        s = 0.5 * (canon[:, 6, 1] + canon[:, 9, 1]) - canon[:, 2, 1]
    elif act == "bicep_curls":
        s = 180.0 - 0.5 * (_ang3_vec(canon[:, 4], canon[:, 5], canon[:, 6]) + _ang3_vec(canon[:, 7], canon[:, 8], canon[:, 9]))
    elif act == "tricep_extensions":
        s = -(0.5 * (canon[:, 6, 1] + canon[:, 9, 1]) - canon[:, 2, 1])
    elif act == "dumbbell_rows":
        s = 0.5 * (canon[:, 5, 1] + canon[:, 8, 1]) - canon[:, 0, 1]
    elif act == "situps":
        s = canon[:, 2, 1] - canon[:, 0, 1]
    else:
        s = canon[:, 2, 1]
    if len(s) >= 7:
        k = np.ones(5, dtype=np.float32) / 5.0
        s = np.convolve(np.pad(s, 2, mode="edge"), k, mode="valid")
    return s


def _slice_mmfit_reps(canon: np.ndarray, expected_reps: int, act: str) -> list[np.ndarray]:
    t_len = len(canon)
    if expected_reps <= 1 or t_len < 12:
        return [canon] if t_len >= 8 else []
    sig = _mmfit_rep_signal(canon, act)
    rng = float(np.ptp(sig))
    if rng < 1e-4:
        return []
    sn = (sig - sig.min()) / rng
    min_dist = max(8, int(0.55 * (t_len / expected_reps)))
    cand = [i for i in range(1, t_len - 1) if sn[i] <= sn[i - 1] and sn[i] <= sn[i + 1] and sn[i] < 0.65]
    valleys = []
    for idx in sorted(cand, key=lambda i: sn[i]):
        if all(abs(idx - v) >= min_dist for v in valleys):
            valleys.append(idx)
    bounds = sorted(valleys)
    if not bounds or bounds[0] > min_dist * 0.65:
        bounds = [0] + bounds
    if bounds[-1] < t_len - 1 - min_dist * 0.65:
        bounds = bounds + [t_len - 1]

    det = len(bounds) - 1
    if abs(det - expected_reps) <= 2 and det >= 2:
        clips = [canon[bounds[k]:bounds[k + 1] + 1] for k in range(det)]
    else:
        edges = np.linspace(0, t_len, expected_reps + 1, dtype=int)
        clips = [canon[edges[k]:edges[k + 1]] for k in range(expected_reps)]
    return [c for c in clips if len(c) >= 8]


def _h36m_to_canon(pts_mm: np.ndarray) -> np.ndarray:
    # MM-Fit Human3.6M coordinates (X, Y, Z) -> (+X=Left, +Y=Up, +Z=Forward) in meters
    p = np.stack([pts_mm[:, :, 0], pts_mm[:, :, 2], -pts_mm[:, :, 1]], axis=-1).astype(np.float32) / 1000.0
    pelvis = 0.5 * (p[:, 4] + p[:, 1])
    neck = 0.5 * (p[:, 11] + p[:, 14])
    spine = p[:, 7]
    head = 0.5 * (p[:, 9] + p[:, 10])
    return np.stack([
        pelvis, spine, neck, head,
        p[:, 11], p[:, 12], p[:, 13],
        p[:, 14], p[:, 15], p[:, 16],
        p[:, 4], p[:, 5], p[:, 6],
        p[:, 1], p[:, 2], p[:, 3],
    ], axis=1)


def load_mmfit_3d(data_dir: Path):
    seqs, ex_ids, ok_y, sources, subjects, positions, raw_frames = [], [], [], [], [], [], []
    mm_dir = data_dir / "mm-fit"
    if not mm_dir.exists():
        return seqs, ex_ids, ok_y, sources, subjects, positions, raw_frames

    for wdir in sorted(mm_dir.glob("w*")):
        wid = wdir.name
        p3_path = wdir / f"{wid}_pose_3d.npy"
        lbl_path = wdir / f"{wid}_labels.csv"
        if not p3_path.exists() or not lbl_path.exists():
            continue
        p3 = np.load(p3_path)
        fids = p3[0, :, 0]
        pts_raw = p3[:, :, 1:].transpose(1, 2, 0)
        sub = MMFIT_SUBJECT_COHORT.get(wid, f"mmfit:{wid}")

        rows = []
        with lbl_path.open(encoding="utf-8", newline="") as f:
            for line in csv.reader(f):
                if not line:
                    continue
                rows.append((int(line[0]), int(line[1]), int(line[2]), line[3].strip()))

        for s, e, reps, act in rows:
            if act not in MMFIT_MAP:
                continue
            seg = pts_raw[(fids >= s) & (fids <= e)]
            if len(seg) < 8:
                continue
            canon_bout = _h36m_to_canon(seg)
            ex_name = MMFIT_MAP[act]
            eid = EX_TO_ID[ex_name]
            pos = "floor" if act in ("pushups", "situps") else "stand"
            for clip in _slice_mmfit_reps(canon_bout, reps, act):
                if not is_valid_clip(clip):
                    continue
                seqs.append(resample_sequence(clip))
                ex_ids.append(eid)
                ok_y.append(1)
                sources.append("MM-Fit")
                subjects.append(sub)
                positions.append(pos)
                raw_frames.append(len(clip))

        # Extract low-motion stationary resting_idle windows between exercise bouts
        prev_e = int(fids[0]) + 45
        idle_taken = 0
        for s, e, _, _ in sorted(rows):
            if s - prev_e >= 120 and idle_taken < 32:
                gap = pts_raw[(fids >= prev_e) & (fids <= s - 45)]
                if len(gap) >= 60:
                    gap_c = _h36m_to_canon(gap)
                    for start in range(0, len(gap_c) - 60, 90):
                        win = gap_c[start:start + 60]
                        if not is_valid_clip(win):
                            continue
                        torso = float(np.median(np.linalg.norm(win[:, 2] - win[:, 0], axis=-1)))
                        rel = (win - win[:, 0:1]) / max(torso, 1e-4)
                        motion = float(np.mean(np.std(rel[:, [0, 6, 9, 12, 15]], axis=0)))
                        if motion < 0.09:
                            seqs.append(win.astype(np.float32))
                            ex_ids.append(EX_TO_ID["resting_idle"])
                            ok_y.append(1)
                            sources.append("MM-Fit")
                            subjects.append(sub)
                            positions.append("stand")
                            raw_frames.append(60)
                            idle_taken += 1
                            if idle_taken >= 32:
                                break
            prev_e = max(prev_e, e + 45)
    return seqs, ex_ids, ok_y, sources, subjects, positions, raw_frames


def build_cache(data_dir: Path, out_path: Path):
    t0 = time.time()
    all_parts = [load_ui_prmd_vicon(data_dir), load_irds_3d(data_dir), load_rehab24_3d(data_dir), load_mmfit_3d(data_dir)]
    seqs = np.stack(sum((p[0] for p in all_parts), [])).astype(np.float32)
    ex_ids = np.asarray(sum((p[1] for p in all_parts), []), dtype=np.int64)
    ok_y = np.asarray(sum((p[2] for p in all_parts), []), dtype=np.int64)
    sources = np.asarray(sum((p[3] for p in all_parts), []))
    subjects = np.asarray(sum((p[4] for p in all_parts), []))
    positions = np.asarray(sum((p[5] for p in all_parts), []))
    raw_frames = np.asarray(sum((p[6] for p in all_parts), []), dtype=np.int32)
    has_ok_label = np.asarray([0 if s == "MM-Fit" else 1 for s in sources], dtype=np.int64)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        seqs=seqs,
        ex_ids=ex_ids,
        ok_y=ok_y,
        has_ok_label=has_ok_label,
        sources=sources,
        subjects=subjects,
        positions=positions,
        raw_frames=raw_frames,
        exercises=np.asarray(EXERCISES),
    )
    print(f"Saved {len(seqs)} 3D clips to {out_path} in {time.time() - t0:.1f}s")
    for eid, name in enumerate(EXERCISES):
        m = ex_ids == eid
        print(f"  {eid:2d} {name:22s}: n={m.sum():4d} ok={(ok_y[m]==1).sum():4d} inc={(ok_y[m]==0).sum():4d} src={dict(Counter(sources[m].tolist()))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_DATA / "cache_canon_3d.npz")
    args = parser.parse_args()
    build_cache(args.data_dir, args.out)
