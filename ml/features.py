"""Canonical 3D pose feature extraction, augmentation, and biomechanical metrics.

All inputs follow the 16-joint (+X=Left, +Y=Up, +Z=Forward) convention:
  0:pelvis, 1:spine, 2:neck, 3:head,
  4:l_sh, 5:l_el, 6:l_wr, 7:r_sh, 8:r_el, 9:r_wr,
 10:l_hp, 11:l_kn, 12:l_an, 13:r_hp, 14:r_kn, 15:r_an
"""
from __future__ import annotations

import numpy as np

SWAP_PAIRS = [(4, 7), (5, 8), (6, 9), (10, 13), (11, 14), (12, 15)]
LEG_JOINTS = [10, 11, 12, 13, 14, 15]
UPPER_BODY_EXERCISES = {
    "shoulder_abduction",
    "shoulder_flexion",
    "bilateral_front_raise",
    "shoulder_scaption",
    "elbow_flexion",
    "arm_vw",
    "shoulder_extension",
    "shoulder_rotation",
    "shoulder_press",
    "tricep_extensions",
    "resting_idle",
}

FAULT_NAMES = [
    "shallow_rom",
    "excessive_trunk_lean",
    "elbow_error",
    "knee_error",
    "asymmetry",
    "tempo_instability",
]


def angle3d_seq(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1, axis=-1, keepdims=True) + 1e-6
    n2 = np.linalg.norm(v2, axis=-1, keepdims=True) + 1e-6
    cos = np.sum((v1 / n1) * (v2 / n2), axis=-1)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def align_and_normalize(raw_seqs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center at pelvis, scale by median torso length, and yaw-align facing +Z."""
    seq = np.asarray(raw_seqs, dtype=np.float32)
    N, T, _, _ = seq.shape
    torso = np.linalg.norm(seq[:, :, 2] - seq[:, :, 0], axis=-1)
    scale = np.maximum(np.median(torso, axis=1, keepdims=True), 1e-4)  # [N, 1]

    # Mean horizontal shoulder vector (L_sh - R_sh) in XZ
    sh_xz = np.mean(seq[:, :, 4, [0, 2]] - seq[:, :, 7, [0, 2]], axis=1)  # [N, 2]
    norms = np.linalg.norm(sh_xz, axis=-1)
    valid = norms > 1e-4
    ux = np.where(valid, sh_xz[:, 0] / np.maximum(norms, 1e-6), 1.0)
    uz = np.where(valid, sh_xz[:, 1] / np.maximum(norms, 1e-6), 0.0)

    rel = (seq - seq[:, :, 0:1, :]) / scale[:, :, None, None]
    rx = rel[:, :, :, 0] * ux[:, None, None] + rel[:, :, :, 2] * uz[:, None, None]
    ry = rel[:, :, :, 1]
    rz = -rel[:, :, :, 0] * uz[:, None, None] + rel[:, :, :, 2] * ux[:, None, None]
    aligned = np.stack([rx, ry, rz], axis=-1)

    pel_y0 = np.median(seq[:, :min(5, T), 0, 1], axis=1, keepdims=True)
    pel_dy = (seq[:, :, 0, 1] - pel_y0) / scale  # [N, T]
    return aligned.astype(np.float32), pel_dy.astype(np.float32)


def compute_sequence_features(raw_seqs: np.ndarray) -> np.ndarray:
    """Compute [N, T, 122] body-aligned pose, anatomical angle, and velocity features."""
    rel, pel_dy = align_and_normalize(raw_seqs)
    N, T, _, _ = rel.shape

    l_sh_el = angle3d_seq(rel[:, :, 0], rel[:, :, 4], rel[:, :, 5]) / 180.0
    r_sh_el = angle3d_seq(rel[:, :, 0], rel[:, :, 7], rel[:, :, 8]) / 180.0
    l_sh_wr = angle3d_seq(rel[:, :, 0], rel[:, :, 4], rel[:, :, 6]) / 180.0
    r_sh_wr = angle3d_seq(rel[:, :, 0], rel[:, :, 7], rel[:, :, 9]) / 180.0
    l_elb = angle3d_seq(rel[:, :, 4], rel[:, :, 5], rel[:, :, 6]) / 180.0
    r_elb = angle3d_seq(rel[:, :, 7], rel[:, :, 8], rel[:, :, 9]) / 180.0
    l_hip = angle3d_seq(rel[:, :, 2], rel[:, :, 10], rel[:, :, 11]) / 180.0
    r_hip = angle3d_seq(rel[:, :, 2], rel[:, :, 13], rel[:, :, 14]) / 180.0
    l_kne = angle3d_seq(rel[:, :, 10], rel[:, :, 11], rel[:, :, 12]) / 180.0
    r_kne = angle3d_seq(rel[:, :, 13], rel[:, :, 14], rel[:, :, 15]) / 180.0

    sp = rel[:, :, 2] - rel[:, :, 0]
    sp_n = sp / (np.linalg.norm(sp, axis=-1, keepdims=True) + 1e-6)
    torso_fwd = np.arctan2(sp_n[:, :, 2], sp_n[:, :, 1]) / np.pi
    torso_lat = np.arctan2(sp_n[:, :, 0], sp_n[:, :, 1]) / np.pi

    sh_vec = rel[:, :, 4] - rel[:, :, 7]
    sh_tilt = np.arctan2(sh_vec[:, :, 1], np.linalg.norm(sh_vec[:, :, [0, 2]], axis=-1) + 1e-6) / (np.pi / 2)
    hip_vec = rel[:, :, 10] - rel[:, :, 13]
    hip_tilt = np.arctan2(hip_vec[:, :, 1], np.linalg.norm(hip_vec[:, :, [0, 2]], axis=-1) + 1e-6) / (np.pi / 2)

    kn_w = np.linalg.norm(rel[:, :, 11, [0, 2]] - rel[:, :, 14, [0, 2]], axis=-1)
    an_w = np.linalg.norm(rel[:, :, 12, [0, 2]] - rel[:, :, 15, [0, 2]], axis=-1)
    valgus = kn_w - an_w

    angles = np.stack([
        l_sh_el, r_sh_el, l_sh_wr, r_sh_wr, l_elb, r_elb,
        l_hip, r_hip, l_kne, r_kne, torso_fwd, torso_lat,
        sh_tilt, hip_tilt, valgus,
    ], axis=-1)  # [N, T, 15]

    pos_flat = rel[:, :, 1:, :].reshape(N, T, -1)  # 15 * 3 = 45
    static = np.concatenate([pos_flat, pel_dy[:, :, None], angles], axis=-1)  # 61
    vel = np.zeros_like(static)
    vel[:, 1:, :] = static[:, 1:, :] - static[:, :-1, :]
    return np.concatenate([static, vel], axis=-1).astype(np.float32)  # 122


def compute_biomechanical_metrics(raw_seqs: np.ndarray) -> dict[str, np.ndarray]:
    """Compute interpretable per-clip biomechanical summary metrics for form analysis."""
    rel, pel_dy = align_and_normalize(raw_seqs)
    l_sh = angle3d_seq(rel[:, :, 0], rel[:, :, 4], rel[:, :, 6])
    r_sh = angle3d_seq(rel[:, :, 0], rel[:, :, 7], rel[:, :, 9])
    l_el = angle3d_seq(rel[:, :, 4], rel[:, :, 5], rel[:, :, 6])
    r_el = angle3d_seq(rel[:, :, 7], rel[:, :, 8], rel[:, :, 9])
    l_hp = angle3d_seq(rel[:, :, 2], rel[:, :, 10], rel[:, :, 11])
    r_hp = angle3d_seq(rel[:, :, 2], rel[:, :, 13], rel[:, :, 14])
    l_kn = angle3d_seq(rel[:, :, 10], rel[:, :, 11], rel[:, :, 12])
    r_kn = angle3d_seq(rel[:, :, 13], rel[:, :, 14], rel[:, :, 15])

    sp = rel[:, :, 2] - rel[:, :, 0]
    sp_n = sp / (np.linalg.norm(sp, axis=-1, keepdims=True) + 1e-6)
    sp_tilt = np.degrees(np.arccos(np.clip(sp_n[:, :, 1], -1.0, 1.0)))
    sp_fwd = np.degrees(np.arctan2(sp_n[:, :, 2], sp_n[:, :, 1]))
    sp_lat = np.degrees(np.arctan2(np.abs(sp_n[:, :, 0]), sp_n[:, :, 1]))
    sh_tilt = np.degrees(np.abs(np.arctan2(
        rel[:, :, 4, 1] - rel[:, :, 7, 1],
        np.linalg.norm(rel[:, :, 4, [0, 2]] - rel[:, :, 7, [0, 2]], axis=-1) + 1e-6,
    )))

    kn_w = np.linalg.norm(rel[:, :, 11, [0, 2]] - rel[:, :, 14, [0, 2]], axis=-1)
    an_w = np.linalg.norm(rel[:, :, 12, [0, 2]] - rel[:, :, 15, [0, 2]], axis=-1)
    valgus_min = np.min(kn_w - an_w, axis=1)

    use_l_arm = np.ptp(l_sh, axis=1) >= np.ptp(r_sh, axis=1)
    act_sh_max = np.where(use_l_arm, l_sh.max(1), r_sh.max(1))
    act_sh_rom = np.maximum(np.ptp(l_sh, axis=1), np.ptp(r_sh, axis=1))
    act_sh_elb_min = np.where(use_l_arm, l_el.min(1), r_el.min(1))

    el_min = np.minimum(l_el.min(1), r_el.min(1))
    el_rom = np.maximum(np.ptp(l_el, axis=1), np.ptp(r_el, axis=1))

    use_l_leg = np.ptp(l_kn, axis=1) + np.ptp(l_hp, axis=1) >= np.ptp(r_kn, axis=1) + np.ptp(r_hp, axis=1)
    act_kn_min = np.where(use_l_leg, l_kn.min(1), r_kn.min(1))
    kn_min = np.minimum(l_kn.min(1), r_kn.min(1))
    kn_rom = np.maximum(np.ptp(l_kn, axis=1), np.ptp(r_kn, axis=1))
    hp_min = np.minimum(l_hp.min(1), r_hp.min(1))
    hp_rom = np.maximum(np.ptp(l_hp, axis=1), np.ptp(r_hp, axis=1))

    # Wrist horizontal/vertical sweep for rotation & extension
    wr_sweep = np.maximum(
        np.ptp(rel[:, :, 6, 0], axis=1) + np.ptp(rel[:, :, 6, 2], axis=1),
        np.ptp(rel[:, :, 9, 0], axis=1) + np.ptp(rel[:, :, 9, 2], axis=1),
    )
    ank_spread = np.maximum(
        np.ptp(rel[:, :, 12, 0], axis=1) + np.ptp(rel[:, :, 12, 2], axis=1),
        np.ptp(rel[:, :, 15, 0], axis=1) + np.ptp(rel[:, :, 15, 2], axis=1),
    )

    # Smoothness / jerk proxy on wrists + knees
    wr_acc = np.diff(rel[:, :, [6, 9, 12, 15], :], n=2, axis=1)
    jerk = np.mean(np.linalg.norm(wr_acc, axis=-1), axis=(1, 2))

    # Bilateral asymmetry
    sh_asym = np.mean(np.abs(l_sh - r_sh), axis=1)
    kn_asym = np.mean(np.abs(l_kn - r_kn), axis=1)

    return {
        "act_sh_max": act_sh_max,
        "act_sh_rom": act_sh_rom,
        "act_sh_elb_min": act_sh_elb_min,
        "el_min": el_min,
        "el_rom": el_rom,
        "act_kn_min": act_kn_min,
        "kn_min": kn_min,
        "kn_rom": kn_rom,
        "hp_min": hp_min,
        "hp_rom": hp_rom,
        "pel_drop": np.ptp(pel_dy, axis=1),
        "sp_tilt_max": sp_tilt.max(1),
        "sp_fwd_max": sp_fwd.max(1),
        "sp_lat_max": sp_lat.max(1),
        "sh_tilt_max": sh_tilt.max(1),
        "valgus_min": valgus_min,
        "wr_sweep": wr_sweep,
        "ank_spread": ank_spread,
        "jerk": jerk,
        "sh_asym": sh_asym,
        "kn_asym": kn_asym,
    }


def flip_canon(seq: np.ndarray) -> np.ndarray:
    f = seq.copy()
    f[:, :, :, 0] *= -1.0
    for a, b in SWAP_PAIRS:
        tmp = f[:, :, a, :].copy()
        f[:, :, a, :] = f[:, :, b, :]
        f[:, :, b, :] = tmp
    return f


def augment_canon(seq: np.ndarray, ex_ids: np.ndarray, ex_names: list[str], rng: np.random.Generator) -> np.ndarray:
    """Apply realistic camera angle, MediaPipe-depth, temporal, and seated leg-occlusion augmentations."""
    N, T, _, _ = seq.shape
    out = seq.copy()

    # Horizontal L/R flip (50%)
    flip_mask = rng.random(N) < 0.5
    if flip_mask.any():
        out[flip_mask] = flip_canon(out[flip_mask])

    # Random camera azimuth yaw (-75..75 deg) and mild camera tilt/pitch (-10..10 deg)
    yaws = np.radians(rng.uniform(-75.0, 75.0, size=N))
    cy, sy = np.cos(yaws)[:, None, None], np.sin(yaws)[:, None, None]
    x, z = out[:, :, :, 0].copy(), out[:, :, :, 2].copy()
    out[:, :, :, 0] = x * cy + z * sy
    out[:, :, :, 2] = -x * sy + z * cy

    pitches = np.radians(rng.uniform(-10.0, 10.0, size=N))
    cp, sp = np.cos(pitches)[:, None, None], np.sin(pitches)[:, None, None]
    y, z2 = out[:, :, :, 1].copy(), out[:, :, :, 2].copy()
    out[:, :, :, 1] = y * cp - z2 * sp
    out[:, :, :, 2] = y * sp + z2 * cp

    # Monocular depth scaling & 3D sensor jitter (matches MediaPipe worldLandmarks across views)
    z_scale = rng.uniform(0.78, 1.22, size=(N, 1, 1))
    out[:, :, :, 2] *= z_scale
    torso = np.maximum(np.median(np.linalg.norm(out[:, :, 2] - out[:, :, 0], axis=-1), axis=1), 1e-4)
    noise = rng.normal(0.0, 0.015, size=out.shape).astype(np.float32) * torso[:, None, None, None]
    out += noise

    # Temporal crop/shift (+-5 frames)
    for i in range(N):
        shift = int(rng.integers(-5, 6))
        if shift > 0:
            out[i] = np.concatenate([out[i, shift:], np.repeat(out[i, -1:], shift, axis=0)], axis=0)
        elif shift < 0:
            k = -shift
            out[i] = np.concatenate([np.repeat(out[i, :1], k, axis=0), out[i, :-k]], axis=0)

    # Seated chair posture & desk lower-body occlusion augmentations for upper-body / idle classes
    upper_ids = {i for i, name in enumerate(ex_names) if name in UPPER_BODY_EXERCISES}
    for i in range(N):
        if int(ex_ids[i]) in upper_ids:
            u = rng.random()
            if u < 0.22:
                # Occluded standing leg fallback matching mediapipeToCanon16()
                t_len = float(torso[i])
                pel = out[i, :, 0:1, :]
                neutral_legs = np.array([
                    [0.20, -0.02, 0.0], [0.20, -0.85, 0.0], [0.20, -1.65, 0.0],
                    [-0.20, -0.02, 0.0], [-0.20, -0.85, 0.0], [-0.20, -1.65, 0.0],
                ], dtype=np.float32) * t_len
                out[i, :, 10:16, :] = pel + neutral_legs[None, :, :]
            elif u < 0.42:
                # Seated chair posture (hips ~0, knees forward +Z, ankles down -Y)
                t_len = float(torso[i])
                pel = out[i, :, 0:1, :]
                seated_legs = np.array([
                    [0.20, -0.02, 0.0], [0.22, -0.06, 0.80], [0.22, -0.92, 0.78],
                    [-0.20, -0.02, 0.0], [-0.22, -0.06, 0.80], [-0.22, -0.92, 0.78],
                ], dtype=np.float32) * t_len
                out[i, :, 10:16, :] = pel + seated_legs[None, :, :]
    return out


def build_fault_targets(
    metrics: dict[str, np.ndarray],
    ex_ids: np.ndarray,
    ok_y: np.ndarray,
    ex_names: list[str],
    train_mask: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Compute weakly supervised 6-dim form-fault targets and per-exercise reference stats."""
    N = len(ex_ids)
    faults = np.zeros((N, len(FAULT_NAMES)), dtype=np.float32)
    ref_stats: dict[str, dict] = {}

    for eid, name in enumerate(ex_names):
        m_ok_tr = train_mask & (ex_ids == eid) & (ok_y == 1)
        if not m_ok_tr.any():
            m_ok_tr = (ex_ids == eid) & (ok_y == 1)
        stats = {}
        for k, vals in metrics.items():
            v = vals[m_ok_tr]
            stats[k] = {
                "mean": float(np.mean(v)),
                "std": float(max(np.std(v), 1e-3)),
                "p10": float(np.percentile(v, 10)),
                "p25": float(np.percentile(v, 25)),
                "p75": float(np.percentile(v, 75)),
                "p90": float(np.percentile(v, 90)),
            }
        ref_stats[name] = stats

        if name == "resting_idle":
            continue
        # Score deviations on all labeled incorrect samples of this exercise
        idx = np.flatnonzero((ex_ids == eid) & (ok_y == 0))
        if not len(idx):
            continue

        # Axis 0: shallow_rom
        if name in {"shoulder_abduction", "shoulder_flexion", "bilateral_front_raise", "shoulder_scaption", "arm_vw", "shoulder_press", "jumping_jacks"}:
            rom_val = metrics["act_sh_rom"][idx]; rom_s = stats["act_sh_rom"]
        elif name in {"elbow_flexion", "push_up", "tricep_extensions", "dumbbell_rows"}:
            rom_val = metrics["el_rom"][idx]; rom_s = stats["el_rom"]
        elif name in {"shoulder_extension", "shoulder_rotation"}:
            rom_val = metrics["wr_sweep"][idx]; rom_s = stats["wr_sweep"]
        elif name in {"squat", "forward_lunge", "side_lunge", "sit_to_stand"}:
            rom_val = metrics["pel_drop"][idx]; rom_s = stats["pel_drop"]
        elif name in {"leg_abduction", "side_tap"}:
            rom_val = metrics["ank_spread"][idx]; rom_s = stats["ank_spread"]
        else:
            rom_val = metrics["hp_rom"][idx]; rom_s = stats["hp_rom"]
        z_rom = (rom_s["mean"] - rom_val) / rom_s["std"]

        # Axis 1: excessive_trunk_lean
        z_lean = np.maximum(
            (metrics["sp_tilt_max"][idx] - stats["sp_tilt_max"]["mean"]) / stats["sp_tilt_max"]["std"],
            (metrics["sp_lat_max"][idx] - stats["sp_lat_max"]["mean"]) / stats["sp_lat_max"]["std"],
        )

        # Axis 2: elbow_error (bent arm on straight-arm raises, or shallow bend on curls/push-ups)
        if name in {"shoulder_abduction", "shoulder_flexion", "bilateral_front_raise", "shoulder_scaption", "shoulder_extension"}:
            z_elb = (stats["act_sh_elb_min"]["mean"] - metrics["act_sh_elb_min"][idx]) / stats["act_sh_elb_min"]["std"]
        elif name in {"elbow_flexion", "push_up"}:
            z_elb = (metrics["el_min"][idx] - stats["el_min"]["mean"]) / stats["el_min"]["std"]
        else:
            z_elb = np.abs(metrics["el_min"][idx] - stats["el_min"]["mean"]) / stats["el_min"]["std"]

        # Axis 3: knee_error (valgus or shallow knee bend or bending knee during straight leg raise)
        if name == "straight_leg_raise":
            z_kne = (stats["kn_min"]["mean"] - metrics["kn_min"][idx]) / stats["kn_min"]["std"]
        elif name in {"squat", "forward_lunge", "side_lunge", "high_knee_march", "sit_to_stand"}:
            z_kne = np.maximum(
                (metrics["kn_min"][idx] - stats["kn_min"]["mean"]) / stats["kn_min"]["std"],
                (stats["valgus_min"]["mean"] - metrics["valgus_min"][idx]) / stats["valgus_min"]["std"],
            )
        else:
            z_kne = np.abs(metrics["kn_min"][idx] - stats["kn_min"]["mean"]) / stats["kn_min"]["std"]

        # Axis 4: asymmetry (shoulder tilt or bilateral diff)
        z_asym = (metrics["sh_tilt_max"][idx] - stats["sh_tilt_max"]["mean"]) / stats["sh_tilt_max"]["std"]
        if name in {"squat", "bilateral_front_raise", "arm_vw", "push_up", "sit_to_stand"}:
            z_asym = np.maximum(z_asym, (metrics["sh_asym"][idx] - stats["sh_asym"]["mean"]) / stats["sh_asym"]["std"])

        # Axis 5: tempo_instability
        z_jerk = (metrics["jerk"][idx] - stats["jerk"]["mean"]) / stats["jerk"]["std"]

        z_mat = np.stack([z_rom, z_lean, z_elb, z_kne, z_asym, z_jerk], axis=1)
        active = (z_mat > 0.9).astype(np.float32)
        none_active = active.sum(1) == 0
        if none_active.any():
            best_col = np.argmax(z_mat[none_active], axis=1)
            active[none_active, best_col] = 1.0
        faults[idx] = active

    return faults, ref_stats
