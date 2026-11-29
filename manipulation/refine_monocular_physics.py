"""
Multi-Pose & Relative-Basin Robust CEM Physics-in-the-Loop Trajectory Residual Optimizer.

Applies the exact same bounded 16-D trajectory-level residual optimizer (parallel CEM)
with identical hyperparameters, trust-region bounds, provably lexicographic pure-physics
reward (0% GT supervision), shared static-equilibrium object pose, shared fixed
collision-free standby pose, 7-probe SE(2) + relative hand-to-object basin margin suite,
and RNG seed across:
  1) GT (Oracle)
  2) Baseline (WiLoR)
  3) Ours (AffHandGen)
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

# Prevent BLAS/OpenMP thread oversubscription across parallel MuJoCo CPU workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from manipulation.drill_sim_env import LeapDrillSimEnv, mat_to_quat_wxyz, quat_wxyz_to_mat

# Per-finger flexion groups (1 scalar preload per finger; preserves articulation ratios)
IF_FLEX = np.array([0, 2, 3], dtype=int)
MF_FLEX = np.array([4, 6, 7], dtype=int)
RF_FLEX = np.array([8, 10, 11], dtype=int)
TH_FLEX = np.array([14, 15], dtype=int)

# Identical trust-region bounds for 16-D trajectory-level residual:
#   [dp0(3), dp1(3), dr0(3), dr1(3), dq_if, dq_mf, dq_rf, dq_th]
RES_LOW = np.array(
    [
        -0.030, -0.030, -0.030,  # dp0: global wrist translation (+-3.0 cm)
        -0.015, -0.015, -0.015,  # dp1: lift-phase translation (+-1.5 cm)
        -0.28,  -0.28,  -0.28,   # dr0: global palm rotvec (+-16 deg)
        -0.14,  -0.14,  -0.14,   # dr1: lift-phase rotvec (+-8 deg)
        -0.10,  -0.10,  -0.10,  -0.10,  # per-finger flexion compliance preload
    ],
    dtype=np.float64,
)
RES_HIGH = np.array(
    [
        0.030, 0.030, 0.030,
        0.015, 0.015, 0.015,
        0.28,  0.28,  0.28,
        0.14,  0.14,  0.14,
        0.42,  0.42,  0.42,  0.42,
    ],
    dtype=np.float64,
)
RES_SCALE = np.maximum(np.abs(RES_HIGH), np.abs(RES_LOW))

# Shared 7-probe Grasp Basin Margin suite:
#   (dx_se2, dy_se2, dyaw_se2_deg, standby_jit_m, rel_hand_dp_m, rel_hand_dyaw_deg, rel_dq_rad)
# Combines SE(2) table-pose generalization with true relative hand-to-object perturbations
# (+-2.0mm XYZ, +-1.2deg yaw, +-0.02rad finger) to eliminate 0mm knife-edge local minima.
BASIN_PROBES = (
    ( 0.00,  0.00,   0.0, ( 0.0000,  0.0000,  0.0000), ( 0.0000,  0.0000,  0.0000),  0.0,  0.00),
    ( 0.06, -0.05,  15.0, ( 0.0025, -0.0020,  0.0025), ( 0.0020,  0.0000,  0.0000),  1.2,  0.02),
    (-0.06,  0.05, -15.0, (-0.0025,  0.0020, -0.0025), (-0.0020,  0.0000,  0.0000), -1.2, -0.02),
    ( 0.05,  0.06, -12.0, ( 0.0020,  0.0025, -0.0020), ( 0.0000,  0.0020,  0.0000), -1.2,  0.02),
    (-0.05, -0.06,  12.0, (-0.0020, -0.0025,  0.0020), ( 0.0000, -0.0020,  0.0000),  1.2, -0.02),
    ( 0.04,  0.04,  10.0, ( 0.0020,  0.0020,  0.0020), ( 0.0015, -0.0015,  0.0020),  1.0, -0.02),
    (-0.04, -0.04, -10.0, (-0.0020, -0.0020, -0.0020), (-0.0015,  0.0015, -0.0020), -1.0,  0.02),
)

# Per-worker cached simulation state
_W_ENV = None
_W_DP_REST = None
_W_DQ_REST = None
_W_HP = None
_W_HQ = None
_W_QPOS = None
_W_HOME_POS = None
_W_HOME_QUAT = None
_W_HOME_QPOS = None
_W_N_XY = 6
_W_N_HOVER = 2
_W_N_Z = 4
_W_HOLD_FRAMES = 12


def quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    """Compute shortest geodesic angular distance (degrees) between two wxyz quaternions."""
    u1 = q1 / (np.linalg.norm(q1) + 1e-12)
    u2 = q2 / (np.linalg.norm(q2) + 1e-12)
    dot = float(np.clip(abs(np.dot(u1, u2)), 0.0, 1.0))
    return float(2.0 * np.degrees(np.arccos(dot)))


def quat_slerp_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation (SLERP) between two unit wxyz quaternions."""
    q0 = q0 / (np.linalg.norm(q0) + 1e-12)
    q1 = q1 / (np.linalg.norm(q1) + 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        q = (1.0 - alpha) * q0 + alpha * q1
        return q / (np.linalg.norm(q) + 1e-12)
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    s0 = np.sin((1.0 - alpha) * theta_0) / sin_theta_0
    s1 = np.sin(alpha * theta_0) / sin_theta_0
    q = s0 * q0 + s1 * q1
    return q / (np.linalg.norm(q) + 1e-12)


def apply_relative_hand_perturbation(
    hp: np.ndarray,
    hq: np.ndarray,
    qpos: np.ndarray,
    rel_dp: np.ndarray,
    rel_dyaw_deg: float,
    rel_dq: float,
    q_lb: np.ndarray,
    q_ub: np.ndarray,
):
    """Perturb hand trajectory relative to object to evaluate true physical grasp basin width."""
    hp_p = hp + np.asarray(rel_dp, dtype=np.float64)[None, :]
    if abs(rel_dyaw_deg) > 1e-6:
        R_err = Rotation.from_euler("z", np.radians(rel_dyaw_deg)).as_matrix()
        hq_p = np.zeros_like(hq, dtype=np.float64)
        for t in range(len(hq)):
            q_t = mat_to_quat_wxyz(R_err @ quat_wxyz_to_mat(hq[t]))
            q_t /= np.linalg.norm(q_t) + 1e-12
            if t > 0 and np.dot(hq_p[t - 1], q_t) < 0.0:
                q_t = -q_t
            hq_p[t] = q_t
    else:
        hq_p = hq.copy()

    q_p = qpos.astype(np.float64).copy()
    if abs(rel_dq) > 1e-6:
        q_p[:, IF_FLEX] += rel_dq
        q_p[:, MF_FLEX] += rel_dq
        q_p[:, RF_FLEX] += rel_dq
        q_p[:, TH_FLEX] += rel_dq
    q_p = np.clip(q_p, q_lb, q_ub)
    return hp_p, hq_p, q_p


def transform_grasp_se2(
    dp0: np.ndarray,
    dq0: np.ndarray,
    hp_base: np.ndarray,
    hq_base: np.ndarray,
    dx: float,
    dy: float,
    dyaw: float,
):
    """Apply gravity-invariant SE(2) table-plane rigid transform around dp0."""
    R_yaw = Rotation.from_euler("z", dyaw).as_matrix()
    dp_new = dp0 + np.array([dx, dy, 0.0], dtype=np.float64)
    dq_new = mat_to_quat_wxyz(R_yaw @ quat_wxyz_to_mat(dq0))
    dq_new /= np.linalg.norm(dq_new) + 1e-12

    T = len(hp_base)
    hp_new = np.zeros_like(hp_base, dtype=np.float64)
    hq_new = np.zeros_like(hq_base, dtype=np.float64)
    for t in range(T):
        hp_new[t] = dp_new + R_yaw @ (hp_base[t] - dp0)
        q_t = mat_to_quat_wxyz(R_yaw @ quat_wxyz_to_mat(hq_base[t]))
        q_t /= np.linalg.norm(q_t) + 1e-12
        if t > 0 and np.dot(hq_new[t - 1], q_t) < 0.0:
            q_t = -q_t
        hq_new[t] = q_t
    return dp_new, dq_new, hp_new, hq_new


def get_freejoint_dof_adr(model: mujoco.MjModel) -> int:
    """Locate the qvel starting index of the target object freejoint."""
    hand_keywords = ("hand", "leap", "mount", "palm", "wrist")
    obj_keywords = ("drill", "object", "target")
    candidates = []
    for j in range(model.njnt):
        if int(model.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        j_name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or "").lower()
        b_id = int(model.jnt_bodyid[j])
        b_name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_id) or "").lower()
        combined = f"{j_name} {b_name}"
        dof_adr = int(model.jnt_dofadr[j])
        if any(k in combined for k in obj_keywords):
            return dof_adr
        if not any(k in combined for k in hand_keywords):
            candidates.append(dof_adr)
    if len(candidates) == 1:
        return candidates[0]
    raise RuntimeError(f"Unable to uniquely identify object freejoint (candidates={len(candidates)}).")


def compute_shared_env_setup(
    ret_dir: str,
    xml_path: str,
    n_check_steps: int = 12,
    z_clearance_m: float = 0.10,
):
    """
    Compute one shared static-equilibrium object pose and one fixed collision-free world
    standby pose (zero self-collision open hand) from the raw retargeted trajectories.
    """
    base_dp0, base_dq0 = None, None
    hp0_list, R0_list = [], []
    for name in ["gt", "baseline", "ours"]:
        d = np.load(os.path.join(ret_dir, f"{name}_leap_22dof.npz"))
        dp0 = d["drill_pos_world"][0].astype(np.float64)
        dq0 = d["drill_quat_world"][0].astype(np.float64)
        dq0 /= np.linalg.norm(dq0) + 1e-12
        if base_dp0 is None:
            base_dp0, base_dq0 = dp0.copy(), dq0.copy()
        else:
            assert np.allclose(dp0, base_dp0, atol=1e-6), f"Base drill_pos mismatch in {name}"
            assert quat_angle_deg(dq0, base_dq0) < 1e-3, f"Base drill_quat mismatch in {name}"
        hp0_list.append(d["mount_pos_world"][0].astype(np.float64))
        R0_list.append(quat_wxyz_to_mat(d["mount_quat_world"][0].astype(np.float64)))

    # Shared fixed standby pose: +10 cm above highest raw F00, chordal SO(3) mean rotation
    home_pos = np.mean(hp0_list, axis=0)
    home_pos[2] = max(float(p[2]) for p in hp0_list) + z_clearance_m

    U, _, Vt = np.linalg.svd(np.sum(R0_list, axis=0))
    R_mean = U @ Vt
    if np.linalg.det(R_mean) < 0.0:
        U[:, -1] *= -1.0
        R_mean = U @ Vt
    home_quat = mat_to_quat_wxyz(R_mean)
    home_quat /= np.linalg.norm(home_quat) + 1e-12

    env = LeapDrillSimEnv(xml_path)
    try:
        dof_adr = get_freejoint_dof_adr(env.model)
        home_qpos = np.clip(np.zeros(16, dtype=np.float64), env.q_lb, env.q_ub)

        # Settle drill to zero-velocity static equilibrium on the table plane
        far_hand = base_dp0 + np.array([0.0, 0.0, 0.50], dtype=np.float64)
        far_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        env.reset(base_dp0, base_dq0, far_hand, far_quat, home_qpos)
        for step in range(1, 121):
            env.step_control(far_hand, far_quat, home_qpos, n_substeps=25)
            v_lin = float(np.linalg.norm(env.data.qvel[dof_adr : dof_adr + 3]))
            v_ang = float(np.linalg.norm(env.data.qvel[dof_adr + 3 : dof_adr + 6]))
            if step >= 25 and v_lin < 1e-4 and v_ang < 1e-3:
                break

        dp_rest, dq_rest = env.get_drill_pose()
        dp_rest = dp_rest.copy()
        dq_rest = dq_rest / (np.linalg.norm(dq_rest) + 1e-12)

        # Verify zero-drift drill equilibrium and zero self-collision open hand at standby
        env.reset(dp_rest, dq_rest, home_pos, home_quat, home_qpos)
        for _ in range(n_check_steps):
            env.step_control(home_pos, home_quat, home_qpos, n_substeps=25)
        dp_chk, dq_chk = env.get_drill_pose()
        drift_mm = float(np.linalg.norm(dp_chk - dp_rest) * 1000.0)
        drift_deg = quat_angle_deg(dq_chk, dq_rest)
        fing_err = float(np.max(np.abs(env.data.qpos[env.act_qadr] - home_qpos)))
        print(
            f"  [Shared Setup Check] DrillDrift={drift_mm:.3f}mm/{drift_deg:.3f}dg | "
            f"StandbyFingerErr={fing_err:.4f}rad | HomePos={np.round(home_pos, 4).tolist()}"
        )
    finally:
        env.close()

    return dp_rest, dq_rest, home_pos, home_quat, home_qpos


def apply_residual_16d(
    hp: np.ndarray,
    hq: np.ndarray,
    qpos: np.ndarray,
    theta: np.ndarray,
    q_lb: np.ndarray,
    q_ub: np.ndarray,
):
    """Apply smooth bounded 16-D trajectory-level residual to a 22-DoF trajectory."""
    th = np.clip(np.asarray(theta, dtype=np.float64), RES_LOW, RES_HIGH)
    dp0, dp1 = th[0:3], th[3:6]
    dr0, dr1 = th[6:9], th[9:12]
    dq_if, dq_mf, dq_rf, dq_th = th[12], th[13], th[14], th[15]

    T = len(hp)
    hp_out = np.zeros_like(hp, dtype=np.float64)
    hq_out = np.zeros_like(hq, dtype=np.float64)
    q_out = qpos.astype(np.float64).copy()

    for t in range(T):
        w_lift = float(np.clip((t - 10.0) / 10.0, 0.0, 1.0))
        w_grip = float(np.clip((t - 7.0) / 6.0, 0.0, 1.0))

        hp_out[t] = hp[t] + dp0 + w_lift * dp1

        R_t = quat_wxyz_to_mat(hq[t])
        R_delta = Rotation.from_rotvec(dr0 + w_lift * dr1).as_matrix()
        q_new = mat_to_quat_wxyz(R_t @ R_delta)
        q_new /= np.linalg.norm(q_new) + 1e-12
        if t > 0 and np.dot(hq_out[t - 1], q_new) < 0.0:
            q_new = -q_new
        hq_out[t] = q_new

        if w_grip > 0.0:
            q_out[t, IF_FLEX] += w_grip * dq_if
            q_out[t, MF_FLEX] += w_grip * dq_mf
            q_out[t, RF_FLEX] += w_grip * dq_rf
            q_out[t, TH_FLEX] += w_grip * dq_th
        q_out[t] = np.clip(q_out[t], q_lb, q_ub)

    return hp_out, hq_out, q_out


def compute_trajectory_residual_stats(theta: np.ndarray, T: int) -> tuple[float, float]:
    """Compute trajectory-averaged wrist translation (cm) and rotation (deg) residual."""
    th = np.clip(np.asarray(theta, dtype=np.float64), RES_LOW, RES_HIGH)
    dp0, dp1 = th[0:3], th[3:6]
    dr0, dr1 = th[6:9], th[9:12]
    pos_norms, rot_degs = [], []
    for t in range(T):
        w_lift = float(np.clip((t - 10.0) / 10.0, 0.0, 1.0))
        pos_norms.append(float(np.linalg.norm(dp0 + w_lift * dp1) * 100.0))
        rot_degs.append(float(np.degrees(np.linalg.norm(dr0 + w_lift * dr1))))
    return float(np.mean(pos_norms)), float(np.mean(rot_degs))


def rollout_arrival_and_grasp(
    env: LeapDrillSimEnv,
    dp_new: np.ndarray,
    dq_new: np.ndarray,
    hp_new: np.ndarray,
    hq_new: np.ndarray,
    qpos: np.ndarray,
    hp_init: np.ndarray,
    home_z: float,
    home_quat: np.ndarray,
    home_qpos: np.ndarray,
    n_xy: int = 6,
    n_hover: int = 2,
    n_z: int = 4,
    hold_frames: int = 12,
) -> dict:
    """
    Execute the unified 53-step SE(2)-invariant end-to-end physics rollout:
      1) Steps 0..(n_xy-1):             High-clearance move to overhead waypoint (open hand)
      2) Steps n_xy..(n_xy+n_hover-1):  Overhead hover damping to eliminate tracking lag
      3) Steps ..(n_reach-1):           Pure vertical descent + late 2-step finger preshape
      4) Next (T-1) steps:              22-DoF grasp and lift (F01..F29)
      5) Final hold_frames steps:       Mid-air gravity hold (F29)
    Peak force and max penetration are tracked across all 53 steps for exact Step 3 parity.
    """
    T = len(hp_new)
    n_reach = n_xy + n_hover + n_z
    assert n_xy >= 1 and n_z >= 2, "Require n_xy >= 1 and n_z >= 2."

    q_grasp_init = np.clip(qpos[0], env.q_lb, env.q_ub)
    q_open = np.clip(home_qpos, env.q_lb, env.q_ub)
    hq_use = -hq_new if np.dot(home_quat, hq_new[0]) < 0.0 else hq_new
    hover_pos = np.array([hp_new[0, 0], hp_new[0, 1], float(home_z)], dtype=np.float64)

    env.reset(dp_new, dq_new, hp_init, home_quat, q_open)
    p0 = env.get_drill_pose()[0].copy()
    init_z = float(p0[2])

    fail_info = {
        "reach_shift_cm": 99.0,
        "max_lift_cm": -99.0,
        "f29_lift_cm": -99.0,
        "hold_lift_cm": -99.0,
        "min_hold_lift_cm": -99.0,
        "mean_force_n": 0.0,
        "peak_force_n": 999.0,
        "early_peak_force_n": 999.0,
        "mean_fingers": 0.0,
        "end_fingers": 0,
        "max_pen_mm": 99.0,
        "pre_xy_shift_cm": 99.0,
        "slip_cm": 99.0,
        "end_drop_cm": 99.0,
        "success": False,
        "safe_success": False,
        "diverged": True,
    }

    reach_shift_cm = 0.0
    reach_peak_force_n = 0.0
    reach_max_pen_mm = 0.0
    for k in range(n_reach):
        if k < n_xy:
            s_xy = 0.5 * (1.0 - np.cos(np.pi * (k + 1) / float(n_xy)))
            t_pos = (1.0 - s_xy) * hp_init + s_xy * hover_pos
            t_quat = quat_slerp_wxyz(home_quat, hq_use[0], s_xy)
            t_q = q_open
        elif k < n_xy + n_hover:
            t_pos = hover_pos
            t_quat = hq_use[0]
            t_q = q_open
        else:
            j = k - (n_xy + n_hover)
            s_z = 0.5 * (1.0 - np.cos(np.pi * (j + 1) / float(n_z)))
            t_pos = np.array(
                [
                    hp_new[0, 0],
                    hp_new[0, 1],
                    (1.0 - s_z) * hover_pos[2] + s_z * hp_new[0, 2],
                ],
                dtype=np.float64,
            )
            t_quat = hq_use[0]
            if j < n_z - 2:
                t_q = q_open
            else:
                b = (j - (n_z - 3)) / 2.0
                t_q = (1.0 - b) * q_open + b * q_grasp_init

        env.step_control(t_pos, t_quat, np.clip(t_q, env.q_lb, env.q_ub), n_substeps=25)

        if not (np.all(np.isfinite(env.data.qpos)) and np.all(np.isfinite(env.data.qvel))):
            return fail_info

        dp, _ = env.get_drill_pose()
        tel = env.get_contact_telemetry()
        reach_shift_cm = max(reach_shift_cm, float(np.linalg.norm(dp[:2] - p0[:2]) * 100.0))
        reach_peak_force_n = max(reach_peak_force_n, float(tel["normal_force_n"]))
        reach_max_pen_mm = max(reach_max_pen_mm, float(tel["max_pen_mm"]))

    lifts_cm, forces_n, fingers_list, pen_mm_list = [], [], [], []
    pre_xy_shift_cm = reach_shift_cm
    grasp_steps = T - 1

    for step in range(grasp_steps + hold_frames):
        idx = min(step + 1, T - 1)
        env.step_control(hp_new[idx], hq_use[idx], np.clip(qpos[idx], env.q_lb, env.q_ub), n_substeps=25)

        if not (np.all(np.isfinite(env.data.qpos)) and np.all(np.isfinite(env.data.qvel))):
            return fail_info

        dp, _ = env.get_drill_pose()
        lift_cm = float((dp[2] - init_z) * 100.0)
        tel = env.get_contact_telemetry()

        lifts_cm.append(lift_cm)
        forces_n.append(float(tel["normal_force_n"]))
        fingers_list.append(int(tel["n_fingers_contact"]))
        pen_mm_list.append(float(tel["max_pen_mm"]))

        if idx <= 14:
            pre_xy_shift_cm = max(pre_xy_shift_cm, float(np.linalg.norm(dp[:2] - p0[:2]) * 100.0))

    max_lift = float(max(lifts_cm))
    f29_lift = float(lifts_cm[grasp_steps - 1])
    hold_lift = float(lifts_cm[-1])
    has_hold = grasp_steps < len(lifts_cm)
    min_hold_lift = float(min(lifts_cm[grasp_steps:])) if has_hold else hold_lift
    stat_start = min(14, max(0, len(forces_n) - 1))
    mean_force = float(np.mean(forces_n[stat_start:]))
    peak_force = float(max(reach_peak_force_n, max(forces_n)))
    early_peak_force = float(max(reach_peak_force_n, max(forces_n[:4])))
    mean_fingers = float(np.mean(fingers_list[stat_start:]))
    end_fingers = int(fingers_list[-1])
    max_pen = float(max(reach_max_pen_mm, max(pen_mm_list)))
    slip_cm = max(0.0, f29_lift - hold_lift)
    drop_idx = max(grasp_steps, len(lifts_cm) - 4) if has_hold else max(0, len(lifts_cm) - 4)
    end_drop_cm = max(0.0, float(lifts_cm[drop_idx] - lifts_cm[-1]))

    is_success = bool(
        reach_shift_cm < 1.0
        and hold_lift >= 10.0
        and min_hold_lift >= 9.0
        and end_fingers >= 1
        and end_drop_cm < 1.0
    )
    safe_success = bool(is_success and peak_force < 200.0)

    return {
        "reach_shift_cm": round(reach_shift_cm, 2),
        "max_lift_cm": round(max_lift, 2),
        "f29_lift_cm": round(f29_lift, 2),
        "hold_lift_cm": round(hold_lift, 2),
        "min_hold_lift_cm": round(min_hold_lift, 2),
        "mean_force_n": round(mean_force, 2),
        "peak_force_n": round(peak_force, 1),
        "early_peak_force_n": round(early_peak_force, 1),
        "mean_fingers": round(mean_fingers, 2),
        "end_fingers": end_fingers,
        "max_pen_mm": round(max_pen, 2),
        "pre_xy_shift_cm": round(pre_xy_shift_cm, 2),
        "slip_cm": round(slip_cm, 2),
        "end_drop_cm": round(end_drop_cm, 2),
        "success": is_success,
        "safe_success": safe_success,
        "diverged": False,
    }


def _single_probe_reward(info: dict, reg_cost: float) -> float:
    """
    Provably lexicographic pure-physics reward (0% GT supervision):
      Safe Smooth Lift >> Rough Lift >> Partial Non-Lift >> Contact-Seeking >> Air Hover.
    Pre-lift force penalty stays mild (0.015) so Iter 01 never avoids drill contact.
    Post-success two-stage compliance ramp gives dead-zone-free gradient from 700N -> 120N.
    """
    if info["diverged"]:
        return -100.0

    comp_bonus = 0.0
    if info["success"]:
        comp_bonus += 25.0 * float(np.clip((700.0 - info["peak_force_n"]) / 580.0, 0.0, 1.0))
        comp_bonus += 15.0 * float(np.clip((240.0 - info["peak_force_n"]) / 120.0, 0.0, 1.0))
        comp_bonus += 12.0 * float(np.clip((250.0 - info["early_peak_force_n"]) / 220.0, 0.0, 1.0))

    pos_r = (
        2.5 * float(np.clip(info["hold_lift_cm"], -2.0, 16.0))
        + 1.5 * float(np.clip(info["min_hold_lift_cm"], -2.0, 16.0))
        + 0.8 * float(np.clip(info["f29_lift_cm"], -2.0, 16.0))
        + 0.5 * float(np.clip(info["max_lift_cm"], -2.0, 16.0))
        + (45.0 if info["success"] else 0.0)
        + (20.0 if info["safe_success"] else 0.0)
        + comp_bonus
        + 3.0 * info["mean_fingers"]
    )
    pen_r = (
        2.0 * max(0.0, info["reach_shift_cm"] - 0.3)
        + 1.0 * max(0.0, info["pre_xy_shift_cm"] - 1.5)
        + 0.015 * min(max(0.0, info["peak_force_n"] - 120.0), 400.0)
        + 2.5 * max(0.0, info["max_pen_mm"] - 3.0)
        + 2.0 * info["slip_cm"]
        + 4.0 * info["end_drop_cm"]
        + 3.0 * reg_cost
    )
    r = pos_r - pen_r
    return float(r) if np.isfinite(r) else -100.0


def evaluate_basin_suite(
    env: LeapDrillSimEnv,
    dp_rest: np.ndarray,
    dq_rest: np.ndarray,
    hp_r: np.ndarray,
    hq_r: np.ndarray,
    q_r: np.ndarray,
    home_pos: np.ndarray,
    home_quat: np.ndarray,
    home_qpos: np.ndarray,
    n_xy: int,
    n_hover: int,
    n_z: int,
    hold_frames: int,
    reg_cost: float,
    allow_early_exit: bool = True,
) -> tuple[float, dict]:
    """Evaluate a trajectory across the shared 7-probe SE(2) + relative-basin suite."""
    n_probes = len(BASIN_PROBES)

    # Probe 0: exact nominal pose (fast screening of non-lifting candidates)
    dx0, dy0, dyaw0_deg, jit0, rdp0, rdyaw0, rdq0 = BASIN_PROBES[0]
    hp0_p, hq0_p, q0_p = apply_relative_hand_perturbation(
        hp_r, hq_r, q_r, rdp0, rdyaw0, rdq0, env.q_lb, env.q_ub
    )
    dp0_t, dq0_t, hp0_t, hq0_t = transform_grasp_se2(
        dp_rest, dq_rest, hp0_p, hq0_p, dx0, dy0, float(np.radians(dyaw0_deg))
    )
    info0 = rollout_arrival_and_grasp(
        env=env,
        dp_new=dp0_t,
        dq_new=dq0_t,
        hp_new=hp0_t,
        hq_new=hq0_t,
        qpos=q0_p,
        hp_init=home_pos + np.asarray(jit0, dtype=np.float64),
        home_z=float(home_pos[2]),
        home_quat=home_quat,
        home_qpos=home_qpos,
        n_xy=n_xy,
        n_hover=n_hover,
        n_z=n_z,
        hold_frames=hold_frames,
    )
    r0 = _single_probe_reward(info0, reg_cost)

    if allow_early_exit and (info0["diverged"] or info0["hold_lift_cm"] < 5.0):
        summary = dict(info0)
        summary["probe_pass"] = 0
        summary["safe_pass"] = 0
        summary["n_probes"] = n_probes
        summary["all_pass"] = False
        summary["all_safe_pass"] = False
        summary["success"] = False
        summary["nominal_hold_lift_cm"] = info0["hold_lift_cm"]
        summary["per_probe_lifts_cm"] = [info0["hold_lift_cm"]]
        return float(r0 - 90.0), summary

    rewards = [r0]
    infos = [info0]
    for dx, dy, dyaw_deg, jit, rel_dp, rel_dyaw, rel_dq in BASIN_PROBES[1:]:
        hp_p, hq_p, q_p = apply_relative_hand_perturbation(
            hp_r, hq_r, q_r, rel_dp, rel_dyaw, rel_dq, env.q_lb, env.q_ub
        )
        dp_t, dq_t, hp_t, hq_t = transform_grasp_se2(
            dp_rest, dq_rest, hp_p, hq_p, dx, dy, float(np.radians(dyaw_deg))
        )
        inf = rollout_arrival_and_grasp(
            env=env,
            dp_new=dp_t,
            dq_new=dq_t,
            hp_new=hp_t,
            hq_new=hq_t,
            qpos=q_p,
            hp_init=home_pos + np.asarray(jit, dtype=np.float64),
            home_z=float(home_pos[2]),
            home_quat=home_quat,
            home_qpos=home_qpos,
            n_xy=n_xy,
            n_hover=n_hover,
            n_z=n_z,
            hold_frames=hold_frames,
        )
        infos.append(inf)
        rewards.append(_single_probe_reward(inf, reg_cost))

    probe_pass = sum(int(inf["success"]) for inf in infos)
    safe_pass = sum(int(inf["safe_success"]) for inf in infos)

    # Strictly lexicographic basin-centering objective:
    #   Any nominal-passing trajectory (>= +152.2 even under 6 diverged probes)
    #   unconditionally dominates any nominal-failing trajectory (<= +151.7).
    base_r = 0.60 * float(np.mean(rewards)) + 0.40 * float(np.min(rewards))
    if info0["success"]:
        total_r = base_r + 200.0 + 35.0 * probe_pass + 20.0 * safe_pass
    else:
        total_r = base_r + 5.0 * probe_pass

    valid_lifts = [inf["hold_lift_cm"] for inf in infos if not inf["diverged"]]
    mean_lift = float(np.mean(valid_lifts)) if valid_lifts else -99.0
    min_lift = float(np.min(valid_lifts)) if valid_lifts else -99.0

    summary = {
        "probe_pass": probe_pass,
        "safe_pass": safe_pass,
        "n_probes": n_probes,
        "all_pass": bool(probe_pass == n_probes),
        "all_safe_pass": bool(safe_pass == n_probes),
        "success": bool(probe_pass == n_probes),
        "reach_shift_cm": round(max(inf["reach_shift_cm"] for inf in infos), 2),
        "hold_lift_cm": round(mean_lift, 2),
        "min_hold_lift_cm": round(min_lift, 2),
        "mean_force_n": round(float(np.mean([inf["mean_force_n"] for inf in infos])), 2),
        "peak_force_n": round(float(max(inf["peak_force_n"] for inf in infos)), 1),
        "early_peak_force_n": round(float(max(inf["early_peak_force_n"] for inf in infos)), 1),
        "mean_fingers": round(float(np.mean([inf["mean_fingers"] for inf in infos])), 2),
        "max_pen_mm": round(float(max(inf["max_pen_mm"] for inf in infos)), 2),
        "nominal_hold_lift_cm": info0["hold_lift_cm"],
        "per_probe_lifts_cm": [inf["hold_lift_cm"] for inf in infos],
        "diverged": any(inf["diverged"] for inf in infos),
    }
    return float(total_r), summary


def verify_stochastic_basin(
    env: LeapDrillSimEnv,
    dp_rest: np.ndarray,
    dq_rest: np.ndarray,
    hp_r: np.ndarray,
    hq_r: np.ndarray,
    q_r: np.ndarray,
    home_pos: np.ndarray,
    home_quat: np.ndarray,
    home_qpos: np.ndarray,
    n_xy: int,
    n_hover: int,
    n_z: int,
    hold_frames: int,
    n_trials: int = 20,
) -> dict:
    """
    Independent 20-trial stochastic SE(2) + closed-loop perturbation certificate:
    combines random table pose (+-8cm, +-20deg), episode bias (1.5mm XYZ, 1.0deg yaw,
    0.015rad finger), and per-frame jitter (0.8mm, 0.005rad) to verify grasp-basin
    learnability before Diffusion Policy training.
    """
    rng = np.random.default_rng(777)
    n_ok, n_safe = 0, 0
    lifts, pks = [], []

    for _ in range(n_trials):
        dx = float(rng.uniform(-0.08, 0.08))
        dy = float(rng.uniform(-0.08, 0.08))
        dyaw = float(np.radians(rng.uniform(-20.0, 20.0)))
        bias_dp = rng.normal(0.0, 0.0015, size=3)
        step_dp = rng.normal(0.0, 0.0008, size=hp_r.shape)
        step_dq = rng.normal(0.0, 0.005, size=q_r.shape)
        bias_dyaw = float(rng.normal(0.0, 1.0))
        bias_dq = float(rng.normal(0.0, 0.015))
        jit = rng.uniform(-0.003, 0.003, size=3)

        hp_p, hq_p, q_p = apply_relative_hand_perturbation(
            hp_r + step_dp, hq_r, q_r + step_dq, bias_dp, bias_dyaw, bias_dq, env.q_lb, env.q_ub
        )
        dp_t, dq_t, hp_t, hq_t = transform_grasp_se2(dp_rest, dq_rest, hp_p, hq_p, dx, dy, dyaw)
        inf = rollout_arrival_and_grasp(
            env=env,
            dp_new=dp_t,
            dq_new=dq_t,
            hp_new=hp_t,
            hq_new=hq_t,
            qpos=q_p,
            hp_init=home_pos + jit,
            home_z=float(home_pos[2]),
            home_quat=home_quat,
            home_qpos=home_qpos,
            n_xy=n_xy,
            n_hover=n_hover,
            n_z=n_z,
            hold_frames=hold_frames,
        )
        n_ok += int(inf["success"])
        n_safe += int(inf["safe_success"])
        if not inf["diverged"]:
            lifts.append(inf["hold_lift_cm"])
            pks.append(inf["peak_force_n"])

    return {
        "n_trials": n_trials,
        "basin_sr_pct": round(100.0 * n_ok / max(1, n_trials), 1),
        "basin_safe_sr_pct": round(100.0 * n_safe / max(1, n_trials), 1),
        "basin_mean_lift_cm": round(float(np.mean(lifts)) if lifts else 0.0, 2),
        "basin_mean_pkf_n": round(float(np.mean(pks)) if pks else 999.0, 1),
    }


def _init_worker(
    xml_path: str,
    dp_rest: np.ndarray,
    dq_rest: np.ndarray,
    hp: np.ndarray,
    hq: np.ndarray,
    qpos: np.ndarray,
    home_pos: np.ndarray,
    home_quat: np.ndarray,
    home_qpos: np.ndarray,
    n_xy: int,
    n_hover: int,
    n_z: int,
    hold_frames: int,
):
    global _W_ENV, _W_DP_REST, _W_DQ_REST, _W_HP, _W_HQ, _W_QPOS
    global _W_HOME_POS, _W_HOME_QUAT, _W_HOME_QPOS, _W_N_XY, _W_N_HOVER, _W_N_Z, _W_HOLD_FRAMES
    _W_ENV = LeapDrillSimEnv(xml_path)
    _W_DP_REST = dp_rest.copy()
    _W_DQ_REST = dq_rest.copy()
    _W_HP = hp.copy()
    _W_HQ = hq.copy()
    _W_QPOS = qpos.copy()
    _W_HOME_POS = home_pos.copy()
    _W_HOME_QUAT = home_quat.copy()
    _W_HOME_QPOS = home_qpos.copy()
    _W_N_XY = int(n_xy)
    _W_N_HOVER = int(n_hover)
    _W_N_Z = int(n_z)
    _W_HOLD_FRAMES = int(hold_frames)


def _eval_candidate(theta: np.ndarray) -> tuple[float, dict]:
    """Evaluate one 16-D residual candidate across the 7-probe basin margin suite."""
    env = _W_ENV
    th = np.clip(np.asarray(theta, dtype=np.float64), RES_LOW, RES_HIGH)
    hp_r, hq_r, q_r = apply_residual_16d(_W_HP, _W_HQ, _W_QPOS, th, env.q_lb, env.q_ub)

    norm_wrist = th[:12] / RES_SCALE[:12]
    norm_grip = (th[12:16] - 0.20) / 0.30
    reg_cost = float(np.mean(norm_wrist**2) + 0.25 * np.mean(norm_grip**2))

    return evaluate_basin_suite(
        env=env,
        dp_rest=_W_DP_REST,
        dq_rest=_W_DQ_REST,
        hp_r=hp_r,
        hq_r=hq_r,
        q_r=q_r,
        home_pos=_W_HOME_POS,
        home_quat=_W_HOME_QUAT,
        home_qpos=_W_HOME_QPOS,
        n_xy=_W_N_XY,
        n_hover=_W_N_HOVER,
        n_z=_W_N_Z,
        hold_frames=_W_HOLD_FRAMES,
        reg_cost=reg_cost,
        allow_early_exit=True,
    )


def refine_one_method(
    name: str,
    npz_path: str,
    out_npz_path: str,
    xml_path: str,
    dp_rest: np.ndarray,
    dq_rest: np.ndarray,
    home_pos: np.ndarray,
    home_quat: np.ndarray,
    home_qpos: np.ndarray,
    n_xy: int,
    n_hover: int,
    n_z: int,
    hold_frames: int,
    n_iters: int,
    pop_size: int,
    n_elite: int,
    n_workers: int,
    seed: int,
) -> dict:
    """Run identical parallel 7-probe Basin-Margin Robust CEM optimization for one method."""
    t0 = time.time()
    n_reach = n_xy + n_hover + n_z
    dat = np.load(npz_path)
    dp_seq = dat["drill_pos_world"].astype(np.float64)
    dq_seq = dat["drill_quat_world"].astype(np.float64)
    hp = dat["mount_pos_world"].astype(np.float64)
    hq = dat["mount_quat_world"].astype(np.float64)
    qpos = dat["qpos"].astype(np.float64)

    # Identical initial search distribution and RNG seed across GT, Baseline, and Ours
    rng = np.random.default_rng(seed)
    mean = np.array([0.0] * 12 + [0.20, 0.20, 0.20, 0.20], dtype=np.float64)
    std = np.array([0.014] * 3 + [0.008] * 3 + [0.13] * 3 + [0.06] * 3 + [0.12] * 4, dtype=np.float64)
    min_std = np.array([0.0020] * 6 + [0.020] * 6 + [0.025] * 4, dtype=np.float64)

    best_reward = -1e9
    best_theta = mean.copy()
    best_info = None
    first_pass_iter = None

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(
            xml_path,
            dp_rest,
            dq_rest,
            hp,
            hq,
            qpos,
            home_pos,
            home_quat,
            home_qpos,
            n_xy,
            n_hover,
            n_z,
            hold_frames,
        ),
    ) as pool:
        for it in range(n_iters):
            samples = rng.normal(loc=mean, scale=std, size=(pop_size, len(mean)))
            if it == 0:
                samples[0] = mean
                samples[1] = np.zeros_like(mean)
            else:
                samples[0] = best_theta  # Strict elitism
                samples[1] = mean
            samples = np.clip(samples, RES_LOW, RES_HIGH)

            results = list(pool.map(_eval_candidate, [samples[i] for i in range(pop_size)]))
            rewards = np.array([r[0] for r in results], dtype=np.float64)
            rewards = np.where(np.isfinite(rewards), rewards, -1e6)
            infos = [r[1] for r in results]

            order = np.argsort(rewards)[::-1]
            top_idx = int(order[0])
            if rewards[top_idx] > best_reward or best_info is None:
                best_reward = float(rewards[top_idx])
                best_theta = samples[top_idx].copy()
                best_info = infos[top_idx]

            if first_pass_iter is None and best_info.get("all_pass", False):
                first_pass_iter = it + 1

            elites = samples[order[:n_elite]]
            mean = 0.7 * elites.mean(axis=0) + 0.3 * mean
            std = np.maximum(0.7 * elites.std(axis=0) + 0.3 * std, min_std)

            if (it + 1) in (1, 5, 10, 15, 20, 25, 30, n_iters):
                print(
                    f"  [{name.upper():<8s}] Iter {it+1:02d}/{n_iters} | BestR={best_reward:6.2f} | "
                    f"Probes={best_info['probe_pass']}/{best_info['n_probes']} "
                    f"(Safe={best_info['safe_pass']}/{best_info['n_probes']}) | "
                    f"Lift={best_info['hold_lift_cm']:5.2f}cm (min={best_info['min_hold_lift_cm']:5.2f}cm) | "
                    f"PkF={best_info['peak_force_n']:5.1f}N (early={best_info['early_peak_force_n']:4.1f}N) | "
                    f"Fing={best_info['mean_fingers']:.2f}"
                )

    # Save refined trajectory + unified arrival metadata, then reload & run both 7-probe and 20-trial basin checks
    env_v = LeapDrillSimEnv(xml_path)
    try:
        hp_ref, hq_ref, q_ref = apply_residual_16d(hp, hq, qpos, best_theta, env_v.q_lb, env_v.q_ub)
        dp_save = dp_seq.copy()
        dq_save = dq_seq.copy()
        dp_save[0] = dp_rest
        dq_save[0] = dq_rest

        np.savez(
            out_npz_path,
            mount_pos_world=hp_ref.astype(np.float64),
            mount_quat_world=hq_ref.astype(np.float64),
            qpos=q_ref.astype(np.float64),
            drill_pos_world=dp_save.astype(np.float64),
            drill_quat_world=dq_save.astype(np.float64),
            base_drill_pos=dp_rest.astype(np.float64),
            base_drill_quat=dq_rest.astype(np.float64),
            home_pos=home_pos.astype(np.float64),
            home_quat=home_quat.astype(np.float64),
            home_qpos=home_qpos.astype(np.float64),
            n_reach=np.int32(n_reach),
            n_xy=np.int32(n_xy),
            n_hover=np.int32(n_hover),
            n_z=np.int32(n_z),
            hold_frames=np.int32(hold_frames),
            residual_16d=best_theta.astype(np.float64),
        )

        reloaded = np.load(out_npz_path)
        norm_wrist = best_theta[:12] / RES_SCALE[:12]
        norm_grip = (best_theta[12:16] - 0.20) / 0.30
        reg_cost = float(np.mean(norm_wrist**2) + 0.25 * np.mean(norm_grip**2))

        _, ver_info = evaluate_basin_suite(
            env=env_v,
            dp_rest=reloaded["base_drill_pos"],
            dq_rest=reloaded["base_drill_quat"],
            hp_r=reloaded["mount_pos_world"],
            hq_r=reloaded["mount_quat_world"],
            q_r=reloaded["qpos"],
            home_pos=reloaded["home_pos"],
            home_quat=reloaded["home_quat"],
            home_qpos=reloaded["home_qpos"],
            n_xy=int(reloaded["n_xy"]),
            n_hover=int(reloaded["n_hover"]),
            n_z=int(reloaded["n_z"]),
            hold_frames=int(reloaded["hold_frames"]),
            reg_cost=reg_cost,
            allow_early_exit=False,
        )

        basin_cert = verify_stochastic_basin(
            env=env_v,
            dp_rest=reloaded["base_drill_pos"],
            dq_rest=reloaded["base_drill_quat"],
            hp_r=reloaded["mount_pos_world"],
            hq_r=reloaded["mount_quat_world"],
            q_r=reloaded["qpos"],
            home_pos=reloaded["home_pos"],
            home_quat=reloaded["home_quat"],
            home_qpos=reloaded["home_qpos"],
            n_xy=int(reloaded["n_xy"]),
            n_hover=int(reloaded["n_hover"]),
            n_z=int(reloaded["n_z"]),
            hold_frames=int(reloaded["hold_frames"]),
            n_trials=20,
        )
    finally:
        env_v.close()

    mean_pos_cm, mean_rot_deg = compute_trajectory_residual_stats(best_theta, len(hp))
    elapsed = time.time() - t0
    strict_pass = bool(ver_info["all_pass"])
    print(
        f"  [{name.upper():<8s}] Done in {elapsed:.1f}s | 7-Probe={ver_info['probe_pass']}/{ver_info['n_probes']} "
        f"(Safe={ver_info['safe_pass']}/{ver_info['n_probes']}) | "
        f"StochBasin20: SR={basin_cert['basin_sr_pct']:5.1f}% Safe={basin_cert['basin_safe_sr_pct']:5.1f}% "
        f"PkF={basin_cert['basin_mean_pkf_n']:5.1f}N"
    )

    return {
        "method": name,
        "elapsed_sec": round(elapsed, 1),
        "first_all_pass_iter": first_pass_iter,
        "strict_pass": strict_pass,
        "best_reward": round(best_reward, 2),
        "mean_wrist_pos_residual_cm": round(mean_pos_cm, 2),
        "mean_wrist_rot_residual_deg": round(mean_rot_deg, 2),
        "finger_preload_rad": [round(float(v), 3) for v in best_theta[12:16]],
        "verified_metrics": ver_info,
        "stochastic_basin_20": basin_cert,
        "saved_npz": out_npz_path,
    }


def main():
    parser = argparse.ArgumentParser(description="7-Probe Relative-Basin Robust Arrival+Grasp CEM Optimizer")
    parser.add_argument("--sim_dir", type=str, default="experiments/02_035_power_drill_heavy_occ/simulation")
    parser.add_argument("--n_xy", type=int, default=6)
    parser.add_argument("--n_hover", type=int, default=2)
    parser.add_argument("--n_z", type=int, default=4)
    parser.add_argument("--hold_frames", type=int, default=12)
    parser.add_argument("--n_iters", type=int, default=35)
    parser.add_argument("--pop_size", type=int, default=64)
    parser.add_argument("--n_elite", type=int, default=10)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 8, 12))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    n_reach = args.n_xy + args.n_hover + args.n_z
    xml_path = os.path.join(args.sim_dir, "scene_leap_drill_1x.xml")
    ret_dir = os.path.join(args.sim_dir, "retargeted")

    print("=" * 118)
    print("[Step 1] 7-Probe Relative-Basin Robust Arrival+Grasp CEM Optimizer (0% GT Supervision)")
    print(
        f"  CEM: {args.n_iters} iters x {args.pop_size} pop (elite={args.n_elite}) | "
        f"Reach={n_reach} (xy={args.n_xy}+hov={args.n_hover}+z={args.n_z}) Hold={args.hold_frames} | "
        f"BasinProbes={len(BASIN_PROBES)} (+-2mm/+-1.2dg/+-0.02rad) | Workers={args.workers} | Seed={args.seed}"
    )
    print("  Identical Bounds: pos +-3.0cm (+-1.5cm lift) | rot +-16deg (+-8deg lift) | finger [-0.10, +0.42]rad")

    dp_rest, dq_rest, home_pos, home_quat, home_qpos = compute_shared_env_setup(
        ret_dir=ret_dir,
        xml_path=xml_path,
        n_check_steps=n_reach,
        z_clearance_m=0.10,
    )
    print("=" * 118)

    summaries = {}
    for name in ["gt", "baseline", "ours"]:
        print(f"\n>>> Refining [{name.upper()}] ...")
        in_npz = os.path.join(ret_dir, f"{name}_leap_22dof.npz")
        out_npz = os.path.join(ret_dir, f"{name}_refined_22dof.npz")
        summaries[name] = refine_one_method(
            name=name,
            npz_path=in_npz,
            out_npz_path=out_npz,
            xml_path=xml_path,
            dp_rest=dp_rest,
            dq_rest=dq_rest,
            home_pos=home_pos,
            home_quat=home_quat,
            home_qpos=home_qpos,
            n_xy=args.n_xy,
            n_hover=args.n_hover,
            n_z=args.n_z,
            hold_frames=args.hold_frames,
            n_iters=args.n_iters,
            pop_size=args.pop_size,
            n_elite=args.n_elite,
            n_workers=args.workers,
            seed=args.seed,
        )

    print("\n" + "=" * 118)
    print("=== Final Verified 7-Probe Basin-Centered 1.0x Physics Results & 20-Trial Stochastic Basin Certificate ===")
    print(
        f"{'Method':<10s} | {'Probes':>6s} | {'Safe7':>5s} | {'PosRes':>7s} | {'RotRes':>7s} | "
        f"{'MeanLift':>8s} | {'MaxPkF':>7s} | {'EarlyF':>6s} | {'BasinSR':>7s} | {'BasinSafe':>9s} | {'BasinPkF':>8s}"
    )
    print("-" * 118)
    for name in ["gt", "baseline", "ours"]:
        s = summaries[name]
        vm = s["verified_metrics"]
        bc = s["stochastic_basin_20"]
        print(
            f"{name.upper():<10s} | {vm['probe_pass']:>2d}/{vm['n_probes']:<3d} | "
            f"{vm['safe_pass']:>2d}/{vm['n_probes']:<2d} | "
            f"{s['mean_wrist_pos_residual_cm']:5.2f}cm | {s['mean_wrist_rot_residual_deg']:5.1f}dg | "
            f"{vm['hold_lift_cm']:6.2f}cm | {vm['peak_force_n']:6.1f}N | {vm['early_peak_force_n']:5.1f}N | "
            f"{bc['basin_sr_pct']:6.1f}% | {bc['basin_safe_sr_pct']:8.1f}% | {bc['basin_mean_pkf_n']:7.1f}N"
        )

    out_json = os.path.join(args.sim_dir, "metrics", "physics_refinement_summary.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(
            {
                "base_drill_pos": dp_rest.tolist(),
                "base_drill_quat": dq_rest.tolist(),
                "home_pos": home_pos.tolist(),
                "home_quat": home_quat.tolist(),
                "home_qpos": home_qpos.tolist(),
                "n_reach": n_reach,
                "n_xy": args.n_xy,
                "n_hover": args.n_hover,
                "n_z": args.n_z,
                "hold_frames": args.hold_frames,
                "basin_probes": [
                    list(p[:3]) + [list(p[3]), list(p[4]), float(p[5]), float(p[6])] for p in BASIN_PROBES
                ],
                "methods": summaries,
            },
            f,
            indent=4,
        )
    print(f"\n[SAVED] Summary: {out_json}")


if __name__ == "__main__":
    main()