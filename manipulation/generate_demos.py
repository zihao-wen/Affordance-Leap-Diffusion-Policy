"""
Object-Centric SE(2) Demonstration Augmentation Engine for 22-DoF Dexterous Grasping.

Consumes the multi-pose robust end-to-end refined trajectories and shared setup
metadata (static-equilibrium drill pose + collision-free open-hand standby pose)
produced by refine_monocular_physics.py. Evaluates GT, Baseline, and Ours on an
identical suite of 200 randomized SE(2) table poses (dx, dy in +-8 cm, yaw in
+-20 deg) and exports physically verified (obs_34d, action_25d) position-control
datasets with continuous 6D wrist rotation representations.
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

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from manipulation.drill_sim_env import (
    LeapDrillSimEnv,
    mat_to_quat_wxyz,
    quat_wxyz_to_mat,
    quat_wxyz_to_rot6d,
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


def load_refined_bundle(ret_dir: str) -> tuple[dict, dict]:
    """Load refined trajectories and verify identical shared environment metadata."""
    shared = None
    trajs = {}
    for name in ["gt", "baseline", "ours"]:
        path = os.path.join(ret_dir, f"{name}_refined_22dof.npz")
        d = np.load(path)
        n_xy = int(d["n_xy"])
        n_hover = int(d["n_hover"])
        n_z = int(d["n_z"])
        n_reach = int(d["n_reach"])
        assert n_reach == n_xy + n_hover + n_z, f"Inconsistent reach split in {path}"
        assert n_xy >= 1 and n_z >= 2, f"Invalid arrival phase lengths in {path}"

        meta = {
            "base_drill_pos": d["base_drill_pos"].astype(np.float64),
            "base_drill_quat": d["base_drill_quat"].astype(np.float64),
            "home_pos": d["home_pos"].astype(np.float64),
            "home_quat": d["home_quat"].astype(np.float64),
            "home_qpos": d["home_qpos"].astype(np.float64),
            "n_reach": n_reach,
            "n_xy": n_xy,
            "n_hover": n_hover,
            "n_z": n_z,
            "hold_frames": int(d["hold_frames"]),
        }
        if shared is None:
            shared = meta
        else:
            assert np.allclose(meta["base_drill_pos"], shared["base_drill_pos"], atol=1e-6)
            assert quat_angle_deg(meta["base_drill_quat"], shared["base_drill_quat"]) < 1e-3
            assert np.allclose(meta["home_pos"], shared["home_pos"], atol=1e-6)
            assert quat_angle_deg(meta["home_quat"], shared["home_quat"]) < 1e-3
            assert np.allclose(meta["home_qpos"], shared["home_qpos"], atol=1e-6)
            assert (
                meta["n_reach"] == shared["n_reach"]
                and meta["n_xy"] == shared["n_xy"]
                and meta["n_hover"] == shared["n_hover"]
                and meta["n_z"] == shared["n_z"]
                and meta["hold_frames"] == shared["hold_frames"]
            )

        trajs[name] = (
            d["mount_pos_world"].astype(np.float64),
            d["mount_quat_world"].astype(np.float64),
            d["qpos"].astype(np.float64),
        )
    return shared, trajs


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


def _run_one_trial(task: tuple) -> dict:
    """
    Execute one randomized 53-step rollout (exact bit-for-bit parity with
    refine_monocular_physics.py) and record synchronized (obs_34d, action_25d)
    position-control transitions.
    """
    trial_idx, dx, dy, dyaw, jitter = task
    env = _W_ENV
    T = len(_W_HP)
    n_xy = _W_N_XY
    n_hover = _W_N_HOVER
    n_z = _W_N_Z
    n_reach = n_xy + n_hover + n_z
    hold_frames = _W_HOLD_FRAMES
    grasp_steps = T - 1
    ep_len = n_reach + grasp_steps + hold_frames

    dp_new, dq_new, hp_new, hq_new = transform_grasp_se2(_W_DP_REST, _W_DQ_REST, _W_HP, _W_HQ, dx, dy, dyaw)
    q_grasp_init = np.clip(_W_QPOS[0], env.q_lb, env.q_ub)

    # Start every episode from the shared fixed world standby pose (+ small jitter)
    hp_init = _W_HOME_POS + np.asarray(jitter, dtype=np.float64)
    hq_init = _W_HOME_QUAT.copy()
    q_open = np.clip(_W_HOME_QPOS, env.q_lb, env.q_ub)

    # Align entire quaternion sequence to standby hemisphere to avoid sign-flip jumps
    hq_use = -hq_new if np.dot(hq_init, hq_new[0]) < 0.0 else hq_new

    # Fixed overhead hover waypoint absorbs initial Z jitter and eliminates XY tracking lag
    hover_pos = np.array([hp_new[0, 0], hp_new[0, 1], float(_W_HOME_POS[2])], dtype=np.float64)

    env.reset(dp_new, dq_new, hp_init, hq_init, q_open)
    p0 = env.get_drill_pose()[0].copy()
    z0 = float(p0[2])

    ep_obs = np.zeros((ep_len, 34), dtype=np.float32)
    ep_act = np.zeros((ep_len, 25), dtype=np.float32)
    lifts_cm = []
    fingers_list = []
    reach_shift_cm = 0.0

    for k in range(ep_len):
        ep_obs[k] = env.get_state_obs()

        if k < n_xy:
            # Phase 1: High-clearance horizontal move + SLERP orientation (open hand)
            s_xy = 0.5 * (1.0 - np.cos(np.pi * (k + 1) / float(n_xy)))
            t_pos = (1.0 - s_xy) * hp_init + s_xy * hover_pos
            t_quat = quat_slerp_wxyz(hq_init, hq_use[0], s_xy)
            t_q = q_open
        elif k < n_xy + n_hover:
            # Phase 2: Overhead hover damping at nominal clearance height
            t_pos = hover_pos
            t_quat = hq_use[0]
            t_q = q_open
        elif k < n_reach:
            # Phase 3: Pure vertical SE(2)-invariant descent + late 2-step finger preshape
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
                t_q = np.clip((1.0 - b) * q_open + b * q_grasp_init, env.q_lb, env.q_ub)
        else:
            # Phase 4 & 5: 22-DoF grasp, lift (F01..F29), and mid-air gravity hold (F29)
            g_step = k - n_reach
            target_idx = min(g_step + 1, T - 1)
            t_pos = hp_new[target_idx]
            t_quat = hq_use[target_idx]
            t_q = np.clip(_W_QPOS[target_idx], env.q_lb, env.q_ub)

        ep_act[k] = np.concatenate([t_pos, quat_wxyz_to_rot6d(t_quat), t_q], axis=0).astype(np.float32)
        env.step_control(t_pos, t_quat, t_q, n_substeps=25)

        if not (np.all(np.isfinite(env.data.qpos)) and np.all(np.isfinite(env.data.qvel))):
            return {
                "trial_idx": trial_idx,
                "success": False,
                "fail_reason": "nan",
                "hold_lift_cm": -99.0,
                "reach_shift_cm": reach_shift_cm,
            }

        dp, _ = env.get_drill_pose()
        lifts_cm.append(float((dp[2] - z0) * 100.0))
        fingers_list.append(int(env.get_contact_telemetry()["n_fingers_contact"]))

        if k < n_reach:
            reach_shift_cm = max(reach_shift_cm, float(np.linalg.norm(dp[:2] - p0[:2]) * 100.0))

    hold_start = n_reach + grasp_steps
    hold_lift = float(lifts_cm[-1])
    min_hold_lift = float(min(lifts_cm[hold_start:])) if hold_start < len(lifts_cm) else hold_lift
    end_fingers = int(fingers_list[-1])
    drop_idx = max(hold_start, len(lifts_cm) - 4)
    end_drop = max(0.0, float(lifts_cm[drop_idx] - lifts_cm[-1]))

    reach_ok = bool(reach_shift_cm < 1.0)
    grasp_ok = bool(hold_lift >= 10.0 and min_hold_lift >= 9.0 and end_fingers >= 1 and end_drop < 1.0)
    success = bool(reach_ok and grasp_ok)

    fail_reason = "ok"
    if not reach_ok:
        fail_reason = "reach_hit"
    elif not grasp_ok:
        fail_reason = "grasp_fail"

    out = {
        "trial_idx": trial_idx,
        "success": success,
        "fail_reason": fail_reason,
        "hold_lift_cm": hold_lift,
        "reach_shift_cm": reach_shift_cm,
    }
    if success:
        out["obs"] = ep_obs
        out["actions"] = ep_act
        out["init_drill"] = np.concatenate([dp_new, dq_new]).astype(np.float32)
        out["init_hand"] = np.concatenate([hp_init, hq_init, q_open]).astype(np.float32)
        out["pose_se2"] = np.array([dx, dy, dyaw], dtype=np.float32)
    return out


def generate_for_method(
    name: str,
    shared: dict,
    hp: np.ndarray,
    hq: np.ndarray,
    qpos: np.ndarray,
    out_npz_path: str,
    xml_path: str,
    tasks: list,
    n_workers: int,
) -> dict:
    """Run parallel physics verification and export verified demos for one method."""
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(
            xml_path,
            shared["base_drill_pos"],
            shared["base_drill_quat"],
            hp,
            hq,
            qpos,
            shared["home_pos"],
            shared["home_quat"],
            shared["home_qpos"],
            shared["n_xy"],
            shared["n_hover"],
            shared["n_z"],
            shared["hold_frames"],
        ),
    ) as pool:
        results = list(pool.map(_run_one_trial, tasks))

    ok_res = [r for r in results if r["success"]]
    n_reach_hit = sum(1 for r in results if r["fail_reason"] == "reach_hit")
    n_grasp_fail = sum(1 for r in results if r["fail_reason"] == "grasp_fail")
    n_nan = sum(1 for r in results if r["fail_reason"] == "nan")
    n_total = len(tasks)
    n_ok = len(ok_res)
    sr = n_ok / max(n_total, 1) * 100.0

    all_lifts = [r["hold_lift_cm"] for r in results if r["fail_reason"] != "nan"]
    ok_lifts = [r["hold_lift_cm"] for r in ok_res]
    max_reach_shift = max((r["reach_shift_cm"] for r in results), default=0.0)
    mean_ok_lift = float(np.mean(ok_lifts)) if ok_lifts else 0.0
    mean_all_lift = float(np.mean(all_lifts)) if all_lifts else 0.0
    elapsed = time.time() - t0

    obs_shape, act_shape = [], []
    if n_ok > 0:
        obs_arr = np.stack([r["obs"] for r in ok_res], axis=0)
        act_arr = np.stack([r["actions"] for r in ok_res], axis=0)
        init_drill_arr = np.stack([r["init_drill"] for r in ok_res], axis=0)
        init_hand_arr = np.stack([r["init_hand"] for r in ok_res], axis=0)
        pose_se2_arr = np.stack([r["pose_se2"] for r in ok_res], axis=0)
        trial_ids = np.array([r["trial_idx"] for r in ok_res], dtype=np.int32)
        obs_shape, act_shape = list(obs_arr.shape), list(act_arr.shape)

        os.makedirs(os.path.dirname(out_npz_path), exist_ok=True)
        np.savez_compressed(
            out_npz_path,
            obs=obs_arr,
            actions=act_arr,
            init_drill=init_drill_arr,
            init_hand=init_hand_arr,
            pose_se2=pose_se2_arr,
            lifts_cm=np.array(ok_lifts, dtype=np.float32),
            trial_indices=trial_ids,
            base_drill_pos=shared["base_drill_pos"].astype(np.float32),
            base_drill_quat=shared["base_drill_quat"].astype(np.float32),
            home_pos=shared["home_pos"].astype(np.float32),
            home_quat=shared["home_quat"].astype(np.float32),
            home_qpos=shared["home_qpos"].astype(np.float32),
            n_reach=np.int32(shared["n_reach"]),
            n_xy=np.int32(shared["n_xy"]),
            n_hover=np.int32(shared["n_hover"]),
            n_z=np.int32(shared["n_z"]),
            hold_frames=np.int32(shared["hold_frames"]),
        )

    print(
        f"  [{name.upper():<8s}] Verified: {n_ok:3d}/{n_total} ({sr:5.1f}%) | "
        f"ReachHit={n_reach_hit:3d} GraspFail={n_grasp_fail:3d} NaN={n_nan:2d} | "
        f"MaxRShift={max_reach_shift:4.2f}cm | OkLift={mean_ok_lift:5.2f}cm "
        f"(All={mean_all_lift:5.2f}cm) | obs={tuple(obs_shape)} | {elapsed:4.1f}s"
    )
    return {
        "method": name,
        "n_trials": n_total,
        "n_success": n_ok,
        "n_reach_hit": n_reach_hit,
        "n_grasp_fail": n_grasp_fail,
        "n_nan": n_nan,
        "max_reach_shift_cm": round(float(max_reach_shift), 2),
        "yield_rate_pct": round(sr, 2),
        "mean_hold_lift_cm": round(mean_ok_lift, 2),
        "mean_all_lift_cm": round(mean_all_lift, 2),
        "obs_shape": obs_shape,
        "action_shape": act_shape,
        "saved_npz": out_npz_path if n_ok > 0 else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Object-Centric SE(2) Demonstration Augmentation Engine")
    parser.add_argument("--sim_dir", type=str, default="experiments/02_035_power_drill_heavy_occ/simulation")
    parser.add_argument("--n_trials", type=int, default=200, help="Shared randomized table poses per method")
    parser.add_argument("--xy_range", type=float, default=0.08, help="Random X/Y shift in meters (+-8cm)")
    parser.add_argument("--yaw_deg", type=float, default=20.0, help="Random Z-axis yaw in degrees (+-20deg)")
    parser.add_argument("--hand_jitter_m", type=float, default=0.003, help="Standby hand position jitter (+-3mm)")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 8, 12))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    xml_path = os.path.join(args.sim_dir, "scene_leap_drill_1x.xml")
    ret_dir = os.path.join(args.sim_dir, "retargeted")
    ds_dir = os.path.join(args.sim_dir, "datasets")
    os.makedirs(ds_dir, exist_ok=True)

    shared, trajs = load_refined_bundle(ret_dir)

    # Pre-generate one identical randomized SE(2) pose suite for strict single-variable parity
    rng = np.random.default_rng(args.seed)
    tasks = []
    for i in range(args.n_trials):
        dx = float(rng.uniform(-args.xy_range, args.xy_range))
        dy = float(rng.uniform(-args.xy_range, args.xy_range))
        dyaw = float(np.radians(rng.uniform(-args.yaw_deg, args.yaw_deg)))
        jitter = rng.uniform(-args.hand_jitter_m, args.hand_jitter_m, size=3).astype(np.float64)
        tasks.append((i, dx, dy, dyaw, jitter))

    print("=" * 116)
    print(f"[Step 2] Object-Centric SE(2) 1.0x Demonstration Augmentation ({args.n_trials}-Pose Hover-Damped Arrival + Grasp)")
    print(
        f"  Shared Suite: {args.n_trials} poses | dx,dy in +- {args.xy_range*100:.1f} cm | "
        f"yaw in +- {args.yaw_deg:.1f} deg | reach={shared['n_reach']} "
        f"(xy={shared['n_xy']}+hov={shared['n_hover']}+z={shared['n_z']}) | "
        f"hold={shared['hold_frames']} | Workers={args.workers}"
    )
    print(
        f"  Static Drill Pos: {np.round(shared['base_drill_pos'], 4).tolist()} | "
        f"Standby Home Pos: {np.round(shared['home_pos'], 4).tolist()}"
    )
    print("=" * 116)

    summary = {}
    for name in ["gt", "baseline", "ours"]:
        hp, hq, qpos = trajs[name]
        out_npz = os.path.join(ds_dir, f"demos_{name}_22dof.npz")
        summary[name] = generate_for_method(
            name=name,
            shared=shared,
            hp=hp,
            hq=hq,
            qpos=qpos,
            out_npz_path=out_npz,
            xml_path=xml_path,
            tasks=tasks,
            n_workers=args.workers,
        )

    meta_path = os.path.join(ds_dir, "demos_summary.json")
    with open(meta_path, "w") as f:
        json.dump(
            {
                "seed": args.seed,
                "xy_range_m": args.xy_range,
                "yaw_range_deg": args.yaw_deg,
                "hand_jitter_m": args.hand_jitter_m,
                "n_reach": shared["n_reach"],
                "n_xy": shared["n_xy"],
                "n_hover": shared["n_hover"],
                "n_z": shared["n_z"],
                "hold_frames": shared["hold_frames"],
                "base_drill_pos": shared["base_drill_pos"].tolist(),
                "base_drill_quat": shared["base_drill_quat"].tolist(),
                "home_pos": shared["home_pos"].tolist(),
                "home_quat": shared["home_quat"].tolist(),
                "home_qpos": shared["home_qpos"].tolist(),
                "methods": summary,
            },
            f,
            indent=4,
        )
    print(f"\n[SAVED] Dataset summary: {meta_path}")


if __name__ == "__main__":
    main()