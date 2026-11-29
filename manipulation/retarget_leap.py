"""
Phase 2 - Module 1 (V2 - Sim2Real 1.0x):
Joint 22-DoF Bounded Numerical IK Retargeting (6-DoF Wrist + 16-DoF Left LEAP Hand)
operating in 1.0x real-world physical meters (ZERO object or hand scaling).

Outputs:
  - 6-DoF world wrist mount trajectory + 16-DoF LEAP joint trajectory (strictly within motor limits)
  - 25-D Diffusion Policy action vectors: [wrist_pos(3), wrist_rot6d(6), leap_qpos(16)]
    strictly following Diffusion Policy Appendix A.2 (Zhou et al. 2019 6D rotation)
  - Object-centric relative wrist trajectory in the F00 drill frame (for Phase 2.3 MimicGen-style augmentation)
"""

import argparse
import glob
import json
import os
import yaml
import mujoco
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


# Standard MANO / DexYCB 21-joint indices
MANO_FINGERS = {
    "if": {"base": 5, "mid": 6, "dip": 7, "tip": 8},
    "mf": {"base": 9, "mid": 10, "dip": 11, "tip": 12},
    "rf": {"base": 13, "mid": 14, "dip": 15, "tip": 16},
    "th": {"base": 1, "mid": 2, "dip": 3, "tip": 4},
}

LEAP_BODIES = {
    "if": {"base": "if_bs", "mid": "if_md", "distal": "if_ds"},
    "mf": {"base": "mf_bs", "mid": "mf_md", "distal": "mf_ds"},
    "rf": {"base": "rf_bs", "mid": "rf_md", "distal": "rf_ds"},
    "th": {"base": "th_mp", "mid": "th_px", "distal": "th_ds"},
}
FINGER_ORDER = ["if", "mf", "rf", "th"]


def load_world_from_cam(extrinsics_yml: str, cam_serial: str) -> np.ndarray:
    """Compute 4x4 transform T_world_cam mapping camera coords to gravity-aligned table frame (Z=0)."""
    with open(extrinsics_yml, "r") as f:
        data = yaml.load(f, Loader=yaml.Loader)["extrinsics"]
    T_master_tag = np.vstack([np.array(data["apriltag"], dtype=np.float64).reshape(3, 4), [0, 0, 0, 1]])
    T_master_cam = np.vstack([np.array(data[cam_serial], dtype=np.float64).reshape(3, 4), [0, 0, 0, 1]])
    return np.linalg.inv(T_master_tag) @ T_master_cam


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply 4x4 rigid transform to points of shape (..., 3)."""
    return pts @ T[:3, :3].T + T[:3, 3]


def mat_to_mj_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to MuJoCo quaternion [w, x, y, z]."""
    q_xyzw = Rotation.from_matrix(R).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def mat_to_rot6d(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to continuous 6D representation [col0, col1] (Zhou et al. 2019)."""
    return np.concatenate([R[:, 0], R[:, 1]], axis=0)


def rot6d_to_mat(r6: np.ndarray) -> np.ndarray:
    """Recover orthonormal 3x3 rotation matrix from 6D representation via Gram-Schmidt."""
    a1 = r6[:3]
    a2 = r6[3:6]
    b1 = a1 / (np.linalg.norm(a1) + 1e-9)
    b2 = a2 - np.dot(b1, a2) * b1
    b2 = b2 / (np.linalg.norm(b2) + 1e-9)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=1)


def compute_left_palm_frame(j3d_world: np.ndarray):
    """
    Construct orthonormal left-hand palm frame aligned with LEAP Hand left_hand.xml (verified chirality +0.85):
      +X: wrist(0) -> middle MCP(9) (finger extension direction)
      +Y: ring MCP(13) -> index MCP(5) (toward thumb side on left hand)
      +Z: (+X) x (+Y) (inner palm normal / finger curling direction)
    """
    origin = j3d_world[9].copy()
    ex = j3d_world[9] - j3d_world[0]
    ex = ex / (np.linalg.norm(ex) + 1e-9)

    vy = j3d_world[5] - j3d_world[13]
    ez = np.cross(ex, vy)
    ez = ez / (np.linalg.norm(ez) + 1e-9)
    ey = np.cross(ez, ex)
    ey = ey / (np.linalg.norm(ey) + 1e-9)

    R = np.stack([ex, ey, ez], axis=1)
    return origin, R


class LeapHand22DoFRetargeter:
    """
    Joint 22-DoF (6-DoF wrist SE(3) + 16-DoF finger joints) bounded IK retargeter
    for 1.0x Left LEAP Hand in 1.0x real-world coordinates.
    """

    def __init__(self, xml_path: str):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        assert self.model.nq == 16, f"Expected 16-DoF LEAP Hand, got nq={self.model.nq}"

        self.q_lb = self.model.jnt_range[:, 0].astype(np.float64)
        self.q_ub = self.model.jnt_range[:, 1].astype(np.float64)
        self.q_mid = 0.5 * (self.q_lb + self.q_ub)

        # Verify left-hand chirality automatically to prevent left/right XML mismatch
        self.data.qpos[:] = 0.0
        mujoco.mj_kinematics(self.model, self.data)
        ex = self.data.body("if_ds").xpos - self.data.body("if_bs").xpos
        ey = self.data.body("if_bs").xpos - self.data.body("rf_bs").xpos
        p0 = self.data.body("if_ds").xpos.copy()
        self.data.qpos[[0, 2, 3]] = 0.7
        mujoco.mj_kinematics(self.model, self.data)
        curl = self.data.body("if_ds").xpos - p0
        chi = float(np.dot(np.cross(ex, ey), curl) / (np.linalg.norm(ex) * np.linalg.norm(ey) * np.linalg.norm(curl)))
        assert chi > 0.5, f"Chirality check failed (chi={chi:.3f}): expected LEFT LEAP Hand XML!"

        # Reset to zero pose to locate palm pivot (mf_bs) and exact distal fingertip pad geoms
        self.data.qpos[:] = 0.0
        mujoco.mj_kinematics(self.model, self.data)
        self.mf_base_native = self.data.body("mf_bs").xpos.copy()

        self.base_bid = {}
        self.mid_bid = {}
        self.tip_gid = {}
        for f in FINGER_ORDER:
            self.base_bid[f] = self.model.body(LEAP_BODIES[f]["base"]).id
            self.mid_bid[f] = self.model.body(LEAP_BODIES[f]["mid"]).id
            dist_bid = self.model.body(LEAP_BODIES[f]["distal"]).id
            dist_origin = self.data.body(LEAP_BODIES[f]["distal"]).xpos.copy()
            cand_gids = [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == dist_bid]
            self.tip_gid[f] = max(
                cand_gids, key=lambda g: float(np.linalg.norm(self.data.geom_xpos[g] - dist_origin))
            )

    def fk_native(self, q: np.ndarray):
        """Evaluate exact MuJoCo FK in native left_hand.xml frame."""
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        bases = np.stack([self.data.xpos[self.base_bid[f]] for f in FINGER_ORDER], axis=0)
        mids = np.stack([self.data.xpos[self.mid_bid[f]] for f in FINGER_ORDER], axis=0)
        tips = np.stack([self.data.geom_xpos[self.tip_gid[f]] for f in FINGER_ORDER], axis=0)
        return bases, mids, tips

    def retarget_sequence(
        self,
        j3d_world: np.ndarray,
        w_tip: float = 1.0,
        w_dir: float = 0.012,
        w_rot: float = 0.020,
        w_pos: float = 0.030,
        w_smooth_pos: float = 0.10,
        w_smooth_rot: float = 0.015,
        w_smooth_q: float = 0.008,
        w_reg_q: float = 0.0015,
    ):
        """
        Solve decoupled bounded 22-DoF joint wrist-finger IK across all T frames in 1.0x world meters.
        Rotation is pivoted at mf_base_native (palm knuckle center) so dp is pure physical palm shift.
        """
        T = j3d_world.shape[0]
        qpos_seq = np.zeros((T, 16), dtype=np.float64)
        palm_center_seq = np.zeros((T, 3), dtype=np.float64)
        mount_pos_seq = np.zeros((T, 3), dtype=np.float64)
        mount_quat_seq = np.zeros((T, 4), dtype=np.float64)
        mount_rot6d_seq = np.zeros((T, 6), dtype=np.float64)
        tips_world_seq = np.zeros((T, 4, 3), dtype=np.float64)
        tip_match_err_mm = np.zeros(T, dtype=np.float64)
        wrist_shift_cm = np.zeros(T, dtype=np.float64)

        dp_lim = 0.12   # max +-12 cm pure palm-center shift to compensate 1.5x finger length
        drv_lim = 0.50  # max +-28.6 deg palm orientation adjustment
        lb = np.concatenate([[-dp_lim] * 3, [-drv_lim] * 3, self.q_lb])
        ub = np.concatenate([[dp_lim] * 3, [drv_lim] * 3, self.q_ub])

        pc_prev = None
        R_prev = None
        q_prev = np.clip(np.zeros(16, dtype=np.float64), self.q_lb, self.q_ub)

        for t in range(T):
            origin_w, R0 = compute_left_palm_frame(j3d_world[t])

            # Target 1.0x world-space human fingertip positions and proximal finger directions
            h_tips = np.stack([j3d_world[t, MANO_FINGERS[f]["tip"]] for f in FINGER_ORDER], axis=0)
            h_dirs = []
            for f in FINGER_ORDER:
                v = j3d_world[t, MANO_FINGERS[f]["mid"]] - j3d_world[t, MANO_FINGERS[f]["base"]]
                h_dirs.append(v / (np.linalg.norm(v) + 1e-9))
            h_dirs = np.stack(h_dirs, axis=0)

            # Warm start strictly inside bounds from previous solved world pose
            if t == 0:
                x0 = np.concatenate([np.zeros(6), q_prev])
            else:
                dp_init = np.clip(pc_prev - origin_w, -dp_lim + 1e-3, dp_lim - 1e-3)
                drv_init = np.clip(
                    Rotation.from_matrix(R0.T @ R_prev).as_rotvec(), -drv_lim + 1e-3, drv_lim - 1e-3
                )
                x0 = np.concatenate([dp_init, drv_init, q_prev])

            R_prev_T = R_prev.T if R_prev is not None else None

            def residual_fn(x):
                dp, drv, q = x[:3], x[3:6], x[6:]
                R = R0 @ Rotation.from_rotvec(drv).as_matrix()
                pc = origin_w + dp  # decoupled palm knuckle center in world frame

                bases_n, mids_n, tips_n = self.fk_native(q)
                l_tips = pc + (tips_n - self.mf_base_native) @ R.T

                # Proximal-to-mid unit directions in world frame
                d_n = mids_n - bases_n
                d_n = d_n / (np.linalg.norm(d_n, axis=-1, keepdims=True) + 1e-9)
                l_dirs = d_n @ R.T

                res = [
                    w_tip * (l_tips - h_tips).ravel(),
                    w_dir * (l_dirs - h_dirs).ravel(),
                    w_rot * drv,
                    w_pos * dp,
                    w_reg_q * (q - self.q_mid),
                ]
                if t > 0:
                    dR = R_prev_T @ R
                    drot_vec = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
                    res.append(w_smooth_pos * (pc - pc_prev))
                    res.append(w_smooth_rot * drot_vec)
                    res.append(w_smooth_q * (q - q_prev))
                return np.concatenate(res)

            sol = least_squares(
                residual_fn,
                x0=x0,
                bounds=(lb, ub),
                method="trf",
                ftol=1e-5,
                xtol=1e-5,
                max_nfev=150,
            )
            dp_opt, drv_opt, q_opt = sol.x[:3], sol.x[3:6], np.clip(sol.x[6:], self.q_lb, self.q_ub)
            assert np.all(q_opt >= self.q_lb - 1e-6) and np.all(q_opt <= self.q_ub + 1e-6)

            R_opt = R0 @ Rotation.from_rotvec(drv_opt).as_matrix()
            pc_opt = origin_w + dp_opt
            # Recover exact MuJoCo wrapper pose mapping left_hand.xml native frame -> world frame
            mp_opt = pc_opt - R_opt @ self.mf_base_native

            # Verify 6D rotation roundtrip accuracy
            r6 = mat_to_rot6d(R_opt)
            assert np.abs(rot6d_to_mat(r6) - R_opt).max() < 1e-5

            _, _, tips_n = self.fk_native(q_opt)
            l_tips = mp_opt + tips_n @ R_opt.T

            qpos_seq[t] = q_opt
            palm_center_seq[t] = pc_opt
            mount_pos_seq[t] = mp_opt
            mount_quat_seq[t] = mat_to_mj_quat(R_opt)
            mount_rot6d_seq[t] = r6
            tips_world_seq[t] = l_tips
            tip_match_err_mm[t] = float(np.linalg.norm(l_tips - h_tips, axis=-1).mean() * 1000.0)
            wrist_shift_cm[t] = float(np.linalg.norm(dp_opt) * 100.0)

            pc_prev = pc_opt.copy()
            R_prev = R_opt.copy()
            q_prev = q_opt.copy()

        # Pack 25D Diffusion Policy action space: [mount_pos(3), mount_rot6d(6), leap_qpos(16)]
        action_25d = np.concatenate([mount_pos_seq, mount_rot6d_seq, qpos_seq], axis=-1)

        return {
            "qpos": qpos_seq.astype(np.float32),
            "palm_center_world": palm_center_seq.astype(np.float32),
            "mount_pos_world": mount_pos_seq.astype(np.float32),
            "mount_quat_world": mount_quat_seq.astype(np.float32),
            "mount_rot6d_world": mount_rot6d_seq.astype(np.float32),
            "action_25d_world": action_25d.astype(np.float32),
            "tips_world": tips_world_seq.astype(np.float32),
            "ik_tip_match_mm": tip_match_err_mm.astype(np.float32),
            "wrist_shift_cm": wrist_shift_cm.astype(np.float32),
        }


def compute_object_centric_poses(mount_pos_w, mount_quat_w, drill_pos_0, drill_quat_0):
    """Express 6-DoF hand mount trajectory in the F00 drill body frame for object-centric augmentation."""
    R_d0 = Rotation.from_quat([drill_quat_0[1], drill_quat_0[2], drill_quat_0[3], drill_quat_0[0]]).as_matrix()
    T_d0 = np.eye(4)
    T_d0[:3, :3] = R_d0
    T_d0[:3, 3] = drill_pos_0
    T_d0_inv = np.linalg.inv(T_d0)

    T = len(mount_pos_w)
    rel_pos = np.zeros((T, 3), dtype=np.float32)
    rel_quat = np.zeros((T, 4), dtype=np.float32)
    rel_rot6d = np.zeros((T, 6), dtype=np.float32)
    for t in range(T):
        qh = mount_quat_w[t]
        Rh = Rotation.from_quat([qh[1], qh[2], qh[3], qh[0]]).as_matrix()
        Th = np.eye(4)
        Th[:3, :3] = Rh
        Th[:3, 3] = mount_pos_w[t]
        T_rel = T_d0_inv @ Th
        rel_pos[t] = T_rel[:3, 3]
        rel_quat[t] = mat_to_mj_quat(T_rel[:3, :3])
        rel_rot6d[t] = mat_to_rot6d(T_rel[:3, :3])
    return rel_pos, rel_quat, rel_rot6d


def main():
    parser = argparse.ArgumentParser(description="22-DoF 1.0x Sim2Real Bounded IK Retargeting: MANO -> Left LEAP Hand")
    parser.add_argument("--data_dir", type=str, default="./data/dexycb_035_power_drill")
    parser.add_argument("--results_dir", type=str, default="experiments/02_035_power_drill_heavy_occ/results")
    parser.add_argument("--labels_dir", type=str, default="data/clean_heavy_occ_candidates/20200813_154335_035_power_drill")
    parser.add_argument("--extrinsics_yml", type=str, default="data/dexycb_data/calibration/extrinsics_20200813_100608/extrinsics.yml")
    parser.add_argument("--cam_serial", type=str, default="841412060263")
    parser.add_argument("--leap_xml", type=str, default="assets/leap_hand/left_hand.xml")
    parser.add_argument("--out_dir", type=str, default="experiments/02_035_power_drill_heavy_occ/simulation/retargeted")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Load world transform, real 1.0x drill 6D poses, and human 3D joints
    T_wc = load_world_from_cam(args.extrinsics_yml, args.cam_serial)
    gt_cam = torch.load(os.path.join(args.data_dir, "eval_gt.pt"), map_location="cpu", weights_only=False)["joint_3d"].numpy().astype(np.float64)
    base_cam_raw = np.load(os.path.join(args.results_dir, "baseline_joints_3d.npy")).astype(np.float64)
    ours_cam_raw = np.load(os.path.join(args.results_dir, "ours_joints_3d.npy")).astype(np.float64)

    # Remove ONLY monocular virtual focal-length (f=5000) wrist depth bias identically for Baseline & Ours
    base_cam_metric = (base_cam_raw - base_cam_raw[:, 0:1, :]) + gt_cam[:, 0:1, :]
    ours_cam_metric = (ours_cam_raw - ours_cam_raw[:, 0:1, :]) + gt_cam[:, 0:1, :]

    gt_world = transform_points(T_wc, gt_cam)
    base_world = transform_points(T_wc, base_cam_metric)
    ours_world = transform_points(T_wc, ours_cam_metric)

    label_files = sorted(glob.glob(os.path.join(args.labels_dir, "labels_*.npz")))
    assert len(label_files) == len(gt_cam), f"Label count mismatch: {len(label_files)} vs {len(gt_cam)}"
    drill_pos_w = np.zeros((len(label_files), 3), dtype=np.float32)
    drill_quat_w = np.zeros((len(label_files), 4), dtype=np.float32)
    for t, lf in enumerate(label_files):
        pose_y = np.load(lf)["pose_y"][1]  # ycb_grasp_ind = 1 -> 035_power_drill
        T_w_obj = T_wc @ np.vstack([pose_y.astype(np.float64), [0, 0, 0, 1]])
        drill_pos_w[t] = T_w_obj[:3, 3]
        drill_quat_w[t] = mat_to_mj_quat(T_w_obj[:3, :3])

    # 2. Run 22-DoF 1.0x Retargeting on GT, Baseline, and Ours with identical solver settings
    retargeter = LeapHand22DoFRetargeter(args.leap_xml)
    print("=" * 84)
    print("[Phase 2 - Module 1] 1.0x Sim2Real 22-DoF Joint IK (6-DoF Wrist + 16-DoF Left LEAP)")
    print("  Scale: 1.0x Real Power Drill + 1.0x Official LEAP Hand (Zero Object Scaling)")
    print("=" * 84)

    outputs = {}
    for name, j_w in [("gt", gt_world), ("baseline", base_world), ("ours", ours_world)]:
        res = retargeter.retarget_sequence(j_w)
        rel_pos, rel_quat, rel_rot6d = compute_object_centric_poses(
            res["mount_pos_world"], res["mount_quat_world"], drill_pos_w[0], drill_quat_w[0]
        )
        res["drill_pos_world"] = drill_pos_w
        res["drill_quat_world"] = drill_quat_w
        res["rel_pos_in_drill0"] = rel_pos
        res["rel_quat_in_drill0"] = rel_quat
        res["rel_rot6d_in_drill0"] = rel_rot6d

        out_path = os.path.join(args.out_dir, f"{name}_leap_22dof.npz")
        np.savez(out_path, **res)
        outputs[name] = res

        dq_max = float(np.abs(np.diff(res["qpos"], axis=0)).max())
        dp_max_cm = float(np.linalg.norm(np.diff(res["palm_center_world"], axis=0), axis=-1).max() * 100.0)
        print(
            f"  [{name.upper():>8s}] Tip Match: {res['ik_tip_match_mm'].mean():4.2f} mm | "
            f"Palm Shift: {res['wrist_shift_cm'].mean():4.2f} cm | "
            f"Max |dq|: {dq_max:.3f} rad | Max |dp|: {dp_max_cm:.2f} cm"
        )

    # 3. Quantitative Robot-Space Tracking Comparison (1.0x World Fingertips & 16-DoF Joints)
    q_gt, q_base, q_ours = outputs["gt"]["qpos"], outputs["baseline"]["qpos"], outputs["ours"]["qpos"]
    t_gt, t_base, t_ours = outputs["gt"]["tips_world"], outputs["baseline"]["tips_world"], outputs["ours"]["tips_world"]

    jnt_err_base = np.degrees(np.abs(q_base - q_gt)).mean(axis=1)
    jnt_err_ours = np.degrees(np.abs(q_ours - q_gt)).mean(axis=1)
    tip_err_base = np.linalg.norm(t_base - t_gt, axis=-1).mean(axis=1) * 1000.0
    tip_err_ours = np.linalg.norm(t_ours - t_gt, axis=-1).mean(axis=1) * 1000.0

    segments = [
        ("All Frames (0-29)", slice(0, 30)),
        ("High-Occ (13-29)", slice(13, 30)),
        ("In-Air Grasp (21-28)", slice(21, 29)),
        ("Peak Occ (F23-F25)", slice(23, 26)),
    ]

    print("\n=== 1.0x World-Space Robot Tracking Error (Baseline vs. Ours against GT-LEAP) ===")
    print(f"{'Segment':<22s} | {'16-DoF Jnt MAE (deg)':^26s} | {'1.0x World Tip Err (mm)':^26s}")
    print("-" * 84)
    summary = {}
    for label, sl in segments:
        jb, jo = float(jnt_err_base[sl].mean()), float(jnt_err_ours[sl].mean())
        tb, to = float(tip_err_base[sl].mean()), float(tip_err_ours[sl].mean())
        pct = (to - tb) / tb * 100.0
        print(f"{label:<22s} | {jb:6.2f} -> {jo:6.2f} ({jo-jb:+6.2f}) | {tb:6.2f} -> {to:6.2f} ({pct:+5.1f}%)")
        summary[label] = {
            "joint_mae_deg_base": round(jb, 2),
            "joint_mae_deg_ours": round(jo, 2),
            "joint_delta_deg": round(jo - jb, 2),
            "world_tip_err_mm_base": round(tb, 2),
            "world_tip_err_mm_ours": round(to, 2),
            "world_tip_gain_pct": round(pct, 1),
        }

    metrics_path = os.path.join(os.path.dirname(args.out_dir), "metrics", "retargeting_22dof_metrics.json")
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "mode": "22-DoF_1.0x_Sim2Real",
                "ik_tip_match_mm": {k: round(float(outputs[k]["ik_tip_match_mm"].mean()), 2) for k in outputs},
                "wrist_shift_cm": {k: round(float(outputs[k]["wrist_shift_cm"].mean()), 2) for k in outputs},
                "segments": summary,
            },
            f,
            indent=4,
        )
    print(f"\n[SUCCESS] Saved 22-DoF 1.0x retargeted trajectories and metrics to: {metrics_path}")


if __name__ == "__main__":
    main()