import argparse
import glob
import json
import os
import tempfile
import cv2
import numpy as np
import torch
import trimesh
from ultralytics import SAM
from ultralytics.models.sam import SAM2VideoPredictor


def project_3d_to_2d(joints_3d: np.ndarray, focal_length: float, img_w: int, img_h: int) -> np.ndarray:
    """
    Project 3D hand joints in camera space (origin at optical center) onto 2D image pixels.
    """
    x = joints_3d[:, 0]
    y = joints_3d[:, 1]
    z = np.clip(joints_3d[:, 2], 1e-6, None)

    u = focal_length * (x / z) + img_w / 2.0
    v = focal_length * (y / z) + img_h / 2.0
    return np.stack([u, v], axis=-1).astype(np.float32)


def detect_self_occlusion_raycast(joints_3d: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> tuple:
    """
    Cast 3D rays from each joint toward the camera optical center (0, 0, 0).
    A joint is marked self-occluded if its ray intersects the hand surface >= 2 times
    strictly between the joint and the camera (exiting own finger + hitting another part).
    """
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    ray_origins = joints_3d.astype(np.float64)
    to_cam = -ray_origins
    cam_dists = np.linalg.norm(to_cam, axis=1)
    ray_dirs = to_cam / np.clip(cam_dists[:, None], 1e-8, None)

    locations, index_ray, _ = mesh.ray.intersects_location(
        ray_origins=ray_origins,
        ray_directions=ray_dirs,
        multiple_hits=True
    )

    num_joints = len(joints_3d)
    self_occ = np.zeros(num_joints, dtype=bool)
    hit_counts = np.zeros(num_joints, dtype=np.int32)

    for k in range(num_joints):
        mask_k = (index_ray == k)
        if not np.any(mask_k):
            continue

        pts_k = locations[mask_k]
        dists_k = np.linalg.norm(pts_k - ray_origins[k], axis=1)
        valid_dists = np.sort(dists_k[(dists_k > 1e-4) & (dists_k < cam_dists[k])])

        unique_hits = []
        for d in valid_dists:
            if not unique_hits or (d - unique_hits[-1]) > 5e-4:
                unique_hits.append(d)

        hit_counts[k] = len(unique_hits)
        if hit_counts[k] >= 2:
            self_occ[k] = True

    return self_occ, hit_counts


def segment_hand_mask_sam2_single(
    sam_model: SAM, img_path: str, hand_bbox: list, img_h: int, img_w: int, device: str
) -> np.ndarray:
    """Fallback single-frame SAM2 hand mask segmentation."""
    if not hand_bbox or len(hand_bbox) != 4 or any(v is None for v in hand_bbox):
        return np.zeros((img_h, img_w), dtype=np.uint8)

    x1 = float(np.clip(hand_bbox[0], 0, img_w - 1))
    y1 = float(np.clip(hand_bbox[1], 0, img_h - 1))
    x2 = float(np.clip(hand_bbox[2], 0, img_w - 1))
    y2 = float(np.clip(hand_bbox[3], 0, img_h - 1))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((img_h, img_w), dtype=np.uint8)

    results = sam_model.predict(
        source=img_path,
        bboxes=[[x1, y1, x2, y2]],
        device=device,
        verbose=False
    )

    if not results or results[0].masks is None or len(results[0].masks.data) == 0:
        return np.zeros((img_h, img_w), dtype=np.uint8)

    mask = results[0].masks.data[0].detach().cpu().numpy()
    if mask.shape != (img_h, img_w):
        mask = cv2.resize(mask.astype(np.float32), (img_w, img_h), interpolation=cv2.INTER_NEAREST)

    return (mask > 0.5).astype(np.uint8)


def segment_hand_masks_sam2_video(
    sam_weight_path: str,
    frame_paths: list,
    hand_bboxes: list,
    img_h: int,
    img_w: int,
    device: str,
) -> list:
    """
    Temporally coherent hand segmentation via SAM2VideoPredictor.
    Initializes memory bank on Frame 0 using the detected hand bbox and propagates across the sequence.
    """
    box0 = hand_bboxes[0]
    assert box0 is not None and len(box0) == 4, f"Invalid frame-0 hand bbox: {box0}"
    x1 = float(np.clip(box0[0], 0, img_w - 1))
    y1 = float(np.clip(box0[1], 0, img_h - 1))
    x2 = float(np.clip(box0[2], 0, img_w - 1))
    y2 = float(np.clip(box0[3], 0, img_h - 1))

    masks_out = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_vid = os.path.join(tmpdir, "sam2_input.mp4")
        writer = cv2.VideoWriter(tmp_vid, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (img_w, img_h))
        for p in frame_paths:
            img = cv2.imread(p)
            assert img is not None, f"Failed to read frame: {p}"
            writer.write(img)
        writer.release()

        overrides = dict(
            conf=0.25,
            task="segment",
            mode="predict",
            imgsz=1024,
            model=sam_weight_path,
            device=device,
            save=False,
            verbose=False,
        )
        predictor = SAM2VideoPredictor(overrides=overrides)
        for res in predictor(source=tmp_vid, bboxes=[[x1, y1, x2, y2]], stream=True):
            if res.masks is None or len(res.masks.data) == 0:
                masks_out.append(np.zeros((img_h, img_w), dtype=np.uint8))
                continue
            m = res.masks.data[0].detach().cpu().numpy()
            if m.shape != (img_h, img_w):
                m = cv2.resize(m.astype(np.float32), (img_w, img_h), interpolation=cv2.INTER_NEAREST)
            masks_out.append((m > 0.5).astype(np.uint8))

    assert len(masks_out) == len(frame_paths), (
        f"SAM2VideoPredictor frame count mismatch: got {len(masks_out)}, expected {len(frame_paths)}"
    )
    return masks_out


def detect_object_occlusion_mask(joints_2d: np.ndarray, hand_mask: np.ndarray) -> np.ndarray:
    """
    Mark a 2D projected joint as object-occluded if it falls outside the SAM2 hand mask.
    """
    img_h, img_w = hand_mask.shape
    num_joints = len(joints_2d)
    obj_occ = np.zeros(num_joints, dtype=bool)

    for k in range(num_joints):
        if not np.all(np.isfinite(joints_2d[k])):
            obj_occ[k] = True
            continue

        u = int(np.round(joints_2d[k, 0]))
        v = int(np.round(joints_2d[k, 1]))
        if u < 0 or u >= img_w or v < 0 or v >= img_h:
            obj_occ[k] = True
        elif hand_mask[v, u] == 0:
            obj_occ[k] = True

    return obj_occ


def classify_occlusion_level(num_occluded: int) -> str:
    if num_occluded <= 5:
        return "Low"
    if num_occluded <= 10:
        return "Medium"
    return "High"


def render_occlusion_overlay(
    img_bgr: np.ndarray,
    hand_mask: np.ndarray,
    joints_2d: np.ndarray,
    self_occ: np.ndarray,
    obj_occ: np.ndarray,
    frame_idx: int
) -> np.ndarray:
    """Render translucent hand mask with color-coded 2D joints."""
    vis = img_bgr.copy()
    img_h, img_w = vis.shape[:2]

    mask_bool = hand_mask.astype(bool)
    if np.any(mask_bool):
        purple = np.full_like(vis, (210, 110, 170), dtype=np.uint8)
        blended = cv2.addWeighted(vis, 0.55, purple, 0.45, 0)
        vis[mask_bool] = blended[mask_bool]

    for k in range(len(joints_2d)):
        if not np.all(np.isfinite(joints_2d[k])):
            continue

        u = int(np.round(joints_2d[k, 0]))
        v = int(np.round(joints_2d[k, 1]))
        if u < 0 or u >= img_w or v < 0 or v >= img_h:
            continue

        if obj_occ[k]:
            color = (0, 235, 255)   # Yellow: object occlusion
        elif self_occ[k]:
            color = (40, 40, 240)   # Red: self occlusion
        else:
            color = (60, 230, 60)   # Green: visible

        cv2.circle(vis, (u, v), 4, (0, 0, 0), -1, lineType=cv2.LINE_AA)
        cv2.circle(vis, (u, v), 3, color, -1, lineType=cv2.LINE_AA)

    num_vis = int(np.sum((~self_occ) & (~obj_occ)))
    num_occ = 21 - num_vis
    num_self = int(np.sum(self_occ))
    num_obj = int(np.sum(obj_occ))

    banner_w = min(370, img_w - 8)
    cv2.rectangle(vis, (8, 8), (banner_w, 66), (20, 20, 20), -1)
    cv2.putText(
        vis, f"F{frame_idx:02d} | Vis:{num_vis}/21 Occ:{num_occ} (S:{num_self} O:{num_obj})",
        (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA
    )
    cv2.circle(vis, (22, 52), 4, (60, 230, 60), -1)
    cv2.putText(vis, "Visible", (32, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.circle(vis, (105, 52), 4, (40, 40, 240), -1)
    cv2.putText(vis, "Self-occ", (115, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.circle(vis, (198, 52), 4, (0, 235, 255), -1)
    cv2.putText(vis, "Obj-occ", (208, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

    return vis


def main():
    parser = argparse.ArgumentParser(description="Dual-Criterion Occlusion Detection (Ray Casting + SAM2 Video)")
    parser.add_argument("--data_dir", default="./data/dexycb_035_power_drill")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--vis_dir", default="visualizations")
    parser.add_argument("--single_frame_sam2", action="store_true", help="Disable video tracking and use single-frame SAM2")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.vis_dir, exist_ok=True)

    mode_str = "Single-Frame SAM2" if args.single_frame_sam2 else "SAM2 Video Tracking"
    print("=" * 72)
    print(f"[Module 3] Dual-Criterion Occlusion Detection (3D Ray Casting + {mode_str})")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Hardware platform: {device}")

    mano_path = os.path.join(args.results_dir, "baseline_human_pose_mano.npy")
    hand_path = os.path.join(args.results_dir, "detected_hand_bboxes.json")
    assert os.path.exists(mano_path), f"Missing MANO baseline data: {mano_path}"
    assert os.path.exists(hand_path), f"Missing hand bounding boxes: {hand_path}"

    mano_data = np.load(mano_path, allow_pickle=True).item()
    joints_3d_all = mano_data["joints3d"]
    verts_all = mano_data["vertices"]
    faces = mano_data["faces"].astype(np.int32)
    scaled_focal = float(mano_data["scaled_focal"])
    assert scaled_focal > 0, f"Invalid focal length: {scaled_focal}"

    with open(hand_path, "r") as f:
        hand_data = json.load(f)
    hand_bboxes = hand_data["bboxes"] if isinstance(hand_data, dict) else hand_data

    frame_paths = sorted(glob.glob(os.path.join(args.data_dir, "frame_*.jpg")))
    num_frames = len(frame_paths)
    assert num_frames > 0, f"No input frames found in {args.data_dir}"
    assert num_frames == len(joints_3d_all), f"Frame/joints mismatch: {num_frames} vs {len(joints_3d_all)}"
    assert num_frames == len(verts_all), f"Frame/vertices mismatch: {num_frames} vs {len(verts_all)}"
    assert num_frames == len(hand_bboxes), f"Frame/bboxes mismatch: {num_frames} vs {len(hand_bboxes)}"

    sample_img = cv2.imread(frame_paths[0])
    img_h, img_w = sample_img.shape[:2]

    max_centroid_diff = float(np.max(np.linalg.norm(
        joints_3d_all.mean(axis=1) - verts_all.mean(axis=1), axis=1
    )))
    assert max_centroid_diff < 0.05, f"Coordinate mismatch: {max_centroid_diff:.4f} m"
    print(f"[INFO] Loaded {num_frames} frames ({img_w}x{img_h}) | scaled_focal={scaled_focal:.2f}")

    # 2. Run SAM2 Hand Segmentation (Video Tracking by default)
    sam_weight_path = "weights/sam2.1_b.pt"
    print(f"[INFO] Running {mode_str} with {sam_weight_path}...")
    if args.single_frame_sam2:
        sam_model = SAM(sam_weight_path)
        hand_masks = [
            segment_hand_mask_sam2_single(sam_model, p, hand_bboxes[t], img_h, img_w, device=device)
            for t, p in enumerate(frame_paths)
        ]
    else:
        hand_masks = segment_hand_masks_sam2_video(
            sam_weight_path, frame_paths, hand_bboxes, img_h, img_w, device=device
        )

    # 3. Run Frame-by-Frame Occlusion Detection
    vis_dir = os.path.join(args.vis_dir, "occlusion_vis")
    os.makedirs(vis_dir, exist_ok=True)
    vis_keyframes = {0, 10, 15, 20, 29}
    summary_panels = []

    visibility_mask_all = np.zeros((num_frames, 21), dtype=np.uint8)
    joints_2d_all = np.zeros((num_frames, 21, 2), dtype=np.float32)
    diagnostics_per_frame = []

    for t, img_path in enumerate(frame_paths):
        img_bgr = cv2.imread(img_path)
        self_occ, ray_hits = detect_self_occlusion_raycast(joints_3d_all[t], verts_all[t], faces)

        joints_2d = project_3d_to_2d(joints_3d_all[t], scaled_focal, img_w, img_h)
        joints_2d_all[t] = joints_2d
        hand_mask = hand_masks[t]
        obj_occ = detect_object_occlusion_mask(joints_2d, hand_mask)

        visible = (~self_occ) & (~obj_occ)
        visibility_mask_all[t] = visible.astype(np.uint8)

        num_vis = int(np.sum(visible))
        num_occ = 21 - num_vis
        level = classify_occlusion_level(num_occ)
        area_px = int(np.sum(hand_mask))

        diagnostics_per_frame.append({
            "frame_idx": t,
            "num_visible": num_vis,
            "num_occluded": num_occ,
            "occlusion_level": level,
            "self_occluded_joints": np.where(self_occ)[0].tolist(),
            "object_occluded_joints": np.where(obj_occ)[0].tolist(),
            "ray_hit_counts": ray_hits.tolist(),
            "sam2_mask_area_px": area_px,
        })

        if t in vis_keyframes or t % 5 == 0:
            print(
                f"  --> F{t:02d} | Vis:{num_vis:2d}/21 Occ:{num_occ:2d} "
                f"(Self:{int(np.sum(self_occ)):2d}, Obj:{int(np.sum(obj_occ)):2d}) "
                f"| Area:{area_px:4d} px | Level:{level}"
            )

        if t in vis_keyframes:
            overlay = render_occlusion_overlay(img_bgr, hand_mask, joints_2d, self_occ, obj_occ, t)
            cv2.imwrite(os.path.join(vis_dir, f"frame_{t:02d}_occlusion.jpg"), overlay)
            summary_panels.append(overlay)

    if summary_panels:
        cv2.imwrite(os.path.join(vis_dir, "occlusion_summary_grid.jpg"), np.concatenate(summary_panels, axis=1))

    mask_out = os.path.join(args.results_dir, "joint_visibility_mask.npy")
    j2d_out = os.path.join(args.results_dir, "baseline_joints_2d.npy")
    diag_out = os.path.join(args.results_dir, "occlusion_diagnostics.json")

    np.save(mask_out, visibility_mask_all)
    np.save(j2d_out, joints_2d_all)

    avg_occ = float(np.mean([d["num_occluded"] for d in diagnostics_per_frame]))
    avg_self = float(np.mean([len(d["self_occluded_joints"]) for d in diagnostics_per_frame]))
    avg_obj = float(np.mean([len(d["object_occluded_joints"]) for d in diagnostics_per_frame]))
    areas = [d["sam2_mask_area_px"] for d in diagnostics_per_frame]
    level_dist = {
        lvl: sum(1 for d in diagnostics_per_frame if d["occlusion_level"] == lvl)
        for lvl in ["Low", "Medium", "High"]
    }

    with open(diag_out, "w") as f:
        json.dump({
            "num_frames": num_frames,
            "num_joints": 21,
            "sam2_mode": mode_str,
            "summary": {
                "avg_occluded_joints": round(avg_occ, 2),
                "avg_self_occluded_joints": round(avg_self, 2),
                "avg_object_occluded_joints": round(avg_obj, 2),
                "sam2_area_px_min_max": [int(min(areas)), int(max(areas))],
                "occlusion_level_distribution": level_dist,
            },
            "per_frame": diagnostics_per_frame,
        }, f, indent=2)

    print("\n" + "=" * 72)
    print(f"★ Visibility Mask Saved: {mask_out} | shape={visibility_mask_all.shape}")
    print(f"★ Diagnostics Saved: {diag_out}")
    print(f"  Summary -> Avg Occ: {avg_occ:.2f}/21 (Self: {avg_self:.2f}, Obj: {avg_obj:.2f}) | Area: [{min(areas)}, {max(areas)}] px | Levels: {level_dist}")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()