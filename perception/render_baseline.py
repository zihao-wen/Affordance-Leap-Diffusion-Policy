import argparse
import glob
import os
import cv2
import numpy as np
import torch


def subdivide_mesh_with_error(vertices: np.ndarray, faces: np.ndarray, vert_errors: np.ndarray):
    """
    Subdivide 3D triangles (1538 -> 6152 faces) and interpolate per-vertex error values
    for smooth geometric curvature and seamless color transitions.
    """
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    e0, e1, e2 = vert_errors[faces[:, 0]], vert_errors[faces[:, 1]], vert_errors[faces[:, 2]]

    m01 = 0.5 * (v0 + v1)
    m12 = 0.5 * (v1 + v2)
    m20 = 0.5 * (v2 + v0)

    em01 = 0.5 * (e0 + e1)
    em12 = 0.5 * (e1 + e2)
    em20 = 0.5 * (e2 + e0)

    n_verts = len(vertices)
    n_faces = len(faces)

    idx_m01 = np.arange(n_verts, n_verts + n_faces)
    idx_m12 = np.arange(n_verts + n_faces, n_verts + 2 * n_faces)
    idx_m20 = np.arange(n_verts + 2 * n_faces, n_verts + 3 * n_faces)

    new_vertices = np.vstack([vertices, m01, m12, m20])
    new_errors = np.concatenate([vert_errors, em01, em12, em20])

    f0 = np.stack([faces[:, 0], idx_m01, idx_m20], axis=-1)
    f1 = np.stack([idx_m01, faces[:, 1], idx_m12], axis=-1)
    f2 = np.stack([idx_m20, idx_m12, faces[:, 2]], axis=-1)
    f3 = np.stack([idx_m01, idx_m12, idx_m20], axis=-1)

    new_faces = np.vstack([f0, f1, f2, f3])
    return new_vertices, new_faces, new_errors


def error_to_jet_color(errors: np.ndarray, max_err: float = 10.0) -> np.ndarray:
    """Map Euclidean error (0 to max_err mm) to high-sensitivity Jet colormap."""
    norm = np.clip(errors / max_err, 0.0, 1.0)
    colors = np.zeros((len(errors), 3), dtype=np.float32)

    r1 = norm < 0.25
    colors[r1, 0] = 0.0
    colors[r1, 1] = 4.0 * norm[r1]
    colors[r1, 2] = 1.0

    r2 = (norm >= 0.25) & (norm < 0.5)
    colors[r2, 0] = 0.0
    colors[r2, 1] = 1.0
    colors[r2, 2] = 1.0 - 4.0 * (norm[r2] - 0.25)

    r3 = (norm >= 0.5) & (norm < 0.75)
    colors[r3, 0] = 4.0 * (norm[r3] - 0.5)
    colors[r3, 1] = 1.0
    colors[r3, 2] = 0.0

    r4 = norm >= 0.75
    colors[r4, 0] = 1.0
    colors[r4, 1] = 1.0 - 4.0 * (norm[r4] - 0.75)
    colors[r4, 2] = 0.0

    return colors * 255.0


def render_shaded_error_mesh(
    canvas: np.ndarray,
    vertices_3d: np.ndarray,
    faces: np.ndarray,
    vert_errors: np.ndarray,
    focal: float,
    cx: float,
    cy: float,
    max_err: float = 10.0,
) -> np.ndarray:
    """Rasterize hand mesh with per-vertex error colors (0-max_err mm) and Blinn-Phong lighting."""
    h, w, _ = canvas.shape
    ss = 2
    ss_h, ss_w = h * ss, w * ss
    ss_canvas = cv2.resize(canvas, (ss_w, ss_h), interpolation=cv2.INTER_LINEAR)

    verts, sub_faces, sub_errs = subdivide_mesh_with_error(vertices_3d, faces, vert_errors)

    z = np.clip(verts[:, 2], 1e-4, None)
    u = (focal * (verts[:, 0] / z) + cx) * ss
    v = (focal * (verts[:, 1] / z) + cy) * ss
    pts_2d = np.stack([u, v], axis=-1).astype(np.int32)

    tri_v0 = verts[sub_faces[:, 0]]
    tri_v1 = verts[sub_faces[:, 1]]
    tri_v2 = verts[sub_faces[:, 2]]

    normals = np.cross(tri_v1 - tri_v0, tri_v2 - tri_v0)
    norm_len = np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-8
    normals = normals / norm_len

    tri_centers = (tri_v0 + tri_v1 + tri_v2) / 3.0
    view_dirs = -tri_centers / (np.linalg.norm(tri_centers, axis=-1, keepdims=True) + 1e-8)

    key_light = np.array([-0.35, -0.45, -0.82])
    key_light /= np.linalg.norm(key_light)
    fill_light = np.array([0.55, 0.25, -0.79])
    fill_light /= np.linalg.norm(fill_light)

    diff_key = np.clip(np.sum(normals * key_light[None, :], axis=-1), 0.0, 1.0)
    diff_fill = np.clip(np.sum(normals * fill_light[None, :], axis=-1), 0.0, 1.0)
    rim = (1.0 - np.clip(np.sum(normals * view_dirs, axis=-1), 0.0, 1.0)) ** 2.2

    face_errs = (sub_errs[sub_faces[:, 0]] + sub_errs[sub_faces[:, 1]] + sub_errs[sub_faces[:, 2]]) / 3.0
    face_base_rgb = error_to_jet_color(face_errs, max_err=max_err)

    intensity = 0.35 + 0.55 * diff_key + 0.15 * diff_fill + 0.10 * rim
    face_rgb = face_base_rgb * intensity[:, None]
    face_bgr = np.clip(face_rgb[:, ::-1], 0, 255).astype(np.uint8)

    face_depths = tri_centers[:, 2]
    sort_order = np.argsort(face_depths)[::-1]
    tri_pts_2d = pts_2d[sub_faces]

    for f_idx in sort_order:
        poly = tri_pts_2d[f_idx]
        color = tuple(int(c) for c in face_bgr[f_idx])
        cv2.fillConvexPoly(ss_canvas, poly, color, lineType=cv2.LINE_AA)

    return cv2.resize(ss_canvas, (w, h), interpolation=cv2.INTER_AREA)


def draw_scientific_colorbar(
    canvas: np.ndarray,
    x: int,
    y: int,
    bar_w: int,
    bar_h: int,
    max_err: float = 10.0,
):
    """Draw publication-grade vertical Jet colorbar calibrated to [0, max_err] mm."""
    for i in range(bar_h):
        norm_val = 1.0 - (i / float(bar_h))
        color_rgb = error_to_jet_color(np.array([norm_val * max_err]), max_err=max_err)[0]
        color_bgr = (int(color_rgb[2]), int(color_rgb[1]), int(color_rgb[0]))
        cv2.line(canvas, (x, y + i), (x + bar_w, y + i), color_bgr, 1)

    cv2.rectangle(canvas, (x - 1, y - 1), (x + bar_w + 1, y + bar_h + 1), (220, 220, 220), 1)

    ticks = [
        (0.0, f"{max_err:.0f} mm"),
        (0.5, f"{max_err / 2.0:.0f} mm"),
        (1.0, "0 mm"),
    ]
    for ratio, label in ticks:
        tick_y = int(y + ratio * bar_h)
        cv2.line(canvas, (x + bar_w + 1, tick_y), (x + bar_w + 8, tick_y), (220, 220, 220), 1)
        cv2.putText(
            canvas, label, (x + bar_w + 14, tick_y + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA
        )

    cv2.putText(
        canvas, "Vertex", (x - 8, y - 32),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA
    )
    cv2.putText(
        canvas, "Error", (x - 4, y - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA
    )


def draw_studio_background(w: int, h: int) -> np.ndarray:
    """Create sleek dark studio background with subtle spatial grid."""
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    y_grad = np.linspace(24, 12, h).astype(np.uint8)
    bg[:, :, 0] = y_grad[:, None] + 4
    bg[:, :, 1] = y_grad[:, None] + 2
    bg[:, :, 2] = y_grad[:, None]

    grid_step = 80
    for gx in range(0, w, grid_step):
        cv2.line(bg, (gx, 0), (gx, h), (32, 30, 28), 1)
    for gy in range(0, h, grid_step):
        cv2.line(bg, (0, gy), (w, gy), (32, 30, 28), 1)
    return bg


def main():
    parser = argparse.ArgumentParser(description="Render Baseline 3D Vertex Error Heatmap")
    parser.add_argument("--data_dir", type=str, default="./data/dexycb_035_power_drill")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--vis_dir", type=str, default="visualizations")
    parser.add_argument("--max_err", type=float, default=10.0, help="Colorbar upper bound in mm")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.vis_dir, exist_ok=True)

    print("=" * 70)
    print(f"[Render Baseline] 3D Vertex Error Heatmap (Calibrated: 0 - {args.max_err:.0f} mm)")
    print("=" * 70)

    mano_path = os.path.join(args.results_dir, "baseline_human_pose_mano.npy")
    assert os.path.exists(mano_path), f"Missing MANO file: {mano_path}"
    mano_data = np.load(mano_path, allow_pickle=True).item()

    verts_seq = mano_data["vertices"]        # (30, 778, 3)
    joints_seq = mano_data["joints3d"]       # (30, 21, 3)
    faces = mano_data["faces"]               # (1538, 3)
    scaled_focal = float(mano_data["scaled_focal"])

    gt_path = os.path.join(args.data_dir, "eval_gt.pt")
    gt_data = torch.load(gt_path, map_location="cpu")
    gt_joints_3d = gt_data["joint_3d"].numpy()

    frame_paths = sorted(glob.glob(os.path.join(args.data_dir, "frame_*.jpg")))
    sample_img = cv2.imread(frame_paths[0])
    img_h, img_w = sample_img.shape[:2]
    cx, cy = img_w / 2.0, img_h / 2.0

    output_video_path = os.path.join(args.vis_dir, "baseline_hand_mesh_3d.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(output_video_path, fourcc, 30.0, (img_w, img_h))

    studio_bg_template = draw_studio_background(img_w, img_h)

    print(f"[INFO] Computing per-vertex Procrustes errors (0-{args.max_err:.0f}mm dynamic range)...")
    for idx in range(len(frame_paths)):
        verts_frame = verts_seq[idx]
        pred_joints = joints_seq[idx]
        gt_joints = gt_joints_3d[idx]

        pred_c = pred_joints - pred_joints.mean(axis=0, keepdims=True)
        gt_c = gt_joints - gt_joints.mean(axis=0, keepdims=True)
        cov = np.dot(pred_c.T, gt_c)
        u, s, vt = np.linalg.svd(cov)
        R = np.dot(vt.T, u.T)
        if np.linalg.det(R) < 0:
            vt[-1, :] *= -1
            R = np.dot(vt.T, u.T)
        scale = np.sum(s) / np.sum(pred_c ** 2)

        aligned_pred_j = scale * np.dot(pred_c, R.T)
        joint_errs = np.linalg.norm(aligned_pred_j - gt_c, axis=-1) * 1000.0
        instantaneous_mpjpe = np.mean(joint_errs)

        dist_matrix = np.linalg.norm(verts_frame[:, None, :] - pred_joints[None, :, :], axis=-1)
        weights = 1.0 / (dist_matrix ** 2 + 1e-6)
        weights /= np.sum(weights, axis=-1, keepdims=True)
        vert_errors = np.sum(weights * joint_errs[None, :], axis=-1)

        canvas = studio_bg_template.copy()
        rendered_frame = render_shaded_error_mesh(
            canvas, verts_frame, faces, vert_errors, scaled_focal, cx, cy, max_err=args.max_err
        )

        bar_w, bar_h = 24, 280
        bar_x, bar_y = img_w - 110, (img_h - bar_h) // 2
        draw_scientific_colorbar(rendered_frame, bar_x, bar_y, bar_w, bar_h, max_err=args.max_err)

        cv2.putText(
            rendered_frame, f"Error: {instantaneous_mpjpe:.2f} mm",
            (50, img_h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2, cv2.LINE_AA
        )

        video_writer.write(rendered_frame)
        if (idx + 1) % 10 == 0 or idx == 29:
            print(f"  --> Rendered Frame [{idx+1:02d}/30] | PA-MPJPE: {instantaneous_mpjpe:.2f} mm")

    video_writer.release()
    print(f"\n[SUCCESS] 0-{args.max_err:.0f}mm Heatmap video generated successfully:")
    print(f"  --> Path: {output_video_path}")


if __name__ == "__main__":
    main()