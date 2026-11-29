import glob
import sys
import numpy as np
import smplx
import yaml


def load_ycb_classes():
    sys.path.insert(0, "dex-ycb-toolkit")
    try:
        from dex_ycb_toolkit.dex_ycb import _YCB_CLASSES
        return _YCB_CLASSES
    except Exception:
        return {
            1: "002_master_chef_can", 2: "003_cracker_box", 3: "004_sugar_box",
            4: "005_tomato_soup_can", 5: "006_mustard_bottle", 6: "007_tuna_fish_can",
            7: "008_pudding_box", 8: "009_gelatin_box", 9: "010_potted_meat_can",
            10: "011_banana", 11: "019_pitcher_base", 12: "021_bleach_cleanser",
            13: "024_bowl", 14: "025_mug", 15: "035_power_drill",
            16: "036_wood_block", 17: "037_scissors", 18: "040_large_marker",
            19: "051_large_clamp", 20: "052_extra_large_clamp", 21: "061_foam_brick",
        }


def load_mano_right_pca():
    layer = smplx.MANO(
        model_path="mano_data",
        is_rhand=True,
        use_pca=True,
        num_pca_comps=45,
        flat_hand_mean=False,
    )
    comps = np.asarray(layer.np_hand_components, dtype=np.float32)       # (45, 45)
    mean = layer.hand_mean.detach().cpu().numpy().astype(np.float32)     # (45,)
    assert comps.shape == (45, 45), f"Unexpected comps shape: {comps.shape}"
    assert float(np.max(np.abs(mean))) > 0.1, "Expected non-zero MANO hand_mean"
    return comps, mean


def main():
    ycb_classes = load_ycb_classes()
    excluded_names = {"025_mug", "035_power_drill"}
    excluded_ids = {k for k, v in ycb_classes.items() if v in excluded_names}
    print(f"[INFO] Excluded test objects (Zero Leakage): { {k: ycb_classes[k] for k in sorted(excluded_ids)} }")

    comps_r, mean_r = load_mano_right_pca()

    meta_files = sorted(glob.glob("data/subject02_poses_only/*/*/meta.yml"))
    assert len(meta_files) > 0, "No meta.yml found under data/subject02_poses_only/"

    right_all, right_grasp = [], []
    kept_seqs, skipped_test, skipped_left = 0, 0, 0
    kept_obj_ids = set()

    for mf in meta_files:
        meta = yaml.safe_load(open(mf, "r"))
        grasp_ycb_id = int(meta["ycb_ids"][int(meta["ycb_grasp_ind"])])
        if grasp_ycb_id in excluded_ids:
            skipped_test += 1
            continue

        if meta["mano_sides"][0] != "right":
            skipped_left += 1
            continue

        pose_m = np.load(mf.replace("meta.yml", "pose.npz"))["pose_m"]   # (T, 1, 51)
        valid = np.any(pose_m[:, 0, :] != 0.0, axis=1)
        if not np.any(valid):
            continue

        pca = pose_m[valid, 0, 3:48].astype(np.float32)
        aa = pca @ comps_r + mean_r[None, :]
        right_all.append(aa)
        right_grasp.append(aa[len(aa) // 2:])

        kept_seqs += 1
        kept_obj_ids.add(grasp_ycb_id)

    arr_all = np.concatenate(right_all, axis=0)
    arr_grasp = np.concatenate(right_grasp, axis=0)

    mu_all, std_all = arr_all.mean(axis=0).astype(np.float32), arr_all.std(axis=0).astype(np.float32)
    mu_grasp, std_grasp = arr_grasp.mean(axis=0).astype(np.float32), arr_grasp.std(axis=0).astype(np.float32)

    print("=" * 72)
    print(f"[STATS] Kept Right-Hand Seqs: {kept_seqs} ({len(kept_obj_ids)} unseen YCB objects)")
    print(f"        Skipped Test Seqs: {skipped_test} | Skipped Left Seqs: {skipped_left}")
    print(f"        Valid Frames -> All: {len(arr_all)} | Active Grasp Half: {len(arr_grasp)}")
    print(f"[45D STD - All frames]   min={std_all.min():.4f} | median={np.median(std_all):.4f} | "
          f"mean={std_all.mean():.4f} | max={std_all.max():.4f} | ratio={std_all.max()/std_all.min():.1f}x")
    print(f"[45D STD - Grasp frames] min={std_grasp.min():.4f} | median={np.median(std_grasp):.4f} | "
          f"mean={std_grasp.mean():.4f} | max={std_grasp.max():.4f} | ratio={std_grasp.max()/std_grasp.min():.1f}x")
    print(f"[CHECK] Corr(DexYCB mean_grasp, MANO_RIGHT hand_mean) = {np.corrcoef(mu_grasp, mean_r)[0, 1]:+.4f}")
    print(f"[CHECK] Mean |DexYCB mean_grasp - MANO_RIGHT hand_mean| = {np.mean(np.abs(mu_grasp - mean_r)):.4f} rad")
    print("=" * 72)

    out_path = "data/dexycb_mano_stats_45d.npz"
    np.savez(
        out_path,
        mean_all=mu_all,
        std_all=std_all,
        mean_grasp=mu_grasp,
        std_grasp=std_grasp,
        mano_right_mean=mean_r,
    )
    print(f"[SUCCESS] Saved 45D anisotropic MANO stats to: {out_path}")


if __name__ == "__main__":
    main()