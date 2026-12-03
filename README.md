# Affordance-Leap-Diffusion-Policy

**End-to-End Monocular Heavy-Occlusion 3D Hand Reconstruction to 22-DoF Dexterous Manipulation via Physics-in-the-Loop CEM & Closed-Loop Diffusion Policy**

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-BF16%2FTF32-ee4c2c.svg)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/Simulator-MuJoCo%201.0x%20Gravity-green.svg)](https://mujoco.org/)
[![Robot](https://img.shields.io/badge/Hand-LEAP%20Hand%20%2822--DoF%29-orange.svg)](https://leaphand.com/)

An end-to-end **Real-to-Sim-to-Policy** pipeline that bridges severely occluded monocular human grasping videos (DexYCB `035_power_drill`) and hardware-safe closed-loop 22-DoF dexterous robotic manipulation.

Under heavy self- and object-occlusion, off-the-shelf 3D hand estimators (e.g., WiLoR) produce distorted finger geometries that fail catastrophically when transferred to physical robots. By combining an **affordance-guided 3D hand pose diffusion prior** (AffHandGen), **7-probe perturbation-robust physics-in-the-loop CEM refinement** under full 1.0× gravity, and a **63.6M-parameter closed-loop Diffusion Policy**, our system achieves **100.0% In-Distribution / 95.0% Out-of-Distribution grasp success** with **86.7% / 95.0% hardware-safe compliance (<200 N)**—reducing mean peak contact forces by **7.9×–15.5×** compared to the monocular baseline.

---

## System Overview

```text
Monocular RGB Sequence (DexYCB 035_power_drill, 30 frames, Heavy Occlusion)
  │
  ├── [Stage 1: Affordance-Guided Occlusion Perception] (perception/)
  │     WiLoR Initial 3D Mesh + YOLO-World Object BBox
  │       → Qwen2.5-VL 3-Step Affordance Reasoning (6-Field + Feix Taxonomy + Summary)
  │       → 3D Ray-Casting + SAM 2.1 Video Tracking (Dual-Criterion Occlusion Mask)
  │       → Frozen DistilBERT + HaMeR ViT-Huge/16 Condition Tokens
  │       → AffHandGen Multi-Sample (K=8) 45D Anisotropic MAP Pose Refinement
  │
  ├── [Stage 2: Physics-in-the-Loop Retargeting & Augmentation] (manipulation/)
  │     22-DoF LEAP Hand Kinematic Retargeting (6-DoF Wrist + 16-DoF Fingers)
  │       → 7-Probe Perturbation-Robust CEM (35 iters, 1.0x Gravity MuJoCo, 0% GT Supervision)
  │       → SE(2) Physics-Verified Augmentation (200/200 Successful 53-Step Demonstrations)
  │
  └── [Stage 3: Closed-Loop Dexterous Diffusion Policy] (manipulation/)
        63.60M 1D Temporal U-Net (256, 512, 1024) + FiLM + GroupNorm + EMA
          → 25D Position Control (3D Wrist + 6D Cont. Rotation + 16D Fingers), To=2, Tp=16, Ta=8
          → Squared-Cosine iDDPM (100-Step Train & Eval, 4500 Epochs, BF16 + FP32 Master Weights)
          → Closed-Loop Evaluation on 50 Unseen Poses (30 ID + 20 OOD)
```

---

## Visual Demos

### 1. Stage 1 — Heavy-Occlusion 3D Hand Pose Refinement (2×2 Quad Comparison, 0.25× Slow-Motion)

https://github.com/user-attachments/assets/1e90afe1-1343-4952-ada9-e5bd09068212

*Played at 0.25× slow-motion (4.0 s) for visual clarity; original 1.0× (30 FPS, 1.0 s) artifact is archived at [`experiments/035_power_drill_heavy_occ/visualizations/quad_comparison_demo.mp4`](experiments/035_power_drill_heavy_occ/visualizations/quad_comparison_demo.mp4).*  
*Top-Left: Input Monocular RGB | Top-Right: Ours (AffHandGen) 0–16 mm Error Heatmap | Bottom-Left: Real-Time PA-MPJPE Curve | Bottom-Right: Baseline (WiLoR) 0–16 mm Error Heatmap.*

### 2. Stage 3 — Closed-Loop 22-DoF Diffusion Policy Evaluation (30 Unseen ID Episodes, 3-Panel Egocentric View)

https://github.com/user-attachments/assets/c0d53f26-774f-49cb-a26f-526c98e6ccc0

*Synchronized 30-episode evaluation under 1.0× gravity comparing **GT (Oracle)**, **BASELINE (WiLoR)**, and **OURS (AffHandGen)** with real-time lift height, peak contact force, and cumulative success rate HUD. Full-bitrate archive: [`experiments/035_power_drill_heavy_occ/simulation/videos/diffusion_policy_3panel_30eps_ego.mp4`](experiments/035_power_drill_heavy_occ/simulation/videos/diffusion_policy_3panel_30eps_ego.mp4).*

### 3. Dual-Criterion Occlusion Detection Summary (3D Ray-Casting + SAM 2.1 Video Tracking)

![Occlusion Summary Grid](experiments/035_power_drill_heavy_occ/visualizations/occlusion_vis/occlusion_summary_grid.jpg)

---

## Quantitative Results

All three branches — **GT (Oracle)** (DexYCB ground-truth MANO), **BASELINE (WiLoR)**, and **OURS (AffHandGen)** — are evaluated under a strictly controlled single-variable protocol sharing the identical physics simulator, reward function, optimizer budget, 200-demo dataset size, 63.60M policy architecture, training epochs, and random seeds.

### 1. Stage 1: Heavy-Occlusion 3D Hand Reconstruction (`035_power_drill`)

Zero-leakage 45D anisotropic MANO normalization (`dexycb_mano_stats_45d.npz`, excluding `025_mug` and `035_power_drill`) with multi-sample Bayesian posterior mean (`K = 8`, `n ∈ [10, 30]`, `step = 5`, `λ_2d = 0.001`).

| Metric (↓) | Baseline (WiLoR) | Ours (AffHandGen) | Delta |
| :--- | :---: | :---: | :---: |
| Full Sequence PA-MPJPE (F00–F29) | 8.10 mm | 8.16 mm | +0.06 mm |
| **High-Occlusion PA-MPJPE (F13–F29)** | 9.05 mm | **8.37 mm** | **-0.68 mm** |
| **Active Grasp Window PA-MPJPE (F21–F29)** | 8.14 mm | **6.11 mm** | **-2.03 mm (-24.9%)** |
| **Peak Occlusion Frame PA-MPJPE (F24 / F25)** | 11.83 / 9.06 mm | **6.94 / 5.34 mm** | **-4.89 / -3.72 mm** |
| Visible 2D Anchor Drift (vs. WiLoR) | 0.00 px (Ref.) | **0.69 px** | Sub-pixel |

### 2. Stage 2: 7-Probe Robust Physics CEM & 200-Demo Augmentation (1.0× Gravity)

53-step end-to-end trajectory (`6 xy + 2 hover + 4 z + 29 grasp + 12 hold`) refined via 35-iteration 7-probe perturbation-robust CEM with 0% GT supervision, followed by SE(2) physics-verified demonstration generation (`obs: (200, 53, 34)`, `actions: (200, 53, 25)`).

| Method | 7-Probe Pass (Safe <200 N) | Max Peak Force / Early Contact | 20-Ep Random Basin (SR / Safe) | SE(2) Verified Demos (Mean Lift) |
| :--- | :---: | :---: | :---: | :---: |
| **GT (Oracle)** | 7/7 (6/7) | 231.7 N / 161.4 N | 100.0% / 65.0% | 200 / 200 (18.51 cm) |
| **BASELINE (WiLoR)** | 7/7 (0/7) | 1620.6 N / 85.7 N | 80.0% / 0.0% | 200 / 200 (17.12 cm) |
| **OURS (AffHandGen)** | **7/7 (7/7)** | **116.5 N / 19.7 N** | **100.0% / 90.0%** | **200 / 200 (19.08 cm)** |

### 3. Stage 3: Closed-Loop 63.6M Diffusion Policy Evaluation (50 Unseen Poses)

Aligned with the State-based CNN Diffusion Policy specification in Chi et al. (RSS 2023 / IJRR 2025): 200 demonstrations, 63.60M 1D Temporal U-Net `(256, 512, 1024)` with GroupNorm and FiLM, 25D absolute position control with unscaled 6D continuous rotation (Gram-Schmidt orthogonalization at inference), independent Min-Max `[-1, 1]` normalization with relaxed `±1.35` OOD translation clipping, 4500 training epochs (`bs = 256`, `lr = 1e-4`, `wd = 1e-6`, 500-step linear warmup + cosine decay, EMA; final denoising MSE converged equally across all three policies at `7.2e-5`–`7.5e-5`), and 100-step full iDDPM closed-loop receding horizon evaluation (`To = 2, Tp = 16, Ta = 8`).

| Evaluation Suite | Method | Lift SR ↑ | **Hardware-Safe SR (<200 N) ↑** | All Lift (cm) ↑ | **Mean Peak Force ↓** | Max Peak Force ↓ | Contact Fingers | Max Pen (mm) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **In-Distribution**<br>30 Unseen Poses<br>*(±8 cm, ±20°)* | GT (Oracle) | 76.7% | 23.3% | 17.14 | 282.1 N | 1048.9 N | 2.72 | 2.72 |
| | BASELINE (WiLoR) | 86.7% | **0.0%** | 16.00 | 1487.6 N | 1869.6 N | 2.38 | 3.88 |
| | **OURS (AffHandGen)** | **100.0%** | **86.7%** | **20.17** | **189.0 N** | 2168.4 N† | 2.70 | 3.65 |
| **Out-of-Distribution**<br>20 Unseen Poses<br>*(±10 cm, ±25°)* | GT (Oracle) | 90.0% | 50.0% | 18.19 | 217.3 N | 388.0 N | 2.86 | 4.05 |
| | BASELINE (WiLoR) | 95.0% | **0.0%** | 16.50 | 1549.6 N | 2686.5 N | 2.55 | 3.88 |
| | **OURS (AffHandGen)** | **95.0%** | **95.0%** | **19.70** | **100.1 N** | **170.0 N** | 2.60 | 3.44 |

*†Note: In the 30-episode ID suite, OURS achieves 26/30 hardware-safe grasps (<200 N); a single outlier episode exhibits a transient single-frame spike (2168.4 N) that raises the ID mean from ~120.7 N (29-episode mean) to 189.0 N. Across all 20 OOD episodes, no spike occurs (Mean 100.1 N, Max 170.0 N).*

---

## Key Findings & Failure Mode Analysis

### 1. The Sim-to-Real Contact Force Illusion (Baseline Failure Mode)

Even when given the exact same 7-probe physics optimizer and 63.6M Diffusion Policy, `BASELINE (WiLoR)` achieves 86.7% / 95.0% nominal lift success **only by exploiting rigid-body penalty solvers**—wedging distorted fingers into the drill body with **1487.6–1549.6 N** mean peak impact (max **2686.5 N**, ~274 kgf), yielding **0.0% (0/50)** hardware-safe grasps. On physical Dynamixel-driven LEAP Hand hardware, this would trigger immediate over-current faults or structural damage. Affordance-guided pose refinement eliminates this geometric distortion upstream, slashing contact forces by **7.9×–15.5×**.

### 2. Knife-Edge Local Optima & Human-to-Robot Morphology Gap (GT Failure Diagnosis)

- **From Knife-Edge Overfitting to Perturbation-Robust Basins:** Early deterministic single-point CEM produced brittle trajectories where `GT` collapsed to `19/100` under SE(2) augmentation. Adding 2-step aerial hover damping and 4-probe SE(2) CEM achieved `0.00 cm` SE(2) variance (`200/200` demos), yet open-loop perturbation testing revealed `GT` still fell from `1/1` (`18.54 cm`) to `0/10` under `1 mm` wrist jitter—causing severe closed-loop policy collapse despite sub-millimeter (`0.13–0.43 mm`) neural tracking accuracy. Upgrading Stage 2 to **7-probe perturbation-robust CEM** with lexicographic safety rewards resolved this fragility across all three policies.
- **Why OURS Outperforms GT in Closed-Loop SafeSR:** Here, `GT` represents the **5-finger soft human kinematic oracle** (MANO), not the 4-finger rigid LEAP Hand dynamic optimum. Because GT stays tightly anchored to the original human trajectory (`PosRes = 0.65 cm`), it enters grasp with higher early contact (`EarlyF = 161.4 N`), making it sensitive to sub-millimeter stochastic jitter during 100-step iDDPM rollouts (ID SafeSR 23.3%). In contrast, `OURS` converges to a wider, low-impact 4-finger force-closure basin (`EarlyF = 19.7 N`), enabling superior closed-loop compliance.

### 3. Scope & Limitations

- **Occlusion Regime Boundary:** Aggressive diffusion prior refinement is designed specifically for **heavy occlusion** where monocular RGB likelihood degrades (e.g., `035_power_drill` F21–F29). Applying the same un-gated refinement configuration (`n ∈ [10, 30]`, `post_steps = 0`) to clean, low-occlusion sequences where WiLoR already achieves <5 mm error introduces unnecessary prior bias; adaptive occlusion gating or stronger 2D post-fitting is recommended for unoccluded regimes.
- **State-Based & Unimodal Policy Scope:** Stage 3 implements a **State-based Diffusion Policy** (34D proprioceptive + object pose state) trained on 200 demonstrations SE(2)-augmented from a single refined grasp mode. Consequently, it primarily leverages Diffusion Policy's advantages in **high-dimensional (25D) position-control action chunking, idle/hover-step compatibility, and training stability** rather than multimodal trajectory branching. Extending to end-to-end visuomotor RGB conditioning and multi-strategy grasping is left for future work.

---

## Repository Structure

```text
Affordance-Leap-Diffusion-Policy/
├── perception/                             # Stage 1: Occlusion-Aware 3D Hand Pose Refinement
│   ├── extract_baseline.py                 # WiLoR baseline 3D hand mesh & trajectory extraction
│   ├── detect_object.py                    # Open-vocabulary object detection (YOLO-World)
│   ├── infer_affordance_vlm.py             # 3-step Qwen2.5-VL affordance & Feix grasp reasoning
│   ├── detect_occlusion.py                 # 3D ray-casting + SAM 2.1 video occlusion masking
│   ├── extract_condition_features.py       # Frozen DistilBERT + HaMeR ViT-Huge/16 condition tokens
│   ├── compute_mano_stats.py               # Zero-leakage 45D anisotropic MANO statistics
│   ├── affhandgen_model.py                 # Strict-compatible AffHandGen diffusion prior architecture
│   ├── refine_pose.py                      # Multi-sample (K=8) MAP diffusion pose refinement
│   ├── render_baseline.py                  # Baseline 3D vertex error heatmap renderer
│   ├── render_ours.py                      # Ours 3D vertex error heatmap renderer
│   ├── render_error_curve.py               # Synchronized per-frame PA-MPJPE curve renderer
│   └── compose_quad_demo.py                # 2×2 synchronized quad comparison demo composer
├── manipulation/                           # Stages 2 & 3: Physics CEM & Closed-Loop Diffusion Policy
│   ├── drill_sim_env.py                    # 22-DoF LEAP Hand + YCB Power Drill 1.0x MuJoCo env
│   ├── retarget_leap.py                    # Kinematic MANO-to-LEAP 22-DoF retargeting
│   ├── refine_monocular_physics.py         # 7-probe perturbation-robust CEM physics refinement
│   ├── generate_demos.py                   # SE(2) physics-verified 200-demo augmentation
│   └── train_eval_diffusion_policy.py      # 63.6M 1D U-Net Diffusion Policy training & 50-ep eval
└── experiments/
    └── 035_power_drill_heavy_occ/          # Finalized Heavy-Occlusion End-to-End Artifacts
        ├── results/                        # Perception JSON metrics, VLM captions, MANO/joint .npy
        ├── visualizations/                 # 1.0x quad comparison demo (.mp4) & occlusion summary grid
        └── simulation/                     # MuJoCo XML, finalized metrics JSONs, 30-ep 3-panel video
```

---

## Quick Start

### Prerequisites

Large third-party checkpoints and raw datasets are excluded from version control via `.gitignore`. Place the following pretrained assets in your workspace before running from scratch:

- **Perception Weights:** `WiLoR/pretrained_models/`, `weights/hamer/hamer.ckpt`, `weights/affhandgen/hog_ckpt_best.pth`, `weights/sam2.1_b.pt`, `yolov8m-worldv2.pt`, and `Qwen/Qwen2.5-VL-7B-Instruct` (auto-cached via HuggingFace).
- **Data & Robot Assets:** DexYCB `035_power_drill` 30-frame sequence under `data/dexycb_035_power_drill/`, MANO right/left models under `mano_data/`, and LEAP Hand + YCB drill meshes referenced by `experiments/035_power_drill_heavy_occ/simulation/scene_leap_drill_1x.xml`.

### Stage 1: Perception & Occlusion Refinement

```bash
DATA_DIR=./data/dexycb_035_power_drill
RES_DIR=experiments/035_power_drill_heavy_occ/results
VIS_DIR=experiments/035_power_drill_heavy_occ/visualizations

# (One-time) Compute zero-leakage 45D MANO statistics excluding test objects
python perception/compute_mano_stats.py

# Run full perception + affordance-guided refinement pipeline
python perception/extract_baseline.py --data_dir "$DATA_DIR" --results_dir "$RES_DIR" --vis_dir "$VIS_DIR"
python perception/detect_object.py --data_dir "$DATA_DIR" --results_dir "$RES_DIR" --prompt "power drill"
python perception/infer_affordance_vlm.py --data_dir "$DATA_DIR" --results_dir "$RES_DIR" --vis_dir "$VIS_DIR"
python perception/detect_occlusion.py --data_dir "$DATA_DIR" --results_dir "$RES_DIR" --vis_dir "$VIS_DIR"
python perception/extract_condition_features.py --data_dir "$DATA_DIR" --results_dir "$RES_DIR" --vis_dir "$VIS_DIR"

python perception/refine_pose.py \
  --data_dir "$DATA_DIR" \
  --results_dir "$RES_DIR" \
  --mode standard \
  --stats_path data/dexycb_mano_stats_45d.npz \
  --stats_key std_grasp \
  --sigma_min 0.05 \
  --num_samples 8 \
  --occ_thresh 1 \
  --n_min 10 \
  --n_max 30 \
  --step_m 5 \
  --lambda_2d 0.001 \
  --post_steps 0 \
  --seed 42

# Render 0–16 mm heatmaps, real-time PA-MPJPE curve, and 2×2 quad demo
python perception/render_baseline.py --data_dir "$DATA_DIR" --results_dir "$RES_DIR" --vis_dir "$VIS_DIR" --max_err 16.0
python perception/render_ours.py --data_dir "$DATA_DIR" --results_dir "$RES_DIR" --out_path "$VIS_DIR/ours_hand_mesh_3d.mp4" --max_err 16.0
python perception/render_error_curve.py --data_dir "$DATA_DIR" --results_dir "$RES_DIR" --out_path "$VIS_DIR/error_curve_anim.mp4"
python perception/compose_quad_demo.py \
  --data_dir "$DATA_DIR" \
  --ours_video "$VIS_DIR/ours_hand_mesh_3d.mp4" \
  --baseline_video "$VIS_DIR/baseline_hand_mesh_3d.mp4" \
  --curve_video "$VIS_DIR/error_curve_anim.mp4" \
  --out_path "$VIS_DIR/quad_comparison_demo.mp4"
```

### Stages 2 & 3: 22-DoF Physics CEM & Closed-Loop Diffusion Policy

All manipulation scripts default directly to `experiments/035_power_drill_heavy_occ/`:

```bash
# Step 0: Kinematic retargeting (MANO -> 22-DoF LEAP Hand)
python manipulation/retarget_leap.py

# Step 1: 7-probe perturbation-robust CEM physics refinement (1.0x gravity)
python manipulation/refine_monocular_physics.py

# Step 2: SE(2) physics-verified 200-demonstration augmentation
python manipulation/generate_demos.py

# Step 3: Train 63.6M Diffusion Policy (4500 epochs, BF16) & run 50-episode closed-loop eval
python manipulation/train_eval_diffusion_policy.py
```

---

## References & Acknowledgements

This project builds upon and integrates the following research works and open-source foundations:

- **AffHandGen:** N. Suzuki, T. Ohkawa, T. Banno, J. Lee, R. Furuta, and Y. Sato, *"Affordance-Guided Diffusion Prior for 3D Hand Reconstruction"*, European Conference on Computer Vision (ECCV), 2026 (`arXiv:2510.00506`).
- **Diffusion Policy:** C. Chi, Z. Xu, S. Feng, E. Cousineau, Y. Du, B. Burchfiel, R. Tedrake, and S. Song, *"Diffusion Policy: Visuomotor Policy Learning via Action Diffusion"*, Robotics: Science and Systems (RSS), 2023; The International Journal of Robotics Research (IJRR), Vol. 44, No. 10–11, pp. 1684–1704, 2025 (`arXiv:2303.04137`).
- **WiLoR:** R. A. Potamias, J. Zhang, J. Deng, and S. Zafeiriou, *"WiLoR: End-to-end 3D Hand Localization and Reconstruction in-the-wild"*, IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 12242–12254, 2025.
- **HaMeR:** G. Pavlakos, D. Shan, I. Radosavovic, A. Kanazawa, D. Fouhey, and J. Malik, *"Reconstructing Hands in 3D with Transformers"*, IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 9826–9836, 2024.
- **SAM 2:** N. Ravi, V. Gabeur, Y.-T. Hu, R. Hu, C. Ryali, T. Ma, H. Khedr, R. Rädle, C. Rolland, L. Gustafson, et al., *"SAM 2: Segment Anything in Images and Videos"*, International Conference on Learning Representations (ICLR), 2025 (`arXiv:2408.00714`).
- **LEAP Hand:** K. Shaw, A. Agarwal, and D. Pathak, *"LEAP Hand: Low-Cost, Efficient, and Anthropomorphic Hand for Robot Learning"*, Robotics: Science and Systems (RSS), 2023.
- **DexYCB:** Y.-W. Chao, W. Yang, Y. Xiang, P. Molchanov, A. Handa, J. Tremblay, Y. S. Narang, K. Van Wyk, U. Iqbal, S. Birchfield, J. Kautz, and D. Fox, *"DexYCB: A Benchmark for Capturing Hand Grasping of Objects"*, IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2021.
- **MANO:** J. Romero, D. Tzionas, and M. J. Black, *"Embodied Hands: Modeling and Capturing Hands and Bodies Together"*, ACM Transactions on Graphics (TOG), Vol. 36, No. 6, pp. 245:1–245:17, 2017.
- **Feix Grasp Taxonomy:** T. Feix, J. Romero, H.-B. Schmiedmayer, A. M. Dollar, and D. Kragic, *"The GRASP Taxonomy of Human Grasp Types"*, IEEE Transactions on Human-Machine Systems (THMS), Vol. 46, No. 1, pp. 66–77, 2016.
- **Qwen2.5-VL:** S. Bai, K. Chen, X. Liu, J. Wang, W. Ge, S. Song, K. Dang, P. Wang, S. Wang, J. Tang, et al., *"Qwen2.5-VL Technical Report"*, `arXiv:2502.13923`, 2025.
- **YOLO-World:** T. Cheng, L. Song, Y. Ge, W. Liu, X. Wang, and Y. Shan, *"YOLO-World: Real-Time Open-Vocabulary Object Detection"*, IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024.
- **DistilBERT:** V. Sanh, L. Debut, J. Chaumond, and T. Wolf, *"DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter"*, `arXiv:1910.01108`, 2019.
- **Official AffHandGen checkpoints:** [narusuzuki/AffHandGen](https://huggingface.co/narusuzuki/AffHandGen) on Hugging Face (`hog/ckpt_best.pth` and `hog/train.yml`).
