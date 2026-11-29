"""
Paper-Faithful Closed-Loop State-Based Diffusion Policy Training, Unseen-Pose Evaluation,
and Full 30-Episode Synchronized 3-Panel Video Generator for 22-DoF Dexterous Grasping.

Paper Alignment (Chi et al., Diffusion Policy, IJRR 2024 / Table 7 & Appendix A):
  - Dataset:      200 verified SE(2)-augmented demonstrations per method
  - Backbone:     ~63M-param 1D Temporal U-Net (down_dims=256,512,1024) + FiLM conditioning
  - Diffusion:    Squared-Cosine iDDPM (100 training steps, full 100-step DDPM sim inference)
  - Control:      Position control with 6D wrist rotation, receding horizon (To=2, Tp=16, Ta=8)
  - Training:     4500 epochs, batch_size=256, AdamW (lr=1e-4, wd=1e-6), 500-step warmup + cosine LR
  - Acceleration: Native BF16 autocast, fused AdamW, vectorized _foreach_lerp_ EMA, static batches
  - Video:        Native PyAV libx264/yuv420p (faststart), 30fps, ego left-hand POV, all 30 ID trials
"""

import argparse
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from contextlib import nullcontext
from typing import Optional

# Headless EGL rendering and deterministic CPU thread limits
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from manipulation.drill_sim_env import (
    LeapDrillSimEnv,
    mat_to_quat_wxyz,
    quat_wxyz_to_mat,
    quat_wxyz_to_rot6d,
)


def make_bf16_ctx(device: torch.device, use_bf16: bool):
    """Create a PyTorch-version-safe BF16 autocast context."""
    if not (use_bf16 and device.type == "cuda"):
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.cuda.amp.autocast(dtype=torch.bfloat16)


# ---------------------------------------------------------------------------
# Rotation Utilities (Self-Verified 6D -> Quaternion Inverse)
# ---------------------------------------------------------------------------

def quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    """Compute shortest geodesic angular distance (degrees) between two wxyz quaternions."""
    u1 = q1 / (np.linalg.norm(q1) + 1e-12)
    u2 = q2 / (np.linalg.norm(q2) + 1e-12)
    dot = float(np.clip(abs(np.dot(u1, u2)), 0.0, 1.0))
    return float(2.0 * np.degrees(np.arccos(dot)))


def build_rot6d_to_quat_fn():
    """
    Auto-detect the exact 6D rotation layout used by drill_sim_env.quat_wxyz_to_rot6d
    and return a verified Gram-Schmidt inverse mapping rot6d -> unit wxyz quaternion.
    """
    R_probe = Rotation.from_euler("xyz", [0.43, -0.71, 1.19]).as_matrix()
    q_probe = mat_to_quat_wxyz(R_probe)
    r6_probe = np.asarray(quat_wxyz_to_rot6d(q_probe), dtype=np.float64).reshape(-1)

    candidates = {
        "col_stack": np.concatenate([R_probe[:, 0], R_probe[:, 1]]),
        "row_stack": np.concatenate([R_probe[0, :], R_probe[1, :]]),
        "col_inter": R_probe[:, :2].reshape(-1),
        "row_inter": R_probe[:2, :].reshape(-1),
    }
    mode = min(candidates.keys(), key=lambda k: float(np.max(np.abs(candidates[k] - r6_probe))))
    err = float(np.max(np.abs(candidates[mode] - r6_probe)))
    assert err < 1e-5, f"Unrecognized rot6d layout (min error={err:.6f})."

    def rot6d_to_quat_wxyz(r6: np.ndarray) -> np.ndarray:
        v = np.asarray(r6, dtype=np.float64).reshape(-1)
        if mode in ("col_stack", "row_stack"):
            a1, a2 = v[0:3], v[3:6]
        elif mode == "col_inter":
            m = v.reshape(3, 2)
            a1, a2 = m[:, 0], m[:, 1]
        else:
            m = v.reshape(2, 3)
            a1, a2 = m[0, :], m[1, :]

        n1 = float(np.linalg.norm(a1))
        b1 = a1 / n1 if n1 > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

        a2_ortho = a2 - float(np.dot(b1, a2)) * b1
        n2 = float(np.linalg.norm(a2_ortho))
        if n2 > 1e-6:
            b2 = a2_ortho / n2
        else:
            ref = (
                np.array([0.0, 1.0, 0.0], dtype=np.float64)
                if abs(b1[0]) > 0.9
                else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            )
            b2 = ref - float(np.dot(b1, ref)) * b1
            b2 /= float(np.linalg.norm(b2)) + 1e-12

        b3 = np.cross(b1, b2)

        if mode in ("col_stack", "col_inter"):
            R = np.stack([b1, b2, b3], axis=1)
        else:
            R = np.stack([b1, b2, b3], axis=0)

        q = mat_to_quat_wxyz(R)
        return q / (np.linalg.norm(q) + 1e-12)

    rng = np.random.default_rng(0)
    for _ in range(5):
        R_rand = Rotation.random(random_state=rng).as_matrix()
        q_gt = mat_to_quat_wxyz(R_rand)
        q_rec = rot6d_to_quat_wxyz(quat_wxyz_to_rot6d(q_gt))
        assert quat_angle_deg(q_gt, q_rec) < 1e-3, "rot6d round-trip check failed."

    return rot6d_to_quat_wxyz, mode


# ---------------------------------------------------------------------------
# Normalization & Sequence Window Extraction (Paper Appendix A.1)
# ---------------------------------------------------------------------------

class MinMaxNormalizer:
    """
    Per-dimension Min-Max normalizer mapping training values to [-1, 1] (Appendix A.1).
    Near-constant dimensions (< 1e-3 span) are zero-centered without scaling; specified
    indices (continuous 6D rotation components) remain unscaled.
    """

    def __init__(self, data: Optional[np.ndarray] = None, identity_dims: tuple = ()):
        if data is not None:
            flat = data.reshape(-1, data.shape[-1]).astype(np.float64)
            d_min = flat.min(axis=0)
            d_max = flat.max(axis=0)
            d_mean = flat.mean(axis=0)
            span = d_max - d_min

            offset = 0.5 * (d_max + d_min)
            half_range = 0.5 * span

            near_const = span < 1e-3
            offset[near_const] = d_mean[near_const]
            half_range[near_const] = 1.0

            for idx in identity_dims:
                offset[idx] = 0.0
                half_range[idx] = 1.0

            self.offset = offset.astype(np.float32)
            self.half_range = half_range.astype(np.float32)
        else:
            self.offset = None
            self.half_range = None

    @classmethod
    def from_state_dict(cls, state: dict) -> "MinMaxNormalizer":
        obj = cls(data=None)
        obj.offset = np.asarray(state["offset"], dtype=np.float32)
        obj.half_range = np.asarray(state["half_range"], dtype=np.float32)
        return obj

    def normalize(self, x: np.ndarray) -> np.ndarray:
        x_f32 = np.asarray(x, dtype=np.float32)
        return ((x_f32 - self.offset) / self.half_range).astype(np.float32)

    def unnormalize(self, y: np.ndarray) -> np.ndarray:
        y_f32 = np.asarray(y, dtype=np.float32)
        return (y_f32 * self.half_range + self.offset).astype(np.float32)

    def state_dict(self) -> dict:
        return {"offset": self.offset, "half_range": self.half_range}


def build_training_windows(
    obs_norm: np.ndarray,
    act_norm: np.ndarray,
    obs_horizon: int,
    pred_horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract aligned sliding windows across all episodes:
      - obs_win[i]: [obs[t - To + 1], ..., obs[t]]  (clamped at episode start)
      - act_win[i]: [act[t], ..., act[t + Tp - 1]]  (clamped at episode end)
    """
    n_eps, ep_len, obs_dim = obs_norm.shape
    act_dim = act_norm.shape[-1]
    n_samples = n_eps * ep_len

    obs_wins = np.zeros((n_samples, obs_horizon, obs_dim), dtype=np.float32)
    act_wins = np.zeros((n_samples, pred_horizon, act_dim), dtype=np.float32)

    cursor = 0
    for ep in range(n_eps):
        o_ep = obs_norm[ep]
        a_ep = act_norm[ep]
        for t in range(ep_len):
            o_idx = np.clip(np.arange(t - obs_horizon + 1, t + 1), 0, ep_len - 1)
            a_idx = np.clip(np.arange(t, t + pred_horizon), 0, ep_len - 1)
            obs_wins[cursor] = o_ep[o_idx]
            act_wins[cursor] = a_ep[a_idx]
            cursor += 1
    return obs_wins, act_wins


# ---------------------------------------------------------------------------
# ~63M-Param 1D Temporal U-Net with FiLM Conditioning (Paper Table 7 Spec)
# ---------------------------------------------------------------------------

class SinusoidalPosEmb(nn.Module):
    """Sinusoidal embedding for diffusion denoising timestep k."""

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0, "SinusoidalPosEmb dim must be even."
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freq = math.log(10000.0) / max(half - 1, 1)
        emb = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -freq)
        emb = t.float().unsqueeze(-1) * emb.unsqueeze(0)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class Conv1dBlock(nn.Module):
    """Temporal Conv1d -> GroupNorm -> Mish block."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, n_groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_ch),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    """1D Residual block modulated channel-wise via FiLM ((1 + scale) * h + bias)."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, kernel_size: int = 5, n_groups: int = 8):
        super().__init__()
        self.conv1 = Conv1dBlock(in_ch, out_ch, kernel_size, n_groups)
        self.conv2 = Conv1dBlock(out_ch, out_ch, kernel_size, n_groups)
        self.film = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, out_ch * 2),
        )
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        scale_bias = self.film(cond).unsqueeze(-1)
        scale, bias = scale_bias.chunk(2, dim=1)
        h = (1.0 + scale) * h + bias
        h = self.conv2(h)
        return h + self.skip(x)


class ConditionalUnet1D(nn.Module):
    """
    Paper-scale 1D Temporal U-Net (down_dims=(256, 512, 1024), ~63M params)
    matching Chi et al. Table 7 CNN Diffusion Policy architecture.
    """

    def __init__(
        self,
        action_dim: int,
        global_cond_dim: int,
        time_emb_dim: int = 256,
        down_dims: tuple = (256, 512, 1024),
        kernel_size: int = 5,
    ):
        super().__init__()
        d0, d1, d2 = down_dims
        cond_dim = time_emb_dim + global_cond_dim

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.Mish(),
            nn.Linear(time_emb_dim * 4, time_emb_dim),
        )

        # Encoder (2 temporal downsamples: Tp -> Tp/2 -> Tp/4)
        self.down0_b1 = ConditionalResidualBlock1D(action_dim, d0, cond_dim, kernel_size)
        self.down0_b2 = ConditionalResidualBlock1D(d0, d0, cond_dim, kernel_size)
        self.ds0 = nn.Conv1d(d0, d0, kernel_size=3, stride=2, padding=1)

        self.down1_b1 = ConditionalResidualBlock1D(d0, d1, cond_dim, kernel_size)
        self.down1_b2 = ConditionalResidualBlock1D(d1, d1, cond_dim, kernel_size)
        self.ds1 = nn.Conv1d(d1, d1, kernel_size=3, stride=2, padding=1)

        self.down2_b1 = ConditionalResidualBlock1D(d1, d2, cond_dim, kernel_size)
        self.down2_b2 = ConditionalResidualBlock1D(d2, d2, cond_dim, kernel_size)

        # Bottleneck
        self.mid_b1 = ConditionalResidualBlock1D(d2, d2, cond_dim, kernel_size)
        self.mid_b2 = ConditionalResidualBlock1D(d2, d2, cond_dim, kernel_size)

        # Decoder (2 temporal upsamples: Tp/4 -> Tp/2 -> Tp)
        self.us1 = nn.ConvTranspose1d(d2, d1, kernel_size=4, stride=2, padding=1)
        self.up1_b1 = ConditionalResidualBlock1D(d1 * 2, d1, cond_dim, kernel_size)
        self.up1_b2 = ConditionalResidualBlock1D(d1, d1, cond_dim, kernel_size)

        self.us0 = nn.ConvTranspose1d(d1, d0, kernel_size=4, stride=2, padding=1)
        self.up0_b1 = ConditionalResidualBlock1D(d0 * 2, d0, cond_dim, kernel_size)
        self.up0_b2 = ConditionalResidualBlock1D(d0, d0, cond_dim, kernel_size)

        self.final_conv = nn.Sequential(
            Conv1dBlock(d0, d0, kernel_size),
            nn.Conv1d(d0, action_dim, kernel_size=1),
        )

    def forward(
        self,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        global_cond: torch.Tensor,
    ) -> torch.Tensor:
        # noisy_actions: (B, Tp, Da) -> (B, Da, Tp)
        x = noisy_actions.transpose(1, 2)
        t_emb = self.time_mlp(timestep)
        cond = torch.cat([t_emb, global_cond], dim=-1)

        h0 = self.down0_b2(self.down0_b1(x, cond), cond)
        x = self.ds0(h0)

        h1 = self.down1_b2(self.down1_b1(x, cond), cond)
        x = self.ds1(h1)

        x = self.down2_b2(self.down2_b1(x, cond), cond)
        x = self.mid_b2(self.mid_b1(x, cond), cond)

        x = self.us1(x)
        x = self.up1_b2(self.up1_b1(torch.cat([x, h1], dim=1), cond), cond)

        x = self.us0(x)
        x = self.up0_b2(self.up0_b1(torch.cat([x, h0], dim=1), cond), cond)

        out = self.final_conv(x)
        return out.transpose(1, 2)


# ---------------------------------------------------------------------------
# Squared-Cosine iDDPM Scheduler (Full 100-Step DDPM Sim Inference)
# ---------------------------------------------------------------------------

class SquaredCosineDDPMScheduler:
    """
    Squared-Cosine DDPM scheduler (Nichol & Dhariwal 2021) supporting full K-step
    stochastic DDPM reverse sampling (paper simulation benchmark standard, Table 7).
    """

    def __init__(self, num_train_steps: int = 100, device: torch.device = torch.device("cpu")):
        self.num_train_steps = int(num_train_steps)
        s = 0.008
        steps = np.linspace(0, num_train_steps, num_train_steps + 1, dtype=np.float64) / float(num_train_steps)
        alphas_bar = np.cos(((steps + s) / (1.0 + s)) * math.pi * 0.5) ** 2
        alphas_bar = alphas_bar / alphas_bar[0]
        betas = np.clip(1.0 - (alphas_bar[1:] / alphas_bar[:-1]), 1e-4, 0.999)
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas)
        alphas_cumprod_prev = np.concatenate([[1.0], alphas_cumprod[:-1]])

        # Exact DDPM posterior mean & variance coefficients
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / np.maximum(1.0 - alphas_cumprod, 1e-12)
        posterior_mean_coef1 = np.sqrt(alphas_cumprod_prev) * betas / np.maximum(1.0 - alphas_cumprod, 1e-12)
        posterior_mean_coef2 = np.sqrt(alphas) * (1.0 - alphas_cumprod_prev) / np.maximum(1.0 - alphas_cumprod, 1e-12)

        self.timesteps = torch.arange(self.num_train_steps, device=device, dtype=torch.long)
        self.sqrt_alphas_cumprod = torch.tensor(np.sqrt(alphas_cumprod), dtype=torch.float32, device=device)
        self.sqrt_one_minus_alphas_cumprod = torch.tensor(
            np.sqrt(1.0 - alphas_cumprod), dtype=torch.float32, device=device
        )
        self.posterior_mean_coef1 = torch.tensor(posterior_mean_coef1, dtype=torch.float32, device=device)
        self.posterior_mean_coef2 = torch.tensor(posterior_mean_coef2, dtype=torch.float32, device=device)
        self.sqrt_posterior_variance = torch.tensor(
            np.sqrt(np.maximum(posterior_variance, 0.0)), dtype=torch.float32, device=device
        )

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        s1 = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        s2 = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return s1 * x0 + s2 * noise

    @torch.no_grad()
    def sample_ddpm(
        self,
        model: nn.Module,
        global_cond: torch.Tensor,
        pred_horizon: int,
        action_dim: int,
        clip_vec: Optional[torch.Tensor] = None,
        use_bf16: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """
        Execute full K-step DDPM reverse diffusion in FP32 with BF16 network forward.
        Per-dim clip_vec keeps rot6d & finger joints strictly in [-1, 1] while allowing
        1.35x wrist translation headroom for OOD poses.
        """
        bsz = global_cond.shape[0]
        device = global_cond.device
        x = torch.randn((bsz, pred_horizon, action_dim), device=device, dtype=torch.float32, generator=generator)
        amp_ctx = make_bf16_ctx(device, use_bf16)
        clip_hi = clip_vec.view(1, 1, -1) if clip_vec is not None else None

        for t_int in range(self.num_train_steps - 1, -1, -1):
            t_tensor = self.timesteps[t_int : t_int + 1].expand(bsz)
            with amp_ctx:
                eps_pred = model(x, t_tensor, global_cond)
            eps_pred = eps_pred.float()

            pred_x0 = (x - self.sqrt_one_minus_alphas_cumprod[t_int] * eps_pred) / self.sqrt_alphas_cumprod[t_int]
            if clip_hi is not None:
                pred_x0 = torch.maximum(torch.minimum(pred_x0, clip_hi), -clip_hi)
            else:
                pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)

            if t_int > 0:
                mean = self.posterior_mean_coef1[t_int] * pred_x0 + self.posterior_mean_coef2[t_int] * x
                z = torch.randn(x.shape, device=device, dtype=torch.float32, generator=generator)
                x = mean + self.sqrt_posterior_variance[t_int] * z
            else:
                x = pred_x0

        return x


# ---------------------------------------------------------------------------
# Vectorized EMA Tracker (Zero Per-Step Allocation)
# ---------------------------------------------------------------------------

class FastEMAModel:
    """
    Power-law EMA tracker matching official Diffusion Policy (inv_gamma=1.0, power=0.75,
    max_decay=0.9999) accelerated via fused torch._foreach_lerp_ on cached parameter lists.
    """

    def __init__(self, model: nn.Module, max_decay: float = 0.9999, inv_gamma: float = 1.0, power: float = 0.75):
        assert len(list(model.buffers())) == 0, "FastEMAModel expects GroupNorm/buffer-free backbone."
        self.max_decay = float(max_decay)
        self.inv_gamma = float(inv_gamma)
        self.power = float(power)
        self.step_count = 0
        self.model_params = list(model.parameters())
        self.shadow_params = [p.detach().clone() for p in self.model_params]
        self._use_foreach = hasattr(torch, "_foreach_lerp_")

    @torch.no_grad()
    def update(self):
        self.step_count += 1
        decay = 1.0 - (1.0 + self.step_count / self.inv_gamma) ** (-self.power)
        decay = max(0.0, min(self.max_decay, decay))
        alpha = 1.0 - decay
        if self._use_foreach:
            try:
                torch._foreach_lerp_(self.shadow_params, self.model_params, alpha)
                return
            except RuntimeError:
                self._use_foreach = False
        for sp, mp in zip(self.shadow_params, self.model_params):
            sp.lerp_(mp, alpha)

    @torch.no_grad()
    def copy_to(self, target_model: nn.Module):
        for tp, sp in zip(target_model.parameters(), self.shadow_params):
            tp.data.copy_(sp)


# ---------------------------------------------------------------------------
# Streaming H.264 Video Writer (Native PyAV libx264 -> ffmpeg -> OpenCV)
# ---------------------------------------------------------------------------

class H264VideoWriter:
    """
    Streaming H.264 (yuv420p + faststart) video writer eliminating QuickTime mp4v stutter.
    Priority: native PyAV libx264 (explicit yuv420p reformat) -> probed ffmpeg CLI -> OpenCV.
    """

    def __init__(self, out_path: str, width: int, height: int, fps: int = 30):
        assert width % 2 == 0 and height % 2 == 0, "yuv420p requires even width and height."
        self.out_path = out_path
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.mode = ""
        self._av_mod = None
        self._av_container = None
        self._av_stream = None
        self._proc = None
        self._stderr_file = None
        self._cv_writer = None

        # Priority 1: Native PyAV with libx264 (verified present in container)
        try:
            import av
            if "libx264" in av.codecs_available:
                try:
                    self._av_container = av.open(self.out_path, mode="w", options={"movflags": "+faststart"})
                except Exception:
                    self._av_container = av.open(self.out_path, mode="w")
                stream = self._av_container.add_stream("libx264", rate=self.fps)
                stream.width = self.width
                stream.height = self.height
                stream.pix_fmt = "yuv420p"
                stream.options = {"crf": "18", "preset": "fast"}
                self._av_mod = av
                self._av_stream = stream
                self.mode = "pyav(libx264/yuv420p)"
                return
        except Exception:
            if self._av_container is not None:
                try:
                    self._av_container.close()
                except Exception:
                    pass
            self._av_mod = None
            self._av_container = None
            self._av_stream = None

        # Priority 2: Probed ffmpeg CLI with libx264 and temp-file stderr (deadlock-free)
        candidates = []
        sys_ff = shutil.which("ffmpeg")
        if sys_ff:
            candidates.append(sys_ff)
        try:
            import imageio_ffmpeg
            bundled_ff = imageio_ffmpeg.get_ffmpeg_exe()
            if bundled_ff and bundled_ff not in candidates:
                candidates.append(bundled_ff)
        except Exception:
            pass

        for ffmpeg_bin in candidates:
            try:
                probe = subprocess.run(
                    [ffmpeg_bin, "-hide_banner", "-encoders"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if "libx264" not in probe.stdout:
                    continue
                cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-nostats",
                    "-loglevel", "error",
                    "-f", "rawvideo",
                    "-vcodec", "rawvideo",
                    "-pix_fmt", "rgb24",
                    "-s", f"{self.width}x{self.height}",
                    "-r", str(self.fps),
                    "-i", "-",
                    "-an",
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-crf", "18",
                    "-preset", "fast",
                    "-movflags", "+faststart",
                    self.out_path,
                ]
                self._stderr_file = tempfile.TemporaryFile()
                self._proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=self._stderr_file,
                )
                self.mode = "ffmpeg(libx264/yuv420p)"
                return
            except Exception:
                if self._stderr_file is not None:
                    self._stderr_file.close()
                    self._stderr_file = None
                self._proc = None

        # Priority 3: OpenCV fallback
        for fourcc_str in ("avc1", "H264", "mp4v"):
            vw = cv2.VideoWriter(
                self.out_path,
                cv2.VideoWriter_fourcc(*fourcc_str),
                float(self.fps),
                (self.width, self.height),
            )
            if vw.isOpened():
                self._cv_writer = vw
                self.mode = f"opencv({fourcc_str})"
                return

        raise RuntimeError(f"Could not initialize any video encoder for {self.out_path}")

    def write_rgb(self, frame_rgb: np.ndarray):
        arr = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
        if self._av_container is not None:
            frame = self._av_mod.VideoFrame.from_ndarray(arr, format="rgb24").reformat(format="yuv420p")
            for packet in self._av_stream.encode(frame):
                self._av_container.mux(packet)
        elif self._proc is not None:
            self._proc.stdin.write(arr.tobytes())
        else:
            self._cv_writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

    def close(self):
        if self._av_container is not None:
            try:
                for packet in self._av_stream.encode():
                    self._av_container.mux(packet)
            finally:
                self._av_container.close()
                self._av_container = None
                self._av_stream = None
        elif self._proc is not None:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
            rc = self._proc.wait()
            stderr_msg = ""
            if self._stderr_file is not None:
                self._stderr_file.seek(0)
                stderr_msg = self._stderr_file.read().decode("utf-8", errors="ignore")[-400:]
                self._stderr_file.close()
                self._stderr_file = None
            self._proc = None
            if rc != 0:
                raise RuntimeError(f"ffmpeg encoding failed (code {rc}): {stderr_msg}")
        elif self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


def preflight_verify_video_encoder(vid_dir: str, width: int, height: int, fps: int):
    """0.2-second pre-flight encoder check BEFORE training so video export can never fail at the end."""
    tmp_mp4 = os.path.join(vid_dir, "_preflight_encoder_check.mp4")
    dummy = np.zeros((height, width, 3), dtype=np.uint8)
    try:
        w = H264VideoWriter(tmp_mp4, width=width, height=height, fps=fps)
        mode = w.mode
        try:
            for _ in range(5):
                w.write_rgb(dummy)
        finally:
            w.close()
        fsize = os.path.getsize(tmp_mp4) if os.path.exists(tmp_mp4) else 0
        assert fsize > 200, f"Pre-flight MP4 output too small ({fsize} bytes)."
        print(f"  [Preflight Video Check] OK -> {mode} ({width}x{height} @ {fps}fps, {fsize} bytes)", flush=True)
    finally:
        if os.path.exists(tmp_mp4):
            os.remove(tmp_mp4)


# ---------------------------------------------------------------------------
# Training & Checkpoint Loading (Strict Identical Budget Across Methods)
# ---------------------------------------------------------------------------

def build_unet(
    act_dim: int,
    obs_horizon: int,
    obs_dim: int,
    down_dims: tuple,
    time_emb_dim: int,
    device: torch.device,
) -> ConditionalUnet1D:
    return ConditionalUnet1D(
        action_dim=act_dim,
        global_cond_dim=obs_horizon * obs_dim,
        time_emb_dim=time_emb_dim,
        down_dims=down_dims,
        kernel_size=5,
    ).to(device)


def train_policy_for_method(
    name: str,
    npz_path: str,
    ckpt_path: str,
    device: torch.device,
    obs_horizon: int,
    pred_horizon: int,
    action_horizon: int,
    num_train_steps: int,
    rot6d_layout: str,
    down_dims: tuple,
    time_emb_dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    use_bf16: bool,
) -> dict:
    """Train one paper-faithful state-based Diffusion Policy on verified demos."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    d = np.load(npz_path)
    obs = d["obs"].astype(np.float32)          # (N, 53, 34)
    actions = d["actions"].astype(np.float32)  # (N, 53, 25)
    n_eps, ep_len, obs_dim = obs.shape
    act_dim = actions.shape[-1]
    assert n_eps > 0, f"Empty demonstration dataset: {npz_path}"

    # Paper Appendix A.1: Min-Max [-1, 1] normalization, leaving 6D wrist rotation [3:9] unscaled
    obs_norm = MinMaxNormalizer(obs)
    act_norm = MinMaxNormalizer(actions, identity_dims=(3, 4, 5, 6, 7, 8))

    obs_wins, act_wins = build_training_windows(
        obs_norm.normalize(obs),
        act_norm.normalize(actions),
        obs_horizon=obs_horizon,
        pred_horizon=pred_horizon,
    )

    obs_tensor = torch.from_numpy(obs_wins.reshape(len(obs_wins), -1)).to(device)
    act_tensor = torch.from_numpy(act_wins).to(device)
    n_samples = obs_tensor.shape[0]
    eff_bs = min(batch_size, n_samples)
    steps_per_epoch = max(1, n_samples // eff_bs)

    model = build_unet(act_dim, obs_horizon, obs_dim, down_dims, time_emb_dim, device)
    ema = FastEMAModel(model, max_decay=0.9999, inv_gamma=1.0, power=0.75)
    scheduler = SquaredCosineDDPMScheduler(num_train_steps=num_train_steps, device=device)

    use_fused = (device.type == "cuda") and ("fused" in inspect.signature(torch.optim.AdamW).parameters)
    opt_kwargs = {"lr": lr, "betas": (0.95, 0.999), "weight_decay": 1e-6}
    if use_fused:
        opt_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(model.parameters(), **opt_kwargs)

    total_steps = epochs * steps_per_epoch
    warmup_steps = min(500, max(1, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    lr_sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    n_params = sum(p.numel() for p in model.parameters())
    amp_ctx = make_bf16_ctx(device, use_bf16)
    log_epochs = sorted(set([1, epochs // 10, epochs // 4, epochs // 2, (3 * epochs) // 4, epochs]))

    model.train()
    last_mean_loss = 0.0
    ep_loss_t = torch.zeros((), device=device, dtype=torch.float32)

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_samples, device=device)
        ep_loss_t.zero_()

        # Static batch size every step maximizes cuDNN Tensor Core throughput
        for b_i in range(steps_per_epoch):
            start = b_i * eff_bs
            idx = perm[start : start + eff_bs]
            cond_b = obs_tensor[idx]
            act_b = act_tensor[idx]

            noise = torch.randn_like(act_b)
            t_b = torch.randint(0, num_train_steps, (eff_bs,), device=device, dtype=torch.long)
            noisy_act = scheduler.add_noise(act_b, noise, t_b)

            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                pred_noise = model(noisy_act, t_b, cond_b)
                loss = F.mse_loss(pred_noise, noise)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            lr_sched.step()
            ema.update()

            ep_loss_t += loss.detach().float()

        if ep in log_epochs:
            last_mean_loss = float((ep_loss_t / steps_per_epoch).item())
            el_s = time.time() - t0
            eta_s = el_s * (epochs - ep) / max(1, ep)
            print(
                f"  [{name.upper():<8s}] Epoch {ep:4d}/{epochs} | MSE={last_mean_loss:.6f} | "
                f"LR={optimizer.param_groups[0]['lr']:.2e} | Elapsed={el_s:5.1f}s (ETA {eta_s:5.1f}s)",
                flush=True,
            )

    ema_model = build_unet(act_dim, obs_horizon, obs_dim, down_dims, time_emb_dim, device)
    ema.copy_to(ema_model)
    ema_model.eval()

    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save(
        {
            "method": name,
            "model_state_dict": ema_model.state_dict(),
            "obs_norm": obs_norm.state_dict(),
            "act_norm": act_norm.state_dict(),
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "obs_horizon": obs_horizon,
            "pred_horizon": pred_horizon,
            "action_horizon": action_horizon,
            "num_train_steps": num_train_steps,
            "down_dims": list(down_dims),
            "time_emb_dim": time_emb_dim,
            "rot6d_layout": rot6d_layout,
            "final_loss": float(last_mean_loss),
            "n_demos": int(n_eps),
            "ep_len": int(ep_len),
        },
        ckpt_path,
    )

    elapsed = time.time() - t0
    print(
        f"  [{name.upper():<8s}] Trained {n_eps} demos ({n_samples} windows, {n_params/1e6:.2f}M params) "
        f"in {elapsed:.1f}s | Final MSE={last_mean_loss:.6f} | Saved: {ckpt_path}",
        flush=True,
    )

    return {
        "model": ema_model,
        "scheduler": scheduler,
        "obs_norm": obs_norm,
        "act_norm": act_norm,
        "train_sec": round(elapsed, 1),
        "final_loss": round(float(last_mean_loss), 6),
        "n_params": int(n_params),
        "n_demos": int(n_eps),
        "ep_len": int(ep_len),
        "ckpt_path": ckpt_path,
    }


def load_policy_checkpoint(ckpt_path: str, device: torch.device) -> dict:
    """Reload a saved Diffusion Policy checkpoint for zero-retrain evaluation/video rendering."""
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)

    down_dims = tuple(ckpt.get("down_dims", (256, 512, 1024)))
    time_emb_dim = int(ckpt.get("time_emb_dim", 256))
    obs_dim = int(ckpt["obs_dim"])
    act_dim = int(ckpt["act_dim"])
    obs_horizon = int(ckpt["obs_horizon"])

    model = build_unet(act_dim, obs_horizon, obs_dim, down_dims, time_emb_dim, device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    return {
        "model": model,
        "scheduler": SquaredCosineDDPMScheduler(int(ckpt["num_train_steps"]), device=device),
        "obs_norm": MinMaxNormalizer.from_state_dict(ckpt["obs_norm"]),
        "act_norm": MinMaxNormalizer.from_state_dict(ckpt["act_norm"]),
        "train_sec": 0.0,
        "final_loss": round(float(ckpt.get("final_loss", 0.0)), 6),
        "n_params": int(n_params),
        "n_demos": int(ckpt.get("n_demos", 200)),
        "ep_len": int(ckpt.get("ep_len", 53)),
        "ckpt_path": ckpt_path,
    }


# ---------------------------------------------------------------------------
# Closed-Loop Receding-Horizon Evaluation + Ego-Centric Rendering
# ---------------------------------------------------------------------------

def make_ego_camera(
    base_drill_pos: np.ndarray,
    azimuth: float = -35.0,
    elevation: float = -32.0,
    distance: float = 0.62,
) -> mujoco.MjvCamera:
    """Create ego-centric left-hand POV camera matching raw_input_1s_30fps.mp4."""
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [
        float(base_drill_pos[0]) + 0.03,
        float(base_drill_pos[1]) + 0.01,
        float(base_drill_pos[2]) + 0.11,
    ]
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam


def rollout_policy_episode(
    env: LeapDrillSimEnv,
    policy_pack: dict,
    rot6d_to_quat_fn,
    base_drill_pos: np.ndarray,
    base_drill_quat: np.ndarray,
    home_pos: np.ndarray,
    home_quat: np.ndarray,
    home_qpos: np.ndarray,
    dx: float,
    dy: float,
    dyaw: float,
    jitter: np.ndarray,
    ep_len: int,
    n_reach: int,
    hold_frames: int,
    obs_horizon: int,
    pred_horizon: int,
    action_horizon: int,
    clip_vec: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
    ddpm_seed: int,
    renderer: Optional[mujoco.Renderer] = None,
    camera: Optional[mujoco.MjvCamera] = None,
) -> dict:
    """Execute one closed-loop receding-horizon episode with full 100-step DDPM inference."""
    R_yaw = Rotation.from_euler("z", dyaw).as_matrix()
    dp_new = base_drill_pos + np.array([dx, dy, 0.0], dtype=np.float64)
    dq_new = mat_to_quat_wxyz(R_yaw @ quat_wxyz_to_mat(base_drill_quat))
    dq_new /= np.linalg.norm(dq_new) + 1e-12

    hp_init = home_pos + np.asarray(jitter, dtype=np.float64)
    hq_init = home_quat.copy()
    q_open = np.clip(home_qpos, env.q_lb, env.q_ub)

    env.reset(dp_new, dq_new, hp_init, hq_init, q_open)
    p0 = env.get_drill_pose()[0].copy()
    z0 = float(p0[2])

    model = policy_pack["model"]
    scheduler = policy_pack["scheduler"]
    obs_norm = policy_pack["obs_norm"]
    act_norm = policy_pack["act_norm"]
    act_dim = len(act_norm.offset)

    init_obs = np.asarray(env.get_state_obs(), dtype=np.float32)
    obs_buf = deque([init_obs.copy() for _ in range(obs_horizon)], maxlen=obs_horizon)
    action_queue = deque()

    gen = torch.Generator(device=device)
    gen.manual_seed(ddpm_seed)

    lifts_cm, forces_n, fingers_list, pen_mm_list = [], [], [], []
    frames = []
    frame_telemetry = []
    reach_shift_cm = 0.0

    for k in range(ep_len):
        if len(action_queue) == 0:
            obs_seq = np.stack(list(obs_buf), axis=0)
            cond_np = obs_norm.normalize(obs_seq).reshape(1, -1)
            cond_t = torch.from_numpy(cond_np).to(device=device, dtype=torch.float32)
            pred_norm = scheduler.sample_ddpm(
                model=model,
                global_cond=cond_t,
                pred_horizon=pred_horizon,
                action_dim=act_dim,
                clip_vec=clip_vec,
                use_bf16=use_bf16,
                generator=gen,
            )[0].cpu().numpy()
            pred_act = act_norm.unnormalize(pred_norm)
            for a_step in range(action_horizon):
                action_queue.append(pred_act[a_step])

        act = action_queue.popleft()
        t_pos = act[0:3].astype(np.float64)
        t_quat = rot6d_to_quat_fn(act[3:9])
        t_q = np.clip(act[9:25].astype(np.float64), env.q_lb, env.q_ub)

        env.step_control(t_pos, t_quat, t_q, n_substeps=25)

        if not (np.all(np.isfinite(env.data.qpos)) and np.all(np.isfinite(env.data.qvel))):
            return {
                "success": False,
                "safe_success": False,
                "grasp_ok": False,
                "reach_ok": False,
                "diverged": True,
                "hold_lift_cm": -99.0,
                "min_hold_lift_cm": -99.0,
                "reach_shift_cm": reach_shift_cm,
                "mean_force_n": 0.0,
                "peak_force_n": 999.0,
                "mean_fingers": 0.0,
                "end_fingers": 0,
                "max_pen_mm": 99.0,
                "frames": frames,
                "frame_telemetry": frame_telemetry,
            }

        obs_buf.append(np.asarray(env.get_state_obs(), dtype=np.float32))
        dp, _ = env.get_drill_pose()
        lift_cm = float((dp[2] - z0) * 100.0)
        tel = env.get_contact_telemetry()

        lifts_cm.append(lift_cm)
        forces_n.append(float(tel["normal_force_n"]))
        fingers_list.append(int(tel["n_fingers_contact"]))
        pen_mm_list.append(float(tel["max_pen_mm"]))

        if k < n_reach:
            reach_shift_cm = max(reach_shift_cm, float(np.linalg.norm(dp[:2] - p0[:2]) * 100.0))

        if renderer is not None and camera is not None:
            renderer.update_scene(env.data, camera=camera)
            frames.append(renderer.render().copy())
            frame_telemetry.append((lift_cm, float(tel["normal_force_n"]), int(tel["n_fingers_contact"])))

    hold_start = max(0, ep_len - hold_frames)
    hold_lift = float(lifts_cm[-1])
    min_hold_lift = float(min(lifts_cm[hold_start:]))
    end_fingers = int(fingers_list[-1])
    drop_idx = max(hold_start, len(lifts_cm) - 4)
    end_drop = max(0.0, float(lifts_cm[drop_idx] - lifts_cm[-1]))

    stat_start = min(n_reach + 14, max(0, len(forces_n) - 1))
    mean_force = float(np.mean(forces_n[stat_start:]))
    peak_force = float(max(forces_n))
    mean_fingers = float(np.mean(fingers_list[stat_start:]))
    max_pen = float(max(pen_mm_list))

    reach_ok = bool(reach_shift_cm < 1.0)
    grasp_ok = bool(hold_lift >= 10.0 and min_hold_lift >= 9.0 and end_fingers >= 1 and end_drop < 1.0)
    success = bool(reach_ok and grasp_ok)
    safe_success = bool(success and peak_force < 200.0)

    return {
        "success": success,
        "safe_success": safe_success,
        "grasp_ok": grasp_ok,
        "reach_ok": reach_ok,
        "diverged": False,
        "hold_lift_cm": round(hold_lift, 2),
        "min_hold_lift_cm": round(min_hold_lift, 2),
        "reach_shift_cm": round(reach_shift_cm, 2),
        "mean_force_n": round(mean_force, 2),
        "peak_force_n": round(peak_force, 1),
        "mean_fingers": round(mean_fingers, 2),
        "end_fingers": end_fingers,
        "max_pen_mm": round(max_pen, 2),
        "frames": frames,
        "frame_telemetry": frame_telemetry,
    }


def summarize_suite(results: list[dict]) -> dict:
    """Aggregate closed-loop evaluation metrics over a test pose suite."""
    n = max(1, len(results))
    n_succ = sum(int(r["success"]) for r in results)
    n_safe = sum(int(r["safe_success"]) for r in results)
    n_grasp = sum(int(r["grasp_ok"]) for r in results)
    n_reach = sum(int(r["reach_ok"]) for r in results)

    valid = [r for r in results if not r["diverged"]]
    succ_r = [r for r in results if r["success"]]

    return {
        "n_episodes": len(results),
        "n_success": n_succ,
        "success_rate_pct": round(100.0 * n_succ / n, 1),
        "safe_success_rate_pct": round(100.0 * n_safe / n, 1),
        "grasp_rate_pct": round(100.0 * n_grasp / n, 1),
        "reach_clean_pct": round(100.0 * n_reach / n, 1),
        "mean_all_lift_cm": round(float(np.mean([r["hold_lift_cm"] for r in valid])) if valid else 0.0, 2),
        "mean_ok_lift_cm": round(float(np.mean([r["hold_lift_cm"] for r in succ_r])) if succ_r else 0.0, 2),
        "mean_peak_force_n": round(float(np.mean([r["peak_force_n"] for r in valid])) if valid else 0.0, 1),
        "max_peak_force_n": round(float(max([r["peak_force_n"] for r in valid])) if valid else 0.0, 1),
        "mean_fingers": round(float(np.mean([r["mean_fingers"] for r in valid])) if valid else 0.0, 2),
        "max_pen_mm": round(float(max([r["max_pen_mm"] for r in valid])) if valid else 0.0, 2),
    }


def compose_full_three_panel_video(
    out_video_path: str,
    id_runs_by_method: dict,
    suite_id: list,
    ep_len: int,
    panel_w: int,
    panel_h: int,
    fps: int = 30,
):
    """
    Stitch all unseen ID episodes into one smooth 30fps H.264 synchronized 3-panel MP4
    (GT | Baseline | Ours) with live cumulative success rate HUD and causal telemetry.
    """
    n_eps = len(suite_id)
    if n_eps == 0:
        return

    os.makedirs(os.path.dirname(out_video_path), exist_ok=True)
    font = cv2.FONT_HERSHEY_SIMPLEX
    titles = {
        "gt": ("GT (Oracle)", (90, 220, 130)),
        "baseline": ("Baseline (WiLoR)", (245, 165, 65)),
        "ours": ("Ours (AffHandGen)", (80, 200, 255)),
    }

    top_bar_h = 64  # Leaves clean margin below macOS QuickTime hover chrome
    total_w = panel_w * 3
    total_h = panel_h + top_bar_h

    writer = H264VideoWriter(out_video_path, width=total_w, height=total_h, fps=fps)
    n_written = 0
    cum_ok = {"gt": 0, "baseline": 0, "ours": 0}

    try:
        for ep_i in range(n_eps):
            dx, dy, dyaw, _ = suite_id[ep_i]
            ep_runs = {m: id_runs_by_method[m][ep_i] for m in ["gt", "baseline", "ours"]}

            # Pad frames if any episode terminated early due to divergence
            for m in ["gt", "baseline", "ours"]:
                run = ep_runs[m]
                if len(run["frames"]) < ep_len:
                    pad_img = (
                        run["frames"][-1].copy()
                        if run["frames"]
                        else np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
                    )
                    pad_tel = run["frame_telemetry"][-1] if run["frame_telemetry"] else (0.0, 0.0, 0)
                    while len(run["frames"]) < ep_len:
                        run["frames"].append(pad_img)
                        run["frame_telemetry"].append(pad_tel)

            running_pk = {"gt": 0.0, "baseline": 0.0, "ours": 0.0}
            last_composite = None

            for f_i in range(ep_len):
                reveal_result = f_i >= ep_len - 10
                top_bar = np.full((top_bar_h, total_w, 3), 20, dtype=np.uint8)
                header = (
                    f"Closed-Loop Diffusion Policy (1.0x Gravity) | Unseen ID Trial {ep_i+1:02d}/{n_eps:02d} | "
                    f"dx={dx*100:+.1f}cm, dy={dy*100:+.1f}cm, yaw={np.degrees(dyaw):+.1f}deg | "
                    f"Step {f_i+1:02d}/{ep_len}"
                )
                cv2.putText(top_bar, header, (16, 46), font, 0.56, (235, 235, 235), 1, cv2.LINE_AA)

                row_panels = []
                for m in ["gt", "baseline", "ours"]:
                    run = ep_runs[m]
                    img = run["frames"][f_i].copy()
                    lift_cm, force_n, n_fing = run["frame_telemetry"][f_i]
                    running_pk[m] = max(running_pk[m], force_n)
                    label, color = titles[m]

                    # Live cumulative SR updates as each trial completes its hold phase
                    done_n = ep_i + 1 if reveal_result else ep_i
                    done_ok = cum_ok[m] + (int(run["success"]) if reveal_result else 0)
                    sr_txt = (
                        f"SR:{100.0 * done_ok / done_n:5.1f}% ({done_ok:02d}/{done_n:02d})"
                        if done_n > 0
                        else "SR:  --  (00/00)"
                    )

                    cv2.rectangle(img, (0, 0), (panel_w, 38), (18, 18, 18), -1)
                    cv2.putText(img, label, (10, 26), font, 0.54, color, 2, cv2.LINE_AA)
                    (sr_w, _), _ = cv2.getTextSize(sr_txt, font, 0.48, 1)
                    cv2.putText(img, sr_txt, (panel_w - sr_w - 10, 26), font, 0.48, (240, 240, 240), 1, cv2.LINE_AA)

                    cv2.rectangle(img, (0, panel_h - 34), (panel_w, panel_h), (18, 18, 18), -1)
                    stat_txt = f"Lift:{lift_cm:4.1f}cm | F:{force_n:4.0f}N (pk:{running_pk[m]:.0f}N) | Fg:{n_fing}"
                    cv2.putText(img, stat_txt, (8, panel_h - 11), font, 0.41, (230, 230, 230), 1, cv2.LINE_AA)

                    if reveal_result:
                        status_txt = "PASS" if run["success"] else "FAIL"
                        status_col = (70, 230, 110) if run["success"] else (240, 75, 75)
                        (st_w, _), _ = cv2.getTextSize(status_txt, font, 0.52, 2)
                        cv2.putText(
                            img, status_txt, (panel_w - st_w - 10, panel_h - 11), font, 0.52, status_col, 2, cv2.LINE_AA
                        )

                    row_panels.append(img)

                composite = np.vstack([top_bar, np.hstack(row_panels)])
                last_composite = composite
                writer.write_rgb(composite)
                n_written += 1

            for m in ["gt", "baseline", "ours"]:
                cum_ok[m] += int(ep_runs[m]["success"])

            # Hold 0.4s (12 frames @ 30fps) between trials; 1.0s (30 frames) on final trial
            if last_composite is not None:
                pause_frames = fps if ep_i == n_eps - 1 else 12
                for _ in range(pause_frames):
                    writer.write_rgb(last_composite)
                    n_written += 1
    finally:
        writer.close()

    dur_sec = n_written / float(fps)
    print(
        f"\n[SAVED] Full {n_eps}-Episode 3-Panel Ego Video "
        f"({n_written} frames @ {fps}fps, {dur_sec:.1f}s, {writer.mode}): {out_video_path}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Paper-Faithful Closed-Loop Diffusion Policy (GT / Baseline / Ours)")
    parser.add_argument("--sim_dir", type=str, default="experiments/02_035_power_drill_heavy_occ/simulation")
    parser.add_argument("--obs_horizon", type=int, default=2)
    parser.add_argument("--pred_horizon", type=int, default=16)
    parser.add_argument("--action_horizon", type=int, default=8)
    parser.add_argument("--train_diff_steps", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=4500, help="Paper Sec 5.2 standard: 4500 epochs for state policy")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--n_eval_id", type=int, default=30, help="Unseen in-distribution test poses (+-8cm, +-20deg)")
    parser.add_argument("--n_eval_ood", type=int, default=20, help="Out-of-distribution stress test poses (+-10cm, +-25deg)")
    parser.add_argument("--cam_azimuth", type=float, default=-35.0, help="Ego-centric left-hand camera azimuth (deg)")
    parser.add_argument("--cam_elevation", type=float, default=-32.0, help="Ego-centric camera elevation (deg)")
    parser.add_argument("--cam_distance", type=float, default=0.62, help="Ego-centric camera distance (m)")
    parser.add_argument("--video_fps", type=int, default=30, help="Output video FPS (30 matches raw_input_1s_30fps.mp4)")
    parser.add_argument("--eval_only", action="store_true", help="Skip training and reload saved .pt checkpoints")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    assert args.pred_horizon % 4 == 0, "pred_horizon must be divisible by 4 for 2-stage U-Net downsampling."
    assert 1 <= args.action_horizon <= args.pred_horizon, "Require 1 <= action_horizon <= pred_horizon."
    assert args.obs_horizon >= 1, "obs_horizon must be >= 1."

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (device.type == "cuda") and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    down_dims = (256, 512, 1024)
    time_emb_dim = 256

    xml_path = os.path.join(args.sim_dir, "scene_leap_drill_1x.xml")
    ds_dir = os.path.join(args.sim_dir, "datasets")
    pol_dir = os.path.join(args.sim_dir, "policies")
    vid_dir = os.path.join(args.sim_dir, "videos")
    met_dir = os.path.join(args.sim_dir, "metrics")
    os.makedirs(pol_dir, exist_ok=True)
    os.makedirs(vid_dir, exist_ok=True)
    os.makedirs(met_dir, exist_ok=True)

    rot6d_to_quat_fn, rot6d_mode = build_rot6d_to_quat_fn()

    # Probe rendering geometry & run 0.2s pre-flight H.264 encoder check BEFORE training
    env_probe = LeapDrillSimEnv(xml_path)
    try:
        off_w = int(env_probe.model.vis.global_.offwidth)
        off_h = int(env_probe.model.vis.global_.offheight)
    finally:
        env_probe.close()
    panel_w = (min(480, off_w) // 16) * 16
    panel_h = (min(360, off_h) // 16) * 16

    # Load and verify identical shared physical metadata across all 3 datasets
    shared_meta = None
    n_demos_map = {}
    for name in ["gt", "baseline", "ours"]:
        d = np.load(os.path.join(ds_dir, f"demos_{name}_22dof.npz"))
        n_demos_map[name] = int(d["obs"].shape[0])
        assert n_demos_map[name] > 0, f"Zero verified demos for {name}"
        meta = {
            "base_drill_pos": d["base_drill_pos"].astype(np.float64),
            "base_drill_quat": d["base_drill_quat"].astype(np.float64),
            "home_pos": d["home_pos"].astype(np.float64),
            "home_quat": d["home_quat"].astype(np.float64),
            "home_qpos": d["home_qpos"].astype(np.float64),
            "n_reach": int(d["n_reach"]),
            "hold_frames": int(d["hold_frames"]),
            "ep_len": int(d["obs"].shape[1]),
            "act_dim": int(d["actions"].shape[2]),
        }
        if shared_meta is None:
            shared_meta = meta
        else:
            assert np.allclose(meta["base_drill_pos"], shared_meta["base_drill_pos"], atol=1e-5)
            assert quat_angle_deg(meta["base_drill_quat"], shared_meta["base_drill_quat"]) < 1e-2
            assert np.allclose(meta["home_pos"], shared_meta["home_pos"], atol=1e-5)
            assert quat_angle_deg(meta["home_quat"], shared_meta["home_quat"]) < 1e-2
            assert np.allclose(meta["home_qpos"], shared_meta["home_qpos"], atol=1e-5)
            assert (
                meta["n_reach"] == shared_meta["n_reach"]
                and meta["hold_frames"] == shared_meta["hold_frames"]
                and meta["ep_len"] == shared_meta["ep_len"]
                and meta["act_dim"] == shared_meta["act_dim"]
            )

    # Per-dim DDPM clipping: strict [-1, 1] on rot6d & 16 finger joints; 1.35x on wrist XYZ for OOD
    clip_vec = torch.ones(shared_meta["act_dim"], device=device, dtype=torch.float32)
    clip_vec[0:3] = 1.35

    print("=" * 114)
    print("[Step 3] Paper-Faithful Closed-Loop Diffusion Policy (GT / Baseline / Ours)")
    print(
        f"  Device={device} (bf16={use_bf16}) | Demos={n_demos_map} | U-Net={down_dims} | "
        f"Rot6D={rot6d_mode} | To={args.obs_horizon}, Tp={args.pred_horizon}, Ta={args.action_horizon}"
    )
    print(
        f"  Diffusion: DDPM {args.train_diff_steps} train / {args.train_diff_steps} eval | "
        f"Epochs={args.epochs}, bs={args.batch_size}, lr={args.lr:.0e} | "
        f"EgoCam=(az={args.cam_azimuth}, el={args.cam_elevation}, d={args.cam_distance}) @ {args.video_fps}fps"
    )
    preflight_verify_video_encoder(vid_dir, width=panel_w * 3, height=panel_h + 64, fps=args.video_fps)
    print("=" * 114, flush=True)

    # 1. Train or reload identical Diffusion Policy checkpoints
    policies = {}
    for name in ["gt", "baseline", "ours"]:
        ckpt_path = os.path.join(pol_dir, f"dp_{name}_22dof_paper.pt")
        if args.eval_only:
            print(f"\n>>> Loading Checkpoint [{name.upper()}]: {ckpt_path}", flush=True)
            policies[name] = load_policy_checkpoint(ckpt_path, device)
        else:
            print(f"\n>>> Training Diffusion Policy [{name.upper()}] ...", flush=True)
            policies[name] = train_policy_for_method(
                name=name,
                npz_path=os.path.join(ds_dir, f"demos_{name}_22dof.npz"),
                ckpt_path=ckpt_path,
                device=device,
                obs_horizon=args.obs_horizon,
                pred_horizon=args.pred_horizon,
                action_horizon=args.action_horizon,
                num_train_steps=args.train_diff_steps,
                rot6d_layout=rot6d_mode,
                down_dims=down_dims,
                time_emb_dim=time_emb_dim,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                use_bf16=use_bf16,
            )

    # 2. Generate shared unseen test suites (strictly disjoint from training seed 42)
    rng_id = np.random.default_rng(999)
    suite_id = [
        (
            float(rng_id.uniform(-0.08, 0.08)),
            float(rng_id.uniform(-0.08, 0.08)),
            float(np.radians(rng_id.uniform(-20.0, 20.0))),
            rng_id.uniform(-0.003, 0.003, size=3),
        )
        for _ in range(args.n_eval_id)
    ]

    rng_ood = np.random.default_rng(1999)
    suite_ood = []
    while len(suite_ood) < args.n_eval_ood:
        dx = float(rng_ood.uniform(-0.10, 0.10))
        dy = float(rng_ood.uniform(-0.10, 0.10))
        dyaw_deg = float(rng_ood.uniform(-25.0, 25.0))
        if abs(dx) > 0.08 or abs(dy) > 0.08 or abs(dyaw_deg) > 20.0:
            jitter = rng_ood.uniform(-0.005, 0.005, size=3)
            suite_ood.append((dx, dy, float(np.radians(dyaw_deg)), jitter))

    # 3. Closed-loop physical evaluation in 1.0x gravity MuJoCo (recording all ID episodes)
    print("\n" + "=" * 114)
    print(f">>> Running Full 100-Step DDPM Closed-Loop Evaluation ({args.n_eval_id} ID + {args.n_eval_ood} OOD) ...", flush=True)
    eval_summary = {}
    id_runs_by_method = {}
    env = LeapDrillSimEnv(xml_path)
    try:
        renderer = mujoco.Renderer(env.model, height=panel_h, width=panel_w)
        camera = make_ego_camera(
            shared_meta["base_drill_pos"],
            azimuth=args.cam_azimuth,
            elevation=args.cam_elevation,
            distance=args.cam_distance,
        )
        try:
            for name in ["gt", "baseline", "ours"]:
                t_ev = time.time()
                res_id = [
                    rollout_policy_episode(
                        env=env,
                        policy_pack=policies[name],
                        rot6d_to_quat_fn=rot6d_to_quat_fn,
                        base_drill_pos=shared_meta["base_drill_pos"],
                        base_drill_quat=shared_meta["base_drill_quat"],
                        home_pos=shared_meta["home_pos"],
                        home_quat=shared_meta["home_quat"],
                        home_qpos=shared_meta["home_qpos"],
                        dx=dx,
                        dy=dy,
                        dyaw=dyaw,
                        jitter=jit,
                        ep_len=shared_meta["ep_len"],
                        n_reach=shared_meta["n_reach"],
                        hold_frames=shared_meta["hold_frames"],
                        obs_horizon=args.obs_horizon,
                        pred_horizon=args.pred_horizon,
                        action_horizon=args.action_horizon,
                        clip_vec=clip_vec,
                        device=device,
                        use_bf16=use_bf16,
                        ddpm_seed=1000 + i,
                        renderer=renderer,
                        camera=camera,
                    )
                    for i, (dx, dy, dyaw, jit) in enumerate(suite_id)
                ]
                id_runs_by_method[name] = res_id

                res_ood = [
                    rollout_policy_episode(
                        env=env,
                        policy_pack=policies[name],
                        rot6d_to_quat_fn=rot6d_to_quat_fn,
                        base_drill_pos=shared_meta["base_drill_pos"],
                        base_drill_quat=shared_meta["base_drill_quat"],
                        home_pos=shared_meta["home_pos"],
                        home_quat=shared_meta["home_quat"],
                        home_qpos=shared_meta["home_qpos"],
                        dx=dx,
                        dy=dy,
                        dyaw=dyaw,
                        jitter=jit,
                        ep_len=shared_meta["ep_len"],
                        n_reach=shared_meta["n_reach"],
                        hold_frames=shared_meta["hold_frames"],
                        obs_horizon=args.obs_horizon,
                        pred_horizon=args.pred_horizon,
                        action_horizon=args.action_horizon,
                        clip_vec=clip_vec,
                        device=device,
                        use_bf16=use_bf16,
                        ddpm_seed=2000 + i,
                        renderer=None,
                        camera=None,
                    )
                    for i, (dx, dy, dyaw, jit) in enumerate(suite_ood)
                ]

                sum_id = summarize_suite(res_id)
                sum_ood = summarize_suite(res_ood)
                eval_summary[name] = {
                    "n_demos": policies[name]["n_demos"],
                    "train_sec": policies[name]["train_sec"],
                    "final_mse_loss": policies[name]["final_loss"],
                    "n_params": policies[name]["n_params"],
                    "in_distribution": sum_id,
                    "out_of_distribution": sum_ood,
                }
                print(
                    f"  [{name.upper():<8s}] ID({args.n_eval_id}): SR={sum_id['success_rate_pct']:5.1f}% "
                    f"(Safe<200N={sum_id['safe_success_rate_pct']:5.1f}%) Lift={sum_id['mean_all_lift_cm']:5.2f}cm "
                    f"PkF={sum_id['mean_peak_force_n']:5.1f}N Fing={sum_id['mean_fingers']:.2f} | "
                    f"OOD({args.n_eval_ood}): SR={sum_ood['success_rate_pct']:5.1f}% "
                    f"(Safe={sum_ood['safe_success_rate_pct']:5.1f}%) Lift={sum_ood['mean_all_lift_cm']:5.2f}cm | "
                    f"{time.time() - t_ev:.1f}s",
                    flush=True,
                )
        finally:
            renderer.close()
    finally:
        env.close()

    # Save JSON and print final comparative tables BEFORE video encoding (crash-safe)
    print("\n" + "=" * 114)
    print(f"=== Final Closed-Loop Diffusion Policy Results: In-Distribution ({args.n_eval_id} Unseen Poses, +-8cm / +-20deg) ===")
    print(
        f"{'Method':<10s} | {'SR(%)':>7s} | {'SafeSR(<200N)':>13s} | {'AllLift':>8s} | "
        f"{'OkLift':>8s} | {'MeanPkF':>8s} | {'MaxPkF':>8s} | {'Fingers':>7s} | {'MaxPen':>7s}"
    )
    print("-" * 114)
    for name in ["gt", "baseline", "ours"]:
        s = eval_summary[name]["in_distribution"]
        print(
            f"{name.upper():<10s} | {s['success_rate_pct']:6.1f}% | {s['safe_success_rate_pct']:12.1f}% | "
            f"{s['mean_all_lift_cm']:6.2f}cm | {s['mean_ok_lift_cm']:6.2f}cm | "
            f"{s['mean_peak_force_n']:7.1f}N | {s['max_peak_force_n']:7.1f}N | "
            f"{s['mean_fingers']:7.2f} | {s['max_pen_mm']:5.2f}mm"
        )

    print(f"\n=== Final Closed-Loop Diffusion Policy Results: Out-of-Distribution ({args.n_eval_ood} Unseen Poses, +-10cm / +-25deg) ===")
    print(
        f"{'Method':<10s} | {'SR(%)':>7s} | {'SafeSR(<200N)':>13s} | {'AllLift':>8s} | "
        f"{'OkLift':>8s} | {'MeanPkF':>8s} | {'MaxPkF':>8s} | {'Fingers':>7s} | {'MaxPen':>7s}"
    )
    print("-" * 114)
    for name in ["gt", "baseline", "ours"]:
        s = eval_summary[name]["out_of_distribution"]
        print(
            f"{name.upper():<10s} | {s['success_rate_pct']:6.1f}% | {s['safe_success_rate_pct']:12.1f}% | "
            f"{s['mean_all_lift_cm']:6.2f}cm | {s['mean_ok_lift_cm']:6.2f}cm | "
            f"{s['mean_peak_force_n']:7.1f}N | {s['max_peak_force_n']:7.1f}N | "
            f"{s['mean_fingers']:7.2f} | {s['max_pen_mm']:5.2f}mm"
        )

    out_json = os.path.join(met_dir, "diffusion_policy_eval_summary_paper.json")
    with open(out_json, "w") as f:
        json.dump(
            {
                "config": vars(args),
                "down_dims": list(down_dims),
                "rot6d_layout": rot6d_mode,
                "methods": eval_summary,
            },
            f,
            indent=4,
        )
    print(f"\n[SAVED] Evaluation summary: {out_json}", flush=True)

    # 4. Compose full 30-episode 30fps H.264 synchronized 3-panel ego-centric comparison MP4
    out_vid = os.path.join(vid_dir, f"diffusion_policy_3panel_{args.n_eval_id}eps_ego.mp4")
    compose_full_three_panel_video(
        out_video_path=out_vid,
        id_runs_by_method=id_runs_by_method,
        suite_id=suite_id,
        ep_len=shared_meta["ep_len"],
        panel_w=panel_w,
        panel_h=panel_h,
        fps=args.video_fps,
    )


if __name__ == "__main__":
    main()