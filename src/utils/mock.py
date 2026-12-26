"""8DOF 相机振动模拟 — 窄带随机生成 + 单应(8DOF)振动施加。"""

from __future__ import annotations

import numpy as np
import cv2
from scipy.signal import butter, sosfiltfilt


def _nband_noise(
    n: int, fs: float, fc: float, bw: float, amp: float, rng: np.random.Generator
) -> np.ndarray:
    """生成窄带随机噪声序列。

    白噪声 → 巴特沃斯带通滤波 → 归一化至目标 RMS 振幅。
    若带宽过窄（low ≥ high），降级为同频正弦波 + 随机相位。

    Parameters
    ----------
    n : int
        样本数。
    fs : float
        采样率 (Hz)。
    fc : float
        中心频率 (Hz)。
    bw : float
        带宽 (Hz, -3dB)。
    amp : float
        输出信号 RMS 振幅。
    rng : np.random.Generator
        随机数生成器。

    Returns
    -------
    np.ndarray
        长度为 n 的窄带随机信号。
    """
    extra = min(n, 500)
    noise = rng.normal(0, 1, n + extra)
    low = max(1e-6, (fc - bw / 2) / (fs / 2))
    high = min(1 - 1e-6, (fc + bw / 2) / (fs / 2))

    if low >= high:
        # 降级为窄带正弦 + 随机相位
        phase = rng.uniform(0, 2 * np.pi)
        t = np.arange(n + extra, dtype=np.float64) / fs
        sig = amp * np.sin(2 * np.pi * fc * t + phase)
        return sig[-n:]

    sos = butter(4, [low, high], btype="band", output="sos")
    sig = sosfiltfilt(sos, noise)
    sig = sig[-n:]  # 去除瞬态
    rms = np.std(sig)
    if rms > 1e-12:
        sig = sig / rms * amp
    return sig.astype(np.float64)


def _rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """合成旋转矩阵（面内 roll + 面外 pitch/yaw）。

    Parameters
    ----------
    roll : float
        绕 Z 轴旋转角（面内）(rad)。
    pitch : float
        绕 X 轴旋转角（面外）(rad)。
    yaw : float
        绕 Y 轴旋转角（面外）(rad)。

    Returns
    -------
    np.ndarray
        3x3 旋转矩阵 R = Rz(roll) @ Ry(yaw) @ Rx(pitch)。
    """
    cx, sx = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cz, sz = np.cos(roll), np.sin(roll)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def generate_homography_vibration(
    n_frames: int,
    fps: float,
    K: np.ndarray,
    rot_modes: list[tuple[float, float, float]] | None = None,
    rot_scale: float = 1.0,
    noise_std: float = 0.3,
    rng_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """生成 8DOF 单应振动（面内 roll + 面外 pitch/yaw + 双轴平移底噪）。

    用窄带随机过程生成 roll/pitch/yaw 角时程与双轴平移底噪，
    结合内参 K 转换为每帧的 3x3 单应矩阵 H_i = K R K^{-1} + 平移。
    单应模型可同时表征面内与面外旋转引起的透视形变。
    使用随机种子保证可复现。

    Parameters
    ----------
    n_frames : int
        帧数。
    fps : float
        帧率 (Hz)。
    K : np.ndarray
        相机内参矩阵 (3x3)。
    rot_modes : list of (freq_hz, bandwidth_hz, amplitude_rad), optional
        旋转角窄带模式列表，roll/pitch/yaw 共享。默认:
        - 2.0 Hz, 带宽 0.3 Hz, 振幅 0.0005 rad
        - 5.0 Hz, 带宽 0.5 Hz, 振幅 0.0003 rad
        - 12.0 Hz, 带宽 1.0 Hz, 振幅 0.0002 rad
    rot_scale : float
        全局旋转振幅缩放因子。
    noise_std : float
        双轴平移底噪标准差 (px)。
    rng_seed : int
        随机种子，默认 42。

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (H_list, params_8dof)
        - H_list: (N, 3, 3) 各帧单应矩阵（h33 归一化为 1）
        - params_8dof: (N, 8) [h11, h12, h13, h21, h22, h23, h31, h32]
    """
    if rot_modes is None:
        rot_modes = [
            (2.0, 0.3, 0.0005),
            (5.0, 0.5, 0.0003),
            (12.0, 1.0, 0.0002),
        ]

    rng = np.random.default_rng(rng_seed)

    # roll/pitch/yaw 角时程（共享同一组窄带模式）
    angles = {}
    for name in ("roll", "pitch", "yaw"):
        sig = np.zeros(n_frames, dtype=np.float64)
        ang_rng = rng.spawn(1)[0]
        mode_sub_rngs = ang_rng.spawn(len(rot_modes))
        for (freq, bw, amp), mrng in zip(rot_modes, mode_sub_rngs):
            sig += _nband_noise(n_frames, fps, freq, bw, amp, mrng)
        angles[name] = (sig - sig[0]) * rot_scale

    # 平移底噪
    trans_rng = rng.spawn(1)[0]
    dx_noise = trans_rng.normal(0, noise_std, n_frames)
    dy_noise = trans_rng.normal(0, noise_std, n_frames)
    dx_noise = dx_noise - dx_noise[0]
    dy_noise = dy_noise - dy_noise[0]

    K_inv = np.linalg.inv(K).astype(np.float64)

    H_list = np.zeros((n_frames, 3, 3), dtype=np.float64)
    params_8dof = np.zeros((n_frames, 8), dtype=np.float64)

    for i in range(n_frames):
        R = _rotation_matrix(angles["roll"][i], angles["pitch"][i], angles["yaw"][i])
        H = K @ R @ K_inv
        H[0, 2] += dx_noise[i]
        H[1, 2] += dy_noise[i]
        H = H / H[2, 2]
        H_list[i] = H
        params_8dof[i] = [H[0, 0], H[0, 1], H[0, 2], H[1, 0], H[1, 1], H[1, 2], H[2, 0], H[2, 1]]

    roll_deg = np.rad2deg(angles["roll"])
    pitch_deg = np.rad2deg(angles["pitch"])
    yaw_deg = np.rad2deg(angles["yaw"])
    print(f"  [8DOF Vibration] roll=[{roll_deg.min():.4f}°, {roll_deg.max():.4f}°]")
    print(f"  [8DOF Vibration] pitch=[{pitch_deg.min():.4f}°, {pitch_deg.max():.4f}°]  yaw=[{yaw_deg.min():.4f}°, {yaw_deg.max():.4f}°]")
    print(f"  [8DOF Vibration] dx σ={dx_noise.std():.3f}px, dy σ={dy_noise.std():.3f}px")
    for j, name in enumerate(["h11", "h12", "h13", "h21", "h22", "h23", "h31", "h32"]):
        print(f"    {name}: [{params_8dof[:, j].min():.6f}, {params_8dof[:, j].max():.6f}]")

    return H_list, params_8dof


def apply_homography_vibration(frames: np.ndarray, H_list: np.ndarray) -> np.ndarray:
    """对帧序列施加 8DOF 单应振动。

    第 i 帧 = warpPerspective(帧_i, H_i)，使用 BORDER_REFLECT 避免边界伪影。

    Parameters
    ----------
    frames : np.ndarray
        灰度帧序列 (N, H, W) uint8。
    H_list : np.ndarray
        每帧的 3x3 单应矩阵，形状 (N, 3, 3)。

    Returns
    -------
    np.ndarray
        振动后帧序列 (N, H, W)。
    """
    n, h, w = frames.shape
    out = np.empty_like(frames)
    for i in range(n):
        out[i] = cv2.warpPerspective(
            frames[i],
            H_list[i],
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
    return out
