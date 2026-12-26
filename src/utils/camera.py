"""相机操作 — 视频读取与灰度预处理。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_frames(
    video_path: Path,
    max_frames: int | None = None,
    start_frame: int = 0,
    clahe: bool = False,
) -> tuple[np.ndarray, float]:
    """读取视频 → 灰度帧序列。

    Parameters
    ----------
    video_path : Path
        视频文件路径。
    max_frames : int | None
        最多读取帧数，None 表示全部。
    start_frame : int
        起始帧索引（默认 0，即从头读取）。
    clahe : bool
        逐帧 CLAHE 对比度预处理。

    Returns
    -------
    tuple[np.ndarray, float]
        (灰度帧序列, fps)，帧序列形状 (N, H, W)，uint8。
    """
    cap = cv2.VideoCapture(str(video_path))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    if max_frames is not None:
        n_total = min(n_total - start_frame, max_frames)
    clahe_op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if clahe else None

    # 逐帧填充单份数组：5k 帧 1080p 约 10 GB，避免 list+stack 的瞬时双份内存峰值。
    ret, first = cap.read()
    if not ret:
        cap.release()
        return np.empty((0, 0, 0), dtype=np.uint8), fps
    h, w = first.shape[:2]
    frames = np.empty((n_total, h, w), dtype=np.uint8)
    idx = 0
    frame = first
    while idx < n_total and frame is not None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if clahe_op is not None:
            gray = clahe_op.apply(gray)
        frames[idx] = gray
        idx += 1
        ret, frame = cap.read()
    cap.release()
    return frames[:idx], fps
