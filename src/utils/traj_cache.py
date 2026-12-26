"""轨迹校验码缓存 — 跟踪轨迹按参数指纹落盘，命中直接复用（重跑不重算跟踪）。

任何需要全序列跟踪的实验（消融/验证/敏感性）都可复用。
校验码 = sha1(视频身份 + 帧数/起点 + 选点结果字节 + 参数字典)，
任一要素变化自动失效重算。

用法:
    sig = traj_signature(video, frames.shape, init_points, {"track": "ncc_b20_s12_min0.5"})
    traj = load_cached_traj(cache_dir, sig)
    if traj is None:
        traj = <跟踪...>
        save_cached_traj(cache_dir, sig, traj)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def traj_signature(
    video: Path,
    frames_shape: tuple,
    init_points: np.ndarray,
    params: dict | str,
    n_frames: int | None = None,
    start_frame: int | None = None,
) -> str:
    """轨迹校验码（16 位 hex）。

    Parameters
    ----------
    video : 视频路径（取路径字符串 + 文件大小 + mtime 作身份）
    frames_shape : 帧数组形状（含帧数，截取段变化即失效）
    init_points : 选点结果 (M,1,2)，逐字节进哈希
    params : 跟踪/选点参数。dict 会被排序序列化；传 str 则按原文进哈希
        （用于兼容既有缓存文件的哈希格式）
    n_frames, start_frame : 可选显式帧段（通常 frames_shape 已含帧数；视频按帧偏移读取时
        建议传入 start_frame）
    """
    h = hashlib.sha1()
    h.update(str(Path(video)).encode())
    st = Path(video).stat()
    h.update(f"|{st.st_size}:{int(st.st_mtime)}".encode())
    h.update(f"|{tuple(frames_shape)}".encode())
    if n_frames is not None:
        h.update(f"|nf{n_frames}".encode())
    if start_frame is not None:
        h.update(f"|sf{start_frame}".encode())
    # 哈希顺序：参数在前、选点字节在后
    if isinstance(params, str):
        h.update(f"|{params}".encode())
    else:
        h.update("|".encode() + json.dumps(params, sort_keys=True, default=str).encode())
    h.update("|".encode() + np.ascontiguousarray(init_points, dtype=np.float32).tobytes())
    return h.hexdigest()[:16]


def load_cached_traj(cache_dir: Path, sig: str) -> np.ndarray | None:
    """按校验码加载缓存轨迹，未命中返回 None。"""
    path = Path(cache_dir) / f"traj_{sig}.npz"
    if not path.exists():
        return None
    traj = np.load(str(path))["traj"]
    print(f"      [缓存命中] {path.name}（{traj.shape[1]} 点）")
    return traj


def save_cached_traj(cache_dir: Path, sig: str, traj: np.ndarray) -> Path:
    """落盘轨迹缓存，返回缓存文件路径。"""
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    path = Path(cache_dir) / f"traj_{sig}.npz"
    np.savez_compressed(path, traj=traj)
    print(f"      [缓存落盘] {path.name}")
    return path
