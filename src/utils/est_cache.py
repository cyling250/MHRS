"""估计结果校验码缓存 — 相机运动估计时程按（载体+参数）指纹落盘。

  把"完整管线估计得到的相机运动时程"（params_8dof + 校正后标靶 dy）按校验码存为
  npz；同方法同参数同载体再次运行时**跳过估计/校正/ArUco 检测**，直接用缓存的
  时程重算全部敏感性指标（秒级）。
  校验码 = sha1(载体 ID + 全部参数配置)：换载体或改任一参数自动失效。

用法:
    sig = est_signature(carrier_id, cfg)                 # cfg 为全参数 dict
    est = load_est(cache_dir, sig)
    if est is None:
        params_est, dy_corr, dy_med, meta = <完整管线估计>
        save_est(cache_dir, sig, params_est, dy_corr, dy_med, meta)
    metrics = compute_metrics_from(est["dy_med"], est["params_est"], ...)  # 纯 numpy
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def est_signature(carrier_id: str, cfg: dict) -> str:
    """估计结果校验码（16 位 hex）：载体身份 + 参数配置。"""
    h = hashlib.sha1()
    h.update(carrier_id.encode())
    h.update("|".encode() + json.dumps(cfg, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def load_est(cache_dir: Path, sig: str) -> dict | None:
    """按校验码加载估计时程，未命中返回 None。

    返回 dict: params_est (N,8) / dy_corr (N,) / dy_med (N,) / meta（诊断量 dict）。
    """
    path = Path(cache_dir) / f"est_{sig}.npz"
    if not path.exists():
        return None
    d = np.load(str(path), allow_pickle=True)
    meta = d["meta"].item() if "meta" in d.files else {}
    print(f"      [估计缓存命中] {path.name}（跳过估计/校正/ArUco）")
    return {"params_est": d["params_est"], "dy_corr": d["dy_corr"],
            "dy_med": d["dy_med"], "meta": meta}


def save_est(cache_dir: Path, sig: str, params_est: np.ndarray, dy_corr: np.ndarray,
             dy_med: np.ndarray, meta: dict | None = None) -> Path:
    """落盘估计时程缓存，返回缓存文件路径。"""
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    path = Path(cache_dir) / f"est_{sig}.npz"
    np.savez_compressed(path, params_est=params_est, dy_corr=dy_corr, dy_med=dy_med,
                        meta=meta or {})
    print(f"      [估计缓存落盘] {path.name}")
    return path
