"""指标计算模块 — 幅值保真度与单应位移场指标（RMSE/MAE/Corr）。"""

from __future__ import annotations

import numpy as np
from scipy import stats as sp_stats


def amplitude_fidelity(ratio: float) -> float:
    """幅值保真度：``1 − |ln(幅值比)| / ln 2``。

    幅值比 = 估计幅值 / 参考幅值。1.0 = 幅值精确一致；比值每翻倍/减半扣 1 分；
    偏小与偏大对称惩罚，因此得分可以小于 0，但不会超过 1。

    Parameters
    ----------
    ratio : float
        幅值比值（须为正有限数）。

    Returns
    -------
    float
        保真度；ratio 非有限或 ≤ 0 时返回 NaN。
    """
    r = float(ratio)
    if not np.isfinite(r) or r <= 0.0:
        return float("nan")
    return float(1.0 - abs(np.log(r)) / np.log(2.0))


def _homography_displacement_field(
    H_seq: np.ndarray,
    sample_pts: np.ndarray,
) -> np.ndarray:
    """计算各帧单应矩阵在参考点集上产生的位移场 d = H(x) − x。"""
    n, p = H_seq.shape[0], sample_pts.shape[0]
    X = np.concatenate([sample_pts, np.ones((p, 1), dtype=np.float64)], axis=1)
    field = np.zeros((n, p, 2), dtype=np.float64)
    for i in range(n):
        proj = (H_seq[i] @ X.T).T
        proj = proj / proj[:, 2:3]
        field[i] = proj[:, :2] - sample_pts
    return field


def compute_homography_metrics(
    H_gt: np.ndarray,
    H_est: np.ndarray,
    sample_pts: np.ndarray,
) -> dict:
    """基于位移场的单应估计精度指标（跨帧 × 点聚合）。

    Parameters
    ----------
    H_gt : np.ndarray
        真值单应矩阵序列 (N, 3, 3)。
    H_est : np.ndarray
        估计单应矩阵序列 (N, 3, 3)。
    sample_pts : np.ndarray
        参考点集 (P, 2)。

    Returns
    -------
    dict
        rmse_x / rmse_y / mae_x / mae_y / corr_x / corr_y 及对应均值、有效帧点数。
    """
    n = min(len(H_gt), len(H_est))
    d_gt = _homography_displacement_field(H_gt[:n], sample_pts)
    d_est = _homography_displacement_field(H_est[:n], sample_pts)

    ex = (d_est[..., 0] - d_gt[..., 0]).ravel()
    ey = (d_est[..., 1] - d_gt[..., 1]).ravel()
    gx = d_gt[..., 0].ravel()
    gy = d_gt[..., 1].ravel()
    px = d_est[..., 0].ravel()
    py = d_est[..., 1].ravel()

    def _corr(a, b):
        if a.std() > 1e-12 and b.std() > 1e-12:
            return float(sp_stats.pearsonr(a, b)[0])
        return 0.0

    results = {
        "rmse_x": float(np.sqrt(np.mean(ex ** 2))),
        "rmse_y": float(np.sqrt(np.mean(ey ** 2))),
        "mae_x": float(np.mean(np.abs(ex))),
        "mae_y": float(np.mean(np.abs(ey))),
        "corr_x": _corr(gx, px),
        "corr_y": _corr(gy, py),
        "n_frames": n,
        "n_pts": sample_pts.shape[0],
    }
    results["rmse_mean"] = float(np.mean([results["rmse_x"], results["rmse_y"]]))
    results["mae_mean"] = float(np.mean([results["mae_x"], results["mae_y"]]))
    results["corr_mean"] = float(np.mean([results["corr_x"], results["corr_y"]]))
    return results
