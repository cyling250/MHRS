"""实验3：参数敏感性 OAT（135mm_static + 频谱真实相机振动载体）。

方法：完整 MHRS 管线——分格纹理选点、NCC 全序列跟踪、标靶差分背景点分类、
时域一致性投票、目标残差相关剔除、相机运动守卫与平移降级、等价校正路径。

载体：135mm_static 的 840–1320 帧（480 帧）叠加按 135mm_motion 实测频谱合成的
相机振动单应序列；同一频谱的不同随机相位构成独立振动实现，用作误差棒。

OAT：逐参数扫描十项管线参数，各档位在 5 个振动实现上重复。
缓存：轨迹与估计时程两级校验码缓存；runs.csv 增量落盘，可续跑。

用法:
  python src/experiment3_parameter_sensitivity.py
  python src/experiment3_parameter_sensitivity.py --list
  python src/experiment3_parameter_sensitivity.py --params ransac_thresh ncc_min --seeds 42

输出（out/135mm_static/sensitivity/）:
  carrier_truth.npz          载体真值
  sensitivity_runs.csv       逐(参数,档位,种子)全指标记录
  sensitivity_oat.json       OAT 汇总（mean±std）
  fig_oat_summary.png        参数敏感性曲线
  fig_carrier_overview.png   载体总览

依赖: opencv-python, numpy, scipy, matplotlib
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal as sp_signal

from core.aruco import TARGET_ID, detect_aruco_all_frames, detect_marker_track, mm_per_pixel
from core.stabilization import (
    correct_target_displacement,
    estimate_camera_motion,
    select_cell_texture_points,
    track_ncc_all_frames,
)
from utils.camera import read_frames
from utils.metrics import amplitude_fidelity
from utils.plot import _ensure_font
from utils.cam_spectrum import generate_spectrum_homography_vibration
from utils.traj_cache import load_cached_traj, save_cached_traj, traj_signature
from utils.est_cache import est_signature, save_est

_ensure_font()  # 中文字体（SimHei）

# 振动帧序列由 main 注入（缓存与估计函数共用）
_frames_provider: list = [None]
plt.rcParams["axes.unicode_minus"] = False  # SimHei 无 U+2212 字形

# =========================================================================
# 路径与全局常量
# =========================================================================

VIDEO_PATH = PROJECT_ROOT / "res" / "cut" / "135mm_static.mov"
CALIB_PATH = PROJECT_ROOT / "out" / "calib" / "135mm_calib.json"
SPECTRUM_NPZ = PROJECT_ROOT / "out" / "135mm_motion" / "cam_spectrum" / "cam_spectrum.npz"
VIB_AXIS = 0            # 结构振动所在的图像轴（x 轴）
OUT_DIR = PROJECT_ROOT / "out" / "135mm_static" / "sensitivity"

N_FRAMES = 480       # 载体窗口长度（4s @119.88fps）
START_FRAME = 840    # 结构振动最强窗起点
SEEDS = [42, 123, 2024, 7, 99]  # 振动实现（误差棒的 n）
MEDFILT_K = 5        # ArUco 逐帧抖动中值滤波（全管线统一口径）
CARRIER_SEED = 42
AMP_SCALE = 1.0      # 1.0 = 实测相机运动幅值
FLOOR_RATIO = 0.001  # 白噪底噪方差占比


def _load_calibration(calib_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(calib_path, encoding="utf-8") as f:
        calib = json.load(f)
    K = np.array(calib["camera_matrix"], dtype=np.float64)
    dist = np.array(calib["dist_coeffs"], dtype=np.float64)
    print(f"  [标定] fx={K[0, 0]:.1f}")
    return K, dist


# =========================================================================
# 管线默认配置（OAT 逐键覆盖）
# =========================================================================

DEFAULT_CFG: dict = {
    "cell": 80,
    "per_cell": 2,
    "rel_thresh": 0.03,
    "corr_thresh": 0.5,
    "resid_rms_px": 3.0,
    "loo_max_px": 1.5,
    "cov_min_px": 0.0,
    "extrap_max": 1.0,
    "ransac_thresh": 2.0,
    "inlier_ratio_thresh": 0.75,
    "ncc_block_radius": 20,
    "ncc_search_margin": 24,
    "ncc_min": 0.5,
}

# OAT 扫描清单：param ∈ DEFAULT_CFG，values 必须包含默认值（作为该参数的基准档）
OAT_SPECS = [
    {"param": "ncc_block_radius",   "values": [10, 15, 20, 25, 30],
     "desc": "NCC 块半径（b=20 即 41px 块，选点与跟踪同一块，模块 A/B）"},
    {"param": "ncc_search_margin",  "values": [12, 18, 24, 30, 36],
     "desc": "NCC 搜索余量（模块 B；须大于帧间位移 p99）"},
    {"param": "ncc_min",            "values": [0.3, 0.4, 0.5, 0.6, 0.7],
     "desc": "NCC 峰值接受下限（模块 B 跟踪）"},
    {"param": "inlier_ratio_thresh", "values": [0.6, 0.7, 0.75, 0.85, 0.95],
     "desc": "时域一致性投票票率（模块 C）"},
    {"param": "ransac_thresh",      "values": [1.0, 1.5, 2.0, 3.0, 4.0],
     "desc": "RANSAC 重投影阈值（投票/估计共用，px）"},
    {"param": "rel_thresh",         "values": [0.01, 0.02, 0.03, 0.05, 0.10],
     "desc": "标靶差分能量比阈值（模块 A 结构簇判据）"},
    {"param": "cell",               "values": [60, 80, 100, 120, 140],
     "desc": "分格选点格宽（选点密度，px）"},
    {"param": "per_cell",           "values": [1, 2, 3, 4],
     "desc": "每格候选点数（选点密度）"},
    {"param": "loo_max_px",         "values": [0.8, 1.0, 1.5, 2.0, 3.0],
     "desc": "守卫留一离散度阈值 p95（模块 C 失效自检，px）"},
    {"param": "resid_rms_px",       "values": [1.5, 2.0, 3.0, 4.0, 6.0],
     "desc": "平移路径一致簇 RMS 上限（模块 C，px）"},
]

# 汇总主指标（CSV/JSON/图以此为纲；全指标在 runs.csv）
# 幅值指标：表列用保真度 fidelity_std/p2p（1−|ln(比值)|/ln2），
# 裸比值 disp_std_ratio / disp_p2p_ratio 作为中间量保留在 runs.csv
HEADLINE_KEYS = ["disp_corr", "disp_r2", "disp_rmse_mm", "disp_mae_mm",
                 "fidelity_std", "fidelity_p2p",
                 "h_dy_rmse_px", "h_dy_corr", "h_dx_rmse_px", "h_dx_corr"]
DIAG_KEYS = ["branch", "tracker", "n_points", "n_tracked", "n_inliers"]
ALL_NUMERIC = HEADLINE_KEYS + ["disp_maxerr_mm", "disp_bias_mm", "disp_nrmse_pct",
                               "disp_std_ratio", "disp_p2p_ratio", "h_all8_rmse"]


# =========================================================================
# 载体构建
# =========================================================================


def _spectrum_sha(npz_path: Path) -> str:
    """包络数组哈希（8 位）——频谱文件内容变化时轨迹缓存自动失效。"""
    d = np.load(npz_path)
    h = hashlib.sha1()
    for k in ("env_f", "env_dx", "env_dy"):
        h.update(np.ascontiguousarray(d[k], dtype=np.float64).tobytes())
    return h.hexdigest()[:8]


def load_struct_truth(frames: np.ndarray, K, dist, cache_dir: Path,
                      n: int, start: int, axis: int = 0) -> np.ndarray:
    """真实结构位移（mm）：原始帧（未加振）ArUco 检测，0 时刻归零 + 中值滤波。

    axis 为振动轴（x=0、y=1）；缓存名含轴号。
    """
    cache = cache_dir / f"struct_dy_{n}f_st{start}_ax{axis}.npz"
    if cache.exists():
        dy = np.load(cache)["dy_med"]
        print(f"  [结构真值] 缓存命中 {cache.name}: std={dy.std():.3f}mm P2P={np.ptp(dy):.3f}mm")
        return dy
    tvec = detect_aruco_all_frames(frames, K, dist, target_ids=[TARGET_ID])[TARGET_ID]
    dy = tvec[:, axis] - tvec[0, axis]
    dy_med = sp_signal.medfilt(dy, kernel_size=MEDFILT_K)
    np.savez(cache, dy_med=dy_med, dy_raw=dy)
    print(f"  [结构真值] std={dy_med.std():.3f}mm P2P={np.ptp(dy_med):.3f}mm（缓存 {cache.name}）")
    return dy_med


def build_carrier(frames: np.ndarray, K: np.ndarray, fps: float,
                  carrier_seed: int, amp_scale: float, floor_ratio: float) -> dict:
    """频谱真实振动 → 逐帧 8-DOF 单应并施加。返回真值与加振帧。"""
    spec = np.load(SPECTRUM_NPZ)
    vib = generate_spectrum_homography_vibration(
        frames.shape[0], fps, K, spec["env_f"], spec["env_dx"], spec["env_dy"],
        seed=carrier_seed, amp_scale=amp_scale, floor_var_ratio=floor_ratio,
    )
    from utils.mock import apply_homography_vibration
    vibrated = apply_homography_vibration(frames, vib["H_list"])
    print(f"  [载体] seed={carrier_seed} amp={amp_scale} floor={floor_ratio} | "
          f"相机真值 std dx={vib['dx'].std():.2f}px dy={vib['dy'].std():.2f}px "
          f"P2P dy={np.ptp(vib['dy']):.1f}px")
    return {"H_list": vib["H_list"], "params_gt": vib["params_8dof"],
            "dx": vib["dx"], "dy": vib["dy"], "vibrated": vibrated}


# =========================================================================
# 轨迹缓存（校验码 = 源视频身份 + 载体参数 + 选点字节 + 跟踪参数）
# =========================================================================


def _cached_traj(points: np.ndarray, frames_shape: tuple, cfg: dict):
    """带校验码缓存的 NCC 轨迹获取（上下文 _frames_provider/_carrier_id/_cache_dir 由 main 注入）。"""
    param_str = (f"carrier[{_carrier_id[0]}]|ncc|b{cfg['ncc_block_radius']}"
                 f"_s{cfg['ncc_search_margin']}_min{cfg['ncc_min']}")
    sig = traj_signature(VIDEO_PATH, frames_shape, points, param_str,
                         n_frames=frames_shape[0], start_frame=START_FRAME)
    traj = load_cached_traj(cache_dir=_cache_dir[0], sig=sig)
    if traj is None:
        traj_all, valid, n_tr = track_ncc_all_frames(
            _frames_provider[0], points,
            block_radius=cfg["ncc_block_radius"],
            search_margin=cfg["ncc_search_margin"], ncc_min=cfg["ncc_min"])
        traj = traj_all[:, valid, :, :]  # 仅全程有效点进入估计
        print(f"      [NCC] 全程有效 {n_tr}/{points.shape[0]}")
        save_cached_traj(_cache_dir[0], sig, traj)
    return traj


# =========================================================================
# 单配置运行：完整管线 → 单应域 + 结构位移域评估
# =========================================================================


def _disp_metrics(disp: np.ndarray, ref: np.ndarray) -> dict:
    """结构位移域指标（公式与 sensor_eval.compare_fixed_shift 的 A 域完全一致）。"""
    resid = disp - ref
    ref_p2p = float(np.ptp(ref))
    out = {
        "disp_corr": float(np.corrcoef(disp, ref)[0, 1]),
        "disp_r2": float(1.0 - np.sum(resid ** 2) / np.sum((disp - disp.mean()) ** 2))
        if np.sum((disp - disp.mean()) ** 2) > 1e-12 else 0.0,
        "disp_rmse_mm": float(np.sqrt(np.mean(resid ** 2))),
        "disp_mae_mm": float(np.mean(np.abs(resid))),
        "disp_maxerr_mm": float(np.max(np.abs(resid))),
        "disp_bias_mm": float(np.mean(resid)),
        "disp_nrmse_pct": float(np.sqrt(np.mean(resid ** 2)) / ref_p2p * 100.0)
        if ref_p2p > 1e-9 else float("nan"),
        "disp_std_ratio": float(disp.std() / ref.std()) if ref.std() > 1e-9 else float("nan"),
        "disp_p2p_ratio": float(np.ptp(disp) / ref_p2p) if ref_p2p > 1e-9 else float("nan"),
    }
    # 幅值保真度：1 − |ln(裸比值)| / ln2
    out["fidelity_std"] = amplitude_fidelity(out["disp_std_ratio"])
    out["fidelity_p2p"] = amplitude_fidelity(out["disp_p2p_ratio"])
    return out


def _homog_metrics(params_est: np.ndarray, params_gt: np.ndarray) -> dict:
    """单应域指标：dx/dy 平移（h13/h23，px）为主 + 全 8 参数平均 RMSE。"""
    resid = params_est - params_gt
    dx_r, dy_r = resid[:, 2], resid[:, 5]
    return {
        "h_dx_rmse_px": float(np.sqrt(np.mean(dx_r ** 2))),
        "h_dy_rmse_px": float(np.sqrt(np.mean(dy_r ** 2))),
        "h_dx_corr": float(np.corrcoef(params_est[:, 2], params_gt[:, 2])[0, 1]),
        "h_dy_corr": float(np.corrcoef(params_est[:, 5], params_gt[:, 5])[0, 1]),
        "h_all8_rmse": float(np.sqrt(np.mean(resid ** 2))),
    }


def run_one(cfg: dict, dy_struct: np.ndarray, params_gt: np.ndarray,
                  fps: float, K, dist) -> dict:
    """运行完整 MHRS 管线并计算单应域与结构位移域指标。

    平移模型时以"单位阵+平移"构造 8 参数与 GT 对比（h13/h23 语义不变）。
    """
    frames = _frames_provider[0]
    marker_track = detect_marker_track(frames, K, dist, target_id=TARGET_ID)
    marker_px = marker_track["centers"]
    mm_px = mm_per_pixel(marker_track, 0)
    pts = select_cell_texture_points(frames[0], None, cell=cfg["cell"], per_cell=cfg["per_cell"],
                                     block_radius=cfg["ncc_block_radius"])
    if pts.shape[0] < 4:
        raise RuntimeError(f"选点不足 ({pts.shape[0]})")
    traj = _cached_traj(pts, frames.shape, cfg)
    est = estimate_camera_motion(
        traj, marker_px[: traj.shape[0]], ransac_thresh=cfg["ransac_thresh"],
        vote_thresh=cfg["inlier_ratio_thresh"], rel_thresh=cfg["rel_thresh"],
        corr_thresh=cfg["corr_thresh"], resid_rms_px=cfg["resid_rms_px"],
        cov_min_px=cfg["cov_min_px"], extrap_max=cfg["extrap_max"], loo_max_px=cfg["loo_max_px"],
        axis=0, exclude_near_structure=False)
    if est["model"] == "failed":
        params_est = np.zeros((traj.shape[0], 8))
        params_est[:, 0] = params_est[:, 4] = 1.0
        dy_corr = np.zeros(traj.shape[0])
        meta = {"branch": "failed", "tracker": "NCC", "n_points": int(pts.shape[0]),
                "n_tracked": int(traj.shape[1]), "n_inliers": 0}
    else:
        cam = est["cam_disp_px"]
        if est["model"] == "homography":
            params_est = est["params_8dof"]
        else:
            params_est = np.zeros((traj.shape[0], 8))
            params_est[:, 0] = params_est[:, 4] = 1.0
            params_est[:, 2] = cam[:, 0]
            params_est[:, 5] = cam[:, 1]
        dy_corr = correct_target_displacement(marker_px[: traj.shape[0]], cam, mm_px, axis=0)
        meta = {"branch": est["model"], "tracker": "NCC", "n_points": int(pts.shape[0]),
                "n_tracked": int(traj.shape[1]),
                "n_inliers": int(est["inlier_mask"].sum()),
                "n_background": int(len(est["background_idx"])),
                "guard_triggers": est["triggers"], "reliable": bool(est["reliable"])}
    dy_med = sp_signal.medfilt(dy_corr, kernel_size=MEDFILT_K)
    save_est(_est_cache_dir[0], est_signature(_carrier_id[0], cfg),
             params_est, dy_corr, dy_med, meta)
    m = {**_disp_metrics(dy_med, dy_struct), **_homog_metrics(params_est, params_gt)}
    m.update({k: (float(v) if np.ndim(v) == 0 and not isinstance(v, str) else v) for k, v in meta.items()})
    print(f"      → R²={m['disp_r2']:+.4f} RMSE={m['disp_rmse_mm']:.3f}mm "
          f"Corr={m['disp_corr']:+.4f} | h_dy RMSE={m['h_dy_rmse_px']:.3f}px | {meta['branch']}")
    return m


# 运行期上下文（由 main 注入）
_carrier_id: list[str] = [""]
_cache_dir: list[Path] = [Path(".")]
_est_cache_dir: list[Path] = [Path(".")]


# =========================================================================
# 汇总与可视化
# =========================================================================


def _convert_numpy(obj):
    if isinstance(obj, dict):
        return {k: _convert_numpy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert_numpy(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def plot_oat_boxplots(rows: list[dict], specs: list[dict], out_dir: Path,
                      baseline_rmse: float | None = None) -> None:
    """每参数误差棒图（箱线+散点，生信风）：R² 与 RMSE 随档位的跨实现分布。

    紫底纹+★=默认档；R² 用 symlog，RMSE 用对数轴并叠加校正前基线（若提供）。
    """
    color = "#2E86AB"
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(specs), 2, figsize=(13, 2.6 * len(specs)), squeeze=False)
    for r_, spec in enumerate(specs):
        param = spec["param"]
        dflt = DEFAULT_CFG[param]
        sub = [x for x in rows if x["param"] == param]
        values = sorted({float(x["value"]) for x in sub})
        for c, (mk, label) in enumerate((("disp_r2", "结构位移 R^2"),
                                          ("disp_rmse_mm", "RMSE (mm)"))):
            ax = axes[r_][c]
            data = []
            for v in values:
                rs = [x for x in sub if float(x["value"]) == v
                      and x.get(mk) not in (None, "", "nan")]
                data.append([float(x[mk]) for x in rs])
            ax.boxplot(data, positions=range(len(values)), widths=0.55,
                       showfliers=False, patch_artist=True,
                       medianprops=dict(color="k", lw=1.2),
                       boxprops=dict(facecolor="#D6E4F0", edgecolor="#5A6B7A", lw=1),
                       whiskerprops=dict(color="#5A6B7A"),
                       capprops=dict(color="#5A6B7A"))
            for j, vals in enumerate(data):
                if vals:
                    jitter = rng.uniform(-0.13, 0.13, len(vals))
                    ax.scatter(np.full(len(vals), j) + jitter, vals, c=color, s=26,
                               zorder=3, edgecolors="white", linewidths=0.5)
            if dflt in values:
                di = values.index(dflt)
                ax.axvspan(di - 0.38, di + 0.38, color="#7D3C98", alpha=0.10, zorder=0)
                ax.plot([di], [ax.get_ylim()[1]], marker="*", ms=11, color="#7D3C98",
                        clip_on=False, zorder=4)
            ax.set_xticks(range(len(values)))
            ax.set_xticklabels([f"{v:g}" for v in values], fontsize=8)
            ax.set_xlabel(param, fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{param}\n{spec['desc']}", fontsize=7.5)
            ax.set_title(label, fontsize=10)
            if mk == "disp_r2":
                ax.set_yscale("symlog", linthresh=1.0)
                # SimHei 缺 U+2212：symlog 负指数刻度手工用 ASCII 标签
                ax.set_yticks([-10000, -1000, -100, -10, -1, 0, 1])
                ax.set_yticklabels(["-1e4", "-1e3", "-100", "-10", "-1", "0", "1"],
                                   fontsize=8)
                ax.axhline(1.0, color="#2E86AB", lw=0.6, ls=":", alpha=0.7)
                ax.axhline(0.0, color="#888888", lw=0.6, ls=":", alpha=0.7)
            else:
                ax.set_yscale("log")
                if baseline_rmse:
                    ax.axhline(baseline_rmse, color="#E74C3C", lw=1.0, ls="--", alpha=0.8)
                    ax.text(0.02, baseline_rmse * 1.15, "校正前基线", fontsize=7.5,
                            color="#E74C3C", transform=ax.get_yaxis_transform())
            ax.grid(alpha=0.25, axis="y", lw=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=color, label="单实现结果"),
               plt.Line2D([], [], marker="*", ls="", color="#7D3C98", label="默认档")]
    fig.legend(handles=handles, loc="upper right", ncol=2, fontsize=9,
               bbox_to_anchor=(0.98, 1.005))
    fig.suptitle("参数敏感性：各档位跨 5 个振动实现的分布（箱体=四分位，点=单实现）",
                 fontsize=12, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out_dir / "fig_oat_boxplots.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [保存] {out_dir / 'fig_oat_boxplots.png'}")


def plot_oat_summary(rows: list[dict], specs: list[dict], out_dir: Path) -> None:
    """各参数敏感性曲线：R² 与 RMSE(mm) vs 档位（mean±std 带，★=默认值）。"""
    n = len(specs)
    fig, axes = plt.subplots(n, 2, figsize=(12, 2.4 * n), squeeze=False)
    for r, spec in enumerate(specs):
        param, default_v = spec["param"], DEFAULT_CFG[spec["param"]]
        sub = [x for x in rows if x["param"] == param]
        values = sorted({float(x["value"]) for x in sub})
        for c, (mk, label, color) in enumerate((
                ("disp_r2", "结构位移 R^2", "#2E86AB"),
                ("disp_rmse_mm", "RMSE (mm)", "#E74C3C"))):
            ax = axes[r][c]
            mean = np.array([np.mean([x[mk] for x in sub if float(x["value"]) == v])
                             for v in values])
            std = np.array([np.std([x[mk] for x in sub if float(x["value"]) == v])
                            for v in values])
            ax.errorbar(values, mean, yerr=std, marker="o", ms=4, color=color,
                        capsize=3, lw=1.4)
            ax.axvline(default_v, color="#7D3C98", ls=":", lw=1.2)
            star_y = mean[values.index(default_v)]
            if mk == "disp_r2" and star_y < -1.5:
                star_y = -1.5 * 0.9
            ax.plot([default_v], [star_y], marker="*", ms=13, color="#7D3C98")
            if mk == "disp_r2":
                # R² 面板裁剪纵轴保平台区可读，被裁点标注真实值
                floor = -1.5
                for v, m_ in zip(values, mean):
                    if m_ < floor:
                        ax.annotate(f"→ {m_:.3g}", (v, floor * 0.9), fontsize=7,
                                    ha="center", va="top", color="#2E86AB")
                ax.set_ylim(floor, 1.05)
            if r == 0:
                ax.set_title(label, fontsize=11)
            if c == 0:
                ax.set_ylabel(f"{param}\n{spec['desc']}", fontsize=8)
            ax.set_xlabel(str(param), fontsize=9)
            ax.grid(alpha=0.3)
    fig.suptitle("参数敏感性 OAT：135mm_static + 频谱真实振动（★=默认档；"
                 "误差带=跨振动实现 ±1 std，n=%d）" % len(rows and {r["seed"] for r in rows} or []),
                 fontsize=12, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out_dir / "fig_oat_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [保存] {out_dir / 'fig_oat_summary.png'}")


def plot_carrier_overview(dy_struct, dx, dy, fps, out_dir: Path) -> None:
    t = np.arange(len(dy_struct)) / fps
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    axes[0].plot(t, dy_struct, color="#2E86AB", lw=0.9)
    axes[0].set_ylabel("结构真值 dy (mm)")
    axes[0].set_title(f"载体总览：135mm_static 帧{START_FRAME}-{START_FRAME + len(dy_struct)} "
                      f"+ 频谱真实振动（11.24Hz 主导）")
    axes[1].plot(t, dy, color="#E74C3C", lw=0.9)
    axes[1].set_ylabel("相机真值 dy (px)")
    axes[2].plot(t, dx, color="#7D3C98", lw=0.9)
    axes[2].set_ylabel("相机真值 dx (px)")
    axes[2].set_xlabel("时间 (s)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_carrier_overview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# =========================================================================
# 主实验
# =========================================================================


def main() -> None:
    global N_FRAMES, START_FRAME
    ap = argparse.ArgumentParser(description="实验3：参数敏感性 OAT（频谱真实振动载体）")
    ap.add_argument("--frames", type=int, default=N_FRAMES)
    ap.add_argument("--start", type=int, default=START_FRAME)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS,
                    help="振动实现 seed 列表（载体随机相位，误差棒的 n）")
    ap.add_argument("--amp-scale", type=float, default=AMP_SCALE)
    ap.add_argument("--floor-ratio", type=float, default=FLOOR_RATIO)
    ap.add_argument("--params", type=str, nargs="*", default=None,
                    help="只扫这些参数（默认全部 OAT_SPECS）")
    ap.add_argument("--values", type=float, nargs="*", default=None,
                    help="与 --params 配合：只扫这些档位（烟雾用）")
    ap.add_argument("--list", action="store_true", help="仅打印扫描清单后退出")
    ap.add_argument("--fresh", action="store_true", help="忽略已有 runs.csv 全量重跑")
    args = ap.parse_args()

    N_FRAMES, START_FRAME = args.frames, args.start
    specs = [s for s in OAT_SPECS if args.params is None or s["param"] in args.params]
    if args.params:
        known = {s["param"] for s in OAT_SPECS}
        bad = set(args.params) - known
        if bad:
            raise SystemExit(f"未知参数: {bad}（可选: {sorted(known)}）")
    if args.values:
        for s in specs:
            s["values"] = [v for v in s["values"] if any(abs(v - x) < 1e-9 for x in args.values)]
    n_runs = sum(len(s["values"]) for s in specs) * len(args.seeds)
    if args.list:
        for s in specs:
            print(f"  {s['param']:22s} 默认={DEFAULT_CFG[s['param']]} 档位={s['values']}"
                  f"  # {s['desc']}")
        print(f"\n  共 {len(specs)} 参数 × 档位 × seeds={args.seeds} = {n_runs} 次运行")
        return

    print("=" * 78)
    print("  实验3：参数敏感性 OAT —— 135mm_static + 频谱真实相机振动")
    print(f"  窗口: 帧{START_FRAME}+{N_FRAMES} | seeds={args.seeds} | "
          f"{len(specs)} 参数共 {n_runs} 次运行")
    print("=" * 78)
    t0 = time.time()
    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "track_cache"

    # ---- 数据与结构真值 ----
    frames_raw, fps = read_frames(VIDEO_PATH, N_FRAMES, start_frame=START_FRAME)
    K, dist = _load_calibration(CALIB_PATH)
    dy_struct = load_struct_truth(frames_raw, K, dist, out_dir, N_FRAMES, START_FRAME, axis=VIB_AXIS)
    spec_sha = _spectrum_sha(SPECTRUM_NPZ)
    est_cache_dir = out_dir / "est_cache"

    # ---- runs.csv 续跑支持（seed = 振动实现）----
    csv_path = out_dir / "sensitivity_runs.csv"
    fieldnames = ["param", "value", "seed", "carrier_id"] + ALL_NUMERIC + DIAG_KEYS
    done: set[tuple] = set()
    rows: list[dict] = []
    if csv_path.exists() and not args.fresh:
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                for k in ALL_NUMERIC:  # CSV 读回为字符串，数值列须转 float 供聚合
                    if r.get(k) not in (None, ""):
                        r[k] = float(r[k])
                rows.append(r)
                done.add((r["param"], float(r["value"]), int(r["seed"])))
        if rows:
            print(f"  [续跑] 已有 {len(rows)} 条记录，跳过已完成组合")

    n_total = sum(len(s["values"]) for s in specs) * len(args.seeds)
    n_done = 0
    baselines: dict[int, dict] = {}
    cam_dy_stds: list[float] = []
    with open(csv_path, "a", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
        if fcsv.tell() == 0:
            writer.writeheader()
        for seed in args.seeds:
            # ---- 载体（每个振动实现一套：随机相位/底噪/旋转均随 seed 变化）----
            carrier = build_carrier(frames_raw, K, fps, seed,
                                    args.amp_scale, args.floor_ratio)
            carrier_id = (f"s{seed}_a{args.amp_scale}_f{args.floor_ratio}"
                          f"_{N_FRAMES}f_st{START_FRAME}_sp{spec_sha}")
            _frames_provider[0] = carrier["vibrated"]
            _carrier_id[0] = carrier_id
            _cache_dir[0] = cache_dir
            _est_cache_dir[0] = est_cache_dir
            cam_dy_stds.append(float(carrier["dy"].std()))
            np.savez(out_dir / f"carrier_truth_s{seed}.npz",
                     params_gt=carrier["params_gt"], dx=carrier["dx"],
                     dy=carrier["dy"], H_list=carrier["H_list"],
                     fps=fps, start_frame=START_FRAME)
            if seed == args.seeds[0]:
                np.savez(out_dir / "carrier_truth.npz",
                         params_gt=carrier["params_gt"], dx=carrier["dx"],
                         dy=carrier["dy"], H_list=carrier["H_list"],
                         dy_struct=dy_struct, fps=fps, start_frame=START_FRAME)
                plot_carrier_overview(dy_struct, carrier["dx"], carrier["dy"], fps, out_dir)

            # ---- 校正前基线（该实现的加振帧标靶 dy vs 结构真值）----
            tvec_vib = detect_aruco_all_frames(carrier["vibrated"], K, dist,
                                               target_ids=[TARGET_ID])[TARGET_ID]
            dy_vib = sp_signal.medfilt(tvec_vib[:, 1] - tvec_vib[0, 1],
                                       kernel_size=MEDFILT_K)
            baselines[seed] = _disp_metrics(dy_vib, dy_struct)
            b = baselines[seed]
            print(f"  [校正前基线 impl={seed}] R²={b['disp_r2']:+.4f} "
                  f"RMSE={b['disp_rmse_mm']:.3f}mm Corr={b['disp_corr']:+.4f} "
                  f"std比={b['disp_std_ratio']:.3f} P2P比={b['disp_p2p_ratio']:.3f}")
            del tvec_vib, dy_vib

            for spec in specs:
                param, values = spec["param"], spec["values"]
                if args.values is None and DEFAULT_CFG[param] not in values:
                    raise SystemExit(f"{param} 的档位 {values} 未包含默认值 {DEFAULT_CFG[param]}")
                print(f"\n{'─' * 70}\n  实现 seed={seed} | 参数 {param}"
                      f"（默认 {DEFAULT_CFG[param]}）{spec['desc']}\n{'─' * 70}")
                for v in values:
                    cfg = dict(DEFAULT_CFG)
                    cfg[param] = v  # 档位类型与 DEFAULT_CFG 一致（int 参数给 int 档）
                    n_done += 1
                    if (param, float(v), seed) in done:
                        print(f"  [{n_done}/{n_total}] {param}={v} impl={seed}  [已缓存，跳过]")
                        continue
                    t_r = time.time()
                    print(f"  [{n_done}/{n_total}] {param}={v} impl={seed}")
                    try:
                        m = run_one(cfg, dy_struct, carrier["params_gt"], fps, K, dist)
                    except Exception as e:
                        print(f"      [失败] {e}")
                        continue
                    row = {"param": param, "value": v, "seed": seed,
                           "carrier_id": carrier_id, **m}
                    writer.writerow({k: _convert_numpy(row.get(k)) for k in fieldnames})
                    fcsv.flush()
                    rows.append(row)
                    print(f"      [耗时 {time.time() - t_r:.1f}s]")
            # 释放该实现的加振帧（~1GB），避免 5 个实现累积占满内存
            carrier["vibrated"] = None
            _frames_provider[0] = None

    if not rows:
        print("\n[错误] 无有效结果")
        return

    # ---- 汇总 ----
    print(f"\n{'=' * 96}\n  OAT 汇总（mean±std over seeds={args.seeds}；★=默认档）")
    print(f"  {'参数':20s} {'档位':>8s} {'R²':>14s} {'RMSE(mm)':>14s} "
          f"{'Corr':>14s} {'h_dyRMSE(px)':>12s} {'分支/跟踪':>16s}")
    print("-" * 96)
    summary = {"experiment": "实验3：参数敏感性 OAT（135mm_static + 频谱真实振动，"
               "5 个振动实现，真实误差棒）",
               "created": datetime.now().isoformat(timespec="seconds"),
               "video": str(VIDEO_PATH), "spectrum_npz": str(SPECTRUM_NPZ),
               "carrier": {"frames": N_FRAMES, "start": START_FRAME,
                           "realizations": args.seeds, "amp_scale": args.amp_scale,
                           "floor_ratio": args.floor_ratio,
                           "cam_dy_std_px_mean": float(np.mean(cam_dy_stds)),
                           "struct_dy_std_mm": float(dy_struct.std())},
               "seeds": args.seeds,
               "error_bar": "±1 std 跨振动实现（同频谱不同随机相位）",
               "baseline_before_correction": {
                   str(s): baselines[s] for s in args.seeds if s in baselines},
               "default_cfg": DEFAULT_CFG, "specs": specs, "results": []}
    for spec in specs:
        param = spec["param"]
        sub = [x for x in rows if x["param"] == param]
        for v in sorted({float(x["value"]) for x in sub}):
            rs = [x for x in sub if float(x["value"]) == v]
            mean = {k: float(np.mean([float(x[k]) for x in rs])) for k in ALL_NUMERIC
                    if k in rs[0]}
            std = {k: float(np.std([float(x[k]) for x in rs])) for k in ALL_NUMERIC
                   if k in rs[0]}
            star = "*" if float(v) == float(DEFAULT_CFG[param]) else " "
            print(f"  {param:20s} {v:>8g}{star} {mean['disp_r2']:>7.4f}±{std['disp_r2']:<5.4f} "
                  f"{mean['disp_rmse_mm']:>7.3f}±{std['disp_rmse_mm']:<5.3f} "
                  f"{mean['disp_corr']:>7.4f}±{std['disp_corr']:<5.4f} "
                  f"{mean['h_dy_rmse_px']:>12.3f} "
                  f"{rs[0]['branch'].split('_')[-1]:>8s}/{rs[0]['tracker']}")
            summary["results"].append({"param": param, "value": v, "n": len(rs),
                                       "mean": mean, "std": std})
    print("=" * 96)

    with open(out_dir / "sensitivity_oat.json", "w", encoding="utf-8") as f:
        json.dump(_convert_numpy(summary), f, indent=2, ensure_ascii=False)
    print(f"  [保存] {out_dir / 'sensitivity_oat.json'}")
    plot_oat_summary(rows, specs, out_dir)
    bl_rmse = (float(np.mean([b["disp_rmse_mm"] for b in baselines.values()]))
               if baselines else None)
    plot_oat_boxplots(rows, specs, out_dir, baseline_rmse=bl_rmse)
    print(f"\n  总耗时 {(time.time() - t0) / 60:.1f} min | 输出: {out_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
