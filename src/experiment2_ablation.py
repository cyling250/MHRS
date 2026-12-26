"""实验2：真实相机振动视频上的三模块消融。

三模块：
  A 标靶差分一致性分类（core.stabilization.classify_by_marker_differential）
  B NCC 块匹配全序列跟踪（删除 B 时改用大窗 LK）
  C 时域投票 + 残差相关剔除 + 相机运动守卫与平移降级（删除 C 时改用逐帧最小二乘）

共 8 组模块组合与 2 个守卫对照臂（仅单应 / 仅平移）。校正走等价路径（标靶像素
位移扣除标靶处相机运动，mm/px 取 PnP 口径）。全部配置共用预先确定的
(shift, sign)，以传感器参考位移为唯一真值，指标统一由 utils.sensor_eval 给出。

用法:
  python src/experiment2_ablation.py --name 135mm
  python src/experiment2_ablation.py --name 50mm --clahe
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.signal as sp_signal

from core.stabilization import (
    classify_by_marker_differential,
    correct_target_displacement,
    estimate_camera_motion,
    marker_projection,
)
from core.aruco import TARGET_ID, detect_marker_track, mm_per_pixel
from utils.camera import read_frames
from utils.plot import _ensure_font
from utils.sensor_calibrate import (
    ADOPTED_K_M_S2_PER_MV,
    load_accelerometer,
    load_calibration,
    preprocess_acc_mv,
)
from utils.sensor_eval import compare_fixed_shift, load_shift, METRIC_KEYS  # 指标工具包（包模块）
from utils.shift_estimator import PIPELINE_PARAMS as _P  # 全局参数单一来源
from utils.traj_cache import traj_signature, load_cached_traj, save_cached_traj

_ensure_font()  # 中文字体（SimHei），否则图题出现豆腐块

# =========================================================================
# 路径配置
# =========================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 评估窗与对齐参数（与 focal_motion_verify 同窗）
SEGMENTS = {
    "24mm": dict(start=668, n=5932),
    "50mm": dict(start=695, n=5994),
    "70mm": dict(start=671, n=5994),
    "135mm": dict(start=697, n=5994),
    "200mm": dict(start=715, n=5994),
}
SEEDS = [42]
RANSAC_THRESH = 2.0
INLIER_RATIO = _P["vote_thresh"]
ACCEL_LP_HZ = 10.0      # 位移→加速度前/传感器共同低通截止频率
MEDFILT_K = 5           # ArUco 逐帧抖动中值滤波（与全管线口径一致）
VIB_AXIS = 0            # 结构振动所在的图像轴（x 轴）

# 选点与分类（模块 A）、跟踪（模块 B）——取自 shift_estimator.PIPELINE_PARAMS，不另设一套
CELL, PER_CELL = _P["cell"], _P["per_cell"]
BLOCK_RADIUS = _P["block_radius"]
SEARCH_MARGIN, NCC_MIN = _P["search_margin"], _P["ncc_min"]
REL_THRESH, MIN_COHERENCE = _P["rel_thresh"], _P["min_coherence"]
MIN_LAYER_FRAC, MIN_LAYER_PTS = _P["min_layer_frac"], _P["min_layer_pts"]
USE_COHERENCE = _P["use_coherence"]
EXCLUDE_NEAR_STRUCT = _P["exclude_near_structure"]
DILATE_FRAC = _P["dilate_frac"]
LK_WIN, LK_LEVELS = (51, 51), 5


# =========================================================================
# 消融配置
# =========================================================================
# mask: "A"=标靶差分一致性分类, "none"=不分类
# track: "ncc"=NCC 块匹配+全程筛选（模块 B）, "lk"=大窗 LK 逐帧无筛选（删 B）
# est:   "voting"=投票+守卫+残差相关剔除（模块 C）, "lsq"=逐帧 DLT 最小二乘（删 C）
# model: 守卫对照臂，"homography"=不降级, "translation"=直接平移
ABLATION_CONFIGS = [
    {"key": "A+B+C", "desc": "差分分类 + NCC + 投票/守卫", "mask": "A", "track": "ncc", "est": "voting"},
    {"key": "A+B", "desc": "差分分类 + NCC + LSQ（删投票与守卫）", "mask": "A", "track": "ncc", "est": "lsq"},
    {"key": "A+C", "desc": "差分分类 + LK + 投票/守卫（删NCC）", "mask": "A", "track": "lk", "est": "voting"},
    {"key": "A", "desc": "差分分类 + LK + LSQ（删B+C）", "mask": "A", "track": "lk", "est": "lsq"},
    {"key": "B+C", "desc": "不分类 + NCC + 投票/守卫（删A）", "mask": "none", "track": "ncc", "est": "voting"},
    {"key": "B", "desc": "不分类 + NCC + LSQ（删A+C）", "mask": "none", "track": "ncc", "est": "lsq"},
    {"key": "C", "desc": "不分类 + LK + 投票/守卫（删A+B）", "mask": "none", "track": "lk", "est": "voting"},
    {"key": "全删", "desc": "不分类 + LK + LSQ（删A+B+C）", "mask": "none", "track": "lk", "est": "lsq"},
    {"key": "守卫·仅单应", "desc": "A+B+C 去掉平移降级", "mask": "A", "track": "ncc", "est": "voting",
     "model": "homography"},
    {"key": "守卫·仅平移", "desc": "A+B+C 不做单应（直接平移）", "mask": "A", "track": "ncc", "est": "voting",
     "model": "translation"},
]


# =========================================================================
# 通用工具
# =========================================================================


def _convert_numpy(obj):
    """递归将 numpy 类型转为 Python 原生类型，用于 JSON 序列化。"""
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


# =========================================================================
# 模块 C（删 C 臂）：逐帧 DLT 最小二乘
# =========================================================================


def estimate_homography_from_trajectories_lsq(tracked_points):
    """纯最小二乘估计单应参数（DLT，无 RANSAC，无投票）。"""
    n_frames = tracked_points.shape[0]
    params_est = np.zeros((n_frames, 8), dtype=np.float64)
    params_est[0] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    ref_pts = tracked_points[0, :, 0, :]
    for i in range(1, n_frames):
        curr = tracked_points[i, :, 0, :]
        valid = ~(np.all(ref_pts == 0, axis=1) | np.all(curr == 0, axis=1))
        if valid.sum() < 4:
            params_est[i] = params_est[i - 1]
            continue
        H, _ = cv2.findHomography(ref_pts[valid], curr[valid], method=0)
        if H is None:
            params_est[i] = params_est[i - 1]
            continue
        params_est[i] = [H[0, 0], H[0, 1], H[0, 2], H[1, 0], H[1, 1], H[1, 2], H[2, 0], H[2, 1]]
    print(f"      [LSQ] {n_frames} 帧, 使用 {tracked_points.shape[1]} 个点")
    return params_est


# =========================================================================
# 模块 A 布点 + 模块 B 跟踪（每种跟踪器的轨迹只算一次，配置间复用；带校验码缓存）
# =========================================================================

_TRACKER_PARAMS = {"ncc": f"ncc_b{BLOCK_RADIUS}_s{SEARCH_MARGIN}_min{NCC_MIN}", "lk": f"lk_win{LK_WIN[0]}_lvl{LK_LEVELS}"}
_SELECTION_PARAMS = f"cell{CELL}x{PER_CELL}_b{BLOCK_RADIUS}"


def build_trajectories(frames: np.ndarray, init_points: np.ndarray, track_mode: str):
    """track="ncc" → NCC 全序列+全程筛选（模块 B）；track="lk" → 大窗 LK，只留全程未丢失的点（删 B）。"""
    from core.stabilization import track_lk_full_frames, track_ncc_all_frames

    if track_mode == "ncc":
        traj_all, valid, n_tracked = track_ncc_all_frames(
            frames, init_points, block_radius=BLOCK_RADIUS, search_margin=SEARCH_MARGIN, ncc_min=NCC_MIN)
        print(f"      [NCC] 全程有效 {n_tracked}/{init_points.shape[0]}")
        if n_tracked < 4:
            return None, 0
        return traj_all[:, valid, :, :], n_tracked
    elif track_mode == "lk":
        traj = track_lk_full_frames(frames, init_points, lk_win=LK_WIN, lk_levels=LK_LEVELS)
        never_lost = np.all(np.all(traj != 0, axis=3), axis=(0, 2))
        n_alive = int(never_lost.sum())
        print(f"      [LK] 全程未丢失 {n_alive}/{init_points.shape[0]}（无筛选，LK 漂移照常保留）")
        if n_alive < 4:
            return None, 0
        return traj[:, never_lost, :, :], n_alive
    raise ValueError(f"未知 track_mode: {track_mode}")


def load_or_build_trajectories(frames: np.ndarray, init_points: np.ndarray,
                               track_mode: str, video: Path, cache_dir: Path, clahe: bool = False):
    """带校验码缓存的轨迹构建：命中直接 npz 复用，未命中计算并落盘。

    校验码带上 CLAHE 开关：输入预处理不同，轨迹不同，两套设置的缓存不能互认。
    """
    params = f"{_SELECTION_PARAMS}|{_TRACKER_PARAMS[track_mode]}|clahe{int(clahe)}"
    sig = traj_signature(video, frames.shape, init_points, params)
    traj = load_cached_traj(cache_dir, sig)
    if traj is not None:
        return traj, int(traj.shape[1])
    traj, n_tr = build_trajectories(frames, init_points, track_mode)
    if traj is not None:
        save_cached_traj(cache_dir, sig, traj)
    return traj, n_tr


# =========================================================================
# 单配置运行：估计 → 等价校正 → 固定 shift 评估
# =========================================================================


def run_config(
    cfg: dict,
    traj,
    marker_px: np.ndarray,
    mm_per_px: float,
    fps: float,
    t_csv: np.ndarray,
    acc_mv_f: np.ndarray,
    shift_s: float,
    sign: float,
    start_frame: float = 0.0,
) -> dict:
    """跑单个消融配置，返回指标 dict（含诊断用曲线）。

    注意：随机种子由调用方（main）在调用前设置，仅影响估计环节（RANSAC 采样）。
    """
    use_a = cfg["mask"] == "A"
    if cfg["est"] == "voting":
        est = estimate_camera_motion(
            traj, marker_px, ransac_thresh=RANSAC_THRESH, vote_thresh=INLIER_RATIO,
            rel_thresh=REL_THRESH, min_coherence=MIN_COHERENCE,
            min_layer_frac=MIN_LAYER_FRAC, min_layer_pts=MIN_LAYER_PTS, axis=VIB_AXIS, use_coherence=USE_COHERENCE,
            exclude_near_structure=EXCLUDE_NEAR_STRUCT, block_radius=BLOCK_RADIUS, dilate_frac=DILATE_FRAC,
            use_classification=use_a, force_model=cfg.get("model"))
        cam, n_inliers, model = est["cam_disp_px"], int(est["inlier_mask"].sum()), est["model"]
        follows = est["follows_marker"]
    else:
        if use_a:
            is_bg, _ = classify_by_marker_differential(
                traj, marker_px, REL_THRESH, MIN_COHERENCE, MIN_LAYER_FRAC, MIN_LAYER_PTS, VIB_AXIS, USE_COHERENCE)
            sub = traj[:, is_bg]
        else:
            sub = traj
        m0 = marker_px[0]
        cam = marker_projection(estimate_homography_from_trajectories_lsq(sub), (float(m0[0]), float(m0[1]))) - m0
        n_inliers, model, follows = int(sub.shape[1]), "lsq", False

    dy_corr = correct_target_displacement(marker_px, cam, mm_per_px, axis=VIB_AXIS)
    dy_med = sp_signal.medfilt(dy_corr, kernel_size=MEDFILT_K)
    m = compare_fixed_shift(dy_med, fps, t_csv, acc_mv_f, shift_s, sign, start_frame=start_frame)
    diag_curves = {"ref_disp_mm", "acc_vis", "acc_sens_mps2", "t_vis"}
    metrics = {k: float(v) for k, v in m.items() if k not in diag_curves}
    metrics.update({"n_inliers": int(n_inliers), "n_tracked": int(traj.shape[1]),
                    "h_dy_std_px": float(cam[:, 1].std())})
    print(f"      → [{model}] 位移Corr={m['disp_corr']:+.4f} R²={m['disp_r2']:+.4f} "
          f"RMSE={m['disp_rmse_mm']:.3f}mm MAE={m['disp_mae_mm']:.3f}mm "
          f"AccelCorr={m['accel_corr']:+.4f} 幅值比={m['amp_ratio']:.3f} "
          f"包络Corr={m['env_corr']:.3f} 相位差={m['phase_err_deg']:+.1f}°"
          + ("（警告：内点随结构运动）" if follows else ""))
    return {**metrics, "model": model, "dy_raw_corr": dy_corr, "dy_med": dy_med, "cmp": m,
            "h_dy": cam[:, 1].copy()}


# =========================================================================
# 可视化与汇总
# =========================================================================


def plot_config_timehistory(res: dict, key: str, desc: str, out_dir: Path, shift_s: float,
                            sign: float) -> None:
    """主配置诊断图：dy 校正效果 + 位移域时程对比（物理 mm）+ 加速度域对比。"""
    m = res["cmp"]
    t_vis = m["t_vis"]
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    axes[0].plot(t_vis, res["dy_raw_corr"], lw=0.8, color="#E67E22", label="dy corrected")
    axes[0].plot(t_vis, res["dy_med"], lw=0.9, color="#2E86AB", label="dy medfilt")
    axes[0].set_ylabel("dy (mm)"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[0].set_title(f"[{key}] {desc} | shift={shift_s:.3f}s (fixed) | "
                      f"Corr={m['disp_corr']:.4f} R^2={m['disp_r2']:.4f} RMSE={m['disp_rmse_mm']:.3f}mm")
    axes[1].plot(t_vis, res["dy_med"], lw=1.1, color="#2E86AB", label="dy corrected (struct)")
    axes[1].plot(t_vis, m["ref_disp_mm"], lw=0.9, alpha=0.85, color="#E74C3C",
                 label=f"sensor disp = -a/w0^2 (f0={m['f0_ref_hz']:.2f}Hz, k={ADOPTED_K_M_S2_PER_MV})")
    axes[1].set_ylabel("dy (mm)"); axes[1].legend(); axes[1].grid(alpha=0.3)
    axes[2].plot(t_vis, m["acc_vis"], lw=0.9, color="#7D3C98", label="visual accel (dy'')")
    axes[2].plot(t_vis, sign * m["acc_sens_mps2"], lw=0.8, alpha=0.85, color="#E74C3C",
                 label="sensor ×k (aligned)")
    axes[2].set_xlabel("Video time (s)"); axes[2].set_ylabel("accel (m/s²)")
    axes[2].legend(); axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"fig_timehistory_{key}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def aggregate_seeds(all_seed_results: list[list[dict]]) -> list[dict]:
    """多种子聚合：每配置各指标 mean±std（按 label 匹配，容忍个别配置失败跳过）。"""
    agg = []
    for cfg in ABLATION_CONFIGS:
        per = [next((r for r in sr if r.get("label") == cfg["key"]), None) for sr in all_seed_results]
        per = [p for p in per if p is not None]
        if not per:
            continue
        m_mean, m_std = {}, {}
        for mk in [*METRIC_KEYS, "n_inliers", "n_tracked", "h_dy_std_px"]:
            vals = np.array([float(p[mk]) for p in per], dtype=float)
            m_mean[mk] = float(vals.mean())
            m_std[mk] = float(vals.std())
        agg.append({"label": cfg["key"], "desc": cfg["desc"], "metrics": m_mean,
                    "metrics_std": m_std, "model": per[0].get("model", "")})
    return agg


def save_outputs(agg: list[dict], baseline: dict, shift_s: float, sign: float,
                 seeds: list[int], out_dir: Path, window: dict | None = None) -> None:
    """汇总 CSV/JSON + 汇总柱状图。window: {"frames","start"} 记录本次窗口配置。"""
    import csv
    metric_keys = [*METRIC_KEYS, "n_inliers", "n_tracked", "h_dy_std_px"]
    csv_path = out_dir / "ablation_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "desc", "model"] + metric_keys + [f"{k}_std" for k in metric_keys])
        writer.writeheader()
        for r in agg:
            row = {"label": r["label"], "desc": r["desc"], "model": r.get("model", "")}
            for k in metric_keys:
                row[k] = r["metrics"][k]
                row[f"{k}_std"] = r["metrics_std"][k]
            writer.writerow(row)
    print(f"  [保存] {csv_path}")

    summary = {
        "experiment": "真实相机振动消融（三模块：差分分类 + NCC + 投票/守卫）",
        "created": datetime.now().isoformat(timespec="seconds"),
        "seeds": seeds,
        "window": window or {},
        "shift_s": float(shift_s),
        "sign": float(sign),
        "adopted_k_m_s2_per_mV": ADOPTED_K_M_S2_PER_MV,
        "configs": [
            {"label": r["label"], "desc": r["desc"], "model": r.get("model", ""),
             "metrics": {k: {"mean": r["metrics"][k], "std": r["metrics_std"][k]} for k in metric_keys}}
            for r in agg
        ],
    }
    json_path = out_dir / "ablation_motion.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_convert_numpy(summary), f, indent=2, ensure_ascii=False)
    print(f"  [保存] {json_path}")

    x = np.arange(len(agg))
    disp = [r["metrics"]["disp_corr"] for r in agg]
    disp_s = [r["metrics_std"]["disp_corr"] for r in agg]
    r2s = [r["metrics"]["disp_r2"] for r in agg]
    r2s_s = [r["metrics_std"]["disp_r2"] for r in agg]
    rmses = [r["metrics"]["disp_rmse_mm"] for r in agg]
    rmses_s = [r["metrics_std"]["disp_rmse_mm"] for r in agg]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={"width_ratios": [1.4, 1]})
    w = 0.35
    ax.bar(x - w / 2, disp, w, yerr=disp_s, capsize=3, color="#2E86AB", label="位移级 Corr")
    ax.bar(x + w / 2, r2s, w, yerr=r2s_s, capsize=3, color="#8E44AD", alpha=0.8, label="R²（位移域）")
    ax.axhline(baseline["disp_corr"], color="#2E86AB", ls="--", lw=1, label=f"校正前位移Corr={baseline['disp_corr']:.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in agg], rotation=20)
    ax.set_ylabel("Correlation / R²")
    ax.set_title(f"相关性指标（固定 shift={shift_s:.3f}s，seed={seeds}）")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    ax2.bar(x, rmses, 0.6, yerr=rmses_s, capsize=3, color="#17A589", label="RMSE")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["label"] for r in agg], rotation=20)
    ax2.set_ylabel("RMSE (mm)")
    ax2.set_title("位移域误差（越小越好）")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig_path = out_dir / "ablation_summary.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [保存] {fig_path}")


# =========================================================================
# 主实验
# =========================================================================


def main() -> None:
    global SEEDS, ABLATION_CONFIGS
    ap = argparse.ArgumentParser(description="真实相机振动三模块消融")
    ap.add_argument("--name", default="135mm", help="段名（如 135mm / 50mm），对应 res/cut/<name>_motion.mov")
    ap.add_argument("--shift-json", type=Path, default=None, help="align_theta 落盘的 shift_params.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--clahe", action="store_true", help="输入帧 CLAHE 对比度预处理")
    ap.add_argument("--configs", type=str, nargs="*", default=None, help="只跑指定配置 key；默认全部")
    ap.add_argument("--out", type=Path, default=None, help="输出目录（默认 out/<name>_motion/ablation_motion）")
    args = ap.parse_args()

    seg = args.name.replace("_motion", "")
    win = SEGMENTS.get(seg)
    if win is None:
        raise SystemExit(f"未知段名 {seg}，可选 {sorted(SEGMENTS)}")
    video = PROJECT_ROOT / "res" / "cut" / f"{seg}_motion.mov"
    calib_path = PROJECT_ROOT / "out" / "calib" / f"{seg}_calib.json"
    accel_path = PROJECT_ROOT / "res" / "acc" / "processed" / f"{seg.removesuffix('mm')}_prep.csv"
    shift_json = args.shift_json or PROJECT_ROOT / "out" / f"{seg}_motion" / "shift_estimate" / "shift_params.json"
    out_dir = args.out or PROJECT_ROOT / "out" / f"{seg}_motion" / "ablation_motion"
    n_frames = args.frames or win["n"]
    start = args.start if args.start is not None else win["start"]

    SEEDS = list(args.seeds)
    if args.configs:
        keys = set(args.configs)
        ABLATION_CONFIGS = [c for c in ABLATION_CONFIGS if c["key"] in keys]
        print(f"  [配置过滤] 只跑: {sorted(keys)}")

    print("=" * 78)
    print(f"  真实相机振动消融: {seg}_motion | 共 {len(ABLATION_CONFIGS)} 配置 | seeds={SEEDS}")
    print("=" * 78)
    t0 = datetime.now()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  输出目录: {out_dir}")

    # ---- 数据 ----
    frames, fps = read_frames(video, n_frames, start_frame=start, clahe=args.clahe)
    n = frames.shape[0]
    K, dist = load_calibration(calib_path)
    marker_track = detect_marker_track(frames, K, dist, target_id=TARGET_ID)
    marker_px, mm_per_px = marker_track["centers"], mm_per_pixel(marker_track, VIB_AXIS)
    t_csv, acc_mv = load_accelerometer(accel_path)
    fs_csv = 1.0 / np.mean(np.diff(t_csv))
    acc_mv_f = preprocess_acc_mv(acc_mv, fs_csv)  # 线性去趋势 + 零相位低通（原生网格）

    # ---- 固定对齐（shift 工具输出，全配置共用）----
    shift_info = load_shift(shift_json)
    shift_s, sign = float(shift_info["shift_s"]), float(shift_info["sign"])
    print(f"  [窗口] 帧 {start}+{n} | 传感器映射 {(start / fps + shift_s):.2f}–{((start + n - 1) / fps + shift_s):.2f}s "
          f"(传感器覆盖 [{t_csv[0]:.2f}, {t_csv[-1]:.2f}]s)")

    # ---- 模块 A 布点 + 模块 B 轨迹（NCC 与 LK 各算一次，配置间复用）----
    from core.stabilization import select_cell_texture_points
    pts = select_cell_texture_points(frames[0], None, cell=CELL, per_cell=PER_CELL, block_radius=BLOCK_RADIUS)
    print(f"  [选点] 分格 {CELL}px×{PER_CELL} → 候选 {pts.shape[0]}")
    trajs = {}
    for tracker in ("ncc", "lk"):
        print(f"    [{tracker}]")
        traj, n_tr = load_or_build_trajectories(frames, pts, tracker, video, out_dir / "track_cache",
                                                clahe=args.clahe)
        if traj is None:
            print(f"    [错误] {tracker} 可跟踪点不足，相关配置将跳过")
        trajs[tracker] = traj
    del frames

    # ---- 校正前基线 ----
    dy_raw = (marker_px[:, VIB_AXIS] - marker_px[0, VIB_AXIS]) * mm_per_px
    b = compare_fixed_shift(sp_signal.medfilt(dy_raw, kernel_size=MEDFILT_K), fps, t_csv, acc_mv_f, shift_s, sign,
                            start_frame=start)
    baseline = {k: float(v) for k, v in b.items() if k not in {"ref_disp_mm", "acc_vis", "acc_sens_mps2", "t_vis"}}
    print(f"    校正前: 位移Corr={b['disp_corr']:+.4f} R²={b['disp_r2']:+.4f} RMSE={b['disp_rmse_mm']:.3f}mm "
          f"|AccelCorr|={abs(b['accel_corr']):.4f} 幅值比={b['amp_ratio']:.3f}")

    # ---- 逐种子跑全部配置 ----
    all_seed_results = []
    for seed_idx, seed in enumerate(SEEDS):
        print("\n" + "=" * 78)
        print(f"  消融运行 {seed_idx + 1}/{len(SEEDS)}  seed={seed}")
        print("=" * 78)
        seed_results = []
        for cfg in ABLATION_CONFIGS:
            print(f"\n  >>> [{cfg['key']}] {cfg['desc']}")
            print("  " + "─" * 50)
            traj = trajs[cfg["track"]]
            if traj is None:
                print("    [跳过] 轨迹不可用")
                continue
            np.random.seed(seed)
            cv2.setRNGSeed(seed)
            try:
                res = run_config(cfg, traj, marker_px[:traj.shape[0]], mm_per_px, fps, t_csv, acc_mv_f,
                                 shift_s, sign, start_frame=start)
            except RuntimeError as exc:
                print(f"    [失败] {exc}")
                continue
            res["label"] = cfg["key"]
            seed_results.append(res)
            if seed_idx == 0 and cfg["key"] == "A+B+C":
                plot_config_timehistory(res, cfg["key"], cfg["desc"], out_dir, shift_s, sign)
                np.savetxt(out_dir / "aruco_disp_A+B+C.csv",
                           np.column_stack([np.arange(len(res["dy_med"])), res["dy_raw_corr"], res["dy_med"]]),
                           delimiter=",", fmt="%.6f", header="frame,dy_corr_mm,dy_med_mm", comments="")
        if seed_results:
            all_seed_results.append(seed_results)

    if not all_seed_results:
        print("\n[错误] 所有配置均失败")
        return

    # ---- 汇总 ----
    agg = aggregate_seeds(all_seed_results)
    print("\n" + "=" * 110)
    print(f"  汇总 (seeds={SEEDS})  [位移域 vs 传感器物理参考；全量指标见 CSV/JSON]")
    print(f"  {'配置':>8s} {'模型':>12s} {'位移Corr':>9s} {'R²':>8s} {'RMSE(mm)':>9s} {'std比':>7s} {'包络':>6s}")
    print("-" * 110)
    for r in agg:
        m = r["metrics"]
        print(f"  {r['label']:>8s} {r.get('model', ''):>12s} {m['disp_corr']:>9.4f} {m['disp_r2']:>8.4f} "
              f"{m['disp_rmse_mm']:>9.3f} {m['disp_std_ratio']:>7.3f} {m['env_corr']:>6.3f}")
    print(f"  校正前基线: 位移Corr={baseline['disp_corr']:+.4f} R²={baseline['disp_r2']:+.4f} RMSE={baseline['disp_rmse_mm']:.3f}mm")
    print("=" * 110)

    save_outputs(agg, baseline, shift_s, sign, SEEDS, out_dir, window={"frames": int(n), "start": int(start)})
    print(f"\n  耗时: {(datetime.now() - t0).total_seconds():.0f}s")
    print(f"  输出目录: {out_dir}")


if __name__ == "__main__":
    main()
