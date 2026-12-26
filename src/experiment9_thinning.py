"""实验9：可用背景量扫描。

按空间均匀采样把候选背景点稀疏化到保留比例 f（1.0/0.75/0.5/0.25/0.1/0.05），
隔离"可用背景纹理量"对估计质量的影响。载体与真值同实验3（135mm_static 帧
840–1320 + 频谱真实相机振动），指标同实验3 的单应域与结构位移域双口径。
缓存复用实验3 的轨迹/估计两级机制（稀疏化点集进入轨迹签名，保留比例进入估计签名）。

用法:
  python src/experiment9_thinning.py --list
  python src/experiment9_thinning.py
输出（out/135mm_static/thinning/）:
  thinning_runs.csv / thinning_summary.json / fig_thinning.png
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.signal as sp_signal  # noqa: E402

import experiment3_parameter_sensitivity as exp3  # noqa: E402
from core.stabilization import (  # noqa: E402
    correct_target_displacement, estimate_camera_motion, select_cell_texture_points)
from utils.camera import read_frames  # noqa: E402

exp3._ensure_font()

OUT_DIR = PROJECT_ROOT / "out" / "135mm_static" / "thinning"
THIN_LEVELS = [1.0, 0.75, 0.5, 0.25, 0.1, 0.05]
SEEDS = [42, 123, 2024, 7, 99]


def thin_points(pts: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """空间均匀稀疏化：随机洗牌后取前 int(frac*N) 个（确定性）。"""
    if frac >= 1.0:
        return pts
    rng = np.random.default_rng(1000 + seed)
    idx = rng.permutation(len(pts))[: max(int(round(frac * len(pts))), 8)]
    return pts[np.sort(idx)]


def run_level(frac: float, seed: int, frames, dy_struct: np.ndarray,
              params_gt: np.ndarray, fps: float, K, dist) -> dict:
    cfg = {**exp3.DEFAULT_CFG, "thin_frac": frac}
    marker_track = exp3.detect_marker_track(frames, K, dist, target_id=exp3.TARGET_ID)
    marker_px = marker_track["centers"]
    mm_px = exp3.mm_per_pixel(marker_track, 0)
    pts = select_cell_texture_points(frames[0], None, cell=cfg["cell"], per_cell=cfg["per_cell"],
                                     block_radius=cfg["ncc_block_radius"])
    pts = thin_points(pts, frac, seed)
    if pts.shape[0] < 8:
        raise RuntimeError(f"稀疏化后点数不足 ({pts.shape[0]})")
    sig = exp3.traj_signature(exp3.VIDEO_PATH, frames.shape, pts,
                              f"carrier[{exp3._carrier_id[0]}]|ncc|b{cfg['ncc_block_radius']}"
                              f"_s{cfg['ncc_search_margin']}_min{cfg['ncc_min']}",
                              n_frames=frames.shape[0], start_frame=exp3.START_FRAME)
    traj = exp3.load_cached_traj(exp3._cache_dir[0], sig)
    if traj is None:
        traj_all, valid, n_tr = exp3.track_ncc_all_frames(
            frames, pts, block_radius=cfg["ncc_block_radius"],
            search_margin=cfg["ncc_search_margin"], ncc_min=cfg["ncc_min"])
        traj = traj_all[:, valid, :, :]
        exp3.save_cached_traj(exp3._cache_dir[0], sig, traj)
    est = estimate_camera_motion(
        traj, marker_px[: traj.shape[0]], ransac_thresh=cfg["ransac_thresh"],
        vote_thresh=cfg["inlier_ratio_thresh"], rel_thresh=cfg["rel_thresh"],
        corr_thresh=cfg["corr_thresh"], resid_rms_px=cfg["resid_rms_px"],
        cov_min_px=cfg["cov_min_px"], extrap_max=cfg["extrap_max"],
        loo_max_px=cfg["loo_max_px"], axis=0, exclude_near_structure=False)
    if est["model"] == "failed":
        m = {k: float("nan") for k in exp3.HEADLINE_KEYS}
        m.update({"branch": "failed", "n_thin": int(pts.shape[0])})
        print(f"      f={frac:.2f} seed={seed}: 失败 {est['failure']}")
        return m
    dy_corr = correct_target_displacement(marker_px[: traj.shape[0]], est["cam_disp_px"], mm_px, axis=0)
    dy_med = sp_signal.medfilt(dy_corr, kernel_size=exp3.MEDFILT_K)
    if est["model"] == "homography":
        params_est = est["params_8dof"]
    else:
        params_est = np.zeros((traj.shape[0], 8))
        params_est[:, 0] = params_est[:, 4] = 1.0
        params_est[:, 2] = est["cam_disp_px"][:, 0]
        params_est[:, 5] = est["cam_disp_px"][:, 1]
    m = {**exp3._disp_metrics(dy_med, dy_struct), **exp3._homog_metrics(params_est, params_gt)}
    m.update({"branch": est["model"], "n_thin": int(pts.shape[0]),
              "n_inliers": int(est["inlier_mask"].sum())})
    print(f"      f={frac:.2f} seed={seed}: R²={m['disp_r2']:+.4f} RMSE={m['disp_rmse_mm']:.3f}mm "
          f"Corr={m['disp_corr']:+.4f} | {m['branch']} 内点 {m['n_inliers']}")
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description="可用背景量扫描（候选点空间稀疏化）")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = ap.parse_args()
    if args.list:
        print(f"档位 f={THIN_LEVELS}，seeds={args.seeds}")
        return
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exp3.N_FRAMES, exp3.START_FRAME = 480, 840
    frames_all, fps = read_frames(exp3.VIDEO_PATH, exp3.N_FRAMES, start_frame=exp3.START_FRAME)
    K, dist = exp3._load_calibration(exp3.CALIB_PATH)
    exp3._frames_provider[0] = frames_all
    exp3._cache_dir[0] = OUT_DIR / "track_cache"
    exp3._est_cache_dir[0] = OUT_DIR / "est_cache"
    dy_struct = exp3.load_struct_truth(frames_all, K, dist, OUT_DIR, exp3.N_FRAMES,
                                       exp3.START_FRAME, axis=exp3.VIB_AXIS)
    rows: list[dict] = []
    for frac in THIN_LEVELS:
        carrier = exp3.build_carrier(frames_all, K, fps, exp3.CARRIER_SEED, exp3.AMP_SCALE,
                                     exp3.FLOOR_RATIO)
        cid = f"thin{frac:.2f}_{exp3._spectrum_sha(exp3.SPECTRUM_NPZ)[:8]}"
        exp3._carrier_id[0] = cid
        params_gt = carrier["params_gt"]
        for seed in args.seeds:
            np.random.seed(seed)
            try:
                m = run_level(frac, seed, carrier["vibrated"], dy_struct, params_gt, fps, K, dist)
            except RuntimeError as exc:
                print(f"      f={frac:.2f} seed={seed}: [失败] {exc}")
                continue
            rows.append({"thin_frac": frac, "seed": seed, **{k: v for k, v in m.items()}})
    with open(OUT_DIR / "thinning_runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for frac in THIN_LEVELS:
        rs = [r for r in rows if r["thin_frac"] == frac]
        if rs:
            summary[str(frac)] = {k: {"mean": float(np.mean([r[k] for r in rs])),
                                      "std": float(np.std([r[k] for r in rs]))}
                                  for k in exp3.HEADLINE_KEYS if k in rs[0]}
    json.dump({"created": datetime.now().isoformat(timespec="seconds"),
               "levels": THIN_LEVELS, "seeds": args.seeds, "summary": summary},
              open(OUT_DIR / "thinning_summary.json", "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    fr = sorted(summary.keys(), key=float)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    x = range(len(fr))
    ax[0].errorbar(x, [summary[k]["disp_rmse_mm"]["mean"] for k in fr],
                   yerr=[summary[k]["disp_rmse_mm"]["std"] for k in fr], capsize=3, color="#2E86AB")
    ax[0].set_xticks(list(x))
    ax[0].set_xticklabels([f"{float(k):.2f}" for k in fr])
    ax[0].set_xlabel("candidate keep fraction f")
    ax[0].set_ylabel("structural RMSE (mm)")
    ax[0].grid(alpha=0.3)
    ax[1].errorbar(x, [summary[k]["disp_corr"]["mean"] for k in fr],
                   yerr=[summary[k]["disp_corr"]["std"] for k in fr], capsize=3, color="#8E44AD")
    ax[1].set_xticks(list(x))
    ax[1].set_xticklabels([f"{float(k):.2f}" for k in fr])
    ax[1].set_xlabel("candidate keep fraction f")
    ax[1].set_ylabel("structural Corr")
    ax[1].grid(alpha=0.3)
    fig.suptitle("可用背景量扫描（135mm 频谱载体，5 种子）")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_thinning.png", dpi=150)
    print(f"\n[完成] {len(rows)} 条记录 → {OUT_DIR} | 耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
