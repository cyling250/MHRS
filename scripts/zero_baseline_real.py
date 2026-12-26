"""零基线（实拍静置窗）——相机真值为 0，方法不得发明或抹掉运动。

对每段静置段开头拉绳前的零基线窗（res/cut/manifest.json 的
zero_baseline_video_s）运行完整 MHRS 管线（相机锁死、结构仍在衰减振动），检查：
①估计相机运动 ≈ 0；②校正不改变标靶读数；③对传感器静置段的相关保持。
逐段结果 JSON/图输出到 out/zero_baseline/。

用法（每段每设置各一次）:
  python scripts/zero_baseline_real.py --seg 24mm [--clahe]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import scipy.signal as sp_signal

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core.aruco import detect_marker_track, mm_per_pixel  # noqa: E402
from core.stabilization import (  # noqa: E402
    correct_target_displacement, estimate_camera_motion, select_and_track_background_candidates)
from utils.camera import read_frames  # noqa: E402
from utils.plot import _ensure_font  # noqa: E402
from utils.sensor_calibrate import load_calibration, preprocess_acc_mv  # noqa: E402
from utils.sensor_eval import compare_fixed_shift  # noqa: E402
from utils.shift_estimator import PIPELINE_PARAMS as P, RANSAC_THRESH  # noqa: E402

_ensure_font()
OUT = ROOT / "out" / "zero_baseline"
FPS = 119.88


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True, choices=["24mm", "50mm", "70mm", "135mm", "200mm"])
    ap.add_argument("--clahe", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    man = json.load(open(ROOT / "res/cut/manifest.json", encoding="utf-8"))["segments"][args.seg]
    zb = man["events_prior"]["zero_baseline_video_s"]
    content0 = man["slices"][f"{args.seg}_static"]["content_start_in_raw_s"]
    f0 = int(round((zb[0] - content0) * FPS))
    n = int(round((zb[1] - zb[0]) * FPS))
    print(f"[{args.seg}] 零基线窗 原始视频 {zb[0]:.2f}–{zb[1]:.2f}s → 静态切片帧 {f0}+{n} | clahe={args.clahe}")
    video = ROOT / "res/cut" / f"{args.seg}_static.mov"
    frames, fps = read_frames(video, n, start_frame=f0, clahe=args.clahe)
    n = frames.shape[0]
    K, dist = load_calibration(ROOT / "out/calib" / f"{args.seg}_calib.json")
    mt = detect_marker_track(frames, K, dist)
    marker = mt["centers"]
    mmppx = mm_per_pixel(mt, 0)
    traj, pts0, n_cand, n_tr = select_and_track_background_candidates(
        frames, cell=P["cell"], per_cell=P["per_cell"], search_margin=P["search_margin"], ncc_min=P["ncc_min"])
    g0 = frames[0].copy()
    del frames
    est = estimate_camera_motion(
        traj, marker, ransac_thresh=RANSAC_THRESH, vote_thresh=P["vote_thresh"], rel_thresh=P["rel_thresh"],
        min_coherence=P["min_coherence"], min_layer_frac=P["min_layer_frac"], min_layer_pts=P["min_layer_pts"],
        axis=0, use_coherence=P["use_coherence"], corr_thresh=P["corr_thresh"], resid_rms_px=P["resid_rms_px"],
        cov_min_px=P["cov_min_px"], extrap_max=P["extrap_max"], loo_max_px=P["loo_max_px"],
        exclude_near_structure=True, block_radius=P["block_radius"],
        dilate_frac=P["dilate_frac"])
    cam = est["cam_disp_px"]
    if est["model"] == "failed":
        cam = np.zeros_like(cam)
    dy_raw = (marker[:, 0] - marker[0, 0]) * mmppx
    dy_corr = correct_target_displacement(marker, cam, mmppx, axis=0)
    diff = dy_corr - dy_raw
    acc = np.loadtxt(ROOT / "res/acc/processed" / f"{args.seg.removesuffix('mm')}_prep.csv", delimiter=",", skiprows=1)
    acc_f = preprocess_acc_mv(acc[:, 1], 200.0)
    th = json.load(open(ROOT / "out" / f"{args.seg}_motion" / "shift_estimate" / "theta_params.json", encoding="utf-8"))
    m = compare_fixed_shift(sp_signal.medfilt(dy_corr, 5), fps, acc[:, 0], acc_f, float(th["theta_raw_s"]),
                            float(th["sign"]), start_frame=zb[0] * FPS)
    res = {
        "seg": args.seg, "clahe": bool(args.clahe), "window_raw_s": zb, "start_frame_in_static": int(f0),
        "n_frames": int(n), "mm_per_px": float(mmppx), "n_candidates": int(n_cand), "n_tracked": int(n_tr),
        "model": est["model"], "failure": est.get("failure", ""), "triggers": est["triggers"],
        "n_background": int(len(est["background_idx"])), "n_inliers": int(est["inlier_mask"].sum()),
        "follows_marker": bool(est["follows_marker"]), "guard": est["guard"],
        "cam_px_std": [float(cam[:, a].std()) for a in range(2)],
        "cam_px_max": [float(np.abs(cam[:, a]).max()) for a in range(2)],
        "cam_mm_std_x": float(cam[:, 0].std() * mmppx),
        "dy_raw_mm_std": float(dy_raw.std()), "dy_corr_mm_std": float(dy_corr.std()),
        "corr_minus_raw_mm_rms": float(np.sqrt(np.mean(diff ** 2))), "corr_minus_raw_mm_max": float(np.abs(diff).max()),
        "marker_px_std": [float((marker[:, a] - marker[0, a]).std()) for a in range(2)],
        "sensor": {k: float(v) for k, v in m.items() if np.ndim(v) == 0}, "theta_raw_s": float(th["theta_raw_s"]),
        "elapsed_s": time.time() - t0,
    }
    tag = f"{args.seg}_c{int(args.clahe)}"
    with open(OUT / f"{tag}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    # 全量轨迹与内点坐标落盘（供复核与重绘，不只留 100dpi 图）
    t = np.arange(n) / fps
    np.savez_compressed(
        OUT / f"{tag}_traj.npz",
        t=t, marker_px=marker, cam_px=cam, dy_raw_mm=dy_raw, dy_corr_mm=dy_corr,
        ref_disp_mm=np.asarray(m["ref_disp_mm"]), pts0=pts0,
        background_idx=est["background_idx"], inlier_mask=est["inlier_mask"],
        is_background=est["is_background"], g0=g0)
    fig, ax = plt.subplots(2, 2, figsize=(14, 7))
    for k, bg in zip(pts0, est["is_background"]):
        cv2.circle(g0, (int(k[0]), int(k[1])), 6, (0, 200, 0) if bg else (0, 0, 255), 1)
    for j, k in enumerate(pts0[est["background_idx"]][est["inlier_mask"]]):
        cv2.circle(g0, (int(k[0]), int(k[1])), 9, (0, 220, 255), 2)
    ax[0, 0].imshow(cv2.cvtColor(g0, cv2.COLOR_BGR2RGB))
    ax[0, 0].set_title(f"[{args.seg}] zero-baseline window | model={est['model']} inliers={res['n_inliers']}")
    ax[0, 0].axis("off")
    ax[0, 1].plot(t, cam[:, 0], lw=0.7, label="cam x (px)")
    ax[0, 1].plot(t, cam[:, 1], lw=0.7, label="cam y (px)")
    ax[0, 1].set_title(f"estimated camera motion (truth = 0) | x std {cam[:, 0].std():.3f}px max {np.abs(cam[:, 0]).max():.2f}px")
    ax[0, 1].set_xlabel("time in window (s)")
    ax[0, 1].legend(fontsize=8)
    ax[0, 1].grid(alpha=0.3)
    ax[1, 0].plot(t, dy_raw, lw=0.7, label="raw target x (mm)")
    ax[1, 0].plot(t, dy_corr, lw=0.7, label="corrected (mm)")
    ax[1, 0].set_title(f"target displacement raw vs corrected | change RMS {res['corr_minus_raw_mm_rms']:.4f}mm")
    ax[1, 0].set_xlabel("time in window (s)")
    ax[1, 0].legend(fontsize=8)
    ax[1, 0].grid(alpha=0.3)
    ax[1, 1].plot(t, sp_signal.medfilt(dy_corr, 5), lw=0.7, label="corrected (medfilt)")
    ax[1, 1].plot(t, m["ref_disp_mm"], lw=0.7, label="sensor reference")
    ax[1, 1].set_title(f"vs sensor (theta_raw={th['theta_raw_s']:.3f}s) | Corr {m['disp_corr']:+.3f}")
    ax[1, 1].set_xlabel("time in window (s)")
    ax[1, 1].legend(fontsize=8)
    ax[1, 1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / f"{tag}.png", dpi=100)
    print(json.dumps({k: v for k, v in res.items() if k not in ("guard", "sensor")}, ensure_ascii=False))
    print(f"[完成] {OUT / tag}.json | 耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
