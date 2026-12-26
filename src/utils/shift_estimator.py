"""传感器时间轴 shift 估计工具 — 完整 MHRS 管线校正后与加速度传感器最大点对齐。

用途:
  对含真实相机振动的视频跑完整管线（分格选点 → NCC 跟踪 → 投票与失效自检 →
  反向校正 → ArUco 标靶 dy），将校正后结构位移的二次微分（视觉加速度）与
  加速度传感器做最大值点对齐，得到固定 shift 与传感器轴向符号 sign。
  下游实验一律加载本工具输出的 shift_params.json，不各自搜索对齐。

  不同视频（不同焦距/工况）需分别运行本工具估计各自的 shift。

输出（--out 目录，默认 out/<name>/shift_estimate/）:
  shift_params.json        shift + sign + 质量指标（下游唯一读取的文件）
  fig_shift_estimate.png   校正效果 + 对齐 + 窄带三联图
  dy_series.npz            t_vid / dy_raw / dy_corr / 标靶处相机运动 h_dx, h_dy（诊断缓存）
  points.npz               候选点位置、背景标记、最终内点

用法:
  python src/utils/shift_estimator.py --name 135mm_motion \
      --video res/cut/135mm_motion.mov \
      --calib out/calib/135mm_calib.json \
      --accel res/acc/processed/135_prep.csv \
      --frames 1800 --start 0

依赖: opencv-python, numpy, scipy, matplotlib
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import signal as sp_signal

from core.stabilization import (
    correct_target_displacement,
    estimate_camera_motion,
    select_and_track_background_candidates,
)
from core.aruco import TARGET_ID, detect_marker_track, mm_per_pixel
from utils.camera import read_frames
from utils.plot import _ensure_font
from utils.sensor_calibrate import (
    load_calibration,
    load_accelerometer,
    displacement_to_accel,
    preprocess_acc_mv,
    ACCEL_LP_HZ,
    ADOPTED_K_M_S2_PER_MV,
)

_ensure_font()  # 中文字体（SimHei），否则图题出现豆腐块

RANSAC_THRESH = 2.0
BAND_LO, BAND_HI = 2.0, 3.0  # 结构振动窄带（2.5Hz 阻尼自由衰减）
MEDFILT_K = 5

# 管线参数：一套全局参数，全部焦距段共用
PIPELINE_PARAMS = dict(
    cell=80, per_cell=2,                 # 模块 A 布点：空间分格大小(px)、每格点数
    search_margin=24, ncc_min=0.5,       # 模块 B：NCC 搜索余量(px)、峰值门限
    vote_thresh=0.75,                    # 模块 C：时域一致性投票票率
    rel_thresh=0.03, min_coherence=0.6,  # 模块 A 差分分类：结构簇能量比、背景层一致性
    min_layer_frac=0.15, min_layer_pts=8,  # 模块 A：一致层达到此占比与点数才启用一致性筛选
    use_coherence=False,                   # 模块 A：一致性筛选（第二步）默认关闭，见 classify_by_marker_differential
    exclude_near_structure=False,          # 模块 A：结构邻域过滤（可选）
    block_radius=20, dilate_frac=0.1,      # 模块 A/B：块半径（邻域过滤的膨胀基准）、外扩比例
    corr_thresh=0.5, resid_rms_px=3.0,   # 模块 C：残差相关剔除阈值、平移路径内点残差 RMS(px)
    cov_min_px=0.0, extrap_max=1.0, loo_max_px=1.5,  # 模块 C 守卫：覆盖裕量、外推因子、留一离散度
    # 留一 1.5px：五段标定——通过侧最大 0.82px（70mm），失败侧最小 1.90px（135mm 无 CLAHE，
    # 单应把幅值压到 0.25 而相关仍有 0.92），阈值取两者对中
)


def estimate_shift(
    video: Path,
    calib: Path,
    accel: Path,
    out_dir: Path,
    name: str = "motion",
    n_frames: int = 1800,
    start_frame: int = 0,
    lp_hz: float = ACCEL_LP_HZ,
    target_id: int = TARGET_ID,
    refine: bool = False,
    verbose: bool = True,
    assume_aligned: bool = False,
    vib_axis: int = 0,
    clahe: bool = True,   # 输入帧 CLAHE 预处理（默认开启）
    pipeline_params: dict | None = None,
) -> dict:
    """跑完整管线 → 对齐 → 输出 shift_params.json。返回指标 dict。

    assume_aligned=True：不自行搜索对齐，读取 out_dir 下 align_theta 已落盘的
    shift_params.json（θ + 切片起点），本工具只跑管线产 dy_series.npz
    （下游 focal_motion_verify 读取），诊断写入 shift_estimator_diag.json，
    不覆盖权威 shift_params.json。
    vib_axis：振动轴索引（x 轴为 0）。
    pipeline_params：覆盖 PIPELINE_PARAMS 中任意一项（参数扫描用），默认全局参数。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    params = {**PIPELINE_PARAMS, **(pipeline_params or {})}

    # ---- 1. 读取数据 ----
    frames, fps = read_frames(video, n_frames, start_frame=start_frame, clahe=clahe)
    n = frames.shape[0]
    K, dist = load_calibration(calib)
    t_vid = np.arange(n) / fps

    # ---- 2. 完整管线（只在振动段上做）----
    # 标靶轨迹（PnP、中心像素、视在边长）→ 模块 A 布点、模块 B NCC 跟踪
    # → 模块 A 标靶差分一致性分类 → 模块 C 投票、守卫、单应或平移降级、残差相关剔除
    marker_track = detect_marker_track(frames, K, dist, target_id=target_id)
    marker_px = marker_track["centers"]
    mm_per_px = mm_per_pixel(marker_track, vib_axis)   # 与逐帧 warp 后重新 PnP 的位移口径一致
    traj, pts0, n_cand, n_tracked = select_and_track_background_candidates(
        frames, cell=params["cell"], per_cell=params["per_cell"],
        search_margin=params["search_margin"], ncc_min=params["ncc_min"])
    del frames
    if n_tracked < 4:
        raise RuntimeError(f"全程有效的候选点不足 ({n_tracked})，无法估计相机运动")
    est = estimate_camera_motion(
        traj, marker_px, ransac_thresh=RANSAC_THRESH, vote_thresh=params["vote_thresh"],
        rel_thresh=params["rel_thresh"], min_coherence=params["min_coherence"],
        min_layer_frac=params["min_layer_frac"], min_layer_pts=params["min_layer_pts"],
        axis=vib_axis, use_coherence=params["use_coherence"],
        exclude_near_structure=params["exclude_near_structure"],
        block_radius=params["block_radius"], dilate_frac=params["dilate_frac"],
        # 分类第二步与平移路径的一致性只看测量轴（孔径滑动只在边缘方向）
        corr_thresh=params["corr_thresh"], resid_rms_px=params["resid_rms_px"],
        cov_min_px=params["cov_min_px"], extrap_max=params["extrap_max"], loo_max_px=params["loo_max_px"])
    cam_px = est["cam_disp_px"]
    if est["model"] == "failed":
        print(f"  [失败] 没有可用的背景共识（{est.get('failure')}）：不做校正，输出原始位移并标记 reliable=False")
        cam_px = np.zeros_like(cam_px)

    # ---- 3. 等价校正路径 → 结构位移（mm，0 时刻归零；振动轴见 vib_axis）----
    # 与"逐帧施加逆变换后重新检测标靶"数值等价，不必整帧 warp 与二次检测
    dy_raw = (marker_px[:, vib_axis] - marker_px[0, vib_axis]) * mm_per_px
    dy_corr = correct_target_displacement(marker_px, cam_px, mm_per_px, axis=vib_axis)
    dy_med = sp_signal.medfilt(dy_corr, kernel_size=MEDFILT_K)
    if verbose:
        print(f"  [管线] 校正前 dy std={dy_raw.std():.3f}mm | 校正后 dy std={dy_corr.std():.3f}mm "
              f"| 模型 {est['model']} 内点 {int(est['inlier_mask'].sum())}"
              + (" | 警告：内点随结构运动" if est["follows_marker"] else ""))

    # ---- 4. 视觉加速度 (m/s²)：位移二次微分（spacing 为 1/fs）----
    acc_vis = displacement_to_accel(dy_med, fps, lp_hz) / 1000.0

    # ---- 5. 传感器预处理（线性去趋势 + 低通，原生网格）----
    t_csv, acc_mv = load_accelerometer(accel)
    fs_csv = 1.0 / np.mean(np.diff(t_csv))
    acc_mv_f = preprocess_acc_mv(acc_mv, fs_csv, lp_hz)

    # ---- 6. 对齐：assume_aligned 用权威 θ（shift_params.json，支持窗口起点补偿）；否则最大点对齐 ----
    if assume_aligned:
        auth_path = out_dir / "shift_params.json"
        if not auth_path.exists():
            raise FileNotFoundError(f"assume_aligned 需要既有 {auth_path}（先跑 scripts/align_theta.py）")
        with open(auth_path, encoding="utf-8") as f:
            auth = json.load(f)
        shift_s = float(auth["shift_s"]) + start_frame / fps  # 窗口起点补偿（t_vid 为窗口相对）
        imax_v = imax_c = None
        if verbose:
            print(f"  [对齐] 权威 θ：shift={auth['shift_s']:.3f}s + 窗起点 {start_frame / fps:.3f}s "
                  f"→ {shift_s:.3f}s, sign={float(auth['sign']):+.0f}")
    else:
        imax_v = int(np.argmax(np.abs(acc_vis)))
        imax_c = int(np.argmax(np.abs(acc_mv_f)))
        shift_s = float(t_csv[imax_c] - t_vid[imax_v])
        if verbose:
            print(f"  [对齐] 视觉|max| {t_vid[imax_v]:.3f}s ↔ 传感器|max| {t_csv[imax_c]:.3f}s "
                  f"→ shift={shift_s:.3f}s")

    # 窄带（结构 2.5Hz）滤波器提前设计（供精化与诊断共用）
    # 注意：acc_al_* 已插值到视频时间轴（119.88fps），滤波器必须按 fps 设计；
    # 传感器原生网格滤波（acc_mv_f）已在上面用 fs_csv 完成
    sos_bp_v = sp_signal.butter(4, [BAND_LO, BAND_HI], btype="bandpass", fs=fps, output="sos")
    acc_vis_bp = sp_signal.sosfiltfilt(sos_bp_v, acc_vis)

    # ---- 6.5 可选精化（--refine，默认关闭）：在峰值初值 ±REFINE_SPAN_S 内以
    #      窄带相关最大化为准则微调 shift。----
    shift_peak_s = shift_s
    corr_nb_peak = None
    if refine:
        REFINE_SPAN_S = 1.5
        best = (-1.0, shift_s)
        for cand in np.arange(shift_s - REFINE_SPAN_S, shift_s + REFINE_SPAN_S + 1e-9,
                              1.0 / fps):
            ov_c = (t_vid + cand >= t_csv[0]) & (t_vid + cand <= t_csv[-1])
            if ov_c.sum() < 30 * fps:  # 至少 30s 有效重叠才参与
                continue
            al_bp_c = sp_signal.sosfiltfilt(
                sos_bp_v, ADOPTED_K_M_S2_PER_MV * np.interp(t_vid + cand, t_csv, acc_mv_f))
            c_c = abs(float(np.corrcoef(acc_vis_bp[ov_c], al_bp_c[ov_c])[0, 1]))
            if c_c > best[0]:
                best = (c_c, float(cand))
        corr_nb_peak = best[0]
        if verbose:
            print(f"  [精化] 峰值初值 shift={shift_s:.3f}s → 窄带相关最大化 "
                  f"shift={best[1]:.3f}s (窄带 Corr={best[0]:.4f})")
        shift_s = best[1]

    # ---- 7. 重叠窗口内质量指标 ----
    overlap = (t_vid + shift_s >= t_csv[0]) & (t_vid + shift_s <= t_csv[-1])
    acc_al_mv = np.interp(t_vid + shift_s, t_csv, acc_mv_f)
    ov = overlap
    if ov.sum() < 50:
        raise RuntimeError("传感器与视频无有效时间重叠")

    # 传感器轴向符号：一次性确定（mV → m/s² 用 ADOPTED_K，相关性不受 k 影响）
    # refine 路径下全带相关可能弱到无符号意义，此时 sign 由窄带相关符号确定。
    acc_al_mps2 = ADOPTED_K_M_S2_PER_MV * acc_al_mv
    corr_raw = float(np.corrcoef(acc_vis[ov], acc_al_mps2[ov])[0, 1])

    acc_al_bp = sp_signal.sosfiltfilt(sos_bp_v, acc_al_mps2)
    corr_nb_signed = float(np.corrcoef(acc_vis_bp[ov], acc_al_bp[ov])[0, 1])
    if assume_aligned:
        sign = float(auth["sign"])
        sign_source = "theta_authoritative"
        if refine:
            print("  [提示] assume_aligned 下 refine 无效（对齐已由 align_theta 确定），忽略")
    elif refine:
        sign = 1.0 if corr_nb_signed >= 0 else -1.0
        sign_source = "narrowband"
    else:
        sign = 1.0 if corr_raw >= 0 else -1.0
        sign_source = "fullband"
    corr_full = abs(corr_raw)
    corr_nb = abs(corr_nb_signed)

    # 幅值自洽：视觉|max| vs 传感器满幅×k
    amp_vis = float(np.max(np.abs(acc_vis[ov])))
    amp_sens = float(np.max(np.abs(sign * acc_al_mps2[ov])))
    amp_ratio = amp_vis / amp_sens if amp_sens > 1e-12 else float("nan")

    if verbose:
        print(f"  [质量] sign={sign:+.0f} 加速度级 Corr={corr_full:.4f} "
              f"窄带 Corr={corr_nb:.4f}")
        print(f"  [幅值] 视觉|max|={amp_vis:.3f} m/s² vs 传感器×k|max|={amp_sens:.3f} m/s² "
              f"(比值 {amp_ratio:.3f})")
        if corr_full < 0.8:
            print("  [警告] 加速度级相关 < 0.8，shift 可信度存疑，请检查对齐图！")

    # ---- 8. 输出 ----
    metrics = {
        "name": name,
        "video": str(video),
        "calib": str(calib),
        "accel_csv": str(accel),
        "created": datetime.now().isoformat(timespec="seconds"),
        "n_frames": int(n),
        "start_frame": int(start_frame),
        "fps": float(fps),
        "target_id": int(target_id),
        # 管线诊断：模型、守卫统计、分类统计
        "branch": est["model"],
        "tracker_selected": "NCC",
        "model": est["model"],
        "reliable": bool(est["reliable"]),
        "failure": est.get("failure", ""),
        "triggers": est["triggers"],
        "guard": est["guard"],
        "class_a": est["class_a"],
        "follows_marker": est["follows_marker"],
        "mm_per_px": float(mm_per_px),
        "n_points": int(n_cand),
        "n_ncc_tracked": int(n_tracked),
        "n_background": int(len(est["background_idx"])),
        "n_inliers": int(est["inlier_mask"].sum()),
        "h_dx_std_px": float(cam_px[:, 0].std()),
        "h_dy_std_px": float(cam_px[:, 1].std()),
        "pipeline_params": params,
        "dy_p2p_raw_mm": float(np.ptp(dy_raw)),
        "dy_p2p_corr_mm": float(np.ptp(dy_corr)),
        "t_peak_vis_s": None if assume_aligned else float(t_vid[imax_v]),
        "t_peak_csv_s": None if assume_aligned else float(t_csv[imax_c]),
        "refine": bool(refine),
        "shift_peak_s": float(shift_peak_s),
        "corr_nb_at_peak": None if corr_nb_peak is None else float(corr_nb_peak),
        "sign_source": sign_source,
        "assume_aligned": bool(assume_aligned),
        "vib_axis": int(vib_axis),
        "shift_s": shift_s,
        "sign": float(sign),
        "corr_full": corr_full,
        "corr_narrowband": corr_nb,
        "amp_vis_max_mps2": amp_vis,
        "amp_sensor_max_mps2": amp_sens,
        "amp_ratio": float(amp_ratio),
        "adopted_k_m_s2_per_mV": ADOPTED_K_M_S2_PER_MV,
        "lp_hz": float(lp_hz),
        "band_hz": [BAND_LO, BAND_HI],
        "usage": "下游实验固定使用 shift_s 与 sign（t_sensor = t_video + shift_s），禁止各自搜索对齐",
    }
    # assume_aligned 模式不覆盖权威 shift_params.json（align_theta 产物），诊断另存
    params_name = "shift_estimator_diag.json" if assume_aligned else "shift_params.json"
    with open(out_dir / params_name, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    np.savez(out_dir / "dy_series.npz", t_vid=t_vid, dy_raw=dy_raw, dy_corr=dy_corr,
             h_dx=cam_px[:, 0], h_dy=cam_px[:, 1])
    # 点分类结果：候选位置、背景标记、最终内点
    np.savez(out_dir / "points.npz", pts0=pts0, is_background=est["is_background"],
             background_idx=est["background_idx"], inlier_mask=est["inlier_mask"])

    # 三联图：校正效果 / 对齐 / 窄带
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    axes[0].plot(t_vid, dy_raw, color="#E67E22", lw=0.8, label="dy raw (camera+struct)")
    axes[0].plot(t_vid, dy_corr, color="#2E86AB", lw=0.9, label="dy corrected (struct)")
    axes[0].set_ylabel("dy (mm)"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[0].set_title(f"shift 估计（{name}）模型={est['model']} 跟踪=NCC "
                      f"| shift={shift_s:.3f}s sign={sign:+.0f} Corr={corr_full:.4f}")
    axes[1].plot(t_vid, acc_vis, color="#7D3C98", lw=0.9, label="visual accel (dy'')")
    axes[1].plot(t_vid, sign * acc_al_mps2, color="#E74C3C", lw=0.8, alpha=0.85,
                 label="sensor accel ×k (aligned)")
    if imax_v is not None:
        axes[1].axvline(t_vid[imax_v], color="k", ls="--", lw=0.7, alpha=0.5)
    axes[1].set_ylabel("accel (m/s²)"); axes[1].legend(); axes[1].grid(alpha=0.3)
    axes[2].plot(t_vid, acc_vis_bp, color="#7D3C98", lw=0.9, label="visual (2-3Hz)")
    axes[2].plot(t_vid, acc_al_bp, color="#E74C3C", lw=0.8, alpha=0.85, label="sensor (2-3Hz)")
    axes[2].set_xlabel("Video time (s)"); axes[2].set_ylabel("accel (m/s²)")
    axes[2].legend(); axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_shift_estimate.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(
        description="传感器时间轴 shift 估计（完整管线校正 → 最大点对齐，可复用工具）"
    )
    ap.add_argument("--name", required=True, help="数据名，如 135mm_motion")
    ap.add_argument("--video", required=True, type=Path, help="含真实相机振动的视频路径")
    ap.add_argument("--calib", required=True, type=Path, help="相机标定 JSON（out/calib/）")
    ap.add_argument("--accel", required=True, type=Path, help="传感器 CSV（200Hz, mV）")
    ap.add_argument("--out", type=Path, default=None,
                    help="输出目录（默认 out/<name>/shift_estimate）")
    ap.add_argument("--frames", type=int, default=1800, help="读取帧数（默认 1800）")
    ap.add_argument("--start", type=int, default=0, help="起始帧（默认 0）")
    ap.add_argument("--target-id", type=int, default=TARGET_ID,
                    help="ArUco 标靶 id（默认取 core.aruco.TARGET_ID）")
    ap.add_argument("--refine", action="store_true",
                    help="峰值配对后 ±1.5s 内按窄带相关最大化精调 shift（默认关闭）")
    ap.add_argument("--assume-aligned", action="store_true",
                    help="跳过自身对齐：读取 out_dir 下 align_theta 的 shift_params.json "
                         "（θ+切片起点，自动加 --start 窗口补偿），诊断另存 shift_estimator_diag.json")
    ap.add_argument("--clahe", action=argparse.BooleanOptionalAction, default=True,
                    help="输入帧 CLAHE 对比度预处理（论文配置默认开启；--no-clahe 关闭）")
    ap.add_argument("--vib-axis", type=int, default=0,
                    help="振动轴索引（x 轴为 0）")
    args = ap.parse_args()

    out_dir = args.out or (PROJECT_ROOT / "out" / args.name / "shift_estimate")
    t0 = time.time()
    metrics = estimate_shift(
        video=args.video, calib=args.calib, accel=args.accel,
        out_dir=out_dir, name=args.name, n_frames=args.frames, start_frame=args.start,
        target_id=args.target_id, refine=args.refine,
        assume_aligned=args.assume_aligned, vib_axis=args.vib_axis, clahe=args.clahe,
    )
    print(f"\n[完成] shift={metrics['shift_s']:.3f}s sign={metrics['sign']:+.0f} "
          f"Corr={metrics['corr_full']:.4f}")
    print(f"[输出] {out_dir}")
    print(f"[耗时] {time.time() - t0:.1f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n[错误] {e}")
        raise
