"""θ 对齐工具 — 相机静止段窄带互相关全局峰定 (θ, sign)，落盘 shift_params.json。

θ 只在相机静止的那次绳拉释放上确定（晃动窗内的最大点检测会被晃动本身触发）。
1. 视频侧信号 = 静止段子窗内 ArUco 标靶中心的像面轨迹；轴选择 --axis auto：
   对比 x/y 两轴带通 std 取大者。
2. 传感器侧信号 = 预处理电压（线性去趋势 + LP10）的 2–3 Hz 窄带。
3. 两级 δ 扫描（δ = t_acc − t_video_raw）：
   a. 慢包络互相关粗定位（包络无周期性，全局峰唯一）；
   b. 窄带 |corr| 峰限制在包络锚 ±0.3 s 内，定 θ 与符号（sign = −sign(c)）。
4. 自检：带符号窄带相关 ≥0.9；锚点与精定值之差 ≤0.3 s。
5. 互证：包络峰滞后（对齐窗内）≈ 0。

用法（两步；驱动脚本批量调用）:
  # 第一步：raw 上定 θ（不依赖切片）
  python scripts/align_theta.py --name 135mm_motion --raw <raw.MOV>       --accel res/acc/processed/135_prep.csv       --static-window "91 168" --acc-lead -96       --cache out/135mm_motion/shift_estimate/center_cache.npz
  # 第二步（切片按 θ 修正后）：补写下游 shift_params.json
  python scripts/align_theta.py --name 135mm_motion ...同上...       --cache <同上> --motion-content-start 158.49

输出 out/<name>/shift_estimate/：
  theta_params.json   θ_raw / sign / 质量指标（与切片无关）
  shift_params.json   shift_s = θ_raw + motion 切片内容起点
  fig_theta.png       诊断图 / center_cache.npz 中心轨迹缓存 / theta_debug.npz
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import signal as sp_signal  # noqa: E402

from utils.plot import _ensure_font  # noqa: E402
from utils.sensor_calibrate import preprocess_acc_mv  # noqa: E402

_ensure_font()

TARGET_ID = 2  # 实物标靶（与 core.aruco.TARGET_ID 一致）
BAND_LO, BAND_HI = 2.0, 3.0  # 结构窄带（2.5Hz 阻尼自由衰减）
SUBPIX = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def stream_marker_center(video: Path, f0: int, n_frames: int, target_id: int = TARGET_ID):
    """流式检测标靶中心 (cx, cy)（像素），返回 (cx, cy, 命中帧号)。未命中帧不产生样本。"""
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    cxs, cys, idxs = [], [], []
    for i in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None and target_id in ids.flatten():
            j = int(np.where(ids.flatten() == target_id)[0][0])
            ref = cv2.cornerSubPix(
                gray, corners[j].reshape(-1, 1, 2).astype(np.float32), (5, 5), (-1, -1), SUBPIX)
            cxs.append(float(ref.reshape(4, 2)[:, 0].mean()))
            cys.append(float(ref.reshape(4, 2)[:, 1].mean()))
            idxs.append(i)
        if (i + 1) % 2000 == 0:
            print(f"    [ArUco] {i + 1}/{n_frames} 帧, 命中 {len(idxs)}")
    cap.release()
    if len(idxs) < 100:
        raise RuntimeError(f"标靶 id={target_id} 命中过少 ({len(idxs)} 帧)，无法对齐")
    return np.array(cxs), np.array(cys), np.array(idxs, dtype=int)


def bandpass(x, fs, lo=BAND_LO, hi=BAND_HI):
    sos = sp_signal.butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sp_signal.sosfiltfilt(sos, x)


def smooth_env(x_bp, fs):
    env = np.abs(sp_signal.hilbert(x_bp))
    sos = sp_signal.butter(4, 1.5, btype="lowpass", fs=fs, output="sos")
    return sp_signal.sosfiltfilt(sos, env)


def main() -> None:
    ap = argparse.ArgumentParser(description="θ 对齐（静止段窄带互相关全局峰）")
    ap.add_argument("--name", required=True, help="motion 段名，如 135mm_motion")
    ap.add_argument("--raw", required=True, type=Path, help="整条原始录像")
    ap.add_argument("--accel", required=True, type=Path, help="预处理电压 CSV (t_s, acc_mV_prep)")
    ap.add_argument("--static-window", required=True,
                    help="笔记静止窗 起 末（raw 秒）；θ 子窗取 [起-pad, min(起+55, 末-2)]")
    ap.add_argument("--acc-lead", type=float, required=True,
                    help="ShowTime 先验 lead（正=DAQ 早于开拍）；扫描窗 lead±25s")
    ap.add_argument("--motion-content-start", type=float, default=None,
                    help="motion 切片内容起点 raw 秒（给定则补写 shift_params.json；两步流程的第二步）")
    ap.add_argument("--fps", type=float, default=119.88)
    ap.add_argument("--scan-half", type=float, default=25.0, help="δ 扫描半宽 (s)")
    ap.add_argument("--pad-before", type=float, default=7.0,
                    help="静止窗起点向前扩 (s)：覆盖拉绳瞬态与预拉平静段")
    ap.add_argument("--axis", choices=["auto", "x", "y"], default="auto",
                    help="振动轴（auto=两轴带通 std 取大者；横屏拍摄时通常为 x）")
    ap.add_argument("--cache", type=Path, default=None,
                    help="标靶中心轨迹缓存 npz（存在则复用，否则检测后写入）")
    ap.add_argument("--out", type=Path, default=None,
                    help="输出目录（默认 out/<name>/shift_estimate）")
    args = ap.parse_args()

    w0, w1 = (float(x) for x in args.static_window.replace(",", " ").split())
    sub0, sub1 = w0 - args.pad_before, min(w0 + 55.0, w1 - 2.0)
    out_dir = args.out or (PROJECT_ROOT / "out" / args.name / "shift_estimate")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    finalize_only = args.motion_content_start is not None

    # ---- 1. 视频侧：静止段子窗标靶中心轨迹（缓存复用避免二次流式检测） ----
    f0 = int(round(sub0 * args.fps))
    n = int(round((sub1 - sub0) * args.fps))
    if args.cache and args.cache.exists():
        d = np.load(str(args.cache))
        cx, cy, idxs, t_raw = d["cx"], d["cy"], d["idxs"], d["t_raw"]
        print(f"[视频] 复用缓存 {args.cache.name}（n={len(cx)}）")
    else:
        print(f"[视频] {args.raw.name} 帧 {f0}..{f0 + n}（raw {sub0:.1f}-{sub1:.1f}s 子窗）")
        cx, cy, idxs = stream_marker_center(args.raw, f0, n)
        t_raw = sub0 + idxs / args.fps
        print(f"[视频] 命中 {len(cx)}/{n} 帧")
        if args.cache:
            np.savez(str(args.cache), cx=cx, cy=cy, idxs=idxs, t_raw=t_raw)
            print(f"[缓存] {args.cache}")

    # ---- 2. 传感器侧：预处理电压 → 窄带 ----
    acc = np.loadtxt(args.accel, delimiter=",", skiprows=1)
    t_acc, mv = acc[:, 0], acc[:, 1]
    fs_acc = 1.0 / np.mean(np.diff(t_acc))
    mv_prep = preprocess_acc_mv(mv, fs_acc)
    a_bp = bandpass(mv_prep, fs_acc)
    if not finalize_only:
        print(f"[传感器] {len(t_acc)} 点 @ {fs_acc:.0f}Hz, 窄带完成")

    # 轴选择（finalize 步直接沿用缓存里已记录的轴，无需重选）
    theta_json = out_dir / "theta_params.json"
    if finalize_only and theta_json.exists():
        prev = json.loads(theta_json.read_text(encoding="utf-8"))
        axis, dx_bp, dy_bp = prev["axis"], None, None
    else:
        cx_bp, cy_bp = bandpass(cx - cx[0], args.fps), bandpass(cy - cy[0], args.fps)
        sx, sy = float(np.std(cx_bp)), float(np.std(cy_bp))
        axis = args.axis if args.axis != "auto" else ("x" if sx >= sy else "y")
        dx_bp, dy_bp = cx_bp, cy_bp
        print(f"[轴选择] 带通 std: x={sx:.3f}px y={sy:.3f}px → 用 {axis} 轴")

    # finalize 步：θ 已定，只补 shift_params.json
    if finalize_only:
        prev = json.loads(theta_json.read_text(encoding="utf-8"))
        shift_s = float(prev["theta_raw_s"]) + args.motion_content_start
        out = dict(prev)
        out.update({
            "shift_s": round(shift_s, 4),
            "motion_content_start_s": args.motion_content_start,
            "usage": "下游固定使用 shift_s 与 sign（t_sensor = t_video_slice + shift_s），禁止各自搜索对齐",
        })
        with open(out_dir / "shift_params.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"[完成] {args.name}: shift_s={shift_s:.4f}s（θ {prev['theta_raw_s']:.4f} + "
              f"切片起点 {args.motion_content_start:.3f}）→ {out_dir / 'shift_params.json'}")
        return

    # ---- 3. 两级 δ 扫描 ----
    sig_bp = dx_bp if axis == "x" else dy_bp
    env_v = smooth_env(sig_bp, args.fps)
    env_a = smooth_env(a_bp, fs_acc)
    deltas = np.arange(args.acc_lead - args.scan_half, args.acc_lead + args.scan_half, 1.0 / args.fps)
    c_env = np.zeros(len(deltas))
    for k, d in enumerate(deltas):
        ea = np.interp(t_raw + d, t_acc, env_a)
        if np.std(ea) < 1e-12:
            c_env[k] = 0.0
            continue
        c_env[k] = float(np.corrcoef(env_v, ea)[0, 1])
    i_env = int(np.argmax(np.abs(c_env)))
    theta_env = float(deltas[i_env])

    fine = np.abs(deltas - theta_env) <= 0.3
    cvals = np.zeros(len(deltas))
    for k, d in enumerate(deltas):
        a_shift = np.interp(t_raw + d, t_acc, a_bp)
        if np.std(a_shift) < 1e-12:
            cvals[k] = 0.0
            continue
        cvals[k] = float(np.corrcoef(sig_bp, a_shift)[0, 1])
    c_fine = np.where(fine, np.abs(cvals), 0.0)
    i_star = int(np.argmax(c_fine))
    theta = float(deltas[i_star])
    c_star = float(cvals[i_star])
    sign = -1.0 if c_star > 0 else 1.0  # 约定 ref_disp = −sign×a
    anchor_gap = abs(theta - theta_env)

    # ---- 4. 自检：带符号窄带相关 ----
    a_al = np.interp(t_raw + theta, t_acc, a_bp)
    corr_signed = float(np.corrcoef(sig_bp, -sign * a_al)[0, 1])

    # ---- 5. 互证：包络峰滞后（限对齐窗内）+ 预拉静置诊断 ----
    ea_win = np.interp(t_raw + theta, t_acc, env_a)
    lag_env = float(t_raw[int(np.argmax(env_v))] - t_raw[int(np.argmax(ea_win))])
    pull_est = float(t_raw[int(np.argmax(ea_win))])
    pre = t_raw <= pull_est - 1.0
    if pre.sum() > 30:
        pre_std = float(np.std((cx - cx[0] if axis == "x" else cy - cy[0])[pre]))
        pre_drift = float(np.ptp(np.convolve((cx if axis == "x" else cy)[pre],
                                             np.ones(60) / 60, mode="valid")))
        still_ok = pre_std < 1.0 and pre_drift < 5.0
        print(f"[静置诊断] 拉绳前 {t_raw[pre][-1] - t_raw[pre][0]:.1f}s: std={pre_std:.3f}px "
              f"慢漂={pre_drift:.2f}px → {'平静' if still_ok else '!! 有运动'}")
    else:
        pre_std = pre_drift = float("nan")
        still_ok = False
        print("[静置诊断] 预拉段样本不足")

    # ---- 6. 输出 ----
    metrics = {
        "name": args.name,
        "video": str(args.raw),
        "accel_csv": str(args.accel),
        "created": datetime.now().isoformat(timespec="seconds"),
        "method": "static-anchor 两级互相关（包络粗定位 + 窄带精定）",
        "fps": float(args.fps),
        "target_id": int(TARGET_ID),
        "video_side": f"ArUco 标靶中心 {axis} 像素（无需标定）",
        "axis": axis,
        "axis_bp_std_px": {"x": round(float(np.std(dx_bp)), 4), "y": round(float(np.std(dy_bp)), 4)},
        "static_window_note_s": [w0, w1],
        "theta_subwindow_raw_s": [round(sub0, 3), round(sub1, 3)],
        "n_video_samples": int(len(sig_bp)),
        "acc_lead_prior_s": float(args.acc_lead),
        "theta_env_s": round(theta_env, 4),
        "theta_raw_s": round(theta, 4),
        "anchor_gap_s": round(anchor_gap, 4),
        "sign": float(sign),
        "corr_nb_signed": corr_signed,
        "corr_full": abs(corr_signed),
        "corr_at_peak_raw": c_star,
        "env_peak_lag_s": round(lag_env, 3),
        "pull_est_raw_s": round(pull_est, 3),
        "pre_pull_stillness": {"std_px": round(pre_std, 3), "drift_px": round(pre_drift, 2),
                               "ok": bool(still_ok)},
        "band_hz": [BAND_LO, BAND_HI],
        "self_check_pass": bool(corr_signed >= 0.9 and anchor_gap <= 0.3),
    }
    with open(theta_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    np.savez(out_dir / "theta_debug.npz", t_raw=t_raw, cx=cx, cy=cy,
             deltas=deltas, cvals=cvals, c_env=c_env, a_al=a_al, t_acc_aligned=t_raw + theta)

    # 诊断图
    fig, axes = plt.subplots(4, 1, figsize=(13, 11))
    axes[0].plot(t_raw, sig_bp, lw=0.5, color="#2E86AB", label=f"video d{axis}_bp (px)")
    ax2 = axes[0].twiny()
    ax2.plot(t_raw + theta, -sign * a_al, lw=0.6, color="#E74C3C", alpha=0.75, label="−sign×acc_bp (mV)")
    axes[0].set_xlabel("raw video time (s)")
    ax2.set_xlabel("sensor time (s)")
    axes[0].set_title(f"{args.name}: θ_env={theta_env:.3f}s θ={theta:.3f}s sign={sign:+.0f} "
                      f"corr={corr_signed:.4f} axis={axis}")
    lines = axes[0].get_lines() + ax2.get_lines()
    axes[0].legend(lines, [l.get_label() for l in lines], fontsize=8)
    axes[1].plot(deltas, c_env, lw=0.8, color="#8E44AD")
    axes[1].axvline(theta_env, color="r", ls="--", lw=1, label=f"包络锚 {theta_env:.3f}s")
    axes[1].set_xlabel("δ = t_acc − t_raw (s)")
    axes[1].set_ylabel("corr(包络)")
    axes[1].legend(fontsize=8)
    axes[2].plot(deltas, cvals, lw=0.6, color="#555", label="窄带 corr（全长扫描，示波瓣周期性）")
    axes[2].plot(deltas[fine], cvals[fine], lw=1.2, color="#2E86AB", label="锚定窗内")
    axes[2].axvline(theta, color="r", ls="--", lw=1, label=f"θ*={theta:.3f}s")
    axes[2].set_xlabel("δ = t_acc − t_raw (s)")
    axes[2].set_ylabel("corr(sig_bp, acc_bp)")
    axes[2].legend(fontsize=8)
    axes[3].plot(t_raw, env_v / env_v.max(), lw=0.7, color="#2E86AB", label="video 包络")
    axes[3].plot(t_acc - theta, env_a / env_a.max(), lw=0.7, color="#E74C3C", alpha=0.75,
                 label="acc 包络(对齐)")
    axes[3].set_xlabel("raw video time (s)")
    axes[3].legend(fontsize=8)
    axes[3].set_title(f"包络互证: 峰滞后 {lag_env:+.3f}s")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_theta.png", dpi=150)
    plt.close(fig)

    print(f"\n[结果] {args.name}: θ_env={theta_env:.3f}s θ_raw={theta:.3f}s sign={sign:+.0f} axis={axis}")
    print(f"  带符号窄带相关 {corr_signed:.4f}（自检 {'通过' if corr_signed >= 0.9 else '!! 未过 0.9'}）"
          f" | 锚-精定差 {anchor_gap:.3f}s | 包络峰滞后 {lag_env:+.3f}s")
    print(f"[输出] {theta_json}（耗时 {time.time() - t0:.0f}s）")
    if corr_signed < 0.9:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
