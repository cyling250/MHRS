"""加速度传感器灵敏度标定 — 视频 ArUco 位移二次微分 vs 传感器电压交叉回归。

用途:
  在 static 全视频上用 ArUco 标靶位移（图像 y 轴）二次微分得到视觉加速度 (m/s²)，与加速度计输出电压 (mV) 对齐后线性回归，标定传感器灵敏度
  k (m/s²)/mV（≈4795 mV/g）。
  支持多焦距交叉验证（135/50/24mm static），输出 JSON + 校准图 + dy 缓存。

用法:
  python src/utils/sensor_calibrate.py --name 50mm_static \
      --video res/cut/50mm_static.mov \
      --calib out/calib/50mm_calib.json \
      --accel res/acc/50mm_static_Fmax.csv \
      --out out/acc_calib/50mm_static_calib

依赖: opencv-python, numpy, scipy, matplotlib
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import scipy.signal as sp_signal

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# 标靶几何与 id 单一来源：黑色方块 66.7 mm（白边 100.0 mm），id=2
from core.aruco import MARKER_SIZE_MM, TARGET_ID  # noqa: E402

ACCEL_LP_HZ = 10.0  # 位移→加速度前/传感器共同低通截止频率
REG_BAND_LO, REG_BAND_HI = 2.0, 3.0  # 在位 k 回归频带（结构窄带）
G = 9.80665

# 采用的传感器灵敏度（在位标定为采纳链）：
# 东华 IEPE 传感器（mV 输出无工程单位）——24/50/70/135/200 mm
# 五焦距 static 窄带（2–3 Hz）回归 k 的算术均值
# （0.002202/0.002009/0.001992/0.002024/0.001998，极差 10.3%；除 24mm 外四段极差 1.6%）。
# 6 m/8 m 交叉核对 0.001550/0.001684（R² 0.91/0.98）。
# k 仅用于幅值换算（mV → m/s²），相关性指标与 k 无关。明细见 out/acc_calib/adopted_k.json。
ADOPTED_K_M_S2_PER_MV = 0.002045
ADOPTED_SENSITIVITY_MV_PER_G = G / ADOPTED_K_M_S2_PER_MV  # ≈ 5077 mV/g


# ---------------------------------------------------------------------------
# 数据读取
# ---------------------------------------------------------------------------
def load_calibration(calib_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """加载相机标定 JSON → (K, dist)。"""
    with open(calib_path, encoding="utf-8") as f:
        calib = json.load(f)
    K = np.array(calib["camera_matrix"], dtype=np.float64)
    dist = np.array(calib["dist_coeffs"], dtype=np.float64)
    print(f"  [标定] K 加载完成 (fx={K[0, 0]:.1f})")
    return K, dist


def load_accelerometer(accel_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """加载加速度传感器 CSV → (t[s], 电压[mV])。兼容日期时间/秒两种格式。"""
    def _parse_time(s: str):
        try:
            return float(s)
        except ValueError:
            pass
        for fmt in (
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M:%S.%f",
            "%Y/%m/%d %H:%M:%S",
        ):
            try:
                return datetime.strptime(s.strip(), fmt)
            except ValueError:
                continue
        return None

    raw = []
    for line in accel_path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("采样") or line.startswith("time") or line.startswith("测点"):
            continue
        parts = line.split(",")
        if len(parts) >= 2:
            t0 = _parse_time(parts[0])
            if t0 is None:
                continue
            try:
                raw.append((t0, float(parts[1])))
            except ValueError:
                pass
    if not raw:
        raise ValueError(f"加速度 CSV 无有效数据行: {accel_path}")

    t_obj = [r[0] for r in raw]
    acc = np.array([r[1] for r in raw], dtype=np.float64)
    if isinstance(t_obj[0], datetime):
        t_ref = t_obj[0]
        t = np.array([(dt - t_ref).total_seconds() for dt in t_obj], dtype=np.float64)
    else:
        t = np.array(t_obj, dtype=np.float64)
    fs = 1.0 / np.mean(np.diff(t))
    print(f"  [传感器] {len(t)} 点, 时长 {t[-1] - t[0]:.2f}s, 采样率 {fs:.1f}Hz, "
          f"范围 [{acc.min():.2f}, {acc.max():.2f}] mV")
    return t, acc


def preprocess_acc_mv(mv: np.ndarray, fs: float, lp_hz: float = ACCEL_LP_HZ) -> np.ndarray:
    """加速度电压预处理：线性去趋势 + 零相位 Butterworth 低通。

    低通在原生网格上做，再插值到视频轴；所有下游统一使用本实现。
    """
    det = sp_signal.detrend(mv, type="linear")
    sos = sp_signal.butter(4, lp_hz, btype="lowpass", fs=fs, output="sos")
    return sp_signal.sosfiltfilt(sos, det)


# ---------------------------------------------------------------------------
# ArUco 流式检测（全视频内存友好）
# ---------------------------------------------------------------------------
def detect_aruco_streaming(
    video_path: Path,
    K: np.ndarray,
    dist: np.ndarray,
    marker_size_mm: float = MARKER_SIZE_MM,
    target_id: int = TARGET_ID,
    max_frames: int | None = None,
) -> tuple[np.ndarray, float]:
    """流式检测标靶逐帧 tvec，返回 (tvecs (N,3) mm, fps)。未命中帧线性插值。"""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        n_total = min(n_total, max_frames)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    half = marker_size_mm / 2.0
    obj_points = np.array(
        [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]],
        dtype=np.float32,
    )
    subpix_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    rows: list[tuple[int, np.ndarray]] = []
    for i in range(n_total):
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners_list, ids, _ = detector.detectMarkers(gray)
        if ids is not None and target_id in ids.flatten():
            j = int(np.where(ids.flatten() == target_id)[0][0])
            corners_refined = cv2.cornerSubPix(
                gray,
                corners_list[j].reshape(-1, 1, 2).astype(np.float32),
                (5, 5),
                (-1, -1),
                subpix_criteria,
            )
            ok, _, tvec = cv2.solvePnP(
                obj_points,
                corners_refined.reshape(4, 2),
                K,
                dist,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            if ok:
                rows.append((i, tvec.flatten().copy()))
        if (i + 1) % 2000 == 0:
            print(f"  [ArUco] 进度 {i + 1}/{n_total} ({100 * (i + 1) / n_total:.0f}%), 命中 {len(rows)}")
    cap.release()

    if not rows:
        raise RuntimeError(f"未检测到标靶 id={target_id}: {video_path}")

    idxs = np.array([r[0] for r in rows], dtype=int)
    tvecs_raw = np.array([r[1] for r in rows])
    tvecs = np.zeros((n_total, 3), dtype=np.float64)
    for axis in range(3):
        tvecs[:, axis] = np.interp(np.arange(n_total), idxs, tvecs_raw[:, axis])
    print(f"  [ArUco] 完成: 命中 {len(rows)}/{n_total} 帧 ({100 * len(rows) / n_total:.1f}%), fps={fps:.2f}")
    return tvecs, fps


# ---------------------------------------------------------------------------
# 信号处理
# ---------------------------------------------------------------------------
def displacement_to_accel(disp_mm: np.ndarray, fs: float, fc_lp: float) -> np.ndarray:
    """位移(mm) → 加速度(mm/s²)：去均值 → 零相位低通 → 二阶中心差分。

    注意：np.gradient 的 spacing 参数须为采样间隔 1/fs（传 fs 会把二阶导缩小 fs² 倍）。
    """
    x = disp_mm - disp_mm.mean()
    sos = sp_signal.butter(4, fc_lp, btype="lowpass", fs=fs, output="sos")
    xf = sp_signal.sosfiltfilt(sos, x)
    dt = 1.0 / fs
    return np.gradient(np.gradient(xf, dt), dt)


def _linreg(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """y = k*x + b 最小二乘，返回 (k, b, corr, r2)。"""
    k, b = np.polyfit(x, y, 1)
    y_hat = k * x + b
    corr = float(np.corrcoef(x, y)[0, 1])
    r2 = 1.0 - float(np.sum((y - y_hat) ** 2) / np.sum((y - y.mean()) ** 2))
    return float(k), float(b), corr, r2


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run_calib(
    name: str,
    video: Path,
    calib: Path,
    accel: Path,
    out_dir: Path,
    max_frames: int | None = None,
    align_window: tuple[float, float] | None = None,
    dy_cache: Path | None = None,
    assume_aligned: bool = False,
    axis: str = "auto",
) -> Path:
    """执行一次灵敏度标定，返回输出 JSON 路径。

    Parameters
    ----------
    align_window : (w0, w1) | None
        对齐与回归窗口（秒）。限制在激励段内可排除视频后段异常运动
        （如 50mm_static 后段 120-180s 三脚架被碰）。
    dy_cache : Path | None
        复用已有 dy 缓存 npz（t, dy_mm, fps 键），跳过流式 ArUco 检测。
    assume_aligned : bool
        调用方已把传感器时间轴按权威 θ 预移到切片坐标（t=0=切片首帧）时置 True，
        跳过最大点对齐（shift=0）。
    axis : "auto" | "x" | "y"
        振动轴。auto 按 x/y 位移 std 取大者；遮挡或探测异常可能带偏 auto，
        建议显式传入对齐阶段确定的轴。
    回归频带：在结构窄带 (REG_BAND_LO, REG_BAND_HI) 内回归；k 是纯尺度因子，
    窄带回归无偏且正是 −a/ω₀² 参考链的工作频段。
    """
    print(f"\n===== 传感器标定: {name} =====")
    K, dist = load_calibration(calib)

    # 1. 获取位移（振动轴, mm, 0 时刻归零；振动在图像 x 轴）
    if dy_cache is not None and dy_cache.exists():
        cached = np.load(str(dy_cache))
        t_vis = cached["t"]
        disp_mm = cached["disp_mm"]
        fps = float(cached["fps"]) if "fps" in cached else 1.0 / float(np.median(np.diff(t_vis)))
        axis = str(cached["axis"]) if "axis" in cached else "?"
        n = len(disp_mm)
        print(f"  [ArUco] 复用缓存 {dy_cache} (n={n}, fps={fps:.2f}, axis={axis})")
    else:
        tvecs, fps = detect_aruco_streaming(video, K, dist, max_frames=max_frames)
        disp_x = tvecs[:, 0] - tvecs[0, 0]
        disp_y = tvecs[:, 1] - tvecs[0, 1]
        axis = ("x" if disp_x.std() >= disp_y.std() else "y") if axis == "auto" else axis
        disp_mm = disp_x if axis == "x" else disp_y
        n = len(disp_mm)
        t_vis = np.arange(n) / fps
        # 缓存位移
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / f"fullvideo_{name}_dy.npz", t=t_vis, disp_mm=disp_mm, fps=fps,
                 axis=axis)
        with open(out_dir / f"fullvideo_{name}_dy.csv", "w", encoding="utf-8") as f:
            f.write("t_s,disp_mm\n")
            for tt, dd in zip(t_vis, disp_mm):
                f.write(f"{tt:.6f},{dd:.6f}\n")
        print(f"  [缓存] {out_dir / f'fullvideo_{name}_dy.npz'}")
        print(f"  [轴选择] 位移 std: x={disp_x.std():.3f} y={disp_y.std():.3f} mm → 用 {axis} 轴")
    p2p_mm = np.ptp(disp_mm)
    print(f"  [位移] axis={axis} P2P={p2p_mm:.2f}mm, 时长 {t_vis[-1]:.1f}s")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 3. 视觉加速度 (m/s²)
    a_vis = displacement_to_accel(disp_mm, fps, ACCEL_LP_HZ) / 1000.0

    # 4. 传感器：线性去趋势 + 同频带低通（preprocess_acc_mv 统一协议）
    t_csv, acc_csv = load_accelerometer(accel)
    fs_csv = 1.0 / np.mean(np.diff(t_csv))
    acc_csv_f = preprocess_acc_mv(acc_csv, fs_csv)

    # 5. 对齐：assume_aligned=True 时 shift=0（调用方已按权威 θ 预移轴）；
    #    否则最大值点对齐 shift = t_csv[|max|] - t_vis[|max|]（align_window 限制搜索窗口）
    align_mask = np.ones(n, dtype=bool)
    if align_window is not None:
        w0, w1 = align_window
        align_mask = (t_vis >= w0) & (t_vis <= w1)
        print(f"  [对齐] 搜索窗口 {w0:.1f}-{w1:.1f}s（排除异常段）")
    if assume_aligned:
        shift_s = 0.0
        acc_peak_vis_s = acc_peak_csv_s = None
        print("  [对齐] assume_aligned：传感器已按 θ 预移轴，shift=0")
    else:
        a_vis_win = a_vis[align_mask]
        t_vis_win = t_vis[align_mask]
        imax_v = int(np.argmax(np.abs(a_vis_win)))
        imax_c = int(np.argmax(np.abs(acc_csv_f)))
        shift_s = float(t_csv[imax_c] - t_vis_win[imax_v])
        acc_peak_vis_s = float(t_vis_win[imax_v])
        acc_peak_csv_s = float(t_csv[imax_c])
        print(f"  [对齐] 视觉|max| {acc_peak_vis_s:.3f}s ↔ 传感器|max| {acc_peak_csv_s:.3f}s "
              f"→ shift={shift_s:.3f}s")

    # 6. 重叠窗口 + 传感器插值到视觉时间轴（回归受 align_window 限制）
    t_vis_sens = t_vis + shift_s
    win_hi = min(t_vis[-1], t_csv[-1] - shift_s)
    if win_hi <= 0:
        raise RuntimeError("传感器与视频无时间重叠，无法标定")
    sel = t_vis_sens <= t_csv[-1]
    if align_window is not None:
        sel &= align_mask
        win_hi = min(win_hi, align_window[1])
    V = np.interp(t_vis_sens[sel], t_csv, acc_csv_f)
    y = a_vis[sel]
    print(f"  [窗口] 回归段 0-{win_hi:.2f}s, {int(sel.sum())} 个视觉样本")

    # 7. 线性回归（结构窄带内；两种符号取 R² 高者）
    #    宽带回归在小位移机位被检测噪声 ×ω² 淹没（24mm 实测宽带 |corr| 封顶 0.76），
    #    窄带回归与 −a/ω₀² 参考链工作频段一致，k 为纯尺度因子、无偏。
    sos_rb = sp_signal.butter(4, [REG_BAND_LO, REG_BAND_HI], btype="bandpass", fs=fps, output="sos")
    y_rb = sp_signal.sosfiltfilt(sos_rb, y)
    V_rb = sp_signal.sosfiltfilt(sos_rb, V)  # V 已插值到视觉轴，滤波器按 fps 设计
    best = None
    for sign in (1.0, -1.0):
        k, b, corr, r2 = _linreg(V_rb, sign * y_rb)
        if best is None or r2 > best[0]:
            best = (r2, k, b, corr, sign)
    r2, k, b, corr, sign = best
    print(f"  [回归] 窄带 {REG_BAND_LO}-{REG_BAND_HI}Hz sign={sign:+.0f} k={sign * k:.6f} "
          f"(m/s²)/mV offset={b:.5f} m/s² Corr={corr:.4f} R²={r2:.4f}")

    # 8. 自洽验证：回归窗口内 传感器满幅×k ≈ 视觉 |max|（窄带口径）
    pred_max = abs(sign * k) * float(np.max(np.abs(V_rb)))
    vis_max_win = float(np.max(np.abs(y_rb)))
    print(f"  [自洽] 窗口内传感器满幅×k = {pred_max:.3f} m/s² vs 视觉|max| = {vis_max_win:.3f} m/s²")

    # 9. 输出 JSON（与 135mm 口径一致）
    k_eff = abs(sign * k)
    out = {
        "name": name,
        "marker_size_mm": MARKER_SIZE_MM,
        "method": "static 全长度视频直接标靶位移 + 窄带回归（assume_aligned 时 shift=0）",
        "axis": axis,
        "assume_aligned": bool(assume_aligned),
        "regression_band_hz": [REG_BAND_LO, REG_BAND_HI],
        "full_video_frames": int(n),
        "full_video_s": float(t_vis[-1]),
        "fps": float(fps),
        "acc_peak_vis_s": acc_peak_vis_s,
        "acc_peak_csv_s": acc_peak_csv_s,
        "shift_s": shift_s,
        "sign": float(sign),
        "calib_window_s": [round(align_window[0], 3) if align_window else 0.0, round(win_hi, 3)],
        "n_samples": int(sel.sum()),
        "k_m_s2_per_mV": k_eff,
        "sensitivity_mV_per_m_s2": 1.0 / k_eff if k_eff > 0 else float("inf"),
        "sensitivity_mV_per_g": G / k_eff if k_eff > 0 else float("inf"),
        "offset_m_s2": float(b),
        "corr_full": corr,
        "r2_full": r2,
        "dy_p2p_mm": float(p2p_mm),
    }
    out_json = out_dir / "calib_params.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"  [输出] {out_json}")

    # 10. 校准图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(11, 10))
    axes[0].plot(t_vis, disp_mm, lw=0.6)
    axes[0].set_title(f"{name}: ArUco disp {axis} (mm)")
    axes[0].set_xlabel("t (s)")
    axes[1].plot(t_vis, a_vis, lw=0.6, label="vis acc (m/s2)")
    axes[1].plot(t_csv, sign * k * acc_csv_f + b, lw=0.6, alpha=0.8, label="k*V+b (m/s2)")
    if acc_peak_vis_s is not None:
        axes[1].axvline(acc_peak_vis_s, color="r", ls="--", lw=0.8)
    axes[1].legend()
    axes[1].set_title(f"Aligned acc (shift={shift_s:.3f}s, sign={sign:+.0f})")
    axes[1].set_xlabel("t (s)")
    axes[2].scatter(V_rb, y_rb, s=1, alpha=0.3)
    xline = np.array([V_rb.min(), V_rb.max()])
    axes[2].plot(xline, sign * k * xline + b, "r", lw=1)
    axes[2].set_title(f"Regression: R2={r2:.4f}, Corr={corr:.4f}, k={k_eff:.6f} (m/s2)/mV")
    axes[2].set_xlabel("sensor (mV)")
    axes[2].set_ylabel("vis acc (m/s2)")
    fig.tight_layout()
    fig_path = out_dir / "fig_calibration.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"  [图] {fig_path}")
    return out_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="加速度传感器灵敏度标定（视频 ArUco 位移 vs 传感器电压交叉回归）"
    )
    parser.add_argument("--name", required=True, help="数据名，如 50mm_static")
    parser.add_argument("--video", required=True, type=Path, help="static 视频路径")
    parser.add_argument("--calib", required=True, type=Path, help="相机标定 JSON 路径")
    parser.add_argument("--accel", required=True, type=Path, help="传感器 CSV 路径 (200Hz, mV)")
    parser.add_argument("--out", required=True, type=Path, help="输出目录")
    parser.add_argument("--max-frames", type=int, default=None, help="仅检测前 N 帧（调试用）")
    parser.add_argument(
        "--align-window-s",
        default=None,
        help="对齐/回归窗口（秒），如 '0 40'；限制激励段可排除视频后段异常运动",
    )
    parser.add_argument(
        "--dy-cache",
        type=Path,
        default=None,
        help="复用已有 dy 缓存 npz（含 t/dy_mm/fps 键），跳过流式 ArUco 检测",
    )
    parser.add_argument(
        "--assume-aligned",
        action="store_true",
        help="传感器 CSV 已按权威 θ 预移到切片时间轴（t=0=切片首帧），跳过最大点对齐",
    )
    parser.add_argument(
        "--axis",
        choices=["auto", "x", "y"],
        default="auto",
        help="振动轴（auto=x/y 位移 std 取大者；遮挡场景显式指定）",
    )
    args = parser.parse_args()

    align_window = None
    if args.align_window_s:
        w0, w1 = (float(x) for x in args.align_window_s.split())
        align_window = (w0, w1)

    out_json = run_calib(
        name=args.name,
        video=args.video,
        calib=args.calib,
        accel=args.accel,
        out_dir=args.out,
        max_frames=args.max_frames,
        align_window=align_window,
        dy_cache=args.dy_cache,
        assume_aligned=args.assume_aligned,
        axis=args.axis,
    )
    print(f"\n[完成] 标定结果: {out_json}")


if __name__ == "__main__":
    main()
