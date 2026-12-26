"""跨焦距 motion 验证（工作流③）— 完整管线校正后 dy vs 标定传感器全量指标。

对 24/50mm（及可扩展其它焦距）motion 视频做泛化验证：
  1. shift 已由 src/utils/shift_estimator.py 估计（完整管线：自适应掩码 → 双跟踪选优 →
     投票单应 → 反向校正 → 传感器最大点对齐），本脚本直接复用其 dy_series.npz，不重跑管线；
  2. 用 src/utils/sensor_eval.compare_fixed_shift 输出全量 20 项指标（与消融同口径）；
  3. 输出 JSON/CSV/时程三联图（论文可用）。

用法（每个焦距各一次；shift 未估计时先跑 shift_estimator）:
  python scripts/focal_motion_verify.py --name 24mm_motion
  python scripts/focal_motion_verify.py --name 50mm_motion

输出: out/<name>/motion_verify/{verify_metrics.json, timehistory.csv, fig_timehistory.png}
"""

from __future__ import annotations

import argparse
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

from utils.plot import _ensure_font
from utils.sensor_calibrate import ADOPTED_K_M_S2_PER_MV, load_accelerometer, preprocess_acc_mv
from utils.sensor_eval import compare_fixed_shift, load_shift, DIAG_CURVE_KEYS

_ensure_font()


def run_verify(name: str, shift_dir: Path, accel_path: Path, out_dir: Path,
               start_frame: float = 0.0) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. shift 与管线校正 dy（复用 shift 工具产物；--assume-aligned 模式产 dy_series）----
    shift_info = load_shift(shift_dir / "shift_params.json")
    shift_s, sign, fps = float(shift_info["shift_s"]), float(shift_info["sign"]), float(shift_info["fps"])
    dy_npz = shift_dir / "dy_series.npz"
    if not dy_npz.exists():
        raise FileNotFoundError(f"未找到 {dy_npz}，请先运行 shift_estimator")
    d = np.load(str(dy_npz))
    t_vis, dy_corr = d["t_vid"], d["dy_corr"]
    dy_med = sp_signal.medfilt(dy_corr, kernel_size=5)

    # ---- 2. 传感器（统一协议：线性去趋势+LP10）----
    t_csv, acc_mv = load_accelerometer(accel_path)
    fs_csv = 1.0 / np.mean(np.diff(t_csv))
    acc_mv_f = preprocess_acc_mv(acc_mv, fs_csv)

    # ---- 3. 全量指标（与消融同口径；start_frame 为窗口起点的绝对帧号）----
    m = compare_fixed_shift(dy_med, fps, t_csv, acc_mv_f, shift_s, sign,
                            start_frame=start_frame)
    metrics = {k: float(v) for k, v in m.items() if k not in DIAG_CURVE_KEYS}
    # C7：按像素归一的 RMSE（像元尺度取 PnP 口径，随焦距变化——解释中焦距误差高于长焦）
    try:
        diag = json.loads((shift_dir / "shift_estimator_diag.json").read_text(encoding="utf-8"))
        metrics["disp_rmse_px"] = float(metrics["disp_rmse_mm"] / diag["mm_per_px"])
        metrics["mm_per_px"] = float(diag["mm_per_px"])
    except (OSError, KeyError):
        metrics["disp_rmse_px"] = float("nan")

    print(f"\n[{name}] 全量指标（固定 shift={shift_s:.3f}s sign={sign:+.0f}）")
    print(f"  位移域: Corr={m['disp_corr']:+.4f}  R²={m['disp_r2']:+.4f}  "
          f"RMSE={m['disp_rmse_mm']:.3f}mm  MAE={m['disp_mae_mm']:.3f}mm  "
          f"NRMSE={m['disp_nrmse_pct']:.1f}%")
    print(f"  幅值:   std比={m['disp_std_ratio']:.3f}  P2P比={m['disp_p2p_ratio']:.3f}  "
          f"满幅比={m['amp_ratio']:.3f}")
    print(f"  保真度: fidelity_std={m['fidelity_std']:.4f}  "
           f"fidelity_p2p={m['fidelity_p2p']:.4f}  （1−|ln(裸比值)|/ln2）")
    print(f"  频域:   f₀ 视觉={m['f0_vis_hz']:.2f}Hz 参考={m['f0_ref_hz']:.2f}Hz  "
          f"包络Corr={m['env_corr']:.4f}  相位差={m['phase_err_deg']:+.1f}°")
    if m["disp_r2"] < 0.8:
        print("  [警告] R² < 0.8，请检查 fig_timehistory.png 的 dy 与传感器参考是否吻合！")

    # ---- 4. 输出 ----
    result = {
        "experiment": f"{name} 跨焦距 motion 验证（工作流③，完整管线 vs 标定传感器）",
        "created": datetime.now().isoformat(timespec="seconds"),
        "video": shift_info.get("video"),
        "accel_csv": str(accel_path),
        "shift_s": shift_s,
        "sign": sign,
        "shift_branch": shift_info.get("branch"),
        "shift_tracker": shift_info.get("tracker_selected"),
        "window_start_frame": float(start_frame),
        "adopted_k_m_s2_per_mV": ADOPTED_K_M_S2_PER_MV,
        "fps": fps,
        "n_frames": int(len(dy_corr)),
        "metrics": metrics,
        "metric_source": "src/utils/sensor_eval.compare_fixed_shift（与消融同口径）",
    }
    with open(out_dir / "verify_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    np.savetxt(out_dir / "timehistory.csv",
               np.column_stack([t_vis, dy_corr, dy_med, m["ref_disp_mm"],
                                m["acc_vis"], m["acc_sens_mps2"]]),
               delimiter=",", fmt="%.6f",
               header="t_s,dy_corr_mm,dy_med_mm,ref_disp_mm,acc_vis_mps2,acc_ref_mps2",
               comments="")

    # 时程三联图（ASCII 标签，论文可用）
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    axes[0].plot(t_vis, dy_corr, lw=0.8, color="#E67E22", label="dy corrected")
    axes[0].plot(t_vis, dy_med, lw=0.9, color="#2E86AB", label="dy medfilt")
    axes[0].set_ylabel("dy (mm)"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[0].set_title(f"[{name}] full pipeline | shift={shift_s:.3f}s (fixed, branch="
                      f"{shift_info.get('branch')}) | Corr={m['disp_corr']:.4f} "
                      f"R^2={m['disp_r2']:.4f} RMSE={m['disp_rmse_mm']:.3f}mm")
    axes[1].plot(t_vis, dy_med, lw=1.1, color="#2E86AB", label="dy corrected (struct)")
    axes[1].plot(t_vis, m["ref_disp_mm"], lw=0.9, alpha=0.85, color="#E74C3C",
                 label=f"sensor disp = -a/w0^2 (f0={m['f0_ref_hz']:.2f}Hz, k=0.0019318)")
    axes[1].set_ylabel("dy (mm)"); axes[1].legend(); axes[1].grid(alpha=0.3)
    axes[2].plot(t_vis, m["acc_vis"], lw=0.9, color="#7D3C98", label="visual accel (dy'')")
    axes[2].plot(t_vis, m["acc_sens_mps2"] * sign, lw=0.8, alpha=0.85, color="#E74C3C",
                 label="sensor ×k (aligned)")
    axes[2].set_xlabel("Video time (s)"); axes[2].set_ylabel("accel (m/s²)")
    axes[2].legend(); axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_timehistory.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="跨焦距 motion 验证（工作流③，复用 shift 工具产物）")
    ap.add_argument("--name", required=True, help="数据名，如 24mm_motion / 50mm_motion")
    ap.add_argument("--shift-dir", type=Path, default=None,
                    help="shift 输出目录（默认 out/<name>/shift_estimate）")
    ap.add_argument("--accel", type=Path, default=None,
                    help="传感器 CSV（默认 res/acc/processed/<key>_prep.csv；不加 --accel-prep 时为 res/acc/<name>_Fmax.csv）")
    ap.add_argument("--out", type=Path, default=None,
                    help="输出目录（默认 out/<name>/motion_verify）")
    ap.add_argument("--start", type=float, default=0.0,
                    help="窗口起点的绝对帧号（dy_series 从切片 0 帧起算时传窗口起点帧号）")
    ap.add_argument("--accel-prep", action="store_true",
                    help="accel 路径指向预处理电压 CSV")
    args = ap.parse_args()

    shift_dir = args.shift_dir or (PROJECT_ROOT / "out" / args.name / "shift_estimate")
    if args.accel:
        accel = args.accel
    elif args.accel_prep:
        seg = args.name.replace("_motion", "")
        accel = PROJECT_ROOT / "res" / "acc" / "processed" / f"{seg.removesuffix('mm')}_prep.csv"
    else:
        accel = PROJECT_ROOT / "res" / "acc" / f"{args.name}_Fmax.csv"
    out_dir = args.out or (PROJECT_ROOT / "out" / args.name / "motion_verify")

    t0 = time.time()
    run_verify(args.name, shift_dir, accel, out_dir, start_frame=args.start)
    print(f"\n[输出] {out_dir}")
    print(f"[耗时] {time.time() - t0:.1f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n[错误] {e}")
        raise
