"""传感器评估工具包 — 固定 (shift, sign) 下视觉位移/加速度 vs 传感器全量指标。

所有"校正后标靶位移 vs 标定加速度传感器"的评估统一走本模块，保证指标口径一致。

指标体系（22 项，METRIC_KEYS 即雷达图取数清单）：
  A. 位移域（vs 传感器物理参考位移 −sign×a/ω₀²，f₀ 数据驱动，无拟合逐点对比）：
     Corr / R²(无拟合) / RMSE / MAE / MaxAE / Bias / NRMSE% / std比 / P2P比
       + 幅值保真度 fidelity_std / fidelity_p2p = 1 − |ln(裸比值)| / ln2；
         裸比值 disp_std_ratio / disp_p2p_ratio 作为中间量保留。
  B. 加速度域（vs sign×传感器×k）：Corr / R² / RMSE / MAE / 满幅比
  C. 频域：窄带相关（易饱和，仅诊断）/ 视觉f₀ / 参考f₀ / f₀误差
  D. 包络与相位：包络相关（衰减形状，对符号免疫）/ f₀ 处相位差

使用前提：shift 由 src/utils/shift_estimator.py 估计，(shift, sign) 全配置共用。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import signal as sp_signal

from utils.metrics import amplitude_fidelity
from utils.sensor_calibrate import (
    displacement_to_accel,
    ACCEL_LP_HZ,
    ADOPTED_K_M_S2_PER_MV,
)

# 结构振动窄带（约 2.5 Hz 阻尼自由衰减）
BAND_LO, BAND_HI = 2.0, 3.0

# 全量指标清单（雷达图取数；与 compare_fixed_shift 输出一一对应）
METRIC_KEYS = [
    # A. 位移域（mm，vs 传感器物理参考位移 -a/ω₀²）
    "disp_corr",          # Pearson 相关（只看形状）
    "disp_r2",            # R²（无拟合直接对比，惩罚形状+幅值+偏移）
    "disp_rmse_mm",       # 均方根误差
    "disp_mae_mm",        # 平均绝对误差
    "disp_maxerr_mm",     # 最大绝对误差
    "disp_bias_mm",       # 系统偏移（均值误差）
    "disp_nrmse_pct",     # 归一化 RMSE（÷参考P2P，%）
    "disp_std_ratio",     # 幅值裸比值（std 比，中间量）
    "disp_p2p_ratio",     # 幅值裸比值（峰峰值比，中间量）
    "fidelity_std",       # 幅值保真度 = 1 − |ln(std 比)| / ln2（1 = 幅值精确一致）
    "fidelity_p2p",       # 幅值保真度 = 1 − |ln(P2P 比)| / ln2（1 = 幅值精确一致）
    # B. 加速度域（m/s²）
    "accel_corr",
    "accel_r2",
    "accel_rmse_mps2",
    "accel_mae_mps2",
    "amp_ratio",          # 满幅比（max-based，>1 = 校正不足/相机运动残留）
    # C. 频域
    "nb_corr",            # 2-3Hz 窄带相关（诊断：易饱和）
    "f0_vis_hz",          # 视觉主导频率
    "f0_ref_hz",          # 传感器主导频率
    "f0_err_hz",          # 频率误差
    # D. 包络与相位
    "env_corr",           # 带通包络相关（衰减形状一致性）
    "phase_err_deg",      # f₀ 处相位差（°，≈0 好）
]


def load_shift(shift_json: Path) -> dict:
    """加载 shift_estimator.py 输出的 shift_params.json。"""
    if not shift_json.exists():
        raise FileNotFoundError(
            f"未找到 shift 文件: {shift_json}\n"
            f"请先运行: python src/utils/shift_estimator.py --name <数据名> --video <视频> "
            f"--calib <标定> --accel <传感器CSV>"
        )
    with open(shift_json, encoding="utf-8") as f:
        s = json.load(f)
    print(f"  [shift] {shift_json.name}: shift={s['shift_s']:.3f}s sign={s['sign']:+.0f} "
          f"Corr={s['corr_full']:.4f} (branch={s.get('branch')}, tracker={s.get('tracker_selected')})")
    return s


def compare_fixed_shift(
    disp_mm: np.ndarray,
    fps: float,
    t_csv: np.ndarray,
    acc_mv_f: np.ndarray,
    shift_s: float,
    sign: float,
    start_frame: float = 0.0,
) -> dict:
    """固定 (shift, sign) 下：校正后标靶 dy vs 传感器，全指标评估。

    符号约定（全配置/全实验一致，sign 由 shift 工具一次性确定）：
      AccelCorr = corr(视觉加速度 dy'', sign×传感器×k)      —— 同物理量，预期为正
      位移级Corr = corr(dy, 参考位移)                        —— 经 −sign/a→−d 换算后同相，预期为正
    位移域物理参考：单频主导下 d ≈ −a/ω₀²，f₀ 取传感器加速度 1.5-4Hz Welch 主峰（数据驱动）；
    参考位移 ref_disp = −sign×传感器×k/ω₀²（mm），与 dy 逐点直接对比，**不做尺度拟合**
    —— R²/RMSE 等同时惩罚形状与幅值偏差（corr 完全无感）。

    覆盖与窗口：
      1. overlap 掩膜：仅统计 t_vis+shift 落在传感器覆盖 [t_csv[0], t_csv[-1]] 内的样本。
      2. start 补偿：t_vis = (start_frame + arange(n)) / fps，start_frame 非零的窗口
         按绝对帧号对齐传感器时间轴；默认 0。

    Parameters
    ----------
    disp_mm : 校正后标靶 dy（mm，图像 y 轴，窗口首帧归零）
    acc_mv_f : 传感器电压（mV，已在原生网格去均值+低通，见 sensor_calibrate.load_accelerometer）
    start_frame : 视觉窗口首帧的绝对帧号（实验脚本的 --start 参数），默认 0

    Returns
    -------
    dict: METRIC_KEYS 全部指标 + n_overlap/n_samples（覆盖诊断）
          + ref_disp_mm / acc_vis / acc_sens_mps2 / t_vis（诊断曲线，**全长未掩膜**，
          与调用方全长 dy 绘图/存盘对齐；指标统计只在覆盖区内）
    """
    n = len(disp_mm)
    # 对称预处理：相机位移与传感器走同一算子——线性去趋势 + 零相位低通。
    # 避免仅传感器侧滤波时相机慢漂与高频噪声不对称地留在位移对比里。
    sos_sym = sp_signal.butter(4, ACCEL_LP_HZ, btype="lowpass", fs=fps, output="sos")
    disp_mm = sp_signal.sosfiltfilt(
        sos_sym, sp_signal.detrend(np.asarray(disp_mm, dtype=np.float64), type="linear"))
    t_vis = (start_frame + np.arange(n)) / fps
    t_sens = t_vis + shift_s
    ov = (t_sens >= t_csv[0]) & (t_sens <= t_csv[-1])  # 传感器覆盖掩膜
    n_ov = int(ov.sum())
    if n_ov < 50:
        raise RuntimeError(
            f"传感器与视觉窗口有效重叠不足: {n_ov}/{n} 样本 "
            f"(传感器覆盖 [{t_csv[0]:.2f}, {t_csv[-1]:.2f}]s, "
            f"视觉窗映射 [{t_sens[0]:.2f}, {t_sens[-1]:.2f}]s)")
    acc_sens_mps2 = ADOPTED_K_M_S2_PER_MV * np.interp(t_sens, t_csv, acc_mv_f)
    acc_ref = sign * acc_sens_mps2  # 传感器加速度（视觉符号约定），m/s²

    acc_vis = displacement_to_accel(disp_mm, fps, ACCEL_LP_HZ) / 1000.0  # m/s²

    # ---- A. 位移域（vs 物理参考位移）----
    # f₀ 主峰在全信号上估计（clamp 尾部能量集中在 0Hz，不影响 1.5-4Hz 主峰；口径不变）
    f_p, P_p = sp_signal.welch(acc_ref, fs=fps, nperseg=min(n, 2048))
    band_sel = (f_p >= 1.5) & (f_p <= 4.0)
    if not band_sel.any():
        raise RuntimeError("传感器 1.5-4Hz 频段无能量，无法估计结构主导频率")
    f0_ref = float(f_p[band_sel][int(np.argmax(P_p[band_sel]))])
    w0_sq = (2.0 * np.pi * f0_ref) ** 2
    ref_disp_mm = -acc_ref / w0_sq * 1000.0  # m/s² → (1/s²) → m → mm（全长，诊断曲线用）

    # 指标统计切到传感器覆盖区（阻断 clamp 常数污染）
    disp_m = disp_mm[ov]
    ref_m = ref_disp_mm[ov]
    acc_vis_m = acc_vis[ov]
    acc_ref_m = acc_ref[ov]

    resid = disp_m - ref_m
    disp_corr = float(np.corrcoef(disp_m, ref_m)[0, 1])
    ss_tot = float(np.sum((disp_m - disp_m.mean()) ** 2))
    disp_r2 = float(1.0 - np.sum(resid ** 2) / ss_tot) if ss_tot > 1e-12 else 0.0
    disp_rmse_mm = float(np.sqrt(np.mean(resid ** 2)))
    disp_mae_mm = float(np.mean(np.abs(resid)))
    disp_maxerr_mm = float(np.max(np.abs(resid)))
    disp_bias_mm = float(np.mean(resid))
    ref_p2p = float(np.ptp(ref_m))
    disp_nrmse_pct = float(disp_rmse_mm / ref_p2p * 100.0) if ref_p2p > 1e-9 else float("nan")
    std_ref = float(ref_m.std())
    disp_std_ratio = float(disp_m.std() / std_ref) if std_ref > 1e-9 else float("nan")
    disp_p2p_ratio = float(np.ptp(disp_m) / ref_p2p) if ref_p2p > 1e-9 else float("nan")
    # 幅值保真度：1 − |ln(裸比值)| / ln2
    fidelity_std = amplitude_fidelity(disp_std_ratio)
    fidelity_p2p = amplitude_fidelity(disp_p2p_ratio)

    # ---- B. 加速度域（vs sign×传感器×k，覆盖区统计）----
    accel_resid = acc_vis_m - acc_ref_m
    accel_corr = float(np.corrcoef(acc_vis_m, acc_ref_m)[0, 1])
    accel_r2 = float(1.0 - np.sum(accel_resid ** 2) / np.sum((acc_vis_m - acc_vis_m.mean()) ** 2))
    accel_rmse = float(np.sqrt(np.mean(accel_resid ** 2)))
    accel_mae = float(np.mean(np.abs(accel_resid)))
    amp_vis = float(np.max(np.abs(acc_vis_m)))
    amp_sens = float(np.max(np.abs(acc_ref_m)))
    amp_ratio = amp_vis / amp_sens if amp_sens > 1e-12 else float("nan")

    # ---- C. 频域 ----
    # 注意：acc_sens_mps2 已插值到视频时间轴，滤波器必须按 fps 设计；
    # 传感器原生网格滤波已在调用方完成。
    # 带通滤波在全信号上做（与 shift_estimator 口径一致），窄带相关只在覆盖区内统计。
    sos_v = sp_signal.butter(4, [BAND_LO, BAND_HI], btype="bandpass", fs=fps, output="sos")
    dy_bp = sp_signal.sosfiltfilt(sos_v, disp_mm)
    accvis_bp = sp_signal.sosfiltfilt(sos_v, acc_vis)
    accref_bp = sp_signal.sosfiltfilt(sos_v, acc_ref)
    nb_corr = abs(float(np.corrcoef(accvis_bp[ov], accref_bp[ov])[0, 1]))
    fv, Pv = sp_signal.welch(disp_mm, fs=fps, nperseg=min(n, 2048))
    bsel_v = (fv >= 1.5) & (fv <= 4.0)
    f0_vis = float(fv[bsel_v][int(np.argmax(Pv[bsel_v]))]) if bsel_v.any() else float("nan")
    f0_err = abs(f0_vis - f0_ref)

    # ---- D. 包络与相位（位移域 vs 位移域，勿混位移/加速度——单频天然差 π）----
    ref_disp_bp = sp_signal.sosfiltfilt(sos_v, ref_disp_mm)
    env_v = np.abs(sp_signal.hilbert(dy_bp))
    env_r = np.abs(sp_signal.hilbert(ref_disp_bp))
    sos_env = sp_signal.butter(4, 5.0, btype="lowpass", fs=fps, output="sos")
    env_corr = float(np.corrcoef(sp_signal.sosfiltfilt(sos_env, env_v)[ov],
                                 sp_signal.sosfiltfilt(sos_env, env_r)[ov])[0, 1])
    xa = sp_signal.hilbert(dy_bp)
    xb = sp_signal.hilbert(ref_disp_bp)
    dphi = np.angle(xa * np.conj(xb))
    mean_dphi = np.angle(np.mean(np.exp(1j * dphi[ov])))
    phase_err_deg = float(np.degrees(mean_dphi))

    return {
        # A. 位移域
        "disp_corr": disp_corr,
        "disp_r2": disp_r2,
        "disp_rmse_mm": disp_rmse_mm,
        "disp_mae_mm": disp_mae_mm,
        "disp_maxerr_mm": disp_maxerr_mm,
        "disp_bias_mm": disp_bias_mm,
        "disp_nrmse_pct": disp_nrmse_pct,
        "disp_std_ratio": disp_std_ratio,
        "disp_p2p_ratio": disp_p2p_ratio,
        "fidelity_std": fidelity_std,
        "fidelity_p2p": fidelity_p2p,
        # B. 加速度域
        "accel_corr": accel_corr,
        "accel_r2": accel_r2,
        "accel_rmse_mps2": accel_rmse,
        "accel_mae_mps2": accel_mae,
        "amp_ratio": amp_ratio,
        # C. 频域
        "nb_corr": nb_corr,
        "f0_vis_hz": f0_vis,
        "f0_ref_hz": f0_ref,
        "f0_err_hz": f0_err,
        # D. 包络与相位
        "env_corr": env_corr,
        "phase_err_deg": phase_err_deg,
        # 覆盖诊断（不在 METRIC_KEYS 内，aggregate 按键名取数不受影响）
        "n_overlap": n_ov,
        "n_samples": n,
        # 诊断曲线（全长未掩膜，与调用方全长 dy 绘图/存盘对齐；指标统计仅覆盖区）
        "ref_disp_mm": ref_disp_mm,
        "acc_vis": acc_vis,
        "acc_sens_mps2": acc_sens_mps2,
        "t_vis": t_vis,
    }


# compare_fixed_shift 返回值中的诊断曲线键（非指标）
DIAG_CURVE_KEYS = {"ref_disp_mm", "acc_vis", "acc_sens_mps2", "t_vis"}
