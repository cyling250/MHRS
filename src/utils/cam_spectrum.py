"""相机运动频谱重建与频谱真实振动生成器（敏感性/鲁棒性实验载体）。

1. 频谱重建：对 dy_series.npz 中的相机运动平移分量做 Welch 功率谱与对数分箱
   包络，重建实测相机运动频谱。
2. 振动合成：由功率谱包络与随机相位合成任意长度的位移序列，并叠加小幅白噪声
   底噪（默认方差占比 0.1%），避免纯窄带线谱过于理想。
3. generate_spectrum_homography_vibration() 将合成平移（dx/dy 独立随机相位）与
   窄带旋转模式组装为逐帧单应，供敏感性、鲁棒性实验生成已知真值载体。

用法:
  python src/utils/cam_spectrum.py --dy-series out/135mm_motion/shift_estimate/dy_series.npz --out out/135mm_motion/cam_spectrum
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
import matplotlib.pyplot as plt
from scipy import signal as sp_signal

from utils.plot import _ensure_font
from utils.mock import _nband_noise, _rotation_matrix

_ensure_font()  # 中文字体（SimHei），否则图题出现豆腐块
plt.rcParams["axes.unicode_minus"] = False  # SimHei 无 U+2212 字形，改用 ASCII 负号

# 默认路径（135mm_motion 主载体；shift 工具的相机运动缓存）
DEFAULT_DY_SERIES = PROJECT_ROOT / "out" / "135mm_motion" / "shift_estimate" / "dy_series.npz"
DEFAULT_OUT = PROJECT_ROOT / "out" / "135mm_motion" / "cam_spectrum"

# 频带定义（Hz）
BAND_SLOW = (0.4, 1.5)      # 慢变漂移带
BAND_HF = (10.5, 12.5)      # 主振窄带
BAND_BB = (20.0, 55.0)      # 宽带底噪参考带（实测底噪估计）
PEAK_SEARCH_HF = (5.0, 20.0)   # 主振峰搜索范围
PEAK_SEARCH_LF = (0.3, 2.0)    # 慢变峰搜索范围


def welch_psd(x: np.ndarray, fps: float, nperseg: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Welch 功率谱（hann 窗、50% 重叠、逐段去均值）。返回单侧 PSD (px²/Hz)。"""
    f, psd = sp_signal.welch(x, fs=fps, window="hann", nperseg=nperseg,
                             noverlap=nperseg // 2, detrend="constant")
    return f, psd


def psd_envelope(f: np.ndarray, psd: np.ndarray, bins_per_octave: int = 12,
                 f_lo: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """对数频率分箱平均 → 功率谱包络（保留宽带形状、抑制 Welch 估计方差）。

    分箱范围 [f_lo, f[-1]]（f_lo 默认取 f[1]，跳过 DC），每 bin 取算术平均
    （保功率），空 bin 由相邻 bin 在 log-f 域线性插值填补。
    返回 (env_f, env_p)，env_f 为几何中心频率。
    """
    f_lo = float(f_lo) if f_lo is not None else float(f[1])
    f_hi = float(f[-1])
    n_bins = max(8, int(np.ceil(np.log2(f_hi / f_lo) * bins_per_octave)))
    edges = np.geomspace(f_lo, f_hi * (1 + 1e-9), n_bins + 1)
    idx = np.clip(np.digitize(f, edges) - 1, 0, n_bins - 1)
    m = (f >= f_lo) & (f <= f_hi) & (psd > 0)
    if m.sum() < 4:
        raise RuntimeError("包络分箱失败：有效频点不足")
    s = np.bincount(idx[m], weights=psd[m], minlength=n_bins)
    c = np.bincount(idx[m], minlength=n_bins)
    centers = np.sqrt(edges[:-1] * edges[1:])
    mean = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    ok = np.isfinite(mean)
    if ok.sum() < 2:
        raise RuntimeError("包络分箱失败：非空 bin 不足")
    mean = np.exp(np.interp(np.log(centers), np.log(centers[ok]), np.log(mean[ok])))
    return centers, mean


def synth_from_envelope(env_f: np.ndarray, env_p: np.ndarray, n: int, fps: float,
                        rng: np.random.Generator, amp_scale: float = 1.0,
                        floor_var_ratio: float = 0.0,
                        sig_var: float | None = None) -> np.ndarray:
    """功率谱包络 + 随机相位 → 位移时程（首帧归零，单位 px）。

    对包络做 log-log 插值到目标频率网格（低于包络下限平坦外推），叠加平坦
    白噪声底噪（方差占比 floor_var_ratio，相对信号总方差），再以随机相位
    逐频点合成。长度 n 与包络来源长度解耦（任意帧数可用）。
    """
    if sig_var is None:
        sig_var = float(np.trapezoid(env_p, env_f))
    n_freq = n // 2 + 1
    df = fps / n
    f_syn = np.arange(n_freq) * df
    lf, lp = np.log(env_f), np.log(env_p)
    fq = np.clip(f_syn[1:], env_f[0], None)
    target = np.concatenate(([env_p[0]], np.exp(np.interp(np.log(fq), lf, lp))))
    # 白噪声底噪（平坦 PSD，加性；积分方差 = floor_var_ratio × 信号方差）
    floor_psd = floor_var_ratio * sig_var / (fps / 2.0)
    target = target + floor_psd
    # 随机相位合成：bin k 幅值 = sqrt(2·S(f_k)·df)，方差贡献 = S·df
    amp = np.sqrt(2.0 * target * df)
    phase = rng.uniform(0.0, 2.0 * np.pi, n_freq)
    coef = amp * np.exp(1j * phase) * (n / 2.0)
    coef[0] = 0.0  # DC 置零（位移零均值）
    if n % 2 == 0:
        coef[-1] = (n / 2.0) * amp[-1] * np.cos(phase[-1])  # Nyquist bin 须为实数
    x = np.fft.irfft(coef, n)
    x -= x[0]
    return x * amp_scale


def generate_spectrum_homography_vibration(
    n: int,
    fps: float,
    K: np.ndarray,
    env_f: np.ndarray,
    env_dx: np.ndarray,
    env_dy: np.ndarray,
    seed: int = 42,
    amp_scale: float = 1.0,
    floor_var_ratio: float = 0.001,
    rot_modes: list[tuple[float, float, float]] | None = None,
    rot_scale: float = 1.0,
) -> dict:
    """频谱真实平移（dx/dy 独立随机相位）+ 窄带旋转 → 逐帧 8-DOF 单应。

    平移由重建包络合成（含白噪声底噪）；旋转沿用 utils.mock 的窄带模式
    （默认 2/5/12 Hz，幅值 ≤0.0005 rad），保持载体
    为完整 8-DOF 运动而非纯平移。rot_scale=0 可关闭旋转。

    Returns
    -------
    dict
        H_list (n,3,3) 逐帧单应真值；params_8dof (n,8)；dx/dy (n,) 平移真值 (px)；
        t (n,) 时间轴；meta 各生成参数（复现用）。
    """
    if rot_modes is None:
        rot_modes = [(2.0, 0.3, 0.0005), (5.0, 0.5, 0.0003), (12.0, 1.0, 0.0002)]
    rng = np.random.default_rng(seed)
    var_x = float(np.trapezoid(env_dx, env_f))
    var_y = float(np.trapezoid(env_dy, env_f))
    dx = synth_from_envelope(env_f, env_dx, n, fps, rng, amp_scale, floor_var_ratio, var_x)
    dy = synth_from_envelope(env_f, env_dy, n, fps, rng, amp_scale, floor_var_ratio, var_y)
    angles = {}
    for name in ("roll", "pitch", "yaw"):
        sig = np.zeros(n, dtype=np.float64)
        subs = rng.spawn(len(rot_modes))
        for (freq, bw, amp), r in zip(rot_modes, subs):
            sig += _nband_noise(n, fps, freq, bw, amp, r)
        angles[name] = (sig - sig[0]) * rot_scale

    K = np.asarray(K, dtype=np.float64)
    K_inv = np.linalg.inv(K)
    H_list = np.zeros((n, 3, 3), dtype=np.float64)
    params_8dof = np.zeros((n, 8), dtype=np.float64)
    for i in range(n):
        R = _rotation_matrix(angles["roll"][i], angles["pitch"][i], angles["yaw"][i])
        H = K @ R @ K_inv
        H[0, 2] += dx[i]
        H[1, 2] += dy[i]
        H /= H[2, 2]
        H_list[i] = H
        params_8dof[i] = [H[0, 0], H[0, 1], H[0, 2], H[1, 0], H[1, 1], H[1, 2], H[2, 0], H[2, 1]]

    return {
        "H_list": H_list,
        "params_8dof": params_8dof,
        "dx": dx,
        "dy": dy,
        "t": np.arange(n) / fps,
        "meta": {
            "seed": int(seed), "n": int(n), "fps": float(fps),
            "amp_scale": float(amp_scale), "floor_var_ratio": float(floor_var_ratio),
            "rot_modes": [list(map(float, m)) for m in rot_modes],
            "rot_scale": float(rot_scale),
            "dx_std_px": float(dx.std()), "dy_std_px": float(dy.std()),
        },
    }


def _band_stats(f: np.ndarray, psd: np.ndarray, var_ref: float) -> dict:
    """主峰 / 慢变峰 / 各频带功率占比（相对总方差）。"""
    total = float(np.trapezoid(psd[1:], f[1:]))  # 跳过 DC
    out: dict = {}
    for key, band in (("f_peak_hf_hz", PEAK_SEARCH_HF), ("f_peak_slow_hz", PEAK_SEARCH_LF)):
        m = (f >= band[0]) & (f <= band[1])
        out[key] = float(f[m][np.argmax(psd[m])]) if m.any() else float("nan")
    for key, band in (("band_slow_pct", BAND_SLOW), ("band_hf_pct", BAND_HF),
                      ("band_bb_pct", BAND_BB)):
        m = (f >= band[0]) & (f <= band[1])
        out[key] = float(100.0 * np.trapezoid(psd[m], f[m]) / total) if m.any() else float("nan")
    out["var_total_px2"] = total
    out["env_var_ratio"] = float(np.trapezoid(psd[1:], f[1:]) / var_ref) if var_ref > 0 else float("nan")
    return out


def rebuild_spectrum(dy_series: Path, out_dir: Path, nperseg: int = 512,
                     bins_per_octave: int = 12, noise_floor_ratio: float = 0.001,
                     amp_scale: float = 1.0, n_check: int = 1800,
                     seed: int = 42) -> dict:
    """重建频谱 + 默认合成校验序列，写 npz / json / png。返回 summary dict。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(dy_series)
    t_src, hdx, hdy = d["t_vid"], d["h_dx"], d["h_dy"]
    fps = float(1.0 / np.mean(np.diff(t_src)))
    n_src = int(len(hdx))
    print(f"[输入] {dy_series} n={n_src} fps={fps:.2f}")

    # ---- 1. Welch + 包络 ----
    f, psd_x = welch_psd(hdx, fps, nperseg)
    _, psd_y = welch_psd(hdy, fps, nperseg)
    env_f, env_dx = psd_envelope(f, psd_x, bins_per_octave)
    _, env_dy = psd_envelope(f, psd_y, bins_per_octave)
    var_src_x, var_src_y = float(hdx.var()), float(hdy.var())
    st_x = _band_stats(f, psd_x, var_src_x)
    st_y = _band_stats(f, psd_y, var_src_y)
    print(f"[频谱] dy 主振峰 {st_y['f_peak_hf_hz']:.2f}Hz 慢变峰 {st_y['f_peak_slow_hz']:.2f}Hz "
          f"| 主振带占比 {st_y['band_hf_pct']:.1f}% 慢变带 {st_y['band_slow_pct']:.1f}%")

    # ---- 2. 白噪声底噪（加性平坦 PSD）+ 实测宽带底噪参考 ----
    def _floor(psd: np.ndarray, sig_var: float) -> tuple[float, float, float]:
        floor_psd = noise_floor_ratio * sig_var / (fps / 2.0)
        m = (f >= BAND_BB[0]) & (f <= BAND_BB[1])
        bb_psd = float(np.median(psd[m]))
        bb_ratio = float(bb_psd * (fps / 2.0) / sig_var)
        return floor_psd, float(np.sqrt(noise_floor_ratio * sig_var)), bb_ratio

    fl_x, floor_std_x, bb_ratio_x = _floor(psd_x, var_src_x)
    fl_y, floor_std_y, bb_ratio_y = _floor(psd_y, var_src_y)
    print(f"[底噪] 合成底噪 std dx={floor_std_x:.3f}px dy={floor_std_y:.3f}px "
          f"(方差占比 {noise_floor_ratio * 100:.1f}%) | 实测宽带(20-55Hz)底噪占比 "
          f"dx={bb_ratio_x * 100:.2f}% dy={bb_ratio_y * 100:.2f}%")

    # ---- 3. 默认合成校验序列（随机相位独立实现）----
    rng = np.random.default_rng(seed)
    dx_syn = synth_from_envelope(env_f, env_dx, n_check, fps, rng, amp_scale,
                                 noise_floor_ratio, float(np.trapezoid(env_dx, env_f)))
    dy_syn = synth_from_envelope(env_f, env_dy, n_check, fps, rng, amp_scale,
                                 noise_floor_ratio, float(np.trapezoid(env_dy, env_f)))
    syn_x = {"std_px": float(dx_syn.std()), "std_ratio": float(dx_syn.std() / hdx.std()),
             "f_peak_hf_hz": _band_stats(*welch_psd(dx_syn, fps, nperseg), dx_syn.var() or 1.0)["f_peak_hf_hz"]}
    syn_y = {"std_px": float(dy_syn.std()), "std_ratio": float(dy_syn.std() / hdy.std()),
             "f_peak_hf_hz": _band_stats(*welch_psd(dy_syn, fps, nperseg), dy_syn.var() or 1.0)["f_peak_hf_hz"]}
    print(f"[合成校验] std 比 dx={syn_x['std_ratio']:.3f} dy={syn_y['std_ratio']:.3f} "
          f"| 合成主振峰 dy={syn_y['f_peak_hf_hz']:.2f}Hz")

    # ---- 4. 保存 ----
    t_check = np.arange(n_check) / fps
    np.savez(out_dir / "cam_spectrum.npz",
             f=f, psd_dx=psd_x, psd_dy=psd_y,
             env_f=env_f, env_dx=env_dx, env_dy=env_dy,
             t_src=t_src, h_dx=hdx, h_dy=hdy,
             t_syn=t_check, dx_syn=dx_syn, dy_syn=dy_syn,
             fps=fps, nperseg=nperseg,
             amp_scale=amp_scale, noise_floor_ratio=noise_floor_ratio)
    summary = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "dy_series": str(dy_series),
        "n_src": n_src, "fps": float(fps),
        "welch": {"nperseg": int(nperseg), "df_hz": float(f[1] - f[0])},
        "envelope": {"bins_per_octave": int(bins_per_octave), "n_bins": int(len(env_f)),
                     "f_lo_hz": float(env_f[0]), "f_hi_hz": float(env_f[-1])},
        "dx": {**{k: v for k, v in st_x.items()},
               "std_px": float(hdx.std()), "p2p_px": float(np.ptp(hdx))},
        "dy": {**{k: v for k, v in st_y.items()},
               "std_px": float(hdy.std()), "p2p_px": float(np.ptp(hdy))},
        "floor": {"noise_floor_ratio": float(noise_floor_ratio),
                  "floor_std_dx_px": floor_std_x, "floor_std_dy_px": floor_std_y,
                  "measured_bb_floor_ratio_dx": bb_ratio_x,
                  "measured_bb_floor_ratio_dy": bb_ratio_y},
        "amp_scale": float(amp_scale),
        "syn_check": {"n": int(n_check), "seed": int(seed), "dx": syn_x, "dy": syn_y},
        "usage": ("敏感性/鲁棒性载体：load cam_spectrum.npz → "
                  "generate_spectrum_homography_vibration(n, fps, K, env_f, env_dx, env_dy, "
                  "seed=..., amp_scale=..., floor_var_ratio=noise_floor_ratio)"),
    }
    with open(out_dir / "spectrum_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    # ---- 5. 四联图：频谱×2 + 时程对照×2 ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for ax, psd, env, fl, st, nm in ((axes[0, 0], psd_x, env_dx, fl_x, st_x, "dx"),
                                     (axes[0, 1], psd_y, env_dy, fl_y, st_y, "dy")):
        ax.loglog(f[1:], psd[1:], color="#B0B7BF", lw=0.7, alpha=0.8, label="Welch 原始")
        ax.loglog(env_f, env, color="#2E86AB", lw=1.6, label="包络（分箱平均）")
        ax.axhline(fl, color="#E74C3C", ls="--", lw=1.0,
                   label=f"白噪底噪（{noise_floor_ratio * 100:.1f}% 方差）")
        ax.axvline(st["f_peak_hf_hz"], color="#7D3C98", ls=":", lw=1.0, alpha=0.8)
        ax.set_xlim(0.15, 65)
        ax.set_xlabel("频率 (Hz)"); ax.set_ylabel("PSD (px^2/Hz)")
        ax.set_title(f"{nm} 频谱：主振 {st['f_peak_hf_hz']:.2f}Hz / 慢变 {st['f_peak_slow_hz']:.2f}Hz")
        ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
    for ax, ts, hs, syn, nm in ((axes[1, 0], t_src, hdx, (t_check, dx_syn), "dx"),
                                (axes[1, 1], t_src, hdy, (t_check, dy_syn), "dy")):
        ax.plot(ts, hs, color="#E67E22", lw=0.7, alpha=0.8, label="实测估计（shift 工具）")
        ax.plot(syn[0], syn[1], color="#2E86AB", lw=0.7, alpha=0.8, label="合成（独立随机相位）")
        ax.set_xlabel("时间 (s)"); ax.set_ylabel(f"{nm} 位移 (px)")
        ax.set_title(f"{nm} 时程对照：std 比 = {syn[1].std() / hs.std():.3f}")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.suptitle(f"135mm_motion 相机运动频谱重建（n={n_src} @ {fps:.2f}fps, "
                 f"nperseg={nperseg}, 底噪 {noise_floor_ratio * 100:.1f}%方差）", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_cam_spectrum.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[输出] {out_dir}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(
        description="相机运动频谱重建 + 频谱真实振动生成器（敏感性/鲁棒性载体，可复用工具）"
    )
    ap.add_argument("--dy-series", type=Path, default=DEFAULT_DY_SERIES,
                    help="shift 工具 dy_series.npz（默认 135mm_motion）")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="输出目录")
    ap.add_argument("--nperseg", type=int, default=512, help="Welch 每段样本数（默认 512）")
    ap.add_argument("--bins-per-octave", type=int, default=12, help="包络每倍频程 bin 数")
    ap.add_argument("--noise-floor-ratio", type=float, default=0.001,
                    help="白噪声底噪方差占比（相对信号方差，默认 0.001=0.1%%）")
    ap.add_argument("--amp-scale", type=float, default=1.0,
                    help="合成振动幅值缩放（1.0=真实运动幅值）")
    ap.add_argument("--n-check", type=int, default=1800, help="合成校验序列长度")
    ap.add_argument("--seed", type=int, default=42, help="合成校验序列随机种子")
    args = ap.parse_args()

    t0 = time.time()
    summary = rebuild_spectrum(
        dy_series=args.dy_series, out_dir=args.out, nperseg=args.nperseg,
        bins_per_octave=args.bins_per_octave, noise_floor_ratio=args.noise_floor_ratio,
        amp_scale=args.amp_scale, n_check=args.n_check, seed=args.seed,
    )
    print(f"\n[完成] dy 主振 {summary['dy']['f_peak_hf_hz']:.2f}Hz "
          f"慢变 {summary['dy']['f_peak_slow_hz']:.2f}Hz "
          f"底噪 std={summary['floor']['floor_std_dy_px']:.3f}px")
    print(f"[耗时] {time.time() - t0:.1f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n[错误] {e}")
        raise
