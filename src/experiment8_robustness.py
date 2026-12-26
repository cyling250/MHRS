"""实验8：成像条件扰动鲁棒性分析。

在 135 mm 静态段帧 840–1320（480 帧）上叠加频谱真实相机振动载体，沿四个方向
扰动输入图像或相机运动：光照（增益/侧向梯度）、噪声（加性高斯）、振幅（平移+
旋转等比缩放）、模糊（曝光延长对应的时域盒平均），共 23 个档位。

管线与评估复用 experiment3 的完整 MHRS 管线与指标口径；每个档位先计算校正前
基线（加振帧直接 ArUco），再计算完整管线结果。轨迹与估计时程走两级缓存，
runs.csv 增量落盘，可续跑。

用法:
  python src/experiment8_robustness.py
  python src/experiment8_robustness.py --list
  python src/experiment8_robustness.py --axes noise --fresh

输出（out/135mm_static/robustness/）:
  robustness_runs.csv        逐(轴,档位)全指标 + 校正前基线
  robustness_summary.json    汇总与元信息
  fig_robustness_summary.png 四轴汇总图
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

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal as sp_signal

# 复用实验3 的完整管线（run_one）、默认参数、结构真值加载、指标公式与频谱路径，
# 保证与敏感性分析口径一致。
import experiment3_parameter_sensitivity as exp3
from utils.camera import read_frames
from utils.mock import apply_homography_vibration
from utils.cam_spectrum import generate_spectrum_homography_vibration
from core.aruco import detect_aruco_all_frames

exp3._ensure_font()
plt.rcParams["axes.unicode_minus"] = False

# =========================================================================
# 路径与常量（与实验3 同载体：同视频、同窗口、同频谱、同标定）
# =========================================================================

VIDEO_PATH = exp3.VIDEO_PATH                    # res/cut/135mm_static.mov
CALIB_PATH = exp3.CALIB_PATH                    # out/calib/135mm_calib.json
SPECTRUM_NPZ = exp3.SPECTRUM_NPZ                # out/135mm_motion/cam_spectrum/cam_spectrum.npz
SENSITIVITY_DIR = PROJECT_ROOT / "out" / "135mm_static" / "sensitivity"
OUT_DIR = PROJECT_ROOT / "out" / "135mm_static" / "robustness"

N_FRAMES = 480       # 与实验3 相同窗口（结构振动最强 4s，dy P2P≈18.8mm）
START_FRAME = 840   # 结构振动最强窗起点（与 exp3 同窗）
TARGET_ID = exp3.TARGET_ID

SEED = 5             # 注入载体合成与图像扰动的随机种子
FLOOR_RATIO = 0.001  # 白噪底噪方差占比（与实验3 一致）
AMP_REF = 1.0        # 振幅参照档（真实运动幅值，h_dx/h_dy std≈7.3px）

# ---- 光照轴（低光档噪声随 1/gain 耦合）----
LIGHT_LEVELS = [
    ("low_03", 0.3, 0.35, False, "低光 g=0.3（信号弱+噪声大）"),
    ("low_05", 0.5, 0.20, False, "低光 g=0.5"),
    ("low_08", 0.8, 0.10, False, "弱光 g=0.8"),
    ("normal", 1.0, 0.00, False, "正常光照（对照）"),
    ("high_13", 1.3, 0.00, False, "强光 g=1.3（过曝钳位）"),
    ("side", 1.2, 0.00, True, "侧向强光（水平亮度梯度 0.7-1.3）"),
]
# ---- 噪声轴（加性高斯，σ 单位=灰度值；n0 为对照）----
NOISE_LEVELS = [
    ("n0", 0.0, "无附加噪声（对照）"),
    ("n2", 2.0, "σ=2 灰度（轻度）"),
    ("n5", 5.0, "σ=5 灰度（中度）"),
    ("n10", 10.0, "σ=10 灰度（重度）"),
    ("n20", 20.0, "σ=20 灰度（极限）"),
]
# ---- 振幅轴（amp_scale：平移+旋转同步等比缩放）----
AMP_LEVELS = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]

# ---- 模糊轴（光照耦合：曝光延长 → 时域运动模糊；低光现实工况 = 增益↑+慢门）----
BLUR_LEVELS = [
    ("exp2", 2, 1.0, 0.0, "曝光=2×帧间隔（轻度运动模糊）"),
    ("exp3", 3, 1.0, 0.0, "曝光=3×帧间隔（中度）"),
    ("exp5", 5, 1.0, 0.0, "曝光=5×帧间隔（重度）"),
    ("low05_exp3", 3, 0.5, 0.20, "低光 g=0.5 + 慢门 3×（现实低光工况）"),
    ("low03_exp3", 3, 0.3, 0.35, "极端低光 g=0.3 + 慢门 3×"),
]

AXIS_CODE = {"light": 1, "noise": 2, "amp": 3, "blur": 4}  # 图像扰动 rng 的轴编码（确定性派生种子）

# CSV 列（数值列读回须转 float；其余为字符串）
# 幅值指标：保真度 fidelity_std/p2p = 1−|ln(裸比值)|/ln2 入表，
# 裸比值 disp_std_ratio / disp_p2p_ratio 保留为中间量
METRIC_KEYS = ["disp_corr", "disp_r2", "disp_rmse_mm", "disp_mae_mm", "disp_maxerr_mm",
               "disp_bias_mm", "disp_nrmse_pct", "disp_std_ratio", "disp_p2p_ratio",
               "fidelity_std", "fidelity_p2p",
               "h_dx_rmse_px", "h_dy_rmse_px", "h_dx_corr", "h_dy_corr", "h_all8_rmse"]
PRE_KEYS = ["pre_disp_corr", "pre_disp_r2", "pre_disp_rmse_mm",
            "pre_disp_std_ratio", "pre_disp_p2p_ratio"]
NUMERIC_COLS = (METRIC_KEYS + ["n_points", "n_tracked", "n_inliers"]
                + ["gain", "noise_std", "amp_scale", "ftf_max_px", "margin_ok"] + PRE_KEYS)
STR_COLS = ["axis", "key", "level_desc", "seed", "carrier_id", "error", "frames", "start",
            "branch", "tracker"]
FIELDNAMES = STR_COLS + NUMERIC_COLS


# =========================================================================
# 载体与扰动
# =========================================================================


def build_carrier(frames_raw: np.ndarray, K: np.ndarray, fps: float,
                  seed: int, amp_scale: float, floor_ratio: float) -> dict:
    """频谱真实振动（平移+旋转同步等比缩放）→ 逐帧 8-DOF 单应并施加。"""
    spec = np.load(SPECTRUM_NPZ)
    vib = generate_spectrum_homography_vibration(
        frames_raw.shape[0], fps, K, spec["env_f"], spec["env_dx"], spec["env_dy"],
        seed=seed, amp_scale=amp_scale, floor_var_ratio=floor_ratio,
        rot_scale=amp_scale,  # 振幅轴语义：整机运动（平移+旋转）等比放大
    )
    vibrated = apply_homography_vibration(frames_raw, vib["H_list"])
    print(f"  [载体] seed={seed} amp={amp_scale:g} floor={floor_ratio:g} | "
          f"相机真值 std dx={vib['dx'].std():.2f}px dy={vib['dy'].std():.2f}px "
          f"P2P dy={np.ptp(vib['dy']):.1f}px")
    return {"H_list": vib["H_list"], "params_gt": vib["params_8dof"],
            "dx": vib["dx"], "dy": vib["dy"], "vibrated": vibrated}


def perturb_frames(base: np.ndarray, gain: float, noise_std: float,
                   side_gradient: bool, rng: np.random.Generator) -> np.ndarray:
    """对加振帧逐帧施加光照/噪声扰动，返回新数组（不修改 base）。

    物理链路顺序：场景 → 相机振动 warp → 传感器（增益/梯度/读出噪声）。
    逐帧 float32 处理，峰值内存 ≈ base + 输出各 1 份。
    """
    out = np.empty_like(base)
    grad = None
    if side_gradient:
        grad = np.linspace(0.7, 1.3, base.shape[2], dtype=np.float32).reshape(1, -1)
    for i in range(base.shape[0]):
        f = base[i].astype(np.float32) * gain
        if grad is not None:
            f *= grad
        if noise_std > 0:
            f += rng.normal(0.0, noise_std, size=f.shape).astype(np.float32)
        out[i] = np.clip(f, 0.0, 255.0).astype(np.uint8)
    return out


def blur_frames(base: np.ndarray, exposure_frames: int) -> np.ndarray:
    """曝光时间延长 → 时域运动模糊：对加振序列做 exposure_frames 帧时域盒平均。

    物理近似：真实曝光在窗口内积分场景光强——对已 warp 的帧序列做时域平均，
    相机运动（帧间 ~10px）被抹开 = 运动模糊，结构（帧间 ~1-2px）近似保持锐利；
    模糊方向与长度由真实帧间位移隐含（非人为方向核）。窗口越界处截断。
    """
    k = max(1, int(exposure_frames))
    out = np.empty_like(base)
    n = base.shape[0]
    lo0 = (k - 1) // 2
    for i in range(n):
        lo = max(0, i - lo0)
        hi = min(n, lo + k)
        lo = max(0, hi - k)
        acc = base[lo:hi].astype(np.float32).sum(axis=0)
        out[i] = np.clip(acc / (hi - lo) + 0.5, 0.0, 255.0).astype(np.uint8)
    return out


def seed_selfcheck(K: np.ndarray, fps: float, seed: int) -> None:
    """种子自检：同 seed 逐位一致、跨 seed 不同（随机性确实注入载体）。"""
    spec = np.load(SPECTRUM_NPZ)
    kw = dict(n=64, fps=fps, K=K, env_f=spec["env_f"], env_dx=spec["env_dx"],
              env_dy=spec["env_dy"], amp_scale=1.0, floor_var_ratio=FLOOR_RATIO)
    a = generate_spectrum_homography_vibration(seed=seed, **kw)
    b = generate_spectrum_homography_vibration(seed=seed, **kw)
    c = generate_spectrum_homography_vibration(seed=seed + 1, **kw)
    same = np.array_equal(a["dy"], b["dy"]) and np.array_equal(a["dx"], b["dx"])
    diff = not (np.array_equal(a["dy"], c["dy"]) and np.array_equal(a["dx"], c["dx"]))
    if not (same and diff):
        raise RuntimeError("种子自检失败：载体随机相位未正确响应 seed")
    print(f"  [种子自检] seed={seed} 两次合成逐位一致 ✓ / 跨 seed 不同 ✓ "
          f"（随机性注入：载体合成 default_rng(seed) + 图像扰动 "
          f"default_rng([seed,axis,档])；估计环节确定性）")


# =========================================================================
# 单档位执行
# =========================================================================


def _baseline_metrics(frames: np.ndarray, K, dist, dy_struct: np.ndarray) -> dict:
    """校正前基线：加振（+扰动）帧直接 ArUco dy vs 结构真值。"""
    tvec = detect_aruco_all_frames(frames, K, dist, target_ids=[TARGET_ID])[TARGET_ID]
    dy = sp_signal.medfilt(tvec[:, 1] - tvec[0, 1], kernel_size=exp3.MEDFILT_K)
    m = exp3._disp_metrics(dy, dy_struct)
    del tvec
    return m


def run_level(axis: str, key: str, desc: str, frames: np.ndarray,
              params_gt: np.ndarray, dx_gt: np.ndarray, dy_gt: np.ndarray,
              gain: float, noise_std: float, amp_scale: float,
              carrier_spec: str, dy_struct: np.ndarray, fps: float, K, dist,
              track_cache: Path, est_cache: Path,
              writer: csv.DictWriter, fcsv, rows: list, done: set) -> None:
    """单档位：基线 → 完整管线（复用 exp3.run_one，两级缓存）→ 记录一行。"""
    if (frames.shape[0], START_FRAME, RUN_CTX["seed"], axis, key) in done:
        print(f"  [已缓存，跳过] s{RUN_CTX['seed']}/{axis}/{key}")
        return
    t0 = time.time()
    n_frames, start = frames.shape[0], START_FRAME
    carrier_id = (f"rob_s{RUN_CTX['seed']}_amp{amp_scale:g}"
                  f"_fl{RUN_CTX['floor']:g}_{n_frames}f_st{start}_sp{carrier_spec}"
                  f"__{axis}-{key}")
    exp3._frames_provider[0] = frames
    exp3._carrier_id[0] = carrier_id
    exp3._cache_dir[0] = track_cache
    exp3._est_cache_dir[0] = est_cache

    # 余量诊断：GT 帧间位移峰值 vs NCC 搜索余量
    ftf = float(max(np.abs(np.diff(dx_gt)).max(), np.abs(np.diff(dy_gt)).max()))
    margin_ok = bool(ftf <= exp3.DEFAULT_CFG["ncc_search_margin"])

    row: dict = {"axis": axis, "key": key, "level_desc": desc, "seed": RUN_CTX["seed"],
                 "carrier_id": carrier_id, "error": "", "frames": n_frames, "start": start,
                 "gain": gain, "noise_std": noise_std, "amp_scale": amp_scale,
                 "ftf_max_px": ftf, "margin_ok": int(margin_ok)}

    try:
        pre = _baseline_metrics(frames, K, dist, dy_struct)
        row.update({"pre_" + k: pre[k] for k in ("disp_corr", "disp_r2", "disp_rmse_mm",
                                                 "disp_std_ratio", "disp_p2p_ratio")})
        pre_str = (f"基线 R²={pre['disp_r2']:+.4f} RMSE={pre['disp_rmse_mm']:.3f}mm")
    except Exception as e:
        row.update({k: float("nan") for k in PRE_KEYS})
        pre_str = f"基线检测失败（{e}）"

    print(f"\n{'─' * 74}\n  [s{RUN_CTX['seed']}][{axis}] {key} —— {desc}\n"
          f"  {pre_str} | 帧间位移峰 {ftf:.2f}px "
          f"vs NCC余量 {exp3.DEFAULT_CFG['ncc_search_margin']}px "
          f"{'✓' if margin_ok else '⚠ 超余量'}\n{'─' * 74}")
    try:
        m = exp3.run_one(dict(exp3.DEFAULT_CFG), dy_struct, params_gt, fps, K, dist)
        row.update(m)
    except Exception as e:
        row["error"] = str(e)
        print(f"      [失败] {e}")

    for k in ("n_points", "n_tracked", "n_inliers"):
        row.setdefault(k, 0)
    row.setdefault("branch", "error")
    row.setdefault("tracker", "-")

    writer.writerow({k: exp3._convert_numpy(row.get(k)) for k in FIELDNAMES})
    fcsv.flush()
    rows.append(row)
    if not row["error"]:
        print(f"  → R²={row['disp_r2']:+.4f} RMSE={row['disp_rmse_mm']:.3f}mm "
              f"Corr={row['disp_corr']:+.4f} | h_dy RMSE={row['h_dy_rmse_px']:.3f}px "
              f"| {row['branch'].split('_')[-1]}/{row['tracker']}"
              f"  [耗时 {time.time() - t0:.1f}s]")
    exp3._frames_provider[0] = None  # 及时释放加振/扰动帧（~1GB）


# =========================================================================
# 汇总与可视化
# =========================================================================

REF_KEYS = {"light": ("normal",), "noise": ("n0",), "amp": (1.0,)}
REF_LABEL = {"light": "normal", "noise": "0", "amp": "1", "blur": None}  # 图中刻度标签（None=无参照线）


def _num(r: dict, k: str) -> float:
    v = r.get(k)
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _agg_axis(rows: list, axis: str) -> tuple[list, list, dict]:
    """按档位聚合跨种子 → (x, labels, agg)；agg[key][mk] = (mean, std, n)。"""
    sub = [r for r in rows if r["axis"] == axis]
    if axis == "light":
        keys = [k for k, *_ in LIGHT_LEVELS]
        xs, labels = list(range(len(keys))), keys
    elif axis == "blur":
        keys = [k for k, *_ in BLUR_LEVELS]
        xs, labels = list(range(len(keys))), keys
    elif axis == "noise":
        keys = [f"n{s:g}" for _, s, _ in NOISE_LEVELS]
        xs = [s for _, s, _ in NOISE_LEVELS]
        labels = [f"{s:g}" for _, s, _ in NOISE_LEVELS]
    else:
        keys = [f"amp{a:g}" for a in AMP_LEVELS]
        xs, labels = list(AMP_LEVELS), [f"{a:g}" for a in AMP_LEVELS]
    agg: dict = {}
    for k in keys:
        rs = [r for r in sub if r["key"] == k]
        if not rs:
            continue
        agg[k] = {}
        for mk in ("disp_r2", "disp_rmse_mm", "n_tracked",
                   "pre_disp_r2", "pre_disp_rmse_mm"):
            vals = [v for v in (_num(r, mk) for r in rs) if np.isfinite(v)]
            agg[k][mk] = ((float(np.mean(vals)), float(np.std(vals)), len(vals))
                          if vals else (np.nan, np.nan, 0))
    keep = [(x, k) for x, k in zip(xs, keys) if k in agg]
    return [x for x, _ in keep], [labels[keys.index(k)] for _, k in keep], agg


def plot_summary(rows: list, out_dir: Path, seed_list: list) -> None:
    axes_avail = [a for a in ("light", "noise", "amp", "blur")
                  if any(r["axis"] == a for r in rows)]
    if not axes_avail:
        return
    panels = [("disp_r2", "结构位移 R^2"), ("disp_rmse_mm", "RMSE (mm)"),
              ("n_tracked", "NCC 全程有效点数")]
    fig, ax_grid = plt.subplots(3, len(axes_avail), figsize=(5.2 * len(axes_avail), 10),
                                squeeze=False)
    for c, axis in enumerate(axes_avail):
        x, labels, agg = _agg_axis(rows, axis)
        for r_i, (mk, label) in enumerate(panels):
            ax = ax_grid[r_i][c]
            mean = [agg[k][mk][0] for k in agg]
            std = [agg[k][mk][1] for k in agg]
            ax.errorbar(x, mean, yerr=std, marker="o", ms=5, color="#2E86AB",
                        lw=1.6, capsize=3, label=f"MHRS 校正后 (n={agg[list(agg)[0]][mk][2]})")
            pmk = "pre_" + mk
            if all(pmk in agg[k] and np.isfinite(agg[k][pmk][0]) for k in agg):
                pmean = [agg[k][pmk][0] for k in agg]
                pstd = [agg[k][pmk][1] for k in agg]
                ax.errorbar(x, pmean, yerr=pstd, marker="s", ms=4, color="#E74C3C",
                            lw=1.2, ls="--", capsize=3, alpha=0.85, label="校正前")
            finite = [v for v in mean if np.isfinite(v)]
            if mk == "disp_r2":
                ax.set_ylim(min(-0.05, (min(finite) - 0.05) if finite else -0.05), 1.05)
                ax.axhline(0.0, color="#888888", lw=0.6, ls=":", alpha=0.7)
            if mk == "disp_rmse_mm":
                ax.set_yscale("log")
            if REF_LABEL[axis] is not None and REF_LABEL[axis] in labels:
                ax.axvline(x[labels.index(REF_LABEL[axis])], color="#7D3C98",
                           ls=":", lw=1.2, alpha=0.8)
            ax.set_title(f"{axis} 轴：{label}", fontsize=11)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_xlabel({"light": "光照档（gain）", "noise": "噪声 σ（灰度）",
                           "amp": "amp_scale（×真实幅值）",
                           "blur": "模糊档（曝光×帧间隔）"}[axis], fontsize=9)
            if r_i == 0 and c == 0:
                ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
    fig.suptitle(f"实验8 鲁棒性：光照/噪声/振幅/模糊扰动 × 频谱真实相机振动"
                 f"（135mm_static 帧{START_FRAME}+{N_FRAMES}，seeds={seed_list}，"
                 f"误差棒=跨实现±1std，::紫线=参照档）", fontsize=12, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_dir / "fig_robustness_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [保存] {out_dir / 'fig_robustness_summary.png'}")


def determinism_check(rows: list) -> dict:
    """按种子分组核对三个参照档（light-normal / noise-n0 / amp-1.0）：输入完全相同
    的三档指标须逐位一致（管线确定性 + 缓存正确性的交叉验证）。"""
    def _f(x):
        try:
            v = float(x)
            return v if np.isfinite(v) else None
        except (TypeError, ValueError):
            return None

    seeds = sorted({int(r["seed"]) if r.get("seed") not in (None, "") else 0 for r in rows})
    per_seed = {}
    for s in seeds:
        ref = {}
        for axis, key in (("light", "normal"), ("noise", "n0"), ("amp", None)):
            for r in rows:
                if (r["axis"] == axis and int(r.get("seed") or 0) == s
                        and (r["key"] == key or (key is None
                                                 and abs(float(r["amp_scale"]) - 1.0) < 1e-9))):
                    ref[f"{axis}-{r['key']}"] = [_f(r.get("disp_r2")),
                                                 _f(r.get("disp_rmse_mm")),
                                                 _f(r.get("h_dy_rmse_px"))]
                    break
        if len(ref) == 3:
            vals = list(ref.values())
            per_seed[str(s)] = all(v == vals[0] for v in vals)
    ok = None
    if per_seed:
        ok = all(per_seed.values())
    return {"per_seed_identical": per_seed, "identical": ok,
            "note": "三参照档输入帧完全相同（同 seed、amp=1.0、无扰动），"
                    "指标逐位一致 = 管线确定性 + 缓存正确性的交叉验证；"
                    "多种子运行时逐 seed 核对"}


# =========================================================================
# 主实验
# =========================================================================

RUN_CTX: dict = {"seed": SEED, "floor": FLOOR_RATIO}  # main 注入，run_level 引用


def main() -> None:
    global N_FRAMES, START_FRAME
    ap = argparse.ArgumentParser(description="实验8：鲁棒性分析（光照/噪声/振幅/模糊 × 频谱真实振动）")
    ap.add_argument("--seeds", type=int, nargs="+", default=[SEED],
                    help="载体/扰动种子列表（默认 [5]；多种子=载体实现重复，给误差棒/边界定位）")
    ap.add_argument("--axes", type=str, nargs="+", default=["light", "noise", "amp", "blur"],
                    choices=["light", "noise", "amp", "blur"], help="要跑的扰动轴")
    ap.add_argument("--levels", type=str, nargs="*", default=None,
                    help="只跑这些档位 key（如 --levels low_03 low_05 n5 n10 amp1 amp1.5 exp3 exp5；"
                         "默认全部档位）")
    ap.add_argument("--floor-ratio", type=float, default=FLOOR_RATIO)
    ap.add_argument("--frames", type=int, default=N_FRAMES)
    ap.add_argument("--start", type=int, default=START_FRAME)
    ap.add_argument("--fresh", action="store_true", help="忽略已有 runs.csv 全量重跑")
    ap.add_argument("--out", type=Path, default=OUT_DIR,
                    help="输出目录覆盖（烟雾测试用，避免污染正式缓存）")
    ap.add_argument("--list", action="store_true", help="仅打印实验计划后退出")
    args = ap.parse_args()

    N_FRAMES, START_FRAME = args.frames, args.start
    exp3.N_FRAMES, exp3.START_FRAME = args.frames, args.start  # 缓存签名保持一致
    RUN_CTX["floor"] = args.floor_ratio
    wanted = set(args.levels) if args.levels else None

    all_levels = ([( "light", k) for k, *_ in LIGHT_LEVELS]
                  + [("noise", k) for k, _, _ in NOISE_LEVELS]
                  + [("amp", f"amp{a:g}") for a in AMP_LEVELS]
                  + [("blur", k) for k, *_ in BLUR_LEVELS])
    plan = [(a, k) for a, k in all_levels
            if a in args.axes and (wanted is None or k in wanted)]
    n_levels = len(plan)
    if args.list:
        print(f"  载体: {VIDEO_PATH.name} 帧{START_FRAME}+{N_FRAMES} + 频谱真实振动 "
              f"(seeds={args.seeds}, floor={args.floor_ratio:g})")
        for a, k in plan:
            print(f"  {a}/{k}")
        print(f"\n  共 {n_levels} 档 × seeds={args.seeds}；管线/缓存/评估与实验3 一致")
        return

    print("=" * 78)
    print("  实验8：鲁棒性分析 —— 光照/噪声/振幅/模糊扰动 × 频谱真实相机振动")
    print(f"  窗口: 帧{START_FRAME}+{N_FRAMES} | seeds={args.seeds} | {n_levels} 档/种子 | "
          f"管线=完整 MHRS + 两级缓存")
    print("=" * 78)
    t0 = time.time()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    track_cache = out_dir / "track_cache"
    est_cache = out_dir / "est_cache"

    # ---- 数据 / 标定 / 结构真值（优先复用实验3 的缓存，同窗口同口径）----
    frames_raw, fps = read_frames(VIDEO_PATH, N_FRAMES, start_frame=START_FRAME)
    K, dist = exp3._load_calibration(CALIB_PATH)
    struct_cache = SENSITIVITY_DIR / f"struct_dy_{N_FRAMES}f_st{START_FRAME}.npz"
    if struct_cache.exists():
        dy_struct = np.load(struct_cache)["dy_med"]
        print(f"  [结构真值] 复用实验3 缓存 {struct_cache.name}: "
              f"std={dy_struct.std():.3f}mm P2P={np.ptp(dy_struct):.3f}mm")
    else:
        dy_struct = exp3.load_struct_truth(frames_raw, K, dist, out_dir, N_FRAMES, START_FRAME)
    spec_sha = exp3._spectrum_sha(SPECTRUM_NPZ)
    print(f"  [频谱] {SPECTRUM_NPZ.name} sha8={spec_sha}")

    seed_selfcheck(K, fps, args.seeds[0])

    # ---- runs.csv 续跑（键含 帧窗口+种子+轴+档位）----
    csv_path = out_dir / "robustness_runs.csv"
    done: set = set()
    rows: list = []
    if csv_path.exists() and not args.fresh:
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for k in NUMERIC_COLS:
                    if r.get(k) not in (None, ""):
                        r[k] = float(r[k])
                rows.append(r)
                nf = int(r["frames"]) if r.get("frames") not in (None, "") else N_FRAMES
                st = int(r["start"]) if r.get("start") not in (None, "") else START_FRAME
                sd = int(r["seed"]) if r.get("seed") not in (None, "") else SEED
                done.add((nf, st, sd, r["axis"], r["key"]))
        if rows:
            print(f"  [续跑] 已有 {len(rows)} 条记录，跳过已完成组合")

    with open(csv_path, "a", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=FIELDNAMES)
        if fcsv.tell() == 0:
            writer.writeheader()

        for seed in args.seeds:
            RUN_CTX["seed"] = seed
            t_seed = time.time()

            # ---- 光照 / 噪声 / 模糊轴（共享 amp=1.0 载体；扰动 rng 按 [seed,轴,档] 派生）----
            plan_axes = {a for a, _ in plan}
            lite_axes = [a for a in ("light", "noise", "blur") if a in plan_axes]
            if lite_axes:
                base_carrier = build_carrier(frames_raw, K, fps, seed, AMP_REF, args.floor_ratio)
                params_gt = base_carrier["params_gt"]
                for axis, levels in (("light", LIGHT_LEVELS), ("noise", NOISE_LEVELS),
                                     ("blur", BLUR_LEVELS)):
                    if axis not in lite_axes:
                        continue
                    for i, lev in enumerate(levels):
                        if axis == "light":
                            key, gain, noise_std, side, desc = lev
                        elif axis == "noise":
                            key, noise_std, desc = lev
                            gain, side = 1.0, False
                        else:
                            key, exp_f, gain, noise_std, desc = lev
                        if wanted is not None and key not in wanted:
                            continue
                        if axis == "blur":
                            blurred = blur_frames(base_carrier["vibrated"], exp_f)
                            perturbed = perturb_frames(
                                blurred, gain, noise_std, False,
                                np.random.default_rng([seed, AXIS_CODE[axis], i]))
                            del blurred
                        else:
                            perturbed = perturb_frames(
                                base_carrier["vibrated"], gain, noise_std, side,
                                np.random.default_rng([seed, AXIS_CODE[axis], i]))
                        run_level(axis, key, desc, perturbed, params_gt,
                                  base_carrier["dx"], base_carrier["dy"],
                                  gain, noise_std, AMP_REF, spec_sha, dy_struct,
                                  fps, K, dist, track_cache, est_cache,
                                  writer, fcsv, rows, done)
                        del perturbed  # 及时释放（~1GB/档）
                base_carrier["vibrated"] = None
                exp3._frames_provider[0] = None

            # ---- 振幅轴（每档独立载体；同 seed → 各档随机相位一致，纯幅值缩放）----
            if "amp" in args.axes:
                for a in AMP_LEVELS:
                    if wanted is not None and f"amp{a:g}" not in wanted:
                        continue
                    carrier = build_carrier(frames_raw, K, fps, seed, a, args.floor_ratio)
                    exp3._frames_provider[0] = carrier["vibrated"]
                    run_level("amp", f"amp{a:g}", f"amp_scale={a:g}（平移+旋转等比）",
                              carrier["vibrated"], carrier["params_gt"],
                              carrier["dx"], carrier["dy"],
                              1.0, 0.0, a, spec_sha, dy_struct, fps, K, dist,
                              track_cache, est_cache, writer, fcsv, rows, done)
                    carrier["vibrated"] = None
                    exp3._frames_provider[0] = None
            print(f"  [seed {seed}] 完成，耗时 {(time.time() - t_seed) / 60:.1f} min")

    if not rows:
        print("\n[错误] 无有效结果")
        return
    # 汇总只取当前帧窗口的记录（烟雾测试的小窗口行不混入）
    rows = [r for r in rows
            if int(r.get("frames") or N_FRAMES) == N_FRAMES
            and int(r.get("start") or START_FRAME) == START_FRAME]

    # ---- 汇总（跨种子聚合 mean±std）----
    det = determinism_check(rows)

    def _stat(rs: list, k: str) -> tuple[float, float, int]:
        vals = [v for v in (_num(r, k) for r in rs) if np.isfinite(v)]
        return (float(np.mean(vals)), float(np.std(vals)), len(vals)) if vals else (np.nan, np.nan, 0)

    groups: dict = {}
    for r in rows:
        groups.setdefault((r["axis"], r["key"]), []).append(r)
    order = {ak: i for i, ak in enumerate(plan)}

    print(f"\n{'=' * 100}\n  鲁棒性汇总（seeds={args.seeds}；档位内 mean±std 跨载体实现；"
          f"校正前基线见 pre_* 列）")
    print(f"  {'轴':6s} {'档位':10s} {'n':>2s} {'R²':>16s} {'RMSE(mm)':>16s} "
          f"{'分支':>10s} {'基线RMSE':>9s}")
    print("-" * 100)
    for ak in sorted(groups, key=lambda a: order.get(a, 999)):
        rs = groups[ak]
        r2m, r2s, n = _stat(rs, "disp_r2")
        rmm, rms, _ = _stat(rs, "disp_rmse_mm")
        brs = {str(r.get("branch", "-")).split("_")[-1] for r in rs}
        prm, _, _ = _stat(rs, "pre_disp_rmse_mm")
        errs = [r.get("error") for r in rs if r.get("error")]
        r2 = f"{r2m:+.4f}±{r2s:.4f}" if np.isfinite(r2m) else "FAIL"
        rm = f"{rmm:.3f}±{rms:.3f}" if np.isfinite(rmm) else "-"
        pr = f"{prm:.2f}" if np.isfinite(prm) else "—"
        print(f"  {ak[0]:6s} {ak[1]:10s} {n:>2d} {r2:>16s} {rm:>16s} "
              f"{'/'.join(sorted(brs)):>10s} {pr:>9s} {('; '.join(errs))[:24]}")
    print("=" * 100)
    if det["identical"] is True:
        print(f"  [确定性校验] 三参照档逐位一致 ✓（per seed: {det['per_seed_identical']}）")
    elif det["identical"] is False:
        print(f"  [确定性校验] ⚠ 参照档不一致——检查缓存正确性/管线确定性！"
              f"（per seed: {det['per_seed_identical']}）")

    summary = {
        "experiment": "实验8：鲁棒性分析（光照/噪声/振幅/模糊扰动 × 频谱真实相机振动）",
        "created": datetime.now().isoformat(timespec="seconds"),
        "video": str(VIDEO_PATH), "calib": str(CALIB_PATH),
        "spectrum_npz": str(SPECTRUM_NPZ), "spectrum_sha8": spec_sha,
        "carrier": {"frames": N_FRAMES, "start": START_FRAME, "seeds": args.seeds,
                    "floor_var_ratio": args.floor_ratio, "amp_ref": AMP_REF,
                    "amp_rot_scaling": "平移+旋转同步等比缩放（rot_scale=amp_scale）",
                    "struct_dy_std_mm": float(dy_struct.std()),
                    "struct_dy_p2p_mm": float(np.ptp(dy_struct))},
        "seed_semantics": (
            f"seeds={args.seeds} 仅注入显式随机源：①载体合成（随机相位/底噪/旋转，"
            "np.random.default_rng(seed)）②图像扰动噪声（default_rng([seed,axis_code,档位序号])）。"
            "估计环节（分格选点/NCC/RANSAC 投票）对给定帧序列为确定性，"
            "不设估计种子；多种子=载体实现重复，"
            "档位内 mean±std 为跨实现误差棒（主口径 seed=5 单实现可比）"),
        "perturbation_order": "warp 之后施加增益/梯度/噪声；模糊=加振序列时域盒平均（曝光延长）",
        "pipeline": {"source": "experiment3_parameter_sensitivity.run_one（import 复用，零复制）",
                     "default_cfg": exp3.DEFAULT_CFG,
                     "caches": "traj_cache（轨迹校验码，载体ID内嵌 seed+扰动档位）+ est_cache"},
        "ncc_margin_note": ("NCC 搜索余量 24px；GT 帧间位移峰约 13.5px@1.0、20px@1.5、"
                            "27px@2.0，更大振幅须同步加大 ncc_search_margin，"
                            "故扫描止于 2.0"),
        "levels": {"light": [list(l) for l in LIGHT_LEVELS],
                   "noise": [list(l) for l in NOISE_LEVELS],
                   "amp": AMP_LEVELS,
                   "blur": [list(l) for l in BLUR_LEVELS]},
        "determinism_check": det,
        "results": [{k: exp3._convert_numpy(r.get(k)) for k in FIELDNAMES} for r in rows],
    }
    with open(out_dir / "robustness_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  [保存] {out_dir / 'robustness_summary.json'}")
    plot_summary(rows, out_dir, args.seeds)
    print(f"\n  总耗时 {(time.time() - t0) / 60:.1f} min | 输出: {out_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
