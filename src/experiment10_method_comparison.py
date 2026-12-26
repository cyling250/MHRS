# -*- coding: utf-8 -*-
"""实验10：相机振动消除领域方法定量对比。

在合成频谱载体上比较完整 MHRS 与两种已发表方法（按原文机制复现）：
  · Chen et al. 2025 (Meas. Sci. Technol. 36, 035201)：在背景参考 ROI 上做
    亮度匹配迭代仿射估计（cv2.findTransformECC），ROI 由操作者在首帧侧边
    背景带中指定（Tenengrad 最大处确定性选取）。
  · Cai et al. 2024 (Automation in Construction 159, 105275)：特征点 congealing
    联合估计 8-DOF 单应（SIFT 替代 SURF，RANSAC 逐轮重估近似鲁棒匹配）。
评估与实验 3/8/9 共用同一载体窗口与指标口径（6 个频谱实现种子）。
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

import cv2
import numpy as np

import experiment3_parameter_sensitivity as exp3
import experiment8_robustness as exp8
from core.stabilization import params_to_homography, apply_homography_correction
from core.aruco import detect_aruco_all_frames
from utils.camera import read_frames

exp3._ensure_font()

SCENARIOS = {
    "135mm": dict(
        video=PROJECT_ROOT / "res" / "cut" / "135mm_static.mov",
        calib=PROJECT_ROOT / "out" / "calib" / "135mm_calib.json",
        out=PROJECT_ROOT / "out" / "135mm_static" / "method_comparison",
    ),
    "50mm": dict(
        video=PROJECT_ROOT / "res" / "cut" / "50mm_static.mov",
        calib=PROJECT_ROOT / "out" / "calib" / "50mm_calib.json",
        out=PROJECT_ROOT / "out" / "50mm_static" / "method_comparison",
    ),
}
N_FRAMES = 480
START_FRAME = 840   # 结构振动最强窗起点（与 exp3 同窗）
SEEDS = [5, 42, 123, 2024, 7, 99]
AMP_REF = 1.0
FLOOR_RATIO = 0.001

# 幅值指标：保真度 fidelity_std/p2p = 1−|ln(裸比值)|/ln2 入表，
# 裸比值 disp_std_ratio / disp_p2p_ratio 保留为中间量
METRIC_KEYS = ["disp_corr", "disp_r2", "disp_rmse_mm", "disp_mae_mm",
               "disp_maxerr_mm", "disp_bias_mm", "disp_nrmse_pct",
               "disp_std_ratio", "disp_p2p_ratio",
               "fidelity_std", "fidelity_p2p",
               "h_dx_rmse_px", "h_dy_rmse_px", "h_dx_corr", "h_dy_corr",
               "h_all8_rmse"]
PRE_KEYS = ("disp_corr", "disp_r2", "disp_rmse_mm", "disp_std_ratio", "disp_p2p_ratio")
STR_COLS = ["method", "label", "seed", "error"]
NUM_COLS = METRIC_KEYS + ["elapsed_s"] + ["pre_" + k for k in PRE_KEYS]
FIELDNAMES = STR_COLS + NUM_COLS
METHODS = [
    ("ours", "MHRS (ours)"),
    ("chen2025", "Chen et al. 2025 (LK affine CMC)"),
    ("cai2024", "Cai et al. 2024 (congealing)"),
]


# =========================================================================
# 基线①：Chen et al. 2025 —— 背景参考区 LK 亮度匹配迭代仿射（ECC 复现）
# =========================================================================

def _identity8() -> np.ndarray:
    p = np.zeros(8, dtype=np.float64)
    p[0] = p[4] = 1.0
    return p


def _h_to_params8(H: np.ndarray) -> np.ndarray:
    return (H / H[2, 2]).astype(np.float64).reshape(-1)[:8]


def pick_background_roi(gray: np.ndarray, win_wh=(360, 270), margin_border=60) -> tuple:
    """帧 0 上按 Tenengrad 选参考 ROI（左右 35% 侧边带内，确定性，不用掩码/结构信息）。"""
    h, w = gray.shape
    bw, bh = win_wh
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    ten = gx * gx + gy * gy
    ii = cv2.integral(ten)
    best, best_box = -1.0, None
    ys = range(margin_border, h - bh - margin_border, 40)
    xs = list(range(margin_border, int(0.30 * w) - bw, 40)) + \
         list(range(int(0.70 * w), w - bw - margin_border, 40))
    for x in xs:
        for y in ys:
            s = ii[y + bh, x + bw] - ii[y, x + bw] - ii[y + bh, x] + ii[y, x]
            if s > best:
                best, best_box = s, (x, y)
    return best_box


def run_chen2025(frames: np.ndarray, win_wh=(360, 270), margin: int = 72) -> np.ndarray:
    """复现 Chen et al. 2025：每帧直接对静态模板（帧 0 ROI）做 ECC 仿射匹配
    （原文式(20) T 为静态模板，非链式），输出帧0→帧i 仿射（8 参数单应形式）。"""
    n, h, w = frames.shape
    x0, y0 = pick_background_roi(frames[0], win_wh=win_wh)
    bw, bh = win_wh
    tpl = (frames[0][y0:y0 + bh, x0:x0 + bw].astype(np.float32) / 255.0)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    T_tl = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], dtype=np.float64)
    fails = 0
    params = np.zeros((n, 8), dtype=np.float64)
    params[0] = _identity8()
    for i in range(1, n):
        q = np.array([x0 - margin, y0 - margin], dtype=int)
        q = np.clip(q, 0, [w - bw - 2 * margin, h - bh - 2 * margin])
        inp = (frames[i][q[1]:q[1] + bh + 2 * margin, q[0]:q[0] + bw + 2 * margin]
               .astype(np.float32) / 255.0)
        W = np.array([[1, 0, x0 - q[0]], [0, 1, y0 - q[1]]], dtype=np.float32)
        try:
            cc, W = cv2.findTransformECC(tpl, inp, W, cv2.MOTION_AFFINE,
                                         criteria, None, 5)
            ok = np.isfinite(cc) and np.isfinite(W).all()
        except cv2.error:
            ok = False
        if not ok:
            fails += 1
            params[i] = params[i - 1]     # 估计失败：沿用上一帧
            continue
        # W：模板局部坐标 → 输入块坐标；帧0 → 帧 i：x_i = W(x_0 - tl0) + q
        T_q = np.array([[1, 0, q[0]], [0, 1, q[1]], [0, 0, 1]], dtype=np.float64)
        W_h = np.vstack([W, [0, 0, 1]]).astype(np.float64)
        B = T_q @ W_h @ np.linalg.inv(T_tl)     # 帧 0 → 帧 i
        params[i] = _h_to_params8(B)
    if fails:
        print(f"      [chen2025] ECC 未收敛 {fails}/{n - 1} 帧（沿用上一帧）")
    return params


# =========================================================================
# 基线②：Cai et al. 2024 —— 特征点 congealing（SIFT 替代 SURT，逐轮 RANSAC 近似 RPM）
# =========================================================================

def run_cai2024(frames: np.ndarray, Q: int = 10, iters: int = 3) -> np.ndarray:
    n, h, w = frames.shape
    sift = cv2.SIFT_create(nfeatures=2000)
    desc, pts = [], []
    for i in range(n):
        g = frames[i]
        k, d = sift.detectAndCompute(g, None)
        pts.append(np.array([k_.pt for k_ in k], dtype=np.float32) if k else
                   np.zeros((0, 2), np.float32))
        desc.append(d)
    key = list(range(0, n, Q))
    bf = cv2.BFMatcher()
    H = np.zeros((n, 3, 3), dtype=np.float64)
    H[0] = np.eye(3)

    def match_link(a: int, b: int):
        if desc[a] is None or desc[b] is None or len(pts[a]) < 8 or len(pts[b]) < 8:
            return None
        m2 = bf.knnMatch(desc[a], desc[b], k=2)
        good = [m[0] for m in m2 if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < 8:
            return None
        # knnMatch(desc[a], desc[b]): queryIdx→desc[a](帧 k)，trainIdx→desc[b](帧 t)
        return pts[b][[m.trainIdx for m in good]], pts[a][[m.queryIdx for m in good]]

    # 预计算各帧到参考帧与相邻关键帧的链接
    links: dict[int, list] = {}
    for t in range(1, n):
        ks = {0}
        prev_k = max(k for k in key if k <= t)
        nxt_k = min((k for k in key if k > t), default=None)
        if prev_k != t:
            ks.add(prev_k)
        if nxt_k is not None and nxt_k != t:
            ks.add(nxt_k)
        links[t] = []
        for k in ks:
            r = match_link(k, t)    # 帧 t 中的点 ↔ 帧 k 中的点
            if r is not None:
                links[t].append((k, r[0], r[1]))   # (k, pts_t, pts_k)
    # 迭代联合单应精化（RANSAC 逐轮重估计 ≈ RPM 鲁棒点匹配）
    Hk = {0: np.eye(3)}
    for it in range(iters):
        n_trims = 0
        for t in range(1, n):
            src, dst = [], []
            for (k, p_t, p_k) in links.get(t, []):
                Hk_t = Hk.get(k)
                if k == 0:
                    tgt = p_k.astype(np.float64)          # 参考帧坐标
                elif Hk_t is not None:
                    ph = np.column_stack([p_k, np.ones(len(p_k))])
                    tgt = (Hk_t @ ph.T).T
                    ok = tgt[:, 2] > 1e-8
                    tgt = tgt[ok, :2] / tgt[ok, 2:3]
                    p_t = p_t[ok]
                else:
                    continue
                src.append(p_t)
                dst.append(tgt)
            if not src:
                H[t] = H[t - 1] if t > 1 else np.eye(3)
                Hk[t] = H[t]
                continue
            src = np.vstack(src).astype(np.float32)
            dst = np.vstack(dst).astype(np.float32)
            Hn, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0,
                                         maxIters=2000, confidence=0.999)
            # findHomography 估计的是 帧 t → 帧 0（反向）；评估约定为 帧0→帧t，取逆
            if Hn is None:
                H[t] = H[t - 1] if t > 1 else np.eye(3)
            else:
                H[t] = np.linalg.inv(Hn)
                if inl is not None:
                    n_trims += int((~inl.ravel()).sum())
            Hk[t] = H[t]
        print(f"      [cai2024] iter{it + 1}/{iters} 剔除链外点 {n_trims}")
    return np.stack([_h_to_params8(H[t]) for t in range(n)])


# =========================================================================
# 评估与主流程（同载体、同窗口、同指标）
# =========================================================================

def eval_params(params_est: np.ndarray, frames: np.ndarray, K, dist,
                dy_struct: np.ndarray, params_gt: np.ndarray) -> dict:
    corrected = apply_homography_correction(frames, params_to_homography(params_est))
    tvec = detect_aruco_all_frames(corrected, K, dist,
                                   target_ids=[exp3.TARGET_ID])[exp3.TARGET_ID]
    del corrected
    dy_corr = tvec[:, 1] - tvec[0, 1]
    dy_med = sp_medfilt(dy_corr)
    return {**exp3._disp_metrics(dy_med, dy_struct),
            **exp3._homog_metrics(params_est, params_gt)}


def sp_medfilt(x: np.ndarray) -> np.ndarray:
    from scipy import signal as sp_signal
    return sp_signal.medfilt(x, kernel_size=exp3.MEDFILT_K)


def main() -> None:
    global N_FRAMES, START_FRAME
    ap = argparse.ArgumentParser(description="实验10：领域基线定量对比（Chen2025/Cai2024）")
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="135mm")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--frames", type=int, default=N_FRAMES,
                    help="载体窗口帧数（默认 480）")
    ap.add_argument("--start", type=int, default=START_FRAME,
                    help="起始帧")
    ap.add_argument("--methods", nargs="+",
                    choices=[m for m, _ in METHODS] + ["all"], default=["all"])
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    N_FRAMES, START_FRAME = args.frames, args.start
    sc = SCENARIOS[args.scenario]
    want = [m for m, _ in METHODS] if "all" in args.methods else args.methods
    if args.list:
        for m, lbl in METHODS:
            print(f"  {m:10s} {lbl}")
        return

    print("=" * 86)
    print(f"  实验10：领域基线定量对比 [{args.scenario}] 帧{START_FRAME}+{N_FRAMES} "
          f"频谱真实振动 seeds={args.seeds} methods={want}")
    print("=" * 86)
    t_all = time.time()
    sc["out"].mkdir(parents=True, exist_ok=True)
    K, dist = exp3._load_calibration(sc["calib"])
    spec_sha = exp3._spectrum_sha(exp3.SPECTRUM_NPZ)
    frames_raw, fps = read_frames(sc["video"], N_FRAMES, start_frame=START_FRAME)

    csv_path = sc["out"] / "method_comparison_runs.csv"
    rows: list[dict] = []
    done: set = set()
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
                done.add((int(r["seed"]), r["method"]))
        if rows:
            print(f"  [续跑] 已有 {len(rows)} 条，跳过已完成 (seed, method)")

    with open(csv_path, "a", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=FIELDNAMES)
        if fcsv.tell() == 0:
            writer.writeheader()
        for seed in args.seeds:
            carrier = exp8.build_carrier(frames_raw, K, fps, seed, AMP_REF, FLOOR_RATIO)
            vibrated, params_gt = carrier["vibrated"], carrier["params_gt"]
            # 结构真值按本场景视频独立检测并缓存
            dy_struct = exp3.load_struct_truth(frames_raw, K, dist, sc["out"],
                                               N_FRAMES, START_FRAME, axis=exp3.VIB_AXIS)
            try:
                pre = exp8._baseline_metrics(vibrated, K, dist, dy_struct)
            except Exception as e:
                print(f"  [校正前基线检测失败 seed={seed}] {e}")
                pre = {k: float("nan") for k in PRE_KEYS}
            pre_full = {"pre_" + k: pre[k] for k in PRE_KEYS}

            for mkey, label in METHODS:
                if mkey not in want or (seed, mkey) in done:
                    continue
                print(f"\n{'─' * 76}\n  [{mkey}] {label} (seed={seed})\n{'─' * 76}")
                row: dict = {"method": mkey, "label": label, "seed": seed,
                             "error": "", **pre_full}
                t0 = time.time()
                try:
                    if mkey == "ours":
                        cache_dir = sc["out"] / "track_cache"
                        est_dir = sc["out"] / "est_cache"
                        carrier_id = (f"methodcmp_{args.scenario}_s{seed}"
                                      f"_amp{AMP_REF:g}_fl{FLOOR_RATIO:g}"
                                      f"_{N_FRAMES}f_st{START_FRAME}_sp{spec_sha}")
                        exp3._frames_provider[0] = vibrated
                        exp3._carrier_id[0] = carrier_id
                        exp3._cache_dir[0] = cache_dir
                        exp3._est_cache_dir[0] = est_dir
                        m = exp3.run_one(dict(exp3.DEFAULT_CFG), dy_struct,
                                         params_gt, fps, K, dist)
                        exp3._frames_provider[0] = None
                        row.update({k: m[k] for k in METRIC_KEYS})
                        row["elapsed_s"] = float("nan")  # 缓存命中不计耗时
                    else:
                        fn = run_chen2025 if mkey == "chen2025" else run_cai2024
                        params_est = fn(vibrated)
                        row["elapsed_s"] = time.time() - t0
                        row.update(eval_params(params_est, vibrated, K, dist,
                                               dy_struct, params_gt))
                except Exception as e:
                    row["error"] = str(e)
                    exp3._frames_provider[0] = None
                writer.writerow({k: exp3._convert_numpy(row.get(k))
                                 for k in FIELDNAMES})
                fcsv.flush()
                rows.append(row)
                if row["error"]:
                    print(f"  → [失败] {row['error']}")
                else:
                    el = row.get("elapsed_s")
                    el_s = (f"{float(el):.1f}s"
                            if isinstance(el, (int, float)) and np.isfinite(el) else "缓存")
                    print(f"  → R²={_num(row, 'disp_r2'):+.4f} "
                          f"RMSE={_num(row, 'disp_rmse_mm'):.3f}mm "
                          f"Corr={_num(row, 'disp_corr'):+.4f} "
                          f"h_dyRMSE={_num(row, 'h_dy_rmse_px'):.2f}px [{el_s}]")

    analyze(rows, args.seeds, spec_sha, args.scenario)
    print(f"\n  总耗时 {(time.time() - t_all) / 60:.1f} min | 输出: {sc['out']}")


def _num(r: dict, k: str) -> float:
    v = r.get(k)
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def analyze(rows: list, seeds: list[int], spec_sha: str, scenario: str) -> None:
    sc = SCENARIOS[scenario]
    summary = {"created": datetime.now().isoformat(timespec="seconds"),
               "scenario": scenario, "spec_sha": spec_sha, "seeds": seeds,
               "methods": {}}
    print(f"\n{'=' * 86}\n  汇总（6 种子 mean±std）\n{'=' * 86}")
    for mkey, label in METHODS:
        rs = [r for r in rows if r.get("method") == mkey
              and not r.get("error") and int(r.get("seed", -1)) in seeds]
        if not rs:
            continue
        agg = {}
        for k in METRIC_KEYS + ["elapsed_s"]:
            vals = np.array([_num(r, k) for r in rs], dtype=float)
            agg[k] = (float(np.nanmean(vals)), float(np.nanstd(vals)))
        summary["methods"][mkey] = {"label": label, "n": len(rs), "metrics": agg}
        print(f"\n  [{mkey}] {label} (n={len(rs)})")
        for k in ("disp_corr", "disp_r2", "disp_rmse_mm", "disp_mae_mm",
                  "fidelity_std", "fidelity_p2p", "h_dy_rmse_px", "elapsed_s"):
            mu, sd = agg[k]
            print(f"    {k:<18} {mu:+.4f} ± {sd:.4f}")
    with open(sc["out"] / "method_comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n  [out] {sc['out'] / 'method_comparison_summary.json'}")


if __name__ == "__main__":
    main()
