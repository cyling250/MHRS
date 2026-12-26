# -*- coding: utf-8 -*-
"""真实相机运动视频上的三方法对比（135mm_motion，兼顾 50mm_motion）。

与 experiment10_method_comparison（静态底帧 + 合成载体）互补：本脚本在**未注入、
未加扰动的真实相机运动视频**上运行三个方法，用同一加速度参考、同一分析窗、
同一指标（utils/sensor_eval.compare_fixed_shift，与 motion_verify 同口径）。

方法与输出约定：
  · ours    ：复用 shift_estimator 完整管线在该视频上的 dy_series（--assume-aligned
              权威 θ 口径），中值滤波后过 compare_fixed_shift——与 focal_motion_verify
              完全一致，不重跑管线；
  · raw     ：未校正基线（标靶位移直接对传感器），作为"发散/有效"的分界参照；
  · chen2025：experiment10.run_chen2025（ECC 仿射，静态模板），超参数与静态场景
              完全一致（win 360×270、margin 72、eps 1e-6、100 iter）；
  · cai2024 ：experiment10.run_cai2024（SIFT congealing，Q=10、iters=3、nfeatures
              2000），超参数与静态场景完全一致。
  · chen/cai 的帧序列经 FrameStream 惰性逐帧读取（5994 帧 1080p 无法整段驻留内存）；
    校正评估采用等价解析路径：把逐帧检测到的标靶角点过 H_i^{-1} 再 PnP（与"整帧
    warp 后重新 PnP"同口径，且少引入一次重采样插值噪声）。

结果分类（写入 summary，规则见 README）：
  valid       指标有限且 RMSE 低于未校正基线；
  diverged    指标有限但不低于未校正基线（有输出但发散）；
  no_estimate 单应结构性退化（逐帧参数 ≈ 恒等阵或逐帧沿用上一帧占 90% 以上）。

用法：
  python scripts/compare_real_motion_methods.py --scenario 135mm_motion [--methods all]
  python scripts/compare_real_motion_methods.py --scenario 50mm_motion

输出：out/<场景>/method_comparison/{real_motion_comparison_runs.csv,
real_motion_comparison_summary.json, trajectories.npz, README.md}
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy import signal as sp_signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import experiment3_parameter_sensitivity as exp3
import experiment10_method_comparison as exp10
from core.aruco import MARKER_SIZE_MM, TARGET_ID
from core.stabilization import params_to_homography
from utils.sensor_eval import compare_fixed_shift
from utils.sensor_calibrate import load_accelerometer, preprocess_acc_mv

exp3._ensure_font()

METRIC_KEYS = ["disp_corr", "disp_r2", "disp_rmse_mm", "disp_mae_mm",
               "disp_maxerr_mm", "disp_bias_mm", "disp_std_ratio",
               "disp_p2p_ratio", "fidelity_std", "fidelity_p2p"]
STR_COLS = ["scenario", "method", "outcome", "note"]
NUM_COLS = METRIC_KEYS + ["n_frames", "start_frame", "elapsed_s"]
FIELDNAMES = STR_COLS + NUM_COLS
METHODS = ["raw", "ours", "chen2025", "cai2024"]

SCENARIOS = {
    "135mm_motion": dict(
        video=PROJECT_ROOT / "res" / "cut" / "135mm_motion.mov",
        calib=PROJECT_ROOT / "out" / "calib" / "135mm_calib.json",
        accel=PROJECT_ROOT / "res" / "acc" / "processed" / "135_prep.csv",
        shift_dir=PROJECT_ROOT / "out" / "135mm_motion" / "shift_estimate",
        start=697, n=5994,
    ),
    "50mm_motion": dict(
        video=PROJECT_ROOT / "res" / "cut" / "50mm_motion.mov",
        calib=PROJECT_ROOT / "out" / "calib" / "50mm_calib.json",
        accel=PROJECT_ROOT / "res" / "acc" / "processed" / "50_prep.csv",
        shift_dir=PROJECT_ROOT / "out" / "50mm_motion" / "shift_estimate",
        start=695, n=5994,
    ),
}


class FrameStream:
    """惰性逐帧灰度读取器：实现 .shape 与 [i] 的鸭子类型接口，
    供 run_chen2025 / run_cai2024 / detect 类函数顺序访问，不整段驻留内存。
    仅支持从头到尾的单次顺序访问；帧缓存量 = max 前向跨度（chen2025 为 1，
    cai2024 的 SIFT 扫描亦为顺序）。"""

    def __init__(self, video: Path, start: int, n: int):
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise FileNotFoundError(f"无法打开视频：{video}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if start + n > total:
            cap.release()
            raise ValueError(f"窗口越界：start={start} n={n} 总帧数={total}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        self._cap, self._i, self._n = cap, 0, n
        ok, frame = cap.read()
        if not ok:
            cap.release()
            raise ValueError("首帧读取失败")
        self._cur = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = self._cur.shape
        self.shape = (n, h, w)

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: int):
        if i < 0 or i >= self._n:
            raise IndexError(i)
        if i < self._i:
            raise RuntimeError("FrameStream 仅支持顺序前向访问")
        while self._i < i:
            ok, frame = self._cap.read()
            if not ok:
                raise IOError(f"第 {i} 帧读取失败")
            self._cur = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            self._i += 1
        return self._cur

    def close(self) -> None:
        self._cap.release()


def axis_displacement(tvec: np.ndarray, axis: int) -> np.ndarray:
    """沿测量轴的位移（相对首帧），中值滤波与全管线同口径。"""
    d = tvec[:, axis] - tvec[0, axis]
    return sp_signal.medfilt(d, kernel_size=exp3.MEDFILT_K)


def eval_params_real(params_est: np.ndarray, corners: np.ndarray,
                     det_idx: np.ndarray, k: np.ndarray, dist: np.ndarray,
                     axis: int) -> tuple[np.ndarray, dict]:
    """等价解析校正：逐帧检出角点过 H_i^{-1} → PnP → 测量轴位移 → 插值补未检出帧。"""
    Hs = params_to_homography(params_est)
    half = MARKER_SIZE_MM / 2.0
    obj = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0],
                    [-half, -half, 0]], dtype=np.float32)
    n = Hs.shape[0]
    idxs_arr, tvs_arr = det_idx, []
    for j, i in enumerate(idxs_arr):
        c = corners[j].reshape(4, 2)
        ph = np.column_stack([c, np.ones(4)])
        cw = (Hs[i] @ ph.T).T
        ok = cw[:, 2] > 1e-8
        if not ok.all():
            tvs_arr.append(np.full(3, np.nan))
            continue
        c2 = (cw[:, :2] / cw[:, 2:3]).astype(np.float32)
        ret, _, tvec = cv2.solvePnP(obj, c2, k, dist,
                                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
        tvs_arr.append(tvec.flatten() if ret else np.full(3, np.nan))
    tvs_arr = np.asarray(tvs_arr, dtype=float)
    good = ~np.isnan(tvs_arr).any(axis=1)
    if good.sum() < 2:
        raise ValueError("校正后 PnP 有效帧不足 2")
    grid = np.arange(n)
    tvec = np.column_stack([np.interp(grid, idxs_arr[good], tvs_arr[good, a])
                            for a in range(3)])
    d = axis_displacement(tvec, axis)
    # 诊断：恒等阵占比与逐帧沿用占比（结构性退化判据）
    ident = 0
    reused = 0
    p8 = params_est
    for i in range(1, n):
        if np.allclose(p8[i], p8[i - 1], atol=1e-12):
            reused += 1
        if np.allclose(p8[i], [1, 0, 0, 0, 1, 0, 0, 0], atol=1e-9):
            ident += 1
    diag = {"identity_frames": ident, "reused_prev_frames": reused,
            "n_frames": int(n)}
    return d, diag


def detect_corners_full(stream, k, dist) -> tuple[np.ndarray, np.ndarray]:
    """逐帧角点（仅检出帧），返回 (角点数组, 检出帧索引)。"""
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
        cv2.aruco.DetectorParameters())
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners, idxs = [], []
    for i in range(stream.shape[0]):
        g = stream[i]
        corners_list, ids, _ = detector.detectMarkers(g)
        if ids is None or TARGET_ID not in ids.flatten():
            continue
        j = int(np.where(ids.flatten() == TARGET_ID)[0][0])
        refined = cv2.cornerSubPix(
            g, corners_list[j].reshape(-1, 1, 2).astype(np.float32),
            (5, 5), (-1, -1), crit)
        corners.append(refined.reshape(4, 2))
        idxs.append(i)
    if not idxs:
        raise ValueError("整段未检测到标靶")
    return np.asarray(corners), np.asarray(idxs, dtype=int)


def metrics_row(dy_med: np.ndarray, fps: float, t_csv, acc_mv_f,
                shift_s: float, sign: float, start: int) -> dict:
    m = compare_fixed_shift(dy_med, fps, t_csv, acc_mv_f, shift_s, sign,
                            start_frame=start)
    return {kk: float(m[kk]) for kk in METRIC_KEYS if kk in m}, m


def classify(dy_med: np.ndarray, m: dict, rmse_raw: float,
             diag: dict | None) -> str:
    rmse = float(m.get("disp_rmse_mm", np.nan))
    if not np.isfinite(rmse):
        return "no_estimate"
    if diag and (diag["identity_frames"] + diag["reused_prev_frames"]) >= 0.9 * diag["n_frames"]:
        return "no_estimate"
    return "valid" if rmse < rmse_raw else "diverged"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="真实运动视频三方法对比（同一参考/窗口/指标）")
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="135mm_motion")
    ap.add_argument("--methods", nargs="+", choices=METHODS + ["all"],
                    default=["all"])
    args = ap.parse_args()
    sc = SCENARIOS[args.scenario]
    want = METHODS if "all" in args.methods else args.methods
    out_dir = PROJECT_ROOT / "out" / args.scenario / "method_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "real_motion_comparison_runs.csv"

    print("=" * 86)
    print(f"  真实运动对比 [{args.scenario}] 帧{sc['start']}+{sc['n']} "
          f"methods={want}")
    print("=" * 86)
    k, dist = exp3._load_calibration(sc["calib"])
    t_csv, acc_mv = load_accelerometer(sc["accel"])
    acc_mv_f = preprocess_acc_mv(acc_mv, 1.0 / np.mean(np.diff(t_csv)))
    shift_info = json.loads(
        (sc["shift_dir"] / "shift_params.json").read_text(encoding="utf-8"))
    shift_s, sign = float(shift_info["shift_s"]), float(shift_info["sign"])
    fps = float(shift_info["fps"])
    start = sc["start"]

    rows: list[dict] = []
    done: set = set()
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(r)
                done.add(r["method"])
        if done:
            print(f"  [续跑] 已有 {len(done)} 方法结果，跳过 {sorted(done)}")

    traj = {}
    t_all = time.time()
    rmse_raw = float("nan")

    # ---- raw / chen / cai 共享一遍标靶角点检测 ----
    need_corners = any(m in want and m not in done
                       for m in ("raw", "chen2025", "cai2024"))
    corners = det_idx = None
    if need_corners:
        t0 = time.time()
        stream = FrameStream(sc["video"], start, sc["n"])
        corners, det_idx = detect_corners_full(stream, k, dist)
        stream.close()
        print(f"  [标靶] 检出 {len(det_idx)}/{sc['n']} 帧 "
              f"({time.time() - t0:.1f}s)")

    with open(csv_path, "a", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=FIELDNAMES)
        if fcsv.tell() == 0:
            writer.writeheader()

        def emit(method: str, dy_med: np.ndarray, diag: dict | None,
                 elapsed: float, note: str = "") -> None:
            nonlocal rmse_raw
            m, full = metrics_row(dy_med, fps, t_csv, acc_mv_f, shift_s,
                                  sign, start)
            if method == "raw":
                rmse_raw = m["disp_rmse_mm"]
                outcome = "baseline"
            else:
                outcome = classify(dy_med, m, rmse_raw, diag)
            row = {"scenario": args.scenario, "method": method,
                   "outcome": outcome, "note": note,
                   "n_frames": sc["n"], "start_frame": start,
                   "elapsed_s": elapsed,
                   **{kk: m.get(kk, float("nan")) for kk in METRIC_KEYS}}
            writer.writerow({kk: row[kk] for kk in FIELDNAMES})
            fcsv.flush()
            rows.append(row)
            traj[method] = dy_med
            np.savez_compressed(out_dir / "trajectories.npz", **{
                kk: vv for kk, vv in traj.items()})
            print(f"  [{method:<8}] {outcome:<11} "
                  f"Corr={m['disp_corr']:+.4f} R²={m['disp_r2']:+.4f} "
                  f"RMSE={m['disp_rmse_mm']:.3f}mm "
                  f"std比={m['disp_std_ratio']:.3f} [{elapsed:.1f}s]")

        if "raw" in want and "raw" not in done:
            t0 = time.time()
            tvec = np.zeros((sc["n"], 3), dtype=np.float64)
            grid = np.arange(sc["n"])
            tvs = _pnp_tvecs(corners, k, dist)
            for a in range(3):
                tvec[:, a] = np.interp(grid, det_idx, tvs[:, a])
            emit("raw", axis_displacement(tvec, exp3.VIB_AXIS), None,
                 time.time() - t0, "未校正标靶位移")

        if "ours" in want and "ours" not in done:
            t0 = time.time()
            d = np.load(str(sc["shift_dir"] / "dy_series.npz"))
            dy_corr = d["dy_corr"]
            dy_med = sp_signal.medfilt(dy_corr, kernel_size=exp3.MEDFILT_K)
            emit("ours", dy_med, None, time.time() - t0,
                 "shift_estimator 完整管线 dy_series（权威 θ）")

        if "chen2025" in want and "chen2025" not in done:
            t0 = time.time()
            stream = FrameStream(sc["video"], start, sc["n"])
            params = exp10.run_chen2025(stream)
            stream.close()
            dy, diag = eval_params_real(params, corners, det_idx, k, dist,
                                        exp3.VIB_AXIS)
            emit("chen2025", dy, diag, time.time() - t0,
                 "ECC 仿射静态模板（与静态场景同超参数）")

        if "cai2024" in want and "cai2024" not in done:
            t0 = time.time()
            stream = FrameStream(sc["video"], start, sc["n"])
            params = exp10.run_cai2024(stream)
            stream.close()
            dy, diag = eval_params_real(params, corners, det_idx, k, dist,
                                        exp3.VIB_AXIS)
            emit("cai2024", dy, diag, time.time() - t0,
                 "SIFT congealing（与静态场景同超参数）")

    summarize(args.scenario, out_dir, rows, sc, shift_info, want)
    print(f"  总耗时 {(time.time() - t_all) / 60:.1f} min | 输出: {out_dir}")


def _pnp_tvecs(corners: np.ndarray, k, dist) -> np.ndarray:
    """对检出帧逐帧 PnP，返回 (n_det, 3) 平移（供 raw 轨迹插值）。"""
    half = MARKER_SIZE_MM / 2.0
    obj = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0],
                    [-half, -half, 0]], dtype=np.float32)
    out = []
    for c in corners:
        ret, _, tvec = cv2.solvePnP(obj, c.astype(np.float32), k, dist,
                                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
        out.append(tvec.flatten() if ret else np.full(3, np.nan))
    return np.asarray(out)


def summarize(scenario: str, out_dir: Path, rows: list, sc: dict,
              shift_info: dict, want: list) -> None:
    summary = {"created": datetime.now().isoformat(timespec="seconds"),
               "scenario": scenario, "window": {"start": sc["start"],
                                                "n_frames": sc["n"]},
               "shift_s": shift_info["shift_s"], "sign": shift_info["sign"],
               "fps": shift_info["fps"],
               "vib_axis": exp3.VIB_AXIS,
               "evaluator": "utils/sensor_eval.compare_fixed_shift",
               "outcome_rules": {
                   "baseline": "未校正标靶位移（分界参照）",
                   "valid": "指标有限且 RMSE < 未校正基线",
                   "diverged": "指标有限但不低于未校正基线",
                   "no_estimate": "单应结构性退化（恒等阵或沿用上一帧 ≥90%）"},
               "methods": {}}
    for r in rows:
        summary["methods"][r["method"]] = {
            kk: r[kk] for kk in ("outcome", "note") + tuple(NUM_COLS[2:])}
    with open(out_dir / "real_motion_comparison_summary.json", "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    readme = [
        f"# 真实运动对比 — {scenario}",
        "",
        f"- 生成：{summary['created']}；窗口：帧 {sc['start']} 起 {sc['n']} 帧",
        f"- 时间对齐：shift_s={shift_info['shift_s']:.4f}s sign={shift_info['sign']:+.0f}"
        f"（out/{scenario}/shift_estimate/shift_params.json 权威 θ）",
        "- 评估：utils/sensor_eval.compare_fixed_shift（与 motion_verify 同口径），",
        "  参考位移 res/acc/processed/<键>_prep.csv（线性去趋势+LP10，k=0.002045）",
        "- 代码路径：scripts/compare_real_motion_methods.py（本 README 的产出生成器）；",
        "  chen2025/cai2024 复用 src/experiment10_method_comparison.py 的 run_chen2025 /",
        "  run_cai2024，超参数与静态场景一致；ours 复用 shift_estimator 的 dy_series。",
        "- 校正评估为等价解析路径：标靶角点过 H_i^{-1} 再 PnP（见脚本 docstring）。",
        "- 结果分类规则见 real_motion_comparison_summary.json 的 outcome_rules。",
        "",
        "| method | outcome | Corr | R² | RMSE (mm) |",
        "|---|---|---:|---:|---:|",
    ]
    for r in rows:
        readme.append(
            f"| {r['method']} | {r['outcome']} | {float(r['disp_corr']):+.4f} | "
            f"{float(r['disp_r2']):+.4f} | {float(r['disp_rmse_mm']):.3f} |")
    (out_dir / "README.md").write_text("\n".join(readme) + "\n",
                                       encoding="utf-8")
    print(f"[out] {out_dir}")


if __name__ == "__main__":
    main()
