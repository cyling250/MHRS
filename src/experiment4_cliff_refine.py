"""实验4：敏感参数密扫与实现间误差棒。

针对参数敏感性 OAT 中两个敏感参数（NCC 搜索余量、标靶差分能量比阈值）做密网格
扫描，用 5 个频谱实现把平台边缘钉住。误差棒为跨振动实现的离散程度（mean±std）。

复用实验3 的载体构建、结构真值、管线、缓存与评估基础设施；carrier seed 进入
缓存签名，与实验3 的结果互不干扰。每实现拟合转折点并给出跨实现统计。

用法:
  python src/experiment4_cliff_refine.py
  python src/experiment4_cliff_refine.py --list
  python src/experiment4_cliff_refine.py --seeds 7 --params ncc_search_margin --values 12 18

输出（out/135mm_static/sensitivity/refine/）:
  refine_runs.csv / refine_summary.json / fig_refine_summary.png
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
from scipy.optimize import curve_fit

import experiment3_parameter_sensitivity as e3  # 复用载体/管线/缓存/评估全套基础设施
from utils.camera import read_frames
from utils.plot import _ensure_font

_ensure_font()
plt.rcParams["axes.unicode_minus"] = False

# =========================================================================
# 精扫计划：三悬崖参数密网格（档位含实验3 已确认的坏/好边界，便于成曲线）
# =========================================================================

REFINE_SPECS = [
    {"param": "ncc_search_margin", "values": [12, 13, 14, 15, 16, 17, 18],
     "desc": "NCC 搜索余量（px）"},
    {"param": "rel_thresh", "values": [0.01, 0.015, 0.02, 0.025, 0.03, 0.05, 0.1],
     "desc": "标靶差分能量比阈值"},
]
DEFAULT_SEEDS = [42, 123, 2024, 7, 99]
R2_SAFE = 0.98
OUT_DIR = e3.OUT_DIR / "refine"


# =========================================================================
# 悬崖统计
# =========================================================================


def cliff_bracket(values: list[float], r2s: dict[float, float], dflt: float):
    """单实现悬崖区间（容忍非单调剖面）。返回 dict 或 None（全域安全）。

    rising：低值侧坏（last_bad, first_good）；falling：高值侧坏（last_good, first_bad）；
    两侧均坏（非单调/双稳态）：type="two_sided"，两侧区间都给出。
    """
    bad = [v for v in values if r2s[v] < R2_SAFE]
    good = [v for v in values if r2s[v] >= R2_SAFE]
    if not bad:
        return None
    if not good:
        return {"type": "all_bad"}
    low_bad = [v for v in bad if v < dflt]
    high_bad = [v for v in bad if v > dflt]
    out: dict = {"type": ("two_sided" if low_bad and high_bad else
                          "rising" if low_bad else "falling")}
    if low_bad:
        lb = max(low_bad)
        fg = min([v for v in good if v > lb], default=None)
        out["low"] = (lb, fg)
    if high_bad:
        fb = min(high_bad)
        lg = max([v for v in good if v < fb], default=None)
        out["high"] = (lg, fb)
    return out


def four_pl(x, a, b, c, d):
    """四参数 logistic（剂量-响应）：y = d + (a-d)/(1+(x/c)^b)。"""
    return d + (a - d) / (1.0 + np.power(x / c, b))


def fit_midpoint(values: list[float], mean_r2: np.ndarray):
    """4PL 拟合 mean 曲线 → 转折中点 c；失败返回 None。"""
    try:
        lo, hi = float(min(values)), float(max(values))
        p0 = [float(np.nanmin(mean_r2)), 10.0, (lo + hi) / 2, float(np.nanmax(mean_r2))]
        bounds = ([-2, 0.1, lo, -0.5], [2, 500, hi, 1.1])
        popt, _ = curve_fit(four_pl, np.array(values, dtype=float), mean_r2,
                            p0=p0, bounds=bounds, maxfev=20000)
        return float(popt[2])
    except Exception:
        return None


# =========================================================================
# 主实验
# =========================================================================


def main() -> None:
    ap = argparse.ArgumentParser(description="实验4：悬崖参数精扫 + 真实误差棒（振动实现重复）")
    ap.add_argument("--frames", type=int, default=e3.N_FRAMES,
                    help="载体窗口帧数（默认跟随实验3 常量）")
    ap.add_argument("--start", type=int, default=e3.START_FRAME,
                    help="起始帧")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS,
                    help="振动实现 seed 列表（误差棒的 n）")
    ap.add_argument("--params", type=str, nargs="*", default=None,
                    help="只扫这些参数（默认全部 REFINE_SPECS）")
    ap.add_argument("--values", type=float, nargs="*", default=None,
                    help="与 --params 配合：只扫这些档位（烟雾用）")
    ap.add_argument("--list", action="store_true", help="仅打印扫描计划")
    ap.add_argument("--fresh", action="store_true", help="忽略已有 refine_runs.csv 全量重跑")
    args = ap.parse_args()

    e3.N_FRAMES, e3.START_FRAME = args.frames, args.start

    specs = [s for s in REFINE_SPECS if args.params is None or s["param"] in args.params]
    if args.params:
        known = {s["param"] for s in REFINE_SPECS}
        bad = set(args.params) - known
        if bad:
            raise SystemExit(f"未知参数: {bad}（可选: {sorted(known)}）")
    if args.values:
        for s in specs:
            s["values"] = [v for v in s["values"] if any(abs(v - x) < 1e-9 for x in args.values)]
    n_runs = sum(len(s["values"]) for s in specs) * len(args.seeds)
    if args.list:
        for s in specs:
            print(f"  {s['param']:18s} 档位={s['values']}  # {s['desc']}")
        print(f"\n  {len(specs)} 参数 × 档位 × {len(args.seeds)} 实现 = {n_runs} 次评估"
              f"（轨迹缓存按实现/参数组合复用）")
        return

    print("=" * 78)
    print("  实验4：悬崖参数精扫 + 真实误差棒（振动实现重复）")
    print(f"  实现={args.seeds} | {len(specs)} 参数共 {n_runs} 次评估")
    print("=" * 78)
    t0 = time.time()
    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = e3.OUT_DIR / "track_cache"  # 与实验3 共享（按签名自动区分）

    # ---- 数据与结构真值（与实验3 完全同口径，缓存命中）----
    frames_raw, fps = read_frames(e3.VIDEO_PATH, e3.N_FRAMES, start_frame=e3.START_FRAME)
    K, dist = e3._load_calibration(e3.CALIB_PATH)
    dy_struct = e3.load_struct_truth(frames_raw, K, dist, e3.OUT_DIR,
                                     e3.N_FRAMES, e3.START_FRAME)
    spec_sha = e3._spectrum_sha(e3.SPECTRUM_NPZ)

    csv_path = out_dir / "refine_runs.csv"
    fieldnames = ["param", "value", "carrier_seed", "carrier_id"] \
        + e3.ALL_NUMERIC + e3.DIAG_KEYS
    done: set[tuple] = set()
    rows: list[dict] = []
    if csv_path.exists() and not args.fresh:
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                for k in e3.ALL_NUMERIC:
                    if r.get(k) not in (None, ""):
                        r[k] = float(r[k])
                rows.append(r)
                done.add((r["param"], float(r["value"]), int(r["carrier_seed"])))
        if rows:
            print(f"  [续跑] 已有 {len(rows)} 条记录，跳过已完成组合")

    n_total = n_runs
    n_done = 0
    with open(csv_path, "a", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
        if fcsv.tell() == 0:
            writer.writeheader()
        for seed in args.seeds:
            carrier_id = (f"s{seed}_a{e3.AMP_SCALE}_f{e3.FLOOR_RATIO}"
                          f"_{e3.N_FRAMES}f_st{e3.START_FRAME}_sp{spec_sha}")
            carrier = e3.build_carrier(frames_raw, K, fps, seed,
                                       e3.AMP_SCALE, e3.FLOOR_RATIO)
            # 注入实验3 运行期上下文（其缓存与 run_one 依赖）
            e3._frames_provider[0] = carrier["vibrated"]
            e3._carrier_id[0] = carrier_id
            e3._cache_dir[0] = cache_dir
            e3._est_cache_dir[0] = cache_dir
            for spec in specs:
                param, values = spec["param"], spec["values"]
                print(f"\n{'─' * 70}\n  实现 seed={seed} | 参数 {param}"
                      f"（默认 {e3.DEFAULT_CFG[param]}）\n{'─' * 70}")
                for v in values:
                    n_done += 1
                    if (param, float(v), seed) in done:
                        print(f"  [{n_done}/{n_total}] {param}={v} impl={seed}  [已缓存，跳过]")
                        continue
                    cfg = dict(e3.DEFAULT_CFG)
                    cfg[param] = v
                    print(f"  [{n_done}/{n_total}] {param}={v} impl={seed}")
                    try:
                        m = e3.run_one(cfg, dy_struct, carrier["params_gt"], fps, K, dist)
                    except Exception as exc:
                        print(f"      [失败] {exc}")
                        continue
                    row = {"param": param, "value": v, "carrier_seed": seed,
                           "carrier_id": carrier_id, **m}
                    writer.writerow({k: e3._convert_numpy(row.get(k)) for k in fieldnames})
                    fcsv.flush()
                    rows.append(row)

    if not rows:
        print("\n[错误] 无有效结果")
        return

    # ---- 悬崖统计与汇总 ----
    summary = {"experiment": "实验4：悬崖参数精扫（振动实现重复，真实误差棒）",
               "created": datetime.now().isoformat(timespec="seconds"),
               "r2_safe": R2_SAFE, "seeds": args.seeds,
               "window": {"frames": int(e3.N_FRAMES), "start": int(e3.START_FRAME)},
               "n_realizations": len(args.seeds),
               "error_bar": "±1 std 跨振动实现（同频谱不同随机相位）", "params": []}
    fig, axes = plt.subplots(1, len(specs), figsize=(5.6 * len(specs), 4.8), squeeze=False)
    for c, spec in enumerate(specs):
        param = spec["param"]
        dflt = e3.DEFAULT_CFG[param]
        sub = [r for r in rows if r["param"] == param]
        values = sorted({float(r["value"]) for r in sub})
        per_seed = {s: {} for s in args.seeds}
        for r in sub:
            per_seed[int(r["carrier_seed"])][float(r["value"])] = r
        curves = np.full((len(args.seeds), len(values)), np.nan)
        for i, s in enumerate(args.seeds):
            for j, v in enumerate(values):
                if v in per_seed[s] and per_seed[s][v].get("disp_r2") != "":
                    curves[i, j] = float(per_seed[s][v]["disp_r2"])
        mean = np.nanmean(curves, axis=0)
        std = np.nanstd(curves, axis=0)

        # 每实现悬崖 + 跨实现聚合
        cliffs, mids = [], []
        for i, s in enumerate(args.seeds):
            r2s = {v: curves[i, j] for j, v in enumerate(values) if np.isfinite(curves[i, j])}
            if len(r2s) < len(values):
                continue
            br = cliff_bracket(values, r2s, dflt)
            if br is None:
                cliffs.append({"seed": s, "cliff": "none_safe_everywhere"})
            elif br.get("type") == "all_bad":
                cliffs.append({"seed": s, "cliff": "all_bad"})
            else:
                entry: dict = {"seed": s, "type": br["type"]}
                for side in ("low", "high"):
                    if side in br:
                        a, b_ = br[side]
                        entry[side] = {"a": a, "b": b_,
                                       "midpoint": (a + b_) / 2 if None not in (a, b_) else None}
                        if entry[side]["midpoint"] is not None:
                            mids.append(entry[side]["midpoint"])
                cliffs.append(entry)
        mid4pl = fit_midpoint(values, mean)
        cliff_stat = ({"n": len(mids),
                       "midpoint_mean": float(np.mean(mids)) if mids else None,
                       "midpoint_std": float(np.std(mids)) if mids else None,
                       "margin_to_default": (dflt - float(np.mean(mids))) if mids else None,
                       "fourpl_midpoint": mid4pl} if mids
                      else {"n": 0, "note": "扫描范围内无悬崖或数据不全"})
        summary["params"].append({
            "param": param, "default": dflt, "values": values,
            "mean_r2": mean.tolist(), "std_r2": std.tolist(),
            "cliffs": cliffs, "cliff_stat": cliff_stat})
        print(f"\n  [{param}] 悬崖统计: {cliff_stat}")

        # ---- 生信风图：spaghetti + 缎带 + 悬崖带 + 默认星标 ----
        ax = axes[0][c]
        for i in range(curves.shape[0]):
            ax.plot(values, curves[i], color="#B0B7BF", lw=0.7, zorder=1)
        ax.fill_between(values, mean - std, mean + std, color="#2E86AB", alpha=0.25,
                        label=f"±1 std (n={len(args.seeds)} 实现)", zorder=2)
        ax.plot(values, mean, color="#2E86AB", lw=2.0, marker="o", ms=4, zorder=3)
        ax.axvline(dflt, color="#7D3C98", ls=":", lw=1.3, zorder=2)
        if dflt in values and np.isfinite(mean[values.index(dflt)]):
            ax.plot([dflt], [mean[values.index(dflt)]], marker="*", ms=15,
                    color="#7D3C98", zorder=4, ls="none")
        if mids:
            lo, hi = min(mids), max(mids)
            ax.axvspan(lo, hi, color="#E74C3C", alpha=0.12, zorder=0)
            ax.annotate(f"悬崖中点 {np.mean(mids):.3g}±{np.std(mids):.3g}",
                        (np.mean(mids), ax.get_ylim()[0]), xytext=(4, 8),
                        textcoords="offset points", fontsize=8, color="#E74C3C")
        ax.set_xlabel(param)
        ax.set_ylabel("结构位移 R^2" if c == 0 else "")
        ax.set_title(param, fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("敏感参数密扫：同频谱 K 套振动实现（细线）+ mean±std 缎带；★=默认档，红带=转折区间",
                 fontsize=11, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_dir / "fig_refine_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    with open(out_dir / "refine_summary.json", "w", encoding="utf-8") as f:
        json.dump(e3._convert_numpy(summary), f, indent=2, ensure_ascii=False)
    print(f"\n  [保存] {csv_path}\n  [保存] {out_dir / 'refine_summary.json'}")
    print(f"  [保存] {out_dir / 'fig_refine_summary.png'}")
    print(f"\n  总耗时 {(time.time() - t0) / 60:.1f} min | 输出: {out_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
