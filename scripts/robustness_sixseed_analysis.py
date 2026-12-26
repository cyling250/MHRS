"""六种子鲁棒性汇总：把多轮运行结果聚合为每档 mean±SD、k/6 通过率与结论。

输入：out/135mm_static/robustness/robustness_runs.csv（experiment8_robustness.py 产出）
输出：sixseed_summary.json（每档 mean±SD、k/6、判定）+ 控制台报告
口径：np.std 总体标准差；单次实现通过判据为 R²>0.9 且 RMSE<2.5 mm；
      6/6 通过、0/6 失败、1–5/6 混合，不强行二分。
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "135mm_static" / "robustness"
CSV = OUT / "robustness_runs.csv"
SEEDS = [5, 42, 123, 2024, 7, 99]
AXES = {
    "light": ["low_03", "low_05", "low_08", "normal", "high_13", "side"],
    "noise": ["n0", "n2", "n5", "n10", "n20"],
    "amp": ["amp0.1", "amp0.25", "amp0.5", "amp0.75", "amp1", "amp1.5", "amp2"],
    "blur": ["exp2", "exp3", "exp5", "low05_exp3", "low03_exp3"],
}


def main():
    rows = list(csv.DictReader(open(CSV, newline="", encoding="utf-8")))
    data = [r for r in rows if r.get("axis")]
    print(f"数据行: {len(data)}（预期 138）")
    if len(data) != 138:
        print("行数不符，中止")
        sys.exit(1)

    # 每档 6 种子齐全、无 error、n>=6
    by = defaultdict(dict)
    for r in data:
        by[(r["axis"], r["key"])][int(r["seed"])] = r

    summary = {"created": str(np.datetime64("now")), "seeds": SEEDS,
               "pass_rule": "R2>0.9 and RMSE<2.5 mm per realization",
               "settings": {}}
    report = []
    for axis, keys in AXES.items():
        for key in keys:
            d = by[(axis, key)]
            missing = [s for s in SEEDS if s not in d]
            if missing:
                print(f"[缺] {axis}/{key} 缺种子 {missing}")
                sys.exit(1)
            # 失败实现（error 非空）= 该载体未产出有效校正，计为未通过；诊断入档
            failures = {str(s): d[s].get("error", "")[:80] for s in SEEDS
                        if d[s].get("error", "")}
            rmse = np.array([float(d[s]["disp_rmse_mm"]) if not d[s].get("error") else np.nan
                             for s in SEEDS])
            r2 = np.array([float(d[s]["disp_r2"]) if not d[s].get("error") else np.nan
                           for s in SEEDS])
            ok = ~np.isnan(rmse)
            k = int(np.sum(ok & (r2 > 0.9) & (rmse < 2.5)))
            if k == 6:
                verdict = "pass"
            elif k == 0:
                verdict = "fail"
            else:
                verdict = "mixed"
            entry = {
                "axis": axis, "key": key,
                "rmse_mean": float(np.nanmean(rmse)), "rmse_sd": float(np.nanstd(rmse)),
                "r2_mean": float(np.nanmean(r2)), "r2_sd": float(np.nanstd(r2)),
                "n_valid": int(ok.sum()), "failures": failures,
                "k_pass": k, "verdict": verdict,
                "rmse_per_seed": {str(s): (float(d[s]["disp_rmse_mm"]) if not d[s].get("error") else None)
                                  for s in SEEDS},
            }
            summary["settings"][f"{axis}/{key}"] = entry
            report.append(f"{axis}/{key:<12} RMSE {entry['rmse_mean']:7.3f}±{entry['rmse_sd']:6.3f} mm  "
                          f"R² {entry['r2_mean']:+7.3f}  通过 {k}/6 (n={entry['n_valid']})  {verdict}"
                          + (f"  [失败: {failures}]" if failures else ""))

    (OUT / "sixseed_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(report))
    print(f"\n[out] {OUT / 'sixseed_summary.json'}")

    # 边界判定草稿（供正文改写参考，不直接写稿）
    print("\n== 边界草稿（六种子口径）==")
    for axis in AXES:
        st = [summary["settings"][f"{axis}/{k}"] for k in AXES[axis]]
        full = [s for s in st if s["verdict"] == "pass"]
        print(f"{axis}: 全过档 {[s['key'] for s in full]}；"
              f"最大 RMSE 均值 {max(s['rmse_mean'] for s in full):.3f} mm"
              if full else f"{axis}: 无全过档")


if __name__ == "__main__":
    main()
