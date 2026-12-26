"""命令行棋盘格相机标定工具（基于 src/utils/calibrate.py 的 CameraCalibrator）。

标定板固定为 10x7 内角点棋盘格，不做尺寸探测。
标定流程：
  1. 全视频逐段扫描，优先用 findChessboardCornersSB（OpenCV 亚像素检测，精度高），
     失败则回退经典 findChessboardCorners + cornerSubPix；
  2. 姿态最远点采样选 n_select 帧（覆盖多角度/位置）；
  3. calibrateCamera(CALIB_USE_LU) 初标 → 逐帧重投影误差计算 →
     迭代剔除误差 > 2×中位数的坏帧并重标（最多 8 轮），避免坏帧污染内参。

用法：
  # 自动扫描 res/cut/*_calib.mov 并逐组标定（固定 10x7 棋盘格）
  python scripts/calibrate_cli.py

  # 指定单个视频
  python scripts/calibrate_cli.py res/cut/135mm_calib.mov --out res/calib

  # 自定义棋盘格（一般无需修改）
  python scripts/calibrate_cli.py res/cut/24mm_calib.mov --board-size 10x7

参数：
  paths            视频文件或目录；缺省自动扫描 <ROOT>/res/cut/*_calib.mov
  --board-size     棋盘格内角点数 "列x行"，默认 10x7
  --square-size    方格边长 mm（不影响内参 K，仅影响尺度恢复），默认 20
  --out            标定 JSON 输出目录，默认 <ROOT>/res/calib
  --frame-interval 扫描帧间隔，默认 30
  --max-frames     候选帧上限，默认 300
  --n-select       姿态分散选取帧数，默认 150
  --no-cache       忽略已有缓存强制重标

依赖：opencv-python(>=4.5.4 以获得 SB 检测), numpy, rich
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np

from utils.calibrate import CameraCalibrator

DEFAULT_BOARD = (10, 7)  # 唯一棋盘格：10 列 x 7 行 内角点
MIN_FRAMES = 5           # 有效帧数下限
REPROJ_GOOD = 0.3        # 优
REPROJ_OK = 0.6          # 良
REPROJ_POOR = 1.0        # 差

SUB_PIX_CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)


def build_objp(board_size: tuple[int, int], square_size: float) -> np.ndarray:
    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    objp[:, :2] = (
        np.mgrid[0 : board_size[0], 0 : board_size[1]].T.reshape(-1, 2) * square_size
    )
    return objp


def detect_board(gray: np.ndarray, board_size: tuple[int, int]) -> tuple[bool, np.ndarray | None]:
    """检测棋盘格角点：优先 findChessboardCornersSB（亚像素更准），失败回退经典法+cornerSubPix。"""
    try:
        ok, corners = cv2.findChessboardCornersSB(gray, board_size)
        if ok:
            return True, corners
    except cv2.error:
        pass
    ok, corners = cv2.findChessboardCorners(
        gray,
        board_size,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if ok:
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUB_PIX_CRIT)
    return ok, corners


def calibrate_with_outlier_rejection(
    obj_points: list[np.ndarray],
    img_points: list[np.ndarray],
    size: tuple[int, int],
    fix_pp: bool = False,
    fix_aspect: bool = False,
    max_iter: int = 8,
) -> tuple[np.ndarray, np.ndarray, float, list[float], int]:
    """初标 + 迭代剔除逐帧重投影误差过大的坏帧。

    fix_pp      : 固定主点在图像中心（姿态覆盖不足导致主点漂移时使用）
    fix_aspect  : 固定 fx=fy（方形像素）

    Returns
    -------
    (K, dist, rms, per_image_rms, n_kept)
    """
    w, h = size
    flags = cv2.CALIB_USE_LU
    if fix_pp:
        flags |= cv2.CALIB_FIX_PRINCIPAL_POINT
    if fix_aspect:
        flags |= cv2.CALIB_FIX_ASPECT_RATIO
    # 初始内参：f 取像素尺寸量级，PP 置于画面中心（FIX_* 场景下作为固定值/比例基准）
    f0 = float(max(w, h))
    init_k = np.array([[f0, 0, w / 2.0], [0, f0, h / 2.0], [0, 0, 1]], dtype=np.float64)

    obj = list(obj_points)
    img = list(img_points)
    errs_all = []
    for _ in range(max_iter):
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            obj, img, size, init_k, None, flags=flags
        )
        errs = []
        for i in range(len(obj)):
            proj, _ = cv2.projectPoints(obj[i], rvecs[i], tvecs[i], mtx, dist)
            e = float(
                np.sqrt(np.mean(np.sum((img[i].reshape(-1, 2) - proj.reshape(-1, 2)) ** 2, axis=1)))
            )
            errs.append(e)
        errs = np.asarray(errs)
        med = float(np.median(errs))
        keep = errs <= max(2.0 * med, 0.15)
        errs_all = errs
        if keep.sum() == len(obj) or keep.sum() < MIN_FRAMES:
            break
        obj = [o for o, k in zip(obj, keep) if k]
        img = [p for p, k in zip(img, keep) if k]
    # 用保留帧最终标定一次
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj, img, size, init_k, None, flags=flags
    )
    return mtx, dist, float(ret), [float(e) for e in errs_all], len(obj)


def calibrate_video(
    video: Path,
    board_size: tuple[int, int],
    square_size: float,
    out_json: Path,
    frame_interval: int,
    max_frames: int,
    n_select: int,
    use_cache: bool,
    fix_pp: bool = False,
    fix_aspect: bool = False,
) -> dict:
    """对单个视频完成扫描→选帧→初标→坏帧剔除，返回指标 dict。"""
    result = {
        "video": str(video),
        "board_size": list(board_size),
        "square_size": square_size,
    }
    t0 = time.time()

    # ---- 缓存 ----
    if use_cache and out_json.exists():
        try:
            cal = CameraCalibrator.load(out_json)
            cached = json.loads(out_json.read_text(encoding="utf-8"))
            result.update(
                {
                    "ok": True,
                    "cache": True,
                    "reprojection_error_px": round(float(cal.reprojection_error), 4),
                    "camera_matrix": cal.camera_matrix.tolist(),
                    "dist_coeffs": cal.dist_coeffs.tolist(),
                    "image_size": list(cal.image_size),
                    "n_candidates": cached.get("n_candidates"),
                    "n_selected": cached.get("n_selected"),
                    "n_kept": cached.get("n_kept"),
                }
            )
            return result
        except Exception:  # noqa: BLE001
            pass

    objp = build_objp(board_size, square_size)

    # ---- 扫描 ----
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    size = (w, h)

    candidates: list[dict] = []
    frame_idx = 0
    print(
        f"  [扫描] {video.name}  {w}x{h}  共 {total} 帧，间隔 {frame_interval}，全程扫描",
        flush=True,
    )

    from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn

    with Progress(
        TextColumn("[cyan]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
    ) as pg:
        task = pg.add_task("扫描棋盘格帧", total=total)
        # 全程扫描（不因候选数提前停止），确保覆盖 45/90/135° 及各扫动片段
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if frame_idx % frame_interval == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                ok, corners = detect_board(gray, board_size)
                if ok:
                    desc = CameraCalibrator._compute_board_descriptor(corners, board_size)
                    candidates.append(
                        {"frame_idx": frame_idx, "objp": objp, "corners": corners, "descriptor": desc}
                    )
                    if len(candidates) > max_frames:  # 内存上限保护，仅做减半抽样
                        candidates = candidates[::2]
            pg.update(task, advance=1, description=f"扫描棋盘格 (已检出 {len(candidates)} 帧)")
    cap.release()

    if len(candidates) < MIN_FRAMES:
        result.update({"ok": False, "error": f"仅检出 {len(candidates)} 帧有效棋盘格（需≥{MIN_FRAMES}）"})
        return result
    print(f"  [扫描] 检出 {len(candidates)}/{frame_idx} 帧含棋盘格（全程扫描完毕）", flush=True)

    # ---- 姿态分散选帧 ----
    selected = CameraCalibrator._select_diverse_frames(candidates, n_select=min(n_select, len(candidates)))
    print(f"  [选帧] 从 {len(candidates)} 帧中选出 {len(selected)} 帧姿态分散的棋盘格", flush=True)

    # ---- 姿态/空间覆盖诊断 ----
    idxs = np.array([s["frame_idx"] for s in selected])
    centers = np.array([s["corners"].reshape(-1, 2).mean(axis=0) for s in selected])
    cx_min, cx_max = centers[:, 0].min(), centers[:, 0].max()
    cy_min, cy_max = centers[:, 1].min(), centers[:, 1].max()
    print(
        f"  [覆盖] 选中帧时间跨度: 帧 {idxs.min()}~{idxs.max()} ({idxs.max() - idxs.min()} 帧) | "
        f"板心 x∈[{cx_min:.0f},{cx_max:.0f}] y∈[{cy_min:.0f},{cy_max:.0f}] (画面 {w}x{h})",
        flush=True,
    )
    # 板心覆盖画面比例（衡量径向畸变是否被约束）
    cov_ratio = min(1.0, (cx_max - cx_min) / w) * min(1.0, (cy_max - cy_min) / h)
    print(f"  [覆盖] 板心覆盖画面比例 ≈ {cov_ratio:.1%}（越接近 100% 越好，边缘缺失→畸变约束弱）", flush=True)

    # ---- 初标 + 坏帧剔除 ----
    obj_points = [s["objp"] for s in selected]
    img_points = [s["corners"] for s in selected]
    fix_txt = " | ".join(
        t for t, on in [("PP居中", fix_pp), ("fx=fy", fix_aspect)] if on
    )
    if fix_txt:
        print(f"  [标定] 启用约束: {fix_txt}", flush=True)
    K, dist, rms, errs, n_kept = calibrate_with_outlier_rejection(
        obj_points, img_points, size, fix_pp=fix_pp, fix_aspect=fix_aspect
    )
    print(f"  [标定] 初选 {len(selected)} 帧 → 剔除后保留 {n_kept} 帧 | 重投影误差 {rms:.4f} px", flush=True)

    # ---- 保存 ----
    out_json.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "board_size": list(board_size),
        "square_size": square_size,
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist.ravel().tolist(),
        "reprojection_error": rms,
        "image_size": [w, h],
        "n_candidates": len(candidates),
        "n_selected": len(selected),
        "n_kept": n_kept,
        "per_image_rms_max": round(float(max(errs)), 4) if errs else None,
    }
    out_json.write_text(json.dumps(data, indent=2), encoding="utf-8")

    result.update(
        {
            "ok": True,
            "reprojection_error_px": round(rms, 4),
            "camera_matrix": K.tolist(),
            "dist_coeffs": dist.ravel().tolist(),
            "image_size": [w, h],
            "n_candidates": len(candidates),
            "n_selected": len(selected),
            "n_kept": n_kept,
        }
    )
    print(f"  [标定] 完成，用时 {time.time() - t0:.0f}s", flush=True)
    return result


def video_meta(video: Path) -> dict:
    cap = cv2.VideoCapture(str(video))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return {"file": video.name, "w": w, "h": h, "fps": fps, "n": n}


def main() -> int:
    # 行缓冲输出：非 TTY 终端（IDE/重定向）下也能实时看到进度
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(
        description="棋盘格相机标定命令行工具（固定 10x7 棋盘格 + 坏帧剔除）"
    )
    parser.add_argument("paths", nargs="*", help="视频文件或目录；缺省扫描 res/cut/*_calib.mov")
    parser.add_argument("--board-size", default=f"{DEFAULT_BOARD[0]}x{DEFAULT_BOARD[1]}",
                        help='棋盘格内角点 "列x行"，默认 10x7')
    parser.add_argument("--square-size", type=float, default=20.0, help="方格边长 mm，默认 20")
    parser.add_argument("--out", default=str(ROOT / "res" / "calib"), help="标定 JSON 输出目录")
    parser.add_argument("--frame-interval", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=4000, help="候选帧内存上限（超出减半抽样，不中断扫描）")
    parser.add_argument("--n-select", type=int, default=150)
    parser.add_argument("--no-cache", action="store_true", help="忽略已有缓存强制重标")
    parser.add_argument("--fix-pp", action="store_true", help="固定主点在图像中心（姿态覆盖不足时用）")
    parser.add_argument("--fix-aspect", action="store_true", help="固定 fx=fy（方形像素）")
    args = parser.parse_args()

    try:
        cols, rows = args.board_size.lower().split("x")
        board_size = (int(cols), int(rows))
    except ValueError:
        print(f"[错误] --board-size 格式应为 '列x行'，收到: {args.board_size}")
        return 1

    videos: list[Path] = []
    if args.paths:
        for p in args.paths:
            pp = Path(p)
            if not pp.exists():
                print(f"[错误] 路径不存在: {pp}")
                return 1
            if pp.is_dir():
                videos += sorted(pp.glob("*_calib.mov"))
            else:
                videos.append(pp)
    else:
        videos = sorted((ROOT / "res" / "cut").glob("*_calib.mov"))
    videos = [v for v in dict.fromkeys(videos)]

    if not videos:
        print("[错误] 未找到任何 *_calib.mov 标定视频")
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print(f"  标定视频 {len(videos)} 个 | 棋盘格 {board_size[0]}x{board_size[1]} | 输出 {out_dir}")
    print("=" * 100)

    results = []
    for v in videos:
        print("\n" + "-" * 100)
        print(f"  [处理] {v.name}", flush=True)
        out_json = out_dir / f"{v.stem}.json"
        r = calibrate_video(
            v, board_size, args.square_size, out_json,
            args.frame_interval, args.max_frames, args.n_select,
            use_cache=not args.no_cache,
            fix_pp=args.fix_pp, fix_aspect=args.fix_aspect,
        )
        results.append(r)

        if not r["ok"]:
            print(f"  [标定] 失败: {r['error']}")
            continue
        err = r["reprojection_error_px"]
        if err <= REPROJ_GOOD:
            verdict = "GOOD"
        elif err <= REPROJ_OK:
            verdict = "OK"
        elif err <= REPROJ_POOR:
            verdict = "POOR"
        else:
            verdict = "BAD"
        K = r["camera_matrix"]
        print(
            f"  [标定] fx={K[0][0]:.1f} fy={K[1][1]:.1f} cx={K[0][2]:.1f} cy={K[1][2]:.1f} | "
            f"{r['image_size'][0]}x{r['image_size'][1]} | 保留 {r['n_kept']}/{r['n_selected']} 帧 | "
            f"重投影误差 {err:.4f} px → {verdict}"
        )
        r["verdict"] = verdict

    # ---- 汇总表 ----
    print("\n" + "=" * 100)
    print("  标定质量汇总")
    print("=" * 100)
    print(
        f"{'视频':<22s}  {'fx':>9s}  {'fy':>9s}  {'cx':>7s}  {'cy':>7s}  "
        f"{'保留帧':>7s}  {'重投影px':>9s}  {'判定':>6s}"
    )
    print("-" * 100)
    for r in results:
        if r["ok"]:
            K = r["camera_matrix"]
            print(
                f"{Path(r['video']).name:<22s}  {K[0][0]:>9.1f}  {K[1][1]:>9.1f}  "
                f"{K[0][2]:>7.1f}  {K[1][2]:>7.1f}  {r['n_kept']:>5d}/{r['n_selected']:<5d}  "
                f"{r['reprojection_error_px']:>9.4f}  {r.get('verdict', '-'):>6s}"
            )
        else:
            print(f"{Path(r['video']).name:<22s}  {'-':>9s}  {'-':>9s}  {'-':>7s}  {'-':>7s}  {'-':>7s}  {'-':>9s}  FAIL")
    print("=" * 100)

    # ---- fx 随焦距单调性 ----
    ok_calibs = [(Path(r["video"]).stem, r["camera_matrix"][0][0]) for r in results if r["ok"]]
    if len(ok_calibs) >= 2:
        try:
            ordered = sorted(
                ok_calibs,
                key=lambda kv: int(kv[0].split("mm")[0].split("_")[0]) if "mm" in kv[0] else 0,
            )
            fxs = [kv[1] for kv in ordered]
            monotonic = all(b > a for a, b in zip(fxs, fxs[1:]))
            print(
                "\n[物理检查] fx 随焦距排序: "
                + " → ".join(f"{k.split('_')[0]}({v:.0f})" for k, v in ordered)
            )
            print(f"[物理检查] fx 单调递增: {'通过' if monotonic else '⚠ 异常'}")
        except (ValueError, IndexError):
            print("\n[物理检查] 跳过（无法解析焦距名）")

    # ---- 全目录分辨率/帧率一致性 ----
    print("\n" + "=" * 100)
    print("  res/cut 全部视频元信息（标定分辨率须与同组 motion/static 一致）")
    print("=" * 100)
    from collections import defaultdict

    cut_dir = ROOT / "res" / "cut"
    metas = [video_meta(p) for p in sorted(cut_dir.glob("*.mov"))]
    for m in metas:
        print(f"  {m['file']:<24s} {m['w']}x{m['h']:<7d} fps={m['fps']:<7.2f} 帧数={m['n']:<7d}")
    groups = defaultdict(list)
    for m in metas:
        groups[m["file"].split("_")[0]].append(m)
    print("-" * 100)
    for key, g in sorted(groups.items()):
        res_set = {(m["w"], m["h"]) for m in g}
        fps_set = {round(m["fps"], 3) for m in g}
        status = "OK" if (len(res_set) == 1 and len(fps_set) == 1) else "⚠ 不一致"
        print(f"  {key:<10s} 分辨率 {res_set} | fps {fps_set} | {status}")
    print("=" * 100)

    # ---- 汇总 JSON ----
    summary_path = out_dir / "calib_summary.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  汇总已保存: {summary_path}")

    n_fail = sum(1 for r in results if not r["ok"])
    if n_fail:
        print(f"\n[结论] {len(results)} 个标定中 {n_fail} 个不可用（见上表 FAIL 项）")
        return 1
    print("\n[结论] 全部标定可用")
    return 0


if __name__ == "__main__":
    sys.exit(main())
