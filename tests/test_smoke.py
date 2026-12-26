# -*- coding: utf-8 -*-
# -*- coding: utf-8 -*-
"""冒烟测试：不依赖实验数据，十几秒内跑完，确认核心链路与评估链没有被改坏。

运行: .venv/Scripts/python.exe -m pytest -q

覆盖：
1. src/ 下全部模块可以导入；
2. NCC 块匹配在已知平移的合成序列上给出正确位移；
3. sensor_eval.compare_fixed_shift 的自洽性（位移等于参考时误差为零，取反后位移域相关为负）；
4. 分格纹理选点：每格点数与最小间距成立；
5. 标靶差分一致性分类：结构点占多数时仍把结构点全部剔除，没有结构信号时不分类；
6. 相机运动守卫：标靶落在内点包围盒外时降为平移并恢复已知相机运动，等价校正路径恢复结构振动；
7. 只用振动段的合成两层运动：相机运动被恢复，结构带内的点被判为结构点；
8. 单测量轴共识与失败宣告；
9. 结构邻域过滤。
"""
import importlib
import sys
from pathlib import Path

import cv2
import numpy as np

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

MODULES = [
    "core.aruco", "core.stabilization",
    "utils.calibrate", "utils.cam_spectrum", "utils.camera", "utils.est_cache",
    "utils.metrics", "utils.mock", "utils.plot", "utils.sensor_calibrate", "utils.sensor_eval",
    "utils.shift_estimator", "utils.traj_cache",
    "experiment2_ablation", "experiment3_parameter_sensitivity", "experiment4_cliff_refine",
    "experiment8_robustness", "experiment9_thinning", "experiment10_method_comparison",
]
SCRIPTS = ["zero_baseline_real"]  # scripts/ 下的 CLI 工具（语法/导入可达性）


def _checker_frames(n: int = 60) -> np.ndarray:
    base = np.zeros((240, 320), dtype=np.uint8)
    for r in range(0, 240, 16):
        for c in range(0, 320, 16):
            base[r:r + 16, c:c + 16] = 255 if ((r // 16 + c // 16) % 2 == 0) else 0
    return np.stack([base] * n)


def test_all_modules_import():
    for name in MODULES:
        importlib.import_module(name)


def test_script_tools_import():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        for name in SCRIPTS:
            importlib.import_module(name)
    finally:
        sys.path.remove(str(scripts))


def test_ncc_block_matching_recovers_known_shift():
    from core.stabilization import track_ncc_all_frames

    rng = np.random.default_rng(0)
    n = 40
    img = rng.normal(128, 40, (240, 320)).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    for _ in range(3):  # 轻度平滑，形成可匹配的块结构
        img = ((img.astype(np.float32) + np.roll(img, 1, 0) + np.roll(img, -1, 0)
                + np.roll(img, 1, 1) + np.roll(img, -1, 1)) / 5).astype(np.uint8)
    dx = np.round(8 * np.sin(2 * np.pi * np.arange(n) / 24)).astype(int)
    dy = np.round(-6 * np.cos(2 * np.pi * np.arange(n) / 24)).astype(int)
    dy = dy - dy[0]            # 位移一律相对第 0 帧
    frames = np.stack([np.roll(np.roll(img, int(dy[i]), axis=0), int(dx[i]), axis=1) for i in range(n)])
    xs, ys = np.meshgrid(np.arange(90, 240, 50), np.arange(90, 160, 50))
    pts = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32).reshape(-1, 1, 2)

    traj, valid, n_tracked = track_ncc_all_frames(frames, pts)
    assert n_tracked == len(pts), f"跟踪丢失 {len(pts) - n_tracked} 点"
    est_dx = traj[:, valid, 0, 0] - traj[0, valid, 0, 0]
    est_dy = traj[:, valid, 0, 1] - traj[0, valid, 0, 1]
    assert np.abs(est_dx - dx[:, None]).max() < 0.3, np.abs(est_dx - dx[:, None]).max()
    assert np.abs(est_dy - dy[:, None]).max() < 0.3, np.abs(est_dy - dy[:, None]).max()


def test_sensor_eval_is_self_consistent():
    from utils.sensor_eval import compare_fixed_shift

    fps, fs, f0 = 119.88, 200.0, 2.5
    t_csv = np.arange(0, 60, 1 / fs)
    acc_mv = 1800.0 * np.sin(2 * np.pi * f0 * t_csv) * np.exp(-t_csv / 12)
    n = 2400
    tiny = np.random.default_rng(0).normal(0, 1e-6, n)     # 占位位移，只为取出参考曲线，避免全零信号的相关系数除零
    zero = compare_fixed_shift(tiny, fps, t_csv, acc_mv, shift_s=0.0, sign=1.0, start_frame=0)
    ref = np.asarray(zero["ref_disp_mm"], dtype=float)
    assert np.all(np.isfinite(ref)) and ref.std() > 0.1

    same = compare_fixed_shift(ref, fps, t_csv, acc_mv, shift_s=0.0, sign=1.0, start_frame=0)
    # 对称预处理（去趋势+LP10）后，参考回代带滤波器边缘差，
    # 自洽性以相关 ≈1 与小 RMSE 表述
    assert same["disp_rmse_mm"] < 0.15, same["disp_rmse_mm"]
    assert same["disp_corr"] > 0.999, same["disp_corr"]

    # 位移取反：位移域相关必须变号。注意 nb_corr 取了绝对值，检测不出符号错误，不能拿它当对齐自检。
    flipped = compare_fixed_shift(-ref, fps, t_csv, acc_mv, shift_s=0.0, sign=1.0, start_frame=0)
    assert flipped["disp_corr"] < -0.999, flipped["disp_corr"]
    assert flipped["nb_corr"] > 0.999, flipped["nb_corr"]


def _texture_image(rng: np.random.Generator, h: int = 480, w: int = 640) -> np.ndarray:
    """带块结构的随机纹理图（NCC 可匹配）。"""
    img = rng.normal(128, 45, (h, w)).astype(np.float32)
    for _ in range(2):
        img = (img + np.roll(img, 1, 0) + np.roll(img, -1, 0) + np.roll(img, 1, 1) + np.roll(img, -1, 1)) / 5
    return np.clip(img, 0, 255).astype(np.uint8)


def _shift(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float64)
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def test_cell_texture_points_are_spread_and_separated():
    from core.stabilization import select_cell_texture_points

    rng = np.random.default_rng(1)
    gray = _texture_image(rng)
    pts = select_cell_texture_points(gray, None, cell=80, per_cell=2, block_radius=20, min_dist=20)
    assert pts.shape[0] >= 20, pts.shape
    xy = pts[:, 0, :]
    cells = {(int(x) // 80, int(y) // 80) for x, y in xy}
    assert len(cells) >= 0.8 * pts.shape[0] / 2            # 每格至多 2 点
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    assert d.min() >= 20 - 1e-6, d.min()                    # 两点间距不小于 min_dist


def test_marker_differential_classification_ignores_majority():
    """钢架点占多数时，差分分类仍以标靶为锚把结构点全部剔除，背景点全部保留。"""
    from core.stabilization import classify_by_marker_differential

    rng = np.random.default_rng(2)
    n = 600
    t = np.arange(n)
    cam = np.zeros((n, 2))
    cam[:, 0] = 12 * np.sin(2 * np.pi * 7 * t / 120) * np.exp(-t / 150)   # 相机运动
    vib = 6 * np.sin(2 * np.pi * 2.5 * t / 120) * np.exp(-t / 400)        # 结构振动
    marker = cam + np.column_stack([vib, np.zeros(n)])
    frame_pts = marker[:, None, :] - marker[0] + rng.normal(0, 0.05, (n, 460, 2))   # 与标靶刚性同动
    wall_pts = cam[:, None, :] - cam[0] + rng.normal(0, 0.05, (n, 40, 2))           # 背景：只有相机运动
    traj = np.concatenate([wall_pts, frame_pts], axis=1)[:, :, None, :]
    # 默认只做第一步：以标靶为锚剔除结构点，余点全部保留
    is_bg, info = classify_by_marker_differential(traj, marker + np.array([300.0, 200.0]))
    assert info["fallback"] is False and not info["coherence_applied"], info
    assert is_bg[:40].all() and not is_bg[40:].any(), info
    # 第二步（可选）：一致层存在时保留与中位波形一致的点
    is_bg_c, info_c = classify_by_marker_differential(
        traj, marker + np.array([300.0, 200.0]), use_coherence=True)
    assert info_c["coherence_applied"] and is_bg_c[:40].all() and not is_bg_c[40:].any(), info_c
    # 第二步下所有点都随标靶运动：结构占多数且余点（噪声大的）不成一致层 → 不分类、全部保留
    same = marker[:, None, :] - marker[0] + rng.normal(0, 0.3, (n, 200, 2))
    is_bg2, info2 = classify_by_marker_differential(same[:, :, None, :], marker + np.array([300.0, 200.0]),
                                                    use_coherence=True)
    assert is_bg2.all() and info2["fallback"], info2
    # 差分能量全部低于阈值时同样 fallback
    same = marker[:, None, :] - marker[0] + rng.normal(0, 0.05, (n, 200, 2))
    for kw in ({}, {"use_coherence": True}):
        is_bg3, info3 = classify_by_marker_differential(same[:, :, None, :], marker + np.array([300.0, 200.0]), **kw)
        assert info3["fallback"] is True and is_bg3.all(), info3
    # 背景占多数但差分彼此不一致（广角：结构振动不到 1 px，转动的空间渐变与跟踪噪声更大）：
    # 第二步无从分辨、不启用，余点全留
    u = rng.uniform(-1, 1, 300)
    vib_small = 0.2 * np.sin(2 * np.pi * 2.5 * t / 120)
    marker_w = np.column_stack([400.0 + cam[:, 0] + vib_small, np.full(n, 200.0)])
    disp = np.zeros((n, 300, 2))
    disp[..., 0] = cam[:, 0, None] * (1 + 0.3 * u)[None, :]
    pts_w = 400.0 + disp + rng.normal(0, 0.3, (n, 300, 2))
    for kw in ({}, {"use_coherence": True}):
        is_bg4, info4 = classify_by_marker_differential(pts_w[:, :, None, :], marker_w, **kw)
        assert not info4["coherence_applied"] and not info4["fallback"], info4
        assert is_bg4.sum() == info4["n_points"] - info4["n_structure"], info4


def test_camera_motion_guard_falls_back_to_translation():
    """内点只在左半幅、标靶在右侧时，覆盖判据触发并降为平移，恢复已知相机运动；
    内点围绕标靶分布时保留单应模型。"""
    from core.stabilization import (
        camera_motion_guard, correct_target_displacement, estimate_camera_motion,
        estimate_homography_from_inliers, translation_displacement,
    )

    rng = np.random.default_rng(3)
    n = 300
    t = np.arange(n)
    cam_x = 10 * np.sin(2 * np.pi * 6 * t / 120) * np.exp(-t / 120)
    # 左半幅内点：纯平动的相机运动 + 远处一点视差（左侧 0.8 倍），标靶在右侧
    p0 = np.column_stack([rng.uniform(40, 300, 30), rng.uniform(40, 440, 30)])
    traj = np.repeat(p0[None], n, axis=0)
    traj[:, :, 0] += (0.8 * cam_x)[:, None]
    traj[:, :, 1] += 0.2 * cam_x[:, None]
    traj = traj[:, :, None, :]
    inl = np.ones(30, dtype=bool)
    _, params = estimate_homography_from_inliers(traj, inl, ransac_thresh=0.5)
    marker = (560.0, 240.0)
    g = camera_motion_guard(traj, inl, params, marker)
    assert g["coverage_margin_px"] < 0                       # 标靶在包围盒外
    res = estimate_camera_motion(
        traj, np.column_stack([marker[0] + cam_x, np.full(n, marker[1])]),
        ransac_thresh=0.5, rel_thresh=1.0)                   # rel_thresh=1：不做差分分类
    assert res["model"] == "translation" and "coverage" in res["triggers"], res["triggers"]
    cam_t = translation_displacement(traj, inl)
    assert np.abs(cam_t[:, 0] - 0.8 * cam_x).max() < 1e-6
    # 等价校正路径：标靶位移扣除相机运动后恢复结构振动
    vib = 4 * np.sin(2 * np.pi * 2.5 * t / 120)
    marker_px = np.column_stack([marker[0] + cam_x + vib, np.full(n, marker[1])])
    assert np.abs(correct_target_displacement(marker_px, np.column_stack([cam_x, np.zeros(n)]), 0.5) - vib * 0.5).max() < 1e-9


def test_estimate_camera_motion_recovers_synthetic_layers():
    """合成图像：结构块随标靶刚性振动、背景随相机平动，全程只用振动段即可恢复相机运动。"""
    from core.stabilization import (
        estimate_camera_motion, select_and_track_background_candidates,
    )

    rng = np.random.default_rng(4)
    base = _texture_image(rng, 480, 640)
    n = 240
    t = np.arange(n)
    cam = np.column_stack([8 * np.sin(2 * np.pi * 5 * t / 120), 3 * np.cos(2 * np.pi * 4 * t / 120)])
    vib = 5 * np.sin(2 * np.pi * 2.5 * t / 120)
    # 结构区域（图像中部 160 px 宽的竖带）贴在背景之上，随 cam+vib 平动；其余随 cam 平动
    frames = np.empty((n, 480, 640), dtype=np.uint8)
    band = base[:, 240:400]
    for i in range(n):
        g = _shift(base, cam[i, 0], cam[i, 1])
        g[:, 240:400] = _shift(band, cam[i, 0] + vib[i], cam[i, 1])
        frames[i] = g
    traj, pts0, n_cand, n_tr = select_and_track_background_candidates(
        frames, cell=60, per_cell=1, search_margin=12)
    assert n_tr >= 30, n_tr
    marker_px = np.column_stack([320.0 + cam[:, 0] + vib, 240.0 + cam[:, 1]])
    res = estimate_camera_motion(traj, marker_px, ransac_thresh=1.0)
    err_x = np.abs(res["cam_disp_px"][:, 0] - cam[:, 0]).max()
    assert err_x < 0.5, err_x                                    # 相机运动被恢复，结构振动未被吸收
    in_band = (pts0[:, 0] > 262) & (pts0[:, 0] < 378)             # 块整体落在结构带内
    assert in_band.sum() >= 5 and not res["is_background"][in_band].any()   # 结构带内的点被判为结构点


def test_axis_consensus_and_declared_failure():
    """竖直边缘上的点沿 y 滑动（孔径问题）但 x 分量干净：按测量轴求共识时保留；按 2D 则凑不出共识。
    没有任何彼此一致的背景点时判为 failed，相机运动置零，不用全算内点兜底。"""
    from core.stabilization import estimate_camera_motion

    rng = np.random.default_rng(5)
    n = 400
    t = np.arange(n)
    cam_x = 30 * np.sin(2 * np.pi * 7 * t / 120) * np.exp(-t / 200)   # 大幅相机运动（200mm 量级）
    vib = 15 * np.sin(2 * np.pi * 2.5 * t / 120) * np.exp(-t / 400)
    # 背景点：x 随相机平动，y 带各自独立的慢滑动（最大到几十像素）
    slide = np.cumsum(rng.normal(0, 0.6, (n, 30)), axis=0)
    bg = np.zeros((n, 30, 2))
    bg[..., 0] = cam_x[:, None]
    bg[..., 1] = slide
    traj = (100.0 + bg)[:, :, None, :]
    marker = np.column_stack([500.0 + cam_x + vib, np.full(n, 200.0)])
    res_x = estimate_camera_motion(traj, marker, axis=0)
    assert res_x["model"] == "translation" and res_x["inlier_mask"].all(), (res_x["model"], res_x["triggers"])
    assert np.abs(res_x["cam_disp_px"][:, 0] - cam_x).max() < 1e-6     # 相机 x 运动被恢复
    assert res_x["reliable"] and not res_x["follows_marker"]
    res_2d = estimate_camera_motion(traj, marker)
    assert res_2d["model"] == "failed" and not res_2d["reliable"], res_2d["triggers"]
    # 各自独立乱走的点：没有共识
    junk = 100.0 + np.cumsum(rng.normal(0, 1.5, (n, 40, 2)), axis=0)
    res_j = estimate_camera_motion(junk[:, :, None, :], marker)
    assert res_j["model"] == "failed" and not res_j["cam_disp_px"].any(), res_j["triggers"]


def test_exclude_candidates_near_structure():
    """挨着结构的背景候选（块与结构邻域重叠）被剔除，远离结构的保留。"""
    from core.stabilization import exclude_candidates_near_structure

    pts0 = np.array([[500.0, 300.0],      # 结构点
                     [530.0, 300.0],      # 背景候选，距结构 30px：块 [510,550] 与膨胀区(≤522)重叠，剔除
                     [700.0, 300.0]])     # 背景候选，距结构 200px：块不重叠，保留
    is_bg = np.array([False, True, True])
    keep, info = exclude_candidates_near_structure(pts0, is_bg, block_radius=20, dilate_frac=0.1)
    assert not keep[1], keep                                 # 近邻被剔除
    assert keep[2], keep                                     # 远离的保留
    assert info["excluded"] == 1 and info["applied"], info
    keep0, _ = exclude_candidates_near_structure(pts0, np.array([True, True, True]))
    assert keep0.all()                                       # 无结构点时原样返回
