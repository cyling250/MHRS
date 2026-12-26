"""ArUco 标靶检测模块 — 逐帧 PnP 位姿解算与位移提取。"""

from __future__ import annotations

import cv2
import numpy as np


# 默认标靶参数：白色部分边长 100.0 mm，黑色方块实测 66.7 mm（理论 4/6×100=66.67）。
# MARKER_SIZE_MM 决定 PnP 物体点与全部 mm 尺度。
ARUCO_DICT = cv2.aruco.DICT_4X4_50
MARKER_SIZE_MM = 66.7
TARGET_IDS = [0, 1, 2, 3, 4, 5]
# 项目实际使用的标靶 id（单一来源，实物 id=2）
TARGET_ID = 2


def _build_aruco_detector() -> cv2.aruco.ArucoDetector:
    """创建 ArUco 检测器（DICT_4X4_50）。"""
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    params = cv2.aruco.DetectorParameters()
    return cv2.aruco.ArucoDetector(dictionary, params)


def detect_aruco_all_frames(
    frames: np.ndarray,
    K: np.ndarray,
    dist_coeffs: np.ndarray | None = None,
    target_ids: list[int] | None = None,
) -> dict[int, np.ndarray]:
    """在所有帧中检测 ArUco 标靶，返回各标靶的逐帧平移向量。

    使用 ``cv2.aruco.ArucoDetector`` 检测 + ``cv2.solvePnP`` 位姿解算，
    对未检测到的帧进行线性插值填充。

    Parameters
    ----------
    frames : np.ndarray
        帧序列 (N, H, W) 灰度图。
    K : np.ndarray
        相机内参矩阵 (3, 3)。
    dist_coeffs : np.ndarray | None
        畸变系数 (5,) 或 (5, 1)。默认全零。
    target_ids : list[int] | None
        要追踪的标靶 ID 列表，默认 [0, 1, 3]。

    Returns
    -------
    dict[int, np.ndarray]
        {marker_id: tvecs}，tvecs 形状 (N, 3)，单位 mm。
    """
    if target_ids is None:
        target_ids = TARGET_IDS
    if dist_coeffs is None:
        dist_coeffs = np.zeros((5, 1), dtype=np.float64)

    detector = _build_aruco_detector()
    n = frames.shape[0]

    # 标靶的物理 3D 角点（标靶平面在 Z=0）
    half = MARKER_SIZE_MM / 2.0
    obj_points = np.array(
        [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]],
        dtype=np.float32,
    )

    # 逐帧检测
    raw_tvecs: dict[int, list[tuple[int, np.ndarray]]] = {tid: [] for tid in target_ids}
    subpix_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    for i in range(n):
        corners_list, ids, _ = detector.detectMarkers(frames[i])
        if ids is not None:
            for j, marker_id in enumerate(ids.flatten()):
                if int(marker_id) in target_ids:
                    # 亚像素精化角点（显著降低逐帧 PnP 位移抖动）
                    corners_refined = cv2.cornerSubPix(
                        frames[i],
                        corners_list[j].reshape(-1, 1, 2).astype(np.float32),
                        (5, 5),
                        (-1, -1),
                        subpix_criteria,
                    )
                    ret, rvec, tvec = cv2.solvePnP(
                        obj_points,
                        corners_refined.reshape(4, 2),
                        K,
                        dist_coeffs,
                        flags=cv2.SOLVEPNP_IPPE_SQUARE,
                    )
                    if ret:
                        raw_tvecs[int(marker_id)].append((i, tvec.flatten().copy()))

    # 插值到全帧
    result = {}
    for tid in target_ids:
        entries = raw_tvecs[tid]
        if not entries:
            print(f"  [ArUco] 标靶 {tid}: 未检测到!")
            result[tid] = np.zeros((n, 3), dtype=np.float64)
            continue

        idxs = np.array([e[0] for e in entries], dtype=int)
        tvecs_raw = np.array([e[1] for e in entries])
        tvecs_full = np.zeros((n, 3), dtype=np.float64)
        for axis in range(3):
            tvecs_full[:, axis] = np.interp(np.arange(n), idxs, tvecs_raw[:, axis])
        result[tid] = tvecs_full
        print(f"  [ArUco] 标靶 {tid}: 检测到 {len(entries)}/{n} 帧")

    return result


def detect_marker_track(
    frames: np.ndarray,
    K: np.ndarray,
    dist_coeffs: np.ndarray | None = None,
    target_id: int = TARGET_ID,
) -> dict:
    """一遍检测给出标靶的逐帧轨迹：PnP 平移、中心像素坐标与视在边长。

    - tvec: (N,3) mm，PnP 平移（同 detect_aruco_all_frames 的口径）；
    - centers: (N,2) 标靶中心像素坐标，四角亚像素精化后取均值；
    - edge_x / edge_y: (N,) 标靶横边、竖边的视在长度（px），两条边取均值。
    未检出帧线性插值。

    视在边长用于等价校正路径的像素尺度：运动轴上的 mm/px = MARKER_SIZE_MM ÷
    该轴上的视在边长。斜视时 PnP 深度 ÷ fx 只给出正对尺度，二者可相差约 15%。
    """
    if dist_coeffs is None:
        dist_coeffs = np.zeros((5, 1), dtype=np.float64)
    detector = _build_aruco_detector()
    n = frames.shape[0]
    half = MARKER_SIZE_MM / 2.0
    obj_points = np.array(
        [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]],
        dtype=np.float32,
    )
    subpix_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    idxs: list[int] = []
    tv: list[np.ndarray] = []
    cen: list[np.ndarray] = []
    ex: list[float] = []
    ey: list[float] = []
    for i in range(n):
        corners_list, ids, _ = detector.detectMarkers(frames[i])
        if ids is None or target_id not in ids.flatten():
            continue
        j = int(np.where(ids.flatten() == target_id)[0][0])
        refined = cv2.cornerSubPix(
            frames[i], corners_list[j].reshape(-1, 1, 2).astype(np.float32),
            (5, 5), (-1, -1), subpix_criteria)
        c = refined.reshape(4, 2)  # 左上、右上、右下、左下
        ret, _, tvec = cv2.solvePnP(obj_points, c, K, dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ret:
            continue
        idxs.append(i)
        tv.append(tvec.flatten())
        cen.append(c.mean(axis=0))
        ex.append(float((abs(c[1, 0] - c[0, 0]) + abs(c[2, 0] - c[3, 0])) / 2.0))
        ey.append(float((abs(c[2, 1] - c[1, 1]) + abs(c[3, 1] - c[0, 1])) / 2.0))
    if not idxs:
        raise ValueError(f"整段未检测到标靶 id={target_id}，无法取标靶轨迹")
    idxs_arr = np.asarray(idxs, dtype=int)
    grid = np.arange(n)
    out = {"centers": np.column_stack([np.interp(grid, idxs_arr, np.asarray(cen)[:, a]) for a in range(2)]),
           "edge_x": np.interp(grid, idxs_arr, np.asarray(ex)),
           "edge_y": np.interp(grid, idxs_arr, np.asarray(ey)),
           "fx": float(K[0, 0]), "fy": float(K[1, 1])}
    out["tvec"] = np.column_stack([np.interp(grid, idxs_arr, np.asarray(tv)[:, a]) for a in range(3)])
    print(f"  [ArUco] 标靶 {target_id}: 检测到 {len(idxs)}/{n} 帧")
    return out


def mm_per_pixel(marker_track: dict, axis: int = 0) -> float:
    """运动轴上的毫米每像素：PnP 深度中位数 ÷ 该轴焦距。

    与"逐帧 warp 后重新 PnP"的位移口径一致，供等价校正路径使用。视在边长口径
    （MARKER_SIZE_MM ÷ edge_x/edge_y）与之可相差 0.1%～2.7%（小标靶量化误差较大），
    统一采用 PnP 口径。
    """
    depth = float(np.median(marker_track["tvec"][:, 2]))
    return depth / (marker_track["fx"] if axis == 0 else marker_track["fy"])


def compute_aruco_displacement(
    tvec_dict: dict[int, np.ndarray],
    ref_frame: int = 0,
) -> dict[int, dict[str, np.ndarray]]:
    """计算各标靶相对于参考帧的位移。

    Parameters
    ----------
    tvec_dict : dict[int, np.ndarray]
        {marker_id: tvecs}，tvecs 形状 (N, 3)。
    ref_frame : int
        参考帧索引，默认为 0。

    Returns
    -------
    dict[int, dict[str, np.ndarray]]
        {marker_id: {"dx": ..., "dy": ..., "dz": ...}}
        各方向位移 (N,)。
    """
    result = {}
    for tid, tvecs in tvec_dict.items():
        ref = tvecs[ref_frame]
        delta = tvecs - ref
        result[tid] = {
            "dx": delta[:, 0],
            "dy": delta[:, 1],
            "dz": delta[:, 2],
        }
    return result
