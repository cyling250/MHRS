"""相机运动估计核心 — 分格选点、NCC 跟踪、标靶差分分类、鲁棒估计与校正。"""

from __future__ import annotations

import cv2
import numpy as np


def track_lk_full_frames(
    frames: np.ndarray,
    init_points: np.ndarray,
    lk_win: tuple[int, int] = (51, 51),
    lk_levels: int = 5,
) -> np.ndarray:
    """大窗口 LK 全序列跟踪（51 px 窗 + 5 层金字塔；消融中作为 NCC 的替代跟踪器）。

    丢失点置 (0,0)。
    """
    n = frames.shape[0]
    m = init_points.shape[0]
    traj = np.zeros((n, m, 1, 2), dtype=np.float32)
    traj[0] = init_points
    prev = init_points.copy()
    lk = dict(winSize=lk_win, maxLevel=lk_levels,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    for i in range(1, n):
        curr, status, _ = cv2.calcOpticalFlowPyrLK(frames[i - 1], frames[i], prev, None, **lk)
        if curr is None:
            break
        ok = status.ravel() == 1
        traj[i] = curr
        if not np.all(ok):
            traj[i, ~ok] = 0.0
        prev = curr.copy()
    return traj


def track_ncc_all_frames(
    frames: np.ndarray,
    init_points: np.ndarray,
    block_radius: int = 20,
    search_margin: int = 24,
    ncc_min: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, int]:
    """NCC 块匹配全序列跟踪（模块 B：长焦模糊背景 LK 局部梯度假设失效时的主力跟踪器）。

    默认 41 px 块、24 px 搜索余量。以首帧块为模板，逐帧在
    上一位置 ±(B+S) 邻域内做 TM_CCOEFF_NORMED 匹配 + 抛物线亚像素精化；
    峰值 < ncc_min 或搜索窗越界的点判为丢失。

    Returns
    -------
    (traj, valid_mask, n_tracked)
        - traj: (N, M, 1, 2) float32，丢失点 (0,0)
        - valid_mask: (M,) bool 全程有效标记
        - n_tracked: int 全程有效点数
    """
    n, h, w = frames.shape
    m = init_points.shape[0]
    traj = np.zeros((n, m, 1, 2), dtype=np.float32)
    traj[0] = init_points
    ref = frames[0]
    b, s = block_radius, search_margin
    rad = b + s
    tpls = []
    valid = np.ones(m, dtype=bool)
    for j in range(m):
        x, y = int(round(init_points[j, 0, 0])), int(round(init_points[j, 0, 1]))
        tpls.append(ref[y - b:y + b + 1, x - b:x + b + 1])
    prev = init_points[:, 0, :].copy()
    for i in range(1, n):
        cur = frames[i]
        for j in range(m):
            if not valid[j]:
                continue
            x, y = prev[j]
            xi, yi = int(round(x)), int(round(y))
            x0, x1 = max(rad, xi - rad), min(w - rad - 1, xi + rad)
            y0, y1 = max(rad, yi - rad), min(h - rad - 1, yi + rad)
            if x1 - x0 + 1 < 2 * b + 1 or y1 - y0 + 1 < 2 * b + 1:
                valid[j] = False
                continue
            area = cur[y0:y1 + 1, x0:x1 + 1]
            res = cv2.matchTemplate(area, tpls[j], cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            if mv < ncc_min:
                valid[j] = False
                continue
            dx = dy = 0.0
            px, py = ml
            if 0 < px < res.shape[1] - 1:
                den = res[py, px - 1] - 2 * res[py, px] + res[py, px + 1]
                if abs(den) > 1e-12:
                    dx = 0.5 * (res[py, px - 1] - res[py, px + 1]) / den
            if 0 < py < res.shape[0] - 1:
                den = res[py - 1, px] - 2 * res[py, px] + res[py + 1, px]
                if abs(den) > 1e-12:
                    dy = 0.5 * (res[py - 1, px] - res[py + 1, px]) / den
            nx, ny = x0 + ml[0] + b + dx, y0 + ml[1] + b + dy
            traj[i, j, 0, 0] = nx
            traj[i, j, 0, 1] = ny
            prev[j] = [nx, ny]
        traj[i, ~valid] = 0.0
    n_tracked = int(valid.sum())
    return traj, valid, n_tracked


def ransac_inlier_screening_homography(
    tracked_points: np.ndarray,
    ransac_thresh: float = 2.0,
    inlier_ratio_thresh: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """利用 RANSAC + 单应模型逐帧筛选静止背景点（筛选 2）。

    原理：背景静止点计算出的单应矩阵应基本一致，
    结构振动点则不同。通过 RANSAC 找到主流（背景）点集。

    Parameters
    ----------
    tracked_points : np.ndarray
        逐帧跟踪坐标 (N, M, 1, 2)。
    ransac_thresh : float
        RANSAC 重投影阈值 (px)。
    inlier_ratio_thresh : float
        点被判定为内点的帧比例阈值 [0, 1]。

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        (inlier_mask, H_list, inlier_counts)
        - inlier_mask: (M,) bool 筛选后的内点标记
        - H_list: (N, 3, 3) 各帧单应矩阵（第1帧为单位阵）
        - inlier_counts: (N,) 各帧内点数
    """
    n_frames, m_points = tracked_points.shape[0], tracked_points.shape[1]
    ref_pts = tracked_points[0]

    if m_points < 4:
        return (
            np.zeros(m_points, dtype=bool),
            np.zeros((n_frames, 3, 3), dtype=np.float64),
            np.zeros(n_frames, dtype=int),
        )

    inlier_votes = np.zeros(m_points, dtype=int)
    H_list = np.zeros((n_frames, 3, 3), dtype=np.float64)
    per_frame_inliers = np.zeros((n_frames, m_points), dtype=bool)

    H_list[0] = np.eye(3, dtype=np.float64)

    for i in range(1, n_frames):
        curr_pts = tracked_points[i]
        ref_flat = ref_pts[:, 0, :]
        curr_flat = curr_pts[:, 0, :]
        valid_idx = ~(np.all(ref_flat == 0, axis=1) | np.all(curr_flat == 0, axis=1))
        ref_valid = ref_flat[valid_idx]
        curr_valid = curr_flat[valid_idx]
        if len(ref_valid) < 4:
            H_list[i] = H_list[i - 1].copy()
            continue

        H, inlier_sub = cv2.findHomography(
            ref_valid,
            curr_valid,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_thresh,
            maxIters=2000,
            confidence=0.995,
        )
        if H is not None and inlier_sub is not None:
            H_list[i] = H
            inlier_sub_bool = inlier_sub.ravel() > 0
            per_frame_inliers[i, valid_idx] = inlier_sub_bool
            inlier_votes[valid_idx] += inlier_sub_bool
        else:
            H_list[i] = H_list[i - 1].copy()

    inlier_ratio = inlier_votes / max(n_frames - 1, 1)
    final_mask = inlier_ratio >= inlier_ratio_thresh

    n_inliers = int(final_mask.sum())
    inlier_counts = per_frame_inliers.sum(axis=1)
    print(
        f"  [RANSAC筛选2] 内点阈值 ≥{inlier_ratio_thresh:.0%} 帧 → "
        f"筛选出 {n_inliers}/{m_points} 个背景点"
    )

    return final_mask, H_list, inlier_counts


def _inliers_estimate_ok(tracked_points: np.ndarray, mask: np.ndarray) -> bool:
    """内点集几何是否可估计单应——直接试估，findHomography 返回 None 即退化。

    几何代理判据（SVD 秩、同行/同列占比）对"10 点同行 + 1 点离行""x 列 + y 行
    各占近半"这类真实退化与可估计的边界判不准（实测中两种情形都出现过），
    可估计性的唯一权威判据是 findHomography 本身；在两处探针帧上试估。"""
    n = tracked_points.shape[0]
    pts = tracked_points[:, mask][:, :, 0, :]
    if pts.shape[1] < 4:
        return False
    for k in {max(1, n // 4), max(1, n // 2)}:
        H, _ = cv2.findHomography(
            pts[0].astype(np.float64), pts[k].astype(np.float64),
            method=cv2.RANSAC, ransacReprojThreshold=2.0,
            maxIters=2000, confidence=0.995)
        if H is None:
            return False
    return True


def estimate_homography_from_inliers(
    tracked_points: np.ndarray,
    inlier_mask: np.ndarray,
    ransac_thresh: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """用筛选后的内点重新 RANSAC 估计各帧单应矩阵。

    Parameters
    ----------
    tracked_points : np.ndarray
        逐帧跟踪坐标 (N, M, 1, 2)。
    inlier_mask : np.ndarray
        (M,) bool 内点标记。
    ransac_thresh : float
        RANSAC 重投影阈值 (px)。

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (H_list, params_8dof)
        - H_list: (N, 3, 3) 各帧单应矩阵
        - params_8dof: (N, 8) 各帧 [h11, h12, h13, h21, h22, h23, h31, h32]
    """
    n_frames = tracked_points.shape[0]
    pts = tracked_points[:, inlier_mask, :, :]
    k = pts.shape[1]

    H_list = np.zeros((n_frames, 3, 3), dtype=np.float64)
    params_8dof = np.zeros((n_frames, 8), dtype=np.float64)

    ref_pts = pts[0]

    if k < 4:
        print(f"  [警告] 内点不足 (k={k})，使用单位矩阵")
        for i in range(n_frames):
            H_list[i] = np.eye(3, dtype=np.float64)
            params_8dof[i] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        return H_list, params_8dof

    H_list[0] = np.eye(3, dtype=np.float64)
    params_8dof[0] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

    for i in range(1, n_frames):
        curr_pts = pts[i]
        ref_flat = ref_pts[:, 0, :]
        curr_flat = curr_pts[:, 0, :]
        valid_idx = ~(np.all(ref_flat == 0, axis=1) | np.all(curr_flat == 0, axis=1))
        ref_valid = ref_flat[valid_idx]
        curr_valid = curr_flat[valid_idx]
        if len(ref_valid) < 4:
            H_list[i] = H_list[i - 1].copy()
            params_8dof[i] = params_8dof[i - 1].copy()
            continue

        H, _ = cv2.findHomography(
            ref_valid,
            curr_valid,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_thresh,
            maxIters=2000,
            confidence=0.995,
        )
        if H is None:
            if i == 1:
                raise RuntimeError(
                    "内点集几何退化（首帧 findHomography 失败，多为共线）——"
                    "内点集几何退化，禁止静默恒等阵")
            H = H_list[i - 1].copy()

        H_list[i] = H
        params_8dof[i] = [H[0, 0], H[0, 1], H[0, 2], H[1, 0], H[1, 1], H[1, 2], H[2, 0], H[2, 1]]

    print(f"  [最终估计] 使用 {k} 个背景内点")
    return H_list, params_8dof



def params_to_homography(params_8dof: np.ndarray) -> np.ndarray:
    """(N,8) 单应参数 [h11,h12,h13,h21,h22,h23,h31,h32] → (N,3,3) 单应矩阵。"""
    n = params_8dof.shape[0]
    H = np.zeros((n, 3, 3), dtype=np.float64)
    H[:, 0, 0] = params_8dof[:, 0]
    H[:, 0, 1] = params_8dof[:, 1]
    H[:, 0, 2] = params_8dof[:, 2]
    H[:, 1, 0] = params_8dof[:, 3]
    H[:, 1, 1] = params_8dof[:, 4]
    H[:, 1, 2] = params_8dof[:, 5]
    H[:, 2, 0] = params_8dof[:, 6]
    H[:, 2, 1] = params_8dof[:, 7]
    H[:, 2, 2] = 1.0
    return H


def apply_homography_correction(
    frames: np.ndarray,
    H_list: list[np.ndarray] | np.ndarray,
) -> np.ndarray:
    """用估计的单应矩阵序列反向校正帧序列。

    对每帧 i：取 H_i 的逆矩阵后执行 warpPerspective。
    支持 list[np.ndarray] 和 (N, 3, 3) numpy 数组两种输入。

    Parameters
    ----------
    frames : np.ndarray
        待校正帧序列 (N, H, W) 灰度图。
    H_list : list[np.ndarray] | np.ndarray
        各帧单应矩阵，长度 N 的 list 或形状 (N, 3, 3) 的 ndarray。

    Returns
    -------
    np.ndarray
        校正后帧序列 (N, H, W)。
    """
    n, h, w = frames.shape
    out = np.empty_like(frames)

    if isinstance(H_list, np.ndarray):
        H_seq = [H_list[i] for i in range(n)]
    else:
        H_seq = H_list

    for i in range(n):
        H = H_seq[i]
        H_inv = np.linalg.inv(H)
        out[i] = cv2.warpPerspective(
            frames[i],
            H_inv,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    return out


def refine_inliers_by_target_residual(
    tracked_points: np.ndarray,
    inlier_mask: np.ndarray,
    target_dx: np.ndarray,
    marker0_xy: tuple[float, float],
    ransac_thresh: float = 2.0,
    corr_thresh: float = 0.5,
    model: str = "homography",
):
    """目标残差相关剔除：估计 H → 每点窗口残差 → 残差与标靶
    位移模板的相关 |ρ|>corr_thresh 的点判为结构污染、剔除 → 重估。

    原理：共识 H 已含相机运动，墙点残差=噪声（与标靶不相关），结构污染点残差
    （随标靶振动）与标靶强相关。外部锚点=标靶（设计允许的唯一先验），不受
    "背景为多数"前提影响（135mm 钢架多数派反转的解）。时域相关，非频谱。

    model：共识运动模型。"homography" 用内点重估的逐帧单应；"translation" 用
    内点位移的逐帧中位数（相机运动守卫降级后的模型）。
    平移模型下返回的 H_list、params 为 None。
    """
    mask = inlier_mask.copy()
    mx, my = float(marker0_xy[0]), float(marker0_xy[1])
    H_list = params = None
    if model == "homography":
        H_list, params = estimate_homography_from_inliers(tracked_points, mask, ransac_thresh)
    for _ in range(2):
        cur = tracked_points[:, mask, 0, :].astype(np.float64)  # (N,K,2)
        pts0 = tracked_points[0, mask, 0, :].astype(np.float64)  # (K,2)
        if model == "translation":
            med_t = translation_displacement(tracked_points, mask)          # (N,2)
            proj_x = pts0[None, :, 0] + med_t[:, None, 0]                   # 共识轨迹 x 分量
            mproj = mx + med_t[:, 0]
        elif model == "homography":
            h = params.astype(np.float64)
            den = h[:, 6][:, None] * pts0[None, :, 0] + h[:, 7][:, None] * pts0[None, :, 1] + 1.0
            num = (h[:, 0][:, None] * pts0[None, :, 0] + h[:, 1][:, None] * pts0[None, :, 1]
                   + h[:, 2][:, None])
            proj_x = num / den  # 共识轨迹（H_i·p0 的 x 分量）
            mden = h[:, 6] * mx + h[:, 7] * my + 1.0
            mproj = (h[:, 0] * mx + h[:, 1] * my + h[:, 2]) / mden
        else:
            raise ValueError(f"未知共识模型: {model}")
        resid = cur[:, :, 0] - proj_x  # 扣除共识相机运动后的残差（慢漂/结构分量在此显形）
        # 标靶模板同样扣除共识相机分量（原始标靶信号含相机共模，会稀释相关）
        tdx_clean = target_dx.astype(np.float64)[: len(resid)] - mproj
        tdx_clean = (tdx_clean - tdx_clean.mean()) / (tdx_clean.std() + 1e-12)
        rz = (resid - resid.mean(axis=0)) / (resid.std(axis=0) + 1e-12)
        cors = np.abs(rz.T @ tdx_clean / len(tdx_clean))
        print(f"  [诊断] 残差-标靶残差相关: 中位 {np.median(cors):.3f} "
              f"p75 {np.percentile(cors, 75):.3f} p90 {np.percentile(cors, 90):.3f} "
              f"max {cors.max():.3f}（阈值 {corr_thresh}，点数 {len(cors)}）")
        bad = cors > corr_thresh
        if not bad.any() or (mask.sum() - int(bad.sum())) < 4:
            break
        idx = np.where(mask)[0]
        mask[idx[bad]] = False
        print(f"  [目标相关剔除] |ρ|>{corr_thresh} → 剔除 {int(bad.sum())} 点，余 {int(mask.sum())}")
        if model == "homography":
            H_list, params = estimate_homography_from_inliers(tracked_points, mask, ransac_thresh)
    return H_list, params, mask



# =========================================================================
# 模块 A 选点与分类、模块 C 守卫与平移降级、等价校正路径
# =========================================================================

# 相机运动共识所需的最少彼此一致的背景点（单应 8 自由度、平移 2 自由度的最低要求之上）
MIN_CONSENSUS = 4


def block_std_map(gray: np.ndarray, block_radius: int) -> np.ndarray:
    """逐中心的 (2b+1)×(2b+1) 块灰度标准差（积分图实现）。

    返回 (H-2b, W-2b)，元素 [y-b, x-b] 是以 (x, y) 为中心的块。
    """
    b = block_radius
    g = gray.astype(np.float64)
    ii = cv2.integral(g)
    ii2 = cv2.integral(g * g)
    k = float((2 * b + 1) ** 2)
    s = (ii[2 * b + 1:, 2 * b + 1:] - ii[:-2 * b - 1, 2 * b + 1:]
         - ii[2 * b + 1:, :-2 * b - 1] + ii[:-2 * b - 1, :-2 * b - 1])
    s2 = (ii2[2 * b + 1:, 2 * b + 1:] - ii2[:-2 * b - 1, 2 * b + 1:]
          - ii2[2 * b + 1:, :-2 * b - 1] + ii2[:-2 * b - 1, :-2 * b - 1])
    mean = s / k
    return np.sqrt(np.maximum(s2 / k - mean ** 2, 0.0))



def select_cell_texture_points(
    gray: np.ndarray,
    mask: np.ndarray | None = None,
    cell: int = 80,
    per_cell: int = 2,
    block_radius: int = 20,
    step: int = 10,
    min_dist: int = 20,
    min_std: float = 3.0,
    block_inside_mask: bool = True,
) -> np.ndarray:
    """空间分格选点，格内取块纹理最强处。

    均匀网格只在格位上评估纹理，高纹理位置大量落在格位之间；
    本函数保留均匀的空间分配（每格 per_cell 个点，内点分布满足单应估计的几何条件），
    把格内的点移到纹理最强处：格内以 step 为步长布候选，按块 std 降序取 per_cell 个，
    两点间距不小于 min_dist。

    Returns
    -------
    np.ndarray
        (M, 1, 2) float32 选点。
    """
    b = block_radius
    h, w = gray.shape
    std_map = block_std_map(gray, b)
    ys = np.arange(b, h - b, step)
    xs = np.arange(b, w - b, step)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    score = std_map[yy - b, xx - b]
    valid = score >= min_std
    if mask is not None:
        m = (np.asarray(mask) > 0.5).astype(np.float32)
        if block_inside_mask:
            cover = cv2.boxFilter(m, -1, (2 * b + 1, 2 * b + 1),
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0.0)
            valid &= cover[yy, xx] >= 1.0 - 1e-6
        else:
            valid &= m[yy, xx] > 0.5
    score = np.where(valid, score, -1.0)
    span = max(1, cell // step)
    chosen: list[tuple[float, float]] = []
    by_cell: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for r0 in range(0, len(ys), span):
        for c0 in range(0, len(xs), span):
            blk = score[r0:r0 + span, c0:c0 + span]
            taken: list[tuple[float, float]] = []
            near = [p for (rr, cc), lst in by_cell.items()
                    if rr in (r0 - span, r0) and cc in (c0 - span, c0, c0 + span) for p in lst]
            for idx in np.argsort(-blk, axis=None):
                y, x = float(ys[r0 + idx // blk.shape[1]]), float(xs[c0 + idx % blk.shape[1]])
                if blk.ravel()[idx] < min_std:
                    break
                if all((x - px) ** 2 + (y - py) ** 2 >= min_dist ** 2 for px, py in near + taken):
                    taken.append((x, y))
                    if len(taken) >= per_cell:
                        break
            by_cell[(r0, c0)] = taken
            chosen.extend(taken)
    return np.array(chosen, dtype=np.float32).reshape(-1, 1, 2)


def classify_by_marker_differential(
    tracked_points: np.ndarray,
    marker_px: np.ndarray,
    rel_thresh: float = 0.03,
    min_coherence: float = 0.6,
    min_layer_frac: float = 0.15,
    min_layer_pts: int = 8,
    axis: int | None = None,
    use_coherence: bool = False,
) -> tuple[np.ndarray, dict]:
    """标靶差分一致性分类（模块 A）：可跟踪点里哪些是背景。

    相机的共同运动同时出现在标靶和所有点的轨迹里，点轨迹减去标靶轨迹后大部分抵消
    （纯平动完全抵消，转动只剩一个小的空间渐变）。
      ① 去结构簇（默认只做这一步）。与结构刚性相连的点同标靶一起运动，差分接近零；
         差分能量与标靶自身运动能量之比低于 rel_thresh 的点判为结构点，其余全部作为
         背景候选交模块 C。以标靶能量作尺度，判据与结构点、背景点的数量比例无关。
      ② 挑背景层（可选，use_coherence=True 时启用，默认关闭）。取余下点差分的中位波形，
         差分与它的相关系数不低于 min_coherence 的点判为背景。只在一致层的点数达到
         余下点的 min_layer_frac 且不少于 min_layer_pts 时启用；不启用时背景占多数就余点
         全部保留，结构占多数（超过一半的点被判为结构点）则视为没有可辨识的背景，
         全部保留并在 info 里标记 fallback，由模块 C 的末道自检报告。
    默认关闭 ② 的原因：余点的差分常被各自的漂移和边缘滑动主导，与中位波形最一致的
    点未必是真实背景；模块 C 先按标靶残差剔除、再对最终内点做守卫并寻找最大一致簇，
    已覆盖这一作用，第二步只作可选对照保留。
    余点不足 4 个时不分类、全部保留交模块 C，并标记 fallback。

    axis 给出测量轴（振动所在图像轴）时，② 的相关只看该轴分量：块匹配在直线上有
    孔径问题，点会沿边缘滑动，但滑动只发生在边缘方向，因此一致性只看测量轴分量。
    ① 的能量比仍按两个分量算。
    axis=None 时 ② 按两个分量的方差加权相关计算。

    Parameters
    ----------
    tracked_points : np.ndarray
        (N, K, 1, 2) 全程有效点的轨迹。
    marker_px : np.ndarray
        (N, 2) 标靶中心像素坐标。
    rel_thresh : float
        判为结构点的最大能量比（差分能量 ÷ 标靶运动能量）。
    min_coherence : float
        判为背景点的最小加权相关系数（第二步）。
    min_layer_frac : float
        启用第二步所需的一致层占比（一致层点数 ÷ 余下点数）。
    min_layer_pts : int
        启用第二步所需的一致层最少点数。
    axis : int | None
        测量轴索引；给出时第二步的相关只看该轴分量，None 按两个分量算。
    use_coherence : bool
        是否启用第二步；False（默认）时只做第一步，余点全部保留。

    Returns
    -------
    tuple[np.ndarray, dict]
        is_background (K,) bool；info 含能量比与一致性分位数、点数、一致层占比、
        第二步是否启用、fallback。
    """
    cur = tracked_points[:, :, 0, :].astype(np.float64)
    md = np.asarray(marker_px, dtype=np.float64)
    md = md - md[0]
    diff = cur - cur[0][None] - md[:, None, :]                       # (N,K,2) 差分位移
    ratio = (diff ** 2).sum(axis=2).sum(axis=0) / max(float((md ** 2).sum()), 1e-12)
    rest = ratio >= rel_thresh
    coh = np.full(len(ratio), np.nan)
    is_bg = np.zeros(len(ratio), dtype=bool)
    fallback = False
    layer_frac = 0.0
    coherence_applied = False
    if int(rest.sum()) < 4:
        note = "余点不足，不分类"
    elif not use_coherence:
        is_bg[rest] = True
        note = "一致性筛选关闭，余点全留"
    else:
        dk = diff[:, rest, :]                                        # (N,K',2)
        if axis is None:
            med = np.median(dk, axis=1)
            rz = (dk - dk.mean(axis=0)) / (dk.std(axis=0) + 1e-12)
            mz = (med - med.mean(axis=0)) / (med.std(axis=0) + 1e-12)
            w = med.var(axis=0) / max(float(med.var(axis=0).sum()), 1e-12)
            coh[rest] = (rz * mz[:, None, :]).mean(axis=0) @ w        # (K',) 加权相关
        else:
            dka = dk[:, :, axis]
            med = np.median(dka, axis=1)
            rz = (dka - dka.mean(axis=0)) / (dka.std(axis=0) + 1e-12)
            mz = (med - med.mean()) / (med.std() + 1e-12)
            coh[rest] = (rz * mz[:, None]).mean(axis=0)
        layer = np.abs(coh[rest]) >= min_coherence
        layer_frac = float(layer.mean())
        coherence_applied = int(layer.sum()) >= max(min_layer_pts, min_layer_frac * len(layer))
        if coherence_applied:
            is_bg[rest] = layer
            note = "启用"
        elif float((~rest).mean()) <= 0.5:
            is_bg[rest] = True          # 背景占多数：余点全留，交模块 C 投票
            note = "不启用，余点全留"
        else:
            # 结构占多数而余点不成层：整幅几乎都在随结构运动、没有可辨识的背景，
            # 不做分类（is_bg 保持全 False，下面统一置 fallback），由末道自检报告
            note = "不启用；结构占多数且余点不成层，不分类"
    if int(is_bg.sum()) < 4:
        is_bg[:] = True
        fallback = True
    coh_rest = coh[rest]
    info = {"ratio_quantiles": np.percentile(ratio, [0, 5, 25, 50, 75, 95, 100]).tolist(),
            "coherence_quantiles": (np.nanpercentile(coh_rest, [0, 25, 50, 75, 100]).tolist()
                                    if coh_rest.size and not np.isnan(coh_rest).all() else []),
            "layer_frac": layer_frac, "coherence_applied": coherence_applied,
            "n_points": int(len(ratio)), "n_structure": int((~rest).sum()),
            "n_background": int(is_bg.sum()), "fallback": fallback}
    print("  [标靶差分分类] 能量比分位数 "
          + "/".join(f"{q:.2g}" for q in info["ratio_quantiles"])
          + f" | 阈值 {rel_thresh:g} → 结构点 {int((~rest).sum())}，余 {int(rest.sum())}"
          + " | 余点一致性分位数 " + "/".join(f"{q:.2f}" for q in info["coherence_quantiles"])
          + f" | 一致层占比 {layer_frac:.2f}（需 {min_layer_frac:g}）→ {note}"
          + f"，背景点 {int(is_bg.sum())}")
    return is_bg, info


def marker_projection(params_8dof: np.ndarray, marker_xy: tuple[float, float]) -> np.ndarray:
    """单应参数序列 (N,8) 作用于一点，返回 (N,2) 逐帧映射位置。"""
    h = np.asarray(params_8dof, dtype=np.float64)
    mx, my = float(marker_xy[0]), float(marker_xy[1])
    den = h[:, 6] * mx + h[:, 7] * my + 1.0
    px = (h[:, 0] * mx + h[:, 1] * my + h[:, 2]) / den
    py = (h[:, 3] * mx + h[:, 4] * my + h[:, 5]) / den
    return np.column_stack([px, py])


def translation_displacement(tracked_points: np.ndarray, inlier_mask: np.ndarray) -> np.ndarray:
    """平移模型（2 自由度）的相机运动：逐帧内点位移的各分量中位数，(N,2) px。"""
    cur = tracked_points[:, inlier_mask, 0, :].astype(np.float64)
    return np.median(cur - cur[0][None], axis=1)


def translation_consensus(
    tracked_points: np.ndarray,
    resid_rms_px: float = 3.0,
    min_consensus: int = MIN_CONSENSUS,
    axis: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """平移共识（模块 C 的平移路径）：位移轨迹彼此一致的最大点簇。

    中位数最多容忍一半污染；真实背景为少数时中位平移会被漂移点带偏。这里按
    两两轨迹差的 RMS 找最大相互一致簇：以一致邻居最多的点为种子，取与种子一致的
    点成簇，再以簇的中位平移为共识复核（轨迹与共识的 RMS 不超过 resid_rms_px），
    复核迭代到点数不再变化。

    Parameters
    ----------
    tracked_points : np.ndarray
        (N, K, 1, 2) 背景候选点的轨迹。
    resid_rms_px : float
        两条轨迹（或轨迹与共识）一致的 RMS 上限。
    min_consensus : int
        成簇所需的最少点数；不足时返回全 False 的掩码。
    axis : int | None
        测量轴；给出时一致性只看该轴分量（直边缘上的孔径滑动只污染边缘方向）。

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        inlier_mask (K,) bool；cam (N,2) 簇内逐帧中位平移（无簇时全零）。
    """
    rel = tracked_points[:, :, 0, :].astype(np.float64)
    rel = rel - rel[0][None]                                          # (N,K,2)
    if axis is not None:
        flat = rel[:, :, axis]                                        # (N,K)
        gram = flat.T @ flat / flat.shape[0]
    else:
        gram = sum((rel[:, :, a].T @ rel[:, :, a]) / rel.shape[0] for a in range(2))
    k = tracked_points.shape[1]
    nrm = np.diag(gram)
    dist = np.sqrt(np.maximum(nrm[:, None] + nrm[None, :] - 2.0 * gram, 0.0))   # 两两轨迹差的 RMS
    agree = dist <= resid_rms_px
    score = agree.sum(axis=1)
    seed = int(np.argmax(score))
    inl = agree[seed].copy()
    if int(inl.sum()) < min_consensus:
        return np.zeros(k, dtype=bool), np.zeros((rel.shape[0], 2))
    for _ in range(3):
        cam = np.median(rel[:, inl], axis=1)
        dev = rel[:, :, axis] - cam[:, axis][:, None] if axis is not None else \
            np.sqrt(((rel - cam[:, None, :]) ** 2).sum(axis=2))
        new = np.sqrt((dev ** 2).mean(axis=0)) <= resid_rms_px
        if new.sum() < min_consensus or np.array_equal(new, inl):
            break
        inl = new
    cam = np.median(rel[:, inl], axis=1)
    return inl, cam


def _loo_marker_spread(p0: np.ndarray, cur: np.ndarray, marker_xy: tuple[float, float]) -> np.ndarray:
    """留一法敏感性：依次剔除一个内点、按线性 DLT 重拟合单应，标靶处映射位置的离散度。

    p0, cur 为 (K,2) 的参考与当前坐标，返回 (2,) 各分量的留一标准差（px）。
    线性最小二乘的留一预测有闭式解，不必做 K 次重拟合：
      Δ_k = H_q (AᵀA)⁻¹ a_kᵀ (I − a_k (AᵀA)⁻¹ a_kᵀ)⁻¹ e_k
    e_k 是第 k 点的代数残差（2 维），H_q 把参数映射为标靶处的预测。坐标先做
    Hartley 归一化。K<6 或杠杆矩阵奇异时返回 inf（该点集无法给出稳定外推）。
    """
    k = len(p0)
    if k < 6:
        return np.full(2, np.inf)
    r0 = np.mean(np.linalg.norm(p0 - p0.mean(0), axis=1))
    r1 = np.mean(np.linalg.norm(cur - cur.mean(0), axis=1))
    if r0 < 1e-9 or r1 < 1e-9:
        return np.full(2, np.inf)
    c0, s0 = p0.mean(0), np.sqrt(2.0) / r0
    c1, s1 = cur.mean(0), np.sqrt(2.0) / r1
    pn, qn = (p0 - c0) * s0, (cur - c1) * s1
    x, y, u, v = pn[:, 0], pn[:, 1], qn[:, 0], qn[:, 1]
    z, o = np.zeros(k), np.ones(k)
    a1 = np.column_stack([x, y, o, z, z, z, -x * u, -y * u])
    a2 = np.column_stack([z, z, z, x, y, o, -x * v, -y * v])
    amat = np.empty((k, 2, 8))
    amat[:, 0], amat[:, 1] = a1, a2
    bvec = np.column_stack([u, v])
    a2d, b2d = amat.reshape(2 * k, 8), bvec.ravel()
    try:
        inv = np.linalg.inv(a2d.T @ a2d)
        hvec = inv @ a2d.T @ b2d
        res = amat @ hvec - bvec                                   # (K,2) 代数残差
        ma = np.einsum("ij,kaj->kai", inv, amat)                    # (AᵀA)⁻¹ a_kᵀ
        lev = np.einsum("kai,kbj->kab", amat, ma)                   # a_k (AᵀA)⁻¹ a_kᵀ
        mx, my = (np.asarray(marker_xy, dtype=np.float64) - c0) * s0
        den = hvec[6] * mx + hvec[7] * my + 1.0
        qx = (hvec[0] * mx + hvec[1] * my + hvec[2]) / den
        qy = (hvec[3] * mx + hvec[4] * my + hvec[5]) / den
        hq = np.array([[mx, my, 1.0, 0.0, 0.0, 0.0, -qx * mx, -qx * my],
                       [0.0, 0.0, 0.0, mx, my, 1.0, -qy * mx, -qy * my]])
        hqk = np.einsum("ai,kbi->kab", hq, ma)                      # (K,2,2)
        step = np.linalg.solve(np.eye(2)[None] - lev, res[:, :, None])
        delta = np.einsum("kab,kb->ka", hqk, step[:, :, 0])
    except np.linalg.LinAlgError:
        return np.full(2, np.inf)
    return delta.std(axis=0) / s1


def camera_motion_guard(
    tracked_points: np.ndarray,
    inlier_mask: np.ndarray,
    params_8dof: np.ndarray,
    marker_xy: tuple[float, float],
    motion_px: float = 1.0,
    n_loo_frames: int = 400,
) -> dict:
    """相机运动守卫：内点几何能否支撑把单应外推到标靶位置。

    三条判据的统计量：
      ① 覆盖：标靶到内点包围盒边界的距离，负值表示标靶在盒外；
      ② 外推因子：单应在标靶处的位移偏离内点中位位移的幅度 ÷ 内点运动幅值；
      ③ 留一离散度：逐点剔除后重拟合，标靶处映射位置的标准差（px）。
    统计只在有明显运动的帧上做（内点中位位移 > motion_px）。

    Returns
    -------
    dict
        coverage_margin_px、n_inliers、n_motion_frames、extrap_ratio_med / _p95、
        loo_spread_med / _p95（px）、loo_inf_frac。
    """
    pts = tracked_points[:, inlier_mask, 0, :].astype(np.float64)  # (N,K,2)
    p0 = pts[0]
    m = np.asarray(marker_xy, dtype=np.float64)
    cam_h = marker_projection(params_8dof, marker_xy) - m
    med = np.median(pts - p0[None], axis=1)
    mag = np.linalg.norm(med, axis=1)
    act = np.flatnonzero(mag > motion_px)
    lo, hi = p0.min(axis=0), p0.max(axis=0)
    margin = np.minimum(m - lo, hi - m)
    out = {"coverage_margin_px": float(margin.min()), "n_inliers": int(len(p0)),
           "n_motion_frames": int(len(act))}
    if len(act) == 0:
        out.update(extrap_ratio_med=0.0, extrap_ratio_p95=0.0,
                   loo_spread_med=0.0, loo_spread_p95=0.0, loo_inf_frac=0.0)
        return out
    dev = np.linalg.norm(cam_h - med, axis=1)
    ratio = dev[act] / np.maximum(mag[act], 1e-6)
    idx = act if len(act) <= n_loo_frames else act[np.linspace(0, len(act) - 1, n_loo_frames).astype(int)]
    loo = np.array([np.linalg.norm(_loo_marker_spread(p0, pts[i], marker_xy)) for i in idx])
    out.update(extrap_ratio_med=float(np.median(ratio)), extrap_ratio_p95=float(np.percentile(ratio, 95)),
               loo_spread_med=float(np.median(loo)), loo_spread_p95=float(np.percentile(loo, 95)),
               loo_inf_frac=float(np.mean(~np.isfinite(loo))))
    return out


def correct_target_displacement(
    marker_px: np.ndarray,
    cam_disp_px: np.ndarray,
    mm_per_px: float,
    axis: int = 0,
) -> np.ndarray:
    """等价校正路径：标靶像素位移扣除标靶处的相机运动，再换算为毫米。

    与"逐帧施加逆变换后重新检测标靶"在数值上等价，但不必整帧 warp 与二次检测；
    平移降级模型的校正也走这一条路径。marker_px、cam_disp_px 均为 (N,2)。
    """
    mp = np.asarray(marker_px, dtype=np.float64)
    d = mp - mp[0] - np.asarray(cam_disp_px, dtype=np.float64)
    return d[:, axis] * float(mm_per_px)


def exclude_candidates_near_structure(
    pts0: np.ndarray,
    is_background: np.ndarray,
    block_radius: int = 20,
    dilate_frac: float = 0.1,
) -> tuple[np.ndarray, dict]:
    """结构邻域过滤（模块 A 可选判据）：把块与结构邻域重叠的背景候选剔除。

    机理：挨着振动结构的背景块，块内混入结构像素后 NCC 最佳匹配随结构同动。把差分
    分类判为结构点的位置栅格化，按 block_radius×(1+dilate_frac) 膨胀出结构邻域，
    与邻域重叠的背景候选一律剔除。只用轨迹与标靶信息，无新先验。

    Returns
    -------
    tuple[np.ndarray, dict]
        过滤后的 is_background (K,) bool；info 含剔除数与膨胀半径。
    """
    info = {"excluded": 0, "dilate_radius_px": 0.0, "applied": False}
    bg = np.flatnonzero(is_background)
    struct = np.flatnonzero(~is_background)
    if len(struct) == 0 or len(bg) == 0:
        return is_background, info
    pts = np.asarray(pts0, dtype=np.float64)
    r = float(block_radius) * (1.0 + float(dilate_frac))
    # 结构点栅格化（1=结构），按 r 膨胀出结构邻域；再把邻域按块半径膨胀——
    # 候选中心落在其中即"块与邻域重叠"（等价于盒覆盖检查）
    img, origin, cell = _rasterize_points(pts[struct], r)
    grown = cv2.dilate(img, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (max(2 * int(round(r / cell)) + 1, 3),) * 2))
    reach = cv2.dilate(grown, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (max(2 * int(round(block_radius / cell)) + 1, 3),) * 2))
    keep_bg = np.asarray(is_background, dtype=bool).copy()   # 只允许剔除，绝不放回结构点
    for j in bg:
        x, y = pts[j]
        gx = int(round((x - origin[0]) / cell))
        gy = int(round((y - origin[1]) / cell))
        if 0 <= gx < reach.shape[1] and 0 <= gy < reach.shape[0] and reach[gy, gx] > 0:
            keep_bg[j] = False
    info = {"excluded": int((~keep_bg[bg]).sum()), "dilate_radius_px": r,
            "n_structure_seeds": int(len(struct)), "applied": True}
    print(f"  [结构邻域过滤] 结构点 {len(struct)}，膨胀半径 {r:.0f}px → 剔除重叠背景候选 "
          f"{info['excluded']}/{len(bg)}")
    return keep_bg, info


def _rasterize_points(pts: np.ndarray, radius_px: float):
    """点集栅格化为 bool 图（1=点），返回 (img, origin, cell)。cell 取 radius/4，保证膨胀核粒度够细。"""
    cell = max(float(radius_px) / 4.0, 2.0)
    lo = pts.min(axis=0) - 4 * radius_px
    hi = pts.max(axis=0) + 4 * radius_px
    w = int((hi[0] - lo[0]) / cell) + 1
    h = int((hi[1] - lo[1]) / cell) + 1
    img = np.zeros((h, w), dtype=np.uint8)
    gx = np.round((pts[:, 0] - lo[0]) / cell).astype(int)
    gy = np.round((pts[:, 1] - lo[1]) / cell).astype(int)
    img[gy, gx] = 1
    return img, (float(lo[0]), float(lo[1])), cell


def estimate_camera_motion(
    tracked_points: np.ndarray,
    marker_px: np.ndarray,
    ransac_thresh: float = 2.0,
    vote_thresh: float = 0.75,
    rel_thresh: float = 0.03,
    min_coherence: float = 0.6,
    min_layer_frac: float = 0.15,
    min_layer_pts: int = 8,
    axis: int | None = None,
    use_coherence: bool = False,
    corr_thresh: float = 0.5,
    resid_rms_px: float = 3.0,
    cov_min_px: float = 0.0,
    extrap_max: float = 1.0,
    loo_max_px: float = 1.5,
    use_classification: bool = True,
    exclude_near_structure: bool = False,
    block_radius: int = 20,
    dilate_frac: float = 0.1,
    force_model: str | None = None,
) -> dict:
    """模块 A 分类与模块 C 估计的入口（只在振动段上做）。

    输入全程有效候选点的轨迹 (N,K,1,2) 与标靶中心轨迹 (N,2)，输出标靶处的逐帧
    相机运动（px）、所用模型与诊断。流程：
      A   标靶差分一致性分类（classify_by_marker_differential）得背景点；
      C1  时域一致性投票（逐帧 RANSAC 单应，票率 vote_thresh）；内点不足或几何退化走平移；
      C4a 单应路径先按单应共识做残差相关剔除（与标靶运动相关的残差判为结构污染）；
      C3  相机运动守卫：对剔除后的最终内点算覆盖、外推因子、留一离散度，任一触发即降为平移
          ——守卫看的就是最终要用的那组点；
      C4b 平移路径取位移轨迹相互一致的最大点簇（translation_consensus，RMS 不超过
          resid_rms_px）为内点，再按平移共识做残差相关剔除。
    末道自检：最终内点的差分能量比中位数低于 rel_thresh 时，说明内点其实随结构
    运动、没有找到真实背景，标记 follows_marker 并告警。
    失败：投票、平移路径、残差相关剔除任一环节凑不出 MIN_CONSENSUS 个彼此一致的
    背景点，就没有可用的相机运动共识，返回 model="failed"、相机运动置零、
    reliable=False，不做校正——不用"全算内点"兜底。
    axis 为测量轴（振动所在图像轴）：分类第二步与平移路径的一致性只看该轴分量，
    理由见 classify_by_marker_differential（直边缘上的孔径滑动只污染边缘方向）。
    use_classification=False 跳过模块 A（消融的删 A 臂）；force_model 指定
    "homography" 或 "translation" 时跳过守卫判定（消融的守卫对照臂）。

    Returns
    -------
    dict
        cam_disp_px (N,2)、model ∈ {"homography", "translation", "failed"}、params_8dof
        （单应模型时，否则 None）、is_background (K,)、background_idx、inlier_mask
        （背景点上的最终内点掩码）、guard、triggers、class_a、inlier_ratio_median、
        follows_marker、failure、reliable。
    """
    marker_px = np.asarray(marker_px, dtype=np.float64)[: tracked_points.shape[0]]
    marker0 = (float(marker_px[0, 0]), float(marker_px[0, 1]))
    tdx = marker_px[:, 0] - marker_px[0, 0]
    if use_classification:
        is_bg, ainfo = classify_by_marker_differential(
            tracked_points, marker_px, rel_thresh, min_coherence, min_layer_frac, min_layer_pts, axis, use_coherence)
        if exclude_near_structure:
            is_bg, ex_info = exclude_candidates_near_structure(
                tracked_points[0, :, 0, :], is_bg, block_radius=block_radius, dilate_frac=dilate_frac)
            ainfo = {**ainfo, "near_structure": ex_info}
    else:
        is_bg, ainfo = np.ones(tracked_points.shape[1], dtype=bool), {"skipped": True}
    bg_idx = np.flatnonzero(is_bg)
    if len(bg_idx) < 4:
        raise RuntimeError(f"差分分类后背景点不足 ({len(bg_idx)})，无法估计相机运动")
    bg = tracked_points[:, bg_idx]

    # C1 投票 + C2 几何退化判断。一致点不足时不兜底：凑不出 4 个彼此一致的背景点，
    # 就没有可用的相机运动共识，直接判失败。
    inl, _, _ = ransac_inlier_screening_homography(bg, ransac_thresh=ransac_thresh, inlier_ratio_thresh=vote_thresh)
    n_vote = int(inl.sum())
    homography_ok = n_vote >= MIN_CONSENSUS and _inliers_estimate_ok(bg, inl)
    triggers: list[str] = []
    guard: dict = {}
    model = "translation"
    params2, inl2, cam = None, None, None
    failure = ""
    if not homography_ok:
        triggers.append("degenerate")
        print(f"  [模块C] 投票内点 {n_vote}/{bg.shape[1]}，不足 {MIN_CONSENSUS} 个或几何退化 → 平移")
    elif force_model != "translation":
        # C4a 单应路径：先按单应共识做残差相关剔除
        _, params_h, inl_h = refine_inliers_by_target_residual(
            bg, inl, tdx, marker0, ransac_thresh=ransac_thresh, corr_thresh=corr_thresh, model="homography")
        if int(inl_h.sum()) < MIN_CONSENSUS:
            triggers.append("degenerate")
            print(f"  [模块C] 投票内点 {n_vote}/{bg.shape[1]}，残差相关剔除后不足 {MIN_CONSENSUS} 个 → 平移")
        else:
            # C3 守卫：对剔除后的最终内点算。守卫看的就是最终要用的那组点。实测中曾有
            # 投票内点被漂移点撑到全幅（覆盖 +455px），剔除后只剩左墙 66 点、标靶在包围盒外
            # 300px，守卫若在剔除前算就漏掉了。
            guard = camera_motion_guard(bg, inl_h, params_h, marker0)
            if guard["coverage_margin_px"] < cov_min_px:
                triggers.append("coverage")
            if guard["extrap_ratio_p95"] > extrap_max:
                triggers.append("extrapolation")
            if guard["loo_spread_p95"] > loo_max_px:
                triggers.append("loo_spread")
            print(f"  [模块C] 投票内点 {n_vote}/{bg.shape[1]} → 剔除后 {int(inl_h.sum())} | 覆盖裕量 "
                  f"{guard['coverage_margin_px']:.0f}px 外推 p95 {guard['extrap_ratio_p95']:.2f} "
                  f"留一 p95 {guard['loo_spread_p95']:.2f}px | 触发 {triggers if triggers else '无'}")
            if not triggers or force_model == "homography":
                model, params2, inl2 = "homography", params_h, inl_h
                cam = marker_projection(params_h, marker0) - np.asarray(marker0)
                if force_model == "homography" and triggers:
                    print("  [模块C] 强制保留单应（守卫对照臂）")
    if model == "translation":
        # C4b 平移路径：位移轨迹相互一致的最大点簇，再按平移共识做残差相关剔除
        inl_t, _ = translation_consensus(bg, resid_rms_px=resid_rms_px, axis=axis)
        print(f"  [平移路径] 位移轨迹相互一致（RMS ≤ {resid_rms_px:g}px"
              + (f"，只看轴 {axis}" if axis is not None else "") + f"）的最大点簇 {int(inl_t.sum())}/{len(inl_t)}")
        if int(inl_t.sum()) < MIN_CONSENSUS:
            failure = "背景候选中没有相互一致的点簇"
        else:
            _, _, inl2 = refine_inliers_by_target_residual(
                bg, inl_t, tdx, marker0, ransac_thresh=ransac_thresh, corr_thresh=corr_thresh, model="translation")
            cam, params2 = translation_displacement(bg, inl2), None
            failure = "残差相关剔除后一致点不足" if int(inl2.sum()) < MIN_CONSENSUS else ""

    if failure:
        print(f"  [失败] {failure}（投票内点 {n_vote}/{bg.shape[1]}）：没有可用的背景共识，不做校正")
        triggers.append("no_consensus")
        return {"cam_disp_px": np.zeros_like(marker_px, dtype=np.float64), "model": "failed", "params_8dof": None,
                "is_background": is_bg, "background_idx": bg_idx,
                "inlier_mask": np.zeros(len(bg_idx), dtype=bool), "guard": guard, "triggers": triggers,
                "class_a": ainfo, "inlier_ratio_median": float("nan"), "follows_marker": False,
                "failure": failure, "reliable": False}

    # 末道自检
    cur_all = tracked_points[:, :, 0, :].astype(np.float64)
    md = marker_px - marker_px[0]
    diff = cur_all - cur_all[0][None] - md[:, None, :]
    ratio = (diff ** 2).sum(axis=2).sum(axis=0) / max(float((md ** 2).sum()), 1e-12)
    inlier_ratio = float(np.median(ratio[bg_idx[inl2]]))
    follows_marker = bool(inlier_ratio < rel_thresh)
    if follows_marker:
        print(f"  [警告] 最终内点的差分能量比中位数 {inlier_ratio:.2g} 低于 {rel_thresh:g}：内点随结构运动，"
              f"未找到真实背景，本次估计不可信")
    return {"cam_disp_px": cam, "model": model, "params_8dof": params2,
            "is_background": is_bg, "background_idx": bg_idx, "inlier_mask": inl2,
            "guard": guard, "triggers": triggers, "class_a": ainfo,
            "inlier_ratio_median": inlier_ratio, "follows_marker": follows_marker,
            "failure": "", "reliable": not follows_marker}


def select_and_track_background_candidates(
    frames: np.ndarray,
    cell: int = 80,
    per_cell: int = 2,
    block_radius: int = 20,
    step: int = 10,
    min_dist: int = 20,
    min_std: float = 3.0,
    search_margin: int = 24,
    ncc_min: float = 0.5,
):
    """候选点布设与跟踪（模块 A 布点、模块 B 跟踪）。

    在参考帧上按空间分格取纹理最强处布候选点，NCC 块匹配全程跟踪，只保留全程
    有效的点。返回 (traj, pts0, n_candidates, n_tracked)。
    """
    pts = select_cell_texture_points(frames[0], None, cell=cell, per_cell=per_cell,
                                     block_radius=block_radius, step=step, min_dist=min_dist, min_std=min_std)
    traj_all, valid, n_tracked = track_ncc_all_frames(frames, pts, block_radius=block_radius,
                                                      search_margin=search_margin, ncc_min=ncc_min)
    traj = traj_all[:, valid]
    pts0 = pts[valid, 0, :]
    print(f"  [模块A/B] 候选 {pts.shape[0]}（分格 {cell}px×{per_cell}）→ NCC 全程有效 {n_tracked}")
    return traj, pts0, int(pts.shape[0]), int(n_tracked)
