"""棋盘格相机标定。

基于 Zhang's method (OpenCV calibrateCamera), 估计:
    - 内参矩阵 K (fx, fy, cx, cy)
    - 畸变系数 (k1, k2, p1, p2, k3)
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from rich.progress import Progress


class CameraCalibrator:
    """棋盘格相机标定器。

    Parameters
    ----------
    board_size : tuple[int, int]
        棋盘格**内角点**数 (列, 行)。如 9×6 表示 10×7 方格。
    square_size : float
        方格边长 (mm)。用于尺度恢复, 不在内参矩阵中。

    Attributes
    ----------
    camera_matrix : np.ndarray, shape (3, 3)
        内参矩阵 K。
    dist_coeffs : np.ndarray, shape (5,)
        畸变系数 [k1, k2, p1, p2, k3]。
    reprojection_error : float
        重投影均方根误差 (px)。
    image_size : tuple[int, int]
        图像尺寸 (宽, 高)。
    """

    def __init__(self, board_size: tuple[int, int] = (9, 6), square_size: float = 25.0) -> None:
        self._board_size = board_size
        self._square_size = square_size
        self.camera_matrix: np.ndarray | None = None
        self.dist_coeffs: np.ndarray | None = None
        self.reprojection_error: float = 0.0
        self.image_size: tuple[int, int] | None = None

    @property
    def board_size(self) -> tuple[int, int]:
        return self._board_size

    @property
    def square_size(self) -> float:
        return self._square_size

    def calibrate_from_images(self, image_pattern: str | Path) -> CameraCalibrator:
        """从一组棋盘格图像标定相机。

        Parameters
        ----------
        image_pattern : str | Path
            glob 模式, 如 ``"calib_images/*.jpg"``。

        Returns
        -------
        self

        Notes
        -----
        建议拍摄 15-30 张不同角度/位置的棋盘格图像,
        棋盘格需完整可见, 覆盖画面四个角。
        """
        pattern = str(image_pattern)
        img_paths = sorted(Path(".").glob(pattern)) if "*" in pattern else [Path(pattern)]
        if not img_paths:
            raise FileNotFoundError(f"未找到图像: {pattern}")

        objp = np.zeros((self._board_size[0] * self._board_size[1], 3), np.float32)
        objp[:, :2] = (
            np.mgrid[0 : self._board_size[0], 0 : self._board_size[1]].T.reshape(-1, 2)
            * self._square_size
        )

        obj_points: list[np.ndarray] = []
        img_points: list[np.ndarray] = []
        size: tuple[int, int] | None = None

        for p in img_paths:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if size is None:
                size = (img.shape[1], img.shape[0])
            ret, corners = cv2.findChessboardCorners(
                img,
                self._board_size,
                cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
            )
            if not ret:
                continue
            corners_sub = cv2.cornerSubPix(
                img,
                corners,
                (11, 11),
                (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
            )
            obj_points.append(objp)
            img_points.append(corners_sub)

        if not obj_points:
            raise RuntimeError("没有成功检测到棋盘格的图像, 检查 board_size 或图像质量")

        self.image_size = size
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            obj_points,
            img_points,
            size,
            None,
            None,
        )
        self.camera_matrix = mtx
        self.dist_coeffs = dist.ravel()

        total_err = 0.0
        for i in range(len(obj_points)):
            proj, _ = cv2.projectPoints(
                obj_points[i],
                rvecs[i],
                tvecs[i],
                mtx,
                dist,
            )
            total_err += cv2.norm(img_points[i], proj, cv2.NORM_L2) / len(proj)
        self.reprojection_error = total_err / len(obj_points)
        return self

    @staticmethod
    def _compute_board_descriptor(
        corners: np.ndarray, board_size: tuple[int, int]
    ) -> np.ndarray:
        """从棋盘格角点计算姿态描述子（6D：仿射参数 + 中心位置）。

        拟合从理想网格到检测角点的仿射变换，将变换参数和板中心
        归一化后作为描述子，用于帧间多样性度量。
        """
        h, w = board_size
        # 理想网格坐标
        src_pts = np.mgrid[0:w, 0:h].T.reshape(-1, 2).astype(np.float32)
        # 检测角点 (N, 1, 2) → (N, 2)
        dst_pts = corners.reshape(-1, 2).astype(np.float32)
        # 拟合仿射变换 (2×3)
        affine_mat, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts)
        if affine_mat is None:
            affine_mat = np.eye(2, 3, dtype=np.float32)
        # 中心坐标
        cx = float(dst_pts[:, 0].mean())
        cy = float(dst_pts[:, 1].mean())
        # 拼接为 8D 描述子：[a11, a12, dx, a21, a22, dy, cx, cy]
        desc = np.concatenate([affine_mat.ravel(), [cx, cy]]).astype(np.float64)
        return desc

    @staticmethod
    def _select_diverse_frames(
        candidates: list[dict], n_select: int = 50
    ) -> list[dict]:
        """从候选帧中用最远点采样选取 n_select 个姿态最分散的帧。

        Parameters
        ----------
        candidates : list[dict]
            每个 dict 必须含 'descriptor' (ndarray,) 键。
        n_select : int
            目标选取帧数。

        Returns
        -------
        list[dict]
            选中的候选帧子集。
        """
        n = len(candidates)
        if n <= n_select:
            return candidates

        # 构建描述子矩阵并归一化
        descs = np.array([c["descriptor"] for c in candidates])
        descs = (descs - descs.mean(axis=0)) / (descs.std(axis=0) + 1e-10)

        # 最远点采样（Farthest Point Sampling）
        indices = [0]
        remaining = set(range(1, n))

        for _ in range(n_select - 1):
            best_dist = -1.0
            best_idx = -1
            for i in remaining:
                d_i = descs[i]
                # 到已选集合的最小欧氏距离
                min_dist = min(np.linalg.norm(d_i - descs[j]) for j in indices)
                if min_dist > best_dist:
                    best_dist = min_dist
                    best_idx = i
            if best_idx < 0:
                break
            indices.append(best_idx)
            remaining.remove(best_idx)

        return [candidates[i] for i in sorted(indices)]

    def calibrate_from_video(
        self,
        video_path: str | Path,
        frame_interval: int = 30,
        max_frames: int = 200,
        n_select: int = 50,
        cache_path: str | Path | None = None,
    ) -> CameraCalibrator:
        """从视频帧中智能选取姿态分散的棋盘格帧进行标定（新增）。

        此方法执行两次扫描：
          1. 第一遍：大步长扫描视频，检测所有包含棋盘格的帧，
             并为每帧计算姿态描述子（仿射参数 + 板中心位置）。
          2. 选取阶段：在候选帧上用最远点采样（Farthest Point
             Sampling）选取 ``n_select`` 个姿态最分散的帧，
             以覆盖尽可能丰富的角度 / 位置变化。
          3. 第二遍：仅用选中的帧运行 ``calibrateCamera``。

        这样避免了在 4K 分辨率下对数百帧进行棋盘格检测和
        ``calibrateCamera`` 的计算开销，且选取的少量帧在
        角度多样性上优于大量连续帧。

        Parameters
        ----------
        video_path : str | Path
            视频文件路径。
        frame_interval : int
            第一遍扫描的帧间隔（默认 30，4K 视频推荐 30-50）。
        max_frames : int
            最多保留的候选帧数（默认 200）。
        n_select : int
            最终用于标定的帧数（默认 50）。
        cache_path : str | Path | None
            JSON 缓存路径。

        Returns
        -------
        self
        """
        video_path = Path(video_path)

        # ---- 尝试加载缓存 ----
        if cache_path is not None:
            cache_path = Path(cache_path)
            if cache_path.exists():
                self = CameraCalibrator.load(cache_path)
                fx = self.camera_matrix[0, 0]
                fy = self.camera_matrix[1, 1]
                w, h = self.image_size
                print(f"  [缓存] 加载标定结果: {cache_path}")
                print(f"    fx={fx:.1f}, fy={fy:.1f}, 分辨率={w}x{h}")
                print(f"    重投影误差: {self.reprojection_error:.4f} px")
                return self

        # ---- 第一遍：大步长扫描，收集候选帧 ----
        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        size = (w, h)

        objp = np.zeros((self._board_size[0] * self._board_size[1], 3), np.float32)
        objp[:, :2] = (
            np.mgrid[0 : self._board_size[0], 0 : self._board_size[1]].T.reshape(-1, 2)
            * self._square_size
        )

        candidates: list[dict] = []
        frame_idx = 0

        print(f"  [第一遍] 大步长扫描 (间隔={frame_interval})，收集候选帧 ...")
        with Progress() as pg:
            task = pg.add_task("[cyan]扫描候选帧...", total=total)
            while cap.isOpened() and len(candidates) < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1
                if frame_idx % frame_interval != 0:
                    pg.update(task, advance=1)
                    continue

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                ret_cb, corners = cv2.findChessboardCorners(
                    gray,
                    self._board_size,
                    cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
                )
                if ret_cb:
                    corners_sub = cv2.cornerSubPix(
                        gray,
                        corners,
                        (11, 11),
                        (-1, -1),
                        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
                    )
                    desc = self._compute_board_descriptor(corners_sub, self._board_size)
                    candidates.append(
                        {
                            "frame_idx": frame_idx,
                            "objp": objp,
                            "corners": corners_sub,
                            "descriptor": desc,
                        }
                    )
                pg.update(task, advance=1)
        cap.release()

        print(f"  [候选] 检测到 {len(candidates)}/{frame_idx} 帧含有效棋盘格")

        if len(candidates) < 5:
            raise RuntimeError(
                f"仅找到 {len(candidates)} 帧有效棋盘格（需≥5），标定失败"
            )

        # ---- 选择姿态分散的帧 ----
        selected = self._select_diverse_frames(candidates, n_select=min(n_select, len(candidates)))
        print(
            f"  [选取] 从 {len(candidates)} 帧中选出 {len(selected)} 帧姿态分散的棋盘格"
        )

        # ---- 第二遍：仅用选中帧标定 ----
        obj_points = [s["objp"] for s in selected]
        img_points = [s["corners"] for s in selected]

        self.image_size = size
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            obj_points,
            img_points,
            size,
            None,
            None,
        )
        self.camera_matrix = mtx
        self.dist_coeffs = dist.ravel()
        self.reprojection_error = ret

        print(f"  [标定] 使用 {len(selected)} 帧")
        print(f"    fx={mtx[0, 0]:.1f}, fy={mtx[1, 1]:.1f}")
        print(f"    重投影误差: {ret:.4f} px")

        # ---- 保存缓存 ----
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.save(cache_path)
            print(f"  [缓存] 已保存: {cache_path}")

        return self

    def undistort(self, image: np.ndarray) -> np.ndarray:
        """校正图像畸变。

        Parameters
        ----------
        image : np.ndarray
            原始图像 (BGR 或灰度)。

        Returns
        -------
        np.ndarray
            畸变校正后的图像。
        """
        if self.camera_matrix is None or self.dist_coeffs is None:
            raise RuntimeError("请先调用 calibrate_from_images() 或 load()")
        return cv2.undistort(image, self.camera_matrix, self.dist_coeffs)

    def save(self, filepath: str | Path) -> None:
        """保存标定参数到 JSON 文件。"""
        if self.camera_matrix is None:
            raise RuntimeError("尚未标定")
        data = {
            "board_size": list(self._board_size),
            "square_size": self._square_size,
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "reprojection_error": self.reprojection_error,
            "image_size": list(self.image_size) if self.image_size else None,
        }
        Path(filepath).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, filepath: str | Path) -> CameraCalibrator:
        """从 JSON 文件加载标定参数。"""
        data = json.loads(Path(filepath).read_text(encoding="utf-8"))
        obj = cls(
            board_size=tuple(data["board_size"]),
            square_size=data["square_size"],
        )
        obj.camera_matrix = np.array(data["camera_matrix"], dtype=np.float64)
        obj.dist_coeffs = np.array(data["dist_coeffs"], dtype=np.float64)
        obj.reprojection_error = data["reprojection_error"]
        obj.image_size = tuple(data["image_size"]) if data["image_size"] else None
        return obj

    def __repr__(self) -> str:
        if self.camera_matrix is None:
            return "CameraCalibrator(未标定)"
        fx = self.camera_matrix[0, 0]
        fy = self.camera_matrix[1, 1]
        cx = self.camera_matrix[0, 2]
        cy = self.camera_matrix[1, 2]
        return (
            f"CameraCalibrator(\n"
            f"  K = [{fx:.1f}, {fy:.1f}, ({cx:.1f}, {cy:.1f})],\n"
            f"  reproj_err = {self.reprojection_error:.4f} px,\n"
            f"  image = {self.image_size}\n"
            f")"
        )
