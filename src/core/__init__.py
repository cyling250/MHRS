"""核心包 — 标靶差分背景点判定、NCC 跟踪、鲁棒估计与 ArUco 标靶位移监测。"""

from .aruco import (
    compute_aruco_displacement,
    detect_aruco_all_frames,
    detect_marker_track,
    mm_per_pixel,
)
from .stabilization import (
    apply_homography_correction,
    estimate_camera_motion,
    params_to_homography,
    select_and_track_background_candidates,
)
