"""工具包 — 相机操作、标定、合成振动、字体与指标计算等通用功能。"""

from .calibrate import CameraCalibrator
from .camera import read_frames
from .mock import apply_homography_vibration, generate_homography_vibration
