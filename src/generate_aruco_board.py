"""生成 ArUco 标靶（120mm）A2 雪弗板打印排版（两组三合一）。

两组标靶各输出一张 A2（420×594mm）:
  - Sheet 1: IDs [0, 1, 2] ×4 each = 12 pcs
  - Sheet 2: IDs [3, 4, 5] ×4 each = 12 pcs

使用方法:
  1. 运行本脚本，得到 2 张 A2 排版 PNG
  2. 在打印店按 A2 尺寸（420×594mm）输出到雪弗板
  3. 按橙色裁剪线裁切
"""

import cv2
import numpy as np
from pathlib import Path

# =========================================================================
# 配置
# =========================================================================
ARUCO_DICT = cv2.aruco.DICT_4X4_50
MARKER_GROUPS = [[0, 1, 2], [3, 4, 5]]
MARKER_SIZE_MM = 120

A2_W_MM, A2_H_MM = 420, 594
DPI = 300
PX_PER_MM = DPI / 25.4

MARKER_PX = int(MARKER_SIZE_MM * PX_PER_MM)
A2_W_PX = int(A2_W_MM * PX_PER_MM)
A2_H_PX = int(A2_H_MM * PX_PER_MM)

GAP_MM = 8
GAP_PX = int(GAP_MM * PX_PER_MM)
CELL_PX = MARKER_PX + GAP_PX

N_COLS = 3  # 每行 3 个
N_ROWS = 4  # 共 4 行

USED_W = N_COLS * CELL_PX - GAP_PX
USED_H = N_ROWS * CELL_PX - GAP_PX
MARGIN_LEFT = (A2_W_PX - USED_W) // 2
MARGIN_TOP = (A2_H_PX - USED_H) // 2

# =========================================================================
# 生成
# =========================================================================
OUT_DIR = Path(__file__).resolve().parent.parent / "res"
OUT_DIR.mkdir(parents=True, exist_ok=True)

dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)

for group_idx, ids in enumerate(MARKER_GROUPS):
    label_suffix = "012" if group_idx == 0 else "345"

    # 预生成该组每个 ID 的标靶图像
    marker_imgs = {}
    for mid in ids:
        img = cv2.aruco.generateImageMarker(dictionary, mid, MARKER_PX)
        marker_imgs[mid] = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # A2 画布
    canvas = np.full((A2_H_PX, A2_W_PX, 3), 248, dtype=np.uint8)

    # 密铺排列：每行循环 IDs
    for row in range(N_ROWS):
        for col in range(N_COLS):
            mid = ids[col % 3]
            x = MARGIN_LEFT + col * CELL_PX
            y = MARGIN_TOP + row * CELL_PX
            canvas[y : y + MARKER_PX, x : x + MARKER_PX] = marker_imgs[mid]

            # 橙色裁剪线
            cv2.rectangle(canvas, (x, y), (x + MARKER_PX, y + MARKER_PX), (0, 128, 255), 2)

            # ID 标注（右上角）
            label = str(mid)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.putText(
                canvas,
                label,
                (x + MARKER_PX - tw - 6, y + th + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 128, 255),
                1,
            )

    # 信息标注
    info = (
        f"ArUco DICT_4X4_50  |  120mm  |  "
        f"A2 ({A2_W_MM}x{A2_H_MM}mm) @{DPI}DPI  |  "
        f"IDs: {','.join(str(i) for i in ids)} x4 each = 12 pcs"
    )
    cv2.putText(canvas, info, (MARGIN_LEFT, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1)

    # 保存
    out_path = OUT_DIR / f"aruco_A2_120mm_IDs_{label_suffix}.png"
    cv2.imwrite(str(out_path), canvas)
    print(f"  [生成] {out_path}")
    print(f"    IDs: {ids}  |  排版: {N_COLS}x{N_ROWS}={N_COLS * N_ROWS} 个/张")
    print(f"    每 ID 各 {N_ROWS} 个, 间距 {GAP_MM}mm")

print("\n完成！共 2 张 A2，送打印店输出。")
print(f"输出目录: {OUT_DIR}")
