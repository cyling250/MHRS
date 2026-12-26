"""统一绘图基础设施 — 中文字体初始化。"""

from __future__ import annotations

import matplotlib

_FONT_SET = False


def _ensure_font() -> None:
    """确保全局使用可用的中文字体（优先 SimHei）。"""
    global _FONT_SET
    if _FONT_SET:
        return
    try:
        from matplotlib.font_manager import FontManager

        fm = FontManager()
        simhei_path = None
        for f in fm.ttflist:
            if "simhei" in f.name.lower():
                simhei_path = f.fname
                break
        if simhei_path is None:
            for f in fm.ttflist:
                if any(k in f.name.lower() for k in ("simhei", "heiti", "黑体", "noto sans cjk")):
                    simhei_path = f.fname
                    break

        if simhei_path:
            font_prop = {"family": matplotlib.font_manager.FontProperties(fname=simhei_path).get_name()}
        else:
            font_prop = {"family": "sans-serif", "sans-serif": ["SimHei", "Microsoft YaHei", "WenQuanYi Micro Hei"]}

        matplotlib.rcParams.update(
            {
                "font.family": font_prop.get("family", "sans-serif"),
                **({"font.sans-serif": font_prop.get("sans-serif", ["SimHei"])} if "sans-serif" in font_prop else {}),
                "axes.unicode_minus": False,
            }
        )
    except Exception:
        matplotlib.rcParams.update({"font.family": "sans-serif", "axes.unicode_minus": False})
    _FONT_SET = True
