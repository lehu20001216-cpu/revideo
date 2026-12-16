"""viewfinder_fx.py - 高保真相机取景框 HUD 视效合成图层生成与视频叠加"""

import math
import cv2
import numpy as np


def generate_viewfinder_overlay(
    width: int = 1920,
    height: int = 1080,
    rec_red: bool = True,
    opacity: float = 1.0,
) -> np.ndarray:
    """生成电影级透明通道相机取景框 HUD 图层 (BGRA)。

    按短边与 1080p 的比例自适应缩放几何元素与字号，在 1920x1080 下与原始布局一致，
    同时兼容 720p、4K、竖屏 9:16 及小尺寸测试帧而不会产生裁切或越界重叠。
    """
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise ValueError(f"width 与 height 必须为正整数: ({width!r}, {height!r})")
    if not math.isfinite(opacity):
        raise ValueError(f"opacity 必须为有限数值: {opacity!r}")
    op = float(np.clip(opacity, 0.0, 1.0))

    overlay = np.zeros((height, width, 4), dtype=np.uint8)
    if op == 0.0:
        return overlay

    scale = min(width, height) / 1080.0
    white = (255, 255, 255, int(round(225 * op)))
    red = (30, 30, 235, int(round(255 * op)))

    margin = max(4, int(round(55 * scale)))
    arm = max(6, int(round(90 * scale)))
    # 防止极小分辨率下左右/上下 L 形角标交叉
    arm = min(arm, max(2, (width - 2 * margin) // 3), max(2, (height - 2 * margin) // 3))
    th = max(1, int(round(3 * scale)))
    th_thin = max(1, int(round(2 * scale)))

    # 1. 四角 L 形取景标线
    cv2.line(overlay, (margin, margin), (margin + arm, margin), white, th)
    cv2.line(overlay, (margin, margin), (margin, margin + arm), white, th)
    cv2.line(overlay, (width - margin, margin), (width - margin - arm, margin), white, th)
    cv2.line(overlay, (width - margin, margin), (width - margin, margin + arm), white, th)
    cv2.line(overlay, (margin, height - margin), (margin + arm, height - margin), white, th)
    cv2.line(overlay, (margin, height - margin), (margin, height - margin - arm), white, th)
    cv2.line(overlay, (width - margin, height - margin), (width - margin - arm, height - margin), white, th)
    cv2.line(overlay, (width - margin, height - margin), (width - margin, height - margin - arm), white, th)

    # 2. 右上角 REC 录制指示
    font = cv2.FONT_HERSHEY_SIMPLEX
    rec_font_scale = max(0.25, 0.9 * scale)
    rec_size = cv2.getTextSize("REC", font, rec_font_scale, th_thin)[0]
    rec_radius = max(2, int(round(9 * scale)))
    rec_x = width - max(margin + rec_size[0] + th + 4, int(round(160 * scale)))
    dot_x = rec_x - max(rec_radius + 5, int(round(20 * scale)))
    rec_y = margin + max(rec_size[1] + th + 4, int(round(33 * scale)))
    dot_y = rec_y - max(1, rec_size[1] // 2)
    if rec_red:
        cv2.circle(overlay, (dot_x, dot_y), rec_radius, red, -1, cv2.LINE_AA)
    cv2.putText(overlay, "REC", (rec_x, rec_y), font, rec_font_scale, white, th_thin, cv2.LINE_AA)

    # 3. 左上角 电池图标
    bx = margin + max(arm + 4, int(round(120 * scale)))
    by = margin + max(4, int(round(18 * scale)))
    bw = max(12, int(round(55 * scale)))
    bh = max(6, int(round(24 * scale)))
    cap_w = max(2, int(round(5 * scale)))
    cap_pad = max(1, int(round(6 * scale)))
    fill_pad = max(1, int(round(4 * scale)))
    fill_gap = max(fill_pad + 1, int(round(15 * scale)))
    if bx + bw + cap_w < dot_x - rec_radius:
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), white, th_thin)
        if bh > 2 * cap_pad:
            cv2.rectangle(overlay, (bx + bw, by + cap_pad), (bx + bw + cap_w, by + bh - cap_pad), white, -1)
        if bw > fill_pad + fill_gap and bh > 2 * fill_pad:
            cv2.rectangle(
                overlay,
                (bx + fill_pad, by + fill_pad),
                (bx + bw - fill_gap, by + bh - fill_pad),
                white,
                -1,
            )

    # 4. 中央对焦框 [ . ]（四角短臂，修正底边左右竖臂终点坐标）
    cx, cy = width // 2, height // 2
    f_box = max(8, int(round(80 * scale)))
    f_box = min(f_box, max(4, min(width, height) // 4))
    f_arm = max(3, int(round(35 * scale)))
    f_arm = min(f_arm, max(2, f_box - 2))
    # 左上角
    cv2.line(overlay, (cx - f_box, cy - f_box), (cx - f_box + f_arm, cy - f_box), white, th_thin)
    cv2.line(overlay, (cx - f_box, cy - f_box), (cx - f_box, cy - f_box + f_arm), white, th_thin)
    # 右上角
    cv2.line(overlay, (cx + f_box, cy - f_box), (cx + f_box - f_arm, cy - f_box), white, th_thin)
    cv2.line(overlay, (cx + f_box, cy - f_box), (cx + f_box, cy - f_box + f_arm), white, th_thin)
    # 左下角
    cv2.line(overlay, (cx - f_box, cy + f_box), (cx - f_box + f_arm, cy + f_box), white, th_thin)
    cv2.line(overlay, (cx - f_box, cy + f_box), (cx - f_box, cy + f_box - f_arm), white, th_thin)
    # 右下角
    cv2.line(overlay, (cx + f_box, cy + f_box), (cx + f_box - f_arm, cy + f_box), white, th_thin)
    cv2.line(overlay, (cx + f_box, cy + f_box), (cx + f_box, cy + f_box - f_arm), white, th_thin)
    cv2.circle(overlay, (cx, cy), max(1, int(round(5 * scale))), white, -1, cv2.LINE_AA)

    # 5. 底部曝光标尺（按可用宽度自适应防止横向溢出）
    meter_text = "3...2...1... [ ] ...1...2...3"
    meter_font_scale = max(0.2, 0.7 * scale)
    t_size = cv2.getTextSize(meter_text, font, meter_font_scale, th_thin)[0]
    avail_w = max(1, width - 2 * (margin + 8))
    if t_size[0] > avail_w:
        meter_font_scale = max(0.15, meter_font_scale * avail_w / t_size[0])
        t_size = cv2.getTextSize(meter_text, font, meter_font_scale, th_thin)[0]
    tx = max(0, (width - t_size[0]) // 2)
    ty = min(height - 2, max(t_size[1] + 2, height - margin - max(4, int(round(15 * scale)))))
    cv2.putText(overlay, meter_text, (tx, ty), font, meter_font_scale, white, th_thin, cv2.LINE_AA)

    return overlay


def apply_viewfinder_to_frame(
    frame: np.ndarray,
    overlay: np.ndarray,
    opacity: float = 1.0,
) -> np.ndarray:
    """对单帧画面叠加取景框 HUD 图层，保持原帧分辨率不变并进行四舍五入截断混合。"""
    if frame is None or frame.ndim not in (2, 3):
        raise ValueError("frame 必须是 2D 灰度图或 3D BGR/BGRA 图像")
    if overlay is None or overlay.ndim != 3 or overlay.shape[2] != 4:
        raise ValueError("overlay 必须是 HxWx4 的 BGRA 图层")
    if not math.isfinite(opacity):
        raise ValueError(f"opacity 必须为有限数值: {opacity!r}")
    op = float(np.clip(opacity, 0.0, 1.0))

    fh, fw = frame.shape[:2]
    oh, ow = overlay.shape[:2]
    if (fh, fw) != (oh, ow):
        interp = cv2.INTER_AREA if (fh < oh or fw < ow) else cv2.INTER_LINEAR
        overlay = cv2.resize(overlay, (fw, fh), interpolation=interp)

    if op == 0.0:
        return frame.copy()

    alpha = (overlay[:, :, 3].astype(np.float32) / 255.0) * op
    if frame.ndim == 2:
        ov_gray = cv2.cvtColor(overlay[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
        blended = (1.0 - alpha) * frame.astype(np.float32) + alpha * ov_gray
        return np.clip(np.round(blended), 0, 255).astype(np.uint8)

    out = frame.copy()
    alpha_3 = alpha[:, :, None]
    rgb_blend = (1.0 - alpha_3) * frame[:, :, :3].astype(np.float32) + alpha_3 * overlay[:, :, :3].astype(np.float32)
    out[:, :, :3] = np.clip(np.round(rgb_blend), 0, 255).astype(np.uint8)
    return out
