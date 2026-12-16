"""参考片与复刻的逐帧画像对比：清晰度凹陷、停帧、运动量、非黑内容范围。

analyze.py 只找切点和鼓点；连续转场、每圈结尾的模糊动效、补帧留下的停帧、素材被裁切这几类差别它看不见，
这里补上。每帧缩到 480 宽后算三个量：
  sharp   Laplacian 方差；与前后 10 帧中位数的比值 < 0.6 的帧是「凹陷」（模糊、闪白、转场特效）
  motion  与上一帧的平均绝对差；比前后帧都低一半以上的单帧是「停帧」（内容没更新）
  extent  亮度 > 30 的像素的外接框面积占画面比例（内容被裁切会缩小）

用法:
  effects.py dips  video.mp4 [起始帧] [帧数]        列出凹陷帧段和停帧，先看图再往下做
  effects.py compare ref.mp4 out.mp4 [参考起始帧] [帧数]   逐项对比，缺少参考片里的凹陷 / 内容范围缩水算 FAIL，清晰度不到一半只 WARN
  effects.py energy events.json ref.mp4 out.mp4 out.svg [参考起始帧]   逐镜亮度、运动量、景别、drum_env 的参考/成片对比图
  effects.py selftest
"""
import json
import math
import subprocess
import sys
import tempfile
import numpy as np

W = 480
MAX_BLUR_LEN = 130.0

TRANSITION_ALIASES = {
    'cut': None,
    'none': None,
    'hard': None,
    'flash': 'fadewhite',
    'white': 'fadewhite',
    'whiteout': 'fadewhite',
    'fadewhite': 'fadewhite',
    'black': 'fadeblack',
    'dipblack': 'fadeblack',
    'diptoblack': 'fadeblack',
    'fadeblack': 'fadeblack',
    'crossfade': 'fade',
    'dissolve': 'dissolve',
    'fade': 'fade',
    'whip': 'hblur',
    'blur': 'hblur',
    'hblur': 'hblur',
    'whipleft': 'slideleft',
    'whipright': 'slideright',
    'whipup': 'slideup',
    'whipdown': 'slidedown',
    'zoomin': 'zoomin',
}


def frame_metrics(frames):
    """提取逐帧多维画像指标：sharp, motion, extent, luma, white_ratio, black_ratio。"""
    import cv2
    sharp, motion, extent = [], [], []
    luma, white_ratio, black_ratio = [], [], []
    prev = None
    for g in frames:
        if g.ndim == 3:
            g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        gh, gw = g.shape[:2]
        if gh <= 0 or gw <= 0:
            raise ValueError(f'非法帧尺寸: {g.shape}')
        if gw != W:
            h = max(1, round(gh * W / gw))
            g = cv2.resize(g, (W, h), interpolation=cv2.INTER_AREA)
        gf = g.astype(np.float32)
        sharp.append(float(cv2.Laplacian(gf, cv2.CV_32F).var()))
        motion.append(float(np.abs(gf - prev).mean()) if prev is not None else np.nan)
        ys, xs = np.where(g > 30)
        extent.append(float(((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)) / g.size) if len(xs) else 0.0)
        luma.append(float(gf.mean()))
        white_ratio.append(float((g >= 235).mean()))
        black_ratio.append(float((g <= 18).mean()))
        prev = gf
    return {
        'sharp': np.array(sharp, dtype=np.float64),
        'motion': np.array(motion, dtype=np.float64),
        'extent': np.array(extent, dtype=np.float64),
        'luma': np.array(luma, dtype=np.float64),
        'white_ratio': np.array(white_ratio, dtype=np.float64),
        'black_ratio': np.array(black_ratio, dtype=np.float64),
    }


def profile(frames):
    """frames: 灰度 uint8 图的可迭代对象 -> (sharp, motion, extent) 三个 numpy 数组。"""
    m = frame_metrics(frames)
    return m['sharp'], m['motion'], m['extent']


def dips(sharp, ratio=0.6, win=10):
    """清晰度比（对前后 win 帧中位数）< ratio 的帧号列表。对全平/纯色静帧不误报。"""
    arr = np.asarray(sharp, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return []
    pos = arr[np.isfinite(arr) & (arr > 1e-6)]
    if pos.size == 0:
        return []
    global_med = float(np.median(pos))
    med = np.empty(n, dtype=np.float64)
    for i in range(n):
        window = arr[max(0, i - win):min(n, i + win + 1)]
        finite_w = window[np.isfinite(window)]
        m = float(np.median(finite_w)) if finite_w.size else 0.0
        med[i] = m if m > 1e-6 else global_med
    return [i for i in range(n) if math.isfinite(arr[i]) and (arr[i] / med[i]) < ratio]


def holds(motion, ratio=0.5, min_neighbor=1e-3):
    """比前后两帧运动量都低一半以上的单帧（补帧留下的内容停顿），过滤 NaN 与静态微噪。"""
    arr = np.asarray(motion, dtype=np.float64)
    out = []
    for i in range(1, len(arr) - 1):
        cur, nxt = arr[i], arr[i + 1]
        if not (math.isfinite(cur) and math.isfinite(nxt)):
            continue
        prev = arr[i - 1]
        if math.isfinite(prev):
            ref = min(prev, nxt)
        else:
            # i == 1 时 motion[0] 为 NaN，仅当后一帧明显运动且本帧几乎静止时才计停帧
            ref = nxt
        if ref > min_neighbor and cur < ratio * ref:
            out.append(i)
    return out


def runs(idx):
    out = []
    for i in idx:
        if out and i - out[-1][1] <= 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def estimate_blur_length(sharp_ratio, max_len=MAX_BLUR_LEN):
    """依据清晰度比按 60·(-log10(ratio)) 估算定向模糊像素长度，钳位在 [0, max_len]。"""
    if not math.isfinite(sharp_ratio) or sharp_ratio >= 1.0:
        return 0.0
    r = max(float(sharp_ratio), 1e-6)
    length = 60.0 * (-math.log10(r))
    return float(max(0.0, min(length, float(max_len))))


def normalize_blur_length(length, src_short_edge, dst_short_edge, max_len=MAX_BLUR_LEN):
    """按画面短边比例将模糊长度从参考分辨率映射到目标分辨率，并安全钳位。"""
    if not (math.isfinite(length) and length >= 0.0):
        raise ValueError(f'模糊长度必须有限且非负: {length!r}')
    if src_short_edge <= 0 or dst_short_edge <= 0:
        raise ValueError(f'分辨率短边必须为正: src={src_short_edge!r}, dst={dst_short_edge!r}')
    scaled = float(length) * (float(dst_short_edge) / float(src_short_edge))
    return float(max(0.0, min(scaled, float(max_len))))


def detect_flash_and_black(luma, white_ratio, black_ratio, win=10):
    """从逐帧亮度与极亮/极暗像素占比中提取闪白 (flash) 与黑场 (black) 帧段及强度。"""
    luma = np.asarray(luma, dtype=np.float64)
    white_ratio = np.asarray(white_ratio, dtype=np.float64)
    black_ratio = np.asarray(black_ratio, dtype=np.float64)
    n = len(luma)
    if n == 0:
        return [], []

    flash_idx, black_idx = [], []
    for i in range(n):
        lo, hi = max(0, i - win), min(n, i + win + 1)
        local_luma = float(np.median(luma[lo:hi]))
        # 闪白：极高白像素占比，或绝对高亮度且较局部中位数明显跃升
        if white_ratio[i] >= 0.55 or (luma[i] >= 215.0 and luma[i] - local_luma >= 45.0):
            flash_idx.append(i)
        # 黑场/渐黑：极高暗像素占比且绝对亮度低，且局部并非全黑静帧
        elif (black_ratio[i] >= 0.80 and luma[i] <= 22.0) or (luma[i] <= 28.0 and local_luma - luma[i] >= 45.0):
            black_idx.append(i)

    # 若全片几乎都是纯黑或纯白（静帧），不误判为转场动效
    if len(flash_idx) >= n and n > 2:
        flash_idx = []
    if len(black_idx) >= n and n > 2:
        black_idx = []

    flashes = []
    for a, b in runs(flash_idx):
        peak_luma = float(np.max(luma[a:b + 1]))
        peak_w = float(np.max(white_ratio[a:b + 1]))
        intensity = float(np.clip(max((peak_luma - 180.0) / 75.0, peak_w), 0.0, 1.0))
        flashes.append({'start': int(a), 'end': int(b), 'frames': int(b - a + 1), 'peak_luma': round(peak_luma, 2), 'intensity': round(intensity, 3)})

    blacks = []
    for a, b in runs(black_idx):
        min_luma = float(np.min(luma[a:b + 1]))
        peak_b = float(np.max(black_ratio[a:b + 1]))
        intensity = float(np.clip(max((40.0 - min_luma) / 40.0, peak_b), 0.0, 1.0))
        blacks.append({'start': int(a), 'end': int(b), 'frames': int(b - a + 1), 'min_luma': round(min_luma, 2), 'intensity': round(intensity, 3)})

    return flashes, blacks


def estimate_shake(frames, max_frames=300):
    """通过相位相关测量相邻帧平移抖动幅度（像素，按 480 宽基准），对短镜头/静帧安全无 NaN。"""
    import cv2
    shifts = []
    prev = None
    hann = None
    for idx, g in enumerate(frames):
        if idx >= max_frames:
            break
        if g.ndim == 3:
            g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        gh, gw = g.shape[:2]
        if gh < 8 or gw < 8:
            continue
        h = max(8, round(gh * 240 / gw))
        small = cv2.resize(g, (240, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None and prev.shape == small.shape:
            if float(np.std(small)) > 1e-3 and float(np.std(prev)) > 1e-3:
                if hann is None or hann.shape != small.shape:
                    hann = cv2.createHanningWindow((small.shape[1], small.shape[0]), cv2.CV_32F)
                (dx, dy), resp = cv2.phaseCorrelate(prev, small, hann)
                if math.isfinite(dx) and math.isfinite(dy) and resp > 0.05:
                    shifts.append((float(dx) * 2.0, float(dy) * 2.0))
        prev = small

    if len(shifts) < 2:
        return {'amplitude_px': 0.0, 'mean_shift_px': 0.0, 'is_shaky': False}

    arr = np.asarray(shifts, dtype=np.float64)
    # 去除线性匀速摇镜趋势，保留高频抖动
    hp = np.diff(arr, axis=0)
    mags = np.hypot(hp[:, 0], hp[:, 1])
    amp = float(np.percentile(mags, 90))
    mean_shift = float(np.mean(np.hypot(arr[:, 0], arr[:, 1])))
    return {
        'amplitude_px': round(amp, 3),
        'mean_shift_px': round(mean_shift, 3),
        'is_shaky': bool(amp >= 2.5),
    }


def map_transition_params(trans, src_fps, dst_fps, prev_shot_frames, curr_shot_frames):
    """将参考片检测到的转场参数跨帧率/镜头长度归一化映射到目标镜头，避免帧数漂移或越界。"""
    if not (math.isfinite(src_fps) and src_fps > 0 and math.isfinite(dst_fps) and dst_fps > 0):
        raise ValueError(f'fps 必须有限且为正: src_fps={src_fps!r}, dst_fps={dst_fps!r}')
    if prev_shot_frames <= 0 or curr_shot_frames <= 0:
        raise ValueError(f'相邻镜头帧数必须为正: prev={prev_shot_frames!r}, curr={curr_shot_frames!r}')

    if not trans:
        return {'type': 'cut', 'frames': 0, 'duration_sec': 0.0, 'intensity': 0.0}

    raw_type = str(trans.get('type', 'cut')).strip().lower()
    mapped_type = TRANSITION_ALIASES.get(raw_type, raw_type)
    if mapped_type is None:
        return {'type': 'cut', 'frames': 0, 'duration_sec': 0.0, 'intensity': 0.0}

    if 'duration_sec' in trans and trans['duration_sec'] is not None:
        dur_sec = max(0.0, float(trans['duration_sec']))
    else:
        src_frames = max(0, int(trans.get('frames', 0)))
        dur_sec = src_frames / float(src_fps)

    max_allowed = min(int(prev_shot_frames), int(curr_shot_frames)) - 1
    mapped_frames = int(round(dur_sec * float(dst_fps))) if dur_sec > 0.0 else 0
    if dur_sec > 0.0 and mapped_frames == 0 and max_allowed >= 1:
        mapped_frames = 1
    mapped_frames = max(0, min(mapped_frames, max_allowed))

    intensity = float(trans.get('intensity', 1.0))
    intensity = float(np.clip(intensity, 0.0, 1.0)) if math.isfinite(intensity) else 1.0
    if mapped_frames == 0:
        return {'type': 'cut', 'frames': 0, 'duration_sec': 0.0, 'intensity': 0.0}

    return {
        'type': mapped_type,
        'frames': mapped_frames,
        'duration_sec': round(mapped_frames / float(dst_fps), 6),
        'intensity': round(intensity, 3),
    }


def detect_boundary_transitions(frames_or_metrics, shots, fps=30.0, window_frames=None):
    """在每个镜头切点附近检测并分类转场类型：cut / fadewhite / fadeblack / whip / fade。"""
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError(f'fps 必须有限且为正: {fps!r}')
    metrics = frames_or_metrics if isinstance(frames_or_metrics, dict) else frame_metrics(frames_or_metrics)
    sharp = metrics['sharp']
    motion = metrics['motion']
    luma = metrics['luma']
    white_r = metrics['white_ratio']
    black_r = metrics['black_ratio']
    n = len(sharp)

    half_w = int(window_frames) if window_frames is not None else max(3, int(round(fps * 0.25)))
    dip_set = set(dips(sharp))
    flashes, blacks = detect_flash_and_black(luma, white_r, black_r)
    flash_frames = {f for seg in flashes for f in range(seg['start'], seg['end'] + 1)}
    black_frames = {f for seg in blacks for f in range(seg['start'], seg['end'] + 1)}

    results = []
    for i in range(1, len(shots)):
        prev_s, curr_s = shots[i - 1], shots[i]
        cut_f = int(curr_s['start'])
        lo = max(int(prev_s['start']), cut_f - half_w)
        hi = min(int(curr_s['end']), cut_f + half_w)
        lo = max(0, min(lo, n))
        hi = max(lo, min(hi, n))
        if hi <= lo:
            results.append({
                'shot_id': curr_s.get('id', i),
                'boundary_frame': cut_f,
                'type': 'cut',
                'frames': 0,
                'duration_sec': 0.0,
                'intensity': 0.0,
                'xfade': None,
            })
            continue

        win_range = range(lo, hi)
        f_hits = [f for f in win_range if f in flash_frames]
        b_hits = [f for f in win_range if f in black_frames]
        d_hits = [f for f in win_range if f in dip_set]

        prev_len = int(prev_s['end']) - int(prev_s['start'])
        curr_len = int(curr_s['end']) - int(curr_s['start'])
        max_d = max(0, min(prev_len, curr_len) - 1)

        t_type, t_frames, intensity = 'cut', 0, 0.0
        extra = {}
        if f_hits:
            t_type = 'fadewhite'
            t_frames = max(2, len(f_hits))
            intensity = float(np.clip(np.max(white_r[f_hits]), 0.3, 1.0))
        elif b_hits:
            t_type = 'fadeblack'
            t_frames = max(2, len(b_hits))
            intensity = float(np.clip(np.max(black_r[b_hits]), 0.3, 1.0))
        elif len(d_hits) >= 2:
            # 区分定向运动模糊/甩镜 (whip) 与普通叠化 (fade)
            local_med_sharp = float(np.median(sharp[max(0, lo - 6):min(n, hi + 6)]))
            min_ratio = float(np.min(sharp[d_hits])) / max(local_med_sharp, 1e-6)
            valid_m = motion[d_hits]
            valid_m = valid_m[np.isfinite(valid_m)]
            outer_m = motion[max(1, lo - 6):min(n, hi + 6)]
            outer_m = outer_m[np.isfinite(outer_m)]
            med_outer_m = float(np.median(outer_m)) if outer_m.size else 0.0
            peak_m = float(np.max(valid_m)) if valid_m.size else 0.0

            if min_ratio < 0.35 and peak_m > max(12.0, 1.35 * med_outer_m):
                t_type = 'whip'
                t_frames = len(d_hits)
                intensity = float(np.clip(1.0 - min_ratio, 0.2, 1.0))
                extra['blur_length'] = round(estimate_blur_length(min_ratio), 1)
            else:
                t_type = 'fade'
                t_frames = len(d_hits)
                intensity = float(np.clip(1.0 - min_ratio, 0.15, 1.0))

        t_frames = min(t_frames, max_d)
        if t_frames <= 0:
            t_type, intensity = 'cut', 0.0
        mapped = map_transition_params(
            {'type': t_type, 'frames': t_frames, 'intensity': intensity},
            src_fps=fps,
            dst_fps=fps,
            prev_shot_frames=prev_len,
            curr_shot_frames=curr_len,
        )
        entry = {
            'shot_id': curr_s.get('id', i),
            'boundary_frame': cut_f,
            'type': t_type,
            'frames': mapped['frames'],
            'duration_sec': mapped['duration_sec'],
            'intensity': mapped['intensity'],
            'xfade': {'type': mapped['type'], 'frames': mapped['frames']} if mapped['frames'] > 0 else None,
        }
        entry.update(extra)
        results.append(entry)
    return results


def extract_shot_effects(frames, shots=None, fps=30.0):
    """综合提取参考视频的转场、闪白/黑场、模糊段、逐镜运动曲线与抖动参数。"""
    frame_list = list(frames)
    n = len(frame_list)
    if shots is None:
        shots = [{'id': 0, 'start': 0, 'end': n}] if n > 0 else []

    metrics = frame_metrics(frame_list)
    sharp, motion, luma = metrics['sharp'], metrics['motion'], metrics['luma']
    flashes, blacks = detect_flash_and_black(luma, metrics['white_ratio'], metrics['black_ratio'])

    dip_idx = dips(sharp)
    global_med = float(np.median(sharp[sharp > 1e-6])) if np.any(sharp > 1e-6) else 1.0
    blur_segments = []
    for a, b in runs(dip_idx):
        min_ratio = float(np.min(sharp[a:b + 1])) / max(global_med, 1e-6)
        blur_segments.append({
            'start': int(a),
            'end': int(b),
            'frames': int(b - a + 1),
            'min_sharp_ratio': round(min_ratio, 3),
            'estimated_blur_length': round(estimate_blur_length(min_ratio), 1),
        })

    boundary_transitions = detect_boundary_transitions(metrics, shots, fps=fps)

    shot_profiles = []
    for s in shots:
        sa = max(0, int(s['start']))
        sb = min(n, int(s['end']))
        seg_m = motion[sa + 1:sb] if sb - sa > 1 else np.array([], dtype=np.float64)
        seg_m = seg_m[np.isfinite(seg_m)]
        mean_m = float(np.mean(seg_m)) if seg_m.size else 0.0
        if seg_m.size and mean_m > 1e-6:
            norm_curve = [round(float(v / mean_m), 3) for v in seg_m]
            speed_ratio = float(np.max(seg_m) / max(np.min(seg_m), 1e-3))
        else:
            norm_curve = [1.0] * max(0, sb - sa - 1)
            speed_ratio = 1.0
        shake = estimate_shake(frame_list[sa:sb]) if sb > sa else {'amplitude_px': 0.0, 'mean_shift_px': 0.0, 'is_shaky': False}
        shot_profiles.append({
            'shot_id': s.get('id'),
            'start': sa,
            'end': sb,
            'mean_motion': round(mean_m, 3),
            'motion_curve': norm_curve,
            'has_speed_ramp': bool(seg_m.size >= 4 and speed_ratio >= 2.5),
            'shake': shake,
        })

    return {
        'frames': n,
        'fps': float(fps),
        'boundary_transitions': boundary_transitions,
        'flash_segments': flashes,
        'black_segments': blacks,
        'blur_segments': blur_segments,
        'holds': holds(motion),
        'shots': shot_profiles,
    }


def _probe_video_meta(path):
    """单次 ffprobe 读取视频宽高与估算总帧数。"""
    info = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,nb_frames,duration,r_frame_rate:format=duration',
        '-of', 'json', str(path)]))
    stream = info['streams'][0]
    w, h = int(stream['width']), int(stream['height'])
    est_frames = 0
    raw_nb = stream.get('nb_frames')
    if raw_nb is not None and str(raw_nb).strip().isdigit():
        est_frames = int(raw_nb)
    else:
        dur_raw = stream.get('duration') or info.get('format', {}).get('duration')
        fps_raw = stream.get('r_frame_rate', '')
        try:
            dur_val = float(dur_raw)
            if '/' in str(fps_raw):
                num, den = str(fps_raw).split('/', 1)
                fps_val = float(num) / float(den)
            else:
                fps_val = float(fps_raw)
            if math.isfinite(dur_val) and dur_val > 0 and math.isfinite(fps_val) and fps_val > 0:
                est_frames = max(1, int(round(dur_val * fps_val)))
        except (TypeError, ValueError, ZeroDivisionError):
            est_frames = 0
    return {'width': w, 'height': h, 'est_frames': est_frames}


def _read_gray_with_meta(path, start=0, n=None, width=None, meta=None):
    if start < 0 or (n is not None and n <= 0):
        raise ValueError('起始帧必须非负，帧数必须为正')
    if meta is None:
        meta = _probe_video_meta(path)
    w, h = meta['width'], meta['height']
    vf = f'trim=start_frame={start}' + (f':end_frame={start + n}' if n is not None else '')
    out_w, out_h = w, h
    if width is not None and int(width) > 0 and int(width) != w:
        out_w = int(width)
        out_h = max(1, round(h * out_w / w))
        vf += f',scale={out_w}:{out_h}:flags=area'
    cmd = ['ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:v:0',
           '-vf', vf, '-fps_mode', 'passthrough', '-pix_fmt', 'gray', '-f', 'rawvideo', '-']
    # 临时错误流避免管道被日志填满；提前关闭迭代器也会回收解码进程。
    with tempfile.TemporaryFile() as errors:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors)
        assert p.stdout is not None
        frame_bytes = out_w * out_h
        try:
            while True:
                raw = p.stdout.read(frame_bytes)
                if not raw:
                    break
                if len(raw) != frame_bytes:
                    raise RuntimeError(f'{path}: 解码得到不完整帧')
                yield np.frombuffer(raw, np.uint8).reshape(out_h, out_w)
            if p.wait():
                errors.seek(0)
                raise RuntimeError(errors.read().decode('utf-8', errors='replace'))
        finally:
            p.stdout.close()
            if p.poll() is None:
                p.terminate()
            p.wait()


def read_gray(path, start=0, n=None, width=None):
    return _read_gray_with_meta(path, start=start, n=n, width=width)


def profile_and_detail(path, start=0, n=None, m=12):
    """单次解码同时计算 480 宽逐帧画像 (sharp, motion, extent) 与 m 帧 1080 高清晰度中位数。"""
    import cv2
    if m <= 0:
        raise ValueError(f'清晰度抽样参数必须为正: m={m!r}')
    meta = _probe_video_meta(path)
    if n is not None:
        est_k = int(n)
    elif meta['est_frames'] > start:
        est_k = meta['est_frames'] - int(start)
    else:
        est_k = 0
    wanted = set(np.linspace(0, est_k - 1, min(m, est_k)).astype(int)) if est_k > 0 else None

    sharp, motion, extent = [], [], []
    detail_vals = []
    prev = None
    for i, g in enumerate(_read_gray_with_meta(path, start=start, n=n, meta=meta)):
        if wanted is not None:
            if i in wanted:
                w_out = max(1, round(g.shape[1] * 1080 / max(g.shape[0], 1)))
                g1080 = cv2.resize(g, (w_out, 1080), interpolation=cv2.INTER_AREA)
                detail_vals.append(float(cv2.Laplacian(g1080.astype(np.float32), cv2.CV_32F).var()))
        elif len(detail_vals) < m:
            w_out = max(1, round(g.shape[1] * 1080 / max(g.shape[0], 1)))
            g1080 = cv2.resize(g, (w_out, 1080), interpolation=cv2.INTER_AREA)
            detail_vals.append(float(cv2.Laplacian(g1080.astype(np.float32), cv2.CV_32F).var()))

        gh, gw = g.shape[:2]
        if gh <= 0 or gw <= 0:
            raise ValueError(f'非法帧尺寸: {g.shape}')
        if gw != W:
            h = max(1, round(gh * W / gw))
            gs = cv2.resize(g, (W, h), interpolation=cv2.INTER_AREA)
        else:
            gs = g
        gf = gs.astype(np.float32)
        sharp.append(float(cv2.Laplacian(gf, cv2.CV_32F).var()))
        motion.append(float(np.abs(gf - prev).mean()) if prev is not None else np.nan)
        ys, xs = np.where(gs > 30)
        extent.append(float(((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)) / gs.size) if len(xs) else 0.0)
        prev = gf

    detail_med = float(np.median(detail_vals)) if detail_vals else float('nan')
    return (
        np.array(sharp, dtype=np.float64),
        np.array(motion, dtype=np.float64),
        np.array(extent, dtype=np.float64),
        detail_med,
    )


def detail(path, start, k, m=12):
    """均匀取 m 帧，统一到 1080 高后 Laplacian 方差的中位数。profile 缩到 480 宽，量不出放大和多次转码造成的发虚。"""
    import cv2
    if k <= 0 or m <= 0:
        raise ValueError(f'清晰度抽样参数必须为正: k={k!r}, m={m!r}')
    v = []
    wanted = set(np.linspace(0, k - 1, min(m, k)).astype(int))
    count = 0
    for i, g in enumerate(read_gray(path, start, k)):
        count += 1
        if i in wanted:
            w_out = max(1, round(g.shape[1] * 1080 / max(g.shape[0], 1)))
            g = cv2.resize(g, (w_out, 1080), interpolation=cv2.INTER_AREA)
            v.append(cv2.Laplacian(g.astype(np.float32), cv2.CV_32F).var())
    if count != k:
        raise ValueError(f'{path}: 清晰度抽样要求 {k} 帧，实际 {count} 帧')
    return float(np.median(v))


def cmd_energy(events, ref, out, svg, ref_start=0):
    """逐镜能量曲线：参考片和成片每镜的亮度、运动量，加手填的景别和 drum_env，画进一张 SVG。亮度或运动量和参考片的逐镜相关 ≤ 0 算 FAIL。
    镜头帧号按成片（从 0 起）算，参考片从 ref_start 读。景别读 shots[].scale / scale_ref（1 远 2 全 3 中 4 近 5 特），没填就空着。"""
    import json, cv2
    with open(events, encoding='utf-8') as stream:
        ev = json.load(stream)
    shots = ev.get('shots', [])
    if len(shots) < 2:  # 没有硬切的片按 1 秒一格
        step = max(1, round(ev.get('fps', 30)))
        shots = [{'id': a // step, 'start': a, 'end': min(a + step, ev['frames'])} for a in range(0, ev['frames'], step)]
    if not shots:
        raise SystemExit('事件表没有有效镜头')
    end = shots[-1]['end']

    def per_shot(path, start):
        L, M, prev = [], [], None
        for g in read_gray(path, int(start), end, width=W):
            if g.shape[1] != W:
                h = max(1, round(g.shape[0] * W / max(g.shape[1], 1)))
                g = cv2.resize(g, (W, h), interpolation=cv2.INTER_AREA)
            gf = g.astype(np.float32)
            L.append(gf.mean())
            M.append(np.abs(gf - prev).mean() if prev is not None else 0.0)
            prev = gf
        if len(L) < end:
            raise SystemExit(f"{path} 只读到 {len(L)} 帧，事件表要 {end} 帧")
        L, M = np.array(L), np.array(M)
        # 运动量不算切点那一帧的跳变
        return (
            [float(L[s['start']:s['end']].mean()) if s['end'] > s['start'] else 0.0 for s in shots],
            [float(M[s['start'] + 1:s['end']].mean()) if s['end'] - s['start'] > 1 else 0.0 for s in shots],
        )

    (rl, rm), (ol, om) = per_shot(ref, ref_start), per_shot(out, 0)
    drum = [max([e.get('drum_env') or 0 for e in ev.get('events', []) if s['start'] <= e['f'] < s['end']] or [0]) for s in shots]
    rows = [('亮度', rl, ol), ('运动量', rm, om), ('景别', [s.get('scale_ref') for s in shots], [s.get('scale') for s in shots]), ('drum_env', drum, None)]
    ok, n, pw, ph, x0 = True, len(shots), 900, 120, 70
    xs = [x0 + (i + 0.5) * (pw - x0 - 10) / n for i in range(n)]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{pw}" height="{ph * len(rows) + 30}" font-family="sans-serif" font-size="12"><rect width="100%" height="100%" fill="#111"/>']
    for k, (name, a, b) in enumerate(rows):
        vals = [v for v in list(a) + list(b or []) if v is not None]
        note = '未填' if not vals else ''
        lo, hi = (min(vals), max(vals)) if vals else (0, 1)
        y = lambda v: ph * k + ph - 15 - (v - lo) / max(hi - lo, 1e-6) * (ph - 35)
        if b and all(v is not None for v in list(a) + list(b)):
            # 两个样本也能判方向；不足两个或常量序列无法证明正相关。
            c = np.corrcoef(a, b)[0, 1] if n > 1 and np.std(a) > 0 and np.std(b) > 0 else float('nan')
            note = f'相关 {c:.2f}'
            bad = name != '景别' and not c > 0  # 景别是手填的，只画不判
            ok &= not bad
            print(f'[{name}] 参考与成片逐镜相关 {c:.2f}', 'FAIL 相关系数非正或无法计算' if bad else '')
        parts.append(f'<text x="6" y="{ph * k + 20}" fill="#ddd">{name} {note}</text>')
        for series, color, dash in ((a, '#999', '4 3'), (b, '#ff6b35', '')):
            if series and all(v is not None for v in series):
                pts = ' '.join(f'{x:.0f},{y(v):.0f}' for x, v in zip(xs, series))
                parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="{dash}"/>')
    parts += [f'<text x="{x:.0f}" y="{ph * len(rows) + 12}" fill="#888" text-anchor="middle">{s["id"]}</text>' for x, s in zip(xs, shots)]
    parts.append(f'<text x="{pw - 10}" y="{ph * len(rows) + 26}" fill="#888" text-anchor="end">灰色虚线 参考片　橙色 成片　横轴 镜号</text></svg>')
    with open(svg, 'w', encoding='utf-8') as stream:
        stream.write(''.join(parts))
    for s, a, b, c, d, e in zip(shots, rl, ol, rm, om, drum):
        print(f"镜 {s['id']:>2} 帧 {s['start']:>4}-{s['end']:<4} 亮度 {a:5.1f}/{b:5.1f}  运动 {c:5.2f}/{d:5.2f}  drum_env {e:.2f}")
    print(svg)
    print('PASS' if ok else 'FAIL')
    return ok


def cmd_dips(video, start=0, n=None):
    s, m, e = profile(read_gray(video, int(start), int(n) if n else None, width=W))
    if len(s) == 0:
        print('FAIL 未读取到任何帧')
        return False
    d, h = dips(s), holds(m)
    off = int(start)
    print("凹陷帧段 (起,止,最低清晰度比):", [(a + off, b + off, round(float(np.min(s[a:b + 1] / max(np.median(s), 1e-6))), 2)) for a, b in runs(d)])
    print(f"停帧 {len(h)} 个，占 {len(h) / len(s):.0%}:", [i + off for i in h][:60])
    print(f"内容外接框占比 均值 {np.mean(e):.2f}  最小 {np.min(e):.2f}")
    return True


def cmd_compare(ref, out, ref_start=0, n=None):
    n = int(n) if n is not None else None
    rs, rm, re_, dr = profile_and_detail(ref, int(ref_start), n)
    os_, om, oe, do = profile_and_detail(out, 0, n)
    if not len(rs) or len(rs) != len(os_) or (n is not None and len(rs) != n):
        print(f'FAIL 区间不完整：要求 {n if n is not None else "参考剩余全片"} 帧，参考 {len(rs)}，复刻 {len(os_)}')
        return False
    k = len(rs)
    if k < 20:
        raise SystemExit(f"读到的帧太少（参考 {len(rs)}，复刻 {len(os_)}）：文件不完整，或正在被别的进程写入？")
    ok = True
    rd, od = dips(rs[:k]), set(dips(os_[:k]))
    miss = [a for a, b in runs(rd) if not any(j in od for j in range(a - 1, b + 2))]
    print(f"[凹陷] 参考 {len(runs(rd))} 段，复刻缺 {len(miss)} 段:", [m + int(ref_start) for m in miss])
    ok &= not miss
    hr, ho = len(holds(rm[:k])) / k, len(holds(om[:k])) / k
    print(f"[停帧] 参考 {hr:.0%}  复刻 {ho:.0%}", "WARN 差 > 5 个百分点" if abs(hr - ho) > 0.05 else "")
    for lo in range(1, k, 60):
        seg_r = rm[lo:lo + 60]
        seg_o = om[lo:lo + 60]
        fin_r = seg_r[np.isfinite(seg_r)]
        fin_o = seg_o[np.isfinite(seg_o)]
        if not fin_r.size or not fin_o.size:
            continue
        a, b = float(np.mean(fin_r)), float(np.mean(fin_o))
        if not 0.7 <= b / max(a, 1e-6) <= 1.4:
            print(f"[运动量] 帧 {lo}-{lo + 60}: 参考 {a:.2f} 复刻 {b:.2f}  WARN 比值超出 0.7–1.4")
    er, eo = np.median(re_[:k]), np.median(oe[:k])
    print(f"[内容范围] 外接框占比中位数 参考 {er:.2f}  复刻 {eo:.2f}", "FAIL 复刻缩水超过 10%（素材被裁切？）" if eo < 0.9 * er else "")
    ok &= eo >= 0.9 * er
    print(f"[清晰度] 1080 高 Laplacian 方差中位数 参考 {dr:.0f}  复刻 {do:.0f}", "WARN 复刻不到参考的一半（素材放大或多次转码？）" if do < 0.5 * dr else "")
    print("PASS" if ok else "FAIL")
    return ok


def selftest():
    import cv2
    rng = np.random.default_rng(0)
    fr = []
    for i in range(80):
        fr.append(rng.integers(0, 255, (120, 160), dtype=np.uint8))
    for i in range(20, 24):
        fr[i] = cv2.GaussianBlur(fr[i], (0, 0), 6)  # 模糊动效
    fr[40], fr[60] = fr[39].copy(), fr[59].copy()  # 停帧
    s, m, _ = profile(fr)
    d = dips(s)
    assert set(range(20, 24)) <= set(d) and len(d) <= 6, d
    assert {40, 60} <= set(holds(m)), holds(m)
    # 内容范围：只有中间亮的帧，外接框应明显小于整幅
    small = np.zeros((120, 160), np.uint8)
    small[40:80, 50:110] = 200
    assert profile([small])[2][0] < 0.25
    print("selftest ok")
    return True


if __name__ == '__main__':
    cmd, *a = sys.argv[1:]
    sys.exit(0 if {'dips': cmd_dips, 'compare': cmd_compare, 'energy': cmd_energy, 'selftest': selftest}[cmd](*a) else 1)
