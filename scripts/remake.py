"""普通快切与基础转场型的本地渲染：只读 events.json 的 shots 和素材，不读参考片。
用法：python tools/revideo/remake.py <events.json> <out.mp4> [--music <音频>] [--offset 秒] [--transition <类型:帧数>]
每镜 shots[i].material 是素材路径（视频或图片），可选 material_in（素材里的起点秒，默认 0）、
可选 transition（如 "fade:6" 或 {"type": "fade", "frames": 6}，表示进入本镜的 xfade 转场；"cut" 强制硬切）。
镜头长度 = end - start 帧，照搬参考片，转场需要的重叠帧自动向后延长/克隆补齐，总帧数与切点绝不漂移。
音乐优先 --music（默认 offset 0），其次 music.song + song_offset，最后 events.ref 原声（默认 offset 0）；--offset 覆盖起点。
支持双模渲染：复刻模式严格核验音画对齐；原创模式支持 audio.mode="none" 无音轨直接渲染。"""
import argparse
import atexit
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path


XFADE_TRANSITIONS = frozenset({
    'fade', 'fadeblack', 'fadewhite', 'dissolve',
    'wipeleft', 'wiperight', 'wipeup', 'wipedown',
    'slideleft', 'slideright', 'slideup', 'slidedown',
    'smoothleft', 'smoothright', 'smoothup', 'smoothdown',
    'circlecrop', 'rectcrop', 'distance', 'radial',
    'circleopen', 'circleclose', 'vertopen', 'vertclose',
    'horzopen', 'horzclose', 'diagbl', 'diagbr', 'diagtl', 'diagtr',
    'hlslice', 'hrslice', 'vuslice', 'vdslice',
    'hblur', 'fadegrays', 'wipetl', 'wipetr', 'wipebl', 'wipebr',
    'squeezeh', 'squeezev', 'zoomin',
    'hlwind', 'hrwind', 'vuwind', 'vdwind',
    'coverleft', 'coverright', 'coverup', 'coverdown',
    'revealleft', 'revealright', 'revealup', 'revealdown',
})

TRANSITION_ALIASES = {
    'flash': 'fadewhite',
    'white': 'fadewhite',
    'whiteout': 'fadewhite',
    'black': 'fadeblack',
    'dipblack': 'fadeblack',
    'diptoblack': 'fadeblack',
    'crossfade': 'fade',
    'whip': 'hblur',
    'blur': 'hblur',
    'whipleft': 'slideleft',
    'whipright': 'slideright',
    'whipup': 'slideup',
    'whipdown': 'slidedown',
}


def parse_trans(spec, fps=None):
    if not spec or spec in ('cut', 'none', 'hard'):
        return None, 0
    if isinstance(spec, dict):
        t = spec.get('type', 'fade')
        if 'frames' in spec and spec['frames'] is not None:
            d = int(spec['frames'])
        elif fps and ('duration' in spec or 'duration_sec' in spec):
            raw_dur = spec.get('duration', spec.get('duration_sec'))
            dur_val = float(raw_dur) if raw_dur is not None else 0.0
            if not math.isfinite(dur_val) or dur_val < 0:
                raise ValueError(f'非法转场时长：{raw_dur!r}')
            d = int(round(dur_val * float(fps)))
        else:
            d = 6
    elif ':' in str(spec):
        t, d_str = str(spec).split(':', 1)
        d = int(d_str)
    else:
        t, d = str(spec), 6
    # 转场名直接拼进 filter_complex：只允许小写字母数字并在白名单内，防止 events.json 注入滤镜
    if not isinstance(t, str) or not re.fullmatch(r'[a-z0-9]+', t):
        raise ValueError(f'非法转场名：{t!r}')
    if d < 0:
        raise ValueError(f'转场帧数不能为负：{d!r}')
    if t in ('cut', 'none', 'hard') or d == 0:
        return None, 0
    t = TRANSITION_ALIASES.get(t, t)
    if t not in XFADE_TRANSITIONS:
        raise ValueError(f'不支持的转场名：{t!r}')
    return t, d


def build_shot_vf(
    shot,
    width,
    height,
    fps_str,
    n_frames=None,
    d_next=0,
    is_img=False,
    reframe_filter=None,
    sharpen=False,
):
    """构建单镜头单次重采样 ffmpeg -vf 滤镜链，支持安全受控的变速/VFR-CFR归一/智能重构图/缩放/锐化/视效。"""
    W, H = parse_size([width, height])
    rate = Fraction(fps_str)
    fps = float(rate)
    if n_frames is None:
        n_frames = max(1, int(shot['end']) - int(shot['start']))
    shot_dur = n_frames / fps

    filters = []
    speed = shot.get('speed')
    if speed is not None:
        spd = float(speed)
        if not math.isfinite(spd) or not (0.1 <= spd <= 8.0):
            raise ValueError(f'镜头 speed 必须在 [0.1, 8.0] 内: {speed!r}')
        if not math.isclose(spd, 1.0, rel_tol=1e-6) and not is_img:
            filters.append(f'setpts=(PTS-STARTPTS)/{spd:.6f}')

    # 强制 VFR -> 精确目标 CFR 并归零 PTS，避免可变帧率源导致帧数漂移
    filters.append(f'fps={fps_str}')
    filters.append('setpts=PTS-STARTPTS')

    effects = shot.get('effects') or []
    if not isinstance(effects, list):
        raise ValueError('shot.effects 必须为列表')

    zoom_eff = next((e for e in effects if isinstance(e, dict) and e.get('type') == 'zoom'), None)
    shake_eff = next((e for e in effects if isinstance(e, dict) and e.get('type') == 'shake'), None)

    if reframe_filter and shake_eff is None and zoom_eff is None:
        filters.append(reframe_filter)
    elif shake_eff is not None:
        if reframe_filter:
            filters.append(reframe_filter)
        amp = int(round(float(shake_eff.get('amplitude', 6))))
        amp = max(1, min(amp, max(1, min(W, H) // 10)))
        freq = float(shake_eff.get('frequency', 10.0))
        if not math.isfinite(freq) or freq <= 0:
            raise ValueError(f'shake frequency 必须有限且为正: {freq!r}')
        freq = min(freq, 30.0)
        filters.append(
            f'scale={W + 2 * amp}:{H + 2 * amp}:force_original_aspect_ratio=increase:flags=lanczos'
        )
        filters.append(
            f"crop={W}:{H}:x='(iw-{W})/2+{amp}*sin(2*PI*t*{freq:.3f})':y='(ih-{H})/2+{amp}*cos(2*PI*t*{freq * 1.3:.3f})'"
        )
        filters.append('setsar=1')
    elif zoom_eff is not None:
        if reframe_filter:
            filters.append(reframe_filter)
        z_start = float(zoom_eff.get('start', 1.0))
        z_end = float(zoom_eff.get('end', zoom_eff.get('scale', 1.1)))
        if not (math.isfinite(z_start) and math.isfinite(z_end)):
            raise ValueError(f'zoom 参数必须为有限数值: {zoom_eff!r}')
        z_start = max(1.0, min(z_start, 2.0))
        z_end = max(1.0, min(z_end, 2.0))
        if math.isclose(z_start, z_end, abs_tol=1e-4):
            sw = max(W, int(round(W * z_start)) // 2 * 2)
            sh = max(H, int(round(H * z_start)) // 2 * 2)
            filters.append(f'scale={sw}:{sh}:force_original_aspect_ratio=increase:flags=lanczos')
            filters.append(f'crop={W}:{H}')
            filters.append('setsar=1')
        else:
            # 先按目标宽高比无重采样裁切，再单次按帧动态 scale + crop 到精确 WxH
            filters.append(
                f"crop=w='if(gt(iw/ih,{W}/{H}),ih*{W}/{H},iw)':h='if(gt(iw/ih,{W}/{H}),ih,iw*{H}/{W})'"
            )
            dz = z_end - z_start
            dur_safe = max(shot_dur, 1.0 / fps)
            filters.append(
                f"scale=w='max({W},2*trunc(({W}*({z_start:.4f}+({dz:.4f})*min(1,t/{dur_safe:.6f})))/2))'"
                f":h='max({H},2*trunc(({H}*({z_start:.4f}+({dz:.4f})*min(1,t/{dur_safe:.6f})))/2))'"
                f":eval=frame:flags=lanczos"
            )
            filters.append(f'crop={W}:{H}')
            filters.append('setsar=1')
    else:
        filters.append(f'scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos')
        filters.append(f'crop={W}:{H}')
        filters.append('setsar=1')

    if sharpen:
        filters.append('unsharp=3:3:0.35:3:3:0.0')

    for eff in effects:
        if not isinstance(eff, dict):
            raise ValueError(f'非法 effect 项：{eff!r}')
        etype = str(eff.get('type', '')).strip().lower()
        if etype in ('zoom', 'shake', ''):
            continue
        if etype in ('fade_in', 'fade_out', 'flash', 'dip_black'):
            color = str(eff.get('color', 'white' if etype == 'flash' else 'black')).strip().lower()
            if color not in ('black', 'white'):
                raise ValueError(f'非法 fade 颜色：{color!r}')
            eframes = max(1, min(int(eff.get('frames', 4)), n_frames))
            edur = eframes / fps
            if etype == 'fade_out':
                st = max(0.0, shot_dur - edur)
                filters.append(f'fade=t=out:st={st:.6f}:d={edur:.6f}:color={color}')
            else:
                st = max(0.0, float(eff.get('start_sec', 0.0)))
                filters.append(f'fade=t=in:st={st:.6f}:d={edur:.6f}:color={color}')
        elif etype in ('blur', 'gblur', 'motion_blur'):
            sigma = float(eff.get('sigma', eff.get('strength', 4.0)))
            if not math.isfinite(sigma) or sigma < 0:
                raise ValueError(f'blur sigma 非法：{sigma!r}')
            sigma = min(sigma, 40.0)
            if sigma > 0.05:
                s_f = eff.get('start_frame')
                e_f = eff.get('end_frame')
                if s_f is not None and e_f is not None:
                    s_i = max(0, int(s_f))
                    e_i = max(s_i, int(e_f))
                    filters.append(f"gblur=sigma={sigma:.3f}:enable='between(n,{s_i},{e_i})'")
                else:
                    filters.append(f'gblur=sigma={sigma:.3f}')
        else:
            raise ValueError(f'不支持的镜头效果类型：{etype!r}')

    if d_next > 0 and not is_img:
        filters.append(f'tpad=stop_mode=clone:stop={d_next}')
    return ','.join(filters)


def build_xfade_filter_complex(chain, shots, in_trans, fps_str):
    """构建带精确有理数时基归一化的 xfade 滤镜图，避免 Matroska 1ms 时基在 24/29.97fps 下丢帧。"""
    rate = Fraction(fps_str)
    num, den = rate.numerator, rate.denominator
    fc = []
    for k in range(len(chain)):
        fc.append(f'[{k}:v]fps={fps_str},settb=1/{num},setpts=N*{den}[s{k}]')
    cur = '[s0]'
    start_0 = shots[chain[0]]['start']
    for k in range(1, len(chain)):
        idx = chain[k]
        t_type, d = in_trans[idx]
        trans_off = float(Fraction(shots[idx]['start'] - start_0, 1) / rate)
        trans_dur = float(Fraction(d, 1) / rate)
        nxt = f'[v{k}]'
        fc.append(f'{cur}[s{k}]xfade=transition={t_type}:duration={trans_dur:.9f}:offset={trans_off:.9f}{nxt}')
        cur = nxt
    return ';'.join(fc), cur


def parse_size(size):
    """size 直接拼进 scale/crop 滤镜串：必须是两个正整数。"""
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(v) is not int or v <= 0 for v in size)):
        raise ValueError(f'size 必须是两个正整数 [宽, 高]：{size!r}')
    return size


def audio_duration(stream, fmt):
    """mkv/webm/ogg 不写流级时长，退回容器级时长。"""
    for v in (stream.get('duration'), fmt.get('duration')):
        try:
            d = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(d):
            return d
    return float('nan')


def probe(path, count=False):
    try:
        from scripts.media_probe import probe_streams_and_format
    except ImportError:
        from media_probe import probe_streams_and_format
    return probe_streams_and_format(path, count_frames=count)


def validate_smart_approval(ev):
    """检测到智能模式 (mode='original' 或含有 smart_workflow) 时验证审批门禁与防篡改指纹；
    仅没有 mode 且不含 smart_workflow 的旧人工事件表保持向后兼容。"""
    mode = ev.get('mode')
    sw = ev.get('smart_workflow')

    # 若声明为 original 或具有 smart_workflow，则必须具备合法 approved 的 smart_workflow
    if mode == 'original' or sw is not None:
        if not sw:
            raise ValueError('SMART_WORKFLOW_NOT_APPROVED')
        try:
            from scripts.smart_schema import fingerprint_render_plan, validate_smart_workflow
        except ImportError:
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
            from scripts.smart_schema import fingerprint_render_plan, validate_smart_workflow

        validate_smart_workflow(sw)
        if sw.get('status') != 'approved':
            raise ValueError('SMART_WORKFLOW_NOT_APPROVED')

        expected = fingerprint_render_plan(ev)
        if sw.get('approval_sha256') != expected:
            raise ValueError('SMART_WORKFLOW_APPROVAL_STALE')


def validate_timeline(ev):
    validate_smart_approval(ev)
    frames, fps = ev['frames'], ev['fps']
    if type(frames) is not int or frames <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError('frames 必须为正整数，fps 必须有限且为正')
    rate = Fraction(ev['fps_str'])
    if rate <= 0 or not math.isclose(float(rate), fps, rel_tol=1e-9):
        raise ValueError('fps 与 fps_str 不一致')
    shots = ev['shots']
    if not shots:
        raise ValueError('shots 不能为空')
    ids, end = set(), 0
    for s in shots:
        if type(s['id']) is not int or s['id'] in ids:
            raise ValueError('镜头 ID 必须为唯一整数')
        ids.add(s['id'])
        if type(s['start']) is not int or type(s['end']) is not int or s['start'] != end or s['end'] <= end:
            raise ValueError('镜头须从 0 起连续覆盖，区间必须为正整数帧')
        end = s['end']
        if not math.isfinite(s.get('material_in', 0)) or s.get('material_in', 0) < 0:
            raise ValueError('material_in 必须有限且非负')
    if end != frames:
        raise ValueError(f'镜头覆盖 {end} 帧，与 frames={frames} 不一致')

    if ev.get("contract_required") and not ev.get("contracts"):
        raise ValueError("CONTRACTS_REQUIRED: 此渲染计划要求镜头契约")

    # 只有经审批且逐镜签署合规证明的契约计划才允许进入渲染。
    # 旧版没有 contracts 的人工时间轴保持兼容。
    if "contracts" in ev:
        try:
            from scripts.shot_contract import preflight_contracts
        except ImportError:
            from shot_contract import preflight_contracts
        preflight_contracts(
            ev["contracts"],
            fps=fps,
            shots=shots,
            required=True,
            required_message="契约列表不能为空",
            error_cls=ValueError,
        )
        if not ev.get("smart_workflow"):
            raise ValueError("SMART_WORKFLOW_NOT_APPROVED: 带契约的计划不得绕过审批")
        audit = ev.get("contract_audit") or {}
        items = audit.get("shots")
        if not isinstance(items, list) or len(items) != len(shots):
            raise ValueError("CONTRACT_AUDIT_MISSING: 缺少逐镜契约审批记录")
        forced = False
        for shot, item in zip(shots, items):
            if not isinstance(item, dict) or item.get("shot_id") != shot["id"]:
                raise ValueError("CONTRACT_AUDIT_MISMATCH: 镜号不匹配")
            if item.get("path") != shot.get("material"):
                raise ValueError(f"CONTRACT_AUDIT_MISMATCH: 镜头 #{shot['id']} 的素材路径变更")
            if not math.isclose(
                float(item.get("in_sec", -1)), float(shot.get("material_in", -2)),
                abs_tol=1e-4,
            ):
                raise ValueError(f"CONTRACT_AUDIT_MISMATCH: 镜头 #{shot['id']} 的素材入点变更")
            if item.get("status") not in ("PASS", "FORCED"):
                raise ValueError(f"CONTRACT_AUDIT_INCOMPLETE: 镜头 #{shot['id']} 未通过契约审核")
            if item["status"] == "FORCED":
                forced = True
                if not str(item.get("reason") or "").strip():
                    raise ValueError("CONTRACT_OVERRIDE_REASON_REQUIRED")
        expected_status = "FORCED" if forced else "PASSED"
        if audit.get("status") != expected_status:
            raise ValueError("CONTRACT_AUDIT_STATUS_MISMATCH")


def _probe_source_dimensions(src, is_img):
    """获取源素材的 (width, height)；失败返回 (0, 0)。"""
    if is_img:
        try:
            import cv2
            img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
            if img is not None and img.size > 0:
                h, w = img.shape[:2]
                return int(w), int(h)
        except Exception:
            pass
    try:
        info = probe(src)
        v = next((s for s in info.get('streams', []) if s.get('codec_type') == 'video'), None)
        if v and v.get('width') and v.get('height'):
            return int(v['width']), int(v['height'])
    except Exception:
        pass
    return 0, 0


def _resolve_optional_flag_config(cli_enabled, plan_cfg, extra_cli=None):
    """合并 CLI 显式参数与计划 JSON 中的可选管线配置，默认关闭返回 None。"""
    cfg = None
    if isinstance(plan_cfg, dict):
        if plan_cfg.get('enabled', True):
            cfg = dict(plan_cfg)
    elif isinstance(plan_cfg, str) and plan_cfg.strip():
        cfg = {'enabled': True, 'value': plan_cfg.strip()}
    elif plan_cfg is True:
        cfg = {'enabled': True}

    if cli_enabled or extra_cli:
        cfg = dict(cfg) if cfg else {'enabled': True}
        cfg['enabled'] = True
        if isinstance(extra_cli, dict):
            for k, v in extra_cli.items():
                if v is not None:
                    cfg[k] = v
    return cfg


def _maybe_smart_reframe_shot(src, shot, W, H, fr, fps, want_n, is_img, tmp, reframe_cfg):
    """当启用 smart_reframe 且源素材宽高比与目标不同时，调用 smart_reframe 预先重构图。
    返回 (effective_src, effective_material_in, did_reframe)。
    """
    shot_rf = shot.get('reframe')
    if shot_rf is False or (isinstance(shot_rf, dict) and shot_rf.get('enabled') is False):
        return src, shot.get('material_in', 0), False
    if isinstance(shot_rf, dict):
        effective_cfg = shot_rf
    elif shot_rf is True:
        effective_cfg = dict(reframe_cfg) if isinstance(reframe_cfg, dict) else {'enabled': True}
        effective_cfg['enabled'] = True
    else:
        effective_cfg = reframe_cfg
    if not effective_cfg:
        return src, shot.get('material_in', 0), False

    src_w, src_h = _probe_source_dimensions(src, is_img)
    if src_w <= 0 or src_h <= 0:
        return src, shot.get('material_in', 0), False

    src_ratio = float(src_w) / float(src_h)
    dst_ratio = float(W) / float(H)
    if abs(src_ratio - dst_ratio) / max(dst_ratio, 1e-6) <= 0.05:
        return src, shot.get('material_in', 0), False

    try:
        from scripts.smart_reframe import reframe_image, reframe_video
    except ImportError:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from scripts.smart_reframe import reframe_image, reframe_video

    sample_stride = int(effective_cfg.get('sample_stride', 2)) if isinstance(effective_cfg, dict) else 2
    use_face_boost = bool(effective_cfg.get('use_face_boost', True)) if isinstance(effective_cfg, dict) else True

    if is_img:
        out_img = os.path.join(tmp, f"reframed_{shot['id']:03d}.png")
        reframe_image(
            src,
            output_path=out_img,
            aspect=(W, H),
            target_size=(W, H),
            use_face_boost=use_face_boost,
        )
        return out_img, 0, True

    mat_in = float(shot.get('material_in', 0) or 0.0)
    spd = float(shot.get('speed') or 1.0)
    slice_dur = (want_n / float(fps)) * max(spd, 1.0) + 0.5
    trimmed_in = os.path.join(tmp, f"reframe_in_{shot['id']:03d}.mkv")
    subprocess.run([
        'ffmpeg', '-v', 'error', '-y',
        '-ss', f'{mat_in:.6f}', '-t', f'{slice_dur:.6f}',
        '-i', src, '-an', '-c:v', 'ffv1', '-pix_fmt', 'yuv420p', trimmed_in,
    ], check=True)

    reframed_vid = os.path.join(tmp, f"reframed_{shot['id']:03d}.mp4")
    backend = str(effective_cfg.get('backend', 'ffmpeg')).strip().lower() if isinstance(effective_cfg, dict) else 'ffmpeg'
    try:
        reframe_video(
            trimmed_in,
            reframed_vid,
            aspect=(W, H),
            target_size=(W, H),
            backend=backend,
            sample_stride=max(1, sample_stride),
            use_face_boost=use_face_boost,
        )
    except Exception:
        if backend == 'opencv':
            raise
        reframe_video(
            trimmed_in,
            reframed_vid,
            aspect=(W, H),
            target_size=(W, H),
            backend='opencv',
            sample_stride=max(1, sample_stride),
            use_face_boost=use_face_boost,
        )
    return reframed_vid, 0, True


DEFAULT_COLOR_GRADE_STRENGTH = 0.6


def _apply_color_grade_stage(in_video, out_video, color_cfg, ev, resolve_fn, fr, tmp):
    """后处理自动调色阶段：支持参考视频/图片、ColorProfile JSON 或 .cube 3D LUT，保留原音轨与帧率。"""
    try:
        from scripts.color_grade import (
            ColorProfile,
            build_ffmpeg_grade_filter,
            extract_color_profile,
            generate_cube_lut,
        )
    except ImportError:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from scripts.color_grade import (
            ColorProfile,
            build_ffmpeg_grade_filter,
            extract_color_profile,
            generate_cube_lut,
        )

    strength = float(color_cfg.get('strength', DEFAULT_COLOR_GRADE_STRENGTH))
    if not math.isfinite(strength) or not (0.0 <= strength <= 1.0):
        raise ValueError(f'color_grade strength 必须在 [0.0, 1.0] 内：{strength!r}')
    preserve_luma = bool(color_cfg.get('preserve_luma', False))
    use_lut = bool(color_cfg.get('use_lut', True))
    lut_size = int(color_cfg.get('lut_size', 17))
    sample_frames = int(color_cfg.get('sample_frames', 12))

    raw_lut = color_cfg.get('lut')
    raw_ref = color_cfg.get('reference') or color_cfg.get('value')
    ref_from_cli = bool(color_cfg.get('_reference_from_cli', False))
    lut_from_cli = bool(color_cfg.get('_lut_from_cli', False))
    if color_cfg.get('_from_cli') and not ref_from_cli and not lut_from_cli:
        if raw_ref:
            ref_from_cli = True
        elif raw_lut:
            lut_from_cli = True

    def _res(p, is_cli_path):
        return str(Path(p).resolve()) if is_cli_path else resolve_fn(p)

    lut_file = None
    vf = None
    if raw_lut and not (ref_from_cli and raw_ref):
        lut_path = Path(_res(raw_lut, lut_from_cli))
        if not lut_path.is_file():
            raise FileNotFoundError(f'调色 LUT 文件不存在：{lut_path}')
        dummy = ColorProfile(50.0, 10.0, 0.0, 5.0, 0.0, 5.0, {'r': {'p5': 0, 'p50': 128, 'p95': 255}, 'g': {'p5': 0, 'p50': 128, 'p95': 255}, 'b': {'p5': 0, 'p50': 128, 'p95': 255}}, 0.5, 0.2, 0.2, 0.0, 0.0)
        vf = build_ffmpeg_grade_filter(dummy, dummy, lut_path=lut_path, strength=strength)
    else:
        if not raw_ref:
            raw_ref = ev.get('ref')
            ref_from_cli = False
        if not raw_ref:
            raise ValueError('启用了 color_grade 但未提供 --reference-color、color_grade.reference、color_grade.lut 或 events.ref')
        ref_path = Path(_res(raw_ref, ref_from_cli))
        if not ref_path.is_file():
            raise FileNotFoundError(f'调色参考文件不存在：{ref_path}')
        if ref_path.suffix.lower() == '.cube':
            dummy = ColorProfile(50.0, 10.0, 0.0, 5.0, 0.0, 5.0, {'r': {'p5': 0, 'p50': 128, 'p95': 255}, 'g': {'p5': 0, 'p50': 128, 'p95': 255}, 'b': {'p5': 0, 'p50': 128, 'p95': 255}}, 0.5, 0.2, 0.2, 0.0, 0.0)
            vf = build_ffmpeg_grade_filter(dummy, dummy, lut_path=ref_path, strength=strength)
        else:
            if ref_path.suffix.lower() == '.json':
                ref_profile = ColorProfile.from_json(ref_path.read_text(encoding='utf-8'))
            else:
                ref_profile = extract_color_profile(ref_path, sample_frames=sample_frames)
            src_profile = extract_color_profile(in_video, sample_frames=sample_frames)
            if use_lut:
                lut_file = Path(tmp) / 'auto_grade.cube'
                generate_cube_lut(
                    src_profile=src_profile,
                    ref_profile=ref_profile,
                    output_path=lut_file,
                    size=lut_size,
                    strength=strength,
                    preserve_luma=preserve_luma,
                )
            vf = build_ffmpeg_grade_filter(
                src_profile=src_profile,
                ref_profile=ref_profile,
                lut_path=lut_file,
                strength=strength,
            )

    subprocess.run([
        'ffmpeg', '-v', 'error', '-y',
        '-i', str(in_video),
        '-vf', vf,
        '-map', '0:v:0', '-map', '0:a?',
        '-c:v', 'libx264', '-crf', '14', '-pix_fmt', 'yuv420p', '-r', fr,
        '-c:a', 'copy',
        str(out_video),
    ], check=True)


def _apply_overlays_stage(in_video, out_video, overlay_cfg, resolve_fn, W, H, fr, fps, tmp):
    """后处理字幕/花字叠加阶段：加载 SRT/ASS/JSON 轨道并合成到成片，严格保留音轨与精确 CFR。"""
    try:
        from scripts.overlay_replicator import composite_overlays_on_video, infer_aspect_preset, load_track
    except ImportError:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from scripts.overlay_replicator import composite_overlays_on_video, infer_aspect_preset, load_track

    raw_track = overlay_cfg.get('track') or overlay_cfg.get('path') or overlay_cfg.get('value')
    if not raw_track:
        raise ValueError('启用了 overlays 但未指定轨道路径（--overlays / overlays.track）')
    from_cli = bool(overlay_cfg.get('_from_cli', False))
    track_path = Path(raw_track).resolve() if from_cli else Path(resolve_fn(raw_track))
    if not track_path.is_file():
        raise FileNotFoundError(f'字幕/花字轨道文件不存在：{track_path}')

    track = load_track(track_path)
    ar = overlay_cfg.get('aspect_ratio') or infer_aspect_preset(W, H)
    raw_overlaid = os.path.join(tmp, 'overlaid_raw.mp4')
    composite_overlays_on_video(
        in_video,
        raw_overlaid,
        track,
        aspect_ratio=ar,
        fps=fps,
    )
    # 重新封装为精确 CFR 的 libx264 并从原渲染成片无损拷贝音轨
    subprocess.run([
        'ffmpeg', '-v', 'error', '-y',
        '-i', raw_overlaid,
        '-i', str(in_video),
        '-map', '0:v:0', '-map', '1:a?',
        '-c:v', 'libx264', '-crf', '14', '-pix_fmt', 'yuv420p', '-r', fr,
        '-c:a', 'copy',
        str(out_video),
    ], check=True)


_FFMPEG_FILTER_CACHE = {}


def _ffmpeg_has_filter(filter_name):
    """检测本机 ffmpeg 是否支持指定滤镜（结果缓存）。"""
    key = str(filter_name).strip().lower()
    if key in _FFMPEG_FILTER_CACHE:
        return _FFMPEG_FILTER_CACHE[key]
    try:
        res = subprocess.run(
            ['ffmpeg', '-hide_banner', '-filters'],
            capture_output=True,
            text=True,
            errors='ignore',
            check=False,
        )
        found = bool(re.search(rf'\s{re.escape(key)}\s', res.stdout or ''))
    except OSError:
        found = False
    _FFMPEG_FILTER_CACHE[key] = found
    return found


def _escape_ffmpeg_filter_path(path):
    """转义文件路径以便安全嵌入 FFmpeg filter_complex 参数中。"""
    posix = str(path).replace('\\', '/')
    return posix.replace("'", r"\'").replace(':', r'\:')


def _compute_inline_reframe_filter(src, shot, W, H, fps, want_n, is_img, reframe_cfg):
    """计算单镜头内联 Smart Reframe 滤镜串（零中间编码），无需重构图时返回 None。"""
    shot_rf = shot.get('reframe')
    if shot_rf is False or (isinstance(shot_rf, dict) and shot_rf.get('enabled') is False):
        return None
    if isinstance(shot_rf, dict):
        effective_cfg = shot_rf
    elif shot_rf is True:
        effective_cfg = dict(reframe_cfg) if isinstance(reframe_cfg, dict) else {'enabled': True}
        effective_cfg['enabled'] = True
    else:
        effective_cfg = reframe_cfg
    if not effective_cfg:
        return None

    src_w, src_h = _probe_source_dimensions(src, is_img)
    if src_w <= 0 or src_h <= 0:
        return None
    src_ratio = float(src_w) / float(src_h)
    dst_ratio = float(W) / float(H)
    if abs(src_ratio - dst_ratio) / max(dst_ratio, 1e-6) <= 0.05:
        return None

    try:
        from scripts.smart_reframe import analyze_video_reframe, build_ffmpeg_reframe_filter, reframe_image
    except ImportError:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from scripts.smart_reframe import analyze_video_reframe, build_ffmpeg_reframe_filter, reframe_image

    sample_stride = int(effective_cfg.get('sample_stride', 2)) if isinstance(effective_cfg, dict) else 2
    use_face_boost = bool(effective_cfg.get('use_face_boost', True)) if isinstance(effective_cfg, dict) else True

    if is_img:
        plan = reframe_image(
            src,
            output_path=None,
            aspect=(W, H),
            target_size=(W, H),
            use_face_boost=use_face_boost,
        )
        return plan.get('ffmpeg_filter') or build_ffmpeg_reframe_filter(plan, out_w=W, out_h=H)

    mat_in = float(shot.get('material_in', 0) or 0.0)
    spd = float(shot.get('speed') or 1.0)
    max_f = max(want_n + 15, int(math.ceil(want_n * max(spd, 1.0) * 1.2)) + 15)
    plan = analyze_video_reframe(
        src,
        aspect=(W, H),
        target_size=(W, H),
        sample_stride=max(1, sample_stride),
        use_face_boost=use_face_boost,
        start_sec=mat_in,
        max_frames=max_f,
    )
    return build_ffmpeg_reframe_filter(plan, out_w=W, out_h=H)


def _extract_timeline_color_profile(shots, fps, sample_frames=12):
    """按镜头时长权重跨全片采样真实素材帧，构建单次管线内联 3D LUT 所需的源色彩画像。"""
    import cv2
    try:
        from scripts.color_grade import _read_image_rgb, extract_color_profile_from_frames
    except ImportError:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from scripts.color_grade import _read_image_rgb, extract_color_profile_from_frames

    total_frames = max(1, sum(max(1, int(s['end']) - int(s['start'])) for s in shots))
    sampled_rgb = []
    max_dim = 256

    for s in shots:
        src = s['material']
        n = max(1, int(s['end']) - int(s['start']))
        quota = max(1, int(round(sample_frames * (n / float(total_frames)))))
        is_img = os.path.splitext(src)[1].lower() in ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff')
        if is_img:
            rgb = _read_image_rgb(Path(src), max_dim=max_dim)
            for _ in range(quota):
                sampled_rgb.append(rgb)
            continue

        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            continue
        try:
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if not math.isfinite(src_fps) or src_fps <= 0.0:
                src_fps = float(fps)
            mat_in = float(s.get('material_in', 0.0) or 0.0)
            shot_dur = n / float(fps)
            times = [mat_in + shot_dur * ((k + 0.5) / float(quota)) for k in range(quota)]
            for t in times:
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, bgr = cap.read()
                if not ok or bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                if max(h, w) > max_dim:
                    sc = max_dim / float(max(h, w))
                    rgb = cv2.resize(rgb, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
                sampled_rgb.append(rgb)
        finally:
            cap.release()

    if not sampled_rgb:
        raise ValueError('无法从时间轴素材采样帧以构建源色彩画像')
    return extract_color_profile_from_frames(sampled_rgb, source_path='timeline_shots')


def _build_inline_color_grade_filter(color_cfg, ev, shots, fps, resolve_fn, tmp):
    """为单次 filter_complex 构建内联调色滤镜（优先 3D LUT trilinear 插值）。"""
    try:
        from scripts.color_grade import (
            ColorProfile,
            build_ffmpeg_grade_filter,
            extract_color_profile,
            generate_cube_lut,
        )
    except ImportError:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from scripts.color_grade import (
            ColorProfile,
            build_ffmpeg_grade_filter,
            extract_color_profile,
            generate_cube_lut,
        )

    strength = float(color_cfg.get('strength', DEFAULT_COLOR_GRADE_STRENGTH))
    if not math.isfinite(strength) or not (0.0 <= strength <= 1.0):
        raise ValueError(f'color_grade strength 必须在 [0.0, 1.0] 内：{strength!r}')
    preserve_luma = bool(color_cfg.get('preserve_luma', False))
    use_lut = bool(color_cfg.get('use_lut', True))
    lut_size = int(color_cfg.get('lut_size', 17))
    sample_frames = int(color_cfg.get('sample_frames', 12))

    raw_lut = color_cfg.get('lut')
    raw_ref = color_cfg.get('reference') or color_cfg.get('value')
    ref_from_cli = bool(color_cfg.get('_reference_from_cli', False))
    lut_from_cli = bool(color_cfg.get('_lut_from_cli', False))
    if color_cfg.get('_from_cli') and not ref_from_cli and not lut_from_cli:
        if raw_ref:
            ref_from_cli = True
        elif raw_lut:
            lut_from_cli = True

    def _res(p, is_cli_path):
        return str(Path(p).resolve()) if is_cli_path else resolve_fn(p)

    if raw_lut and not (ref_from_cli and raw_ref):
        lut_path = Path(_res(raw_lut, lut_from_cli))
        if not lut_path.is_file():
            raise FileNotFoundError(f'调色 LUT 文件不存在：{lut_path}')
        escaped = _escape_ffmpeg_filter_path(lut_path)
        return f"lut3d=file='{escaped}':interp=trilinear"

    if not raw_ref:
        raw_ref = ev.get('ref')
        ref_from_cli = False
    if not raw_ref:
        raise ValueError('启用了 color_grade 但未提供 --reference-color、color_grade.reference、color_grade.lut 或 events.ref')
    ref_path = Path(_res(raw_ref, ref_from_cli))
    if not ref_path.is_file():
        raise FileNotFoundError(f'调色参考文件不存在：{ref_path}')

    if ref_path.suffix.lower() == '.cube':
        escaped = _escape_ffmpeg_filter_path(ref_path)
        return f"lut3d=file='{escaped}':interp=trilinear"

    if ref_path.suffix.lower() == '.json':
        ref_profile = ColorProfile.from_json(ref_path.read_text(encoding='utf-8'))
    else:
        ref_profile = extract_color_profile(ref_path, sample_frames=sample_frames)

    src_profile = _extract_timeline_color_profile(shots, fps, sample_frames=sample_frames)
    if use_lut:
        lut_file = Path(tmp) / 'single_pass_grade.cube'
        generate_cube_lut(
            src_profile=src_profile,
            ref_profile=ref_profile,
            output_path=lut_file,
            size=lut_size,
            strength=strength,
            preserve_luma=preserve_luma,
        )
        escaped = _escape_ffmpeg_filter_path(lut_file)
        return f"lut3d=file='{escaped}':interp=trilinear"

    return build_ffmpeg_grade_filter(
        src_profile=src_profile,
        ref_profile=ref_profile,
        lut_path=None,
        strength=strength,
    )


def render_single_pass(
    ev,
    out_video,
    *,
    music=None,
    off=0.0,
    dur=None,
    in_trans=None,
    reframe_cfg=None,
    color_grade_cfg=None,
    overlays_cfg=None,
    sharpen=False,
    resolve_fn=None,
    tmp=None,
):
    """单次 FFmpeg filter_complex 统一管线：将 Smart Reframe、缩放锐化、转场拼接、
    3D LUT 调色、ASS 字幕叠加与采样精确音轨在单代编码内完成，消除多代重编码画质损耗。"""
    W, H = parse_size(ev.get('size', [1280, 720]))
    fr, fps = ev['fps_str'], float(ev['fps'])
    rate = Fraction(fr)
    num, den = rate.numerator, rate.denominator
    shots = ev['shots']
    if dur is None:
        dur = ev['frames'] / fps
    if resolve_fn is None:
        def resolve_fn(p):
            return str(Path(p).resolve())
    if in_trans is None:
        in_trans = [(None, 0)] * len(shots)

    own_tmp = tmp is None
    if own_tmp:
        tmp = tempfile.mkdtemp(prefix='revideo_sp_')

    try:
        inputs = []
        fc_parts = []
        next_in_idx = 0

        for i, s in enumerate(shots):
            n = s['end'] - s['start']
            d_next = in_trans[i + 1][1] if i + 1 < len(shots) else 0
            want_n = n + d_next
            src = s['material']
            is_img = os.path.splitext(src)[1].lower() in ('.jpg', '.jpeg', '.png', '.webp')
            mat_in = float(s.get('material_in', 0) or 0.0)

            # 预检视频源时长，确保素材不足时给出与多阶段管线一致的清晰报错
            if not is_img:
                try:
                    info = probe(src)
                    v_st = next((st for st in info.get('streams', []) if st.get('codec_type') == 'video'), None)
                    src_dur = audio_duration(v_st or {}, info.get('format', {}))
                    spd = float(s.get('speed') or 1.0)
                    need_src_dur = (n / fps) * spd
                    if math.isfinite(src_dur) and (src_dur - mat_in) + (1.5 / fps) < need_src_dur:
                        avail_frames = max(0, int(round((src_dur - mat_in) * fps / max(spd, 1e-6))))
                        raise SystemExit(f"第 {s['id']} 镜素材不够长：要 {n} 帧，只有 {avail_frames} 帧（{src}）")
                except SystemExit:
                    raise
                except Exception:
                    pass

            reframe_filter = _compute_inline_reframe_filter(src, s, W, H, fps, want_n, is_img, reframe_cfg)
            vf = build_shot_vf(
                s, W, H, fr,
                n_frames=n,
                d_next=d_next,
                is_img=is_img,
                reframe_filter=reframe_filter,
                sharpen=sharpen,
            )

            shot_in_idx = next_in_idx
            next_in_idx += 1
            if is_img:
                img_dur = (want_n + 2) / fps
                inputs.extend(['-loop', '1', '-framerate', fr, '-t', f'{img_dur:.6f}', '-i', src])
            else:
                inputs.extend(['-ss', f'{mat_in:.6f}', '-i', src])

            vf_cfg = s.get('viewfinder')
            if vf_cfg:
                import cv2
                try:
                    from scripts.viewfinder_fx import generate_viewfinder_overlay
                except ImportError:
                    from viewfinder_fx import generate_viewfinder_overlay
                rec_red = vf_cfg.get('rec_red', True) if isinstance(vf_cfg, dict) else True
                vf_opacity = float(vf_cfg.get('opacity', 1.0)) if isinstance(vf_cfg, dict) else 1.0
                overlay_img = generate_viewfinder_overlay(W, H, rec_red=bool(rec_red), opacity=vf_opacity)
                ov_path = os.path.join(tmp, f"vf_{s['id']:03d}.png")
                cv2.imwrite(ov_path, overlay_img)
                ov_in_idx = next_in_idx
                next_in_idx += 1
                inputs.extend(['-loop', '1', '-framerate', fr, '-t', f'{(want_n + 2) / fps:.6f}', '-i', ov_path])
                fc_parts.append(
                    f'[{shot_in_idx}:v]{vf},trim=end_frame={want_n},settb=1/{num},setpts=N*{den}[sb{i}]'
                )
                fc_parts.append(
                    f'[sb{i}][{ov_in_idx}:v]overlay=0:0:shortest=1,trim=end_frame={want_n},settb=1/{num},setpts=N*{den}[s{i}]'
                )
            else:
                fc_parts.append(
                    f'[{shot_in_idx}:v]{vf},trim=end_frame={want_n},settb=1/{num},setpts=N*{den}[s{i}]'
                )

        # 按硬切拆成连续转场段
        chains = [[0]]
        for i in range(1, len(shots)):
            if in_trans[i][1] > 0:
                chains[-1].append(i)
            else:
                chains.append([i])

        chain_labels = []
        for ci, ch in enumerate(chains):
            if len(ch) == 1:
                chain_labels.append(f'[s{ch[0]}]')
                continue
            cur = f'[s{ch[0]}]'
            start_0 = shots[ch[0]]['start']
            for k in range(1, len(ch)):
                idx = ch[k]
                t_type, d = in_trans[idx]
                trans_off = float(Fraction(shots[idx]['start'] - start_0, 1) / rate)
                trans_dur = float(Fraction(d, 1) / rate)
                nxt = f'[c{ci}_v{k}]'
                fc_parts.append(
                    f'{cur}[s{idx}]xfade=transition={t_type}:duration={trans_dur:.9f}:offset={trans_off:.9f}{nxt}'
                )
                cur = nxt
            chain_labels.append(cur)

        if len(chain_labels) > 1:
            fc_parts.append(f"{''.join(chain_labels)}concat=n={len(chain_labels)}:v=1:a=0[v_cat]")
            v_cur = '[v_cat]'
        else:
            v_cur = chain_labels[0]

        # 单次内联后处理链：3D LUT 调色 + ASS 字幕（严格按顺序，字幕不受 LUT 偏色）
        post_filters = []
        if color_grade_cfg:
            post_filters.append(
                _build_inline_color_grade_filter(color_grade_cfg, ev, shots, fps, resolve_fn, tmp)
            )

        need_post_overlay_fallback = False
        if overlays_cfg:
            if _ffmpeg_has_filter('ass'):
                try:
                    from scripts.overlay_replicator import infer_aspect_preset, load_track, save_ass
                except ImportError:
                    import sys
                    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
                    from scripts.overlay_replicator import infer_aspect_preset, load_track, save_ass
                raw_track = overlays_cfg.get('track') or overlays_cfg.get('path') or overlays_cfg.get('value')
                if not raw_track:
                    raise ValueError('启用了 overlays 但未指定轨道路径（--overlays / overlays.track）')
                from_cli = bool(overlays_cfg.get('_from_cli', False))
                track_path = Path(raw_track).resolve() if from_cli else Path(resolve_fn(raw_track))
                if not track_path.is_file():
                    raise FileNotFoundError(f'字幕/花字轨道文件不存在：{track_path}')
                track = load_track(track_path)
                ar = overlays_cfg.get('aspect_ratio') or infer_aspect_preset(W, H)
                ass_path = Path(tmp) / 'single_pass_overlays.ass'
                save_ass(track, ass_path, width=W, height=H, aspect_ratio=ar)
                escaped_ass = _escape_ffmpeg_filter_path(ass_path)
                post_filters.append(f"ass='{escaped_ass}'")
            else:
                need_post_overlay_fallback = True

        if post_filters:
            fc_parts.append(f"{v_cur}{','.join(post_filters)}[v_out]")
            v_cur = '[v_out]'

        map_args = ['-map', v_cur]
        if music:
            aud_idx = next_in_idx
            next_in_idx += 1
            inputs.extend(['-ss', f'{off:.8f}', '-t', f'{dur:.8f}', '-i', music])
            fc_parts.append(
                f'[{aud_idx}:a:0]atrim=0:{dur:.8f},asetpts=PTS-STARTPTS,aresample=async=1:first_pts=0[a_out]'
            )
            map_args.extend(['-map', '[a_out]', '-c:a', 'aac', '-b:a', '256k'])
        else:
            map_args.append('-an')

        render_target = os.path.join(tmp, 'single_pass_pre_overlay.mp4') if need_post_overlay_fallback else str(out_video)
        cmd = [
            'ffmpeg', '-v', 'error', '-y',
            *inputs,
            '-filter_complex', ';'.join(fc_parts),
            *map_args,
            '-c:v', 'libx264', '-crf', '14', '-pix_fmt', 'yuv420p',
            '-fps_mode', 'cfr', '-r', fr,
            render_target,
        ]
        subprocess.run(cmd, check=True)

        if need_post_overlay_fallback:
            _apply_overlays_stage(render_target, str(out_video), overlays_cfg, resolve_fn, W, H, fr, fps, tmp)
        return str(out_video)
    finally:
        if own_tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def _default_max_workers():
    return min(4, os.cpu_count() or 1)


def _run_bounded_parallel(tasks, worker_fn, max_workers=None):
    """使用有界线程池并发执行独立任务，严格保持输入顺序并在任一异常时取消剩余任务。"""
    if not tasks:
        return []
    workers = _default_max_workers() if max_workers is None else int(max_workers)
    if workers < 1:
        raise ValueError(f'max_workers 必须为正整数：{max_workers!r}')
    effective = min(workers, len(tasks))
    if effective <= 1:
        return [worker_fn(task) for task in tasks]
    with ThreadPoolExecutor(max_workers=effective) as pool:
        futures = [pool.submit(worker_fn, task) for task in tasks]
        results = [None] * len(tasks)
        try:
            for idx, fut in enumerate(futures):
                results[idx] = fut.result()
        except BaseException:
            for fut in futures:
                fut.cancel()
            raise
        return results


def _render_shots_multi_stage(
    shots,
    in_trans,
    W,
    H,
    fr,
    fps,
    tmp,
    reframe_cfg=None,
    sharpen_enabled=False,
    max_workers=None,
):
    """并发渲染多阶段管线中的各独立镜头无损中间件并核验精确帧数，返回严格按镜头顺序排列的路径列表。"""
    def _render_one(item):
        i, s = item
        n = s['end'] - s['start']
        d_next = in_trans[i + 1][1] if i + 1 < len(shots) else 0
        want_n = n + d_next
        p = os.path.join(tmp, f"{s['id']:03d}.mkv")
        src = s['material']
        is_img = os.path.splitext(src)[1].lower() in ('.jpg', '.jpeg', '.png', '.webp')
        eff_src, eff_mat_in, _did_reframe = _maybe_smart_reframe_shot(
            src, s, W, H, fr, fps, want_n, is_img, tmp, reframe_cfg
        )
        inp = ['-loop', '1', '-framerate', fr, '-i', eff_src] if is_img else ['-ss', str(eff_mat_in), '-i', eff_src]
        vf = build_shot_vf(s, W, H, fr, n_frames=n, d_next=d_next, is_img=is_img, sharpen=sharpen_enabled)

        vf_cfg = s.get('viewfinder')
        if vf_cfg:
            import cv2
            try:
                from scripts.viewfinder_fx import generate_viewfinder_overlay
            except ImportError:
                from viewfinder_fx import generate_viewfinder_overlay
            rec_red = vf_cfg.get('rec_red', True) if isinstance(vf_cfg, dict) else True
            vf_opacity = float(vf_cfg.get('opacity', 1.0)) if isinstance(vf_cfg, dict) else 1.0
            overlay_img = generate_viewfinder_overlay(W, H, rec_red=bool(rec_red), opacity=vf_opacity)
            ov_path = os.path.join(tmp, f"vf_{s['id']:03d}.png")
            cv2.imwrite(ov_path, overlay_img)
            # 在同一次无损编码内叠加 HUD，避免额外重编码损失画质
            cmd = [
                'ffmpeg', '-v', 'error', '-y', *inp,
                '-loop', '1', '-framerate', fr, '-i', ov_path,
                '-filter_complex', f'[0:v]{vf}[base];[base][1:v]overlay=0:0:shortest=1[out]',
                '-map', '[out]', '-frames:v', str(want_n), '-an',
                '-c:v', 'ffv1', '-pix_fmt', 'yuv420p', p,
            ]
        else:
            # 无损中间件，避免逐镜重编码把 SSIM 拉低
            cmd = [
                'ffmpeg', '-v', 'error', '-y', *inp, '-vf', vf, '-frames:v', str(want_n), '-an',
                '-c:v', 'ffv1', '-pix_fmt', 'yuv420p', p,
            ]
        subprocess.run(cmd, check=True)
        got = int(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                                           '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', p]))
        if got != want_n:
            raise SystemExit(f"第 {s['id']} 镜素材不够长：要 {n} 帧，只有 {got - d_next} 帧（{src}）")
        return p

    return _run_bounded_parallel(list(enumerate(shots)), _render_one, max_workers=max_workers)


def _render_chains_multi_stage(chains, raw_parts, shots, in_trans, fr, tmp, max_workers=None):
    """并发合成彼此独立的连续转场段，严格保持段序。"""
    def _render_chain(item):
        ci, ch = item
        if len(ch) == 1:
            return raw_parts[ch[0]]
        cp = os.path.join(tmp, f'chain_{ci:03d}.mkv')
        inps = []
        for idx in ch:
            inps += ['-i', raw_parts[idx]]
        fc_str, cur = build_xfade_filter_complex(ch, shots, in_trans, fr)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', *inps, '-filter_complex', fc_str,
                        '-map', cur, '-an', '-c:v', 'ffv1', '-pix_fmt', 'yuv420p', cp], check=True)
        return cp

    return _run_bounded_parallel(list(enumerate(chains)), _render_chain, max_workers=max_workers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('events')
    ap.add_argument('out')
    ap.add_argument('--music')
    ap.add_argument('--offset', type=float)
    ap.add_argument('--keep-temp', action='store_true', help='保留 ffv1 中间文件（排查用）')
    ap.add_argument('--transition', help='全局默认转场，如 fade:6 或 wipeleft:4（shots[i].transition 可单独覆盖）')
    ap.add_argument('--smart-reframe', action='store_true', help='当素材宽高比与输出尺寸不同时启用 smart_reframe 智能重构图')
    ap.add_argument('--color-grade', action='store_true', help='启用自动调色匹配（默认参考 events.ref 或 --reference-color）')
    ap.add_argument('--reference-color', help='调色参考视频/图片、ColorProfile JSON 或 .cube 3D LUT 路径')
    ap.add_argument('--color-grade-strength', type=float, default=None, help='调色强度 [0.0, 1.0]（默认 0.6）')
    ap.add_argument('--overlays', '--overlay-track', dest='overlays', help='字幕/花字覆盖轨路径（.srt / .ass / .json）')
    ap.add_argument('--render-mode', choices=('single-pass', 'multi-stage', 'auto'), default='auto',
                    help='渲染管线模式：single-pass 单代滤镜图 / multi-stage 多阶段无损中间件 / auto 自动选择（默认 auto）')
    ap.add_argument('--workers', type=int, default=_default_max_workers(),
                    help='multi-stage 模式并发渲染工作线程数（默认 min(4, cpu_count)）')
    ap.add_argument('--sharpen', action='store_true', default=False,
                    help='缩放后叠加轻度锐化 unsharp=3:3:0.35:3:3:0.0（默认关闭以保持像素恒等）')
    ap.add_argument('--review-report', help='渲染完成后生成并排视觉审片 HTML 报告路径')
    ap.add_argument('--contact-sheet', help='渲染完成后生成并排视觉审片 PNG 联系表路径')
    o = ap.parse_args()
    if o.workers < 1:
        raise ValueError(f'--workers 必须为正整数：{o.workers!r}')
    with open(o.events, encoding='utf-8') as f:
        ev = json.load(f)
    validate_timeline(ev)
    base = Path(o.events).resolve().parent
    def resolve(path):
        p = Path(path)
        return str(p if p.is_absolute() else base / p)
    for shot in ev['shots']:
        if shot.get('material'):
            shot['material'] = resolve(shot['material'])

    reframe_cfg = _resolve_optional_flag_config(o.smart_reframe, ev.get('reframe'))
    color_extra = None
    if o.reference_color or o.color_grade or o.color_grade_strength is not None:
        color_extra = {}
        if o.reference_color:
            color_extra['reference'] = o.reference_color
            color_extra['_reference_from_cli'] = True
        if o.color_grade_strength is not None:
            color_extra['strength'] = o.color_grade_strength
    color_grade_cfg = _resolve_optional_flag_config(
        bool(o.color_grade or o.reference_color),
        ev.get('color_grade'),
        extra_cli=color_extra,
    )
    if color_grade_cfg and o.reference_color:
        color_grade_cfg.pop('lut', None)
    overlay_extra = {'track': o.overlays, '_from_cli': True} if o.overlays else None
    overlays_cfg = _resolve_optional_flag_config(
        bool(o.overlays),
        ev.get('overlays'),
        extra_cli=overlay_extra,
    )

    audio_cfg = ev.get('audio') or {}
    is_no_audio = (audio_cfg.get('mode') == 'none')

    m = ev.get('music') or {}
    music = o.music or m.get('song') or ev.get('ref')
    if not music:
        if not is_no_audio:
            raise ValueError('没有音源：需要 --music、music.song 或带音轨的 events.ref')
        music = None
    else:
        music = str(Path(o.music).resolve()) if o.music else resolve(music)

    dur = ev['frames'] / ev['fps']
    off = 0.0
    if music:
        off = o.offset if o.offset is not None else (m.get('song_offset') or 0) if not o.music and m.get('song') else 0
        if not math.isfinite(off) or off < 0:
            raise ValueError('音轨起点必须有限且非负')
        pr = probe(music)
        audio = [s for s in pr['streams'] if s['codec_type'] == 'audio']
        if not audio:
            raise ValueError(f'音源没有音轨：{music}')
        available = audio_duration(audio[0], pr.get('format', {}))
        if not math.isfinite(available) or available + 0.001 < off + dur:
            raise ValueError(f'音源不足或无法确认时长：需要 {off + dur:.4f} 秒，实际 {available}')

    W, H = parse_size(ev.get('size', [1280, 720]))
    fr, fps = ev['fps_str'], float(ev['fps'])
    shots = ev['shots']
    missing = [f"#{s['id']}[role: {s.get('role') or '未填'}]" for s in shots if not s.get('material')]
    if missing:
        raise SystemExit(f"这些镜头还没有素材：{', '.join(missing)}")
    tmp = tempfile.mkdtemp(prefix='revideo_')
    if not o.keep_temp:
        atexit.register(shutil.rmtree, tmp, True)

    # in_trans[i] = 进入第 i 镜的转场 (type, frames)，首镜无进入转场
    in_trans = [(None, 0)]
    for i in range(1, len(shots)):
        raw = shots[i].get('transition') if 'transition' in shots[i] else o.transition
        t_type, d = parse_trans(raw, fps=fps)
        max_d = min(shots[i - 1]['end'] - shots[i - 1]['start'], shots[i]['end'] - shots[i]['start']) - 1
        d = max(0, min(d, max_d)) if t_type else 0
        in_trans.append((t_type if d > 0 else None, d))

    sharpen_enabled = bool(o.sharpen or ev.get('sharpen', False))
    requested_mode = o.render_mode
    if requested_mode == 'auto':
        reframe_wants_opencv = (
            isinstance(reframe_cfg, dict) and str(reframe_cfg.get('backend', '')).strip().lower() == 'opencv'
        )
        effective_mode = 'multi-stage' if reframe_wants_opencv else 'single-pass'
    else:
        effective_mode = requested_mode

    out_path = Path(o.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage_video = os.path.join(tmp, 'concat_out.mp4')

    if effective_mode == 'single-pass':
        render_single_pass(
            ev,
            stage_video,
            music=music,
            off=off,
            dur=dur,
            in_trans=in_trans,
            reframe_cfg=reframe_cfg,
            color_grade_cfg=color_grade_cfg,
            overlays_cfg=overlays_cfg,
            sharpen=sharpen_enabled,
            resolve_fn=resolve,
            tmp=tmp,
        )
    else:
        raw_parts = _render_shots_multi_stage(
            shots,
            in_trans,
            W,
            H,
            fr,
            fps,
            tmp,
            reframe_cfg=reframe_cfg,
            sharpen_enabled=sharpen_enabled,
            max_workers=o.workers,
        )

        # 按硬切（in_trans[i].frames == 0）拆成连续段，段内有转场时用 xfade 合成段文件
        chains = [[0]]
        for i in range(1, len(shots)):
            if in_trans[i][1] > 0:
                chains[-1].append(i)
            else:
                chains.append([i])

        parts = _render_chains_multi_stage(
            chains,
            raw_parts,
            shots,
            in_trans,
            fr,
            tmp,
            max_workers=o.workers,
        )

        lst = os.path.join(tmp, 'list.txt')
        with open(lst, 'w', encoding='utf-8') as f:
            for p in parts:
                escaped = p.replace("'", "'\\''")
                f.write(f"file '{escaped}'\n")

        if music:
            aud_args = ['-ss', f'{off:.8f}', '-t', f'{dur:.8f}', '-i', music]
            map_args = ['-map', '0:v:0', '-map', '1:a:0', '-c:a', 'aac', '-b:a', '256k']
        else:
            aud_args = []
            map_args = ['-map', '0:v:0', '-an']

        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, *aud_args,
                        *map_args, '-c:v', 'libx264', '-crf', '14', '-pix_fmt', 'yuv420p', '-r', fr, stage_video], check=True)

        if color_grade_cfg:
            graded_video = os.path.join(tmp, 'graded_out.mp4')
            _apply_color_grade_stage(stage_video, graded_video, color_grade_cfg, ev, resolve, fr, tmp)
            stage_video = graded_video

        if overlays_cfg:
            overlaid_video = os.path.join(tmp, 'overlaid_out.mp4')
            _apply_overlays_stage(stage_video, overlaid_video, overlays_cfg, resolve, W, H, fr, fps, tmp)
            stage_video = overlaid_video

    # 同目录临时文件原子替换，避免半成品污染目标路径
    tmp_final_fd, tmp_final_name = tempfile.mkstemp(
        dir=str(out_path.parent),
        prefix=f'.{out_path.name}.',
        suffix='.tmp.mp4',
    )
    os.close(tmp_final_fd)
    try:
        shutil.copy2(stage_video, tmp_final_name)
        measured = probe(tmp_final_name, count=True)
        video = next(s for s in measured['streams'] if s['codec_type'] == 'video')
        audio_out = next((s for s in measured['streams'] if s['codec_type'] == 'audio'), None)
        got = int(video['nb_read_frames'])
        v_dur = float(video['duration'])
        if (
            got != ev['frames']
            or Fraction(video['avg_frame_rate']) != Fraction(fr)
            or Fraction(video['r_frame_rate']) != Fraction(fr)
            or abs(v_dur - dur) > 1 / fps
        ):
            raise ValueError(
                f'渲染后验收失败：声明 {ev["frames"]} 帧 @ {fr}，实际 {got} 帧 '
                f'(r={video["r_frame_rate"]}, avg={video["avg_frame_rate"]}, dur={v_dur:.4f}s)'
            )
        if music:
            a_dur = float(audio_out.get('duration', 'nan')) if audio_out is not None else float('nan')
            if (
                audio_out is None
                or not math.isfinite(a_dur)
                or abs(a_dur - dur) > 1 / fps
                or abs(a_dur - v_dur) > 1 / fps
            ):
                raise ValueError(f'渲染后验收失败：音视频时长须在 1 帧内一致（v={v_dur:.4f}s, a={a_dur:.4f}s）')
        os.replace(tmp_final_name, str(out_path))
    except Exception:
        if os.path.exists(tmp_final_name):
            os.unlink(tmp_final_name)
        raise

    if o.review_report or o.contact_sheet:
        try:
            from scripts.visual_review import generate_contact_sheet, generate_html_review_report
        except ImportError:
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
            from scripts.visual_review import generate_contact_sheet, generate_html_review_report
        if o.review_report:
            generate_html_review_report(ev, o.review_report, remake_video=str(out_path), plan_path_for_cli=o.events)
        if o.contact_sheet:
            generate_contact_sheet(ev, o.contact_sheet, remake_video=str(out_path))

    print(o.out, len(shots), '镜', got, '帧，核对通过')


if __name__ == '__main__':
    main()
