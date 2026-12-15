"""普通快切与基础转场型的本地渲染：只读 events.json 的 shots 和素材，不读参考片。
用法：python tools/revideo/remake.py <events.json> <out.mp4> [--music <音频>] [--offset 秒] [--transition <类型:帧数>]
每镜 shots[i].material 是素材路径（视频或图片），可选 material_in（素材里的起点秒，默认 0）、
可选 transition（如 "fade:6" 或 {"type": "fade", "frames": 6}，表示进入本镜的 xfade 转场；"cut" 强制硬切）。
镜头长度 = end - start 帧，照搬参考片，转场需要的重叠帧自动向后延长/克隆补齐，总帧数与切点绝不漂移。
音乐优先 --music（默认 offset 0），其次 music.song + song_offset，最后 events.ref 原声（默认 offset 0）；--offset 覆盖起点。
支持双模渲染：复刻模式严格核验音画对齐；原创模式支持 audio.mode="none" 无音轨直接渲染。"""
import argparse, atexit, json, math, os, re, shutil, subprocess, tempfile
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


def build_shot_vf(shot, width, height, fps_str, n_frames=None, d_next=0, is_img=False):
    """构建单镜头单次重采样 ffmpeg -vf 滤镜链，支持安全受控的变速/缩放/抖动/模糊/闪白渐黑视效。"""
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

    filters.append(f'fps={fps_str}')

    effects = shot.get('effects') or []
    if not isinstance(effects, list):
        raise ValueError('shot.effects 必须为列表')

    zoom_eff = next((e for e in effects if isinstance(e, dict) and e.get('type') == 'zoom'), None)
    shake_eff = next((e for e in effects if isinstance(e, dict) and e.get('type') == 'shake'), None)

    if shake_eff is not None:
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
            # 固定最大过采样尺度 + 逐帧裁切缩放，仅做单次重采样并避免 eval=frame 尺寸抖动
            max_z = max(z_start, z_end)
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
    return json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', *(['-count_frames'] if count else []),
        '-show_streams', '-show_format', '-of', 'json', str(path)]))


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
            from scripts.shot_contract import ShotContract, validate_contracts
        except ImportError:
            from shot_contract import ShotContract, validate_contracts
        contracts = [
            c if isinstance(c, ShotContract) else ShotContract.from_dict(c)
            for c in ev["contracts"]
        ]
        validate_contracts(contracts, fps=fps, shots=shots)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('events'); ap.add_argument('out')
    ap.add_argument('--music'); ap.add_argument('--offset', type=float)
    ap.add_argument('--keep-temp', action='store_true', help='保留 ffv1 中间文件（排查用）')
    ap.add_argument('--transition', help='全局默认转场，如 fade:6 或 wipeleft:4（shots[i].transition 可单独覆盖）')
    o = ap.parse_args()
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

    raw_parts = []
    for i, s in enumerate(shots):
        n = s['end'] - s['start']
        d_next = in_trans[i + 1][1] if i + 1 < len(shots) else 0
        want_n = n + d_next
        p = os.path.join(tmp, f"{s['id']:03d}.mkv")
        src = s['material']
        is_img = os.path.splitext(src)[1].lower() in ('.jpg', '.jpeg', '.png', '.webp')
        inp = ['-loop', '1', '-framerate', fr, '-i', src] if is_img else ['-ss', str(s.get('material_in', 0)), '-i', src]
        vf = build_shot_vf(s, W, H, fr, n_frames=n, d_next=d_next, is_img=is_img)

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
        raw_parts.append(p)

    # 按硬切（in_trans[i].frames == 0）拆成连续段，段内有转场时用 xfade 合成段文件
    chains = [[0]]
    for i in range(1, len(shots)):
        if in_trans[i][1] > 0:
            chains[-1].append(i)
        else:
            chains.append([i])

    parts = []
    for ci, ch in enumerate(chains):
        if len(ch) == 1:
            parts.append(raw_parts[ch[0]])
            continue
        cp = os.path.join(tmp, f'chain_{ci:03d}.mkv')
        inps = []
        for idx in ch:
            inps += ['-i', raw_parts[idx]]
        fc_str, cur = build_xfade_filter_complex(ch, shots, in_trans, fr)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', *inps, '-filter_complex', fc_str,
                        '-map', cur, '-an', '-c:v', 'ffv1', '-pix_fmt', 'yuv420p', cp], check=True)
        parts.append(cp)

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
                    *map_args, '-c:v', 'libx264', '-crf', '14', '-pix_fmt', 'yuv420p', '-r', fr, o.out], check=True)
    measured = probe(o.out, count=True)
    video = next(s for s in measured['streams'] if s['codec_type'] == 'video')
    audio_out = next((s for s in measured['streams'] if s['codec_type'] == 'audio'), None)
    got = int(video['nb_read_frames'])
    if got != ev['frames'] or Fraction(video['avg_frame_rate']) != Fraction(fr) or abs(float(video['duration']) - dur) > 1 / fps:
        raise ValueError(f'渲染后验收失败：声明 {ev["frames"]} 帧，实际 {got} 帧')
    if music:
        if audio_out is None or abs(float(audio_out.get('duration', 'nan')) - dur) > 1 / fps or not math.isfinite(float(audio_out.get('duration', 'nan'))):
            raise ValueError('渲染后验收失败：音视频时长须在 1 帧内一致')
    print(o.out, len(shots), '镜', got, '帧，核对通过')


if __name__ == '__main__':
    main()
