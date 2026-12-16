"""给 events.json 打分。不过时退出码 1。
  python tools/revideo/check.py score <events.json> <golden 键>   切点/事件召回（±1 帧，一对一）、多报切点、鼓点漏检（原片本来不卡鼓的事件只列出）
  python tools/revideo/check.py ssim <ref.mp4> <remake.mp4>       逐帧 SSIM，全部 ≥ 0.9 且帧数与参考片相同才过
  python tools/revideo/check.py side <ref.mp4> <remake.mp4> <out.mp4>   左右并排对比片（音轨用新片）
  python tools/revideo/check.py energy <events.json> <ref.mp4> <remake.mp4> <out.svg> [参考起始帧]   逐镜能量曲线，亮度或运动量和参考片逐镜相关 ≤ 0 算 FAIL，见 effects.py
  python tools/revideo/check.py identity <events.json> <ref.mp4> <out_dir> <golden 键>
      原样复刻：按标准答案的切点把参考片切成每镜素材（尾部冻结 3 帧，模拟素材比镜头长），
      再按 events.json 测出的镜头长度渲染、比逐帧 SSIM。测错的切点会让那几帧对不上，所以这条能验证检测；
      没有标准答案的新片做不了这条验证。
  python tools/revideo/check.py review <events.json>              参考复核记录完整性
  python tools/revideo/check.py strips ...                        参考/成片帧条，见 strips.py
  python tools/revideo/check.py anchors ...                       动作阶段帧差，见 anchors.py
  python tools/revideo/check.py scorecard <score.json> [--baseline]  盲审评分表，见 scorecard.py
  python tools/revideo/check.py loudness <ref.mp4> <out.mp4>      I/Peak/ΔI，不预设阈值"""
import argparse
import json
import os
import re
import subprocess
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DRUM_ENV = 0.15


def golden(key):
    return json.load(open(os.path.join(HERE, 'golden.json'), encoding='utf-8'))[key]


def match(found, gold, tol=1):
    """一对一配对：两边都按帧号排好，每个标准答案认领最早一个还没被用、且在 ±tol 内的检测（一维区间匹配，这样配数最多）。
    返回 (命中的标准答案, 没配上的检测)，重复的检测各算一个。"""
    fs = sorted(found)
    used = [False] * len(fs)
    hit = []
    for g in sorted(gold):
        j = next((k for k, f in enumerate(fs) if not used[k] and g - tol <= f <= g + tol), None)
        if j is not None:
            used[j] = True
            hit.append(g)
    return hit, [f for f, u in zip(fs, used) if not u]


assert match([99, 100, 101], [100]) == ([100], [100, 101])
assert match([99, 100], [100, 101]) == ([100, 101], [])
assert match([100, 100], [100]) == ([100], [100])


def score(ev_path, key):
    ev = json.load(open(ev_path, encoding='utf-8'))
    gold = golden(key)
    ok = True
    cuts = [e['f'] for e in ev['events'] if e['kind'] == 'cut']
    allf = [e['f'] for e in ev['events']]
    if 'cuts' in gold:
        hit, extra = match(cuts, gold['cuts'])
        r = len(hit) / len(gold['cuts'])
        print(f'切点召回 {len(hit)}/{len(gold["cuts"])} = {r:.0%}  多报 {extra}  漏 {sorted(set(gold["cuts"]) - set(hit))}')
        ok &= r >= 0.95 and len(extra) <= 1
    if 'events' in gold:
        hit, extra = match(allf, gold['events'])
        r = len(hit) / len(gold['events'])
        mainf = [e['f'] for e in ev['events'] if e.get('tier', 'main') == 'main']
        m_hit, m_extra = match(mainf, gold['events'])
        tier_msg = f'（主事件 {len(mainf)} 个：召回 {len(m_hit)}/{len(gold["events"])}，另报 {len(m_extra)} 个；次要/噪波 {len(allf) - len(mainf)} 个）' if len(mainf) != len(allf) else ''
        print(f'事件召回 {len(hit)}/{len(gold["events"])} = {r:.0%}  漏 {sorted(set(gold["events"]) - set(hit))}  '
              f'另报 {len(extra)} 个（这份标准答案只列了部分真事件，另报的要看图，不计入判定）{tier_msg}')
        ok &= r >= 0.95
    # 离最近鼓点 >2 帧的事件分两种：±1 帧内打击乐包络强（≥ DRUM_ENV）却没测到鼓点 = 鼓点漏检，算 FAIL；
    # 包络弱 = 原片那一帧本来没鼓（原片不卡鼓），照搬帧号即可，只列出来。
    # shortcut: DRUM_ENV=0.15 是看 tanyb 277 帧（0.06）和它两侧真鼓（0.25）定的，碰到误判再调
    # 连续运动段里的非切点事件不按单帧卡点，不查鼓点
    far = [e for e in ev['events'] if abs(e['drum_dt']) > 2
           and (e['kind'] == 'cut' or not any(a <= e['f'] <= b for a, b in ev.get('continuous', [])))]
    missed = [(e['f'], e['drum_dt'], e.get('drum_env', 0.0)) for e in far if e.get('drum_env', 0.0) >= DRUM_ENV]
    off = [(e['f'], e['drum_dt']) for e in far if e.get('drum_env', 0.0) < DRUM_ENV]
    n = len(ev['events'])
    print(f'离鼓点 ≤2 帧：{n - len(far)}/{n}')
    print(f'  原片这里没鼓（±1 帧包络 < {DRUM_ENV}，照搬即可）：{off}')
    print(f'  鼓点漏检（包络强却没测到鼓点）：{missed}')
    ok &= not missed
    print('PASS' if ok else 'FAIL')
    return ok


def _video_timing(path):
    """读取视频流帧数、CFR 帧率与时间基；缺失或损坏时抛出异常。"""
    try:
        from scripts.media_probe import probe_video_stream
    except ImportError:
        from media_probe import probe_video_stream
    stream = probe_video_stream(
        path,
        entries='stream=nb_read_frames,avg_frame_rate,r_frame_rate,time_base,duration',
        count_frames=True,
    )['streams'][0]
    dur = float(stream['duration']) if stream.get('duration') is not None else None
    return (int(stream['nb_read_frames']), Fraction(stream['avg_frame_rate']),
            Fraction(stream['r_frame_rate']), Fraction(stream['time_base']), dur)


def ssim_metrics(ref, new, min_ssim=0.9):
    """计算逐帧 SSIM 并返回结构化指标，不因损坏/缺失输入抛出未捕获异常。"""
    try:
        rt, nt = _video_timing(ref), _video_timing(new)
    except (subprocess.CalledProcessError, OSError, KeyError, IndexError, ValueError, ZeroDivisionError) as exc:
        return {
            'ok': False,
            'error': f'无法读取视频流：{exc}',
            'frames_ref': None,
            'frames_new': None,
            'fps_ref': None,
            'fps_new': None,
            'cfr_match': False,
            'compared_frames': 0,
            'median_ssim': None,
            'min_ssim': None,
            'worst_frame': None,
            'below_threshold_frames': [],
            'threshold': float(min_ssim),
        }
    want = rt[0]
    cfr_ok = (want > 0 and rt[:3] == nt[:3] and rt[1] == rt[2] and rt[3] > 0 and nt[3] > 0)
    if not cfr_ok:
        return {
            'ok': False,
            'error': f'帧数/帧率不一致或非 CFR：参考 {rt[:4]}，复刻 {nt[:4]}',
            'frames_ref': rt[0],
            'frames_new': nt[0],
            'fps_ref': float(rt[1]),
            'fps_new': float(nt[1]),
            'cfr_match': False,
            'compared_frames': 0,
            'median_ssim': None,
            'min_ssim': None,
            'worst_frame': None,
            'below_threshold_frames': [],
            'threshold': float(min_ssim),
        }
    # 容器 time_base 可不同；按已核对的 CFR 帧号重建共同时间轴，禁止末帧重复。
    filters = (f'[0:v]settb=AVTB,setpts=N/({rt[1]})/TB[a];'
               f'[1:v]settb=AVTB,setpts=N/({rt[1]})/TB[b];'
               '[a][b]ssim=stats_file=-:shortest=1:repeatlast=0')
    p = subprocess.run(['ffmpeg', '-v', 'info', '-i', new, '-i', ref, '-lavfi', filters, '-f', 'null', '-'],
                       capture_output=True, text=True, errors='ignore')
    v = np.array([float(x) for x in re.findall(r'All:([0-9.]+)', p.stdout)])
    if p.returncode or len(v) != want:
        return {
            'ok': False,
            'error': f'ffmpeg 退出码 {p.returncode}，比了 {len(v)} 帧，参考片 {want} 帧',
            'frames_ref': rt[0],
            'frames_new': nt[0],
            'fps_ref': float(rt[1]),
            'fps_new': float(nt[1]),
            'cfr_match': True,
            'compared_frames': int(len(v)),
            'median_ssim': None,
            'min_ssim': None,
            'worst_frame': None,
            'below_threshold_frames': [],
            'threshold': float(min_ssim),
        }
    bad = np.nonzero(v < float(min_ssim))[0].tolist()
    return {
        'ok': not bad,
        'error': None,
        'frames_ref': rt[0],
        'frames_new': nt[0],
        'fps_ref': float(rt[1]),
        'fps_new': float(nt[1]),
        'cfr_match': True,
        'compared_frames': int(len(v)),
        'median_ssim': round(float(np.median(v)), 4),
        'min_ssim': round(float(v.min()), 4),
        'worst_frame': int(v.argmin()),
        'below_threshold_frames': bad,
        'threshold': float(min_ssim),
    }


def ssim(ref, new):
    m = ssim_metrics(ref, new, min_ssim=0.9)
    if m['error']:
        print(f"FAIL {m['error']}")
        return False
    print(f"{m['compared_frames']} 帧  SSIM 中位 {m['median_ssim']:.4f}  最低 {m['min_ssim']:.4f}"
          f"（第 {m['worst_frame']} 帧）  低于 0.9：{m['below_threshold_frames'][:40]}")
    print('PASS' if m['ok'] else 'FAIL')
    return m['ok']


def side(ref, new, out):
    win_font = os.path.join(os.environ.get('WINDIR', 'C:/Windows'), 'Fonts', 'arial.ttf')
    ff = f"fontfile='{win_font.replace(':', chr(92) + ':')}':" if os.path.exists(win_font) else ''
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', ref, '-i', new, '-filter_complex',
                    f'[0:v]scale=-2:720,drawtext={ff}text=REF %{{n}}:x=10:y=10:fontsize=28:fontcolor=yellow:box=1:boxcolor=black[a];'
                    f'[1:v]scale=-2:720,drawtext={ff}text=NEW %{{n}}:x=10:y=10:fontsize=28:fontcolor=yellow:box=1:boxcolor=black[b];'
                    '[a][b]hstack[v]', '-map', '[v]', '-map', '1:a?', '-c:v', 'libx264', '-crf', '20', '-c:a', 'aac', '-shortest', out],
                   check=True)
    print(out)


def negative(*args):
    """negative --control-json '[验证器, 正常输入]' --fail-marker 标记 [--expect-code 1] -- 验证器 缺陷输入。
    正向控制须成功，负向须同时匹配失败码和明确标记；裸非零退出不再作为证据。"""
    ap = argparse.ArgumentParser(description=negative.__doc__)
    ap.add_argument('--control-json', required=True)
    ap.add_argument('--fail-marker', required=True)
    ap.add_argument('--expect-code', type=int, default=1)
    ap.add_argument('command', nargs=argparse.REMAINDER)
    o = ap.parse_args(args)
    control = json.loads(o.control_json)
    cmd = o.command[1:] if o.command[:1] == ['--'] else o.command
    if (not isinstance(control, list) or not control or not all(isinstance(x, str) for x in control)
            or not cmd or o.expect_code in (0, 2) or o.expect_code < 0 or not o.fail_marker.strip()):
        ap.error('需要正向命令、负向命令、明确失败标记及非 0/2 的验收失败码')
    try:
        positive = subprocess.run(control, capture_output=True, text=True, errors='replace')
        p = subprocess.run(cmd, capture_output=True, text=True, errors='replace') if positive.returncode == 0 else None
    except OSError as exc:
        print(f'FAIL 验证器无法启动：{exc}')
        return False
    if p is None or p.returncode != o.expect_code or o.fail_marker not in p.stdout:
        print(f'FAIL 负向证据无效：正向退出 {positive.returncode}，负向退出 {p.returncode if p else "未执行"}')
        return False
    print(f'PASS 负向门禁：正向控制通过，负向匹配退出码 {p.returncode} 和标记 {o.fail_marker!r}')
    return True


def luma_drift(film_path, raw_path, film_t, raw_t, max_mae=3.0, crop=None):
    """通用黑位色阶漂移检测：在指定时刻抽检成片与原素材基准帧的最小 MAE 误差，超标算 FAIL。"""
    max_mae = float(max_mae)
    def extract_film(path, t):
        p = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(t), '-t', '0.04', '-i', path,
                            '-vf', 'scale=480:270,fps=30', '-frames:v', '1', '-pix_fmt', 'gray', '-f', 'rawvideo', '-'],
                           capture_output=True, check=True)
        return np.frombuffer(p.stdout, np.uint8).reshape(270, 480).astype(np.float32)

    def extract_raw_bank(path, t):
        vf = f"{crop}," if crop else ""
        vf += "scale=480:270,fps=60"
        # 抽取 0.1 秒窗口 (约 6 帧) 消除 60fps-30fps 对齐相位误差
        p = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(t), '-t', '0.1', '-i', path,
                            '-vf', vf, '-pix_fmt', 'gray', '-f', 'rawvideo', '-'],
                           capture_output=True, check=True)
        return np.frombuffer(p.stdout, np.uint8).reshape(-1, 270, 480).astype(np.float32)

    im_film = extract_film(film_path, film_t)
    bank_raw = extract_raw_bank(raw_path, raw_t)
    errors = np.abs(bank_raw - im_film).mean(axis=(1, 2))
    best_idx = int(np.argmin(errors))
    mae = float(errors[best_idx])
    ok = mae <= max_mae
    print(f"{'PASS' if ok else 'FAIL'} [色阶漂移] MAE={mae:.2f} (offset={best_idx}/60s, 门限 <= {max_mae})")
    return ok


def identity(ev_path, ref, out_dir, key):
    os.makedirs(out_dir, exist_ok=True)
    ev = json.load(open(ev_path, encoding='utf-8'))
    truth = [0] + golden(key)['cuts'] + [ev['frames']]
    if len(truth) - 1 != len(ev['shots']):
        print(f"FAIL 测出 {len(ev['shots'])} 镜，标准答案 {len(truth) - 1} 镜")
        return False
    for s, a, b in zip(ev['shots'], truth, truth[1:]):
        p = os.path.join(out_dir, f"{s['id']:03d}.mkv")
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', ref, '-vf',
                        f"select='between(n,{a},{b - 1})',setpts=N/FRAME_RATE/TB,tpad=stop_mode=clone:stop=3",
                        '-an', '-c:v', 'ffv1', p], check=True)
        s['material'], s['material_in'] = p, 0
    idj, out = os.path.join(out_dir, 'events.identity.json'), os.path.join(out_dir, 'identity.mp4')
    json.dump(ev, open(idj, 'w', encoding='utf-8'), ensure_ascii=False)
    subprocess.run([sys.executable, os.path.join(HERE, 'remake.py'), idj, out, '--music', ref], check=True)
    return ssim(ref, out)


def _loudness(path):
    r = subprocess.run(['ffmpeg', '-nostats', '-hide_banner', '-i', path, '-af', 'ebur128=peak=true',
                        '-f', 'null', '-'], capture_output=True, text=True, encoding='utf-8', errors='replace')
    tail = r.stderr[r.stderr.rfind('Summary:'):] if r.returncode == 0 else ''
    i, p = re.search(r'I:\s*(-?[\d.]+) LUFS', tail), re.search(r'Peak:\s*(-?[\d.]+) dBFS', tail)
    return (float(i.group(1)), float(p.group(1))) if i and p else None


def loudness_metrics(ref, out):
    """测量参考与成片响度并返回结构化结果。"""
    a, b = _loudness(ref), _loudness(out)
    if a is None or b is None:
        return {
            'ok': False,
            'error': '无法测量（缺音轨或 ffmpeg 失败）',
            'ref_lufs': None,
            'ref_peak_dbfs': None,
            'out_lufs': None,
            'out_peak_dbfs': None,
            'delta_lufs': None,
            'audio_streams': 0,
            'over_peak_warning': False,
        }
    streams = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a', '-show_entries', 'stream=index',
                              '-of', 'csv=p=0', out], capture_output=True, text=True).stdout.split()
    return {
        'ok': True,
        'error': None,
        'ref_lufs': round(a[0], 2),
        'ref_peak_dbfs': round(a[1], 2),
        'out_lufs': round(b[0], 2),
        'out_peak_dbfs': round(b[1], 2),
        'delta_lufs': round(b[0] - a[0], 2),
        'audio_streams': len(streams),
        'over_peak_warning': a[1] > 0,
    }


def loudness(ref, out):
    """只报数字；成片没有独立原声轨时不下 6–12 dB 判定。"""
    m = loudness_metrics(ref, out)
    if not m['ok']:
        print(f"FAIL_LOUDNESS {m['error']}")
        return False
    print(f"参考 I={m['ref_lufs']:.1f} LUFS  Peak={m['ref_peak_dbfs']:.1f} dBFS")
    print(f"成片 I={m['out_lufs']:.1f} LUFS  Peak={m['out_peak_dbfs']:.1f} dBFS  ΔI={m['delta_lufs']:+.1f} LU")
    if m['audio_streams'] < 2:
        print('INFO 成片只有 1 条音轨，无法分离原声与音乐；只报数字')
    if m['over_peak_warning']:
        print(f"WARN_LOUDNESS 参考片峰值 {m['ref_peak_dbfs']:+.1f} dBFS 超过 0 dBFS，需换音源或限幅")
    print('PASS_LOUDNESS 已测量')
    return True


def invariants(video_path, expected_frames=None, expected_fps=None, max_av_drift_ms=40.0):
    """核验成片精确 CFR、帧数、音视频时长漂移与包 DTS 单调性（non_monotonic_dts == 0）。"""
    if not os.path.isfile(video_path):
        return {
            'ok': False,
            'error': f'视频文件不存在：{video_path}',
            'is_cfr': False,
            'frames': 0,
            'fps': 0.0,
            'r_frame_rate': None,
            'avg_frame_rate': None,
            'video_duration': None,
            'audio_duration': None,
            'av_drift_ms': None,
            'non_monotonic_dts': 0,
            'errors': ['file_not_found'],
        }
    try:
        st_doc = json.loads(subprocess.check_output([
            'ffprobe', '-v', 'error', '-count_frames',
            '-show_streams', '-show_format', '-of', 'json', str(video_path),
        ], stderr=subprocess.PIPE))
    except (subprocess.CalledProcessError, OSError, ValueError) as exc:
        return {
            'ok': False,
            'error': f'ffprobe 读取失败：{exc}',
            'is_cfr': False,
            'frames': 0,
            'fps': 0.0,
            'r_frame_rate': None,
            'avg_frame_rate': None,
            'video_duration': None,
            'audio_duration': None,
            'av_drift_ms': None,
            'non_monotonic_dts': 0,
            'errors': ['ffprobe_failed'],
        }

    streams = st_doc.get('streams') or []
    v_st = next((s for s in streams if s.get('codec_type') == 'video'), None)
    a_st = next((s for s in streams if s.get('codec_type') == 'audio'), None)
    if v_st is None:
        return {
            'ok': False,
            'error': '缺少视频流',
            'is_cfr': False,
            'frames': 0,
            'fps': 0.0,
            'r_frame_rate': None,
            'avg_frame_rate': None,
            'video_duration': None,
            'audio_duration': None,
            'av_drift_ms': None,
            'non_monotonic_dts': 0,
            'errors': ['no_video_stream'],
        }

    errors = []
    nb_frames = int(v_st.get('nb_read_frames') or v_st.get('nb_frames') or 0)
    r_str = str(v_st.get('r_frame_rate') or '0/1')
    a_str = str(v_st.get('avg_frame_rate') or '0/1')
    r_fr = Fraction(r_str)
    a_fr = Fraction(a_str)
    is_cfr = (r_fr == a_fr and r_fr > 0)
    if not is_cfr:
        errors.append(f'non_cfr:{r_str}!={a_str}')

    if expected_frames is not None and nb_frames != int(expected_frames):
        errors.append(f'frame_count:{nb_frames}!={int(expected_frames)}')

    if expected_fps is not None:
        if isinstance(expected_fps, str) and '/' in expected_fps:
            fps_ok = (a_fr == Fraction(expected_fps))
        else:
            fps_ok = abs(float(a_fr) - float(expected_fps)) <= 1e-3
        if not fps_ok:
            errors.append(f'fps_mismatch:{float(a_fr):.4f}!={expected_fps}')

    fmt_dur = (st_doc.get('format') or {}).get('duration')
    v_dur = float(v_st['duration']) if v_st.get('duration') is not None else (
        float(fmt_dur) if fmt_dur is not None else None
    )
    a_dur = float(a_st['duration']) if (a_st is not None and a_st.get('duration') is not None) else None

    av_drift_ms = None
    if v_dur is not None and a_dur is not None:
        av_drift_ms = round(abs(a_dur - v_dur) * 1000.0, 3)
        if av_drift_ms > float(max_av_drift_ms):
            errors.append(f'av_drift:{av_drift_ms:.3f}ms>{float(max_av_drift_ms):.3f}ms')

    pkt_raw = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'packet=dts', '-of', 'csv=p=0', str(video_path),
    ], text=True, stderr=subprocess.PIPE)
    dts_vals = []
    for line in pkt_raw.splitlines():
        tok = line.strip().split(',')[0].strip()
        if tok and tok != 'N/A':
            try:
                dts_vals.append(int(tok))
            except ValueError:
                pass
    non_monotonic_dts = sum(1 for i in range(1, len(dts_vals)) if dts_vals[i] <= dts_vals[i - 1])
    if non_monotonic_dts > 0:
        errors.append(f'non_monotonic_dts:{non_monotonic_dts}')

    return {
        'ok': len(errors) == 0,
        'error': '; '.join(errors) if errors else None,
        'is_cfr': is_cfr,
        'frames': nb_frames,
        'fps': round(float(a_fr), 6) if a_fr > 0 else 0.0,
        'r_frame_rate': r_str,
        'avg_frame_rate': a_str,
        'video_duration': round(v_dur, 6) if v_dur is not None else None,
        'audio_duration': round(a_dur, 6) if a_dur is not None else None,
        'av_drift_ms': av_drift_ms,
        'non_monotonic_dts': non_monotonic_dts,
        'errors': errors,
    }


def invariants_cli(*args):
    ap = argparse.ArgumentParser(description='核验视频的 CFR、帧数、A/V 漂移与 DTS 单调性')
    ap.add_argument('video')
    ap.add_argument('--expected-frames', type=int, default=None)
    ap.add_argument('--expected-fps', default=None)
    ap.add_argument('--max-av-drift-ms', type=float, default=40.0)
    ap.add_argument('--json', action='store_true', dest='as_json')
    o = ap.parse_args(args)
    report = invariants(
        o.video,
        expected_frames=o.expected_frames,
        expected_fps=o.expected_fps,
        max_av_drift_ms=o.max_av_drift_ms,
    )
    if o.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        status = 'PASS_INVARIANTS' if report['ok'] else 'FAIL_INVARIANTS'
        print(f"{status} frames={report['frames']} fps={report['avg_frame_rate']} "
              f"cfr={report['is_cfr']} av_drift_ms={report['av_drift_ms']} "
              f"non_monotonic_dts={report['non_monotonic_dts']}")
    return report['ok']


def ciede2000(lab1, lab2):
    """计算两组 CIE L*a*b* 颜色之间的精确 CIEDE2000 色差（Sharma, Wu & Dalal 2005）。"""
    import math
    L1, a1, b1 = float(lab1[0]), float(lab1[1]), float(lab1[2])
    L2, a2, b2 = float(lab2[0]), float(lab2[1]), float(lab2[2])

    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - math.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1_p = (1.0 + G) * a1
    a2_p = (1.0 + G) * a2
    C1_p = math.hypot(a1_p, b1)
    C2_p = math.hypot(a2_p, b2)

    def _hue_deg(b_val, a_p_val):
        if abs(b_val) < 1e-12 and abs(a_p_val) < 1e-12:
            return 0.0
        deg = math.degrees(math.atan2(b_val, a_p_val))
        return deg + 360.0 if deg < 0.0 else deg

    h1_p = _hue_deg(b1, a1_p)
    h2_p = _hue_deg(b2, a2_p)

    dL_p = L2 - L1
    dC_p = C2_p - C1_p

    if C1_p * C2_p < 1e-12:
        dh_p = 0.0
    else:
        diff_h = h2_p - h1_p
        if abs(diff_h) <= 180.0:
            dh_p = diff_h
        elif diff_h > 180.0:
            dh_p = diff_h - 360.0
        else:
            dh_p = diff_h + 360.0

    dH_p = 2.0 * math.sqrt(max(0.0, C1_p * C2_p)) * math.sin(math.radians(dh_p * 0.5))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1_p + C2_p)

    if C1_p * C2_p < 1e-12:
        h_bar_p = h1_p + h2_p
    else:
        if abs(h1_p - h2_p) <= 180.0:
            h_bar_p = 0.5 * (h1_p + h2_p)
        elif (h1_p + h2_p) < 360.0:
            h_bar_p = 0.5 * (h1_p + h2_p + 360.0)
        else:
            h_bar_p = 0.5 * (h1_p + h2_p - 360.0)

    T = (
        1.0
        - 0.17 * math.cos(math.radians(h_bar_p - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * h_bar_p))
        + 0.32 * math.cos(math.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * h_bar_p - 63.0))
    )

    d_theta = 30.0 * math.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p ** 7
    R_C = 2.0 * math.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7))
    L_term = (L_bar_p - 50.0) ** 2
    S_L = 1.0 + (0.015 * L_term) / math.sqrt(20.0 + L_term)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -math.sin(math.radians(2.0 * d_theta)) * R_C

    t_L = dL_p / S_L
    t_C = dC_p / S_C
    t_H = dH_p / S_H
    return float(math.sqrt(max(0.0, t_L * t_L + t_C * t_C + t_H * t_H + R_T * t_C * t_H)))


def color_delta(ref_path, remake_path, source_path=None, max_delta_e=15.0, sample_frames=16):
    """计算参考与成片之间的精确 CIEDE2000 色差（可选相对源素材的收敛率）。"""
    try:
        from scripts.color_grade import extract_color_profile
    except ImportError:
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        from color_grade import extract_color_profile

    try:
        ref_prof = extract_color_profile(ref_path, sample_frames=sample_frames)
        rem_prof = extract_color_profile(remake_path, sample_frames=sample_frames)
    except Exception as exc:
        return {
            'ok': False,
            'error': str(exc),
            'delta_e': None,
            'max_delta_e': float(max_delta_e),
            'ref_lab': None,
            'remake_lab': None,
            'source_delta_e': None,
            'convergence_ratio': None,
        }

    ref_lab = (ref_prof.l_mean, ref_prof.a_mean, ref_prof.b_mean)
    rem_lab = (rem_prof.l_mean, rem_prof.a_mean, rem_prof.b_mean)
    de = round(ciede2000(ref_lab, rem_lab), 4)

    src_de = None
    conv_ratio = None
    if source_path is not None:
        try:
            src_prof = extract_color_profile(source_path, sample_frames=sample_frames)
            src_lab = (src_prof.l_mean, src_prof.a_mean, src_prof.b_mean)
            src_de = round(ciede2000(ref_lab, src_lab), 4)
            conv_ratio = round((src_de - de) / src_de, 4) if src_de > 1e-6 else 0.0
        except Exception as exc:
            return {
                'ok': False,
                'error': f'源素材色彩分析失败：{exc}',
                'delta_e': de,
                'max_delta_e': float(max_delta_e),
                'ref_lab': [round(x, 3) for x in ref_lab],
                'remake_lab': [round(x, 3) for x in rem_lab],
                'source_delta_e': None,
                'convergence_ratio': None,
            }

    return {
        'ok': de <= float(max_delta_e),
        'error': None,
        'delta_e': de,
        'max_delta_e': float(max_delta_e),
        'ref_lab': [round(x, 3) for x in ref_lab],
        'remake_lab': [round(x, 3) for x in rem_lab],
        'source_delta_e': src_de,
        'convergence_ratio': conv_ratio,
    }


def color_delta_cli(*args):
    ap = argparse.ArgumentParser(description='计算参考与成片的 CIEDE2000 色差与调色收敛率')
    ap.add_argument('ref')
    ap.add_argument('remake')
    ap.add_argument('--source', default=None)
    ap.add_argument('--max-delta-e', type=float, default=15.0)
    ap.add_argument('--sample-frames', type=int, default=16)
    ap.add_argument('--json', action='store_true', dest='as_json')
    o = ap.parse_args(args)
    report = color_delta(
        o.ref,
        o.remake,
        source_path=o.source,
        max_delta_e=o.max_delta_e,
        sample_frames=o.sample_frames,
    )
    if o.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        status = 'PASS_COLOR_DELTA' if report['ok'] else 'FAIL_COLOR_DELTA'
        extra = f" source_delta_e={report['source_delta_e']} convergence={report['convergence_ratio']}" if report['source_delta_e'] is not None else ''
        print(f"{status} delta_e={report['delta_e']} (max <= {report['max_delta_e']}){extra}")
    return report['ok']


def summary(ref, new, events_path=None, min_ssim=0.9, require_ssim=False):
    """汇总参考复刻的关键可机读指标：帧数/帧率对齐、SSIM、响度、事件镜头覆盖、不变量与 CIEDE2000 色差。"""
    ssim_res = ssim_metrics(ref, new, min_ssim=min_ssim)
    loud_res = loudness_metrics(ref, new)
    shot_info = None
    if events_path:
        try:
            with open(events_path, encoding='utf-8') as f:
                ev = json.load(f)
            shots = ev.get('shots') or []
            cuts = [s['start'] for s in shots[1:] if isinstance(s, dict) and 'start' in s]
            shot_info = {
                'events_frames': ev.get('frames'),
                'shot_count': len(shots),
                'cut_frames': cuts,
                'frames_match_events': ssim_res['frames_new'] == ev.get('frames'),
            }
        except (OSError, ValueError, TypeError) as exc:
            shot_info = {'error': str(exc), 'frames_match_events': False}
    timing_ok = bool(ssim_res['cfr_match'] and ssim_res['frames_ref'] == ssim_res['frames_new'])
    events_ok = True if shot_info is None else bool(shot_info.get('frames_match_events'))
    ok = timing_ok and loud_res['ok'] and events_ok and (ssim_res['ok'] if require_ssim else True)

    inv_res = None
    try:
        inv_res = invariants(new)
    except Exception:
        inv_res = None

    ciede_res = None
    try:
        if os.path.isfile(ref) and os.path.isfile(new):
            ciede_res = color_delta(ref, new)
    except Exception:
        ciede_res = None

    return {
        'ok': ok,
        'timing_ok': timing_ok,
        'ssim': ssim_res,
        'loudness': loud_res,
        'events': shot_info,
        'invariants': inv_res,
        'ciede2000': ciede_res,
    }


def summary_cli(*args):
    ap = argparse.ArgumentParser(description='输出参考复刻的结构化质量汇总')
    ap.add_argument('ref')
    ap.add_argument('new')
    ap.add_argument('--events')
    ap.add_argument('--min-ssim', type=float, default=0.9)
    ap.add_argument('--require-ssim', action='store_true')
    ap.add_argument('--json', action='store_true', dest='as_json')
    o = ap.parse_args(args)
    report = summary(o.ref, o.new, events_path=o.events, min_ssim=o.min_ssim, require_ssim=o.require_ssim)
    if o.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        status = 'PASS_SUMMARY' if report['ok'] else 'FAIL_SUMMARY'
        print(f"{status} frames={report['ssim']['frames_new']}/{report['ssim']['frames_ref']} "
              f"median_ssim={report['ssim']['median_ssim']} delta_lufs={report['loudness']['delta_lufs']}")
    return report['ok']


if __name__ == '__main__':
    cmd, *a = sys.argv[1:]
    if cmd == 'review':
        from reference_review import check
        sys.exit(0 if check(*a) else 1)
    if cmd == 'summary':
        sys.exit(0 if summary_cli(*a) else 1)
    if cmd == 'invariants':
        sys.exit(0 if invariants_cli(*a) else 1)
    if cmd == 'color_delta':
        sys.exit(0 if color_delta_cli(*a) else 1)
    if cmd in ('compare', 'energy'):  # 逐帧画像对比、逐镜能量曲线，见 effects.py
        sys.exit(subprocess.call([sys.executable, os.path.join(HERE, 'effects.py'), cmd, *a]))
    if cmd == 'strips':
        sys.exit(subprocess.call([sys.executable, os.path.join(HERE, 'strips.py'), *a]))
    if cmd in ('anchors', 'scorecard'):
        sys.exit(subprocess.call([sys.executable, os.path.join(HERE, f'{cmd}.py'), *a]))
    fn = {'score': score, 'ssim': ssim, 'side': side, 'identity': identity,
          'negative': negative, 'luma_drift': luma_drift, 'loudness': loudness}[cmd]
    sys.exit(0 if fn(*a) is not False else 1)
