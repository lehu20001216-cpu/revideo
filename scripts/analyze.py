"""逐帧拆参考片，写统一事件表 events.json（格式见 ~/.claude/skills/revideo/SKILL.md）。
用法：python tools/revideo/analyze.py <ref.mp4> <out_dir> [--rea <breakdown.json>] [--song <整首歌>]
  --rea   rea-video decompose 的 breakdown.json，切点以它为准，PySceneDetect 只做对照
  --song  原声出自的整首歌，算出参考片音轨在歌里的起点（song_offset）
事件帧只报告离鼓点多远，绝不吸附到拍点上：原片画面常比鼓点早 1 帧，这本身要照搬。"""
import argparse, json, os, subprocess, wave

import cv2
import numpy as np

try:
    import librosa
except ImportError:
    librosa = None

try:
    from scipy.signal import find_peaks as _scipy_find_peaks
except ImportError:
    _scipy_find_peaks = None

try:
    from reference_review import attach, has_review
except ImportError:
    from scripts.reference_review import attach, has_review

try:
    from smart_inspect import generate_rhythm_inspector
except ImportError:
    try:
        from scripts.smart_inspect import generate_rhythm_inspector
    except ImportError:
        generate_rhythm_inspector = None

from fractions import Fraction
import shutil
import tempfile

SW = 192          # 测量用的缩小宽度
DIFF_T = 18       # 像素亮度变化超过这个值算「变了」（0–255）

_STANDARD_CFR_RATES = (24, 25, 30, 50, 60)


def _probe_video_stream(v):
    out = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                   'stream=width,height,r_frame_rate,avg_frame_rate,nb_frames', '-of', 'json', v])
    return json.loads(out)['streams'][0]


def _has_audio_stream(v):
    try:
        out = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'a:0',
                                       '-show_entries', 'stream=codec_type', '-of', 'csv=p=0', v],
                                      stderr=subprocess.DEVNULL)
        return bool(out.strip())
    except (subprocess.CalledProcessError, OSError):
        return False


def _choose_target_cfr(r_frame_rate, avg_frame_rate, target_fps=None):
    """Select an exact CFR frame rate string for VFR normalization."""
    if target_fps is not None:
        if isinstance(target_fps, str):
            raw = target_fps.strip()
            if '/' in raw:
                fr = Fraction(raw)
                if fr <= 0:
                    raise ValueError(f'非法 target_fps: {target_fps!r}')
                return f'{fr.numerator}/{fr.denominator}'
            val = float(raw)
        else:
            val = float(target_fps)
        if not np.isfinite(val) or val <= 0:
            raise ValueError(f'非法 target_fps: {target_fps!r}')
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f'{val:.6f}'.rstrip('0').rstrip('.')

    def _safe_frac(expr):
        try:
            if not expr or expr == '0/0':
                return None
            fr = Fraction(str(expr))
            return fr if fr > 0 else None
        except (ValueError, ZeroDivisionError):
            return None

    r_fr = _safe_frac(r_frame_rate)
    a_fr = _safe_frac(avg_frame_rate)

    if r_fr is not None and 1.0 <= float(r_fr) <= 120.0:
        if a_fr is None or (0.5 <= float(r_fr) / float(a_fr) <= 2.0):
            return f'{r_fr.numerator}/{r_fr.denominator}' if r_fr.denominator != 1 else str(r_fr.numerator)

    if a_fr is not None:
        af = float(a_fr)
        nearest = min(_STANDARD_CFR_RATES, key=lambda std: abs(std - af))
        if abs(nearest - af) / float(nearest) <= 0.15:
            return str(nearest)
        return str(max(1, int(round(af))))

    return '30'


def normalize_vfr_to_cfr(src, out_path, target_fps=None):
    """检测输入是否为 VFR；若为 VFR（或显式指定 target_fps）则转码为精确 CFR 与采样对齐音轨。

    返回规范化后的文件路径（字符串）。若源已为精确 CFR 且未指定 target_fps，则直接复制到 out_path（或原路返回）。
    """
    src_str = os.path.abspath(str(src))
    out_str = os.path.abspath(str(out_path))
    s = _probe_video_stream(src_str)
    is_vfr = s.get('r_frame_rate') != s.get('avg_frame_rate')
    if not is_vfr and target_fps is None:
        if src_str != out_str:
            os.makedirs(os.path.dirname(out_str) or '.', exist_ok=True)
            shutil.copy2(src_str, out_str)
        return out_str

    fps_str = _choose_target_cfr(s.get('r_frame_rate'), s.get('avg_frame_rate'), target_fps=target_fps)
    timescale = max(1000, int(round(float(Fraction(fps_str)) * 1000)))
    out_dir = os.path.dirname(out_str) or '.'
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out_dir, prefix='.norm_cfr_', suffix='.mp4')
    os.close(fd)
    tmp_aligned = None
    try:
        has_audio = _has_audio_stream(src_str)
        cmd = [
            'ffmpeg', '-v', 'error', '-y',
            '-i', src_str,
            '-map', '0:v:0',
            '-vf', f'fps={fps_str},setpts=PTS-STARTPTS',
            '-fps_mode', 'cfr', '-r', fps_str,
            '-video_track_timescale', str(timescale),
            '-c:v', 'libx264', '-crf', '14', '-pix_fmt', 'yuv420p',
        ]
        if has_audio:
            cmd.extend([
                '-map', '0:a:0',
                '-af', 'aresample=async=1:first_pts=0,apad',
                '-c:a', 'aac', '-b:a', '192k',
                '-shortest',
            ])
        else:
            cmd.append('-an')
        cmd.append(tmp_name)
        subprocess.run(cmd, check=True)
        # 核验输出确实为精确 CFR 且音视频时长对齐（<= 25ms）
        probe_doc = json.loads(subprocess.check_output([
            'ffprobe', '-v', 'error', '-show_streams', '-of', 'json', tmp_name,
        ]))
        streams = probe_doc.get('streams') or []
        out_s = next((st for st in streams if st.get('codec_type') == 'video'), None)
        if out_s is None or out_s.get('r_frame_rate') != out_s.get('avg_frame_rate'):
            raise RuntimeError(
                f"VFR 规范化后仍非 CFR: {out_s.get('r_frame_rate') if out_s else None} vs "
                f"{out_s.get('avg_frame_rate') if out_s else None}"
            )
        if has_audio:
            out_a = next((st for st in streams if st.get('codec_type') == 'audio'), None)
            v_dur = float(out_s['duration']) if out_s.get('duration') is not None else None
            a_dur = float(out_a['duration']) if (out_a and out_a.get('duration') is not None) else None
            if v_dur is not None and (a_dur is None or abs(a_dur - v_dur) * 1000.0 > 25.0):
                fd2, tmp_aligned = tempfile.mkstemp(dir=out_dir, prefix='.norm_cfr_av_', suffix='.mp4')
                os.close(fd2)
                subprocess.run([
                    'ffmpeg', '-v', 'error', '-y',
                    '-i', tmp_name,
                    '-i', src_str,
                    '-map', '0:v:0', '-c:v', 'copy',
                    '-video_track_timescale', str(timescale),
                    '-map', '1:a:0',
                    '-af', f'aresample=async=1:first_pts=0,apad,atrim=0:{v_dur:.6f},asetpts=PTS-STARTPTS',
                    '-c:a', 'aac', '-b:a', '192k',
                    tmp_aligned,
                ], check=True)
                os.replace(tmp_aligned, tmp_name)
                tmp_aligned = None
                out_s2 = _probe_video_stream(tmp_name)
                if out_s2.get('r_frame_rate') != out_s2.get('avg_frame_rate'):
                    raise RuntimeError(
                        f"VFR 音频对齐重封装后非 CFR: {out_s2.get('r_frame_rate')} vs {out_s2.get('avg_frame_rate')}"
                    )
        os.replace(tmp_name, out_str)
        return out_str
    except Exception:
        if tmp_aligned and os.path.exists(tmp_aligned):
            os.unlink(tmp_aligned)
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def probe(v):
    s = _probe_video_stream(v)
    if s['r_frame_rate'] != s['avg_frame_rate']:
        raise SystemExit(f"可变帧率 {s['r_frame_rate']} vs {s['avg_frame_rate']}：先 ffmpeg -fps_mode cfr 转恒定帧率再拆")
    a, b = map(int, s['r_frame_rate'].split('/'))
    return s['width'], s['height'], a / b, s['r_frame_rate']


def gray_frames(v, w, h):
    sh = round(h * SW / w / 2) * 2
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', v, '-vf', f'scale={SW}:{sh}', '-fps_mode', 'passthrough',
                          '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, sh, SW).astype(np.int16)


def change_signal(g):
    """每帧相对上一帧：变化面积占比、变化区外接框（缩小坐标）。"""
    area, boxes, peak = np.zeros(len(g)), [None] * len(g), np.zeros(len(g))
    for i in range(1, len(g)):
        d = np.abs(g[i] - g[i - 1])
        peak[i] = d.max()
        m = (d > DIFF_T).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        area[i] = m.mean()
        if m.any():
            boxes[i] = cv2.boundingRect(m)
    return area, boxes, peak


def _find_peaks(x, height=None, distance=1):
    """使用 scipy.signal.find_peaks；未安装 scipy 时使用纯 NumPy 局部峰值回退。"""
    if _scipy_find_peaks is not None:
        return _scipy_find_peaks(x, height=height, distance=distance)
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n < 3:
        return np.array([], dtype=int), {}
    candidates = [
        i for i in range(1, n - 1)
        if arr[i] > arr[i - 1] and arr[i] >= arr[i + 1]
        and (height is None or arr[i] >= height)
    ]
    if distance > 1 and len(candidates) > 1:
        # 按峰高降序做非极大值抑制，保持与 scipy.signal.find_peaks 一致的距离约束
        order = sorted(candidates, key=lambda idx: (-arr[idx], idx))
        selected = []
        for idx in order:
            if all(abs(idx - kept) >= distance for kept in selected):
                selected.append(idx)
        candidates = sorted(selected)
    return np.array(candidates, dtype=int), {}


def detect_events(area, peak):
    """三种事件帧：
    尖峰 = 比前后几帧都明显高的单帧变化；
    起动 = 静止 ≥3 帧后第一帧变化（淡入淡出、甩镜头这类多帧过渡的起点，小主体也能抓到）；
    持续高的段落 = 连续运动（扫光、推拉），段内的尖峰不当事件。"""
    base = np.array([np.median(np.r_[area[max(0, i - 4):i], area[i + 1:i + 5]]) for i in range(len(area))])
    score = area / (base + 0.003)
    peaks, _ = _find_peaks(score, height=4, distance=2)
    peaks = [int(p) for p in peaks if area[p] > 0.004]
    moving = base > 0.02                       # 前后几帧本身就在变
    cont, s = [], None
    for i, m in enumerate(np.r_[moving, False]):
        if m and s is None: s = i
        if not m and s is not None:
            if i - s >= 6: cont.append([s, i - 1])
            s = None
    still = peak < DIFF_T
    onsets = [i for i in range(3, len(peak)) if not still[i] and still[i - 3:i].all()]
    return peaks, onsets, cont, score


def _fallback_cuts(gray, area, min_scene_len=4):
    """未安装 scenedetect 时的确定性硬切检测回退（基于灰度帧大面积突变 + 局部基线对比）。"""
    n = len(area)
    if n < 2:
        return []
    mad = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        mad[i] = float(np.abs(gray[i] - gray[i - 1]).mean())
    base_area = np.array([np.median(np.r_[area[max(0, i - 4):i], area[i + 1:i + 5]]) for i in range(n)])
    base_mad = np.array([np.median(np.r_[mad[max(0, i - 4):i], mad[i + 1:i + 5]]) for i in range(n)])
    raw = [
        i for i in range(1, n)
        if (area[i] >= 0.35 and area[i] >= base_area[i] + 0.20)
        or (mad[i] >= 22.0 and mad[i] >= base_mad[i] * 2.5 + 10.0)
    ]
    cuts = []
    for idx in raw:
        if not cuts or idx - cuts[-1] >= min_scene_len:
            cuts.append(idx)
        elif mad[idx] > mad[cuts[-1]]:
            cuts[-1] = idx
    return cuts


def scenedetect_cuts(v, gray=None, area=None):
    try:
        from scenedetect import detect, AdaptiveDetector
        return [a.frame_num for a, _ in detect(v, AdaptiveDetector(min_scene_len=4))][1:]
    except ImportError:
        if gray is None or area is None:
            w, h, _, _ = probe(v)
            gray = gray_frames(v, w, h)
            area, _, _ = change_signal(gray)
        return _fallback_cuts(gray, area, min_scene_len=4)


def _drums_fallback(wav_path, fps):
    """未安装 librosa 时的纯 NumPy 打击乐/瞬态起音检测回退。"""
    with wave.open(wav_path, 'rb') as wf:
        sr = wf.getframerate() or 22050
        n_ch = wf.getnchannels() or 1
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if not raw or sw != 2:
        return 0.0, [], (lambda _f: 0.0)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if n_ch > 1:
        samples = samples.reshape(-1, n_ch).mean(axis=1)
    hop = 256
    n_frames = len(samples) // hop
    if n_frames < 3:
        return 0.0, [], (lambda _f: 0.0)
    chunks = samples[:n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(chunks ** 2, axis=1))
    env = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    env_max = float(env.max())
    if env_max > 1e-6:
        env = env / env_max
    else:
        env = np.zeros_like(env)
    tt = np.arange(len(env)) * hop / float(sr)
    env_at = lambda f: round(float(env[(tt >= (f - 1) / fps) & (tt <= (f + 1) / fps)].max(initial=0)), 2)
    min_dist = max(1, int(round(0.15 * sr / hop)))
    on, _ = _find_peaks(env, height=0.25, distance=min_dist)
    if len(on) == 0:
        return 0.0, [], env_at
    t = tt[on]
    s = env[on] / (env[on].max() or 1.0)
    if len(t) >= 2:
        med_dt = float(np.median(np.diff(t)))
        tempo = 60.0 / med_dt if med_dt > 1e-3 else 0.0
    else:
        tempo = 0.0
    return round(tempo, 1), [{'f': int(round(x * fps)), 't': round(float(x), 3), 's': round(float(k), 2)}
                             for x, k in zip(t, s)], env_at


def drums(v, fps):
    """HPSS 打击乐成分的起音峰。返回 (BPM, [{f, t, s}], env_at)：
    f 按 round(t*fps)，s 是 0–1 强度；env_at(f) = 视频第 f 帧 ±1 帧内打击乐包络的最大值（相对全片最大，0–1）。"""
    wav_path = audio_wav(v)
    if librosa is None:
        return _drums_fallback(wav_path, fps)
    y, sr = librosa.load(wav_path, sr=22050, mono=True)
    _, perc = librosa.effects.hpss(y)
    env = librosa.onset.onset_strength(y=perc, sr=sr, hop_length=256)
    env = env / (env.max() or 1)
    tt = librosa.frames_to_time(np.arange(len(env)), sr=sr, hop_length=256)
    # ±1 帧：只问「这一帧本身有没有鼓」；±2 会把隔壁那下鼓的峰框进来（尼康 26 帧）
    env_at = lambda f: round(float(env[(tt >= (f - 1) / fps) & (tt <= (f + 1) / fps)].max(initial=0)), 2)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=256, units='frames')
    tempo = float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=sr)[0])[0])
    if len(on) == 0:
        return round(tempo, 1), [], env_at
    t = librosa.frames_to_time(on, sr=sr, hop_length=256)
    s = env[on] / (env[on].max() or 1)
    return round(tempo, 1), [{'f': int(round(x * fps)), 't': round(float(x), 3), 's': round(float(k), 2)}
                             for x, k in zip(t, s)], env_at


def audio_wav(src):
    """librosa 读不了 mp4，先抽成 wav（放在源文件旁的缓存里）。"""
    if src.lower().endswith('.wav'):
        return src
    out = src + '.revideo.wav'
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(src):
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src, '-vn', '-ac', '1', '-ar', '22050', out], check=True)
    return out


def song_offset(clip, song):
    """参考片音轨在整首歌里的起点：整段波形归一化互相关（按歌里每个窗口的能量归一）。
    tanyb 原声：13.15 s 处相关 0.98，燕云 render 里记的 59.6 s 处只有 0.55。
    返回 (秒, 相关系数)；相关 < 0.9 说明歌的版本不对，别用。"""
    from scipy.signal import fftconvolve
    sr = 22050
    a, _ = librosa.load(audio_wav(clip), sr=sr)
    b, _ = librosa.load(audio_wav(song), sr=sr)
    c = fftconvolve(b, a[::-1], 'valid')
    e = np.sqrt(np.maximum(fftconvolve(b ** 2, np.ones(len(a)), 'valid'), 0)) * np.linalg.norm(a)
    r = c / (e + 1e-9)
    best = int(np.argmax(r))
    return round(best / sr, 4), round(float(r[best]), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video'); ap.add_argument('out')
    ap.add_argument('--rea'); ap.add_argument('--song')
    ap.add_argument('--normalize-vfr', action='store_true', default=False,
                    help='检测到可变帧率（VFR）时自动转码为精确恒定帧率（CFR）后再分析')
    ap.add_argument('--target-fps', default=None,
                    help='配合 --normalize-vfr 指定目标 CFR 帧率（如 30 或 30000/1001）')
    ap.add_argument('--inspect', action='store_true', default=True, help='自动生成音画同轴走带卡点可视化检验页面')
    ap.add_argument('--no-inspect', dest='inspect', action='store_false', help='跳过生成可视化检验页面')
    o = ap.parse_args()
    os.makedirs(o.out, exist_ok=True)
    video_path = o.video
    vfr_normalized = False
    if o.normalize_vfr:
        stream_info = _probe_video_stream(o.video)
        if stream_info.get('r_frame_rate') != stream_info.get('avg_frame_rate') or o.target_fps is not None:
            norm_path = os.path.join(o.out, 'normalized_cfr.mp4')
            video_path = normalize_vfr_to_cfr(o.video, norm_path, target_fps=o.target_fps)
            vfr_normalized = True
    W, H, fps, fps_str = probe(video_path)
    g = gray_frames(video_path, W, H)
    n, k = len(g), W / SW
    area, boxes, peak = change_signal(g)
    peaks, onsets, cont, score = detect_events(area, peak)

    sd = scenedetect_cuts(video_path, gray=g, area=area)
    if o.rea:
        cuts = [s['start_frame'] for s in json.load(open(o.rea, encoding='utf-8'))['shots']][1:]
        cut_src = 'rea-video'
    else:
        cuts, cut_src = sd, 'scenedetect'
    tempo, dr, env_at = drums(video_path, fps)
    df = np.array([d['f'] for d in dr]) if dr else np.array([10 ** 9])

    bounds = [0] + cuts + [n]
    shot_of = lambda f: next(j for j in range(len(bounds) - 1) if bounds[j] <= f < bounds[j + 1]) + 1
    strong = set(peaks) | set(cuts)
    events = []
    for f in sorted(strong | set(onsets)):
        if f not in strong and (f - 1 in strong or f + 1 in strong):
            continue
        if any(a < f <= b for a, b in cont) and f not in cuts and f not in onsets:
            continue
        j = int(np.argmin(np.abs(df - f)))
        b = boxes[f]
        kind = 'cut' if f in cuts else 'onset' if f in onsets and f not in peaks else 'change'
        ar, sc, dt, env = round(float(area[f]), 3), round(float(score[f]), 2), int(f - df[j]), env_at(f)
        is_main = kind == 'cut' or (abs(dt) <= 2 and (ar >= 0.024 or env >= 0.4) and not (ar < 0.024 and 0 < sc < 6.0))
        events.append({'f': f, 't': round(f / fps, 3), 'kind': kind, 'tier': 'main' if is_main else 'sub',
                       'area': ar, 'score': sc,
                       'box': [round(x * k) for x in b] if b else None,
                       'drum_f': int(df[j]), 'drum_dt': dt, 'drum_s': dr[j]['s'] if dr else None,
                       'drum_env': env,
                       'shot': shot_of(f), 'role': ''})

    off = song_offset(video_path, o.song) if o.song else None
    doc = {
        'version': 1, 'ref': os.path.abspath(video_path), 'fps': fps, 'fps_str': fps_str, 'frames': n, 'size': [W, H],
        'tools': tool_versions(),
        'music': {'bpm': tempo, 'drums': dr, 'song': o.song and os.path.abspath(o.song),
                  'song_offset': off and off[0], 'song_corr': off and off[1]},
        'cuts_from': cut_src, 'cuts_scenedetect': sd,
        'shots': [{'id': j + 1, 'start': a, 'end': b, 'source': 'local', 'material': None, 'role': ''}
                  for j, (a, b) in enumerate(zip(bounds, bounds[1:]))],
        'events': events, 'continuous': cont, 'tracks': {},
    }
    if vfr_normalized:
        doc['vfr_normalized'] = True
        doc['original_ref'] = os.path.abspath(o.video)
    try:
        attach(doc, o.out, o.rea)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        ap.exit(1, f'FAIL_REFERENCE_REVIEW {exc}\n')
    events_path = os.path.join(o.out, 'events.json')
    if os.path.exists(events_path):
        try:
            with open(events_path, encoding='utf-8') as f:
                old = json.load(f)
        except (OSError, ValueError):
            old = {}
        if has_review(old):
            ap.exit(1, 'FAIL_REFERENCE_REVIEW 已有参考复核记录，拒绝覆盖；先备份移走 events.json 再重新分析\n')
    json.dump(doc, open(events_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    np.savetxt(os.path.join(o.out, 'change.txt'), np.c_[np.arange(n), area, score], fmt=['%d', '%.4f', '%.2f'],
               header='frame area score')
    only_rea = sorted(set(cuts) - set(sd)) if o.rea else []
    only_sd = sorted(set(sd) - set(cuts)) if o.rea else []
    main_n = sum(1 for e in events if e['tier'] == 'main')
    print(f'{n} 帧 {fps_str}  切点 {len(cuts)}（{cut_src}）  事件 {len(events)}（主 {main_n} / 次 {len(events) - main_n}）  连续段 {cont}')
    if o.rea:
        print(f'  切点分歧：只有 rea-video {only_rea}  只有 scenedetect {only_sd}')
    print(f'  BPM {tempo}  鼓点 {len(dr)}' + (f'  song_offset {off[0]} s（相关 {off[1]}）' if off else ''))
    if o.inspect and generate_rhythm_inspector is not None:
        try:
            inspect_html = os.path.join(o.out, 'rhythm_inspector.html')
            generate_rhythm_inspector(o.video, doc, inspect_html)
            print(f'  音画同轴走带看板已生成：{inspect_html}')
        except Exception as exc:
            print(f'  [WARN] 走带看板生成跳过: {exc}')


def tool_versions():
    v = {'librosa': librosa.__version__ if librosa is not None else 'fallback', 'opencv': cv2.__version__}
    try:
        import scenedetect; v['scenedetect'] = scenedetect.__version__
    except ImportError:
        pass
    try:
        r = subprocess.run(['uv', 'tool', 'list', '--show-version-specifiers'], capture_output=True, text=True)
        v['rea-video'] = next((l.strip() for l in r.stdout.splitlines() if l.startswith('rea-video')), None)
    except OSError:
        pass
    return v


if __name__ == '__main__':
    main()
