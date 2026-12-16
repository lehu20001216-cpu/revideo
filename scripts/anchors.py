"""按 events.json 的 shots[].anchors 抽参考/成片同阶段帧并排，帧差超过 --max-diff 才 FAIL。
用法: python anchors.py events.json ref.mp4 out.mp4 <dir> [--max-diff N]
anchors 结构: [{"phase": "收刀完成", "ref_frame": 470, "out_frame": 470}]；out_frame 为 null 表示成片未出现该阶段。"""
import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None
    ImageDraw = None
    import cv2
    import numpy as np

W, H = 480, 270


def grab_frames(video, frames):
    """在单次 FFmpeg 解码中按升序批量抽取指定帧集合，返回 {frame_idx: image}。"""
    sorted_frames = sorted({int(f) for f in frames if f is not None and int(f) >= 0})
    if not sorted_frames:
        return {}
    expr = '+'.join(f'eq(n\\,{f})' for f in sorted_frames)
    pix_fmt = 'rgb24' if Image is not None else 'bgr24'
    cmd = [
        'ffmpeg', '-v', 'error', '-i', str(video),
        '-vf', f"select='{expr}',scale={W}:{H}",
        '-fps_mode', 'vfr',
        '-frames:v', str(len(sorted_frames)),
        '-pix_fmt', pix_fmt,
        '-f', 'rawvideo', '-',
    ]
    frame_bytes = W * H * 3
    results = {}
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert p.stdout is not None
    try:
        for frame_idx in sorted_frames:
            chunk = p.stdout.read(frame_bytes)
            if len(chunk) != frame_bytes:
                break
            if Image is not None:
                results[frame_idx] = Image.frombytes('RGB', (W, H), chunk)
            else:
                results[frame_idx] = np.frombuffer(chunk, dtype=np.uint8).reshape((H, W, 3)).copy()
        p.wait()
    finally:
        p.stdout.close()
        if p.poll() is None:
            p.terminate()
            p.wait()
    if p.returncode != 0:
        return {}
    return results


def grab(video, frame):
    if frame is None or int(frame) < 0:
        return None
    return grab_frames(video, [int(frame)]).get(int(frame))


def _save_pair(pair, of, path):
    if Image is not None:
        canvas = Image.new('RGB', (W * 2 + 20, H + 30), '#181818')
        draw = ImageDraw.Draw(canvas)
        for j, (tag, frame, image) in enumerate(pair):
            canvas.paste(image, (j * (W + 20), 30))
            label = f'{tag} F{frame}' + ('（阶段未出现）' if tag == 'out' and of is None else '')
            draw.text((j * (W + 20) + 4, 8), label, fill='white')
        canvas.save(path)
        return
    canvas = np.full((H + 30, W * 2 + 20, 3), 0x18, dtype=np.uint8)
    for j, (tag, frame, image) in enumerate(pair):
        if image.shape[1] != W or image.shape[0] != H:
            image = cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA)
        x0 = j * (W + 20)
        canvas[30:30 + H, x0:x0 + W] = image
        label = f'{tag} F{frame}' + (' (missing)' if tag == 'out' and of is None else '')
        cv2.putText(canvas, label, (x0 + 4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise RuntimeError(f'Failed to write anchor image: {path}')


def _parse_positive_int(raw):
    text = raw.decode('utf-8', errors='replace').strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
    if not text:
        return None
    first_line = text.splitlines()[0].strip().rstrip(',')
    if first_line.isdigit():
        val = int(first_line)
        return val if val > 0 else None
    return None


def count_frames(video):
    # 1. 优先快速读取容器流元数据 nb_frames（O(1) 无需解码）
    out = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=nb_frames', '-of', 'csv=p=0', str(video),
    ])
    val = _parse_positive_int(out)
    if val is not None:
        return val
    # 2. 次优：按包计数（无需全帧像素解码）
    out = subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v:0',
        '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', str(video),
    ])
    val = _parse_positive_int(out)
    if val is not None:
        return val
    # 3. 最终兜底：逐帧计数
    out = subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', str(video),
    ])
    return int(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('events', type=Path)
    ap.add_argument('ref', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('dir', type=Path)
    ap.add_argument('--max-diff', type=int)
    o = ap.parse_args()
    doc = json.loads(o.events.read_text(encoding='utf-8'))
    try:
        ref_n, out_n = count_frames(o.ref), count_frames(o.out)
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        print(f'FAIL_ANCHORS 无法读取视频：{exc}')
        return False
    o.dir.mkdir(parents=True, exist_ok=True)
    rows, bad = [], 0
    valid_anchors = []
    ref_needed, out_needed = set(), set()
    for shot in doc['shots']:
        for i, anchor in enumerate(shot.get('anchors') or []):
            phase, rf, of = anchor.get('phase'), anchor.get('ref_frame'), anchor.get('out_frame')
            if not isinstance(phase, str) or not phase.strip() or type(rf) is not int or not 0 <= rf < ref_n:
                print(f"FAIL_ANCHORS shot {shot['id']} 第 {i + 1} 项 anchors 无效")
                bad += 1
                continue
            if of is not None and (type(of) is not int or not 0 <= of < out_n):
                print(f"FAIL_ANCHORS shot {shot['id']} {phase} 成片帧 {of} 超出范围")
                bad += 1
                continue
            out_target = of if of is not None else rf
            valid_anchors.append((shot, i, phase, rf, of, out_target))
            ref_needed.add(rf)
            if 0 <= out_target < out_n:
                out_needed.add(out_target)

    ref_images = grab_frames(o.ref, ref_needed) if ref_needed else {}
    out_images = grab_frames(o.out, out_needed) if out_needed else {}

    for shot, i, phase, rf, of, out_target in valid_anchors:
        pair = []
        for tag, frame, images in (('ref', rf, ref_images), ('out', out_target, out_images)):
            image = images.get(frame)
            if image is None:
                print(f'FAIL_ANCHORS shot {shot["id"]} {phase} 抽帧失败：{tag} F{frame}')
                bad += 1
                break
            pair.append((tag, frame, image))
        else:
            path = o.dir / f"shot_{shot['id']:03d}_anchor_{i + 1}.png"
            _save_pair(pair, of, path)
            rows.append({'shot': shot['id'], 'phase': phase, 'ref_frame': rf, 'out_frame': of,
                         'diff': None if of is None else of - rf, 'image': str(path)})
    (o.dir / 'anchors.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    if not rows and not bad:
        print('FAIL_ANCHORS 没有 anchors；先人工填写参考帧与成片帧')
        return False
    for row in rows:
        if row['out_frame'] is None:
            print(f"FAIL_ANCHORS shot {row['shot']} {row['phase']} 成片未出现（参考 F{row['ref_frame']}）")
            bad += 1
        elif o.max_diff is not None and abs(row['diff']) > o.max_diff:
            print(f"FAIL_ANCHORS shot {row['shot']} {row['phase']} 差 {row['diff']:+d} 帧 > {o.max_diff}")
            bad += 1
        else:
            print(f"INFO shot {row['shot']} {row['phase']} 参考 F{row['ref_frame']} 成片 F{row['out_frame']} 差 {row['diff']:+d}")
    print(f"{'FAIL_ANCHORS' if bad else 'PASS_ANCHORS'} {bad} 项失败；"
          + (f'阈值 ±{o.max_diff} 帧' if o.max_diff is not None else '未给阈值，只报数'))
    return not bad and bool(rows)


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
