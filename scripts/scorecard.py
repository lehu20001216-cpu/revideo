"""校验盲审评分表：五维 0–10、P0/P1 带证据、版本与评审者；可选对比基线。
用法: python scorecard.py score.json [--baseline prev.json]"""
import argparse
import json
import re
import sys
from pathlib import Path

DIMS = {'action': '动作', 'pacing': '节奏', 'framing': '构图', 'quality': '画质', 'audio': '声音'}


def load(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('评分表必须是 JSON 对象')
    for key in ('version', 'reviewer'):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f'缺少 {key}')
    scores = data.get('scores')
    if not isinstance(scores, dict) or set(scores) != set(DIMS):
        raise ValueError('scores 必须且只能包含 ' + '、'.join(DIMS))
    for key, value in scores.items():
        if type(value) not in (int, float) or not 0 <= value <= 10:
            raise ValueError(f'{key} 必须是 0–10 的数字')
    for key in ('p0', 'p1'):
        items = data.get(key)
        if not isinstance(items, list) or any(not isinstance(x, str) or not x.strip() for x in items):
            raise ValueError(f'{key} 必须是字符串列表（可为空）')
        if any(not re.search(r'(F\d+|\d+\s*帧|\S+:\d+)', x) for x in items):
            raise ValueError(f'{key} 每条须带帧号或 file:line')
    if any(x in data['reviewer'] for x in ('实际执行', '占位', '示例')):
        raise ValueError('reviewer 仍是占位文字')
    return data


def total(data):
    return sum(data['scores'].values())


def evaluate(score, baseline=None):
    """校验评分表并返回结构化汇总，便于自动化 E2E 与基准测试消费。"""
    try:
        current = load(Path(score))
        base = load(Path(baseline)) if baseline else None
    except (OSError, ValueError) as exc:
        return {
            'ok': False,
            'error': str(exc),
            'version': None,
            'reviewer': None,
            'total': None,
            'max_total': len(DIMS) * 10,
            'scores': None,
            'p0_count': None,
            'p1_count': None,
            'baseline_version': None,
            'baseline_total': None,
            'delta': None,
        }
    cur_total = round(float(total(current)), 3)
    base_total = round(float(total(base)), 3) if base is not None else None
    delta = round(cur_total - base_total, 3) if base_total is not None else None
    ok = base_total is None or cur_total >= base_total
    err = None if ok else f"总分低于基线 {base['version']}：{cur_total:.1f} < {base_total:.1f}"
    return {
        'ok': ok,
        'error': err,
        'version': current['version'],
        'reviewer': current['reviewer'],
        'total': cur_total,
        'max_total': len(DIMS) * 10,
        'scores': dict(current['scores']),
        'p0_count': len(current['p0']),
        'p1_count': len(current['p1']),
        'baseline_version': base['version'] if base is not None else None,
        'baseline_total': base_total,
        'delta': delta,
    }


def main_path(score, baseline=None, as_json=False):
    result = evaluate(score, baseline)
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result['ok']
    if result['version'] is None:
        print(f"FAIL_SCORECARD {result['error']}")
        return False
    print(f"{result['version']} 评审 {result['reviewer']}  总分 {result['total']:.1f}/50  "
          f"P0 {result['p0_count']}  P1 {result['p1_count']}")
    for key, name in DIMS.items():
        print(f"  {name} {result['scores'][key]:.1f}/10")
    if result['baseline_total'] is not None:
        if not result['ok']:
            print(f"FAIL_SCORECARD {result['error']}")
            return False
        print(f"PASS_SCORECARD 不低于基线 {result['baseline_version']}（{result['baseline_total']:.1f}）")
    print('PASS_SCORECARD 评分表有效')
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('score')
    ap.add_argument('--baseline')
    ap.add_argument('--json', action='store_true', help='以结构化 JSON 输出校验结果')
    o = ap.parse_args()
    return main_path(o.score, o.baseline, as_json=o.json)


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
