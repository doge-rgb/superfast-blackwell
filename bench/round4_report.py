#!/usr/bin/env python3
"""Check request parity and generate the paired Round 4 tables from saved measurements."""
import argparse
import math
from pathlib import Path
from statistics import geometric_mean, mean

from bench_1m_vs_basalt import COLD
from round3_server import ROOT, check, read, write
from round3_paired import NAMES

METRICS = ('e2e', 'ttft_ms', 'ms_per_step', 'tokens_per_step')
PORTABLE = ('warmup','sf/story/1','sf/story/2','sf/story/3','sf/code/1','sf/code/2','llm/C1','sf/C1')
ABLATIONS = {
    'fixed8': '默认融合 ①',
    'nohc': '关闭两项 HC 融合',
    'nogdn': '关闭 GDN 融合',
    'nomoe': '关闭 MoE 融合',
    'plain8': '关闭上述融合与草稿 SwiGLU 融合',
    'fixed8b': '默认融合 ②',
    'legacy8': '旧草稿词表',
    'fixed8c': '默认融合 ③',
}


def load(path, suite):
    doc = read(path / (suite + '.json'))
    if suite == 'decode':
        trace = read(path/'decode-trace.json')
        if 'libs' in trace:
            check(trace['libs'] and all('libnvidia' not in x and 'libcuda' not in x for x in trace['libs']), path)
        rows = {r['category']:r for r in doc['single_stream_decode']}
        check(len(rows) == 5 and all(r['ok'] for r in rows.values()), 'Incomplete decode')
        for r,t in zip(rows.values(),trace['ids'],strict=True):
            check(r['completion_tokens']==t['count'], r['category'])
            r.update(key=t['key'],output_sha256=t['sha256'])
            r['e2e'] = r['completion_tokens'] * 1000 / (r['ttft_ms'] + r['decode_ms'])
        return rows
    meta, rows = doc['metadata'], doc['rows']
    check(list(rows) == list(NAMES if suite == 'paired' else PORTABLE), suite)
    check(meta['backend'] == 'direct' and meta['libs'] and
          all('libnvidia' not in x and 'libcuda' not in x for x in meta['libs']), meta['libs'])
    return rows


def compare(root):
    out = {}
    for suite in ('decode','paired','portable'):
        paths = [root/'base', root/'final', root/'reverse/final', root/'reverse/base']
        runs = [load(path, suite) for path in paths]
        if suite == 'decode':
            traces = [read(path/'decode-trace.json') for path in paths]
            hashes = [trace['binary_sha256'] for trace in traces]
            # The first baseline predates library sampling. The reverse leg covers it.
            check(all(trace.get('libs') for trace in traces[1:]), 'Missing decode library sample')
        else:
            metadata = [read(path/(suite+'.json'))['metadata'] for path in paths]
            hashes = [m['binary_sha256'] for m in metadata]
            baseline = metadata[0]['server_args'].copy()
            for m, budget in zip(metadata, ('32', '12', '12', '32'), strict=True):
                baseline[baseline.index('--spec') + 1] = budget
                check(m['server_args'] == baseline and not m['switches'], suite)
        check(hashes[0]==hashes[3] and hashes[1]==hashes[2] and hashes[0]!=hashes[1], suite)
        check(all(list(runs[0])==list(row) for row in runs), suite)
        out[suite] = {}
        for key in runs[0]:
            fields = ['prompt_tokens','completion_tokens','output_sha256']
            fields += (['key','finish_reason'] if suite=='decode'
                       else ['request_sha256','cached_tokens','finish'])
            for row in runs:
                check(all(row[key][k]==runs[0][key][k] for k in fields),
                      f'Inputs or output changed in {suite}/{key}')
                check(all(0 < row[key][k] < math.inf for k in METRICS), key)
            a,b = [{k:mean(runs[i][key][k] for i in pair) for k in METRICS}
                   for pair in ((0,3),(1,2))]
            out[suite][key] = dict(before=a, after=b, speedup=b['e2e']/a['e2e'])
        if suite == 'paired':
            out['cold_geomean'] = [geometric_mean(out[suite][k][step]['e2e'] for k in COLD)
                                   for step in ('before','after')]
            out['by_run'] = [geometric_mean(r[k]['e2e'] for k in COLD) for r in runs]
    accuracy = read(root/'final/accuracy.json')
    tools = read(root/'final/tools-direct.json')['checks']
    check(len(accuracy)==5 and all(r['passed'] for r in accuracy), 'accuracy')
    check(len(tools)==13 and all(r['passed'] for r in tools.values()), 'tools')
    parity = read(root/'parity.json')['bench']
    check(parity['requests'] == 21 and parity['tokens'] == 807 and not parity['differences'], 'parity')
    return out


def tables(data):
    a,b = data['cold_geomean']
    yield f'8 个首次请求的几何平均从 **{a:.2f}** 到 **{b:.2f} tok/s**，变化 **{b/a-1:+.2%}**。'
    order = ' / '.join(f'{x:.2f}' for x in data['by_run'])
    yield f'四次单独测得的几何平均依次为 {order} tok/s。'
    for suite, title in [('paired','paired_1m 单流'),('portable','M5 portable 单流子集'),
                         ('decode','进程内 decode')]:
        yield f'\n### {title}\n'
        yield '| 场景 | E2E, tok/s | 变化 | TTFT, ms | ms/步 | 词元/步 |'
        yield '| --- | ---: | ---: | ---: | ---: | ---: |'
        for key, pair in data[suite].items():
            cells = [f"{pair['before'][m]:.2f} → {pair['after'][m]:.2f}" for m in METRICS]
            cells.insert(1, f"{pair['speedup']-1:+.1%}")
            yield '| ' + ' | '.join([key, *cells]) + ' |'


def ablation_table(root):
    data = read(root/'tuning/ablation.json')
    yield '| 配置（实测顺序） | 步数 | 草稿, ms | 验证, ms | 提交, ms | ms/步 | 词元/步 |'
    yield '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'
    for key, label in ABLATIONS.items():
        item = data[key]
        raw = item['raw']
        rows = raw['single_stream_decode']
        steps = sum(row['decode_steps'] for row in rows)
        check(raw['spec_tree_budget'] == 8 and not raw['allow_two_block_df'], key)
        check(len(rows) == 5 and all(row['ok'] for row in rows) and item['steps'] == steps > 0, key)
        check(item['output_sha256'] == data['fixed8']['output_sha256'], key)
        check(math.isclose(item['ms_per_step'], sum(r['decode_ms'] for r in rows) / steps), key)
        check(math.isclose(item['tokens_per_step'], sum(r['completion_tokens']-1 for r in rows) / steps), key)
        metrics = ('draft_ms', 'verify_ms', 'commit_ms', 'ms_per_step', 'tokens_per_step')
        yield '| ' + ' | '.join([label, str(steps), *(f'{item[m]:.3f}' for m in metrics)]) + ' |'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'bench/results/round4')
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    data = compare(args.root)
    report = ROOT/'docs/round4.md'
    text = report.read_text()
    new = text
    for name, lines in [('round4', tables(data)), ('ablation', ablation_table(args.root))]:
        start, end = f'<!-- {name}-begin -->', f'<!-- {name}-end -->'
        before, body = new.split(start)
        _, after = body.split(end)
        new = before + start + '\n\n' + '\n'.join(lines) + '\n\n' + end + after
    if args.write:
        report.write_text(new)
        write(args.root/'comparison.json', data)
    else:
        check(new == text and read(args.root/'comparison.json') == data, 'Stale tables')
    print(next(tables(data)))


if __name__ == '__main__':
    main()
