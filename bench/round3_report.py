#!/usr/bin/env python3
"""Offline report for round3_m5 and round3_paired. Never rewrites historical reports."""
import argparse
from pathlib import Path
from statistics import median

from report_m5_horizontal import LONG
from round3_m5 import SUITES, validate
from round3_paired import BASELINE, LEGS, compare
from round3_server import M5, OUT, TAG, check, read, write

M5_LABELS = ['direct', 'cuda_8d73939', 'mlx8_e0869b1', 'bf16_a7a6226']


def table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '| --- |'+' ---: |'*(len(header)-1)]
    for name, values, larger in rows:
        top = max(values) if larger else min(values)
        def format_val(value):
            formatted = f'{value:,.2f}'
            return f'**{formatted}**' if value==top else formatted
        cells = [name, *map(format_val, values)]
        def speedup(v):
            ratio = values[0]/v if larger else v/values[0]
            if abs(ratio - 1) < .0005:
                return '≈1×'
            return f'{ratio:.3f}×' if abs(ratio - 1) < .15 else f'{ratio:.2f}×'
        cells.append(' / '.join(map(speedup, values[1:])))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)+'\n'


def verify_resources(root, label, meta, backend):
    """Recompute sampled peaks and cross-check recorded mappings without a GPU."""
    check(meta['backend']==backend and meta['health_s']>0 and meta['libs'], label)
    health = meta['health']
    check(health['loaded'] and health['kv_pages_total']==16832 and health['max_running']==64, label)
    if backend=='direct':
        check(not any('libcuda' in lib or 'libnvidia' in lib for lib in meta['libs']), meta['libs'])
    else:
        check(any('libcuda.so' in lib for lib in meta['libs']), meta['libs'])
    samples = read(root / (label + '.samples.json'))
    for field,value in meta['peaks'].items():
        index = samples['columns'].index(field)
        check(value==max(row[index] for row in samples['samples']), f'Invalid {label} {field}')
    return meta['binary_sha256']


def m5_report(directory):
    root = directory/'m5'
    result = dict(tag=TAG, validated={}, startup={}, batches={})
    binaries = set()
    for suite,(tree,_,_) in SUITES.items():
        path = root/f'direct-{suite}.json'
        result['validated'][suite] = validate(path, suite)
        meta = read(root/f'{suite}.resources.json')
        binaries.add(verify_resources(root,suite,meta,'direct'))
        check(len(binaries)==1 and meta['tag']==TAG, 'M5 Direct binary or tag changed')
        check(meta['pairings']==result['validated'][suite], f'pairing mismatch on {suite}')
        result['startup'][suite] = dict(zip(M5_LABELS, [
            meta['health_s'], read(M5/'blackwell-resources.json')[suite]['health_s'],
            read(M5/'m5_max_128g_q8'/f'q8_{suite}.resources.json')['health_s'],
            read(M5/'m5_max_128g'/f'{tree}.resources.json')['health_s']],strict=True))
        runs = [read(p)['batches'] for p in [path, M5/f'blackwell-{suite}.json',
                M5/'m5_max_128g_q8'/f'q8_{suite}.json', M5/'m5_max_128g'/f'{tree}.json']]
        for key in runs[0]:
            row = {}
            for label,run in zip(M5_LABELS,runs,strict=True):
                b = run[key]
                r = b['requests']
                values = dict(wall_tps=b['wall_tps'],sum_decode_tps=b['sum_decode_tps'],
                              ttft_ms=b['median_ttft_s']*1000,p95_ttft_ms=b['p95_ttft_s']*1000,
                              completion_tokens=sum(x['completion_tokens'] for x in r),
                              prompt_tokens=sum(x['prompt_tokens'] for x in r),
                              cached_tokens=sum(x['cached_tokens'] for x in r))
                if key.endswith('/cold') and values['cached_tokens']==0:
                    values['prefill_tps']=values['prompt_tokens']/b['median_ttft_s']
                row[label]=values
            ratios = {}
            for label in M5_LABELS[1:]:
                ratios[label] = {}
                for metric,v in row[label].items():
                    if metric.endswith('_tps'):
                        ratios[label][metric] = row['direct'][metric]/v
                    elif metric.endswith('_ms'):
                        ratios[label][metric] = v/row['direct'][metric]
            result['batches'][key] = {**row,'speedups':ratios}
    check(len(result['batches'])==28,'expected 28 batches over three suites')
    write(root/'comparison.json',result)
    for zh in (False,True):
        rows = []
        def generation(title, keys, *, show_ttft=False):
            def medians(metric):
                return [median(result['batches'][key][label][metric] for key in keys)
                        for label in M5_LABELS]
            if show_ttft:
                rows.append((title + ' TTFT, ms', medians('ttft_ms'), False))
            rows.append((title + ' E2E, tok/s', medians('wall_tps'), True))

        for name in ['llm/C1','sf/C1']:
            generation(name, [name], show_ttft=True)
        generation('Story ×3', [f'sf/story/{i}' for i in (1, 2, 3)], show_ttft=True)
        generation('Code Rename · 首次' if zh else 'Code Rename · first', ['sf/code/1'], show_ttft=True)
        generation('Code Rename · 重复' if zh else 'Code Rename · repeat', ['sf/code/2'])
        for family in ('llm','sf'):
            for c in (2,4,8,16):
                name = f'{family}/C{c}'
                generation(name, [name])
        for key,(size,en,cn) in LONG.items():
            title = f"{size} {cn if zh else en}"
            row = result['batches'][key]
            rows.append((title+' TTFT, ms',[row[k]['ttft_ms'] for k in M5_LABELS],False))
            if key.endswith('/cold'):
                title = size + (' 预填充, tok/s' if zh else ' prefill, tok/s')
                rows.append((title, [row[k]['prefill_tps'] for k in M5_LABELS], True))
        for suite,rates in result['startup'].items():
            rows.append((suite+(' 启动, s' if zh else ' startup, s'),[rates[k] for k in M5_LABELS],False))
        markdown = table(['场景' if zh else 'Workload','Direct','CUDA 8d73939','M5 MLX-8bit','M5 BF16 LL12',
                          '加速比（CUDA / 8-bit / BF16）' if zh else 'Speedup vs CUDA / 8-bit / BF16'],rows)
        (root/('table.zh-CN.md' if zh else 'table.md')).write_text(markdown)
    return result


def paired_report(directory):
    root = directory/'paired'
    for leg,backend in LEGS.items():
        run = read(root / (leg + '.json'))
        meta = run['metadata']
        verify_resources(root,leg,meta,backend)
        check(run['peak_gib']==max(meta['peaks'].values()) and run['ready_s']==meta['health_s'],leg)
    compare(root)
    result = read(root/'comparison.json')
    data = list(result['means'].values())
    check([*result['means']]==['direct','cuda','basalt'],'backend order changed')
    source = read(BASELINE)['runs']['basalt_multi']
    tool_path = directory / 'tools-direct.json'
    tool_score = '—'
    if tool_path.exists():
        tools = read(tool_path)
        checks = tools['checks']
        check(tools['metadata']['backend']=='direct' and checks, 'Invalid Direct tool report')
        tool_score = f"{sum(case['passed'] for case in checks.values())}/{len(checks)}"
    for zh in (False,True):
        rows = []
        rows.append(('启动至就绪, s' if zh else 'Startup, s',[r['ready_s'] for r in data],False))
        rows.append(('峰值内存, GiB' if zh else 'Peak memory, GiB',[r['peak_gib'] for r in data],False))
        geomean = '单流首次请求几何平均 E2E, tok/s' if zh else 'Cold C1 geomean E2E, tok/s'
        rows.append((geomean, [r['geomean_e2e'] for r in data], True))
        labels = {'story':'故事创作', 'short_chat':'简短对话', 'rename':'代码重命名',
                  'refactor':'代码重构', 'python':'Python', 'long_code':'长代码',
                  'structured_json_sql':'结构化 JSON / SQL', 'reasoning':'推理'}
        for name in data[0]['single']:
            label = name.removesuffix('_repeat')
            title = labels.get(label,label) if zh else label.replace('_',' ').capitalize().replace('json sql','JSON / SQL')
            if name.endswith('_repeat'):
                title += ' · 重复' if zh else ' · repeat'
            if label in ('story', 'short_chat', 'rename'):
                rows.append((title+' TTFT, ms',[r['single'][name]['ttft_ms'] for r in data],False))
            rows.append((title + ' E2E, tok/s', [r['single'][name]['e2e_tps'] for r in data], True))
        for c in data[0]['batch']:
            rows.append((f'C={c} E2E, tok/s', [r['batch'][c]['wall_tps'] for r in data], True))
        markdown = table(['场景' if zh else 'Workload','Direct','CUDA Graph','Basalt 0.10.0',
                          '加速比（CUDA / Basalt）' if zh else 'Speedup vs CUDA / Basalt'],rows)
        scores = list(result['accuracy'].values())
        markdown += '| '+ ('确定性准确率' if zh else 'Accuracy') +f" | {scores[0]}/5, {scores[3]}/5 | {scores[1]}/5, {scores[2]}/5 | {sum(r['passed'] for r in source['accuracy'])}/5 | — |\n"
        tool_label = '工具调用验收' if zh else 'Agent tool calls'
        markdown += f'| {tool_label} | {tool_score} | — | — | — |\n'
        (root/('table.zh-CN.md' if zh else 'table.md')).write_text(markdown)
    return result


def sync_readmes(directory, suites, write_files):
    """Refresh only the marked result tables. Preserve all manually written prose."""
    for suffix in ('.md', '.zh-CN.md'):
        path = Path(__file__).resolve().parents[1] / ('README' + suffix)
        original = contents = path.read_text()
        for suite in suites:
            start = '<!-- round3-' + suite + ' -->'
            end = '<!-- /round3-' + suite + ' -->'
            check(contents.count(start)==contents.count(end)==1, f'Missing table markers in {path.name}')
            before, _, rest = contents.partition(start)
            _, _, after = rest.partition(end)
            block = (directory / suite / ('table' + suffix)).read_text()
            contents = before + start + '\n\n' + block + '\n' + end + after
        if write_files:
            path.write_text(contents)
        else:
            check(contents==original, f'Stale {path.name}. Regenerate using --write-readmes')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--suite',choices=['m5','paired','all'],default='all')
    docs=parser.add_mutually_exclusive_group()
    docs.add_argument('--write-readmes', action='store_true')
    docs.add_argument('--check-readmes', action='store_true')
    args=parser.parse_args()
    if args.suite in ('m5','all'):
        print('M5 input and prompt count parity',m5_report(args.out)['validated'])
    if args.suite in ('paired','all'):
        paired_report(args.out)
    if args.write_readmes or args.check_readmes:
        sync_readmes(args.out, ['m5','paired'] if args.suite=='all' else [args.suite], args.write_readmes)
