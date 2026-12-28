#!/usr/bin/env python3
"""Offline verification of Round 6 request hashes, ABCCBA data and bilingual tables."""
import argparse
import math
from pathlib import Path
from statistics import geometric_mean, mean, median

from bench_1m_vs_basalt import COLD
from report_m5_horizontal import LONG
from validate_m5_horizontal import pair
from round3_m5 import SUITES, validate as m5_validate
from round3_paired import NAMES
from round3_report import M5_LABELS, table, verify_resources
from round3_server import OUT, ROOT, TAG, check, read, write
from round4_report import METRICS, load
from round5_report import NAMES_ZH, paired as validate_paired

HERE = ROOT/'bench/results/round6'
VERSIONS = ('r4', 'r5', 'r6')
LEGS = ('forward/r4', 'forward/r5', 'forward/r6', 'reverse/r6', 'reverse/r5', 'reverse/r4')


def paired(root):
    # Share R5's full request, output digest, accuracy and resource checks.
    result, _ = validate_paired(root)
    direct = read(root/'ab-direct.json')
    past = read(OUT/'paired/comparison.json')['means']
    samples = (direct, past['cuda'], past['basalt'])
    meta = direct['metadata']
    check(direct['peak_gib'] == max(meta['peaks'].values()) and direct['ready_s'] == meta['health_s'],
          'startup or memory sample')
    check(meta['server_args'][meta['server_args'].index('--spec') + 1] == '12', 'spec budget')

    def render(zh):
        rows = [('启动至就绪, s' if zh else 'Startup to ready, s', [r['ready_s'] for r in samples], False),
                ('峰值内存, GiB' if zh else 'Peak memory, GiB', [r['peak_gib'] for r in samples], False),
                ('单流首次请求几何平均 E2E, tok/s' if zh else 'Cold C1 geomean E2E, tok/s',
                 result['geomean'], True)]
        for key in NAMES:
            base = key.removesuffix('_repeat')
            title = NAMES_ZH[base] if zh else dict(structured_json_sql='JSON / SQL', rename='Code Rename').get(
                base, base.replace('_',' ').capitalize())
            if key.endswith('_repeat'):
                title += ' · 缓存重复' if zh else ' · cached repeat'
            elif key in ('story', 'rename'):
                title += ' · 首次' if zh else ' · first'
            rows.append((title+' E2E, tok/s', [r['single'][key]['e2e_tps'] for r in samples], True))
            if base in ('story', 'short_chat', 'rename'):
                rows.append((title+' TTFT, ms', [r['single'][key]['ttft_ms'] for r in samples], False))
        for c, b in result['concurrency'].items():
            rows.append((f'C={c} E2E, tok/s', b['e2e'], True))
        block = table(['场景' if zh else 'Workload', 'Zero-CUDA Direct', 'CUDA Graph', 'Basalt 0.10.0',
                       '加速比（CUDA / Basalt）' if zh else 'Speedup vs CUDA / Basalt'], rows)
        block += '| '+('确定性准确率' if zh else 'Accuracy')+' | 5/5 | 5/5 | 5/5 | — |\n'
        block += '| '+('工具调用验收' if zh else 'Agent tool calls')+' | 13/13 | — | — | — |\n'
        return block
    return result, render


def cross_device(root, binary):
    history = read(OUT/'m5/comparison.json')
    result = dict(tag=TAG, matched={}, direct_archive={}, batches={})
    for suite in SUITES:
        path = root/'m5'/f'direct-{suite}.json'
        meta = read(root/'m5'/f'{suite}.resources.json')
        check(verify_resources(root/'m5', suite, meta, 'direct') == binary, 'M5 server changed')
        result['matched'][suite] = m5_validate(path, suite)
        check(meta['pairings'] == result['matched'][suite] and meta['tag'] == TAG, 'M5 plan changed')
        batches = read(path)['batches']
        version = 'round3' if suite == 'long128' else 'round5'
        previous = read(HERE.parent/version/'m5'/path.name)['batches']
        result['direct_archive'][suite] = dict(version=version, **pair(batches, previous))
        for key, b in batches.items():
            old = history['batches'][key]
            result['batches'][key] = dict(
                e2e=[b['wall_tps']]+[old[x]['wall_tps'] for x in M5_LABELS[1:]],
                ttft_ms=[b['median_ttft_s']*1000]+[old[x]['ttft_ms'] for x in M5_LABELS[1:]])

    def render(zh):
        rows = []

        def generation(title, keys, ttft=True):
            for metric, suffix in [('e2e',' E2E, tok/s'), ('ttft_ms',' TTFT, ms')]:
                if metric=='ttft_ms' and not ttft:
                    continue
                values = [median(result['batches'][k][metric][i] for k in keys) for i in range(4)]
                rows.append((title+suffix, values, metric=='e2e'))
        for k in ('llm/C1', 'sf/C1'):
            generation(k, [k])
        generation('Story ×3', [f'sf/story/{i}' for i in (1,2,3)])
        generation('Code Rename · 首次' if zh else 'Code Rename · first', ['sf/code/1'])
        generation('Code Rename · 缓存重复' if zh else 'Code Rename · cached repeat', ['sf/code/2'])
        for f in ('llm','sf'):
            for c in (2,4,8,16):
                k=f'{f}/C{c}'
                generation(k, [k], False)
        for key, (size, en, cn) in LONG.items():
            if key.endswith(('/cold','/reask')):
                title = size + (' 冷读' if zh else ' cold') if key.endswith('/cold') else (
                    size + (' 换问' if zh else ' changed question'))
                rows.append((title+' TTFT, ms', result['batches'][key]['ttft_ms'], False))
        return table(['场景' if zh else 'Workload', 'N1X Direct', 'N1X CUDA 8d73939', 'M5 MLX-8bit', 'M5 BF16 LL12',
                      '加速比（CUDA / 8-bit / BF16）' if zh else 'Speedup vs CUDA / 8-bit / BF16'], rows)
    return result, render


def step_metrics(root, artifacts):
    summary = {}
    lines = []
    for suite, title in (('paired','HTTP 单流'), ('portable','跨设备协议单流子集'), ('decode','进程内 Decode')):
        runs = [load(root/leg, suite) for leg in LEGS]
        field = 'suffix_accepted' if suite == 'decode' else 'suffix'
        fields = ('prompt_tokens', 'completion_tokens', 'output_sha256') + (
            ('key', 'finish_reason') if suite=='decode' else ('request_sha256', 'cached_tokens', 'finish'))
        if suite == 'decode':
            for leg in LEGS:
                doc = read(root/leg/'decode.json')
                check(doc['spec_tree_budget'] == (20 if leg.endswith('r5') else 12), leg)
            meta = [read(root/leg/'decode-trace.json') for leg in LEGS]
            binary = 'superfast-bench'
        else:
            meta = [read(root/leg/(suite+'.json'))['metadata'] for leg in LEGS]
            binary = 'superfast'
            expected = meta[0]['server_args'].copy()
            for m, leg in zip(meta, LEGS, strict=True):
                expected[expected.index('--spec')+1] = '20' if leg.endswith('r5') else '12'
                check(m['server_args'] == expected and not m['switches'], leg)
        hashes = [m['binary_sha256'] for m in meta]
        check(hashes == hashes[::-1] and len(set(hashes)) == 3, 'binary order')
        check(hashes[2] == artifacts[binary]['sha256'], 'wrong release binary')
        data = summary[suite] = {}
        lines += ['### '+title, '', '每格依次为 R4 / R5 / R6 的两次算术平均。末列给出后缀及复制路径接受的词元数。', '',
                  '| 场景 | E2E, tok/s | R6 相对 R5 | TTFT, ms | ms/步 | 词元/步 | 后缀及复制 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for name, row in runs[0].items():
            for run in runs:
                check(all(run[name][k] == row[k] for k in fields), f'input or output changed in {suite}/{name}')
                check(all(0 < run[name][k] < math.inf for k in METRICS), name)
            scores = data[name] = {version:{k:mean([runs[i][name][k], runs[-i-1][name][k]])
                                            for k in (*METRICS, field)}
                                   for i, version in enumerate(VERSIONS)}
            values = [' / '.join(f'{scores[v][k]:.2f}' for v in VERSIONS) for k in (*METRICS, field)]
            values.insert(1, f"{scores['r6']['e2e']/scores['r5']['e2e']-1:+.2%}")
            lines.append('| '+' | '.join([name, *values])+' |')
        lines.append('')
        if suite == 'paired':
            summary['order'] = [geometric_mean(r[k]['e2e'] for k in COLD) for r in runs]
            summary['geomean'] = [geometric_mean(data[k][v]['e2e'] for k in COLD) for v in VERSIONS]
            order = ' → '.join(f"{leg[-2:].upper()} {v:.2f}" for leg,v in zip(LEGS,summary['order'],strict=True))
            lines += [f'按时间顺序，八项首次请求几何平均为 {order} tok/s。', '']
    return summary, lines


def preflight(root):
    archived = root/'preflight'
    versions, _ = step_metrics(archived, read(archived/'validation.json')['artifacts'])
    reference = load(archived/'forward/r6', 'paired')
    scores = {}
    for run in read(archived/'planner.json')['runs']:
        rows = run['rows']
        check(set(rows) == set(COLD)-{'rename','refactor'}, 'probe workloads')
        for name, row in rows.items():
            for field in ('request_sha256', 'output_sha256', 'completion_tokens', 'prompt_tokens'):
                check(row[field] == reference[name][field], f'{name} probe mismatch')
        speed = geometric_mean(row['e2e'] for row in rows.values())
        check(math.isclose(speed, run['geomean']), 'probe mean')
        check(run['label'] not in scores, 'duplicate planner trial')
        scores[run['label']] = speed
    check(len(scores) == 11, 'incomplete planner trials')
    return dict(geomean=versions['geomean'], trials=scores)


def sweeps(root):
    lines = ['| 单变量或组合 | 全展开, tok/s | 滚动预取, tok/s |', '| --- | ---: | ---: |']
    results = {}
    for filename in ('sweep-unrolled.json','sweep.json'):
        doc = read(root/filename)
        runs = doc['runs']
        order = [run['mode'] for run in runs]
        check(len(order) == 12 and order == order[::-1] and len(set(order)) == 6, 'sweep order')
        for index in range(5):
            check(len({run['rows'][index]['ids_sha256'] for run in runs}) == 1, 'sweep token mismatch')
        for mode, value in doc['mean_tps'].items():
            rates = []
            for run in runs:
                if run['mode'] == mode:
                    rates.append(1000*sum(r['completion_tokens']-1 for r in run['rows']) /
                                 sum(r['decode_ms'] for r in run['rows']))
            check(math.isclose(mean(rates), value), mode)
            results.setdefault(mode, []).append(value)
    for mode, rates in results.items():
        lines.append('| '+mode+' | '+' | '.join(f'{v:.2f}' for v in rates)+' |')
    return lines


def update(path, key, generated, save):
    start, end = '<!-- round6-'+key+' -->', '<!-- /round6-'+key+' -->'
    old = path.read_text()
    check(old.count(start) == old.count(end) == 1, path)
    new = old.split(start)[0]+start+'\n\n'+generated.strip()+'\n\n'+end+old.split(end)[1]
    if save:
        path.write_text(new)
    else:
        check(old == new, f'stale {key} table in {path.name}')


def report(root, save):
    p, paired_table = paired(root)
    m, m5_table = cross_device(root, p['binary'])
    print('Cold C1 geomean, tok/s (Direct, CUDA, Basalt)', p['geomean'])
    if root.resolve() != HERE:
        check(not save, 'only archived measurements can update the READMEs')
        print(paired_table(False), m5_table(False))
        return
    flags = read(root/'compatibility.json')
    check(len(flags['server_names']) == 79 and not flags['missing_server_names'] and
          len(flags['openapi_paths']) == 28 and flags['binary_sha256'] == p['binary'], 'coverage or binary')
    artifacts = read(root/'validation.json')['artifacts']
    check(len(artifacts) == 10 and artifacts['superfast']['sha256'] == p['binary'], 'audited binaries')
    check(artifacts['superfast-bench']['sha256'] == read(root/'decode-trace.json')['binary_sha256'],
          'different tested decoder binary')
    steps, lines = step_metrics(root, artifacts)
    result = dict(paired=p, m5=m, steps=steps, preflight=preflight(root))
    final = load(root, 'decode')
    before = load(root/'forward/r6', 'decode')
    for name, row in final.items():
        check(all(row[k] == before[name][k] for k in ['key','completion_tokens','output_sha256']), name)
    a,b,c = steps['geomean']
    d,u,t = p['geomean']
    summary = (f'正反序单流复测中，R4、R5、R6 的八项几何平均依次为 **{a:.2f}、{b:.2f}、{c:.2f} tok/s**。'
               f'R6 相对 R5 为 **{c/b-1:+.2%}**，相对 R4 为 **{c/a-1:+.2%}**。\n\n'
               f'独立的 137 请求 HTTP 套件测得 **{d:.2f} tok/s**，为历史 CUDA Graph 的 {d/u:.3f} 倍、'
               f'Basalt 0.10.0 的 {d/t:.3f} 倍。两次归档 CUDA 运行均有 137/137 条输出散列与本次相同。'
               '确定性题 5/5，工具调用 13/13。'
               f"Basalt 的 {p['matched']['basalt']['same_prompt_tokens']}/137 项输入词元数相同，"
               f"仅 {p['matched']['basalt']['same_output_sha256']}/137 项输出散列相同，作为同请求性能对照。")
    matches = sum(v['exact_output_matches'] for v in m['direct_archive'].values())
    summary += (f"\n\nM5 协议三套件与同机 Direct 归档共 {matches}/80 项输出散列一致。"
                "portable 和 C=16 对照 R5，long128 对照 R3。"
                "跨硬件和量化方式只要求相同请求及生成长度协议。")
    update(ROOT/'docs/round6.md', 'summary', summary, save)
    update(ROOT/'docs/round6.md', 'sweeps', '\n'.join(sweeps(root)), save)
    lines += ['### 并发吞吐与首词延迟', '',
              '| 并发 | Direct E2E, tok/s | TTFT 中位数, ms | CUDA E2E, tok/s | Basalt E2E, tok/s |',
              '| ---: | ---: | ---: | ---: | ---: |']
    for concurrency, values in p['concurrency'].items():
        direct,cuda,baseline = values['e2e']
        lines.append(f"| {concurrency} | {direct:.2f} | {values['ttft_ms']:.2f} | {cuda:.2f} | {baseline:.2f} |")
    lines += ['', '### M5 Max 同协议对比', '', m5_table(True)]
    update(ROOT/'docs/round6.md', 'detail', '\n'.join(lines), save)
    for zh in (False, True):
        path = ROOT/('README.zh-CN.md' if zh else 'README.md')
        update(path, 'paired', paired_table(zh), save)
        update(path, 'm5', m5_table(zh), save)
    if save:
        write(root/'comparison.json',result)
    else:
        check(read(root/'comparison.json') == result, 'stale comparison.json')
    print('Checked 137 HTTP and 80 M5 requests, 5 accuracy checks, 13 tool checks and six passes over 23 step traces.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=HERE)
    cli.add_argument('--write', action='store_true')
    args=cli.parse_args()
    report(args.out, args.write)
