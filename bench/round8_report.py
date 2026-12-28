#!/usr/bin/env python3
"""Verify R7/R8/R8/R7 and the Round 8 official suites offline. Only --write updates the tables."""
import argparse
from pathlib import Path
import re
from statistics import geometric_mean, mean, median

from bench_1m_vs_basalt import CLIENTS, COLD
from report_1m import compare
from report_m5_horizontal import LONG
from round3_m5 import SUITES
from round3_paired import NAMES, validate
from round3_report import table, verify_resources
from round3_server import M5, ROOT, check, read, write
from round4_report import METRICS, load
from round7_report import M5_REFS, changed, cross_device as r7_cross_device, measurements, paired
from round7_run import R6, check_public
from round8_audit import FORBIDDEN, NAMES as BINARIES, runtime_maps
from round8_run import CHAIN, HERE, LEGS, R7, SPEC
from validate_m5_horizontal import pair, read_run


def step_metrics(root):
    for leg in LEGS:
        for path in (root/leg).glob('*.json'):
            check_public(read(path), path.name)
        libs = read(root/leg/'decode-trace.json')['libs']
        check(libs and not any(FORBIDDEN.search(lib) for lib in libs), f'{leg} decode libraries')
    old = read(R7/'validation.json')['artifacts']
    new = {'superfast':read(root/'forward/r8/paired.json')['metadata']['binary_sha256'],
           'superfast-bench':read(root/'forward/r8/decode-trace.json')['binary_sha256']}
    check(all(re.fullmatch('[0-9a-f]{64}', sha) and sha != old[name]['sha256']
              for name, sha in new.items()), 'expected two different builds')
    times = [read(root/leg/f'{s}.json')['metadata']['started_utc'] for leg in LEGS for s in ('paired','portable')]
    check(times == sorted(set(times)), 'out-of-order ABBA session')
    summary = dict(legs=list(LEGS), binaries=new, spec=SPEC, chain=CHAIN, different_outputs={})
    for suite in ('paired', 'portable', 'decode'):
        exe = 'superfast-bench' if suite == 'decode' else 'superfast'
        runs = [measurements(root/leg, suite, old[exe]['sha256'] if leg.endswith('r7') else new[exe], CHAIN)
                for leg in LEGS]
        ref = runs[0]
        summary['different_outputs'][suite] = {
            leg:changed(f'{leg} {suite} vs forward/r7', ref, run.values(), ref.values())
            for leg,run in zip(LEGS,runs,strict=True)}
        fields = (*METRICS, 'suffix_accepted' if suite == 'decode' else 'suffix')
        detail = summary[suite] = {}
        for name in ref:
            detail[name] = {version:{key:mean((runs[i][name][key], runs[-i-1][name][key])) for key in fields}
                            for i,version in enumerate(('r7','r8'))}
        if suite == 'paired':
            summary['order'] = [geometric_mean(r[k]['e2e'] for k in COLD) for r in runs]
            summary['geomean'] = [geometric_mean(detail[k][v]['e2e'] for k in COLD) for v in ('r7','r8')]
            nonedit = [k for k in COLD if k not in ('rename', 'refactor')]
            check(len(nonedit) == 6, 'non-edit workload set')
            summary['nonedit'] = [geometric_mean(detail[k][v]['e2e'] for k in nonedit) for v in ('r7', 'r8')]
            a,b = summary['geomean']
            print('ABBA cold C1 geomeans, tok/s', summary['order'])
            print(f'Cold C1 from two-pass workload means, R7 {a:.3f}, R8 {b:.3f} ({b/a-1:+.2%})')
    check(not any(diff for suite in summary['different_outputs'].values() for diff in suite.values()),
          'candidate output changed during ABBA')
    print('Matched all four sets of 23 output digests. Non-edit E2E geomeans', summary['nonedit'])
    if (root/'abba.json').exists():
        check(read(root/'abba.json') == summary, 'stale ABBA summary')
    return summary


def archives(root, p, m, final):
    # The shared official validators already compare against R6. Keep its
    # chain-31 samples separate from the chain-63 comparison and all live legs.
    http = validate(read(root/'ab-direct.json'))
    old_http = validate(read(R7/'ab-direct.json'))
    counts = compare(http, old_http)
    check(counts['same_prompt_tokens'] == len(http), 'R7 prompt tokens changed')
    labels = NAMES + [f'C{c}[{i}]' for c in CLIENTS for i in range(c)]
    counts['different_outputs'] = changed('HTTP vs archived R7', labels, http, old_http)
    m5 = {}
    for suite in SUITES:
        path = f'm5/direct-{suite}.json'
        current, old = [read_run(base/path, suite, 'dflash2-tree') for base in (root, R7)]
        m5[suite] = pair(current, old)
        names = [f'{key}[{i}]' for key, row in current.items() for i in range(len(row['requests']))]
        rows = [[r for batch in run.values() for r in batch['requests']] for run in (current, old)]
        m5[suite]['different_outputs'] = changed(f'{suite} vs archived R7', names, *rows)
    result = {}
    for src, chain, stats, batches in ((R6, 31, p['matched'].pop('r6'), m.pop('direct_archive')),
                                       (R7, CHAIN, counts, m5)):
        run = read(src/'ab-direct.json')
        old = load(src, 'decode')
        drift = changed('Final decode vs '+src.name, old, final.values(), old.values())
        result[src.name] = dict(spec=SPEC, chain=chain, paired=stats, m5=batches,
                                cold_geomean=run['geomean_e2e'], decode_different_outputs=drift,
                                wall_tps={k:r['wall_tps'] for k,r in run['batch'].items()})
    return result


def verification(root, sha):
    validation = read(root/'validation.json')
    artifacts = validation['artifacts']
    check(set(artifacts) == set(BINARIES) and artifacts['superfast']['sha256'] == sha, 'binary audit')
    check(validation['arch'] == 'sm_121a' and validation['abi'] == 8 and validation['entries'] > 0
          and validation['arguments'] > 0 and validation['resources'], 'image inventory')
    for name, row in artifacts.items():
        check(re.fullmatch('[0-9a-f]{64}', row['sha256']) and row['needed'] and
              not any(FORBIDDEN.search(k) for k in row['needed']), f'{name} dependencies')
        if name.startswith('superfast'):
            check(re.fullmatch('[0-9a-f]{64}', row['link_map_sha256']), f'{name} link map')
    check(runtime_maps(root, artifacts) == validation['runtime_maps'], 'stale process maps')
    compat, old = [read(base/'compatibility.json') for base in (root, R7)]
    check(compat['binary_sha256'] == sha and not compat['missing_server_names']
          and compat['server_names'] == old['server_names'] and len(compat['server_names']) == 79
          and compat['openapi_paths'] == old['openapi_paths'] and len(compat['openapi_paths']) == 28,
          'different server flags, OpenAPI paths or binary')
    return artifacts


def cross_device(root, sha):
    result, _ = r7_cross_device(root, sha)
    startup, peaks_rss = {}, {}
    for suite, (tree, _, _) in SUITES.items():
        r_dir = read(root/'m5'/f'{suite}.resources.json')
        verify_resources(root/'m5', suite, r_dir, 'direct')
        r_cu = read(M5/'blackwell-resources.json')[suite]
        r_q8 = read(M5/'m5_max_128g_q8'/f'q8_{suite}.resources.json')
        r_bf = read(M5/'m5_max_128g'/f'{tree}.resources.json')
        startup[suite] = [r_dir['health_s'], r_cu['health_s'], r_q8['health_s'], r_bf['health_s']]
        peaks_rss[suite] = [
            r_dir['peaks']['rss_gib'],
            r_cu['peak_rss_gib'],
            max(s['rss'] for s in r_q8['samples']) / 2**30,
            max(s['rss'] for s in r_bf['samples']) / 2**30,
        ]
        runs = [read(p)['batches'] for p in (
            root/'m5'/f'direct-{suite}.json',
            M5/f'blackwell-{suite}.json',
            M5/'m5_max_128g_q8'/f'q8_{suite}.json',
            M5/'m5_max_128g'/f'{tree}.json',
        )]
        for key in runs[0]:
            if key.endswith('/cold'):
                result['batches'][key]['prefill_tps'] = [
                    run[key]['requests'][0]['prompt_tokens'] / run[key]['requests'][0]['ttft_s']
                    for run in runs
                ]
    result['startup_s'] = startup
    result['peak_rss_gib'] = peaks_rss

    def render(zh):
        rows = [
            ('启动至就绪 (portable), s' if zh else 'Startup to ready (portable), s', startup['portable'], False),
            ('峰值进程 RSS (portable), GiB' if zh else 'Peak process RSS (portable), GiB', peaks_rss['portable'], False),
        ]
        def generation(title, keys, ttft=True):
            for metric, suffix in [('e2e', ' E2E, tok/s'), ('ttft_ms', ' TTFT, ms')]:
                if metric == 'ttft_ms' and not ttft:
                    continue
                values = [median(result['batches'][k][metric][i] for k in keys) for i in range(4)]
                rows.append((title + suffix, values, metric == 'e2e'))

        for k in ('llm/C1', 'sf/C1'):
            generation(k, [k])
        rows.append(('Story · 首次 TTFT, ms' if zh else 'Story · first TTFT, ms',
                     result['batches']['sf/story/1']['ttft_ms'], False))
        generation('Story ×3', [f'sf/story/{i}' for i in (1, 2, 3)])
        generation('Code Rename · 首次' if zh else 'Code Rename · first', ['sf/code/1'])
        generation('Code Rename · 缓存重复' if zh else 'Code Rename · cached repeat', ['sf/code/2'])
        for f in ('llm', 'sf'):
            for c in (2, 4, 8, 16):
                k = f'{f}/C{c}'
                generation(k, [k], True)
        for key, (size, en, cn) in LONG.items():
            if key in ('sf/cache/change_1', 'sf/cache/change_2'):
                continue
            label = f'{size} {cn if zh else en}'
            if key == 'sf/29300@30000/reask':
                label = f'{size} ' + ('换问' if zh else 'changed question')
            rows.append((label + ' TTFT, ms', result['batches'][key]['ttft_ms'], False))
            if key.endswith('/cold'):
                rows.append((size + (' 冷读预填充, tok/s' if zh else ' cold prefill, tok/s'),
                             result['batches'][key]['prefill_tps'], True))
        headers = [
            '场景' if zh else 'Workload',
            'N1X Zero-CUDA',
            'N1X CUDA 8d73939',
            'M5 MLX-8bit',
            'M5 BF16 LL12',
            'Zero-CUDA 加速比（CUDA / 8-bit / BF16）' if zh else 'Zero-CUDA Speedup (CUDA / 8-bit / BF16)',
        ]
        block = table(headers, rows)
        matches = [sum(r[name]['exact_output_matches'] for r in result['matched'].values()) for name in M5_REFS]
        label = '与 Zero-CUDA 输出一致' if zh else 'Outputs matching Zero-CUDA'
        return block + f'| {label} | — | ' + ' | '.join(f'{n}/80' for n in matches) + ' | — |\n'
    return result, render


def readmes(first, second, save):
    pending = {}
    for zh in (False, True):
        path = ROOT/('README.zh-CN.md' if zh else 'README.md')
        source = text = path.read_text()
        for key, render in [('paired', first), ('m5', second)]:
            start, end = f'<!-- round8-{key} -->', f'<!-- /round8-{key} -->'
            if save and start not in text:
                for marker in (start, end):
                    text = text.replace(marker.replace('round8','round7'), marker)
            check(text.count(start) == text.count(end) == 1 and text.index(start) < text.index(end),
                  f'bad {key} markers in {path.name}')
            text = text.split(start)[0] + start + '\n\n' + render(zh) + '\n' + end + text.split(end)[1]
        if save:
            pending[path] = text
        else:
            check(source == text, f'stale tables in {path.name}')
    for path, text in pending.items():
        path.write_text(text)


def report(root, save):
    archived = root.resolve() == HERE
    check(archived or not save, 'only archived runs can update the README tables')
    for path in root.rglob('*.json'):
        check_public(read(path), path.name)
    p, first = paired(root)
    m, second = cross_device(root, p['binary'])
    print('Cold C1 geomean, tok/s (Direct, CUDA, Basalt)', p['geomean'])
    steps = step_metrics(root) if archived or any((root/leg).exists() for leg in LEGS) else None
    if archived:
        artifacts = verification(root, p['binary'])
        check(all(artifacts[k]['sha256'] == v for k,v in steps['binaries'].items()), 'wrong ABBA executables')
    bench = read(root/'decode-trace.json')['binary_sha256']
    if steps:
        check(steps['binaries'] == {'superfast':p['binary'], 'superfast-bench':bench}, 'ABBA build drift')
    final = measurements(root, 'decode', bench, CHAIN)
    history = archives(root, p, m, final)
    print('HTTP output matches', {k:v['same_output_sha256'] for k,v in p['matched'].items()})
    for name, stats in history.items():
        matches = sum(v['exact_output_matches'] for v in stats['m5'].values())
        print(f"Archived {name} output matches, HTTP {stats['paired']['same_output_sha256']}/137, M5 {matches}/80")
    if not archived:
        print(first(False), second(False))
        return
    result = dict(paired=p, m5=m, steps=steps, archives=history)
    if not save:
        check(read(root/'comparison.json') == result, 'stale comparison.json')
    readmes(first, second, save)
    if save:
        write(root/'abba.json', steps)
        write(root/'comparison.json', result)
    print('Checked 137 HTTP requests, 80 M5 requests, 5 accuracy tests, 13 tool checks and four 23-case passes.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=HERE)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--write', action='store_true')
    mode.add_argument('--steps-only', action='store_true', help='verify just the four ABBA passes')
    args = cli.parse_args()
    if args.steps_only:
        step_metrics(args.out)
    else:
        report(args.out, args.write)
