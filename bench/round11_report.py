#!/usr/bin/env python3
"""Verify R10/R11/R11/R10 and the Round 11 official suites offline. Only --write updates the tables."""
import argparse
from pathlib import Path
import re
from statistics import geometric_mean, mean

from bench_1m_vs_basalt import CLIENTS, COLD
from report_1m import compare
from round3_m5 import SUITES
from round3_paired import NAMES, validate
from round10_report import cross_device
from round3_server import ROOT, check, read, write
from round4_report import METRICS, load
from round7_report import changed, measurements, paired
from round7_run import R6, check_public
from round11_audit import FORBIDDEN, NAMES as BINARIES, runtime_maps
from round11_run import CHAIN, HERE, LEGS, R10, SPEC, baseline, check_destination
from validate_m5_horizontal import pair, read_run


def step_metrics(root):
    for leg in LEGS:
        for path in (root/leg).glob('*.json'):
            check_public(read(path), path.name)
        libs = read(root/leg/'decode-trace.json')['libs']
        check(libs and not any(FORBIDDEN.search(lib) for lib in libs), f'{leg} decode libraries')
    old = baseline()
    new = {'superfast':read(root/'forward/r11/paired.json')['metadata']['binary_sha256'],
           'superfast-bench':read(root/'forward/r11/decode-trace.json')['binary_sha256']}
    check(all(re.fullmatch('[0-9a-f]{64}', sha) and sha != old[name]['sha256']
              for name, sha in new.items()), 'expected two different builds')
    times = [read(root/leg/f'{s}.json')['metadata']['started_utc'] for leg in LEGS for s in ('paired','portable')]
    check(times == sorted(set(times)), 'out-of-order ABBA session')
    summary = dict(legs=list(LEGS), binaries=new, spec=SPEC, chain=CHAIN, different_outputs={})
    for suite in ('paired', 'portable', 'decode'):
        exe = 'superfast-bench' if suite == 'decode' else 'superfast'
        runs = [measurements(root/leg, suite, old[exe]['sha256'] if leg.endswith('r10') else new[exe], CHAIN)
                for leg in LEGS]
        ref = measurements(R10/'forward/r10', suite, old[exe]['sha256'], CHAIN)
        check(all(list(run) == list(ref) for run in runs), f'{suite} workload changed')
        summary['different_outputs'][suite] = {
            leg:changed(f'{leg} {suite} vs archived R10', ref, run.values(), ref.values())
            for leg,run in zip(LEGS,runs,strict=True)}
        fields = (*METRICS, 'suffix_accepted' if suite == 'decode' else 'suffix')
        detail = summary[suite] = {}
        for name in ref:
            detail[name] = {version:{key:mean((runs[i][name][key], runs[-i-1][name][key])) for key in fields}
                            for i,version in enumerate(('r10','r11'))}
        if suite == 'paired':
            summary['order'] = [geometric_mean(r[k]['e2e'] for k in COLD) for r in runs]
            summary['geomean'] = [geometric_mean(detail[k][v]['e2e'] for k in COLD) for v in ('r10','r11')]
            nonedit = [k for k in COLD if k not in ('rename', 'refactor')]
            check(len(nonedit) == 6, 'non-edit workload set')
            summary['nonedit'] = [geometric_mean(detail[k][v]['e2e'] for k in nonedit) for v in ('r10', 'r11')]
            a,b = summary['geomean']
            print('ABBA cold C1 geomeans, tok/s', summary['order'])
            print(f'Cold C1 from two-pass workload means, R10 {a:.3f}, R11 {b:.3f} ({b/a-1:+.2%})')
    check(not any(diff for suite in summary['different_outputs'].values() for diff in suite.values()),
          'candidate output changed during ABBA')
    print('Matched all four sets of 23 output digests. Non-edit E2E geomeans', summary['nonedit'])
    if (root/'abba.json').exists():
        check(read(root/'abba.json') == summary, 'stale ABBA summary')
    return summary


def archives(root, p, m, final):
    http = validate(read(root/'ab-direct.json'))
    old_http = validate(read(R10/'ab-direct.json'))
    counts = compare(http, old_http)
    check(counts['same_prompt_tokens'] == len(http), 'R10 prompt tokens changed')
    labels = NAMES + [f'C{c}[{i}]' for c in CLIENTS for i in range(c)]
    counts['different_outputs'] = changed('HTTP vs archived R10', labels, http, old_http)
    m5 = {}
    for suite in SUITES:
        path = f'm5/direct-{suite}.json'
        current, old = [read_run(base/path, suite, 'dflash2-tree') for base in (root, R10)]
        m5[suite] = pair(current, old)
        names = [f'{key}[{i}]' for key, row in current.items() for i in range(len(row['requests']))]
        rows = [[r for batch in run.values() for r in batch['requests']] for run in (current, old)]
        m5[suite]['different_outputs'] = changed(f'{suite} vs archived R10', names, *rows)
    result = {}
    for src, chain, stats, batches in ((R6, 31, p['matched'].pop('r6'), m.pop('direct_archive')),
                                       (R10, CHAIN, counts, m5)):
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
    maps = runtime_maps(root, artifacts)
    check(len(maps) == 26 and maps == validation['runtime_maps'], 'incomplete or stale process maps')
    compat, old = [read(base/'compatibility.json') for base in (root, R10)]
    check(compat['binary_sha256'] == sha and not compat['missing_server_names']
          and compat['server_names'] == old['server_names'] and len(compat['server_names']) == 79
          and compat['openapi_paths'] == old['openapi_paths'] and len(compat['openapi_paths']) == 28,
          'different server flags, OpenAPI paths or binary')
    return artifacts


def readmes(first, second, save):
    pending = {}
    for zh in (False, True):
        path = ROOT/('README.zh-CN.md' if zh else 'README.md')
        source = text = path.read_text()
        for key, render in [('paired', first), ('m5', second)]:
            start, end = f'<!-- {key}-table -->', f'<!-- /{key}-table -->'
            if save and start not in text:
                for old_prefix in ('round11', 'round10'):
                    text = text.replace(f'<!-- {old_prefix}-{key} -->', start)
                    text = text.replace(f'<!-- /{old_prefix}-{key} -->', end)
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
    if save:
        check_destination(root)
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
        check(stats['paired']['same_output_sha256'] == stats['paired']['same_completion_tokens'] == 137
              and not stats['decode_different_outputs']
              and matches == 80
              and sum(v['request_sha256_matches'] for v in stats['m5'].values()) == 80,
              f'output or input drift vs {name}')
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
