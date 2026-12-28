#!/usr/bin/env python3
"""Verify Round 7 offline, compare raw samples and render both README tables."""
import argparse
import math
from pathlib import Path
import re
from statistics import geometric_mean, mean, median

import report_1m
from bench_1m_vs_basalt import CLIENTS, COLD
from report_m5_horizontal import LONG
from round3_m5 import SUITES, validate as m5_validate
from round3_paired import BASELINE, NAMES, aggregate, validate
from round3_report import table, verify_resources
from round3_server import M5, OUT, ROOT, TAG, check, read, write
from round3_tools import TESTS
from round4_report import METRICS, load
from round5_report import NAMES_ZH
from round7_audit import FORBIDDEN, NAMES as BINARIES, runtime_maps
from round7_run import HERE, LEGS, R6, check_public, flags
from validate_m5_horizontal import pair, read_run

CUDA = ('ab-cuda', 'ba-cuda')
M5_REFS = ('cuda_8d73939', 'q8_e0869b1', 'bf16_a7a6226')


def server(meta, sha, chain=63):
    health = meta['health']
    check(meta['binary_sha256'] == sha and meta['backend'] == 'direct' and
          meta['server_args'] == flags(12, chain) and not meta['switches'], 'server settings')
    check(health['loaded'] and health['max_context'] == 1048576 and health['max_running'] == 64 and
          health['kv_capacity_tokens'] == 1077248 and health['kv_pages_total'] == 16832, 'KV pool')
    check(meta['libs'] and not any(FORBIDDEN.search(lib) for lib in meta['libs']), 'mapped libraries')


def changed(label, names, rows, refs):
    different = [name for name, x, y in zip(names, rows, refs, strict=True)
                 if x['output_sha256'] != y['output_sha256']]
    if different:
        print(f'{label} differing outputs ({len(different)})', ', '.join(different))
    return different


def paired(root):
    direct = read(root/'ab-direct.json')
    meta = direct['metadata']
    sha = verify_resources(root, 'ab-direct', meta, 'direct')
    server(meta, sha)
    check(direct['flags'] == meta['server_args'] and direct['health'] == meta['health']
          and direct['peak_gib'] == max(meta['peaks'].values())
          and direct['ready_s'] == meta['health_s'], 'startup, memory or flags')
    tools = read(root/'tools-direct.json')
    server(tools['metadata'], sha)
    check(set(tools['checks']) == set(TESTS) and len(TESTS) == 13 and
          all(r['passed'] is True and 0 < r['seconds'] < math.inf for r in tools['checks'].values()), 'tools')
    basalt = read(BASELINE)['runs']['basalt_multi']
    refs = {name:read(OUT/'paired'/f'{name}.json') for name in CUDA}
    refs['basalt'] = dict(basalt, single={k:basalt['single'][k] for k in NAMES})
    refs['r6'] = read(R6/'ab-direct.json')
    for name in CUDA:
        verify_resources(OUT/'paired', name, refs[name]['metadata'], 'cuda')
    requests = validate(direct)
    labels = NAMES + [f'C{c}[{i}]' for c in CLIENTS for i in range(c)]
    check(len(requests) == len(labels) == 137, 'incomplete HTTP suite')
    accuracy = [r['check'] for r in refs['r6']['accuracy']]
    for doc in (direct, *refs.values()):
        check([r['check'] for r in doc['accuracy']] == accuracy and len(set(accuracy)) == 5
              and all(r['passed'] is True for r in doc['accuracy']), 'accuracy')
        check(math.isclose(doc['geomean_e2e'], report_1m.cold_summary(doc,COLD)['geomean_e2e']),
              'incorrect cold geomean')
    matched = {}
    for name, ref in refs.items():
        rows = validate(ref)
        stats = matched[name] = report_1m.compare(requests, rows)
        check(stats['same_prompt_tokens'] == len(requests), f'{name} prompt tokens changed')
        if name != 'basalt':
            stats['different_outputs'] = changed(name, labels, requests, rows)
    samples = [direct, aggregate([refs[k] for k in CUDA]), aggregate([refs['basalt']])]
    result = dict(binary=sha, matched=matched, accuracy=len(accuracy), tools=len(TESTS),
                  geomean=[r['geomean_e2e'] for r in samples], concurrency={})
    def steps(rows):
        check(all(x['steps'] > 0 and x['completion_tokens'] > 1 for x in rows), 'missing step counts')
        return dict(ttft_ms=median(x['ttft_ms'] for x in rows),
                    ms_per_step=median(x['decode_ms']/x['steps'] for x in rows),
                    tokens_per_step=median((x['completion_tokens']-1)/x['steps'] for x in rows))

    result['single'] = {k:dict(**steps([r]), e2e=r['e2e_tps']) for k,r in direct['single'].items()}
    for c in map(str, CLIENTS):
        result['concurrency'][c] = dict(**steps(direct['batch'][c]['requests']),
                                        e2e=[r['batch'][c]['wall_tps'] for r in samples])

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
        cuda = ', '.join(f"{matched[name]['same_output_sha256']}/137" for name in CUDA)
        label = '与 Direct 输出一致' if zh else 'Outputs matching Direct'
        return block + f"| {label} | — | {cuda} | {matched['basalt']['same_output_sha256']}/137 | — |\n"
    return result, render


def cross_device(root, sha):
    result = dict(tag=TAG, matched={}, direct_archive={}, batches={})
    for suite, (tree, _, _) in SUITES.items():
        path = root/'m5'/f'direct-{suite}.json'
        meta = read(root/'m5'/f'{suite}.resources.json')
        server(meta, sha)
        verify_resources(root/'m5', suite, meta, 'direct')
        result['matched'][suite] = m5_validate(path, suite)
        check(meta['pairings'] == result['matched'][suite] and meta['tag'] == TAG, 'M5 plan changed')
        batches = read(path)['batches']
        previous = read_run(R6/'m5'/path.name, suite, 'dflash2-tree')
        archive = result['direct_archive'][suite] = dict(version='round6', **pair(batches, previous))
        names = [f'{key}[{i}]' for key, row in batches.items() for i in range(len(row['requests']))]
        current, old = [[r for row in doc.values() for r in row['requests']] for doc in (batches, previous)]
        archive['different_outputs'] = changed(f'M5 {suite} vs R6', names, current, old)
        # m5_validate has checked the workload and statistics of all three raw references.
        runs = [batches] + [read(p)['batches'] for p in (
            M5/f'blackwell-{suite}.json', M5/'m5_max_128g_q8'/f'q8_{suite}.json', M5/'m5_max_128g'/f'{tree}.json')]
        for key in batches:
            result['batches'][key] = dict(e2e=[run[key]['wall_tps'] for run in runs],
                                          ttft_ms=[run[key]['median_ttft_s']*1000 for run in runs])
    check(len(result['batches']) == 28 and sum(r['request_sha256_matches']
          for r in result['direct_archive'].values()) == 80, 'incomplete M5 suite')

    def render(zh):
        rows = []
        def generation(title, keys, ttft=True):
            for metric, suffix in [('e2e',' E2E, tok/s'), ('ttft_ms',' TTFT, ms')]:
                if metric == 'ttft_ms' and not ttft:
                    continue
                values = [median(result['batches'][k][metric][i] for k in keys) for i in range(4)]
                rows.append((title+suffix, values, metric == 'e2e'))
        for k in ('llm/C1', 'sf/C1'):
            generation(k, [k])
        generation('Story ×3', [f'sf/story/{i}' for i in (1,2,3)])
        generation('Code Rename · 首次' if zh else 'Code Rename · first', ['sf/code/1'])
        generation('Code Rename · 缓存重复' if zh else 'Code Rename · cached repeat', ['sf/code/2'])
        for f in ('llm','sf'):
            for c in (2,4,8,16):
                k = f'{f}/C{c}'
                generation(k, [k], False)
        for key, (size, _, _) in LONG.items():
            if key.endswith(('/cold','/reask')):
                title = size + (' 冷读' if zh else ' cold') if key.endswith('/cold') else (
                    size + (' 换问' if zh else ' changed question'))
                rows.append((title+' TTFT, ms', result['batches'][key]['ttft_ms'], False))
        block = table(['场景' if zh else 'Workload', 'N1X Direct', 'N1X CUDA 8d73939', 'M5 MLX-8bit', 'M5 BF16 LL12',
                       '加速比（CUDA / 8-bit / BF16）' if zh else 'Speedup vs CUDA / 8-bit / BF16'], rows)
        matches = [sum(r[name]['exact_output_matches'] for r in result['matched'].values()) for name in M5_REFS]
        label = '与 Direct 输出一致' if zh else 'Outputs matching Direct'
        return block + f'| {label} | — | ' + ' | '.join(f'{n}/80' for n in matches) + ' | — |\n'
    return result, render


def measurements(path, suite, sha, chain):
    rows = load(path, suite)
    decode = suite == 'decode'
    if decode:
        trace = read(path/'decode-trace.json')
        doc = read(path/'decode.json')
        check(trace['binary_sha256'] == sha and trace['spec'] == doc['spec_tree_budget'] == 12
              and trace['chain'] == chain and not doc['allow_two_block_df'] and doc['kv_dtype'] == 'int8'
              and doc['drafter'] == 'hybrid' and trace['libs'], 'in-process settings')
    else:
        server(read(path/f'{suite}.json')['metadata'], sha, chain)
    ref = load(R6/'forward/r6', suite)
    check(list(rows) == list(ref), f'{suite} workload order changed')
    keys = ('key', 'prompt_tokens') if decode else ('request_sha256', 'prompt_tokens', 'cached_tokens')
    for name, row in rows.items():
        check(all(row[k] == ref[name][k] for k in keys), f'{suite}/{name} input changed')
        check(all(0 < row[k] < math.inf for k in METRICS) and re.fullmatch('[0-9a-f]{64}',row['output_sha256']),
              f'{suite}/{name} timings or digest')
        steps = row['decode_steps' if decode else 'steps']
        n = row['completion_tokens']
        check(steps > 0 and n > 1 and math.isclose(row['tokens_per_step'], (n-1)/steps), name)
        check(row['finish_reason' if decode else 'finish'] in ('length','stop'), f'{name} finish')
        if decode:
            check(math.isclose(row['ms_per_step']*steps, row['decode_ms'], abs_tol=.006), name)
        else:
            check(math.isclose(row['e2e'], 1000*n/row['total_ms']) and row['ttft_ms'] <= row['total_ms'], name)
    return rows


def step_metrics(root):
    old = read(R6/'validation.json')['artifacts']
    new = {'superfast':read(root/'forward/r7/paired.json')['metadata']['binary_sha256'],
           'superfast-bench':read(root/'forward/r7/decode-trace.json')['binary_sha256']}
    check(all(sha != old[name]['sha256'] for name, sha in new.items()), 'expected two different builds')
    times = [read(root/leg/f'{s}.json')['metadata']['started_utc'] for leg in LEGS for s in ('paired','portable')]
    check(times == sorted(set(times)), 'out-of-order ABBA session')
    summary = dict(legs=list(LEGS), binaries=new, different_outputs={})
    for suite in ('paired','portable','decode'):
        exe = 'superfast-bench' if suite == 'decode' else 'superfast'
        runs = [measurements(root/leg, suite, old[exe]['sha256'], 31) if leg.endswith('r6')
                else measurements(root/leg, suite, new[exe], 63) for leg in LEGS]
        ref = load(R6/'forward/r6', suite)
        summary['different_outputs'][suite] = {
            leg:changed(f'{leg} {suite} vs archived R6', ref, run.values(), ref.values())
            for leg,run in zip(LEGS,runs,strict=True)}
        detail = summary[suite] = {}
        fields = (*METRICS, 'suffix_accepted' if suite == 'decode' else 'suffix')
        for name in ref:
            detail[name] = {version:{key:mean((runs[i][name][key],runs[-i-1][name][key])) for key in fields}
                            for i,version in enumerate(('r6','r7'))}
        if suite == 'paired':
            summary['order'] = [geometric_mean(r[k]['e2e'] for k in COLD) for r in runs]
            summary['geomean'] = [geometric_mean(detail[k][v]['e2e'] for k in COLD) for v in ('r6','r7')]
            a,b = summary['geomean']
            print('ABBA cold C1 geomeans, tok/s', summary['order'])
            print(f'Cold C1 from two-pass workload means, R6 {a:.3f}, R7 {b:.3f} ({b/a-1:+.2%})')
    return summary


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
    compat = read(root/'compatibility.json')
    old = read(R6/'compatibility.json')
    check(compat['binary_sha256'] == sha and not compat['missing_server_names']
          and compat['server_names'] == old['server_names'] and len(compat['server_names']) == 79
          and compat['openapi_paths'] == old['openapi_paths'] and len(compat['openapi_paths']) == 28,
          'different server flags, OpenAPI paths or binary')
    if (root/'horizon.json').is_file():
        horizon = read(root/'horizon.json')
        check(set(horizon) == {'0', '1', '2'}, 'horizon settings')
        for mode, run in horizon.items():
            check(run['binary_sha256'] == sha and run['SF_DF_LONG'] == int(mode)
                  and run['spec'] == 12 and run['chain'] == 63, 'horizon build or settings')
            check(set(run['rows']) == {'python','long_code','structured_json_sql','reasoning','llm/C1'},
                  'horizon workload set')
            check(math.isclose(run['geomean'], geometric_mean(r['e2e'] for r in run['rows'].values())),
                  'horizon geomean')
            for name, row in run['rows'].items():
                ref = horizon['0']['rows'][name]
                check(all(row[k] == ref[k] for k in ('request_sha256','output_sha256','prompt_tokens'))
                      and row['cached_tokens'] == 0, f'horizon input or output drift in {name}')
    if (root/'heads.json').is_file():
        heads = read(root/'heads.json')
        check(heads['binary_sha256'] == artifacts['superfast-bench']['sha256'], 'draft head build')
        base = heads['runs'][0]['rows']
        for run in heads['runs']:
            rows = run['rows']
            check(len(rows) == len(base) == 5 and not run['changed_outputs'] and
                  all(a['ids_sha256'] == b['ids_sha256'] and a['key'] == b['key']
                      for a,b in zip(rows,base)), 'draft head token drift')
            tps = 1000*sum(r['completion_tokens']-1 for r in rows)/sum(r['decode_ms'] for r in rows)
            check(math.isclose(run['decode_tps'], tps), 'draft head speed')
    return artifacts


def readmes(paired_table, m5_table, save):
    pending = {}
    for zh in (False, True):
        path = ROOT/('README.zh-CN.md' if zh else 'README.md')
        source = text = path.read_text()
        for key, render in [('paired', paired_table), ('m5', m5_table)]:
            start, end = f'<!-- round7-{key} -->', f'<!-- /round7-{key} -->'
            if save and start not in text:
                for marker in (start, end):
                    text = text.replace(marker.replace('round7','round6'), marker)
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
    print('HTTP output matches', {k:v['same_output_sha256'] for k,v in p['matched'].items()})
    print('M5 protocol output matches vs R6', sum(v['exact_output_matches'] for v in m['direct_archive'].values()))
    if not archived:
        if (root/LEGS[0]).is_dir():
            step_metrics(root)
        print(first(False), second(False))
        return
    artifacts = verification(root, p['binary'])
    steps = step_metrics(root)
    check(all(artifacts[k]['sha256'] == v for k,v in steps['binaries'].items()), 'wrong ABBA executables')
    final = measurements(root, 'decode', artifacts['superfast-bench']['sha256'], 63)
    before = load(R6, 'decode')
    drift = changed('Final decode vs R6', before, final.values(), before.values())
    result = dict(paired=p, m5=m, steps=steps, decode_different_outputs=drift)
    if not save:
        check(read(root/'comparison.json') == result, 'stale comparison.json')
    readmes(first, second, save)
    if save:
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
