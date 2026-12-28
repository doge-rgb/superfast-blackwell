#!/usr/bin/env python3
"""Re-run the paired_1m short workloads and C1..64, then five accuracy checks, in AB/BA order.

A is Direct and B is the CUDA reference. The Basalt comparison uses only
the archived Basalt 0.10.0 result. Does not start or read a Basalt checkout.
"""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
from statistics import mean

import bench_1m_vs_basalt as suite
import bench_compare
import report_1m
from round3_server import M5, OUT, ROOT, check, read, server, write

BASELINE = ROOT/'bench/results/paired_1m/comparison.json'
LEGS = {'ab-direct':'direct', 'ab-cuda':'cuda', 'ba-cuda':'cuda', 'ba-direct':'direct'}
# Keep the original order, warm-up, EOS behavior and token budgets of paired_1m.
# The separate M5 client covers document workloads.
CORE = [row for row in suite.serial_cases() if row[0].removesuffix('_repeat') in suite.COLD]
NAMES = [name for name, *_ in CORE]
ORIGINAL_CHECK = bench_compare._validate_coding_answer


def algorithm_check(answer):
    # Check the generated source before using the archived six-vector validator.
    # Only standalone string/dict algorithms are expected for this fixed task.
    try:
        tree = ast.parse(bench_compare._extract_python_code(answer))
    except SyntaxError as e:
        return False, str(e)
    if (len(tree.body)!=1 or not isinstance(tree.body[0], ast.FunctionDef)
            or tree.body[0].name!='longest_unique_sublen' or tree.body[0].decorator_list):
        return False, 'Expected a single standalone function'
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal,ast.ClassDef)):
            return False, 'Unexpected statement in the generated solution'
        if isinstance(node, ast.Attribute) and node.attr not in {'get','add','remove','discard','pop','clear'}:
            return False, 'Unexpected method in the generated solution'
        if isinstance(node, ast.Call) and not (isinstance(node.func,ast.Attribute)
                or (isinstance(node.func,ast.Name) and node.func.id in
                    {'max','min','len','set','dict','list','range','enumerate','ord'})):
            return False, 'Unexpected call in the generated solution'
    return ORIGINAL_CHECK(answer)


def validate(run):
    return report_1m.validate(run, NAMES, suite.CLIENTS, suite.CONTEXT)


def one(out, leg, *, flags=None):
    output = out/f'{leg}.json'
    partial = output.with_suffix('.partial.json')
    check(not output.exists() and not partial.exists(), f'Previous result for {leg} exists in {out}')
    with server(leg, LEGS[leg], sample=True, flags=flags) as (base, meta, log):
        result = dict(name='superfast', model=read(M5/'blackwell-resources.json')['model'],
                      slots=64, ready_s=meta['health_s'], health=meta['health'], flags=meta['server_args'])
        suite.request(base, [suite.user('Write one sentence about the ocean.')], 8)
        result.update(single={},batch={})
        for name, messages, limit, cold in CORE:
            row = result['single'][name] = suite.request(base, messages, limit, name=='reasoning')
            check(not cold or not row['cached_tokens'], f'Unexpected prefix cache hit on {name}')
            print(f"{leg} {name} {row['e2e_tps']:.2f} E2E {row['decode_tps']:.2f} decode",flush=True)
            write(partial,result)
        for c in suite.CLIENTS:
            row = result['batch'][str(c)] = suite.batch(base,c)
            print(f"{leg} C={c} {row['wall_tps']:.2f} wall {row['sum_e2e_tps']:.2f} sum E2E",flush=True)
            write(partial,result)
        bench_compare._validate_coding_answer = algorithm_check
        try:
            tests = bench_compare.run_accuracy_suite(base,suite.ALIAS,4.37,
                       fixed_needle_prompt=bench_compare.build_needle_prompt(16700,chars_per_token=4.37),
                       extra_body=suite.THINK_OFF)
        finally:
            bench_compare._validate_coding_answer = ORIGINAL_CHECK
        result['accuracy'] = [{k:r[k] for k in ('check','passed','prompt_tokens','completion_tokens')}
                              for r in tests]
        for row in tests:
            if not row['passed']:
                print(row['check'],row['detail'],flush=True)
        print(f"{leg} {sum(r['passed'] for r in tests)}/{len(tests)} accuracy",flush=True)
    write(out/f'{leg}.samples.json',meta.pop('samples'))
    result.update(leg=leg, metadata=meta, peak_gib=max(meta['peaks'].values()),
                  **{'peak_'+k:v for k,v in meta['peaks'].items()})
    result.update(report_1m.cold_summary(result,suite.COLD))
    validate(result)
    write(output, result)
    partial.unlink()
    print(f"{leg} geomean {result['geomean_e2e']:.3f} tok/s", flush=True)


def aggregate(runs):
    def avg(f):
        return mean(f(run) for run in runs)
    def metrics(group, name, keys):
        return {key:avg(lambda r:r[group][name][key]) for key in keys}
    return dict(ready_s=avg(lambda r:r['ready_s']), peak_gib=avg(lambda r:r['peak_gib']),
                geomean_e2e=avg(lambda r:r['geomean_e2e']), aggregate_e2e=avg(lambda r:r['aggregate_e2e']),
                single={name:metrics('single',name,['ttft_ms','e2e_tps','decode_tps','prefill_tps'])
                        for name in NAMES},
                batch={str(c):metrics('batch',str(c),['wall_tps','sum_e2e_tps','sum_tps'])
                       for c in suite.CLIENTS})


def compare(out):
    basalt = read(BASELINE)['runs']['basalt_multi']
    basalt = dict(basalt, single={k:basalt['single'][k] for k in NAMES})
    runs = {leg:read(out/f'{leg}.json') for leg in LEGS}
    summary = dict(order=list(LEGS), baseline='archived Basalt 0.10.0, paired_1m/comparison.json',
                   accuracy={}, pairs={}, means={}, speedups={})
    for backend in ['direct','cuda']:
        subset = [run for leg,run in runs.items() if LEGS[leg]==backend]
        check(len({r['metadata']['binary_sha256'] for r in subset})==1, f'{backend} binary changed')
        check(subset[0]['metadata']['switches']==subset[1]['metadata']['switches'], 'switches changed')
        summary['means'][backend] = aggregate(subset)
    summary['means']['basalt'] = aggregate([basalt])
    for leg,run in runs.items():
        check(run['leg']==leg and run['metadata']['backend']==LEGS[leg], f'wrong leg {leg}')
        summary['accuracy'][leg] = sum(r['passed'] for r in run['accuracy'])
        counts = report_1m.compare(validate(run), validate(basalt))
        check(counts['same_prompt_tokens']==counts['requests'], counts)
        summary['pairs'][leg+'_vs_basalt'] = counts
    for p in ('ab-', 'ba-'):
        x,y = runs[p+'direct'],runs[p+'cuda']
        summary['pairs'][p+'direct_vs_cuda'] = report_1m.compare(validate(x),validate(y))
    for other in ['cuda','basalt']:
        a,b=[summary['means'][k] for k in ('direct',other)]
        rates = {key:a[key]/b[key] for key in ('geomean_e2e','aggregate_e2e')}
        rates['startup'] = b['ready_s']/a['ready_s']
        rates['batch'] = {c:a['batch'][c]['wall_tps']/b['batch'][c]['wall_tps'] for c in a['batch']}
        rates['single'] = {name:a['single'][name]['e2e_tps']/b['single'][name]['e2e_tps'] for name in NAMES}
        summary['speedups'][other] = rates
    write(out/'comparison.json',summary)
    print('AB/BA accuracy',summary['accuracy'])
    print('AB/BA output matches',summary['pairs'])
    for other,data in summary['speedups'].items():
        print(f"Direct vs {other}, E2E geomean ratio {data['geomean_e2e']:.3f}, C1..64 {data['batch']}")
    check(all(v==5 for v in summary['accuracy'].values()), 'accuracy failure, see per-run files')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--leg',choices=LEGS,action='append',help='Run only this leg, may repeat')
    parser.add_argument('--out',type=Path,default=OUT/'paired')
    parser.add_argument('--compare',action='store_true',help='Offline summary from four completed legs')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if not args.compare:
        for leg in args.leg or LEGS:
            one(args.out,leg)
    if args.compare or not args.leg:
        compare(args.out)


if __name__=='__main__':
    main()
