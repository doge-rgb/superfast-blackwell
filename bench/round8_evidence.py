#!/usr/bin/env python3
"""Check the exploratory measurements independently of the release selection."""
import math
import re
from statistics import geometric_mean, mean
from round3_server import ROOT, check, read
from round7_run import check_public
from round8_sweep import MODES

HERE = ROOT/'bench/results/round8'


def series(name, count):
    doc = read(HERE/(name+'.json'))
    check_public(doc,name)
    rows = doc['runs']
    labels = [x['mode'] for x in rows]
    check(len(labels)==2*count and labels==labels[::-1] and len(set(labels))==count,
          f'{name} forward and reverse order')
    check(doc['spec']==12 and doc['chain']==63, name)
    if name == 'hints':
        check(len({r['binary_sha256'] for r in rows}) == count, 'expected four cache policy builds')
    for i,run in enumerate(rows):
        sha = run.get('binary_sha256',doc.get('binary_sha256'))
        check(sha and re.fullmatch('[a-f0-9]{64}',sha), 'missing binary digest')
        switches = {k:str(v) for k,v in MODES[run['mode']].items()}
        observed = doc['switches'][run['mode']] if 'switches' in doc else run['settings']
        check(switches == observed, f"{name} {run['mode']} settings")
        other = rows[-1-i]
        check(run.get('binary_sha256')==other.get('binary_sha256') and
              run.get('settings')==other.get('settings'), 'inconsistent replay')
        r = run['rows']
        ref = rows[0]['rows']
        if name == 'http':
            check(len(r)==8 and set(ref)==set(r), 'HTTP workload count')
            for n,v in r.items():
                check(v['cached_tokens']==0 and v['completion_tokens']<=doc['completion_cap'],n)
                check(all(v[k]==ref[n][k] for k in ['request_sha256','output_sha256','completion_tokens']), n)
                check(math.isclose(v['e2e'],1000*v['completion_tokens']/v['total_ms']), n)
                check(math.isclose(v['tokens_per_step'],(v['completion_tokens']-1)/v['steps']), n)
            score = geometric_mean(v['e2e'] for v in r.values())
            check(math.isclose(score,run['e2e']),name)
        else:
            check(run['hybrid_mtp'] and len(r)==5 and all(v['ok'] for v in r),'decode workload count')
            for v,b in zip(r,ref,strict=True):
                check(all(v[k]==b[k] for k in ['category','key','prompt_tokens','ids_sha256','completion_tokens']),
                      f"{name} token drift in {v['category']}")
            score = sum(v['completion_tokens']-1 for v in r)*1000/sum(v['decode_ms'] for v in r)
            check(math.isclose(score,run['decode_tps']),name)
    metric = 'e2e' if name=='http' else 'decode_tps'
    out = {r['mode']:[r[metric],rows[-1-i][metric]] for i,r in enumerate(rows[:count])}
    check({k:mean(v) for k,v in out.items()}==doc['mean_tps'],name+' means')
    return out


def main():
    http = series('http',14)
    for name, modes in [('sweep',series('sweep',15)),('hints',series('hints',4)),('http',http)]:
        print(name, {key:round(mean(vals),3) for key,vals in modes.items()})
    r7 = read(HERE.parent/'round7/validation.json')['artifacts']['superfast']['sha256']
    check(read(HERE/'http.json')['runs'][0]['binary_sha256']==r7, 'R7 reference server changed')
    bits = read(HERE/'bitwise.json')
    check(set(bits)=={'base','q6','hc','evict'} and all(b==bits['base'] for b in bits.values()),'output bits')
    check(all(bits['base'][k]['elements']>0 for k in ('q6','hc')), 'empty output')
    trace = read(HERE/'trace.json')
    check(set(trace) == {'trace0','trace1','trace2','trace3','trace-ref','trace-pack2','trace-defer',
                         'trace-shiftB','trace-both','trace-p50','trace-nomtp'}, 'trace modes')
    sweep = read(HERE/'sweep.json')
    check(all(r.get('binary_sha256', sweep.get('binary_sha256')) == trace['trace-ref']['binary_sha256']
              for r in sweep['runs']), 'trace executable')
    check_public(trace, 'trace')
    check_public(bits, 'bitwise')
    for k,v in trace.items():
        ref = trace['trace-ref' if '-' in k else 'trace0']
        check(len(v['ids']) == 5 and v['ids'] == ref['ids'] and v['binary_sha256'] == ref['binary_sha256'], k)
        cases = list(v['by_case'].values())
        check(len(cases) == 5 and v['median_ms'] == v['ms'], k)
        for key in ('tree_steps', 'root_only', 'steps'):
            check(v[key] == sum(c[key] for c in cases), k)
        for key in ('surviving', 'offered'):
            check(v[key] == [sum(col) for col in zip(*(c[key] for c in cases), strict=True)], k)
        check(v['df'][:4] == v['surviving'] and 0 <= v['walk'] <= v['mtp'][1], k)
        check(0<=v['mtp'][0]<=v['mtp'][1]<=v['df'][0] and sorted(v['df'], reverse=True)==v['df'], k)
    print('Verified 190 in-process decodes, 224 HTTP requests, FP32 hashes and trace token IDs.')


if __name__ == '__main__':
    main()
