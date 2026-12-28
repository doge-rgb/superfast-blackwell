#!/usr/bin/env python3
"""Run the saved local Round 8 prototypes in forward and reverse order.

Only "final" uses the production binary. The other cases require the original
experimental builds or R7 snapshot. For the public data use round8_evidence.py.
"""
import argparse
import hashlib
import os
from pathlib import Path
from statistics import geometric_mean, mean
import tempfile

import round3_server
import round4_single as single
import round7_sweep as decode
from round7_run import check_public, flags, FIXTURES, clean_env
from round3_server import ROOT, check, read, write

D = ROOT/'build/codex_collab/r8'
MODES = dict(ref={}, shiftA=dict(SF_SHIFT=1), shiftB=dict(SF_SHIFT=2), p50=dict(SF_P1=2),
             p75=dict(SF_P1=3), both=dict(SF_SHIFT=1, SF_P1=2),
             pack1=dict(SF_MTP_PACK=1), pack2=dict(SF_MTP_PACK=2), pack3=dict(SF_MTP_PACK=3),
             stripes=dict(SF_MTP_SPLITS=16), gating=dict(SF_GATE_MTP=1),
             compact_shift=dict(SF_MTP_PACK=2, SF_MTP_SPLITS=16, SF_SHIFT=2),
             compact_p1=dict(SF_MTP_PACK=2, SF_MTP_SPLITS=16, SF_P1=2),
             compact_both=dict(SF_MTP_PACK=2, SF_MTP_SPLITS=16, SF_SHIFT=2, SF_P1=2),
             defer=dict(SF_DEFER=1), prior=dict(SF_FLOOR=1), floor4=dict(SF_FLOOR=4),
             floor5=dict(SF_FLOOR=5), nomtp=dict(SF_MTP_QUARTERS=0))
MODES.update({k:{} for k in ('r7','q6','hc','evict','final')})
BUILDS = dict(r7=D.parent/'r7-ref', final=ROOT/'bin', **{k:D/k for k in ('q6','hc','evict')})


def prompts(fixture, limit):
    for name, messages, n, _ in single.CORE:
        if name not in ('short_chat','python','structured_json_sql','long_code','reasoning'):
            continue
        body = dict(model=single.ALIAS, messages=messages, max_tokens=min(n, limit), temperature=0.0,
                    stream=True, stream_options={'include_usage':True},
                    reasoning_effort='high' if name=='reasoning' else 'none')
        if name!='reasoning':
            body.update(single.paired.THINK_OFF)
        yield name, body
    for name, (body,) in single.cases(read(fixture), 'portable'):
        if name in ('sf/story/1','llm/C1','sf/C1'):
            yield name, dict(body, max_tokens=min(limit,body['max_tokens']))


def http(args, directory, i, mode, switches):
    os.environ.clear()
    os.environ.update(dict(args.env, **switches))
    round3_server.WORK = directory
    binary = BUILDS.get(mode,D/'base')/'superfast'
    rows = {}
    with single.server('measure-'+str(i), binary=binary, flags=flags(12,63)) as (base,meta,_):
        single.paired.request(base,[single.paired.user('Write one sentence about the ocean.')],8)
        for name,body in prompts(args.reference/'tests/golden/m5_horizontal_prompts.json',args.limit):
            rows[name] = single.request(base,body)
            check(rows[name]['cached_tokens']==0, name)
    check(len(rows)==8, 'expected eight tasks')
    geo = geometric_mean(r['e2e'] for r in rows.values())
    print(mode, round(geo,2), [r['steps'] for r in rows.values()], flush=True)
    return dict(mode=mode, binary_sha256=meta['binary_sha256'], started_utc=meta['started_utc'],
                rows=rows, e2e=geo)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--http',action='store_true')
    ap.add_argument('--limit',type=int,default=160,help='cap HTTP completion tokens')
    ap.add_argument('--reference',type=Path,default=FIXTURES/'superfast')
    ap.add_argument('--decode-scale',type=float,default=.125)
    ap.add_argument('cases',nargs='+',choices=MODES)
    args=ap.parse_args()
    if len(set(args.cases)) != len(args.cases) or args.limit <= 1 or not 0 < args.decode_scale <= 1:
        ap.error('use distinct cases, at least two tokens and a decode scale in (0, 1]')
    for mode in args.cases:
        path = BUILDS.get(mode, D/'base')/('superfast' if args.http else 'superfast-bench')
        if not path.is_file():
            ap.error(f'missing {mode} executable {path.relative_to(ROOT)}. '
                     'Use round8_evidence.py to check the archived data.')
    args.spec, args.chain, args.hybrid_mtp = 12,63,False
    args.env=clean_env()
    check(not args.out.exists(), 'use a fresh output')
    args.out.parent.mkdir(exist_ok=True,parents=True)
    D.mkdir(exist_ok=True,parents=True)
    scratch=Path(tempfile.mkdtemp(prefix='sweep-',dir=D))
    print('Logs',scratch.relative_to(ROOT),flush=True)
    runs=[]
    metric='e2e' if args.http else 'decode_tps'
    for i,mode in enumerate(args.cases+args.cases[::-1]):
        switches={k:str(v) for k,v in MODES[mode].items()}
        if args.http:
            row=http(args,scratch,i,mode,switches)
            if i:
                for key,item in row['rows'].items():
                    ref=runs[0]['rows'][key]
                    check(item['request_sha256']==ref['request_sha256'], 'request drift')
                    check(item['output_sha256']==ref['output_sha256'], f'output drift {mode} {key}')
        else:
            args.binary=BUILDS.get(mode,D/'base')/'superfast-bench'
            sha=hashlib.sha256(args.binary.read_bytes()).hexdigest()
            row=decode.run(args,scratch/str(i),mode,switches,sha)
            row['binary_sha256']=sha
            if i:
                check(not decode.differences(row['rows'],runs[0]['rows']), f'output drift {mode}')
        row['settings']=switches
        runs.append(row)
        write(scratch/'partial.json',runs)
    data=dict(spec=12,chain=63,runs=runs,metric=metric,mean_tps={
        mode:mean(r[metric] for r in runs if r['mode']==mode) for mode in args.cases})
    data['completion_cap' if args.http else 'decode_scale']=args.limit if args.http else args.decode_scale
    check_public(data, args.out.name)
    write(args.out,data)
    print(data['mean_tps'])


if __name__=='__main__':
    main()
