"""Interleave paired on/off measurements of streaming Q6, 48-CTA router and MoE PDL."""
import argparse
from pathlib import Path
from statistics import mean
import hashlib
import os
import subprocess

from round3_server import ROOT, check, write, read
WORK=ROOT/'build/codex_collab/r6/sweep'
BINARY=ROOT/'bin/superfast-bench'
cases={k:dict(SF_Q6_STREAM=str(q),SF_ROUTER_48=str(r),SF_MOE_PDL=str(p))
       for k,q,r,p in [('base',0,0,0),('q2048',1,0,0),('q4096',2,0,0),('router',0,1,0),('pdl',0,0,1),('all',3,1,1)]}


def run(i,mode):
    subprocess.run([ROOT/'scripts/gpu_guard.sh','check'],check=True)
    args=[BINARY,'--suites','decode','--spec','12','--spec-chain','31',
          '--decode-scale','.20','--json-out',WORK/'decode.json']
    env=dict(os.environ,SF_TRACE_TOKEN_IDS='1')
    for k in ('SF_MOE_DUO','SF_ADAPTIVE_VOCAB','SF_STEP_TRACE','SF_HYBRID_MTP'):
        env.pop(k,None)
    env['SF_ADAPTIVE_VOCAB']='0'  # Pin the wide draft head used for kernel selection.
    log=WORK/f'{i}.log'
    with log.open('w') as f:
        subprocess.run(args,stdout=f,stderr=f,env=dict(env,**cases[mode]),check=True,timeout=180)
    rows=read(WORK/'decode.json')['single_stream_decode']
    ids=[x.split()[2:] for x in log.read_text().splitlines() if x.startswith('[sf-ids] ')]
    check(len(ids)==len(rows)==5,'missing trace')
    for r,t in zip(rows,ids,strict=True):
        check(r['ok'] and r['completion_tokens']==len(t),'invalid run')
        r['ids_sha256']=hashlib.sha256(' '.join(t).encode()).hexdigest()
    speed=sum(r['completion_tokens']-1 for r in rows)*1000/sum(r['decode_ms'] for r in rows)
    print(mode,round(speed,3),[r['decode_steps'] for r in rows],flush=True)
    return dict(mode=mode,decode_tps=speed,rows=rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=WORK/'sweep.json')
    args=cli.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    order=list(cases)+list(reversed(cases))
    runs=[run(i,k) for i,k in enumerate(order)]
    check(all(len(set(r['rows'][i]['ids_sha256'] for r in runs))==1 for i in range(5)), 'token mismatch')
    write(args.out,
          dict(binary_sha256=hashlib.sha256(BINARY.read_bytes()).hexdigest(),decode_scale=.20,
               mean_tps={k:mean(r['decode_tps'] for r in runs if r['mode']==k) for k in cases}, runs=runs))
