"""Interleave paired on/off measurements of exact grouped MoE and draft vocabulary."""
from pathlib import Path
from statistics import geometric_mean, mean
import hashlib
import json
import os
import subprocess

from round3_server import ROOT, check, write, read
WORK=ROOT/'build/codex_collab/r5/sweep'
BINARY=ROOT/'bin/superfast-bench'
WORK.mkdir(exist_ok=True,parents=True)
cases={'paired':{'SF_MOE_DUO':'1'},'adaptive_vocab':{'SF_ADAPTIVE_VOCAB':'1'},'default':{},'fixed':{}}


def run(i,mode):
    subprocess.run([ROOT/'scripts/gpu_guard.sh','check'],check=True)
    args=[BINARY,'--suites','decode','--spec','12' if mode=='fixed' else '20','--spec-chain','31',
          '--decode-scale','.25','--json-out',WORK/'decode.json']
    env=dict(os.environ,SF_TRACE_TOKEN_IDS='1')
    for k in ('SF_MOE_DUO','SF_ADAPTIVE_VOCAB','SF_STEP_TRACE','SF_HYBRID_MTP'):
        env.pop(k,None)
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
    order=['default','paired','paired','default','adaptive_vocab','fixed','fixed','adaptive_vocab']
    runs=[run(i,k) for i,k in enumerate(order)]
    check(all(len(set(r['rows'][i]['ids_sha256'] for r in runs))==1 for i in range(5)), 'token mismatch')
    write(ROOT/'bench/results/round5/sweep.json',
          dict(binary_sha256=hashlib.sha256(BINARY.read_bytes()).hexdigest(),decode_scale=.25,
               mean_tps={k:mean(r['decode_tps'] for r in runs if r['mode']==k) for k in cases}, runs=runs))
