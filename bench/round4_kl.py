#!/usr/bin/env python3
"""Measure KL(P_two_term || P_variant) on fixed teacher-forced decode prefixes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT / 'build/nvrm_probe/r4'
WORK.mkdir(exist_ok=True, parents=True)
BUILD = ROOT / 'build/direct'
PROBE = WORK / 'round4_kl'
NAMES = 'story short_chat rename refactor python long_code structured_json_sql reasoning'.split()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--steps', type=int, default=24)
MODES = {'control': {}, 'duo': {'SF_MOE_DUO':'1'}, 'moe': {'SF_MOE_1TERM': '1'}, 'gate_up': {'SF_MOE_1TERM': '2'},
         'down': {'SF_MOE_1TERM': '3'}, 'dense': {'SF_DENSE_CACHE': '1'},
         'gdn': {'SF_DENSE_CACHE': '1', 'SF_DENSE_CACHE_GROUP': 'gdn'},
         'qsa': {'SF_DENSE_CACHE': '1', 'SF_DENSE_CACHE_GROUP': 'qsa'},
         'last4': {'SF_DENSE_CACHE': '1', 'SF_DENSE_CACHE_FIRST_LAYER': '36'}}
parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
parser.add_argument('--out', type=Path, default=WORK/'quality.json')
parser.add_argument('--build-only', action='store_true')
args = parser.parse_args()
if not 1 <= args.steps <= 512:
    parser.error('steps must be 1..512')
os.chdir(ROOT)
env = dict(os.environ, TMPDIR=str(WORK))
for key in ('SF_MOE_DUO','SF_MOE_1TERM','SF_DENSE_CACHE','SF_DENSE_CACHE_GROUP','SF_DENSE_CACHE_FIRST_LAYER',
            'SF_DISABLE_DENSE_CACHE','SF_DENSE_INT8_DECODE'):
    env.pop(key, None)
objects = [*BUILD.glob('src/vision/*.o'), *BUILD.glob('src/pack/*.o'), *BUILD.glob('kernels/gemm/*.o'), *BUILD.glob('kernels/attn/*.o'),
           *BUILD.glob('src/direct/*.o'), *BUILD.glob('src/engine/*.o'), BUILD/'src/frontend/tokenizer.o',
           BUILD/'generated/catalog.o', BUILD/'generated/image.o']
objects = sorted(x for x in objects if x.name != 'gumbel_sampler.cu.o')
subprocess.run(['g++', '-O3', '-std=c++20', '-mcpu=native', '-pthread', '-DSF_DIRECT=1',
                '-Iinclude', '-Isrc/engine', HERE/'round4_kl.cpp', *objects, '-o', PROBE], check=True, env=env)
if args.build_only:
    raise SystemExit(0)
if not env.get('SF_MODEL'):
    env['SF_MODEL'] = subprocess.check_output(['bash','-c','source scripts/env_cuda.sh; printf %s "$SF_MODEL"'], text=True)
if b'SF_MOE_1TERM' not in PROBE.read_bytes():
    parser.error('stale Direct objects. Run make -j8 all first.')
prompts = json.loads((ROOT/'bench/prompts_1m.json').read_bytes())
argv = [value for name in NAMES for value in (name, prompts[name])]
def measure(job, mode, ref):
    subprocess.run(['./scripts/gpu_guard.sh','check'], check=True)
    out = subprocess.check_output([PROBE, job, ref, str(args.steps), *argv],
                                  env=dict(env, **MODES[mode]), text=True)
    rows = {name: [] for name in NAMES}
    for line in out.splitlines():
        if not line.startswith('KLD '):
            continue
        _, name, step, teacher, pred, kl, same = line.split()
        if int(step) != len(rows[name]):
            raise ValueError('missing/duplicate step')
        rows[name].append(dict(step=int(step), teacher=int(teacher), argmax=int(pred),
                               kl_nats=float(kl), identical=bool(int(same))))
    return rows

def summary(rows):
    return {'n': len(rows), 'mean_kl_nats': statistics.fmean(r['kl_nats'] for r in rows),
            'max_kl_nats': max(r['kl_nats'] for r in rows),
            'argmax_equal': sum(r['argmax']==r['teacher'] for r in rows),
            'bitwise_equal': sum(r['identical'] for r in rows)}

report = dict(vocab=248320, metric='KL(P_two_term || P_variant), natural log, raw softmax T=1',
              probe_sha256=hashlib.sha256(PROBE.read_bytes()).hexdigest(),
              prompts='bench/prompts_1m.json', decoder='teacher-forced M=1, no prefix cache',
              steps_per_prompt=args.steps, modes={})
with tempfile.TemporaryDirectory(prefix='moe-kld-', dir=WORK) as work:
    ref = Path(work)/'reference.bin'
    measure('record', 'control', ref)
    if ref.stat().st_size != len(NAMES) * (1+args.steps) * 248320 * 4:
        raise ValueError('bad reference length')
    for mode in args.modes:
        rows = measure('compare', mode, ref)
        if any(len(v)!=args.steps+1 for v in rows.values()):
            raise ValueError('incomplete probe')
        decode = [r for seq in rows.values() for r in seq[1:]]
        report['modes'][mode] = dict(decode=summary(decode), prefill=summary([v[0] for v in rows.values()]),
                                     per_case={k:summary(v[1:]) for k,v in rows.items()}, rows=rows)
        print(mode, report['modes'][mode]['decode'], flush=True)
        if mode == 'control' and not all(r['identical'] for seq in rows.values() for r in seq):
            raise ValueError('Control replay was not bit-exact')
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
