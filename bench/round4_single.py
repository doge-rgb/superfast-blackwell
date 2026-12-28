#!/usr/bin/env python3
"""Single-stream subsets of paired_1m and portable, including server step timings."""
import argparse
import hashlib
import os
import statistics
import subprocess
import time
from pathlib import Path

import bench_compare as http
import bench_1m_vs_basalt as paired
from round3_paired import CORE, algorithm_check
from round3_server import ALIAS, M5, ROOT, WORK, check, maps, read, server, write
from validate_direct import cases, encode


def request(base, body):
    r = http.stream_chat_completion(base, ALIAS, body['messages'], max_tokens=body['max_tokens'],
                                    reasoning_effort=None, strict_usage=True, extra_body=body, timeout=600)
    check(r.ok and r.completion_tokens>1, r.error)
    t = r.server_timings
    steps = t['decode_steps']
    check(steps > 0 and (not body.get('ignore_eos') or r.completion_tokens==body['max_tokens']), t)
    return dict(request_sha256=hashlib.sha256(encode(body)).hexdigest(),
                output_sha256=paired.digest([r.reasoning_content, r.content]), prompt_tokens=r.prompt_tokens,
                cached_tokens=r.cached_tokens, completion_tokens=r.completion_tokens, finish=r.finish_reason,
                e2e=r.e2e_tok_s, ttft_ms=r.ttft_ms, total_ms=r.total_ms, steps=steps,
                ms_per_step=t['predicted_ms']/steps, tokens_per_step=(r.completion_tokens-1)/steps,
                df=t['dflash2_accepted'], suffix=t['suffix_accepted'])


def decode_trace(path, binary):
    ids = []
    for line in (path/'decode.log').read_text().splitlines():
        if line.startswith('[sf-ids] '):
            key, *tokens = line.split()[1:]
            ids.append(dict(key=key, count=len(tokens),
                            sha256=hashlib.sha256(' '.join(tokens).encode()).hexdigest()))
    rows = read(path/'decode.json')['single_stream_decode']
    check(len(rows)==5 and all(r['ok'] for r in rows), 'Incomplete in-process fixtures')
    check([t['count'] for t in ids] == [r['completion_tokens'] for r in rows], 'Incomplete tokens')
    return dict(binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), ids=ids)


def decode(args):
    binary = args.binary.with_name(args.binary.name + '-bench')
    subprocess.run([ROOT/'scripts/gpu_guard.sh','check'], check=True)
    cmd = [binary, '--suites','decode','--spec',str(args.spec),'--spec-chain',str(args.chain),
           '--no-two-block-df','--json-out',args.out/'decode.json']
    libs = set()
    with (args.out/'decode.log').open('w') as log:
        child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, SF_TRACE_TOKEN_IDS='1'))
        try:
            end = time.monotonic() + 300
            while child.poll() is None:
                if time.monotonic() > end:
                    raise TimeoutError(binary)
                try:
                    libs.update(maps(child.pid))
                except (ProcessLookupError, FileNotFoundError):
                    break
                time.sleep(.25)
            check(child.wait(timeout=10)==0, 'Decode benchmark failed')
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    check(libs and not any('libcuda' in l or 'libnvidia' in l for l in libs), sorted(libs))
    write(args.out/'decode-trace.json', dict(decode_trace(args.out, binary), libs=sorted(libs)))


def run(args, suite):
    flags = read(M5/'blackwell-resources.json')['server_args']
    flags[flags.index('--spec')+1] = str(args.spec)
    flags[flags.index('--spec-chain')+1] = str(args.chain)
    rows = {}
    with server('r4-'+args.out.name+'-'+suite, binary=args.binary, flags=flags) as (base, meta, _):
        inputs = []
        if suite == 'paired':
            paired.request(base,[paired.user('Write one sentence about the ocean.')],8)
            for name,messages,limit,cold in CORE:
                body = dict(model=ALIAS, messages=messages, max_tokens=limit, temperature=0.0, stream=True,
                            stream_options={'include_usage':True}, reasoning_effort='high' if name=='reasoning' else 'none')
                if name!='reasoning':
                    body.update(paired.THINK_OFF)
                inputs.append((name,body,cold))
        else:
            ref = read(M5/'blackwell-portable.json')['batches']
            for name, (body,) in cases(read(args.fixture), 'portable'):
                check(hashlib.sha256(encode(body)).hexdigest()==ref[name]['requests'][0]['request_sha256'], name)
                inputs.append((name,body,False))
        if args.accuracy_only:
            inputs.clear()
        for name,body,cold in inputs:
            v = request(base,body)
            check(not cold or not v['cached_tokens'], name)
            rows[name] = v
            print(name, *(round(v[k],3) for k in ('e2e','ttft_ms','ms_per_step','tokens_per_step')),flush=True)
        if suite=='paired':
            if rows:
                print('geomean', statistics.geometric_mean(rows[name]['e2e'] for name in paired.COLD),flush=True)
            if args.accuracy:
                original = http._validate_coding_answer
                try:
                    http._validate_coding_answer = algorithm_check
                    checks = http.run_accuracy_suite(base,ALIAS,4.37,
                        fixed_needle_prompt=http.build_needle_prompt(16700,chars_per_token=4.37),
                        extra_body=paired.THINK_OFF)
                finally:
                    http._validate_coding_answer = original
                scores = [{k:r[k] for k in ('check','passed','prompt_tokens','completion_tokens')} for r in checks]
                write(args.out/'accuracy.json', scores)
                print('accuracy',scores,flush=True)
    if rows:
        write(args.out/(suite+'.json'),dict(metadata=meta,rows=rows))
    else:
        write(args.out/'accuracy-run.json',meta)
    if args.accuracy and suite=='paired':
        check(len(scores)==5 and all(r['passed'] for r in scores), 'accuracy failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--binary',type=Path,default=ROOT/'bin/superfast')
    parser.add_argument('--fixture',type=Path,default=WORK/'superfast/tests/golden/m5_horizontal_prompts.json')
    parser.add_argument('--spec',type=int,default=12)
    parser.add_argument('--chain',type=int,default=31)
    parser.add_argument('--accuracy',action='store_true')
    parser.add_argument('--accuracy-only', action='store_true')
    parser.add_argument('--suite',choices=['portable','paired','decode'],action='append')
    args=parser.parse_args()
    if args.accuracy_only:
        args.accuracy = True
        args.suite = ['paired']
    args.out.mkdir(parents=True, exist_ok=True)
    for suite in args.suite or ['paired','portable']:
        if suite == 'decode':
            decode(args)
        else:
            run(args,suite)
