#!/usr/bin/env python3
"""Real-model Direct vs CUDA validation. Run at repository root with both binaries built.

Use the frozen tests/golden/m5_horizontal_prompts.json from doge-rgb/superfast
at e0869b1. Each child serves only loopback. Token IDs go to private test logs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import threading
import time

MODEL = 'qwen4-35b-a3b'
HOST = '127.0.0.1'
CLOCK = time.perf_counter
STAGES = 'setup draft plan metadata verify deliver commit'.split()


def encode(body):
    return json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def cases(fixture, suite):
    def single(name, text=None):
        spec = fixture[name]
        messages = [{'role':'user', 'content': text or spec['prompt']}]
        return dict(fixture['sampling'], messages=messages, ignore_eos=spec['ignore_eos'],
                    max_tokens=spec['max_tokens'])

    if suite == 'c16':
        for name in ['llm', 'sf']:
            yield name + '/C16', [single(name, t) for t in fixture[name]['prompts'][:16]]
        return
    yield 'warmup', [single('warmup')]
    for name in ['story', 'code']:
        for i in range(fixture[name]['repeats']):
            yield f'sf/{name}/{i+1}', [single(name)]
    for name in ['llm', 'sf']:
        yield name + '/C1', [single(name, fixture[name]['prompts'][0])]


def request(port, body, barrier):
    client = http.client.HTTPConnection(HOST, port, timeout=180)
    content = []
    payload = encode(dict(body, model=MODEL))
    barrier.wait()
    t0 = CLOCK()
    first = last = usage = finish = None
    try:
        client.request('POST', '/v1/chat/completions', payload, {'Content-Type':'application/json'})
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(response.read(512))
        for line in response:
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                break
            event = json.loads(data)
            if 'error' in event:
                raise RuntimeError(event['error'])
            usage = event.get('usage') or usage
            for choice in event.get('choices', []):
                finish = choice.get('finish_reason') or finish
                delta = choice.get('delta', {})
                if delta.get('content') or delta.get('reasoning_content'):
                    last = CLOCK()
                    first = first or last
                    content.append(delta.get('content', '') or '')
        else:
            raise RuntimeError('Missing [DONE]')
        n = usage['completion_tokens']
        if not first or finish not in ('stop','length') or (body['ignore_eos'] and n!=body['max_tokens']):
            raise RuntimeError((finish,usage))
        return dict(count=n, prompt=usage['prompt_tokens'], finish=finish, ttft_ms=(first-t0)*1000,
                    text_sha256=hashlib.sha256(''.join(content).encode()).hexdigest(),
                    decode=(n-1)/(last-first) if last>first else 0)
    finally:
        client.close()


def run(args, label):
    out = args.out
    binary = Path('bin/cuda-ref' if label=='cuda' else 'bin')/'superfast'
    subprocess.run(['./scripts/gpu_guard.sh','check'],check=True)
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    argv = [binary,'serve','--host',HOST,'--port',str(port),'--kv','int8',
            '--max-context','1048576','--kv-pool-tokens','1048576','--max-running','64',
            '--drafter','hybrid','--spec','12','--spec-chain','31','--no-two-block-df',
            '--vram-reserve-mib','24576','--fit-max-tokens']
    env = dict(os.environ, SF_TRACE_TOKEN_IDS='1', CUDA_CACHE_DISABLE='1')
    if args.profile:
        env['SF_STEP_TRACE']='1'
    log = out/(label+'.log')
    results = {}
    def save():
        (out/(label+'.json')).write_text(json.dumps(results,indent=2))
    with log.open('w') as f:
        start = CLOCK()
        child = subprocess.Popen(argv,env=env,stdout=f,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None and CLOCK()-start<150:
                c = http.client.HTTPConnection(HOST,port,timeout=1)
                try:
                    c.request('GET','/health')
                    response = c.getresponse()
                    health = json.load(response)
                    if response.status==200 and health['loaded']:
                        break
                except OSError:
                    pass
                finally:
                    c.close()
                time.sleep(.01)
            else:
                raise RuntimeError('server did not load, see '+str(log))
            results.update(health=health, cold_s=CLOCK()-start)
            print(label,results,flush=True)
            assert health['max_context']==1048576 and health['kv_capacity_tokens']>=1048576
            baseline = json.loads(Path('bench/results/m5_horizontal/blackwell-'+args.suite+'.json').read_text())
            fixture = json.loads(args.fixture.read_text())
            for name, batch in cases(fixture,args.suite):
                expected = baseline['batches'][name]['requests']
                hashes = [hashlib.sha256(encode(req)).hexdigest() for req in batch]
                assert hashes==[req['request_sha256'] for req in expected],name
                maps = Path(f'/proc/{child.pid}/maps').read_text()
                libs = sorted({line.split(None, 5)[5] for line in maps.splitlines() if '.so' in line})
                (out/(label+'.libs')).write_text('\n'.join(libs)+'\n')
                if label=='direct' and any('libcuda' in s or 'libnvidia' in s for s in libs):
                    raise RuntimeError(libs)
                offset = log.stat().st_size
                times = []
                barrier = threading.Barrier(len(batch),action=lambda:times.append(CLOCK()),timeout=30)
                with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                    rows = list(pool.map(lambda req: request(port,req,barrier), batch))
                    elapsed = CLOCK()-times[0]
                with log.open('rb') as source:
                    source.seek(offset)
                    part = source.read().decode(errors='replace').splitlines()
                ids = sorted(line.split()[1:] for line in part if line.startswith('[sf-ids] '))
                assert len(ids)==len(rows) and sorted(len(x)-1 for x in ids)==sorted(r['count'] for r in rows)
                steps = [list(map(float,line.split()[1:])) for line in part if line.startswith('[sf-step] ')]
                stages = dict(zip(STAGES,map(statistics.mean,zip(*(s[3:] for s in steps)))))
                rate = sum(r['count'] for r in rows)/elapsed
                results[name] = dict(rows=rows,wall_s=elapsed,e2e=rate,requests=hashes,ids=ids,
                                     mean_step_ms=stages,steps=len(steps))
                print(label,name,round(rate,2),[r['count'] for r in rows],stages,flush=True)
                save()
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                    raise
            if child.returncode:
                raise RuntimeError((binary,child.returncode))


def in_process(args, label):
    binary = Path('bin/cuda-ref' if label == 'cuda' else 'bin') / 'superfast-bench'
    log = args.out / (label + '.log')
    report = args.out / (label + '.bench.json')
    libs = set()
    argv = [binary, '--suites', 'decode,concurrent', '--concurrencies', '16',
            '--concurrent-tokens', '32', '--decode-scale', '.10', '--spec', '12',
            '--spec-chain', '31', '--json-out', report]
    subprocess.run(['./scripts/gpu_guard.sh', 'check'], check=True)
    env = dict(os.environ, SF_TRACE_TOKEN_IDS='1', CUDA_CACHE_DISABLE='1')
    with log.open('w') as f:
        child = subprocess.Popen(argv, env=env, stdout=f, stderr=subprocess.STDOUT)
        start = CLOCK()
        try:
            while child.poll() is None:
                if CLOCK() - start > 240:
                    raise TimeoutError(binary)
                try:
                    maps = Path(f'/proc/{child.pid}/maps').read_text()
                except (FileNotFoundError, ProcessLookupError):
                    break
                libs.update(line.split(None, 5)[5] for line in maps.splitlines() if '.so' in line)
                time.sleep(.25)
            if child.wait(timeout=10):
                raise RuntimeError(f'{binary} failed, see {log}')
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    (args.out / (label+'.libs')).write_text('\n'.join(sorted(libs))+'\n')
    if not libs or (label == 'direct' and any('libcuda' in s or 'libnvidia' in s for s in libs)):
        raise RuntimeError(libs)
    result = json.loads(report.read_text())
    rows = result['single_stream_decode']
    batch, = result['concurrent_decode']
    ids = sorted(line.split()[1:] for line in log.read_text().splitlines() if line.startswith('[sf-ids] '))
    count = sum(r['completion_tokens'] for r in rows) + batch['total_completion_tokens']
    if (not rows or not all(r['ok'] for r in rows) or batch['ok_streams'] != 16 or
            batch['failed_streams'] or len(ids) != len(rows) + 16 or sum(len(row)-1 for row in ids) != count):
        raise RuntimeError(f'incomplete benchmark, see {log}')
    data = {'bench': dict(ids=ids, requests=[row[0] for row in ids], e2e=batch['aggregate_e2e_tok_s'])}
    (args.out/(label+'.json')).write_text(json.dumps(data, indent=2))
    print(label, len(ids), 'requests', count, 'tokens', batch['aggregate_e2e_tok_s'], 'C16 tok/s')


def compare(out):
    a,b=[json.loads((out/(label+'.json')).read_text()) for label in ['direct','cuda']]
    result={}
    for name in a:
        if name in ('health','cold_s'):
            continue
        x,y=a[name],b[name]
        assert x['requests']==y['requests']
        if 'rows' in x:
            for u, v in zip(x['rows'], y['rows'], strict=True):
                assert (u['prompt'], u['count'], u['finish'], u['text_sha256']) == (
                    v['prompt'], v['count'], v['finish'], v['text_sha256']), name
        diffs=[]
        for i,(p,q) in enumerate(zip(x['ids'],y['ids'],strict=True)):
            if p!=q:
                first=next((j for j,(s,t) in enumerate(zip(p,q)) if s!=t),min(len(p),len(q)))
                diffs.append([i,first-1])
        print(name,'direct',round(x['e2e'],2),'cuda',round(y['e2e'],2),'differences',diffs)
        result[name]=dict(direct=x['e2e'],cuda=y['e2e'],differences=diffs,
                          tokens=sum(len(t)-1 for t in x['ids']), requests=len(x['ids']))
    (out/'compare.json').write_text(json.dumps(result,indent=2))
    if any(v['differences'] for v in result.values()):
        raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture',type=Path,nargs='?')
    parser.add_argument('out',type=Path)
    parser.add_argument('--suite',choices=['portable','c16','bench'],default='portable')
    parser.add_argument('--mode',choices=['direct','cuda','both','compare'],default='both')
    parser.add_argument('--profile',action='store_true')
    args=parser.parse_args()
    if not __debug__:
        parser.error('validation requires Python assertions')
    if args.suite != 'bench' and args.fixture is None and args.mode != 'compare':
        parser.error('HTTP runs require the M5 fixture')
    if args.suite == 'bench' and args.profile:
        parser.error('use the portable or c16 suite for step profiling')
    args.out.mkdir(parents=True,exist_ok=True)
    for label in ['direct','cuda']:
        if args.mode in ('both',label):
            if args.suite == 'bench':
                in_process(args, label)
            else:
                run(args, label)
    if args.mode in ('both','compare'):
        compare(args.out)
