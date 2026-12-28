"""One-process-at-a-time N1X loopback benchmark server and measurement helpers."""
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time

import bench_compare as http_bench

ROOT = Path(__file__).resolve().parents[1]
M5 = ROOT / 'bench/results/m5_horizontal'
OUT = ROOT / 'bench/results/round3'
WORK = ROOT / 'build/codex_collab/r3/bench'
ALIAS = 'qwen4-35b-a3b'
HOST = '127.0.0.1'
CLOCK = time.perf_counter
TAG = 'm5-1227-1448'


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def maps(pid):
    lines = Path(f'/proc/{pid}/maps').read_text().splitlines()
    return sorted({line.split(None, 5)[5] for line in lines if '.so' in line})


def sampler(child, start, initial, samples, done):
    while not done.is_set():
        try:
            rss = float(Path(f'/proc/{child.pid}/status').read_text().split('VmRSS:')[1].split()[0]) / 2**20
            delta = initial - http_bench.read_mem_available_gib()
            gpu = sum(r['gpu_mib'] / 1024 for r in http_bench.query_gpu_compute_processes()
                      if r['pid'] == child.pid)
            samples.append([CLOCK() - start, rss, gpu, delta])
        except (OSError, IndexError):
            return
        done.wait(.25)


@contextmanager
def server(label, backend='direct', *, sample=False, trace=False, binary=None, flags=None):
    """Start one process, poll until loaded, check physical 1M KV capacity and mapped libraries."""
    check(backend in ('direct', 'cuda'), backend)
    binary = binary or ROOT / ('bin/superfast' if backend == 'direct' else 'bin/cuda-ref/superfast')
    flags = flags or read(M5/'blackwell-resources.json')['server_args']
    meta = dict(backend=backend, binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                server_args=flags, started_utc=http_bench.utc_timestamp())
    WORK.mkdir(parents=True, exist_ok=True)
    log = WORK / (label + '.log')
    subprocess.run([ROOT/'scripts/gpu_guard.sh', 'check'], check=True)
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    base = f'http://{HOST}:{port}'
    cmd = [binary, 'serve', '--host', HOST, '--port', str(port), *flags]
    env = dict(os.environ, CUDA_CACHE_DISABLE='1')
    for key in ('SF_TRACE_TOKEN_IDS', 'SF_STEP_TRACE', 'SF_DIRECT_TRACE'):
        env.pop(key, None)
    if trace:
        env['SF_TRACE_TOKEN_IDS'] = '1'
    meta['switches'] = {k:v for k,v in env.items() if k.startswith((
        'SF_DIRECT_', 'SF_DISABLE_', 'SF_DRAFT_', 'SF_MOE_', 'SF_HC_', 'SF_DENSE_', 'SF_GDN_'))}
    initial = http_bench.read_mem_available_gib()
    samples = []
    done = threading.Event()
    print(f'Starting {label} on {base} with {backend}', flush=True)
    with log.open('w') as f:
        start = CLOCK()
        child = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        observer = None
        try:
            if sample:
                observer = threading.Thread(target=sampler, args=(child, start, initial, samples, done))
                observer.start()
            while child.poll() is None and CLOCK() - start < 180:
                conn = http.client.HTTPConnection(HOST, port, timeout=2)
                try:
                    conn.request('GET', '/health')
                    reply = conn.getresponse()
                    info = json.load(reply)
                    if reply.status == 200 and info.get('loaded'):
                        break
                except (OSError, http.client.HTTPException):
                    pass
                finally:
                    conn.close()
                time.sleep(.005)
            else:
                raise RuntimeError(f'Server failed to start. See {log}')
            meta.update(health_s=CLOCK() - start, health=info, libs=maps(child.pid))
            print(f"{label} health {meta['health_s']:.3f} s", flush=True)
            check(info['service']=='superfast' and info['model']==ALIAS and info['max_context']==1048576
                  and info['kv_capacity_tokens']==1077248 and info['kv_pages_total']==16832
                  and info['max_running']==64, info)
            check(bool(meta['libs']), 'Empty server maps')
            if backend == 'direct':
                check(not any('libcuda' in lib or 'libnvidia' in lib for lib in meta['libs']), meta['libs'])
            else:
                check(any('libcuda.so' in lib for lib in meta['libs']), meta['libs'])
            yield base, meta, log
            meta['libs'] = sorted(set(meta['libs']) | set(maps(child.pid)))
            if backend=='direct':
                check(not any('libcuda' in lib or 'libnvidia' in lib for lib in meta['libs']), meta['libs'])
            if child.poll() is not None:
                raise RuntimeError(f'Server exited early. See {log}')
        finally:
            done.set()
            if observer is not None:
                observer.join(timeout=7)
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                    raise
            if child.returncode:
                raise RuntimeError(f'Server exited {child.returncode}. See {log}')
        if sample:
            columns = ['elapsed_s', 'rss_gib', 'gpu_gib', 'uma_delta_gib']
            check(samples, 'No memory samples')
            meta['samples'] = {'columns': columns, 'samples': samples}
            meta['peaks'] = {name:max(r[i] for r in samples) for i,name in enumerate(columns) if i}
