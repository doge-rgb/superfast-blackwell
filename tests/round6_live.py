"""Exercise lazy Direct loading, idle release and two real model configurations."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from round5_live import EXE, PORT, WORK, call


FLAGS = {
    '--lazy', '--idle-sleep', '--idle-unload', '--max-loaded-models', '--model-cache-mib',
    '--mock-engine', '--script', '--tokenizer', '--debug', '--open', '--gpu-mode',
    '--gpu-share', '--pool-spread', '--engine-bin', '--vision-exe',
}
CONTEXTS = {'small': 4096, 'large': 8192}


def config_checks(doc, env):
    flags = subprocess.check_output([EXE, '--list-flags'], text=True, env=env, timeout=15).split()
    assert not FLAGS.difference(flags), FLAGS.difference(flags)

    def check(path, config, valid):
        path.write_text(json.dumps(config))
        result = subprocess.run([EXE, 'config', 'check', path, '--json'], capture_output=True,
                                timeout=15, env=env)
        data = json.loads(result.stdout)
        assert (result.returncode == 0) == valid and data['ok'] == valid, (config, data)
        assert bool(data['errors']) != valid, data

    config = WORK / 'round6.json'
    check(config, doc, True)
    invalid = WORK / 'round6-invalid.json'
    for key, value in [
        ('lazy', 'yes'), ('idle_sleep', -1), ('idle_unload', -1),
        ('max_loaded_models', 0), ('model_cache_mib', -1), ('gpu_mode', 'tensor'),
        ('gpu_share', [1, 1]), ('gpu_share', 0), ('pool_spread', 42),
        ('engine_bin', 'external-runner'), ('vision_exe', 'external-vision'),
        ('script', 'requires-mock'), ('tokenizer', False), ('debug', 'on'),
        ('open', 1), ('mock_engine', 1),
    ]:
        check(invalid, {**doc, 'server': {**doc['server'], key: value}}, False)
    check(invalid, {**doc, 'models': [doc['models'][0]] * 2}, False)
    return config


def wait_for(process, path, predicate, expected=200, timeout=30):
    until = time.monotonic() + timeout
    last = None
    while time.monotonic() < until:
        if process.poll() is not None:
            raise RuntimeError((WORK / 'round6-server.log').read_text()[-2000:])
        try:
            last = call(path, expected=expected)
            if predicate(last):
                return last
        except ConnectionRefusedError:
            pass
        time.sleep(.05)
    raise TimeoutError((path, last))


def test(process):
    def check_maps():
        maps = Path(f'/proc/{process.pid}/maps').read_text()
        assert 'libcuda' not in maps and 'libnvidia' not in maps

    def resident(alias):
        status = call('/status')
        assert status['model'] == alias and status['loaded'], status
        assert status['max_context'] == CONTEXTS[alias], status
        assert [item['id'] for item in status['models'] if item['loaded']] == [alias]
        health = call('/health')
        assert health['loaded'] and health['model'] == alias and health['kv_capacity_tokens'] > 0, health
        check_maps()

    health = wait_for(process, '/health', lambda h: not h['loaded'] and not h['loading'], expected=503)
    assert health['model'] == 'small'
    check_maps()
    cards = call('/v1/models')['data']
    assert {m['id']: m['context_window'] for m in cards} == CONTEXTS
    assert not any(m['loaded'] for m in cards)
    runtime = call('/status')['runtime']
    assert runtime == call('/props')['runtime']
    for key, value in dict(lazy=True, debug=True, max_loaded_models=1, resident_limit=1,
                           model_cache_mib=128, pool_spread=True, gpu_mode='single', gpu_share=1,
                           engine_provider='direct', vision_provider='builtin').items():
        assert runtime[key] == value, runtime
    call('/models/load', {'model': 'unknown'}, expected=404)
    call('/v1/completions', {'model': 'unknown', 'prompt': 'x'}, expected=404)
    assert not call('/status')['loaded']

    gate = threading.Barrier(4, timeout=10)
    prompt = {'model': 'small', 'content': 'tokenizer round six'}

    def tokenize(_):
        gate.wait()
        return call('/tokenize', prompt)['tokens']

    with ThreadPoolExecutor(max_workers=4) as pool:
        tokens = list(pool.map(tokenize, range(4)))
    assert tokens[0] and all(ids == tokens[0] for ids in tokens)
    resident('small')
    lines = call('/api/logs')['lines']
    assert lines.count('small loaded') == 1, lines
    assert sum(line.startswith('debug POST /tokenize ') for line in lines) == 4
    assert all(prompt['content'] not in line for line in lines)

    asleep = wait_for(process, '/status', lambda s: s['is_sleeping'])
    assert not asleep['loaded'] and not asleep['paused'] and call('/slots') == []
    assert call('/tokenize', prompt)['tokens'] == tokens[0]
    resident('small')
    assert call('/api/logs')['lines'].count('small loaded') == 2
    unloaded = wait_for(process, '/status', lambda s: s['status'] == 'unloaded')
    assert not unloaded['loaded'] and not unloaded['paused'] and not unloaded['is_sleeping']
    assert call('/health', expected=503)['kv_capacity_tokens'] == 0

    def complete(alias):
        response = call('/v1/completions', dict(model=alias, prompt='1 + 1 =', max_tokens=3, temperature=0))
        assert response['model'] == alias and response['usage']['completion_tokens'] > 0, response
        resident(alias)

    complete('large')
    for path, alias in [('/models/load', 'small'), ('/v1/load', 'large')]:
        loaded = call(path, {'model': alias})
        assert loaded['loaded'] and loaded['model'] == alias, loaded
        resident(alias)
    complete('small')
    lines = call('/api/logs')['lines']
    assert any(line.startswith('debug model=large ') for line in lines)
    assert any(line.startswith('debug model=small ') for line in lines)
    print('PASS Direct lazy startup, concurrent first tokenizer, idle sleep/wake/unload, '
          'request and control model switches, runtime flags, logs and library maps', flush=True)


def main():
    env = os.environ.copy()
    for key in ('DISPLAY', 'WAYLAND_DISPLAY'):
        env.pop(key, None)
    model = os.path.relpath(Path(env['SF_MODEL']).resolve(strict=True), WORK)
    doc = dict(version=2, models=[dict(alias=k, model=model, max_context=v) for k, v in CONTEXTS.items()],
               engine=dict(max_running=1, spec=0, no_warmup=True),
               server=dict(host='127.0.0.1', port=PORT, threads=8, lazy=True, health_loading=503,
                           idle_sleep=1, idle_unload=3, max_loaded_models=1, model_cache_mib=128,
                           tokenizer=model, debug=True, gpu_mode='single', gpu_share=[1], pool_spread=True,
                           engine_bin='direct', vision_exe='builtin'))
    config = config_checks(doc, env)
    with (WORK / 'round6-server.log').open('w') as log:
        process = subprocess.Popen([EXE, 'serve', '--config', config, '--open', '--no-codex-reasoning-file'],
                                   env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            test(process)
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(40)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            assert process.returncode == 0, process.returncode


if __name__ == '__main__':
    main()
