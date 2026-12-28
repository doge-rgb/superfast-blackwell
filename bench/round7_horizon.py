#!/usr/bin/env python3
"""Compare short, adaptive and forced long DFlash2 on identical greedy HTTP inputs."""
import argparse
import os
from pathlib import Path
from statistics import geometric_mean
import tempfile

import round3_server
from round3_server import check, read, write
import round4_single as single
from round7_run import check_public, flags, FIXTURES, WORK, clean_env


def inputs(fixture):
    targets = {'python', 'long_code', 'structured_json_sql', 'reasoning'}
    prompts = {}
    for name, messages, limit, _ in single.CORE:
        if name in targets:
            body = dict(model=single.ALIAS, messages=messages, max_tokens=limit, temperature=0.0, stream=True,
                        stream_options={'include_usage': True}, reasoning_effort='high' if name == 'reasoning' else 'none')
            if name != 'reasoning':
                body.update(single.paired.THINK_OFF)
            prompts[name] = body
    for name, (body,) in single.cases(read(fixture), 'portable'):
        if name == 'llm/C1':
            prompts[name] = body
    check(prompts.keys() == targets | {'llm/C1'}, 'missing horizon cases')
    return prompts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=WORK/'horizon.json')
    ap.add_argument('--reference', type=Path, default=FIXTURES/'superfast')
    args = ap.parse_args()
    check(not args.out.exists(), 'use a fresh output file')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    prompts = inputs(args.reference/'tests/golden/m5_horizontal_prompts.json')
    env = clean_env()
    for name in list(os.environ):
        if name.startswith('SF_') and name not in env:
            del os.environ[name]
    WORK.mkdir(parents=True, exist_ok=True)
    round3_server.WORK = Path(tempfile.mkdtemp(prefix='long-', dir=WORK))
    results = {}
    for mode in (0, 1, 2):
        os.environ['SF_DF_LONG'] = str(mode)
        with single.server(f'horizon-{mode}', flags=flags(12, 63)) as (base, meta, _):
            single.paired.request(base, [single.paired.user('Write one sentence about the ocean.')], 8)
            rows = {}
            for name, body in prompts.items():
                r = rows[name] = single.request(base, body)
                check(not r['cached_tokens'], name)
                if mode:
                    ref = results[0]['rows'][name]
                    check(r['request_sha256'] == ref['request_sha256'], name)
                print(mode, name, round(r['e2e'], 2), round(r['tokens_per_step'], 2), flush=True)
        results[mode] = dict(binary_sha256=meta['binary_sha256'], spec=12, chain=63, SF_DF_LONG=mode,
                             started_utc=meta['started_utc'], rows=rows,
                             geomean=geometric_mean(r['e2e'] for r in rows.values()))
        results[mode]['different_outputs'] = [
            name for name,r in rows.items() if r['output_sha256'] != results[0]['rows'][name]['output_sha256']]
    check_public(results, 'horizon')
    write(args.out, results)


if __name__ == '__main__':
    main()
