#!/usr/bin/env python3
"""Run the five in-process decode fixtures with controlled switches, forward then reverse."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import re
from statistics import mean
import subprocess
import tempfile

from round3_server import ROOT, check, read, write
from round4_single import decode_trace

WORK = ROOT/'build/codex_collab/r7/harness'
VALUES = dict(SF_MTP_QUARTERS=(0, 3, 4), SF_DF_K=(16, 32), SF_DF_KEEP=(4, 8),
              SF_DF_LONG=(0, 1, 2), SF_TREE_POLICY=(0, 1, 2))
CUSTOM = dict(VALUES, SF_ADAPTIVE_VOCAB=(0, 1), SF_DFLASH_FULL_HEAD=(1,), SF_EXACT_DRAFT_HEAD=(1,))


def clean_env():
    """Keep pack paths and build settings, remove ambient runtime overrides."""
    keep = {'SF_MODEL', 'SF_MODEL_PATH', 'SF_ROOT', 'SF_BASALT_ROOT', 'SF_NVCC_FLAGS', 'SF_CXXFLAGS'}
    return {k:v for k,v in os.environ.items() if not k.startswith('SF_') or k in keep}


def case(text):
    name, _, values = text.partition(':')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
        raise argparse.ArgumentTypeError('expected a short case name')
    switches = {}
    for setting in values.split(',') if values else ():
        key, _, val = setting.partition('=')
        if key in switches or key not in CUSTOM or val not in map(str, CUSTOM[key]):
            raise argparse.ArgumentTypeError(f'invalid or duplicate switch {setting}')
        switches[key] = val
    return name, switches


def defaults():
    base = {key:str(values[0]) for key,values in VALUES.items()}
    yield 'base', base
    for key, values in VALUES.items():
        for value in values[1:]:
            yield f'{key[3:].lower()}_{value}', {**base, key:str(value)}


def run(args, folder, mode, switches, sha):
    cmd = [args.binary, '--suites', 'decode', '--spec', str(args.spec), '--spec-chain', str(args.chain),
           '--no-two-block-df', '--decode-scale', str(args.decode_scale), '--json-out', folder/'decode.json']
    if args.hybrid_mtp:
        cmd.append('--hybrid-mtp')
    env = dict(clean_env(), SF_TRACE_TOKEN_IDS='1', **switches)
    folder.mkdir()
    subprocess.run([ROOT/'scripts/gpu_guard.sh','check'], check=True)
    with (folder/'decode.log').open('w') as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
    doc = read(folder/'decode.json')
    check(doc['spec_tree_budget'] == args.spec and not doc['allow_two_block_df'], 'decode flags changed')
    trace = decode_trace(folder, args.binary)
    check(trace['binary_sha256'] == sha, 'benchmark binary changed')
    rows = doc['single_stream_decode']
    for row, ids in zip(rows, trace['ids'], strict=True):
        check(row['decode_ms'] > 0 and row['completion_tokens'] > 1 and row['decode_steps'] > 0,
              f'invalid {mode} timing')
        row.update(key=ids['key'], ids_sha256=ids['sha256'])
    speed = sum(r['completion_tokens']-1 for r in rows) * 1000 / sum(r['decode_ms'] for r in rows)
    print(mode, round(speed, 3), [r['decode_steps'] for r in rows], flush=True)
    return dict(mode=mode, decode_tps=speed, hybrid_mtp=doc['hybrid_mtp'], rows=rows)


def differences(rows, baseline):
    changed = []
    for row, ref in zip(rows, baseline, strict=True):
        check(all(row[k] == ref[k] for k in ('category', 'key', 'prompt_tokens')), 'changed decode input')
        if any(row[k] != ref[k] for k in ('ids_sha256', 'completion_tokens', 'finish_reason')):
            changed.append(row['category'])
    return changed


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=WORK/'sweep.json')
    cli.add_argument('--binary', type=Path, default=ROOT/'bin/superfast-bench')
    cli.add_argument('--decode-scale', type=float, default=.25)
    cli.add_argument('--spec', type=int, default=12)
    cli.add_argument('--chain', type=int, default=63)
    cli.add_argument('--hybrid-mtp', action='store_true')
    cli.add_argument('--once', action='store_true', help='omit the reverse pass')
    cli.add_argument('--case', action='append', type=case, metavar='NAME[:SF_KEY=N,...]',
                     help=f'repeat for a custom plan. Omitted switches use executable defaults. Choices {CUSTOM}')
    args = cli.parse_args()
    if not .02 <= args.decode_scale < math.inf or args.spec < 0 or args.chain < 1:
        cli.error('invalid scale, spec budget or chain depth')
    cases = args.case or list(defaults())
    settings = dict(cases)
    check(len(cases) == len(settings), 'duplicate case name')
    check(not args.out.exists(), f'{args.out.name} already exists')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix='sweep-', dir=WORK))
    sha = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    order = list(settings) + ([] if args.once else list(reversed(settings)))
    runs = []
    for i, name in enumerate(order):
        result = run(args, folder/str(i), name, settings[name], sha)
        runs.append(result)
        result['changed_outputs'] = differences(result['rows'], runs[0]['rows'])
        if result['changed_outputs']:
            print('Different token outputs vs first case', name, result['changed_outputs'], flush=True)
    rates = {k:mean(r['decode_tps'] for r in runs if r['mode'] == k) for k in settings}
    write(args.out, dict(binary_sha256=sha, decode_scale=args.decode_scale, spec=args.spec, chain=args.chain,
                         hybrid_mtp=runs[0]["hybrid_mtp"], switches=settings, mean_tps=rates, runs=runs))
    print('Mean decode tok/s', {k:round(v, 3) for k,v in rates.items()})


if __name__ == '__main__':
    main()
