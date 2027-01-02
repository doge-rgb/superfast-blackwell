#!/usr/bin/env python3
"""Run Round 11 serially. --quick runs only in-process ABBA. --r10 adds ABBA to certification."""
import argparse
import hashlib
import os
from pathlib import Path
from statistics import geometric_mean, mean
import subprocess
import tempfile

import round3_server
from round3_m5 import fixtures
from round3_server import ROOT, check, read, write
from round7_run import SUITES, check_public, official, publish, single
from round7_sweep import clean_env

R10 = ROOT/'bench/results/round10'
HERE = R10.parent/'round11'
WORK = ROOT/'build/codex_collab/r11/harness'
REFERENCE = WORK.parent.with_name('r10-ref')/'superfast'
FIXTURES = WORK.parent.with_name('m5-ref-a7a6226')
LEGS = ('forward/r10', 'forward/r11', 'reverse/r11', 'reverse/r10')
SPEC, CHAIN = 12, 63

FROZEN = {
    'superfast': '7c59f2646c1853040b306516dbbe514ddd1eaf2555484f00b3c4e600378d9d11',
    'superfast-bench': 'f4d1cd9181c9ea7f14031f1d79252047df9296d8fd7c9a56b707402ebe4468e3',
}


def check_destination(path):
    for protected in (R10, REFERENCE.parent):
        check(not path.resolve().is_relative_to(protected.resolve()), 'frozen R10 destination')


def baseline():
    old = read(R10/'validation.json')['artifacts']
    check(all(old[name]['sha256'] == digest for name, digest in FROZEN.items()), 'stale R10 manifest')
    return old


def verify_binaries(reference):
    old = baseline()
    for suffix in ('', '-bench'):
        name = 'superfast' + suffix
        binary = reference.with_name(reference.name + suffix)
        expected = old[name]['sha256']
        check(hashlib.sha256(binary.read_bytes()).hexdigest() == expected, f'wrong R10 {name}')
        check(hashlib.sha256((ROOT/'bin'/name).read_bytes()).hexdigest() != expected, f'unchanged {name}')


def abba(args, scratch):
    fixture = args.reference/'tests/golden/m5_horizontal_prompts.json'
    check(fixture.is_file(), f'missing {fixture.name}')
    for leg in LEGS:
        binary = args.r10 if leg.endswith('r10') else ROOT/'bin/superfast'
        print('Starting', leg, 'spec', SPEC, 'chain', CHAIN, flush=True)
        folder = scratch/leg
        folder.mkdir(parents=True)
        round3_server.WORK = folder
        single(folder, binary, fixture, SPEC, CHAIN, compare=True)
        publish(folder, args.out/leg)


def quick(args, scratch):
    """Keep raw token IDs in private logs. Match by prompt because slots can finish out of order."""
    batch = args.quick == 'batch'
    dest = args.out/f'quick-{args.quick}.json'
    check_destination(dest)
    check(not dest.exists(), 'existing quick comparison')
    flags = ['--spec', str(SPEC), '--spec-chain', str(CHAIN), '--no-two-block-df']
    if batch:
        flags += ['--max-running', '64', '--suites', 'concurrent', '--concurrencies', '4,8,16,32,64',
                  '--concurrent-tokens', '64']
    else:
        flags += ['--max-running', '4', '--suites', 'decode,prefill', '--prefill-lengths', '512,4096,16384']
    runs = []
    for i, leg in enumerate(LEGS):
        server = args.r10 if leg.endswith('r10') else ROOT/'bin/superfast'
        binary = server.with_name(server.name+'-bench')
        sha = hashlib.sha256(binary.read_bytes()).hexdigest()
        if i >= 2:
            check(sha == runs[3-i]['binary_sha256'], 'binary changed between passes')
        log = scratch/f'leg-{i}.log'
        path = scratch/f'leg-{i}.json'
        subprocess.run([ROOT/'scripts/gpu_guard.sh', 'check'], check=True)
        with log.open('w') as f:
            subprocess.run([binary, *flags, '--json-out', path], env=dict(os.environ, SF_TRACE_TOKEN_IDS='1'),
                           stdout=f, stderr=subprocess.STDOUT, check=True)
        doc = read(path)
        traces = {}
        for line in log.read_text().splitlines():
            if line.startswith('[sf-ids] '):
                _, key, *ids = line.split()
                check(ids and key not in traces, 'empty or duplicate token trace')
                traces[key] = dict(count=len(ids), sha256=hashlib.sha256(' '.join(ids).encode()).hexdigest())
        if batch:
            rows = doc['concurrent_decode']
            check([r['concurrency'] for r in rows] == [4, 8, 16, 32, 64] and
                  all(r['failed_streams'] == 0 and r['ok_streams'] == r['concurrency'] for r in rows)
                  and len(traces) == 124, 'incomplete batch')
            expected = sum(r['total_completion_tokens'] for r in rows)
            rates = {f"C{r['concurrency']}":r['aggregate_e2e_tok_s'] for r in rows}
        else:
            rows = doc['single_stream_decode']
            prefill = doc['prefill']
            check(len(rows) == 5 and len(prefill) == 6 and len(traces) == 11
                  and all(r['ok'] for r in rows + prefill), 'incomplete decode or prefill')
            for item in read(R10/'decode-trace.json')['ids']:
                check(traces[item['key']] == {k:item[k] for k in ('count','sha256')}, 'R10 decode drift')
            rates = {r['category']:r['decode_tok_s'] for r in rows}
            rates.update({f"prefill_{r['target_tokens']}":r['prefill_tok_s']
                          for r in prefill if r['cache_mode'] == 'cold'})
            check(len(rates) == 8, 'missing decode or cold prefill rate')
            expected = sum(r['completion_tokens'] for r in rows) + len(prefill)
        check(sum(t['count'] for t in traces.values()) == expected, f'{leg} partial token trace')
        if runs:
            check(traces == runs[0]['digests'], f'{leg} output drift')
        runs.append(dict(leg=leg, binary_sha256=sha, digests=traces, rates=rates, report=doc))
        print(leg, rates, flush=True)
    means = {key:[mean((runs[i]['rates'][key], runs[3-i]['rates'][key])) for i in (0,1)]
             for key in runs[0]['rates']}
    groups = ('batch',) if batch else ('decode', 'prefill')
    for group in groups:
        keys = [k for k in runs[0]['rates'] if (k.startswith('prefill_') == (group == 'prefill'))]
        means[group+'_gm'] = [geometric_mean(means[k][i] for k in keys) for i in (0,1)]
    result = dict(flags=flags, runs=runs, mean_tok_s=means)
    check_public(result, dest.name)
    args.out.mkdir(parents=True, exist_ok=True)
    write(dest, result)
    for key, (old, new) in means.items():
        print(f'{key:24} {old:.3f} -> {new:.3f} ({new/old-1:+.2%})')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--r10', type=Path, nargs='?', const=REFERENCE,
                    help='R10 server with its -bench sibling, defaults to build/codex_collab/r10-ref/superfast')
    ap.add_argument('--reference', type=Path, default=FIXTURES, help='pinned a7a6226 M5 fixture checkout')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--suite', choices=('abba', *SUITES), action='append')
    mode.add_argument('--quick', nargs='?', const='decode', choices=('decode', 'batch'),
                      help='in-process R10/R11/R11/R10 only, without HTTP or certification')
    ap.set_defaults(spec=SPEC, chain=CHAIN)
    args = ap.parse_args()
    suites = args.suite or (('abba', *SUITES) if args.r10 else SUITES)
    if len(suites) != len(set(suites)):
        ap.error('repeated suite')
    args.r10 = args.r10 or REFERENCE
    verify_binaries(args.r10)
    check_destination(args.out)
    targets = dict(abba=LEGS, paired=('ab-direct*.json',), tools=('tools-direct.json',),
                   m5=('m5/*.json',), decode=('decode*.json',))
    for suite in (() if args.quick else suites):
        for pattern in targets[suite]:
            check_destination(args.out/pattern.split('/')[0])
            check(not any(args.out.glob(pattern)), f'existing {suite} results, use a new output directory')
    WORK.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix='run-', dir=WORK))
    print('Private logs under', scratch.relative_to(ROOT), flush=True)
    for key in os.environ.keys() - clean_env().keys():
        del os.environ[key]
    os.environ['TMPDIR'] = str(scratch)
    if args.quick:
        return quick(args, scratch)
    if 'abba' in suites or 'm5' in suites:
        fixtures(args.reference, ('portable',))
    for suite in suites:
        if suite == 'abba':
            abba(args, scratch)
        else:
            official(args, suite, scratch/suite)


if __name__ == '__main__':
    main()
