#!/usr/bin/env python3
"""Run the Round 7 protocols serially. Add --r6 for a same-session R6/R7/R7/R6 comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import round3_m5
import round3_server
import round3_tools
import round4_single
from round3_paired import one
from round3_server import M5, ROOT, WORK as FIXTURES, check, read, write
from round7_sweep import WORK, clean_env

HERE = ROOT/'bench/results/round7'
R6 = HERE.parent/'round6'
LEGS = ('forward/r6', 'forward/r7', 'reverse/r7', 'reverse/r6')
SUITES = ('paired', 'tools', 'm5', 'decode')
PRIVATE = re.compile(r'/(?:home|Users|root|tmp|var/tmp|run/user)/|'
                     r'\b(?:(?:10|127)\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.\d{1,3}){2}\b')


def flags(spec, chain):
    values = read(M5/'blackwell-resources.json')['server_args']
    values[values.index('--spec')+1] = str(spec)
    values[values.index('--spec-chain')+1] = str(chain)
    return values


def check_public(doc, label):
    text = json.dumps(doc, ensure_ascii=False, allow_nan=False)
    check(str(ROOT) not in text and not PRIVATE.search(text), f'private path or address in {label}')


def publish(folder, dest):
    # Redact process-specific metadata only. Preserve output text and its digest.
    docs = {}
    for path in sorted(folder.glob('*.json')):
        check(not path.name.endswith('.partial.json'), 'incomplete run')
        doc = read(path)
        doc.pop('base_url', None)
        meta = doc.get('metadata', doc)
        if 'libs' in meta:
            meta['libs'] = sorted({Path(lib).name for lib in meta['libs']})
        check_public(doc, path.name)
        check(not (dest/path.name).exists(), f'{path.name} already exists')
        docs[path.name] = doc
    check(docs, 'missing run output')
    dest.mkdir(parents=True, exist_ok=True)
    for name, doc in docs.items():
        write(dest/name, doc)


def single(folder, binary, fixture, spec, chain, *, compare):
    # These are the same entry points as round4_single.py --suite decode
    # --suite paired --suite portable. Each one guards and waits for its GPU child.
    args = argparse.Namespace(out=folder, binary=binary, spec=spec, chain=chain,
                              fixture=fixture, accuracy=False, accuracy_only=False)
    round4_single.decode(args)
    trace = folder/'decode-trace.json'
    write(trace, dict(read(trace), spec=spec, chain=chain))
    if compare:
        for suite in ('paired', 'portable'):
            round4_single.run(args, suite)


def abba(args, scratch):
    baseline = read(R6/'validation.json')['artifacts']
    for name in ('superfast', 'superfast-bench'):
        binary = args.r6 if name == 'superfast' else args.r6.with_name(args.r6.name+'-bench')
        check(hashlib.sha256(binary.read_bytes()).hexdigest() == baseline[name]['sha256'],
              f'R6 {name} does not match the archived executable')
    fixture = args.reference/'tests/golden/m5_horizontal_prompts.json'
    check(fixture.is_file(), f'missing {fixture.name}')
    for leg in LEGS:
        old = leg.endswith('r6')
        binary = args.r6 if old else ROOT/'bin/superfast'
        chain = 31 if old else args.chain
        spec = 12 if old else args.spec
        print('Starting', leg, 'spec', spec, 'chain', chain, flush=True)
        folder = scratch/leg
        folder.mkdir(parents=True)
        round3_server.WORK = folder
        single(folder, binary, fixture, spec, chain, compare=True)
        publish(folder, args.out/leg)


def official(args, suite, folder):
    folder.mkdir()
    round3_server.WORK = folder
    common = ['--spec', str(args.spec), '--chain', str(args.chain), '--out', str(folder)]
    if suite == 'paired':
        one(folder, 'ab-direct', flags=flags(args.spec, args.chain))
        rows = read(folder/'ab-direct.json')['accuracy']
        check(len(rows) == 5 and all(r['passed'] for r in rows), 'accuracy failure')
    elif suite == 'tools':
        check(round3_tools.main(common) == 0, 'tool failure')
    elif suite == 'm5':
        round3_m5.main([*common, '--reference', str(args.reference),
                        '--suite', 'portable', '--suite', 'c16', '--suite', 'long128'])
    else:
        single(folder, ROOT/'bin/superfast', None, args.spec, args.chain, compare=False)
    publish(folder, args.out/'m5' if suite == 'm5' else args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--r6', type=Path, help='archived R6 server with its -bench sibling')
    ap.add_argument('--reference', type=Path, default=FIXTURES/'superfast', help='pinned M5 fixture checkout')
    ap.add_argument('--suite', choices=('abba', *SUITES), action='append')
    ap.add_argument('--spec', type=int, default=12)
    ap.add_argument('--chain', type=int, default=63)
    args = ap.parse_args()
    suites = args.suite or (('abba', *SUITES) if args.r6 else SUITES)
    if args.spec < 0 or args.chain < 1 or len(suites) != len(set(suites)):
        ap.error('invalid budget, depth or repeated suite')
    if 'abba' in suites and not args.r6:
        args.r6 = ROOT/'build/codex_collab/r6-ref/superfast'
    targets = dict(abba=LEGS, paired=('ab-direct*.json',), tools=('tools-direct.json',),
                   m5=('m5/*.json',), decode=('decode*.json',))
    for suite in suites:
        for pattern in targets[suite]:
            check(not any(args.out.glob(pattern)), f'existing {suite} results, use a new output directory')
    WORK.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix='run-', dir=WORK))
    print('Private logs under', scratch.relative_to(ROOT), flush=True)
    for key in os.environ.keys() - clean_env().keys():
        del os.environ[key]
    os.environ['TMPDIR'] = str(scratch)
    for suite in suites:
        if suite == 'abba':
            abba(args, scratch)
        else:
            official(args, suite, scratch/suite)


if __name__ == '__main__':
    main()
