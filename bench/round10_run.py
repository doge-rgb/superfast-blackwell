#!/usr/bin/env python3
"""Run Round 10 serially at spec 12, chain 63. Add --r9 for R9/R10/R10/R9 first."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile

import round3_server
from round3_server import ROOT, check, read
from round7_run import FIXTURES, SUITES, official, publish, single
from round7_sweep import clean_env
from round9_run import HERE as R9

HERE = R9.parent/'round10'
WORK = ROOT/'build/codex_collab/r10/harness'
REFERENCE = WORK.parent.with_name('r9-ref')/'superfast'
LEGS = ('forward/r9', 'forward/r10', 'reverse/r10', 'reverse/r9')
SPEC, CHAIN = 12, 63


def abba(args, scratch):
    old = read(R9/'validation.json')['artifacts']
    for suffix in ('', '-bench'):
        name = 'superfast' + suffix
        binary = args.r9.with_name(args.r9.name + suffix)
        expected = old[name]['sha256']
        check(hashlib.sha256(binary.read_bytes()).hexdigest() == expected, f'wrong R9 {name}')
        check(hashlib.sha256((ROOT/'bin'/name).read_bytes()).hexdigest() != expected, f'unchanged {name}')
    fixture = args.reference/'tests/golden/m5_horizontal_prompts.json'
    check(fixture.is_file(), f'missing {fixture.name}')
    for leg in LEGS:
        binary = args.r9 if leg.endswith('r9') else ROOT/'bin/superfast'
        print('Starting', leg, 'spec', SPEC, 'chain', CHAIN, flush=True)
        folder = scratch/leg
        folder.mkdir(parents=True)
        round3_server.WORK = folder
        single(folder, binary, fixture, SPEC, CHAIN, compare=True)
        publish(folder, args.out/leg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--r9', type=Path, nargs='?', const=REFERENCE,
                    help='R9 server with its -bench sibling, defaults to build/codex_collab/r9-ref/superfast')
    ap.add_argument('--reference', type=Path, default=ROOT.parent/'superfast', help='pinned M5 fixture checkout')
    ap.add_argument('--suite', choices=('abba', *SUITES), action='append')
    ap.set_defaults(spec=SPEC, chain=CHAIN)
    args = ap.parse_args()
    suites = args.suite or (('abba', *SUITES) if args.r9 else SUITES)
    if len(suites) != len(set(suites)):
        ap.error('repeated suite')
    args.r9 = args.r9 or REFERENCE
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
