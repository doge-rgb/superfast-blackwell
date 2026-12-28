#!/usr/bin/env python3
"""Use a7a6226's paired_m5 client to run portable, c16, long128 on fresh servers.

Set --reference to a checkout of doge-rgb/superfast at a7a6226. Only the
three pinned files are required. The default points to the local fixture copy.
"""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

from round3_server import ALIAS, M5, OUT, TAG, WORK, check, read, server, write
from validate_m5_horizontal import pair, read_run

CLIENT = 'bench/paired_m5.py'
FILES = {CLIENT:'f4e7f955533fd491eb8a57c19c9d5885f44fd9cb',
         'tests/golden/m5_horizontal_prompts.json':'82df9bc680d3de5769dc11d85dc18265737c6ffd',
         'tests/golden/qwen4_bench_docs.json':'06962f716bee830976acfad196d44d86198ace57'}
SUITES = {'portable':('tree',23,45), 'c16':('c16',2,32), 'long128':('tree128',3,3)}


def fixtures(reference, suites):
    import json
    for path, blob in FILES.items():
        data = (reference/path).read_bytes()
        check(hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()==blob,
              f'{path} does not match a7a6226')
    for suite in suites:
        plan = json.loads(subprocess.check_output([sys.executable, '-B', reference/CLIENT, 'plan',
                                                  '--tag', TAG, '--suite', suite]))
        expected = read(M5/f'blackwell-{suite}.json')['plan_sha256']
        check(plan['plan_sha256']==expected, f'unpaired workload {suite}')
        print(f'{suite} verified plan {expected}', flush=True)


def validate(path, suite):
    tree, batches, requests = SUITES[suite]
    rows = read_run(path, suite, 'dflash2-tree')
    check(len(rows)==batches and sum(len(b['requests']) for b in rows.values())==requests,
          f'incomplete {suite}')
    comparisons = {}
    for name, src in [('cuda_8d73939', M5/f'blackwell-{suite}.json'),
                      ('q8_e0869b1', M5/'m5_max_128g_q8'/f'q8_{suite}.json'),
                      ('bf16_a7a6226', M5/'m5_max_128g'/f'{tree}.json')]:
        ref = read_run(src, 'core' if tree=='tree' and name.startswith('bf16') else suite, 'dflash2-tree')
        comparisons[name] = pair(rows, ref)
    for name, batch in rows.items():
        state = name.split('/')[-1]
        for r in batch['requests']:
            hits, prompt = r['cached_tokens'], r['prompt_tokens']
            if state=='cold':
                check(hits==0, f'unexpected hit on {name}')
            if state in ('reask','repeat','follow_up') or state.startswith('change'):
                check(hits*2>=prompt, f'unexpected miss on {name}')
            if name.startswith('sf/code/'):
                check(r['finish_reason']=='stop', f'non-natural EOS on {name}')
    return comparisons


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,default=WORK/'superfast')
    parser.add_argument('--out',type=Path,default=OUT/'m5')
    parser.add_argument('--plan',action='store_true',help='verify client files and plans offline')
    parser.add_argument('--suite',choices=SUITES,action='append')
    parser.add_argument('--spec', type=int, help='Override the archived tree budget')
    parser.add_argument('--chain', type=int, help='Override the archived chain depth')
    args = parser.parse_args(argv)
    suites = args.suite or list(SUITES)
    fixtures(args.reference, suites)
    if args.plan:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    for suite in suites:
        path = args.out/f'direct-{suite}.json'
        for result in (path, path.with_suffix('.partial.json'), path.with_suffix('.partial.tmp')):
            if result.exists():
                raise FileExistsError(result)
        flags = read(M5/'blackwell-resources.json')['server_args']
        if args.spec is not None:
            flags[flags.index('--spec')+1] = str(args.spec)
        if args.chain is not None:
            flags[flags.index('--spec-chain')+1] = str(args.chain)
        with server(f'm5-{suite}', sample=True, flags=flags) as (base, meta, log):
            subprocess.run([sys.executable, '-B', args.reference/CLIENT, 'run', '--suite', suite,
                            '--tag', TAG, '--strategy', 'dflash2-tree', '--base-url', base,
                            '--model', ALIAS, '--out', path], check=True, timeout=1800)
        write(args.out/f'{suite}.samples.json', meta.pop('samples'))
        meta['tag'] = TAG
        meta['pairings'] = validate(path, suite)
        write(args.out/f'{suite}.resources.json', meta)
        print(f'{suite} verified {meta["pairings"]}', flush=True)


if __name__ == '__main__':
    main()
