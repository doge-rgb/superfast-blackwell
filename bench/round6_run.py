#!/usr/bin/env python3
"""Run the Round 6 server under the pinned paired and M5 protocols, serially."""
import argparse
import subprocess
import sys
from pathlib import Path

from round3_paired import one
from round3_server import M5, ROOT, WORK, read

if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--reference', type=Path, default=WORK/'superfast')
    ap.add_argument('--suite', action='append', choices=['paired','tools','m5','decode'])
    ap.add_argument('--r4', type=Path, help='R4 server binary, with its -bench sibling')
    ap.add_argument('--r5', type=Path, help='R5 server binary, with its -bench sibling')
    args=ap.parse_args()
    if bool(args.r4) != bool(args.r5):
        ap.error('provide both --r4 and --r5 to run the two-order comparison')
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if args.r4:
        versions = [('r4', args.r4, '12'), ('r5', args.r5, '20'), ('r6', ROOT/'bin/superfast', '12')]
        for direction, order in [('forward', versions), ('reverse', versions[::-1])]:
            for name, binary, budget in order:
                folder = out/direction/name
                folder.mkdir(parents=True, exist_ok=False)
                subprocess.run([sys.executable, '-B', Path(__file__).with_name('round4_single.py'), folder,
                                '--binary', binary.resolve(), '--spec', budget, '--suite', 'decode',
                                '--suite', 'paired', '--suite', 'portable'], check=True)
                # The digest and token count are in decode-trace.json.
                (folder/'decode.log').unlink()
    flags=read(M5/'blackwell-resources.json')['server_args']
    flags[flags.index('--spec')+1]='12'
    for suite in args.suite or ('paired','tools','m5','decode'):
        if suite=='paired':
            one(out, 'ab-direct', flags=flags)
            continue
        if suite=='tools':
            cmd=['round3_tools.py','--out',out]
        elif suite=='m5':
            cmd=['round3_m5.py','--out',out/'m5','--reference',args.reference,
                 '--suite','portable','--suite','c16','--suite','long128']
        else:
            cmd=['round4_single.py',out,'--suite','decode']
        subprocess.run([sys.executable,'-B',Path(__file__).with_name(cmd[0]),*cmd[1:],'--spec','12'],check=True)
