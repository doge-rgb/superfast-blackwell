#!/usr/bin/env python3
"""Run the Round 5 server under the pinned paired and M5 protocols, serially."""
import argparse
import subprocess
import sys
from pathlib import Path

from round3_paired import one
from round3_server import M5, WORK, read

if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--reference', type=Path, default=WORK/'superfast')
    ap.add_argument('--suite', action='append', choices=['paired','tools','m5','decode'])
    args=ap.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    flags=read(M5/'blackwell-resources.json')['server_args']
    flags[flags.index('--spec')+1]='20'
    for suite in args.suite or ('paired','tools','m5','decode'):
        if suite=='paired':
            one(out, 'ab-direct', flags=flags)
            continue
        if suite=='tools':
            cmd=['round3_tools.py','--out',out]
        elif suite=='m5':
            cmd=['round3_m5.py','--out',out/'m5','--reference',args.reference,
                 '--suite','portable','--suite','c16']
        else:
            cmd=['round4_single.py',out,'--suite','decode']
        subprocess.run([sys.executable,'-B',Path(__file__).with_name(cmd[0]),*cmd[1:],'--spec','20'],check=True)
