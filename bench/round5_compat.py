#!/usr/bin/env python3
"""Compare exported CLI names and live OpenAPI paths with a read-only Basalt checkout."""
import argparse
import ast
import hashlib
import os
from pathlib import Path
import subprocess
import tomllib

from round3_server import ROOT, check, read, write


def assignment(source, name):
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node.value
    raise ValueError(f'Missing assignment {name} in {source.name}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--basalt',type=Path,default=os.environ.get('SF_BASALT_ROOT',ROOT.parent/'basalt'))
    ap.add_argument('--spec',type=Path,default=ROOT/'build/direct/live-tests/openapi.json')
    ap.add_argument('--out',type=Path,default=ROOT/'bench/results/round8/compatibility.json')
    ap.add_argument('--write',action='store_true')
    args = ap.parse_args()
    # Read static data only. Never import server or configuration code from the other project.
    data = (args.basalt/'data/flags.toml').read_bytes()
    server = set(tomllib.loads(data.decode())['server'])
    api = args.basalt/'serve'
    post = assignment(api/'handler.py','POST_ONLY_PATHS')
    extra = assignment(api/'tests/test_openapi.py','COVERED')
    paths = ast.literal_eval(post.args[0]) | ast.literal_eval(extra.right)
    doc = read(args.spec)
    check(paths == set(doc['paths']), 'OpenAPI path drift')
    check(doc['openapi']=='3.1.0' and doc['servers']==[{'url':'./'}], 'OpenAPI metadata')
    for path, methods in doc['paths'].items():
        for op in methods.values():
            check(op.get('operationId') and op.get('responses'),path)
    exe = ROOT/'bin/superfast'
    listed = subprocess.check_output([exe,'--list-flags'],text=True).splitlines()
    check(all(x.startswith('--') for x in listed) and len(set(listed))==len(listed),'CLI listing')
    direct = {x[2:] for x in listed}
    result = dict(binary_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                  flags_toml_sha256=hashlib.sha256(data).hexdigest(),
                  scope='Flag spelling and OpenAPI path membership only. No claim of behavioral parity.',
                  openapi_paths=sorted(paths),server_names=sorted(direct & server),
                  missing_server_names=sorted(server-direct),direct_other_names=sorted(direct-server))
    if args.write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write(args.out,result)
    else:
        check(result==read(args.out),'stale compatibility report')
    print(f'{len(paths)} matching OpenAPI paths. {len(direct & server)}/{len(server)} matching server flags.')
    print('Missing:', ', '.join(result['missing_server_names']))


if __name__=='__main__':
    main()
