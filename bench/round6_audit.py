"""Check all release and test binaries and record the Direct build's resource inventory."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess

from round3_server import ROOT, check, read, write

NAMES = ('superfast', 'superfast-bench', 'test_direct', 'test_pack', 'test_tokenizer',
         'test_tokenizer_http', 'test_gemm_gpu', 'test_attn_gpu', 'test_engine_spec_unit', 'test_engine')


def inspect(exe):
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()

    def run(*args):
        return subprocess.check_output([*args, exe], text=True)

    deps = run('ldd')
    dyn = run('readelf', '-dW')
    headers = run('readelf', '-SW')
    symbols = run('nm', '-D')
    check(not re.search('not found|libcuda|libnvidia|libpython', deps + dyn, re.I), exe)
    check(not re.search(r'\.nv_fatbin|\.nvFatBinSegment', headers), exe)
    check(not re.search(r'__cudaRegister|\s(?:cuda\w+|cu[A-Z]\w+)(?:@\S*)?$', symbols, re.M), exe)
    check(b'/home/' not in exe.read_bytes(), exe)
    return dict(sha256=digest, needed=re.findall(r'NEEDED.*?\[([^]]+)\]', dyn))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT/'bench/results/round6/validation.json')
    ap.add_argument('--write', action='store_true')
    args = ap.parse_args()
    image = read(ROOT/'build/direct/generated/image.json')
    rows = image['kernels']
    artifacts = {name: inspect(ROOT/'bin'/name) for name in NAMES}
    resources = {r['name']: {k:r[k] for k in ('regs', 'smem', 'size')} for r in rows
                 if r['name'].startswith(('q6_stream_kernel', 'hc8_down_tc_splitk8_kernel',
                                           'hc_up_from_split_kernel', 'bf16_router_kernel'))}
    result = dict(arch=image['arch'], image_sha256=image['sha256'], image_bytes=image['bytes'],
                  entries=len(rows), arguments=sum(len(r['params']) for r in rows),
                  resources=resources, artifacts=artifacts)
    if args.write:
        write(args.out, result)
    else:
        check(result == read(args.out), 'Direct artifacts changed')
    print(f"{len(artifacts)} binaries checked, {len(rows)} entries, {result['arguments']} arguments")


if __name__ == '__main__':
    main()
