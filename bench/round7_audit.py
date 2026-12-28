#!/usr/bin/env python3
"""Check Direct ELF files, the embedded image and libraries sampled during Round 7."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import time

from round3_m5 import SUITES
from round3_server import ROOT, check, maps, read, write
from round6_audit import NAMES, inspect
from round7_run import HERE, LEGS, R6, check_public

FORBIDDEN = re.compile(r'libcuda|libnvidia|libpython|libnvrtc|libcublas', re.I)
SYMBOLS = re.compile(r'(^|\s)(cu[A-Z]|cuda|__cuda|dlopen|dlmopen|dlsym)|\.nv_fatbin|\.nvFatBinSegment', re.M)


def sample_tests(out):
    """Optionally repeat the eight test binaries to collect fresh maps after rebuilding."""
    samples = {}
    for name in NAMES:
        if not name.startswith('test_'):
            continue
        exe = ROOT/'bin'/name
        digest = inspect(exe)['sha256']
        subprocess.run([ROOT/'scripts/gpu_guard.sh', 'check'], cwd=ROOT, check=True)
        libs = set()
        with subprocess.Popen([exe], cwd=ROOT) as child:
            while child.poll() is None:
                try:
                    libs.update(Path(lib).name for lib in maps(child.pid))
                except (FileNotFoundError, ProcessLookupError):
                    break
                time.sleep(.002)
            check(child.wait() == 0 and libs, f'failed to sample {name}')
        check(not any(FORBIDDEN.search(lib) for lib in libs), f'unexpected library in {name}')
        samples[name] = dict(sha256=digest, libs=sorted(libs))
    check_public(samples, out.name)
    write(out, samples)


def runtime_maps(root, artifacts):
    """Recompute the map inventory from previously sampled processes, including the R6 legs."""
    samples = {}
    def record(path, expected):
        doc = read(root/path)
        meta = doc.get('metadata', doc)
        check(meta['binary_sha256'] == expected, f'binary mismatch in {path}')
        libs = meta['libs']
        check(libs and libs == sorted(set(libs)) and all(
            Path(lib).name == lib and '.so' in lib and not FORBIDDEN.search(lib) for lib in libs),
            f'invalid runtime map in {path}')
        samples[path] = libs

    server = artifacts['superfast']['sha256']
    record('ab-direct.json', server)
    record('tools-direct.json', server)
    for suite in SUITES:
        record(f'm5/{suite}.resources.json', server)
    record('decode-trace.json', artifacts['superfast-bench']['sha256'])
    if any((root/leg).exists() for leg in LEGS):
        old = read(R6/'validation.json')['artifacts']
        for leg in LEGS:
            expected = old if leg.endswith('r6') else artifacts
            for suite in ('paired', 'portable'):
                record(f'{leg}/{suite}.json', expected['superfast']['sha256'])
            record(f'{leg}/decode-trace.json', expected['superfast-bench']['sha256'])
    if (root/'test-maps.json').exists():
        tests = read(root/'test-maps.json')
        check(set(tests) == {k for k in NAMES if k.startswith('test_')}, 'incomplete test maps')
        for name, entry in tests.items():
            libs = entry['libs']
            check(entry['sha256'] == artifacts[name]['sha256'] and libs == sorted(set(libs)) and
                  any(lib.startswith('libc.so') for lib in libs) and
                  all(Path(lib).name == lib and '.so' in lib and not FORBIDDEN.search(lib) for lib in libs),
                  f'invalid runtime map for {name}')
            samples['test-maps.json#'+name] = libs
    return samples


def release(exe, image):
    """Check symbols and link maps without recording any build paths."""
    data = exe.read_bytes()
    check(data.count(image) == 1, f'{exe.name} missing or duplicate Direct image')
    symbols = subprocess.check_output(['nm', exe], text=True)
    link_map = exe.with_suffix('.map').read_bytes()
    text = symbols + '\n' + link_map.decode()
    check(link_map and not SYMBOLS.search(text) and not FORBIDDEN.search(text), f'{exe.name} link map')
    return hashlib.sha256(link_map).hexdigest()


def audit(root):
    generated = ROOT/'build/direct/generated'
    image = read(generated/'image.json')
    payload = (generated/'image.bin').read_bytes()
    check(image['arch'] == 'sm_121a' and image['abi'] == 8 and image['bytes'] == len(payload)
          and image['sha256'] == hashlib.sha256(payload).hexdigest(), 'Direct image manifest')
    rows = image['kernels']
    check(rows and sum(len(r['params']) for r in rows) == image['parameters'], 'image parameters')
    artifacts = {name:inspect(ROOT/'bin'/name) for name in NAMES}
    for name in ('superfast', 'superfast-bench'):
        artifacts[name]['link_map_sha256'] = release(ROOT/'bin'/name, payload)
    resources = {r['name']:{k:r[k] for k in ('regs', 'smem', 'size')} for r in rows
                 if r['name'].startswith(('draft_', 'mtp_', 'df_', 'moe_', 'q6_stream_', 'bf16_router_'))}
    return dict(arch=image['arch'], abi=image['abi'], image_sha256=image['sha256'],
                image_bytes=len(payload), entries=len(rows), arguments=image['parameters'],
                resources=resources, artifacts=artifacts, runtime_maps=runtime_maps(root, artifacts))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=HERE/'validation.json')
    ap.add_argument('--write', action='store_true')
    ap.add_argument('--sample-tests', action='store_true', help='run the tests serially and record their maps')
    args = ap.parse_args()
    if args.sample_tests:
        if not args.write:
            ap.error('--sample-tests requires --write')
        sample_tests(args.out.parent/'test-maps.json')
    result = audit(args.out.parent)
    check_public(result, args.out.name)
    if args.write:
        write(args.out, result)
    else:
        check(result == read(args.out), 'Direct artifacts or library maps changed')
    print(f"{len(result['artifacts'])} binaries, {len(result['runtime_maps'])} process maps, "
          f"{result['entries']} entries and {result['arguments']} arguments verified")


if __name__ == '__main__':
    main()
