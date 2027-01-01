#!/usr/bin/env python3
"""Verify the Round 10 Direct image, binaries, link maps and sampled process libraries."""
import argparse
import hashlib
from pathlib import Path

from round3_m5 import SUITES
from round3_server import ROOT, check, read, write
from round6_audit import NAMES, inspect
from round7_audit import FORBIDDEN, release, sample_tests
from round7_run import check_public
from round10_run import HERE, LEGS, R9


def runtime_maps(root, artifacts):
    samples = {}

    def record(path, expected, entry=None):
        if entry is None:
            doc = read(root/path)
            entry = doc.get('metadata', doc)
        check(entry.get('binary_sha256', entry.get('sha256')) == expected, f'binary mismatch in {path}')
        libs = entry['libs']
        check(libs and libs == sorted(set(libs)) and all(
            Path(lib).name == lib and '.so' in lib and not FORBIDDEN.search(lib) for lib in libs),
            f'invalid runtime map in {path}')
        samples[path] = libs

    for path in ('ab-direct.json', 'tools-direct.json', *(f'm5/{s}.resources.json' for s in SUITES)):
        record(path, artifacts['superfast']['sha256'])
    record('decode-trace.json', artifacts['superfast-bench']['sha256'])
    if any((root/leg).exists() for leg in LEGS):
        old = read(R9/'validation.json')['artifacts']
        for leg in LEGS:
            expected = old if leg.endswith('r9') else artifacts
            for suite in ('paired', 'portable'):
                record(f'{leg}/{suite}.json', expected['superfast']['sha256'])
            record(f'{leg}/decode-trace.json', expected['superfast-bench']['sha256'])
    if (root/'test-maps.json').exists():
        tests = read(root/'test-maps.json')
        check(set(tests) == {k for k in NAMES if k.startswith('test_')}, 'incomplete test maps')
        for name, entry in tests.items():
            check(any(lib.startswith('libc.so') for lib in entry['libs']), f'missing libc in {name}')
            record('test-maps.json#'+name, artifacts[name]['sha256'], entry)
    return samples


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
                 if r['name'].startswith(('draft_', 'mtp_', 'df_', 'moe_', 'q6_stream_', 'bf16_router_', 'gdn_verify_', 'gdn_tree_conv_narrow', 'hc_up_from_split', 'hc8_down_tc_splitk8', 'ple_bf16_kv_swiz', 'qsa_split_kv_gqa'))}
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
