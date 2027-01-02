#!/usr/bin/env python3
"""Verify the Round 11 Direct image, binaries, link maps and sampled process libraries."""
import argparse
import hashlib
from pathlib import Path
import re

from round3_m5 import SUITES
from round3_server import ROOT, check, read, write
from round6_audit import NAMES, inspect
from round7_audit import FORBIDDEN, release, sample_tests
from round7_run import check_public
from round11_run import HERE, LEGS, baseline, check_destination

ACQUIRE_KERNELS = {'bf16_swiz_router_kernel', 'gdn_roots_stripe_kernel<true>',
                   'gdn_roots_stripe_kernel<false>'}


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
        old = baseline()
        for leg in LEGS:
            expected = old if leg.endswith('r10') else artifacts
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


def inventory(rows):
    prefixes = ('hc_narrow_fused', 'pack_hc8_', 'swizzled_q6_k_decode', 'gdn_roots_', 'draft_',
                'mtp_', 'df_', 'moe_', 'q6_stream_', 'bf16_router_', 'bf16_swiz_router_',
                'gdn_verify_', 'gdn_tree_conv_narrow', 'hc_up_from_split', 'hc8_down_tc_splitk8',
                'ple_bf16_kv_swiz', 'qsa_split_kv_gqa')
    resources = {}
    for row in rows:
        name = row['name']
        if not name.startswith(prefixes):
            continue
        resources[name] = {k:row[k] for k in ('regs', 'smem', 'size')}
        if name.startswith('moe_fp4_bulk_kernel<'):
            params = name.partition('<')[2].rstrip('>').split(',')
            limit = 64 if params[0] == 'true' else 40 if params[6] == 'true' else 48
        elif name.startswith('gdn_roots_stripe_kernel'):
            check(row['smem'] <= 4096, f'{name} shared memory')
            limit = 64
        elif name.startswith(('draft_planes_mma8_kernel<1', 'bf16_swiz_router_kernel')):
            limit = 96
        elif name.startswith('hc_narrow_fused_kernel') or re.match(
                r'swizzled_q6_k_decode_kernel<(8|16),[12][,>]', name):
            limit = 64
        else:
            continue
        check(row['regs'] <= limit, f'{name} exceeds {limit} registers')
    return resources


def acquire_sites(rows, sass):
    """Check the single-acquire prologues used by the new Direct kernels."""
    symbols = {row['symbol']:row['name'] for row in rows}
    check(not re.search(r'\b(LDL|STL|DFMA|DADD|DMUL|DSETP|DSET|DMMA|DABS|DMNMX|F64)\b', sass),
          'local memory or FP64 in Direct SASS')
    functions = sass.split('Function : ')[1:]
    check({fn.splitlines()[0].strip() for fn in functions} == set(symbols), 'stale Direct SASS inventory')
    sites = {}
    for fn in functions:
        name = symbols[fn.splitlines()[0].strip()]
        if name not in ACQUIRE_KERNELS:
            continue
        code = [(int(pc, 16), op.strip()) for pc, op in
                re.findall(r'/\*([0-9a-f]+)\*/\s+([^;\n]+);', fn)]
        waits = [pc for pc, op in code if op == 'ACQBULK']
        check(len(waits) == 1 and any(op == 'PREEXIT' for _, op in code)
              and any(re.search(r'\bEXIT\b', op) for _, op in code), f'{name} PDL pair')
        wait = waits[0]
        check([pc for pc, _ in code if pc <= wait] == list(range(0, wait + 16, 16)),
              f'{name} incomplete SASS prologue')
        # Reject any early exit, load or branch around the acquire. Only
        # the router can prefetch, from argument zero (its immutable W).
        for pc, op in code:
            if pc >= wait:
                break
            check(not re.search(r'\b(LD|LDG|LDGSTS|UBLKCP|STG|PREEXIT|EXIT|RET|BRX|JMP|JMX|CALL|BSYNC)\b', op),
                  f'{name} before ACQBULK at {pc:#x}: {op}')
            if 'BRA' in op:
                check(pc < int(op.split()[-1], 16) <= wait, f'{name} branch around ACQBULK')
            if 'CCTL' in op:
                check(name == 'bf16_swiz_router_kernel' and 'CCTL.E.PF2' in op, f'{name} prefetch')
            if name == 'bf16_swiz_router_kernel' and 'c[' in op:
                # 0x37c is the ABI stack pointer. 0x380 is argument zero.
                check(re.fullmatch(r'LDC R1, c\[0x0\]\[0x37c\]|LDC\.64 R\d+, c\[0x0\]\[0x380\]', op),
                      f'unexpected router argument before ACQBULK at {pc:#x}: {op}')
        sites[name] = dict(acquire=wait, preexit=[pc for pc, op in code if 'PREEXIT' in op],
                           exits=[pc for pc, op in code if re.search(r'\bEXIT\b', op)])
    check(set(sites) == ACQUIRE_KERNELS, 'missing Direct acquire sites')
    return sites


def audit(root, *, build_only=False):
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
    sites = acquire_sites(rows, (generated.parent/'direct.sass').read_text())
    return dict(arch=image['arch'], abi=image['abi'], image_sha256=image['sha256'],
                image_bytes=len(payload), entries=len(rows), arguments=image['parameters'],
                resources=inventory(rows), acquire_sites=sites, artifacts=artifacts,
                runtime_maps={} if build_only else runtime_maps(root, artifacts))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=HERE/'validation.json')
    ap.add_argument('--write', action='store_true')
    ap.add_argument('--build-only', action='store_true', help='check current binaries before HTTP certification')
    ap.add_argument('--sample-tests', action='store_true', help='run the tests serially and record their maps')
    args = ap.parse_args()
    if args.build_only and (args.write or args.sample_tests):
        ap.error('--build-only is read-only')
    if args.write:
        check_destination(args.out)
        args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.sample_tests:
        if not args.write:
            ap.error('--sample-tests requires --write')
        sample_tests(args.out.parent/'test-maps.json')
    result = audit(args.out.parent, build_only=args.build_only)
    check_public(result, args.out.name)
    if args.write:
        write(args.out, result)
    elif not args.build_only:
        check(result == read(args.out), 'Direct artifacts or library maps changed')
    print(f"{len(result['artifacts'])} binaries, {len(result['runtime_maps'])} process maps, "
          f"{result['entries']} entries and {result['arguments']} arguments verified")


if __name__ == '__main__':
    main()
