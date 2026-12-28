#!/usr/bin/env python3
"""Link locally built sm_121a ELF objects into a reloc-free image + typed host ABI."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import subprocess
import sys


def require(ok, what):
    if not ok:
        raise ValueError(what)


def elf(path):
    raw = path.read_bytes()
    ident, typ, machine, ver, _, _, shoff, flags, _, _, _, stride, count, shstrndx = \
        struct.unpack_from('<16sHHI3QI6H', raw)
    require(ident[:9] == b'\x7fELF\x02\x01\x01\x41\x08' and
            (typ, machine, ver, flags, stride) == (2,190,1,0x06007902,64), path)
    require(shstrndx < count and shoff + stride * count <= len(raw), ('section table', path))

    def data(pos, size):
        require(pos + size <= len(raw), (path, pos, size))
        return raw[pos:pos+size]

    def string(buf, offset):
        return buf[offset:buf.index(b'\0', offset)].decode()

    table = []
    for i in range(count):
        ns, stype, fl, va, off, size, link, info, align, ent = \
            struct.unpack_from('<IIQQQQIIQQ', raw, shoff + i * stride)
        table.append(dict(index=i, name=ns, type=stype, flags=fl, va=va, off=off,
                          size=size, link=link, info=info, align=align, entsize=ent,
                          data=data(off, size) if stype != 8 else b''))
    for sec in table:
        sec['name'] = string(table[shstrndx]['data'], sec['name'])
    sections = {sec['name']: sec for sec in table}
    require(len(sections) == len(table), path)
    syms = []
    symtab = sections['.symtab']
    for name, info, other, ndx, val, size in struct.iter_unpack('<IBBHQQ', symtab['data']):
        sym = string(table[symtab['link']]['data'], name)
        syms.append(dict(name=sym, type=info&15, bind=info>>4, other=other, section=ndx,
                         offset=val, size=size))
    return sections, table, syms


def records(raw):
    cursor = 0
    while cursor < len(raw):
        typ, tag, n = struct.unpack_from('<BBH', raw, cursor)
        cursor += 4
        if typ == 4:
            require(cursor + n <= len(raw) and n % 4 == 0, (tag, n, cursor))
            vals = list(struct.unpack_from(f'<{n//4}I', raw, cursor))
            cursor += n
        else:
            require(typ in (2, 3) and (typ != 2 or n < 256), (typ, tag, n))
            vals = [n]
        yield (typ, tag), vals


# This is deliberately an allowlist for this toolchain, not a general linker.
# In particular, MERC metadata and debug-frame relocations are not SASS.
STATIC_SECTIONS = {
    '', '.shstrtab', '.strtab', '.symtab', '.debug_frame', '.note.nv.tkinfo',
    '.note.nv.cuinfo', '.nv.info', '.nv.compat', '.nv.callgraph', '.rela.debug_frame',
    '.nv.shared.reserved.0', '.nv.merc.debug_frame', '.nv.merc.nv.info',
    '.nv.merc.rela.debug_frame', '.nv.merc.nv.shared.reserved.0', '.nv.merc.symtab',
    '.nv.constant3', '.nv.merc.nv.constant.user',
}
ENTRY_SECTIONS = (
    '.nv.info.', '.nv.constant0.', '.nv.constant2.', '.nv.shared.', '.text.',
    '.rela.text.', '.rela.nv.constant2.', '.nv.capmerc.text.', '.nv.merc.nv.info.',
    '.nv.merc.rela.text.', '.nv.merc.nv.constant.optimizer.',
    '.nv.merc.rela.nv.constant.optimizer.',
)
SUPPORTED_TAGS = {
    2: {0x4a, 0x4c}, 3: {0x19, 0x1b, 0x38, 0x50, 0x5f},
    4: {0x05, 0x0a, 0x11, 0x12, 0x17, 0x1c, 0x1e, 0x28, 0x29, 0x2f,
        0x31, 0x34, 0x36, 0x37, 0x39, 0x44},
}


def attributes(section):
    for (fmt, tag), values in records(section['data']):
        require(tag in SUPPORTED_TAGS[fmt], ('unsupported .nv.info attribute', fmt, hex(tag)))
        yield tag, values


def entry_name(signature):
    # c++filt output includes compiler-local anonymous namespace names.
    name = signature.removeprefix('void ').replace('(anonymous namespace)::', '')
    name = re.sub(r'(?:\w+::)+', '', name)
    name = re.sub(r'\(KvPrecision\)(\d+)', r'\1', name)
    name = name.split('(')[0].replace(' ', '')
    require(re.fullmatch(r'\w+(<\w+(,\w+)*>)?', name), signature)
    return name


def module(path, image):
    sections, table, symbols = elf(path)
    texts = {n[6:]: s for n, s in sections.items() if n.startswith('.text.')}
    require(texts, ('no kernels', path))
    for name, s in sections.items():
        require(name in STATIC_SECTIONS or any(name.startswith(pre) and name[len(pre):] in texts
                                                for pre in ENTRY_SECTIONS), ('unknown section', name))
        if name.startswith('.rela.') and name != '.rela.debug_frame':
            require(s['size'] == 0, ('unsupported native relocation', name))
        if s['type'] in (4, 9, 0x70000082) and s['size']:
            target = table[s['info']]['name']
            require(target == '.debug_frame' or target.startswith(('.nv.merc.', '.nv.capmerc.')),
                    ('native relocation', name, target))
        if s['flags'] & 2 and not s['flags'] & 0x10000000:
            require(name == '.nv.constant3' or name.startswith(
                    ('.text.', '.nv.constant0.', '.nv.constant2.', '.nv.shared.')), name)

    def append(name):
        if name not in sections:
            return 0, 0
        s = sections[name]
        require(s['type'] == 1 and s['flags'] & 2 and s['align'] and 256 % s['align'] == 0,
                ('invalid image section', name))
        image.extend(bytes(-len(image) % 256))
        offset = len(image)
        image.extend(s['data'])
        return offset, s['size']

    global_info = defaultdict(dict)
    for tag, (idx, value) in attributes(sections['.nv.info']):
        require(tag not in global_info[idx], ('duplicate attribute', tag))
        global_info[idx][tag] = value

    cbuf3 = append('.nv.constant3')
    signatures = subprocess.check_output(['c++filt'], text=True, input='\n'.join(texts)+'\n')
    for (sym, text), signature in zip(texts.items(), signatures.splitlines(), strict=True):
        entry = symbols[text['info']]
        require((entry['name'], entry['section'], entry['type'], entry['other']) ==
                (sym, text['index'], 2, 16), entry)
        require(text['flags'] & 4 and text['size'] and text['size'] % 16 == 0, sym)
        info = sections['.nv.info.' + sym]
        params, attrs = [], {}
        for tag, words in attributes(info):
            if tag == 0x17:  # EIATTR_KPARAM_INFO
                index, packed, flags = words
                require(index == 0, sym)
                params.append((packed & 65535, packed >> 16, flags >> 18, (flags >> 8) & 15))
            else:
                require(tag not in attrs, ('duplicate attribute', tag))
                attrs[tag] = words
        params.sort()
        c0 = sections['.nv.constant0.' + sym]
        idx, bank = attrs[0x0a]  # EIATTR_PARAM_CBANK
        arg_size = bank >> 16
        require(bank & 65535 == 0x380 and attrs[0x19] == [arg_size] and
                c0['index'] == symbols[idx]['section'] and c0['info'] == info['info'] == text['index']
                and c0['size'] == 0x380 + arg_size and not any(c0['data']), ('cbuf0', sym))
        end = 0
        for i, (ordinal, offset, size, space) in enumerate(params):
            require(i == ordinal and end <= offset and size > 0 and space in (0, 5)
                    and (space != 5 or size == 8), (sym, i, offset, size, space))
            end = offset + size
        require(end <= arg_size, ('argument overflow', sym))
        meta = global_info[text['info']]
        require(meta[0x11] == meta[0x12] == 0 and meta.get(0x1e, 0) == 0, ('stack', sym))
        smem = sections.get('.nv.shared.' + sym, {}).get('size', 0)
        maximum = attrs.get(5, [1024, 1, 1])
        require(maximum[1:] == [1, 1] and 0 < maximum[0] <= 1024, maximum)
        require(0 < meta[0x2f] <= 255 and smem <= 100 * 1024 and
                attrs.get(0x4c, [0])[0] <= 1 and attrs.get(0x38, [0])[0] <= 1,
                ('unsupported resource profile', sym))
        offset, size = append('.text.' + sym)
        cbuf2 = append('.nv.constant2.' + sym)
        yield dict(module=path.stem, symbol=sym, name=entry_name(signature), signature=signature,
                   offset=offset, size=size, regs=meta[0x2f], smem=smem,
                   barriers=attrs.get(0x4c, [0])[0], mbarriers=attrs.get(0x38, [0])[0],
                   max_threads=maximum[0], cbuf2=cbuf2, cbuf3=cbuf3,
                   arg_size=arg_size, params=[p[1:] for p in params],
                   warp_offsets=attrs.get(0x31, []), coop_offsets=attrs.get(0x28, []))


def write_catalog(out, kernels, image_size):
    rows, params, keys, schema = [], [], set(), []
    for k in kernels:
        key = k['module'] + '::' + k['name']
        require(key not in keys, ('ambiguous entry point', key))
        keys.add(key)
        name = json.dumps(k['name'])
        layout = [k[x] for x in ('offset', 'size', 'regs', 'smem', 'barriers', 'mbarriers',
                                 'max_threads')] + [*k['cbuf2'], *k['cbuf3'], k['arg_size']]
        schema.append(f'    {{"{key}", {len(params)}, {len(k["params"])}, {k["arg_size"]}}},')
        rows.append(f'    {{{name}, {", ".join(map(str, layout))}, '
                    f'parameters + {len(params)}, {len(k["params"])}' + '},')
        params.extend(f'    {{{pos}, {size}, {space}}},' for pos, size, space in k['params'])

    (out / 'catalog.cpp').write_text('''#include "direct_image.hpp"
#include <cstring>
namespace sf::direct {
static constexpr Param parameters[] = {
''' + '\n'.join(params) + '''
};
const Kernel kernels[] = {
''' + '\n'.join(rows) + '''
};
const std::size_t kernel_count = sizeof(kernels) / sizeof(kernels[0]);
const std::size_t image_size = ''' + str(image_size) + ''';
const Kernel* lookup(const char* name) noexcept {
    for (const auto& k : kernels)
        if (!std::strcmp(k.name, name)) return &k;
    return nullptr;
}
} // namespace sf::direct
''')
    (out / 'direct_generated.hpp').write_text('''#pragma once
#include "sf_gpu.hpp"
#include "direct_image.hpp"
#include <array>
#include <cstring>
#include <string_view>
#include <type_traits>
#include <utility>

namespace sf::image {
namespace {
constexpr direct::Param fields[] = {
''' + '\n'.join(params) + '''
};
struct Layout {
    std::string_view key;
    unsigned first, count, bytes;
};
constexpr Layout layouts[] = {
''' + '\n'.join(schema) + '''
};

constexpr unsigned index(std::string_view key) {
    for (unsigned i = 0; i < std::size(layouts); ++i)
        if (key == layouts[i].key) return i;
    return ~0u;
}

// Args have already been converted by the typed kernel stub. Keep the ELF
// offsets (including holes) rather than inferring ABI alignment from C++.
template<unsigned I, class... Args>
inline cudaError_t pack(dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                        bool pdl, const Args&... args) {
    static_assert(I < std::size(layouts), "unknown sm_121a kernel");
    constexpr auto layout = layouts[I];
    static_assert(sizeof...(Args) == layout.count);
    static_assert((std::is_trivially_copyable_v<Args> && ...));
    alignas(16) std::array<unsigned char, layout.bytes> bytes{};
    [&]<size_t... J>(std::index_sequence<J...>) {
        static_assert(((sizeof(Args) == fields[layout.first + J].size) && ...),
                      "cubin parameter width mismatch");
        static_assert((((fields[layout.first + J].space == 5) == std::is_pointer_v<Args>) && ...),
                      "cubin parameter address space mismatch");
        (std::memcpy(bytes.data() + fields[layout.first + J].offset, &args, sizeof(Args)), ...);
    }(std::index_sequence_for<Args...>{});
    return gpu::launch(I, grid, block, smem, stream, pdl, bytes.data(), bytes.size());
}
} // namespace
} // namespace sf::image
''')


def main(out, paths):
    image, kernels = bytearray(), []
    for path in paths:
        try:
            kernels.extend(module(path, image))
        except Exception as exc:
            raise ValueError(f'{path}: {exc}') from exc
    image.extend(bytes(-len(image) % 256))
    require(0 < len(image) < 2**32, 'invalid direct image size')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'image.bin').write_bytes(image)
    (out / 'image.S').write_text(f'''.section .rodata.sf_image,"a",@progbits
.balign 256
.globl sf_direct_image
.hidden sf_direct_image
.type sf_direct_image, %object
sf_direct_image:
.incbin "{out / 'image.bin'}"
.size sf_direct_image, . - sf_direct_image
.section .note.GNU-stack,"",@progbits
''')
    meta = dict(arch='sm_121a', abi=8, bytes=len(image), sha256=sha256(image).hexdigest(),
                kernels=kernels, parameters=sum(len(k['params']) for k in kernels))
    (out / 'image.json').write_text(json.dumps(meta, indent=2) + '\n')
    write_catalog(out, kernels, len(image))
    print(f'{out}: {len(kernels)} entries, {meta["parameters"]} parameters, {len(image)} bytes')


if __name__ == '__main__':
    main(Path(sys.argv[1]), list(map(Path, sys.argv[2:])))
