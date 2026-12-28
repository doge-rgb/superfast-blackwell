#!/usr/bin/env python3
"""Generate C++20 launch wrappers from this project's mixed device/host files.

Each kernel retains its declared C++ arguments and template parameters. C++
therefore performs the usual implicit conversions and template deduction before
packing. The restricted declaration grammar deliberately fails on new shapes.
"""
from pathlib import Path
import re
import sys


def lexical_view(text):
    """Keep offsets and line breaks, removing comments and literal contents."""
    def blank(m):
        return re.sub(r'[^\n]', ' ', m[0])
    return re.sub(r"""//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""", blank, text)


def close_brace(view, start):
    depth = 0
    for match in re.finditer(r'[{}]', view[start:]):
        depth += 1 if match[0] == '{' else -1
        if not depth:
            return start + match.end()
    raise ValueError("unbalanced kernel body")


def wrapper(module, tpl, signature):
    signature = re.sub(r'__launch_bounds__\([^()]*\)', ' ', signature)
    m = re.fullmatch(r'\s*void\s+(\w+)\s*\(([\s\S]*)\)\s*', signature)
    if not m:
        raise ValueError('unsupported kernel signature ' + signature)
    name, params = m.groups()
    names = []
    for param in params.split(','):
        declaration = param.split('=', 1)[0].strip()
        p = re.fullmatch(r'[^=]*[ *]([a-zA-Z_]\w*)', declaration, re.S)
        if not p:
            raise ValueError('unsupported parameter ' + name + ' ' + param)
        names.append(p[1])
    special = []
    if tpl:
        for arg in tpl.split(','):
            kind, argname = arg.split('=')[0].split()
            if kind in ('class', 'typename'):
                argname = 'std::type_identity<' + argname + '>{}'
            special.append(', ' + argname)
    return f'''static inline cudaError_t {name}(dim3 sf_grid, dim3 sf_block, size_t sf_smem, cudaStream_t sf_stream, bool sf_pdl,
{params}) {{
    constexpr unsigned sf_index = ::sf::gpu::entry("{module}::{name}"{''.join(special)});
    static_assert(sf_index != ~0u, "missing device entry {module}::{name}");
    return ::sf::image::pack<sf_index>(sf_grid, sf_block, sf_smem, sf_stream, sf_pdl, {', '.join(names)});
}}'''


def launch(m):
    parts = []
    start = depth = 0
    for i, c in enumerate(m[1]):
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
        elif c == ',' and depth == 0:
            parts.append(m[1][start:i])
            start = i + 1
    parts.append(m[1][start:])
    if depth or not 2 <= len(parts) <= 4:
        raise ValueError('unsupported launch ' + m[0])
    if len(parts) == 2:
        parts.append('0')
    if len(parts) == 3:
        parts.append('nullptr')
    return '(' + ','.join(parts) + ', false, '


def generate(path):
    text = path.read_text()
    def q6(m):
        helper = path.parent / m[1]
        return (f'#line 2 "{helper}"\n' + helper.read_text().split('\n',1)[1]
                + f'#line {text.count(chr(10),0,m.end())+1} "{path}"')
    text = re.sub(r'^#include "([^"]*sf_q6_prefill.cuh)"', q6, text, flags=re.M)
    text = re.sub(r'^#include <cuda_\w+\.h>', '', text, flags=re.M)
    text = text.replace('__host__ __device__ __forceinline__','inline')
    view = lexical_view(text)
    pattern = re.compile(r'^[ \t]*(?:template\s*<([^\n]*)>\s*)?(__global__|__device__|__constant__)\b', re.M)
    result = []
    i = 0
    while m := pattern.search(view,i):
        start = view.index('{', m.end())
        while m[2] == '__global__' and view[start:start+2] == '{}':
            start = view.index('{',start+2)
        end = close_brace(view, start)
        replacement = ''
        if m[2] == '__global__':
            replacement = text[m.start():m.start(2)] + wrapper(path.stem, m[1], view[m.end():start])
        elif m[2] == '__constant__':
            end = view.index(';', end) + 1
        lines = view.count('\n',m.start(),end)
        if replacement.count('\n') > lines:
            replacement = ' '.join(replacement.split())
        result.append(text[i:m.start()] + replacement + '\n' * (lines - replacement.count('\n')))
        i = end
    result.append(text[i:])
    body = ''.join(result)
    # Rewrite only executable launch sites. A string or comment containing
    # triple angle brackets must not consume the next real launch.
    sites = re.finditer(r'<<<([^;]*?)>>>\s*\(', lexical_view(body))
    result = []
    i = 0
    for m in sites:
        result.extend((body[i:m.start()], launch(m)))
        i = m.end()
    result.append(body[i:])
    body = ''.join(result)
    if re.search(r'<<<|__global__|__device__|__constant__', lexical_view(body)):
        raise ValueError(f'{path}: unsupported CUDA syntax in host code')
    print('#include "sf_direct_entry.hpp"')
    print(f'#line 1 "{path}"')
    print(body)


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
