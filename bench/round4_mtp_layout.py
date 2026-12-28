"""Read-only CPU check of the native MTP dense and Q2_0 expert sections.
Run after sourcing scripts/env_cuda.sh. No forwards or timings are inferred.
"""
import json
import math
import os
import struct

def inspect(pack):
    pack.seek(12)
    sections = struct.unpack("<I", pack.read(4))[0]
    assert 0 < sections < 4096
    pack.seek(64)
    entries = {}
    for _ in range(sections):
        name, offset, size = struct.unpack_from("<64sQQ", pack.read(128))
        entries[name.rstrip(b"\x00").decode()] = offset, size
    def section(key):
        offset, size = entries[key]
        pack.seek(offset)
        return pack.read(size)
    dense = {}
    tail = 0
    for row in section("mtp/dense.index").decode().splitlines():
        name, encoding, *sizes = row.split()
        m, n, offset, size = map(int, sizes)
        assert offset == tail and size == {"q8_0": m*n//32*34, "bf16": m*n*2, "f32": m*n*4}[encoding]
        assert name not in dense
        dense[name] = (encoding, m, n, offset, size)
        tail += size
    assert tail == entries["mtp/dense"][1]
    hidden, ff = dense["mlp.shared_expert.down_proj.weight"][1:3]
    experts = dense["mlp.gate.weight"][1]
    assert hidden % 64 == 0 and ff % 64 == 0
    codes = hidden * ff // 4
    scales = hidden * ff // 64 * 2
    blob = 3 * (codes + scales)
    offset, size = entries["mtp/experts"]
    assert size == blob * experts
    layout = {
        "gate_up_codes": 0,
        "down_codes": 2 * codes,
        "gate_up_scales": 3 * codes,
        "down_scales": 3 * codes + 2 * scales,
    }
    sampled = {}
    for expert in [0, experts // 2, experts - 1]:
        pack.seek(offset + expert * blob)
        raw = pack.read(blob)
        ds = struct.unpack_from(f"<{3 * scales // 2}e", raw, 3 * codes)
        assert all(math.isfinite(d) for d in ds)
        # Cross-check the sign correction for unit-scale synthetic Q8 inputs
        # against explicit scalar dequantization of one row per projection.
        dots = []
        for c, s, width in [(0, 3*codes, hidden),
                            (hidden//4, 3*codes+hidden//32, hidden),
                            (2*codes, 3*codes+2*scales, ff)]:
            scalar = 0.0
            integer = 0.0
            for j in range(0, width, 64):
                delta = struct.unpack_from("<e", raw, s + j//32)[0]
                w = [(raw[c+(j+i)//4] >> (2*(i%4))) & 3 for i in range(64)]
                x = [((i+j)*41+13)%255-127 for i in range(64)]
                scalar += sum(delta*(q-1)*a for q, a in zip(w,x))
                integer += delta*(sum(q*a for q, a in zip(w,x))-sum(x))
            assert scalar == integer
            dots.append(integer)
        sampled[expert] = {"scale_range": [min(ds),max(ds)], "synthetic_q8_dots": dots}
    return {
        "kind": "CPU layout and arithmetic only",
        "mtp_dense_bytes": tail,
        "mtp_dense_tensors": len(dense),
        "mtp_experts_bytes": size,
        "experts": experts,
        "expert_bytes": blob,
        "expert_hidden": hidden,
        "expert_ff": ff,
        "expert_plane_byte_offsets": layout,
        "samples": sampled,
    }

if __name__ == "__main__":
    with open(os.environ["SF_MODEL"], "rb") as pack:
        print(json.dumps(inspect(pack), indent=2))
