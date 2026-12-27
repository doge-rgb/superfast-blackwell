#!/usr/bin/env python3
"""Summarize superfast-profile stderr as sums of CUDA kernel event timings.

A sync group can contain multiple prefill chunks, or a commit and the next
forward pass. Use launch markers to split those groups. M is the embedding
grid width (including decode padding), or the number of committed rows for
tap_commit. Prefill tap projections stay in the prefill pass.
Decode groups for concurrent fixtures include client count, e.g. decode_C16_M16.
This keeps the bandwidth of independent recurrent states out of C=1 timings.
"""
import argparse
from collections import defaultdict
import json


def segments(lines):
    """Yield (kind, launches, fixture) for one contiguous region of a sync group."""
    launches = []
    group = kind = fixture = None
    for line_no, line in enumerate(lines, 1):
        if line.startswith("FIXTURE\t"):
            if launches:
                yield kind, launches, fixture
                launches = []
            _, category, prompt = line.rstrip().split("\t")
            fixture = (category, int(prompt))
            group = kind = None
            continue
        if not line.startswith("GPU\t"):
            continue  # Loader diagnostics share stderr.
        try:
            _, current, ms, x, y, z, name = line.rstrip().split("\t")
            current, x, y, z = map(int, (current, x, y, z))
            ns = round(float(ms) * 1_000_000)
            if ns < 0 or not name or min(current, x, y, z) < 1:
                raise ValueError
        except (ValueError, OverflowError):
            raise ValueError(f"malformed GPU row on line {line_no}") from None

        start = name in ("embedding_gather_kernel", "gather_df2_taps_kernel")
        if name == "embedding_gather_kernel":
            region = "forward"
        elif name == "gather_df2_taps_kernel":
            region = "tap_commit"
        elif name.startswith(("commit_gdn_", "commit_qsa_")):
            region = "state_commit"
        elif name.startswith(("repack_", "build_", "pack_hc8_", "pack_q6_", "pack_target_centers", "target_error_norms")):
            region = "setup"
        elif name.startswith(("copy_phys_page", "set_slot_seq_len", "fill_int32_array")):
            region = "cache"
        elif current != group or kind in ("cache", "setup"):
            region = "other"
        else:
            region = kind
        if launches and (start or region != kind or current != group):
            yield kind, launches, fixture
            launches = []
        group, kind = current, region
        launches.append((name, x, ns))
    if launches:
        yield kind, launches, fixture


def phase(kind, launches):
    if kind == "forward":
        names = [name for name, _, _ in launches]
        width = launches[0][1]
        if any(n.startswith(("df_dyn_conv", "df_candidate_", "df_window_")) for n in names):
            return f"draft_M{width}"
        if any(n.startswith(("gdn_prefill_", "qsa_prefill_")) for n in names):
            return f"prefill_M{width}"
        if any(n.startswith(("gdn_tree_", "gdn_ab_verify", "qsa_idx_proj_verify")) for n in names):
            return f"decode_M{width}"
        return f"unknown_forward_M{width}"
    if kind == "tap_commit":
        # The gather's grid.x counts vector tiles. The FC output RMSNorm
        # launches one block per committed row, also for multi-slot commits.
        for name, x, _ in launches:
            if name.startswith("rms_norm_kernel"):
                return f"tap_commit_M{x}"
    if kind == "other" and any("argmax" in name for name, _, _ in launches):
        return "head_only"
    return kind


def stages(label, launches):
    """Attribute reused projection and quantization kernels by their callers."""
    shared_expert = False
    for i, (name, _, _) in enumerate(launches):
        following = launches[i + 1][0] if i + 1 < len(launches) else ""
        if label in ("cache", "setup", "state_commit", "head_only"):
            yield label
        elif label.startswith("tap_commit"):
            yield "tap_commit"
        elif name.startswith("embedding_"):
            yield "embedding"
        elif label.startswith("draft_"):
            if name.startswith(("df_window_", "df_qk_")):
                yield "draft_attention"
            elif name.startswith("df_candidate_") or following.startswith("df_candidate_"):
                yield "draft_selector"
            elif name.startswith(("planes_", "nvfp4_planes_", "bf16_", "draft_planes_", "draft_bf16_")):
                yield "draft_projections"
            elif name.startswith(("draft_", "cert_head_", "quantize_draft_", "quantize_q8_", "swizzled_q8_")):
                yield "draft_head"
            else:
                yield "draft_norm_conv_activation"
        elif name.startswith(("planes_", "nvfp4_planes_", "draft_planes_", "df_kv_commit",
                              "quantize_row_scaled_", "rms_norm_kernel")):
            yield "tap_commit"
        elif name.startswith(("hc", "gather_hc_")):
            yield "hc"
        elif name.startswith("ple_"):
            yield "ple"
        elif name.startswith("gdn_"):
            yield "gdn"
        elif name.startswith("qsa_"):
            yield "qsa"
        elif name.startswith("moe_softmax"):
            shared_expert = True
            yield "router"
        elif name.startswith("moe_"):
            shared_expert = False
            yield "routed_moe"
        elif name.startswith("bf16_"):
            # Short HC injection uses the same generic matrix kernel as PLE.
            if following.startswith("hc8_f32act_down_or_inj"):
                yield "hc"
            else:
                yield "router" if following.startswith("moe_softmax") else "ple"
        elif name.startswith(("q8_", "swizzled_q8_", "pack_head", "cert_head_", "target_bounds_",
                              "logits_", "final_argmax")) or (
            name.startswith("quantize_q8_") and following.startswith(("pack_head", "swizzled_q8_", "cert_head_"))
        ):
            yield "target_head"
        elif name.startswith("dense_i8_"):
            yield "dense_q6"
        elif name.startswith(("quantize_q6_", "quantize_q8_", "swizzled_q6_", "direct_q6_", "swiglu_")):
            yield "shared_expert" if shared_expert else "dense_q6"
        else:
            yield "other"


def summarize(lines):
    stats = defaultdict(lambda: {"passes": 0, "stages": defaultdict(list), "kernels": defaultdict(list)})
    by_fixture = {}
    for kind, launches, fixture in segments(lines):
        label = phase(kind, launches)
        by_stage = None
        if fixture and label.startswith(("decode_", "draft_", "tap_commit_", "prefill_")):
            category, prompt = fixture
            row = by_fixture.setdefault(category, {"prompt_tokens": prompt or None, "phases": {}})
            phase_name = label.rsplit("_M", 1)[0]
            records = row["phases"].setdefault(phase_name, {"passes": 0, "stages": defaultdict(int)})
            records["passes"] += 1
            by_stage = records["stages"]
            if phase_name == "decode" and category.startswith("C") and category[1:].isdigit() and int(category[1:]) > 1:
                label = f"decode_{category}_{label.rsplit('_', 1)[1]}"
        group = stats[label]
        group["passes"] += 1
        for stage, (name, _, ns) in zip(stages(label, launches), launches):
            if by_stage is not None:
                by_stage[stage] += ns
            group["stages"][stage].append(ns)
            group["kernels"][name].append(ns)
    if not stats:
        raise ValueError("no GPU events found in the input")
    output = {}
    for label, group in sorted(stats.items()):
        passes = group["passes"]
        total = sum(map(sum, group["kernels"].values()))
        entry = output[label] = dict(passes=passes, launches=sum(map(len, group["kernels"].values())),
                                     total_ms=total / 1e6, avg_ms=round(total / passes / 1e6, 6))
        for category in ("stages", "kernels"):
            breakdown = entry[category] = {}
            for name, values in sorted(group[category].items(), key=lambda kv: -sum(kv[1])):
                ms = sum(values) / 1e6
                breakdown[name] = dict(launches=len(values), total_ms=ms,
                                       ms_per_launch=round(ms / len(values), 6),
                                       ms_per_pass=round(ms / passes, 6))
    for row in by_fixture.values():
        for records in row["phases"].values():
            values = records.pop("stages")
            records["ms_per_pass"] = {
                key: round(ns / (1e6 * records["passes"]), 6) for key, ns in values.items()
            }
    return {"fixtures": by_fixture, "launches": sum(p["launches"] for p in output.values()),
            "total_ms": round(sum(p["total_ms"] for p in output.values()), 6), "phases": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=argparse.FileType("r"), help="stderr TSV or - for stdin")
    parser.add_argument("-o", "--output", help="write JSON here instead of stdout")
    args = parser.parse_args()
    try:
        result = summarize(args.trace)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output and args.output != "-":
        with open(args.output, "w") as dest:
            json.dump(result, dest, indent=2)
            dest.write("\n")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
