#!/usr/bin/env python3
"""Generate bilingual (English & Chinese) SVG Roofline line charts for README.md and README.zh-CN.md.

Final-state hardware vs. achieved charts (no round/wave labels):
  - Panel A: Single-stream verify step latency vs. tree width M (M=1..16), comparing GB10B 273 GB/s pin peak floor,
    250 GB/s sustained LPDDR5X floor, Zero-CUDA Direct 40-layer step curve, and measured HTTP workloads.
  - Panel B: End-to-end throughput scaling across concurrency C=1..64 (Zero-CUDA Direct vs CUDA Graph vs Basalt 0.10.0)
    against the 500 tok/s reference line, illustrating the C=1 open-ended entropy bound vs C=64 & code-edit throughput.
"""
from __future__ import annotations

from html import escape
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMP_JSON = ROOT / "bench" / "results" / "round11" / "comparison.json"
ASSETS_DIR = ROOT / "docs" / "assets"

M_POINTS = [1, 2, 4, 6, 8, 10, 12, 16]
UNIQUE_EXPERTS = [8.00, 12.88, 19.43, 23.93, 27.48, 30.45, 33.08, 37.40]
MOE_40L_MS = [3.48, 5.21, 6.62, 8.20, 9.06, 10.11, 10.69, 12.03]

NON_ROUTED_GB = 2.422
GB_PER_EXPERT_40L = 0.07078
NON_MOE_MEASURED_MS = 9.55


def build_svg(lang: str, comp: dict) -> str:
    zh = lang == "zh"
    font = (
        "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', "
        "'Hiragino Sans GB', 'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif"
    )
    mono = "'JetBrains Mono', 'SFMono-Regular', Consolas, 'Liberation Mono', monospace"
    halo = 'paint-order="stroke" stroke="#ffffff" stroke-width="3.6" stroke-linejoin="round"'

    single = comp["paired"]["single"]
    conc = comp["paired"]["concurrency"]

    traffic_gb = [NON_ROUTED_GB + GB_PER_EXPERT_40L * u for u in UNIQUE_EXPERTS]
    floor_273 = [g / 273.0 * 1000.0 for g in traffic_gb]
    floor_250 = [g / 250.0 * 1000.0 for g in traffic_gb]
    direct_curve = [NON_MOE_MEASURED_MS + m_ms for m_ms in MOE_40L_MS]

    c_keys = ["1", "2", "4", "8", "16", "32", "64"]
    c_vals = [int(k) for k in c_keys]
    e2e_direct = [conc[k]["e2e"][0] for k in c_keys]
    e2e_cuda = [conc[k]["e2e"][1] for k in c_keys]
    e2e_basalt = [conc[k]["e2e"][2] for k in c_keys]

    W, H = 1240, 560

    ax1_x0, ax1_x1 = 78, 578
    ax1_y0, ax1_y1 = 112, 462
    m_min, m_max = 1.0, 16.0
    y1_min, y1_max = 8.0, 26.0

    def x1(m: float) -> float:
        return ax1_x0 + (m - m_min) / (m_max - m_min) * (ax1_x1 - ax1_x0)

    def y1(ms: float) -> float:
        return ax1_y1 - (ms - y1_min) / (y1_max - y1_min) * (ax1_y1 - ax1_y0)

    ax2_x0, ax2_x1 = 682, 1196
    ax2_y0, ax2_y1 = 112, 462
    y2_min, y2_max = 0.0, 600.0

    def x2(c: float) -> float:
        return ax2_x0 + (math.log2(c) / 6.0) * (ax2_x1 - ax2_x0)

    def y2(tps: float) -> float:
        return ax2_y1 - (tps - y2_min) / (y2_max - y2_min) * (ax2_y1 - ax2_y0)

    def polyline(pts: list[tuple[float, float]]) -> str:
        return " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)

    out: list[str] = []
    a = out.append

    title_main = (
        "GB10B (sm_121a) 物理屋顶线：单步带宽下限逼近度与端到端吞吐扩展"
        if zh
        else "GB10B (sm_121a) Physical Roofline: Step-Latency Floor Utilization & E2E Throughput Scaling"
    )
    subtitle_main = (
        "Qwen4-35B-A3B NVFP4 + DFlash2 · 1M 上下文 · 64 槽 · 256-bit LPDDR5X (持续 250 GB/s / 理论峰值 273 GB/s) · 零漂移无损验证"
        if zh
        else "Qwen4-35B-A3B NVFP4 + DFlash2 · 1M Context · 64 Slots · 256-bit LPDDR5X (250 GB/s Sustained / 273 GB/s Pin Peak) · Lossless 0-Drift"
    )

    a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{escape(title_main)}">')
    a("<defs>")
    a('  <linearGradient id="bgGrad" x1="0" y1="0" x2="0" y2="1">')
    a('    <stop offset="0%" stop-color="#ffffff"/>')
    a('    <stop offset="100%" stop-color="#f8fafc"/>')
    a("  </linearGradient>")
    a('  <linearGradient id="roofBand" x1="0" y1="0" x2="0" y2="1">')
    a('    <stop offset="0%" stop-color="#10b981" stop-opacity="0.18"/>')
    a('    <stop offset="100%" stop-color="#f59e0b" stop-opacity="0.10"/>')
    a("  </linearGradient>")
    a('  <linearGradient id="gapBand" x1="0" y1="0" x2="0" y2="1">')
    a('    <stop offset="0%" stop-color="#0284c7" stop-opacity="0.11"/>')
    a('    <stop offset="100%" stop-color="#10b981" stop-opacity="0.05"/>')
    a("  </linearGradient>")
    a("</defs>")

    a(f'<rect x="2" y="2" width="{W - 4}" height="{H - 4}" rx="14" fill="url(#bgGrad)" stroke="#cbd5e1" stroke-width="1.5"/>')
    a(f'<text x="28" y="34" font-family="{font}" font-size="18.5" font-weight="700" fill="#0f172a">{escape(title_main)}</text>')
    a(f'<text x="28" y="55" font-family="{font}" font-size="12.2" fill="#475569">{escape(subtitle_main)}</text>')

    a('<rect x="20" y="68" width="584" height="474" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    a('<rect x="620" y="68" width="600" height="474" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')

    # =========================================================================
    # PANEL A: Step Latency vs Tree Width M (ms/step)
    # =========================================================================
    p1_title = (
        "A. 单步验证耗时 vs 投机树宽 M（达 250 GB/s 持续带宽下限 89%–96%）"
        if zh
        else "A. Verify Step Latency vs. Tree Width M (89%–96% of 250 GB/s Floor)"
    )
    a(f'<text x="36" y="92" font-family="{font}" font-size="14" font-weight="700" fill="#0f172a">{escape(p1_title)}</text>')

    for ms_tick in range(8, 27, 2):
        yy = y1(ms_tick)
        a(f'<line x1="{ax1_x0}" y1="{yy:.1f}" x2="{ax1_x1}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        a(f'<text x="{ax1_x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{mono}" font-size="11" fill="#475569">{ms_tick}</text>')

    for m_val, gb_val in zip(M_POINTS, traffic_gb):
        xx = x1(m_val)
        a(f'<line x1="{xx:.1f}" y1="{ax1_y0}" x2="{xx:.1f}" y2="{ax1_y1}" stroke="#f1f5f9" stroke-width="1"/>')
        a(f'<line x1="{xx:.1f}" y1="{ax1_y1}" x2="{xx:.1f}" y2="{ax1_y1 + 5}" stroke="#94a3b8" stroke-width="1"/>')
        a(f'<text x="{xx:.1f}" y="{ax1_y1 + 18}" text-anchor="middle" font-family="{mono}" font-size="11" font-weight="600" fill="#1e293b">M={m_val}</text>')
        if m_val in (1, 4, 8, 12, 16):
            a(f'<text x="{xx:.1f}" y="{ax1_y1 + 32}" text-anchor="middle" font-family="{mono}" font-size="9.6" fill="#64748b">{gb_val:.1f}GB</text>')

    a(f'<line x1="{ax1_x0}" y1="{ax1_y0}" x2="{ax1_x0}" y2="{ax1_y1}" stroke="#64748b" stroke-width="1.3"/>')
    a(f'<line x1="{ax1_x0}" y1="{ax1_y1}" x2="{ax1_x1}" y2="{ax1_y1}" stroke="#64748b" stroke-width="1.3"/>')

    y1_axis_lbl = "单步验证耗时 (ms/步，越低越快)" if zh else "Verify Step Time (ms/step, lower is faster)"
    x1_axis_lbl = (
        "投机验证树宽 M（下方为每步冷读取权重+状态总流量 GB/步）"
        if zh
        else "Speculative Verify Width M (with cold DRAM traffic GB/step)"
    )
    a(f'<text x="26" y="{(ax1_y0 + ax1_y1) / 2:.1f}" text-anchor="middle" font-family="{font}" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 26 {(ax1_y0 + ax1_y1) / 2:.1f})">{escape(y1_axis_lbl)}</text>')
    a(f'<text x="{(ax1_x0 + ax1_x1) / 2:.1f}" y="514" text-anchor="middle" font-family="{font}" font-size="11.5" font-weight="600" fill="#334155">{escape(x1_axis_lbl)}</text>')

    pts_273 = [(x1(m), y1(v)) for m, v in zip(M_POINTS, floor_273)]
    pts_250 = [(x1(m), y1(v)) for m, v in zip(M_POINTS, floor_250)]
    pts_dir = [(x1(m), y1(v)) for m, v in zip(M_POINTS, direct_curve)]

    a(f'<polygon points="{polyline(pts_250 + list(reversed(pts_273)))}" fill="url(#roofBand)"/>')
    a(f'<polygon points="{polyline(pts_dir + list(reversed(pts_250)))}" fill="url(#gapBand)"/>')

    a(f'<polyline points="{polyline(pts_273)}" fill="none" stroke="#d97706" stroke-width="2.1" stroke-dasharray="5,4"/>')
    a(f'<polyline points="{polyline(pts_250)}" fill="none" stroke="#059669" stroke-width="2.4" stroke-dasharray="7,4"/>')
    a(f'<polyline points="{polyline(pts_dir)}" fill="none" stroke="#0284c7" stroke-width="3.0"/>')

    for px, py in pts_273:
        a(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.0" fill="#ffffff" stroke="#d97706" stroke-width="1.8"/>')
    for px, py in pts_250:
        a(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="#ffffff" stroke="#059669" stroke-width="2.0"/>')
    for px, py in pts_dir:
        a(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.0" fill="#0284c7" stroke="#ffffff" stroke-width="1.5"/>')

    x_m8 = x1(8)
    y_m8_floor = y1(floor_250[4])
    y_m8_meas = y1(single["story_repeat"]["ms_per_step"])
    a(f'<line x1="{x_m8:.1f}" y1="{y_m8_meas:.1f}" x2="{x_m8:.1f}" y2="{y_m8_floor:.1f}" stroke="#0f172a" stroke-width="1.5"/>')

    workloads_p1 = [
        (
            1.0,
            13.35,
            "M=1 贪心 13.35ms (89.5%)" if zh else "M=1 Greedy 13.35ms (89.5%)",
            5,
            -21,
            "start",
        ),
        (
            8.0,
            single["story_repeat"]["ms_per_step"],
            f"Story {single['story_repeat']['ms_per_step']:.2f}ms (94.7%)"
            if not zh
            else f"Story {single['story_repeat']['ms_per_step']:.2f}ms (94.7%)",
            -8,
            -14,
            "end",
        ),
        (
            10.0,
            single["short_chat"]["ms_per_step"],
            f"Short chat {single['short_chat']['ms_per_step']:.2f}ms"
            if not zh
            else f"简短对话 {single['short_chat']['ms_per_step']:.2f}ms",
            -8,
            -11,
            "end",
        ),
        (
            12.0,
            single["python"]["ms_per_step"],
            f"Python {single['python']['ms_per_step']:.2f}ms (92.0%)",
            0,
            -11,
            "middle",
        ),
        (
            12.0,
            single["reasoning"]["ms_per_step"],
            f"Reasoning {single['reasoning']['ms_per_step']:.2f}ms",
            9,
            4,
            "start",
        ),
    ]
    for mw, m_ms, lbl, dx, dy, anchor in workloads_p1:
        wx, wy = x1(mw), y1(m_ms)
        a(
            f'<polygon points="{wx:.1f},{wy - 5.5:.1f} {wx + 5.5:.1f},{wy:.1f} '
            f'{wx:.1f},{wy + 5.5:.1f} {wx - 5.5:.1f},{wy:.1f}" '
            f'fill="#e11d48" stroke="#ffffff" stroke-width="1.3"/>'
        )
        a(
            f'<text x="{wx + dx:.1f}" y="{wy + dy:.1f}" text-anchor="{anchor}" {halo} '
            f'font-family="{font}" font-size="10.4" font-weight="700" fill="#be123c">{escape(lbl)}</text>'
        )

    lbl_250 = "250 GB/s 持续带宽下限" if zh else "250 GB/s Sustained Floor"
    lbl_273 = "273 GB/s 理论峰值下限" if zh else "273 GB/s Pin Peak Floor"
    a(f'<text x="{x1(15.7):.1f}" y="{y1(floor_250[-1]) + 15:.1f}" text-anchor="end" {halo} font-family="{font}" font-size="10.4" font-weight="700" fill="#047857">{escape(lbl_250)}</text>')
    a(f'<text x="{x1(15.7):.1f}" y="{y1(floor_273[-1]) + 21:.1f}" text-anchor="end" {halo} font-family="{font}" font-size="10.2" font-weight="700" fill="#b45309">{escape(lbl_273)}</text>')

    # Legend Box Panel A
    a(f'<rect x="{ax1_x0 + 10}" y="{ax1_y0 + 8}" width="246" height="78" rx="7" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1" stroke-width="1"/>')
    leg1 = [
        ("#0284c7", "solid", "Zero-CUDA Direct 实测曲线" if zh else "Zero-CUDA Direct Step Curve"),
        ("#e11d48", "diamond", "137 请求实测工点 (Story/Python/推理)" if zh else "Measured HTTP Workloads (137-req)"),
        ("#059669", "dash", "250 GB/s 持续带宽物理下限" if zh else "250 GB/s Sustained DRAM Floor"),
        ("#d97706", "dash", "273 GB/s 引脚理论峰值下限" if zh else "273 GB/s Pin Theoretical Floor"),
    ]
    for idx, (col, style, text_l) in enumerate(leg1):
        ly = ax1_y0 + 23 + idx * 17
        lx = ax1_x0 + 20
        if style == "solid":
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="2.8"/>')
            a(f'<circle cx="{lx + 11}" cy="{ly}" r="3.2" fill="{col}"/>')
        elif style == "dash":
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="2.2" stroke-dasharray="5,3"/>')
        else:
            a(f'<polygon points="{lx + 11},{ly - 4.8} {lx + 15.8},{ly} {lx + 11},{ly + 4.8} {lx + 6.2},{ly}" fill="{col}"/>')
        a(f'<text x="{lx + 30}" y="{ly + 3.8}" font-family="{font}" font-size="10.4" font-weight="600" fill="#1e293b">{escape(text_l)}</text>')

    note1 = (
        "剩余 ~1.0–2.2 ms/步 尾差 = 40 层串行尾气泡 + 稀疏 MoE DRAM 开行与 L2 争抢"
        if zh
        else "Remaining ~1.0–2.2 ms/step tail = 40-layer serial edges + sparse MoE DRAM row misses"
    )
    a(f'<text x="{(ax1_x0 + ax1_x1) / 2:.1f}" y="532" text-anchor="middle" font-family="{font}" font-size="10.3" fill="#64748b">{escape(note1)}</text>')

    # =========================================================================
    # PANEL B: E2E Throughput Scaling (C=1..64) & 500 tok/s Physical Boundary
    # =========================================================================
    p2_title = (
        "B. 端到端出字速度扩展（C=1..64 并发折线 vs 500 tok/s 物理边界）"
        if zh
        else "B. E2E Throughput Scaling (C=1..64 Concurrency vs. 500 tok/s Ceiling)"
    )
    a(f'<text x="638" y="92" font-family="{font}" font-size="14" font-weight="700" fill="#0f172a">{escape(p2_title)}</text>')

    for tps_tick in range(0, 601, 100):
        yy = y2(tps_tick)
        a(f'<line x1="{ax2_x0}" y1="{yy:.1f}" x2="{ax2_x1}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        a(f'<text x="{ax2_x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{mono}" font-size="11" fill="#475569">{tps_tick}</text>')

    for cv in c_vals:
        xx = x2(cv)
        a(f'<line x1="{xx:.1f}" y1="{ax2_y0}" x2="{xx:.1f}" y2="{ax2_y1}" stroke="#f1f5f9" stroke-width="1"/>')
        a(f'<line x1="{xx:.1f}" y1="{ax2_y1}" x2="{xx:.1f}" y2="{ax2_y1 + 5}" stroke="#94a3b8" stroke-width="1"/>')
        a(f'<text x="{xx:.1f}" y="{ax2_y1 + 19}" text-anchor="middle" font-family="{mono}" font-size="11" font-weight="600" fill="#1e293b">C={cv}</text>')

    a(f'<line x1="{ax2_x0}" y1="{ax2_y0}" x2="{ax2_x0}" y2="{ax2_y1}" stroke="#64748b" stroke-width="1.3"/>')
    a(f'<line x1="{ax2_x0}" y1="{ax2_y1}" x2="{ax2_x1}" y2="{ax2_y1}" stroke="#64748b" stroke-width="1.3"/>')

    y2_axis_lbl = "整批端到端吞吐 E2E (tok/s，越高越快)" if zh else "Aggregate E2E Throughput (tok/s, higher is faster)"
    x2_axis_lbl = (
        "并发流数 C（对数间距：C=1..4 开启投机解码，C=8..64 多槽独立根批处理）"
        if zh
        else "Concurrent Streams C (log2 scale: C=1..4 speculative, C=8..64 batched roots)"
    )
    a(f'<text x="634" y="{(ax2_y0 + ax2_y1) / 2:.1f}" text-anchor="middle" font-family="{font}" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 634 {(ax2_y0 + ax2_y1) / 2:.1f})">{escape(y2_axis_lbl)}</text>')
    a(f'<text x="{(ax2_x0 + ax2_x1) / 2:.1f}" y="514" text-anchor="middle" font-family="{font}" font-size="11.5" font-weight="600" fill="#334155">{escape(x2_axis_lbl)}</text>')

    y_500 = y2(500.0)
    a(f'<line x1="{ax2_x0}" y1="{y_500:.1f}" x2="{ax2_x1}" y2="{y_500:.1f}" stroke="#e11d48" stroke-width="1.9" stroke-dasharray="6,4"/>')
    lbl_500 = (
        "500 tok/s 边界（单流开放式受预测熵封顶；C=64 达 537.8 tok/s）"
        if zh
        else "500 tok/s Ceiling (open-ended C=1 entropy-bounded; C=64 reaches 537.8)"
    )
    a(f'<text x="{ax2_x0 + 8}" y="{y_500 - 8:.1f}" {halo} font-family="{font}" font-size="10.1" font-weight="700" fill="#be123c">{escape(lbl_500)}</text>')

    pts2_dir = [(x2(c), y2(v)) for c, v in zip(c_vals, e2e_direct)]
    pts2_cuda = [(x2(c), y2(v)) for c, v in zip(c_vals, e2e_cuda)]
    pts2_bas = [(x2(c), y2(v)) for c, v in zip(c_vals, e2e_basalt)]

    a(f'<polyline points="{polyline(pts2_bas)}" fill="none" stroke="#64748b" stroke-width="2.3" stroke-dasharray="4,3"/>')
    a(f'<polyline points="{polyline(pts2_cuda)}" fill="none" stroke="#7c3aed" stroke-width="2.5"/>')
    a(f'<polyline points="{polyline(pts2_dir)}" fill="none" stroke="#0284c7" stroke-width="3.2"/>')

    for c, (px, py), val in zip(c_vals, pts2_bas, e2e_basalt):
        a(f'<rect x="{px - 3.0:.1f}" y="{py - 3.0:.1f}" width="6.0" height="6.0" fill="#ffffff" stroke="#64748b" stroke-width="1.8"/>')
        if c in (1, 16, 64):
            anc = "start" if c == 1 else ("end" if c == 64 else "middle")
            dx = 6 if c == 1 else (-4 if c == 64 else 0)
            a(f'<text x="{px + dx:.1f}" y="{py + 15:.1f}" text-anchor="{anc}" {halo} font-family="{mono}" font-size="10.0" fill="#475569">{val:.1f}</text>')

    for c, (px, py), val in zip(c_vals, pts2_cuda, e2e_cuda):
        a(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="#ffffff" stroke="#7c3aed" stroke-width="2.0"/>')
        if c in (1, 16, 64):
            anc = "start" if c == 1 else ("end" if c == 64 else "middle")
            dx = 6 if c == 1 else (-4 if c == 64 else 4)
            dy = 16 if c == 64 else 14
            a(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anc}" {halo} font-family="{mono}" font-size="10.0" font-weight="600" fill="#6d28d9">{val:.1f}</text>')

    for c, (px, py), val in zip(c_vals, pts2_dir, e2e_direct):
        a(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.3" fill="#0284c7" stroke="#ffffff" stroke-width="1.5"/>')
        anc = "start" if c == 1 else ("end" if c == 64 else "middle")
        dx = 7 if c == 1 else (-7 if c == 64 else -2)
        dy = -10 if c != 64 else -8
        label_txt = f"{val:.1f} (2.48×)" if c == 64 else f"{val:.1f}"
        a(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anc}" {halo} font-family="{mono}" font-size="10.5" font-weight="700" fill="#0369a1">{label_txt}</text>')

    c1_gm = comp["paired"]["geomean"][0]
    x_c1 = x2(1)
    y_gm = y2(c1_gm)
    a(f'<polygon points="{x_c1:.1f},{y_gm - 5.5:.1f} {x_c1 + 5.5:.1f},{y_gm:.1f} {x_c1:.1f},{y_gm + 5.5:.1f} {x_c1 - 5.5:.1f},{y_gm:.1f}" fill="#059669" stroke="#ffffff" stroke-width="1.3"/>')
    gm_lbl = f"单流几何平均 {c1_gm:.1f} (1.73×)" if zh else f"C=1 Geomean {c1_gm:.1f} (1.73×)"
    a(f'<text x="{x_c1 + 8:.1f}" y="{y_gm - 9:.1f}" {halo} font-family="{font}" font-size="10.2" font-weight="700" fill="#047857">{escape(gm_lbl)}</text>')

    rename_1st = single["rename"]["e2e"]
    rename_rep = single["rename_repeat"]["e2e"]
    edit_badge = (
        f"↑ C=1 代码重命名/编辑 (59.6 词/步)：首次 {rename_1st:.0f} / 缓存 {rename_rep:.0f} tok/s"
        if zh
        else f"↑ C=1 Code Rename (59.6 tok/step): {rename_1st:.0f} cold / {rename_rep:.0f} cached tok/s"
    )
    a(f'<rect x="{ax2_x0 + 8}" y="{ax2_y0 + 6}" width="332" height="22" rx="5" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1"/>')
    a(f'<text x="{ax2_x0 + 16}" y="{ax2_y0 + 21}" font-family="{font}" font-size="10.3" font-weight="700" fill="#065f46">{escape(edit_badge)}</text>')

    a(f'<rect x="{ax2_x0 + 10}" y="{ax2_y0 + 60}" width="234" height="62" rx="7" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1" stroke-width="1"/>')
    leg2 = [
        ("#0284c7", "solid", "Zero-CUDA Direct"),
        ("#7c3aed", "solid_hollow", "CUDA Graph"),
        ("#64748b", "dash", "Basalt 0.10.0"),
    ]
    for idx, (col, style, text_l) in enumerate(leg2):
        ly = ax2_y0 + 75 + idx * 17
        lx = ax2_x0 + 20
        if style == "solid":
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="3.0"/>')
            a(f'<circle cx="{lx + 11}" cy="{ly}" r="3.5" fill="{col}"/>')
        elif style == "solid_hollow":
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="2.3"/>')
            a(f'<circle cx="{lx + 11}" cy="{ly}" r="3.2" fill="#ffffff" stroke="{col}" stroke-width="1.8"/>')
        else:
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="2.1" stroke-dasharray="4,3"/>')
            a(f'<rect x="{lx + 8.2}" y="{ly - 2.8}" width="5.6" height="5.6" fill="#ffffff" stroke="{col}" stroke-width="1.6"/>')
        a(f'<text x="{lx + 30}" y="{ly + 3.8}" font-family="{font}" font-size="10.4" font-weight="600" fill="#1e293b">{escape(text_l)}</text>')

    note2 = (
        "8-CTA/SM 合并访存 GDN 条带核将 C=64 推至 537.76 tok/s (2.48× Basalt；137/137 输出逐字一致)"
        if zh
        else "8-CTA/SM coalesced GDN roots lift C=64 to 537.76 tok/s (2.48× Basalt; 137/137 token-identical)"
    )
    a(f'<text x="{(ax2_x0 + ax2_x1) / 2:.1f}" y="532" text-anchor="middle" font-family="{font}" font-size="10.3" fill="#64748b">{escape(note2)}</text>')

    a("</svg>\n")
    return "\n".join(out)


def main() -> None:
    comp = json.loads(COMP_JSON.read_text(encoding="utf-8"))
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    en_path = ASSETS_DIR / "roofline-en.svg"
    zh_path = ASSETS_DIR / "roofline-zh.svg"
    en_path.write_text(build_svg("en", comp), encoding="utf-8")
    zh_path.write_text(build_svg("zh", comp), encoding="utf-8")
    print(f"Wrote {en_path.relative_to(ROOT)} ({en_path.stat().st_size} B)")
    print(f"Wrote {zh_path.relative_to(ROOT)} ({zh_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
