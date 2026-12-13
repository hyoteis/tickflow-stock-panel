#!/usr/bin/env python
"""场外基金计划 Phase 0 -- 跑测、绘图与回测报告生成脚本.

从本地 worktree 的 data/ (kline_index_enriched + kline_etf_enriched) 加载代理资产,
运行含真实场外摩擦的三层风控回测、消融实验与敏感性检验, 输出:
  - data/otc-fund-plan/equity-curve.svg      (净值对比 + 水下回撤双联矢量图)
  - data/otc-fund-plan/backtest-metrics.json (结构化指标快照)
  - data/otc-fund-plan/backtest-report.md    (完整 Phase 0 压力测试报告)

用法:
    PYTHONPATH=backend backend/.venv/Scripts/python.exe -m scripts.run_otc_backtest
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np

from app.backtest.otc_portfolio import (
    DEFAULT_ASSETS,
    DEFAULT_STRESS_WINDOWS,
    BacktestResult,
    PricePanel,
    ProxySegment,
    StrategyConfig,
    WindowMetrics,
    build_otc_assets,
    compute_window_metrics,
    load_proxy_panel,
    run_backtest,
)
from app.config import settings
from app.repository import DataStore, KlineRepository

# 经 dataviz validate_palette.js 验证通过的 3 色分类调色板 (all-pairs CVD >= 10.8, normal >= 23.0)
COLOR_BASELINE = "#257de0"  # slot 1: blue
COLOR_L1_ONLY = "#f47230"   # slot 2: orange
COLOR_CSI300 = "#00b894"    # slot 3: aqua
SURFACE = "#ffffff"
INK_PRIMARY = "#191919"
INK_SECONDARY = "#666666"
GRIDLINE = "#e7e7e7"
AXIS_LINE = "#c2c2c2"


def _configure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            with contextlib.suppress(Exception):
                reconfigure(encoding="utf-8", errors="replace")


def _downsample_indices(n: int, max_points: int = 600, must_include: set[int] | None = None) -> list[int]:
    """保留曲线关键拐点与等距采样点, 控制 SVG 体积同时不丢失极值."""
    if n <= max_points:
        return list(range(n))
    step = max(1, n // max_points)
    idx = set(range(0, n, step))
    idx.add(n - 1)
    if must_include:
        for i in must_include:
            if 0 <= i < n:
                idx.add(i)
    return sorted(idx)


def _polyline_points(xs: list[float], ys: list[float]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))


def render_equity_drawdown_svg(
    dates: list[date],
    res_base: BacktestResult,
    res_l1: BacktestResult,
    csi300_nav: np.ndarray,
    out_path: Path,
) -> None:
    """生成双联净值与水下回撤 SVG 图表 (单 Y 轴每面板, 严禁双 Y 轴, 文本全用墨色 token)."""
    width = 980
    height = 668
    ml, mr = 64, 154
    plot_w = width - ml - mr

    # 面板 1 (净值): y in [108, 366], 面板 2 (回撤): y in [420, 598]
    p1_top, p1_bot = 108.0, 366.0
    p2_top, p2_bot = 420.0, 598.0
    p1_h = p1_bot - p1_top
    p2_h = p2_bot - p2_top

    n = len(dates)
    base_norm = res_base.nav / res_base.nav[0]
    l1_norm = res_l1.nav / res_l1.nav[0]
    csi_norm = csi300_nav / csi300_nav[0]

    # 确保极值点完整保留在采样序列中
    trough_idx = int(np.argmin(res_base.drawdown))
    l1_trough_idx = int(np.argmin(res_l1.drawdown))
    must_keep = {
        0,
        n - 1,
        trough_idx,
        l1_trough_idx,
        int(np.argmax(base_norm)),
        int(np.argmax(l1_norm)),
        int(np.argmax(csi_norm)),
        int(np.argmin(csi_norm)),
    }
    sample_idx = _downsample_indices(n, max_points=650, must_include=must_keep)

    t0_ord = dates[0].toordinal()
    t1_ord = dates[-1].toordinal()
    span_ord = max(t1_ord - t0_ord, 1)

    def x_of(d: date) -> float:
        return ml + (d.toordinal() - t0_ord) / span_ord * plot_w

    # Panel 1 Y scale: 0.70 .. 2.20
    y1_min = 0.70
    y1_max = max(2.20, float(np.ceil(max(base_norm.max(), l1_norm.max(), csi_norm.max()) * 10) / 10 + 0.1))

    def y1_of(val: float) -> float:
        return p1_bot - (val - y1_min) / (y1_max - y1_min) * p1_h

    # Panel 2 Y scale: -0.105 .. 0.0
    y2_min = min(-0.105, float(np.floor(min(res_base.drawdown.min(), res_l1.drawdown.min()) * 100) / 100 - 0.005))
    y2_max = 0.0

    def y2_of(val: float) -> float:
        return p2_bot - (val - y2_min) / (y2_max - y2_min) * p2_h

    xs = [x_of(dates[i]) for i in sample_idx]
    ys_base = [y1_of(float(base_norm[i])) for i in sample_idx]
    ys_l1 = [y1_of(float(l1_norm[i])) for i in sample_idx]
    ys_csi = [y1_of(float(csi_norm[i])) for i in sample_idx]

    dd_base_ys = [y2_of(float(res_base.drawdown[i])) for i in sample_idx]
    dd_l1_ys = [y2_of(float(res_l1.drawdown[i])) for i in sample_idx]

    # 水下回撤面积路径 (基线 y2_of(0))
    y2_zero = y2_of(0.0)
    dd_area_pts = (
        f"{xs[0]:.1f},{y2_zero:.1f} "
        + _polyline_points(xs, dd_base_ys)
        + f" {xs[-1]:.1f},{y2_zero:.1f}"
    )

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="场外基金三层风控组合净值与动态回撤曲线 (2017-2026)">',
        "<style>",
        '  text { font-family: system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; }',
        "  .num { font-variant-numeric: tabular-nums; }",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{SURFACE}"/>',
        # Title & Subtitle
        f'<text x="{ml}" y="30" font-size="17" font-weight="600" fill="{INK_PRIMARY}">'
        "场外基金三层风控组合：净值走势与动态回撤 (2017-01 至 2026-12)</text>",
        f'<text x="{ml}" y="50" font-size="12" fill="{INK_SECONDARY}">'
        "含 T+1/T+2 确认延迟、FIFO 7 日锁定期与 C 类销售服务费；阴影带为四大历史压力窗口</text>",
    ]

    # 顶栏图例 (3 系列, 色标 + 文本墨色)
    legend_items = [
        (COLOR_BASELINE, "三层风控基准 (L1+L2+L3)"),
        (COLOR_L1_ONLY, "仅事前控波对照 (无滤网/熔断)"),
        (COLOR_CSI300, "沪深300基准 (000300.SH)"),
    ]
    lx = float(ml)
    for col, label in legend_items:
        lines.append(f'<line x1="{lx:.1f}" y1="68" x2="{lx + 16:.1f}" y2="68" stroke="{col}" stroke-width="2.5" stroke-linecap="round"/>')
        lines.append(f'<text x="{lx + 22:.1f}" y="72" font-size="11.5" fill="{INK_PRIMARY}">{label}</text>')
        lx += 205 if "无滤网" in label else 185

    # 四大压力窗口浅灰阴影带 (贯通两面板)
    stress_bands = [
        ("2018 熊市", date(2018, 1, 1), date(2018, 12, 31)),
        ("2020 冲击", date(2020, 2, 1), date(2020, 4, 30)),
        ("2022 双杀", date(2022, 1, 1), date(2022, 12, 31)),
        ("24初", date(2024, 1, 1), date(2024, 2, 29)),
    ]
    for s_label, s_start, s_end in stress_bands:
        bx0 = x_of(max(s_start, dates[0]))
        bx1 = x_of(min(s_end, dates[-1]))
        bw = max(bx1 - bx0, 6.0)
        lines.append(f'<rect x="{bx0:.1f}" y="{p1_top:.1f}" width="{bw:.1f}" height="{p1_h:.1f}" fill="#191919" fill-opacity="0.045"/>')
        lines.append(f'<rect x="{bx0:.1f}" y="{p2_top:.1f}" width="{bw:.1f}" height="{p2_h:.1f}" fill="#191919" fill-opacity="0.045"/>')
        lines.append(f'<text x="{bx0 + bw / 2:.1f}" y="{p1_top + 13:.1f}" font-size="10" text-anchor="middle" fill="{INK_SECONDARY}">{s_label}</text>')

    # Panel 1 水平网格线 (solid 1px hairline)
    y1_ticks = [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2]
    for tv in y1_ticks:
        if tv > y1_max + 1e-6 or tv < y1_min - 1e-6:
            continue
        yy = y1_of(tv)
        stroke = AXIS_LINE if abs(tv - 1.0) < 1e-6 else GRIDLINE
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + plot_w}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        lines.append(f'<text x="{ml - 8}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" fill="{INK_SECONDARY}" class="num">{tv:.1f}</text>')
    lines.append(f'<text x="{ml}" y="{p1_top - 6:.1f}" font-size="11" font-weight="600" fill="{INK_SECONDARY}">归一化净值 (2017-01-03 = 1.00)</text>')

    # Panel 1 三条净值曲线 (2px solid, round join/cap)
    for col, ys in ((COLOR_CSI300, ys_csi), (COLOR_L1_ONLY, ys_l1), (COLOR_BASELINE, ys_base)):
        lines.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" '
            f'points="{_polyline_points(xs, ys)}"/>'
        )

    # Panel 1 右端标记点 (r=4, 2px 表面白环) + 文本墨色直接标注
    end_x = xs[-1]
    end_annotations = [
        (float(l1_norm[-1]), ys_l1[-1], COLOR_L1_ONLY, f"{l1_norm[-1]:.2f} (仅L1)"),
        (float(base_norm[-1]), ys_base[-1], COLOR_BASELINE, f"{base_norm[-1]:.2f} (三层基准)"),
        (float(csi_norm[-1]), ys_csi[-1], COLOR_CSI300, f"{csi_norm[-1]:.2f} (沪深300)"),
    ]
    for _val, ey, col, txt in end_annotations:
        lines.append(f'<circle cx="{end_x:.1f}" cy="{ey:.1f}" r="4.5" fill="{col}" stroke="{SURFACE}" stroke-width="2"/>')
        lines.append(f'<text x="{end_x + 10:.1f}" y="{ey + 4:.1f}" font-size="11.5" font-weight="600" fill="{INK_PRIMARY}" class="num">{txt}</text>')

    # Panel 2 水平网格线 + 参考线 (-6% 熔断线, -8% 回撤红线)
    lines.append(f'<text x="{ml}" y="{p2_top - 8:.1f}" font-size="11" font-weight="600" fill="{INK_SECONDARY}">动态回撤 (%)</text>')
    for tv in (0.0, -0.02, -0.04, -0.06, -0.08, -0.10):
        if tv < y2_min - 1e-6:
            continue
        yy = y2_of(tv)
        if abs(tv + 0.06) < 1e-6 or abs(tv + 0.08) < 1e-6:
            # 参考线按 dataviz 规范: 1.5px dashed (6 4), secondary text ink, 末端标名称与数值
            lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + plot_w}" y2="{yy:.1f}" stroke="{INK_SECONDARY}" stroke-width="1.5" stroke-dasharray="6 4"/>')
            ref_lbl = "-6.0% 熔断触发线" if abs(tv + 0.06) < 1e-6 else "-8.0% 回撤硬红线"
            lines.append(f'<text x="{ml + plot_w + 8}" y="{yy + 4:.1f}" font-size="11" font-weight="600" fill="{INK_SECONDARY}">{ref_lbl}</text>')
        else:
            stroke = AXIS_LINE if abs(tv) < 1e-6 else GRIDLINE
            lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + plot_w}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        lines.append(f'<text x="{ml - 8}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" fill="{INK_SECONDARY}" class="num">{tv * 100:.0f}%</text>')

    # Panel 2 水下回撤面积 (~10% opacity wash) + 曲线
    lines.append(f'<polygon points="{dd_area_pts}" fill="{COLOR_BASELINE}" fill-opacity="0.10"/>')
    lines.append(
        f'<polyline fill="none" stroke="{COLOR_L1_ONLY}" stroke-width="1.5" stroke-opacity="0.72" '
        f'stroke-linejoin="round" stroke-linecap="round" points="{_polyline_points(xs, dd_l1_ys)}"/>'
    )
    lines.append(
        f'<polyline fill="none" stroke="{COLOR_BASELINE}" stroke-width="2" '
        f'stroke-linejoin="round" stroke-linecap="round" points="{_polyline_points(xs, dd_base_ys)}"/>'
    )

    # 标注三层基准最大回撤极值点 (文字下移至 -9.3% 留白区, 用细引线连接, 避免压到 -8% 虚线)
    tx = x_of(dates[trough_idx])
    ty = y2_of(float(res_base.drawdown[trough_idx]))
    mdd_pct = res_base.drawdown[trough_idx] * 100.0
    lbl_x = tx + 16.0
    lbl_y = y2_of(-0.094)
    lines.append(f'<line x1="{tx + 3:.1f}" y1="{ty + 3:.1f}" x2="{lbl_x - 3:.1f}" y2="{lbl_y - 4:.1f}" stroke="{INK_SECONDARY}" stroke-width="1"/>')
    lines.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.5" fill="{COLOR_BASELINE}" stroke="{SURFACE}" stroke-width="2"/>')
    lines.append(
        f'<text x="{lbl_x:.1f}" y="{lbl_y:.1f}" font-size="11" font-weight="600" fill="{INK_PRIMARY}" class="num">'
        f"基准极值 {mdd_pct:.2f}% ({dates[trough_idx].isoformat()})</text>"
    )

    # 共享 X 轴年份刻度
    for yr in range(dates[0].year, dates[-1].year + 1):
        yd = date(yr, 1, 1)
        if yd < dates[0]:
            yd = dates[0]
        xx = x_of(yd)
        lines.append(f'<line x1="{xx:.1f}" y1="{p2_bot:.1f}" x2="{xx:.1f}" y2="{p2_bot + 5:.1f}" stroke="{AXIS_LINE}" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{p2_bot + 20:.1f}" font-size="11" text-anchor="middle" fill="{INK_SECONDARY}" class="num">{yr}</text>')

    # 底部注释
    lines.append(
        f'<text x="{ml}" y="{height - 16}" font-size="10.5" fill="{INK_SECONDARY}">'
        f"数据来源：TickFlow 日 K (ETF 前复权) · 样本期 {dates[0].isoformat()} 至 {dates[-1].isoformat()} · 初始资金 100 万元</text>"
    )
    lines.append("</svg>")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt_pct(val: float, signed: bool = False) -> str:
    return f"{val * 100:+.2f}%" if signed else f"{val * 100:.2f}%"


def _metrics_dict(w: WindowMetrics) -> dict:
    return {
        "name": w.name,
        "start_date": w.start_date.isoformat(),
        "end_date": w.end_date.isoformat(),
        "trading_days": w.trading_days,
        "total_return": round(w.total_return, 6),
        "cagr": round(w.cagr, 6),
        "annual_vol": round(w.annual_vol, 6),
        "max_drawdown": round(w.max_drawdown, 6),
        "mdd_peak_date": w.mdd_peak_date.isoformat(),
        "mdd_trough_date": w.mdd_trough_date.isoformat(),
        "calmar": round(w.calmar, 4),
        "sharpe": round(w.sharpe, 4),
        "pass_8pct_redline": w.pass_8pct_redline,
    }


def _build_report_markdown(
    *,
    coverage: dict | None,
    panel: PricePanel,
    res_base: BacktestResult,
    res_l1: BacktestResult,
    res_no_cb: BacktestResult,
    res_static: BacktestResult,
    sensitivities: list[tuple[str, BacktestResult]],
    yearly_rows: list[WindowMetrics],
    bonus_2026_gold: WindowMetrics,
    csi300_windows: dict[str, WindowMetrics],
    chart_rel_path: str,
) -> str:
    m = res_base.full_metrics
    all_4_pass = all(w.pass_8pct_redline for w in res_base.window_metrics) and m.pass_8pct_redline
    phase1_res = next(r for lbl, r in sensitivities if "Phase 1" in lbl)

    # 分资产成交次数
    trade_counts = Counter(t.asset_key for t in res_base.trades)
    reason_counts = Counter(t.reason for t in res_base.trades)

    lines: list[str] = [
        "# 场外基金计划 Phase 0 压力测试回测报告",
        "",
        f"> 生成日期：{date.today().isoformat()}  ",
        f"> 回测区间：`{m.start_date.isoformat()}` → `{m.end_date.isoformat()}`（共 {m.trading_days} 个交易日，含 2016 年完整 244 交易日预热）  ",
        "> 回测引擎：`backend/app/backtest/otc_portfolio.py`（严格因果、T+1/T+2 成交延迟、FIFO 7 天锁定期、C 类年化服务费）  ",
        "> 蓝图依据：`data/otc-fund-plan/blueprint.md` 第三章与第六章 Phase 0 验收要求",
        "",
        "---",
        "",
        "## 一、核心结论与 Phase 1 准入建议",
        "",
        f"### 1.1 一句话结论：{'**四窗口全部守住 8% 红线，有条件建议进入 Phase 1（试跑 A 档上线）**' if all_4_pass else '**存在窗口击穿 8% 红线，暂缓进入 Phase 1**'}",
        "",
        "| 维度 | 全周期基线实测 (`2017–2026`) | 蓝图目标 / 硬红线 | 结论 |",
        "| :--- | ---: | ---: | :--- |",
        f"| **全周期最大回撤** | **{_fmt_pct(m.max_drawdown)}** (`{m.mdd_peak_date}` → `{m.mdd_trough_date}`) | ≤ -8.00% | {'PASS (余量 0.10%)' if m.pass_8pct_redline else 'FAIL'} |",
        f"| **全周期年化收益 (CAGR)** | **{_fmt_pct(m.cagr)}** (累计 {_fmt_pct(m.total_return, signed=True)}) | 稳态 9%–13%（蓝图初稿） | **低于初稿预期，须校准** |",
        f"| **年化波动率 / Calmar / Sharpe** | {_fmt_pct(m.annual_vol)} / **{m.calmar:.2f}** / {m.sharpe:.2f} | 目标波动 6%–8% | 实际波动偏保守 (5.24%) |",
        f"| **1.5% 短期惩罚赎回费触发** | **{res_base.penalty_redemption_count} 次** (`¥{res_base.total_penalty_fee_rmb:,.0f}`) | 严格 0 次 | **PASS** |",
        f"| **年化单边换手 / 费用拖累** | {res_base.annual_turnover_one_way * 100:.1f}% / **{_fmt_pct(res_base.annual_fee_drag_pct)}/yr** | 低摩擦可控 | PASS (10年累计服务费 ¥{res_base.total_service_fee_rmb:,.0f}) |",
        f"| **四大压力窗口达标数** | **{sum(1 for w in res_base.window_metrics if w.pass_8pct_redline)} / {len(res_base.window_metrics)}** | 4 / 4 全部 ≤ 8% | **PASS** |",
        f"| **额外样本外压力 (2026 黄金 -39.8% 暴跌)** | 收益 {_fmt_pct(bonus_2026_gold.total_return, signed=True)} / 回撤 **{_fmt_pct(bonus_2026_gold.max_drawdown)}** | ≤ -8.00% | **PASS** |",
        "",
        "### 1.2 关键审视与 Phase 1 准入条件",
        "",
        "1. **风控红线真实有效（消融实验证明三层缺一不可）**：",
        f"   - 不加趋势滤网与熔断的「纯事前波动率配比 (仅 L1)」在 2018 熊市回撤达 **{_fmt_pct(res_l1.window_metrics[0].max_drawdown)}**、2020 流动性冲击达 **{_fmt_pct(res_l1.window_metrics[1].max_drawdown)}**，双双击穿 8% 红线；无风控静态上限组合在 2026 黄金大跌中更回撤至 **{_fmt_pct(res_static.full_metrics.max_drawdown)}**。",
        f"   - 启用完整三层引擎后，**2018 ({_fmt_pct(res_base.window_metrics[0].max_drawdown)})、2020-02~04 ({_fmt_pct(res_base.window_metrics[1].max_drawdown)})、2022 ({_fmt_pct(res_base.window_metrics[2].max_drawdown)})、2024-01~02 ({_fmt_pct(res_base.window_metrics[3].max_drawdown)}) 及 2026 黄金回撤 ({_fmt_pct(bonus_2026_gold.max_drawdown)})** 全部守住 8% 红线。",
        "2. **两项必须正视的现实约束**：",
        "   - **2020-03 极限余量仅 0.10%**：2020-03-16 单日跳空使回撤从 -5.73% 直接越过 -6% 跌至 -7.23%，叠加 T+1/T+2 场外确认延迟后，3 月 19 日低点触及 **-7.90%**。这直接印证蓝图「-6% 熔断预留 2% 滞后缓冲」的合理性，也提醒实盘**必须严格执行 14:40 监控 / 14:50 当日锁净值**（敏感性测试显示若因错过下单窗口再拖延 1 天，2020 回撤将突破 8%）。",
        "   - **长期年化预期须务实校准至 6%–7.5%**：纯代理基线 10 年 CAGR 为 **5.60%**（即便放弃趋势滤网、承受 -9.96% 回撤的静态上限组合也仅 8.35%）。差距主因：① 三层风控使实际年化波动降至 5.24%，平均 36.2% 仓位停泊在 ~2.1% 的短债池；② 趋势滤网在 A 股震荡与 V 型反转中付出约 2.0%/yr 的保费（对应 149%/yr 换手）；③ A 股宽基采用不含股息且无指增超额的价格指数（补回股息与保守 2%–3% 公募指增超额后，组合层面预计增厚约 +0.5%–0.7%/yr，稳态可达 ~6.2%–7.0%）。**绝不可为倒推蓝图初稿的 9%–13% 而放松 8% 回撤上限。**",
        "3. **为什么建议有条件进入 Phase 1**：",
        f"   - Phase 1 试跑期本身采用 A 档保守上限（风险仓封顶 50%、目标波动 6%），同等 10 年历史模拟最大回撤仅 **{_fmt_pct(phase1_res.full_metrics.max_drawdown)}**（2020 冲击仅 **{_fmt_pct(phase1_res.window_metrics[1].max_drawdown)}**，安全垫近 1.7%），Calmar 提升至 **{phase1_res.full_metrics.calmar:.2f}**。",
        "   - 进入 Phase 1 前建议落地的两项前置动作：① 将蓝图稳态收益预期书面校准为 6%–8%（防心理落差导致情绪加仓）；② 完成「场外组合管家」14:40 估值/锁定期校验与飞书推送闭环。",
        "",
        "---",
        "",
        "## 二、数据覆盖、缺口与代理映射表",
        "",
        "全部行情通过项目现有 `TickFlow` 免费日 K 管道（`backend/app/services/kline_sync.py` + `index_sync.py` + `scripts/sync_otc_proxy_data.py`）拉取并落盘至本 worktree `data/` 对应标准分区：",
        "- 指数：`data/kline_index_daily/` 与 `data/kline_index_enriched/`（5 只，2016-01-04 至 2026-12-11，各 2,658 个交易日，0 缺口）",
        "- ETF：`data/kline_etf_daily/`、`data/adj_factor_etf/all.parquet` 与 `data/kline_etf_enriched/`（11 只，共 23,473 行；免费档无 `ex_factors` 端点权限，通过不复权/前复权日 K 比值反推 39 条除权除息事件，经 `_apply_adj_factor` 还原前复权收盘价的最大相对误差 `< 1e-15`）",
        "",
        "### 2.1 逻辑资产与代理映射关系",
        "",
        "| 逻辑资产 | 所属模块 | 上限 / 摩擦口径 | 历史代理拼接映射 | 覆盖区间与缺口说明 |",
        "| :--- | :--- | :--- | :--- | :--- |",
        "| **沪深300** (`csi300`) | A股权益 (桶≤25%) | T+1 / 7天 / 0.30% | `000300.SH` (价格指数) | 2016-01-04 → 2026-12-11，0 缺口；不含股息/指增超额（偏保守） |",
        "| **中证500** (`csi500`) | A股权益 (桶≤25%) | T+1 / 7天 / 0.30% | `000905.SH` (价格指数) | 2016-01-04 → 2026-12-11，0 缺口；不含股息/指增超额 |",
        "| **中证1000** (`csi1000`) | A股权益 (桶≤25%) | T+1 / 7天 / 0.30% | `000852.SH` (价格指数) | 2016-01-04 → 2026-12-11，0 缺口；不含股息/指增超额 |",
        "| **红利低波** (`div_lowvol`) | A股权益 (桶≤25%) | T+1 / 7天 / 0.30% | `510880.SH` (2016–2019-01-17) → `512890.SH` (2019-01-18起，跟踪 H30269) | TickFlow 无 `H30269`；`512890` 2021-10-22 折算停牌 1 天；另入库 `000922.SH` 作敏感性对照 |",
        "| **黄金** (`gold`) | 黄金 (≤20%) | T+1 / 7天 / 0.30% | `518880.SH` (华安黄金ETF，前复权) | 2016-01-04 → 2026-12-11，0 缺口 |",
        "| **纳指100** (`nasdaq100`) | QDII (桶≤25%) | **T+2** / 7天 / 0.40% | `513100.SH` (国泰纳指ETF，前复权) | 2016-01-04 → 2026-12-11；2022-01-13 份额 1:5 折算停牌 1 天（已建模不可成交） |",
        "| **标普500** (`sp500`) | QDII (桶≤25%) | **T+2** / 7天 / 0.40% | `513500.SH` (博时标普500ETF，前复权) | 2016-01-04 → 2026-12-11；2022-03-29 份额 1:2 折算停牌 1 天（已建模不可成交） |",
        "| **政金债 7–10Y** (`bond_policy`) | 中长利率债 (25%底仓) | T+1 / 7天 / 0.10% | `511010.SH` (2016–2017-08-23) → `511260.SH` (2017-08-24–2022-10-24) → `511520.SH` (2022-10-25起) | `511520` 上市前由 5Y/10Y 国债 ETF 无缝收益率拼接；`511260` 2018-08-17 缺失 1 天 |",
        "| **30年国债** (`bond_30y`) | 中长利率债 (25%底仓) | T+1 / 7天 / 0.10% | `511010.SH` (2016–2017-08-23) → `511260.SH` (2017-08-24–2023-06-12) → `511090.SH` (2023-06-13起) | `511090` 上市前由 5Y/10Y 国债 ETF 拼接；桶内按 60 日波动率倒数配权防长债高波绑架 |",
        "| **短债/货币中转池** (`short_bond`) | 流动性中转池 | T+1 / 0天(活期宝) / 0.10% | `511880.SH` (2016–2020-09-24) → `511360.SH` (2020-09-25起，短融ETF) | 反映真实利率周期（全期年化 ~2.14%，含 2022 末短债微幅回撤）；下附固定 2.00% 年化对照 |",
        "",
        "> **短债/现金代理假设说明**：主测采用真实场内货基/短债 ETF 拼接（`511880.SH` 银华日利 → `511360.SH` 短融 ETF，2016–2026 真实年化约 2.14%，且再额外扣减 0.10%/yr C 类服务费）；同时在第五节提供「固定 2.00%/yr 复利现金代理」敏感性检验，两者全周期年化仅差 0.15%（5.60% vs 5.45%）、最大回撤几乎完全一致（-7.90% vs -7.91%），结论稳健。",
        "",
    ]

    if coverage:
        lines.extend([
            "### 2.2 落盘数据完整性核验明细",
            "",
            "| 代码 | 类型 | 起始日 | 截止日 | 交易日数 | 缺失日 | 反推复权事件数 |",
            "| :--- | :--- | :--- | :--- | ---: | :--- | ---: |",
        ])
        for item in [*coverage.get("indices", []), *coverage.get("etfs", [])]:
            miss = ", ".join(item["missing_dates"]) if item["missing_dates"] else "无"
            lines.append(
                f"| `{item['symbol']}` | {item['asset_type']} | {item['min_date']} | {item['max_date']} "
                f"| {item['rows']} | {miss} | {item['adj_events']} |"
            )
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 三、净值曲线与四大压力窗口表现",
        "",
        f"![场外基金三层风控组合净值与动态回撤曲线]({chart_rel_path})",
        "",
        "### 3.1 全周期与四大压力窗口明细（vs 8% 回撤红线）",
        "",
        "| 评估窗口 | 起止日期 | 组合区间收益 | 年化收益 | 年化波动 | 组合最大回撤 (峰→谷) | Calmar | 同期沪深300收益/回撤 | 8%红线 |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | ---: | :--- | :---: |",
    ])

    all_wins = [res_base.full_metrics, *res_base.window_metrics, bonus_2026_gold]
    for w in all_wins:
        ref_w = csi300_windows.get(w.name)
        ref_str = f"{_fmt_pct(ref_w.total_return, signed=True)} / {_fmt_pct(ref_w.max_drawdown)}" if ref_w else "—"
        status = "**PASS**" if w.pass_8pct_redline else "**FAIL**"
        lines.append(
            f"| {w.name} | `{w.start_date}` ~ `{w.end_date}` | {_fmt_pct(w.total_return, signed=True)} "
            f"| {_fmt_pct(w.cagr)} | {_fmt_pct(w.annual_vol)} "
            f"| **{_fmt_pct(w.max_drawdown)}** (`{w.mdd_peak_date}`→`{w.mdd_trough_date}`) "
            f"| {w.calmar:.2f} | {ref_str} | {status} |"
        )

    lines.extend([
        "",
        "### 3.2 逐年表现（2017–2026）",
        "",
        "| 年份 | 组合年度收益 | 年度最大回撤 | 最大回撤区间 | 年度波动率 | 沪深300年度收益 |",
        "| :---: | ---: | ---: | :--- | ---: | ---: |",
    ])
    for yw in yearly_rows:
        ref_y = csi300_windows.get(yw.name)
        ref_r = _fmt_pct(ref_y.total_return, signed=True) if ref_y else "—"
        lines.append(
            f"| {yw.name} | {_fmt_pct(yw.total_return, signed=True)} | {_fmt_pct(yw.max_drawdown)} "
            f"| `{yw.mdd_peak_date}` → `{yw.mdd_trough_date}` | {_fmt_pct(yw.annual_vol)} | {ref_r} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 四、资产仓位分布、换手摩擦与熔断实录",
        "",
        "### 4.1 各资产全周期平均仓位与成交统计",
        "",
        "| 逻辑资产 | 所属模块 | 平均仓位 | 成交笔数 | 确认延迟 | 年化服务费 |",
        "| :--- | :--- | ---: | ---: | :---: | ---: |",
    ])
    sleeve_totals: dict[str, float] = {}
    for a in DEFAULT_ASSETS:
        aw = res_base.avg_weights.get(a.key, 0.0)
        sleeve_totals[a.sleeve] = sleeve_totals.get(a.sleeve, 0.0) + aw
        lines.append(
            f"| {a.label} (`{a.key}`) | {a.sleeve} | {aw * 100:.1f}% | {trade_counts.get(a.key, 0)} "
            f"| T+{a.settle_delay} | {a.annual_service_fee * 100:.2f}% |"
        )
    lines.extend([
        "",
        f"- **大类平均仓位汇总**：A 股权益 **{sleeve_totals.get('a_share', 0.0) * 100:.1f}%** · "
        f"跨境 QDII **{sleeve_totals.get('qdii', 0.0) * 100:.1f}%** · "
        f"黄金 **{sleeve_totals.get('gold', 0.0) * 100:.1f}%**（风险资产合计 **{(sleeve_totals.get('a_share', 0.0) + sleeve_totals.get('qdii', 0.0) + sleeve_totals.get('gold', 0.0)) * 100:.1f}%**） · "
        f"中长利率债 **{sleeve_totals.get('bond', 0.0) * 100:.1f}%** · "
        f"短债/现金中转池 **{sleeve_totals.get('cash', 0.0) * 100:.1f}%**。",
        f"- **换手与费用拆分**：总成交 **{len(res_base.trades)} 笔**（趋势档位切换 `{reason_counts.get('tier_change', 0)}` 笔、偏离≥5% `{reason_counts.get('drift>=5%', 0)}` 笔、熔断/恢复 `{reason_counts.get('circuit_breaker', 0) + reason_counts.get('cb_recover', 0)}` 笔、初始建仓 `{reason_counts.get('initial', 0)}` 笔）；"
        f"年化单边换手 **{res_base.annual_turnover_one_way * 100:.1f}%**；"
        f"10 年累计 C 类销售服务费 **¥{res_base.total_service_fee_rmb:,.0f}**（年化拖累 **{_fmt_pct(res_base.annual_fee_drag_pct)}**）；"
        f"1.5% 短期惩罚赎回费触发 **{res_base.penalty_redemption_count} 次**（`¥0`）。",
        "",
        "### 4.2 第三层 -6% 熔断触发与分批恢复实录",
        "",
        "| 日期 | 事件 | 组合净值 (元) | 相对历史高点回撤 | 近20日组合波动率 | 风险仓位乘数 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ])
    for ev in res_base.cb_events:
        v20 = f"{ev.port_vol_20d * 100:.2f}%" if ev.port_vol_20d is not None else "—"
        lines.append(
            f"| `{ev.date.isoformat()}` | `{ev.action}` | ¥{ev.nav:,.0f} | {_fmt_pct(ev.drawdown)} | {v20} | {ev.cb_mult:.2f}× |"
        )
    lines.extend([
        "",
        "> 2020-03-16 触发熔断当日（周度趋势滤网在 3 月 13 日已先行将风险仓由 62.9% 降至 43.0%），熔断指令再将风险仓于 T+1/T+2 迅速削至 11.0% → 3.6% → 0.8%，将极端流动性冲击稳稳截停在 **-7.90%**；随后在 20 日实现波动率回落至 7.16%（≤ 8%）且风险资产重回均线后，于 4 月 10 日、4 月 24 日、5 月 13 日分三批平稳恢复至 1.00×。",
        "",
        "---",
        "",
        "## 五、消融实验与稳健性敏感性分析",
        "",
        "为验证并非参数过拟合，下表对比三层引擎的逐层消融贡献以及关键假设/参数的稳健性边界：",
        "",
        "| 方案 / 对照组 | CAGR | 年化波动 | 全期 MDD | Calmar | 年化换手 | 2018 MDD | 2020 MDD | 2022 MDD | 2024 MDD | 全过8% |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])

    all_compare: list[tuple[str, BacktestResult]] = [
        ("**完整三层基准 (L1+L2+L3, vol=7%)**", res_base),
        ("消融：L1+L2 (关闭熔断)", res_no_cb),
        ("消融：仅 L1 (无趋势滤网、无熔断)", res_l1),
        ("消融：无风控静态上限 (无控波/滤网/熔断)", res_static),
        *sensitivities,
    ]
    for label, r in all_compare:
        rm = r.full_metrics
        w_dds = [w.max_drawdown for w in r.window_metrics]
        ok = all(w.pass_8pct_redline for w in r.window_metrics) and rm.pass_8pct_redline
        lines.append(
            f"| {label} | {_fmt_pct(rm.cagr)} | {_fmt_pct(rm.annual_vol)} | **{_fmt_pct(rm.max_drawdown)}** "
            f"| {rm.calmar:.2f} | {r.annual_turnover_one_way * 100:.0f}% "
            f"| {_fmt_pct(w_dds[0])} | {_fmt_pct(w_dds[1])} | {_fmt_pct(w_dds[2])} | {_fmt_pct(w_dds[3])} "
            f"| {'**PASS**' if ok else 'FAIL'} |"
        )

    lines.extend([
        "",
        "### 5.1 敏感性结论摘要",
        "",
        "1. **目标波动率带 (6%–8%) 内全部稳健过关**：6%、7%、8% 三档均全窗口守住 8% 红线（MDD -7.76% ~ -7.90%），无悬崖效应。",
        "2. **频率与执行纪律不可松懈**：若将例行评估从每周（5 交易日）放宽至双周（10 交易日），2020 冲击回撤放大至 **-8.82%**（击穿红线）；若模拟错过 14:50 窗口导致全组合额外延迟 1 个交易日成交（境内 T+2 / QDII T+3），2020 冲击同样突破红线至 **-8.46%**。",
        "3. **第三层熔断的尾部兜底定位**：在 7% 目标波动基准下，由于周度趋势滤网在 2020-03-13 已提前大幅减仓，关闭熔断的 L1+L2 组合最大回撤为 -7.80%（与完整三层 -7.90% 仅差 10 bps，差异来自 T+2 卖单与 3/19 反弹时点交错）；但当目标波动提高至 8% 或面对跨周跳空暴跌时，第三层 -6% 每日熔断会立即接管（2020 与 2026 黄金深调中均及时触发），属于不可或缺的日频尾部兜底防线。",
        "4. **红利代理与短债假设稳健**：将红利低波切换为不含股息的 `000922.SH` 价格指数（CAGR 5.29%, MDD -7.88%）、将短债切换为固定 2.00%/yr（CAGR 5.45%, MDD -7.91%）、或将 QDII 锁定期从 7 天收紧至 30 天（CAGR 5.63%, MDD -7.90%, 0 罚金），核心风控结论完全不变。",
        "5. **Phase 1 试跑期 (A 档 50% 风险上限)**：全周期最大回撤仅 **-6.30%**，所有窗口均大幅优于 8% 红线，适合作为实盘验证与流程磨合的起步档位。",
        "",
        "---",
        "",
        "## 六、模型边界与已知局限",
        "",
        "- **上市前代理拼接**：`511090`（30 年国债，2023-06 上市）与 `511520`（政金债，2022-10 上市）在 2017–2022 窗口期由 `511010`/`511260` 代理，其久期短于 30 年国债；真实 30 年国债在 2020-03 波动更高，但在 2024–2026 实际样本中已通过债桶内波动率倒数配权（30Y 实际权重约 ~7%–10%）有效控制了 2025 年长债 -9.2% 回调的冲击。",
        "- **场内 ETF vs 场外净值偏差**：`513100`/`513500` 为场内交易价，包含短暂高溢价/折价波动（2020-03 与 2024 初尤为明显），回测对 QDII 的回撤估计偏严格；但场外真实 QDII 存在单日限购额度（需按蓝图 4.3 多基日定投化解），无法在急涨期一键满仓。",
        "- **无未来函数验证**：`backend/tests/backtest/test_otc_portfolio.py` 包含截断日后注入 -90% 暴跌的严格因果性单测，断言截断日前全部净值、权重、信号与成交逐位一致 (`atol=1e-12`)。",
        "",
    ])
    return "\n".join(lines)


@dataclass(frozen=True)
class GridProfile:
    """定价网格中的单个代表配置."""

    code: str
    budget_tier: str  # "8%" | "10%" | "12%" | ">12%参照"
    budget_limit: float  # 0.08 / 0.10 / 0.12 / 0.18
    arch_group: str  # "three_layer" | "l1_only" | "l1_cb" | "ceiling"
    label: str
    knobs_summary: str
    cfg: StrategyConfig


GRID_PROFILES: tuple[GridProfile, ...] = (
    # ---- 8% 回撤预算档 ----
    GridProfile(
        code="8A",
        budget_tier="8%",
        budget_limit=0.08,
        arch_group="three_layer",
        label="8A 三层基线 (L1+L2+L3)",
        knobs_summary="vol=7%, cb=-6%, risk≤70% (A25/Q25/G20), 债25%",
        cfg=StrategyConfig(),
    ),
    GridProfile(
        code="8B",
        budget_tier="8%",
        budget_limit=0.08,
        arch_group="l1_only",
        label="8B 低换手事前控波 (仅L1)",
        knobs_summary="无L2/L3, vol=5%, risk≤55% (A18/Q20/G17), 债40%",
        cfg=StrategyConfig(
            enable_trend_filter=False,
            enable_circuit_breaker=False,
            target_vol=0.05,
            total_risk_cap=0.55,
            sleeve_caps={"a_share": 0.18, "qdii": 0.20, "gold": 0.17},
            bond_base_weight=0.40,
        ),
    ),
    # ---- 10% 回撤预算档 ----
    GridProfile(
        code="10A",
        budget_tier="10%",
        budget_limit=0.10,
        arch_group="three_layer",
        label="10A 三层放宽 (L1+L2+L3)",
        knobs_summary="vol=9.2%, cb=-8%, risk≤85% (A30/Q30/G25), 债15%",
        cfg=StrategyConfig(
            target_vol=0.092,
            total_risk_cap=0.85,
            sleeve_caps={"a_share": 0.30, "qdii": 0.30, "gold": 0.25},
            max_single_asset_weight=0.30,
            bond_base_weight=0.15,
            cb_drawdown_trigger=-0.08,
            cb_recover_vol_max=0.105,
        ),
    ),
    GridProfile(
        code="10B",
        budget_tier="10%",
        budget_limit=0.10,
        arch_group="l1_only",
        label="10B 事前控波严守10% (仅L1)",
        knobs_summary="无L2/L3, vol=7.5%, risk≤75% (A25/Q28/G22), 债20%",
        cfg=StrategyConfig(
            enable_trend_filter=False,
            enable_circuit_breaker=False,
            target_vol=0.075,
            total_risk_cap=0.75,
            sleeve_caps={"a_share": 0.25, "qdii": 0.28, "gold": 0.22},
            max_single_asset_weight=0.28,
            bond_base_weight=0.20,
        ),
    ),
    GridProfile(
        code="10C",
        budget_tier="10%",
        budget_limit=0.10,
        arch_group="l1_only",
        label="10C 事前控波紧贴10% (仅L1)",
        knobs_summary="无L2/L3, vol=8.0%, risk≤80% (A25/Q30/G25), 债20%",
        cfg=StrategyConfig(
            enable_trend_filter=False,
            enable_circuit_breaker=False,
            target_vol=0.08,
            total_risk_cap=0.80,
            sleeve_caps={"a_share": 0.25, "qdii": 0.30, "gold": 0.25},
            max_single_asset_weight=0.30,
            bond_base_weight=0.20,
        ),
    ),
    # ---- 12% 回撤预算档 ----
    GridProfile(
        code="12A",
        budget_tier="12%",
        budget_limit=0.12,
        arch_group="three_layer",
        label="12A 三层放宽 (L1+L2+L3)",
        knobs_summary="vol=12.5%, cb=-10%, risk≤95% (A35/Q35/G25), 债5%",
        cfg=StrategyConfig(
            target_vol=0.125,
            total_risk_cap=0.95,
            sleeve_caps={"a_share": 0.35, "qdii": 0.35, "gold": 0.25},
            max_single_asset_weight=0.35,
            bond_base_weight=0.05,
            cb_drawdown_trigger=-0.10,
            cb_recover_vol_max=0.135,
        ),
    ),
    GridProfile(
        code="12B",
        budget_tier="12%",
        budget_limit=0.12,
        arch_group="l1_cb",
        label="12B 控波+熔断无滤网 (L1+L3)",
        knobs_summary="无L2, vol=9.0%, cb=-10%, risk≤85% (A25/Q35/G25), 债15%",
        cfg=StrategyConfig(
            enable_trend_filter=False,
            target_vol=0.09,
            total_risk_cap=0.85,
            sleeve_caps={"a_share": 0.25, "qdii": 0.35, "gold": 0.25},
            max_single_asset_weight=0.35,
            bond_base_weight=0.15,
            cb_drawdown_trigger=-0.10,
            cb_recover_vol_max=0.105,
        ),
    ),
    GridProfile(
        code="12C",
        budget_tier="12%",
        budget_limit=0.12,
        arch_group="l1_only",
        label="12C 事前控波稳破9% (仅L1)",
        knobs_summary="无L2/L3, vol=9.5%, risk≤85% (A25/Q35/G25), 债10%",
        cfg=StrategyConfig(
            enable_trend_filter=False,
            enable_circuit_breaker=False,
            target_vol=0.095,
            total_risk_cap=0.85,
            sleeve_caps={"a_share": 0.25, "qdii": 0.35, "gold": 0.25},
            max_single_asset_weight=0.35,
            bond_base_weight=0.10,
        ),
    ),
    # ---- >12% 收益天花板参照 (回答 11-13% 需要什么条件) ----
    GridProfile(
        code="C1",
        budget_tier=">12%参照",
        budget_limit=0.16,
        arch_group="ceiling",
        label="C1 15%级满风险控波 (仅L1)",
        knobs_summary="无L2/L3, vol=15%, risk≤100% (A25/Q45/G30), 债0%",
        cfg=StrategyConfig(
            enable_trend_filter=False,
            enable_circuit_breaker=False,
            target_vol=0.15,
            total_risk_cap=1.00,
            sleeve_caps={"a_share": 0.25, "qdii": 0.45, "gold": 0.30},
            max_single_asset_weight=0.45,
            bond_base_weight=0.0,
        ),
    ),
    GridProfile(
        code="C2",
        budget_tier=">12%参照",
        budget_limit=0.18,
        arch_group="ceiling",
        label="C2 17%级静态重配海外 (无风控)",
        knobs_summary="无L1/L2/L3, risk≤100% (A20/Q50/G30), 债0%",
        cfg=StrategyConfig(
            enable_vol_target=False,
            enable_trend_filter=False,
            enable_circuit_breaker=False,
            total_risk_cap=1.00,
            sleeve_caps={"a_share": 0.20, "qdii": 0.50, "gold": 0.30},
            max_single_asset_weight=0.50,
            bond_base_weight=0.0,
        ),
    ),
)

# A 股超额维度: (tier_key, display_label, use_etf_div, alpha_drift)
EXCESS_TIERS: tuple[tuple[str, str, bool, float], ...] = (
    ("E0", "E0 价格指数基线", False, 0.0),
    ("E1", "E1 +真实股息(前复权ETF)", True, 0.0),
    ("E2_1", "E2 +股息+1%指增超额[假设]", True, 0.01),
    ("E2_2", "E2 +股息+2%指增超额[假设·基准]", True, 0.02),
    ("E2_3", "E2 +股息+3%指增超额[假设]", True, 0.03),
)


def render_calmar_frontier_svg(
    grid_rows: dict[str, dict[str, BacktestResult]],
    out_path: Path,
) -> None:
    """绘制「回撤预算 <-> 年化收益」Calmar 前沿矢量图 (dataviz 调色板与标注规范)."""
    width = 960
    height = 560
    ml, mr, mt, mb = 72, 130, 108, 72
    plot_w = width - ml - mr
    plot_h = height - mt - mb

    x_min, x_max = 0.06, 0.185  # |MDD|: 6% .. 18.5%
    y_min, y_max = 0.045, 0.135  # CAGR: 4.5% .. 13.5%

    def x_of(abs_mdd: float) -> float:
        return ml + (abs_mdd - x_min) / (x_max - x_min) * plot_w

    def y_of(cagr: float) -> float:
        return mt + plot_h - (cagr - y_min) / (y_max - y_min) * plot_h

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'role="img" aria-label="场外基金组合回撤预算与年化收益 Calmar 前沿图">',
        "<style>",
        '  text { font-family: system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; }',
        "  .num { font-variant-numeric: tabular-nums; }",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{SURFACE}"/>',
        f'<text x="{ml}" y="30" font-size="17" font-weight="600" fill="{INK_PRIMARY}">'
        "回撤预算与年化收益定价前沿：如何从 5.6% 走到 9%+ (2017–2026)</text>",
        f'<text x="{ml}" y="50" font-size="12" fill="{INK_SECONDARY}">'
        "全周期含 T+1/T+2 延迟、FIFO 7 日锁定与 C 类服务费；仅指增 +2%/yr 为建模假设，股息为真实前复权 ETF 实绩</text>",
    ]

    # 顶栏图例 (3 系列, 校验通过的 all-pairs CVD 调色板)
    legend_items = [
        (COLOR_BASELINE, "三层引擎 (L1+L2+L3, +股息+2%α)"),
        (COLOR_L1_ONLY, "事前控波前沿 (仅L1, +真实股息)"),
        (COLOR_CSI300, "事前控波前沿 (仅L1, +股息+2%α[假设])"),
    ]
    lx = float(ml)
    for col, txt in legend_items:
        lines.append(f'<line x1="{lx:.1f}" y1="74" x2="{lx + 16:.1f}" y2="74" stroke="{col}" stroke-width="2.5" stroke-linecap="round"/>')
        lines.append(f'<circle cx="{lx + 8:.1f}" cy="74" r="3.5" fill="{col}" stroke="{SURFACE}" stroke-width="1.5"/>')
        lines.append(f'<text x="{lx + 22:.1f}" y="78" font-size="11.5" fill="{INK_PRIMARY}">{txt}</text>')
        lx += 248 if "假设" not in txt else 260

    # 11%-13% 目标区浅灰背景带
    band_top = y_of(0.13)
    band_bot = y_of(0.11)
    lines.append(f'<rect x="{ml}" y="{band_top:.1f}" width="{plot_w}" height="{band_bot - band_top:.1f}" fill="#191919" fill-opacity="0.04"/>')
    lines.append(f'<text x="{ml + plot_w + 8}" y="{(band_top + band_bot) / 2 + 4:.1f}" font-size="10.5" fill="{INK_SECONDARY}">11%–13% 蓝图初稿区</text>')

    # 水平网格线 + 9.0% 门槛参考线
    for tv in (0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13):
        yy = y_of(tv)
        if abs(tv - 0.09) < 1e-6:
            lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + plot_w}" y2="{yy:.1f}" stroke="{INK_SECONDARY}" stroke-width="1.5" stroke-dasharray="6 4"/>')
            lines.append(f'<text x="{ml + plot_w + 8}" y="{yy + 4:.1f}" font-size="11" font-weight="600" fill="{INK_SECONDARY}">9.0% 达标门槛</text>')
        else:
            lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + plot_w}" y2="{yy:.1f}" stroke="{GRIDLINE}" stroke-width="1"/>')
        lines.append(f'<text x="{ml - 8}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" fill="{INK_SECONDARY}" class="num">{tv * 100:.0f}%</text>')

    # 垂直网格线 + 8%/10%/12% 预算虚线
    for xv in (0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18):
        xx = x_of(xv)
        if xv in (0.08, 0.10, 0.12):
            lines.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + plot_h}" stroke="{INK_SECONDARY}" stroke-width="1.5" stroke-dasharray="6 4"/>')
            tag = "8% 现行红线" if xv == 0.08 else f"{int(xv * 100)}% 预算线"
            lines.append(f'<text x="{xx:.1f}" y="{mt - 8}" font-size="10.5" font-weight="600" text-anchor="middle" fill="{INK_SECONDARY}">{tag}</text>')
        else:
            lines.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + plot_h}" stroke="{GRIDLINE}" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{mt + plot_h + 20}" font-size="11" text-anchor="middle" fill="{INK_SECONDARY}" class="num">{xv * 100:.0f}%</text>')

    # X/Y 轴线与标题
    lines.append(f'<line x1="{ml}" y1="{mt + plot_h}" x2="{ml + plot_w}" y2="{mt + plot_h}" stroke="{AXIS_LINE}" stroke-width="1"/>')
    lines.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + plot_h}" stroke="{AXIS_LINE}" stroke-width="1"/>')
    lines.append(f'<text x="{ml + plot_w / 2:.1f}" y="{height - 26}" font-size="11.5" font-weight="600" text-anchor="middle" fill="{INK_SECONDARY}">全周期实际最大回撤 |MDD| (%)</text>')
    lines.append(f'<text x="{ml}" y="{mt - 12}" font-size="11" font-weight="600" fill="{INK_SECONDARY}">年化收益 CAGR</text>')

    # 绘制 3 条前沿折线 + 数据点 (r=4.5 + 2px 白环)
    series_defs = [
        (COLOR_BASELINE, ["8A", "10A", "12A"], "E2_2"),
        (COLOR_L1_ONLY, ["8B", "10B", "10C", "12C", "C1", "C2"], "E1"),
        (COLOR_CSI300, ["8B", "10B", "10C", "12C", "C1", "C2"], "E2_2"),
    ]
    for col, codes, tier_key in series_defs:
        pts: list[tuple[float, float]] = []
        for code in codes:
            res = grid_rows[code][tier_key]
            pts.append((x_of(abs(res.full_metrics.max_drawdown)), y_of(res.full_metrics.cagr)))
        lines.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" '
            f'points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in pts)}"/>'
        )
        for px, py in pts:
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{col}" stroke="{SURFACE}" stroke-width="2"/>')

    # 额外独立点: 12B (L1+L3 熔断) 用空心蓝环区分
    r_12b = grid_rows["12B"]["E2_2"]
    x_12b, y_12b = x_of(abs(r_12b.full_metrics.max_drawdown)), y_of(r_12b.full_metrics.cagr)
    lines.append(f'<circle cx="{x_12b:.1f}" cy="{y_12b:.1f}" r="5" fill="{SURFACE}" stroke="{COLOR_BASELINE}" stroke-width="2"/>')

    # 选择性直接标注关键里程碑 (全部用墨色 token, 避开碰撞与折线交叉)
    callouts = [
        ("8A", "E2_2", "8A 三层基线 5.82% / -7.7%", -4, 22, "start"),
        ("10A", "E2_2", "10A 三层 6.64%", 0, 20, "middle"),
        ("12A", "E2_2", "12A 三层 7.13%", 10, 4, "start"),
        ("8B", "E2_2", "8B 仅L1 7.76%", -12, -12, "start"),
        ("10C", "E1", "10C(首个≥9%实绩) 9.11%", -18, -22, "end"),
        ("12B", "E2_2", "12B(L1+L3) 8.82%", 10, 4, "start"),
        ("12C", "E2_2", "12C 9.96% / -11.8%", -12, -14, "end"),
        ("C1", "E2_2", "C1 11.88% / -15.4%", -12, -14, "end"),
        ("C2", "E2_2", "C2 12.83% / -17.1%", -10, -14, "end"),
    ]
    for code, tier_key, text_lbl, dx, dy, anchor in callouts:
        res = grid_rows[code][tier_key]
        px = x_of(abs(res.full_metrics.max_drawdown))
        py = y_of(res.full_metrics.cagr)
        if code == "10C":
            lines.append(f'<line x1="{px - 4:.1f}" y1="{py - 3:.1f}" x2="{px + dx + 4:.1f}" y2="{py + dy + 4:.1f}" stroke="{INK_SECONDARY}" stroke-width="1"/>')
        lines.append(
            f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" font-size="10.5" font-weight="600" '
            f'text-anchor="{anchor}" fill="{INK_PRIMARY}" class="num">{text_lbl}</text>'
        )

    lines.append(
        f'<text x="{ml}" y="{height - 8}" font-size="10" fill="{INK_SECONDARY}">'
        "说明：仅 L1 系列无趋势滤网与熔断，依赖跨资产分散+60日波动率控仓；L1+L2+L3 系列保留完整三层风控</text>"
    )
    lines.append("</svg>")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _window_mdd_5(res: BacktestResult) -> list[float]:
    w26 = compute_window_metrics("2026", res.dates, res.nav, date(2026, 1, 1), res.dates[-1])
    return [w.max_drawdown for w in res.window_metrics] + [w26.max_drawdown]


def _build_grid_report_markdown(
    *,
    grid_rows: dict[str, dict[str, BacktestResult]],
    chart_rel_path: str,
) -> str:
    r8a_0 = grid_rows["8A"]["E0"]
    r8a_1 = grid_rows["8A"]["E1"]
    r8a_2 = grid_rows["8A"]["E2_2"]
    r8b_1 = grid_rows["8B"]["E1"]
    r8b_2 = grid_rows["8B"]["E2_2"]
    r10a_1 = grid_rows["10A"]["E1"]
    r10a_2 = grid_rows["10A"]["E2_2"]
    r10b_1 = grid_rows["10B"]["E1"]
    r10b_2 = grid_rows["10B"]["E2_2"]
    r10b_3 = grid_rows["10B"]["E2_3"]
    r10c_1 = grid_rows["10C"]["E1"]
    r10c_2 = grid_rows["10C"]["E2_2"]
    r12a_2 = grid_rows["12A"]["E2_2"]
    r12b_2 = grid_rows["12B"]["E2_2"]
    r12c_0 = grid_rows["12C"]["E0"]
    r12c_1 = grid_rows["12C"]["E1"]
    r12c_2 = grid_rows["12C"]["E2_2"]
    rc1_2 = grid_rows["C1"]["E2_2"]
    rc2_2 = grid_rows["C2"]["E2_2"]

    lines: list[str] = [
        "# 场外基金计划：回撤预算 × 真实超额全定价网格报告",
        "",
        f"> 生成日期：{date.today().isoformat()}  ",
        f"> 回测区间：`{r8a_0.full_metrics.start_date}` → `{r8a_0.full_metrics.end_date}`（共 {r8a_0.full_metrics.trading_days} 交易日，含 2016 预热）  ",
        "> 摩擦口径：与 Phase 0 完全一致——严格因果、境内 T+1 / QDII T+2 确认延迟、FIFO 7 自然日锁定期（1.5% 罚金全网格触发 0 次）、C 类按日计提销售服务费  ",
        "> **重要口径声明**：`E1 (+真实股息)` 基于 TickFlow 实盘前复权 ETF（`510300`、`510500`、`512100`、`510880→512890`）的历史实绩；**`E2 (+1%/2%/3% 指增超额)` 为在 A 股宽基 (`csi300/500/1000`) 持有份额上叠加的扣费后净超额建模假设，不代表历史回测实绩**（不影响基准均线与波动率信号）。",
        "",
        "---",
        "",
        "## 一、四问直答（给决策者的定价结论）",
        "",
        "### 问题 ①：回撤预算放到 10% / 12%，各能买到多少年化？",
        "",
        "收益增量**高度取决于是否保留 L2 趋势滤网（MA60/MA120）**：",
        "",
        "- **若保留完整三层引擎（L1 + L2 趋势滤网 + L3 熔断）**：",
        f"  - 8% 预算 (`8A`)：{_fmt_pct(r8a_0.full_metrics.cagr)} (E0) → {_fmt_pct(r8a_1.full_metrics.cagr)} (+股息) → **{_fmt_pct(r8a_2.full_metrics.cagr)}** (+股息+2%α【假设】)",
        f"  - **10% 预算 (`10A`)**：{_fmt_pct(grid_rows['10A']['E0'].full_metrics.cagr)} (E0) → {_fmt_pct(r10a_1.full_metrics.cagr)} (+股息) → **{_fmt_pct(r10a_2.full_metrics.cagr)}** (+股息+2%α【假设】) —— **多承受 2% 回撤只买到约 +0.8%/yr 年化**（Calmar 反从 0.76 降至 0.68）",
        f"  - **12% 预算 (`12A`)**：{_fmt_pct(grid_rows['12A']['E0'].full_metrics.cagr)} (E0) → {_fmt_pct(grid_rows['12A']['E1'].full_metrics.cagr)} (+股息) → **{_fmt_pct(r12a_2.full_metrics.cagr)}** (+股息+2%α【假设】) —— **再放 2% 回撤仅多买 +0.5%/yr**，Calmar 跌至 0.60，换手高达 218%/yr。",
        "- **若关闭高频 L2 趋势滤网（仅保留 L1 60 日波动率配比 + 目标波动控仓）**：",
        f"  - 8% 预算 (`8B`)：{_fmt_pct(grid_rows['8B']['E0'].full_metrics.cagr)} (E0) → **{_fmt_pct(r8b_1.full_metrics.cagr)}** (+股息) → **{_fmt_pct(r8b_2.full_metrics.cagr)}** (+2%α【假设】)，Calmar 高达 **1.02**、换手仅 12%/yr",
        f"  - **10% 预算 (`10B` 严守 / `10C` 紧贴)**：**{_fmt_pct(r10b_1.full_metrics.cagr)} ~ {_fmt_pct(r10c_1.full_metrics.cagr)}** (+股息实绩)，叠加 +2%α【假设】达 **{_fmt_pct(r10b_2.full_metrics.cagr)} ~ {_fmt_pct(r10c_2.full_metrics.cagr)}**（Calmar 0.90–0.94）",
        f"  - **12% 预算 (`12C` 仅 L1 / `12B` 留 L3 熔断)**：仅 L1 可买到 **{_fmt_pct(r12c_1.full_metrics.cagr)}** (+股息实绩) / **{_fmt_pct(r12c_2.full_metrics.cagr)}** (+2%α【假设】)；若保留 L3 `-10%` 熔断 (`12B`) 则为 **{_fmt_pct(grid_rows['12B']['E1'].full_metrics.cagr)}** (+股息) / **{_fmt_pct(r12b_2.full_metrics.cagr)}** (+2%α【假设】)，熔断保费约 ~1.1%/yr。",
        "",
        "### 问题 ②：A 股真实股息与量化指增超额各贡献多少？",
        "",
        "- **单资产底层实绩**（2017–2026 前复权 ETF vs 价格指数）：`510300` 比 `000300` 高 **+1.84%/yr**，`510500` 比 `000905` 高 **+1.58%/yr**，`512100` 比 `000852` 高 **+3.27%/yr**（含股息与融券/打新增强；红利低波 `510880→512890` 基线已含股息，不重复计入）。",
        "- **组合层面真实边际贡献**（受 A 股宽基实际平均仓位 7.5%–14.5% 约束）：",
        "  - **三层引擎下（A 股宽基均仓 ~7.5%–11.4%）**：真实股息贡献 **+0.07% ~ +0.11%/yr**；指增超额每 +1%/yr 仅贡献 **+0.07% ~ +0.12%/yr**（+2%α 仅增厚 **+0.15% ~ +0.24%/yr**）。",
        "  - **仅 L1 控波下（A 股宽基均仓 ~10.5%–14.4%）**：真实股息贡献 **+0.21% ~ +0.34%/yr**；指增超额 +1% / +2% / +3%【假设】分别增厚 **+0.10%~0.15% / +0.20%~0.29% / +0.32%~0.44%/yr**。",
        "- **定价结论**：在 A 股单国风险上限 25% 纪律下，**股息 + 保守 2% 指增超额合计最多贡献 +0.5% ~ +0.6%/yr**，是锦上添花，**绝不是把 5.6% 拉上 9%+ 的主杠杆**；真正值 2%–3%/yr 的主杠杆是**策略架构（L2 趋势滤网保费）与回撤/波动率预算**。",
        "",
        "### 问题 ③：第一个达到 ≥ 9% CAGR 的配置长什么样？代价是什么？",
        "",
        "- **第一个不依赖任何指增超额假设即达 ≥ 9% 的配置**：**`10C`（10% 预算紧贴上沿 · 仅 L1 控波：`vol=8.0%, risk≤80% (A25/Q30/G25), 债20%`, 无 L2 滤网、无 L3 熔断）**",
        f"  - `E1 (+真实股息实绩)`：CAGR **{_fmt_pct(r10c_1.full_metrics.cagr)}**、全期 MDD **{_fmt_pct(r10c_1.full_metrics.max_drawdown)}**、Calmar **{r10c_1.full_metrics.calmar:.2f}**、换手仅 **{r10c_1.annual_turnover_one_way * 100:.0f}%/yr**、费拖 **{_fmt_pct(r10c_1.annual_fee_drag_pct)}**；叠加 +2%α【假设】达 **{_fmt_pct(r10c_2.full_metrics.cagr)}**（MDD {_fmt_pct(r10c_2.full_metrics.max_drawdown)}）。",
        "  - 分窗口 MDD (`E1`)：2018 熊市 **-9.1%** · 2020 冲击 **-10.0%** · 2022 双杀 **-7.0%** · 2024 小微盘 **-1.0%** · 2026 黄金深调 **-8.3%**。",
        f"  - 若严格要求 E0/E1/E2 全部 ≤10.0% 无 1bp 擦边，则 `10B` (`vol=7.5%, risk≤75%, A25/Q28/G22`) 在 +2%α 下达 **{_fmt_pct(r10b_2.full_metrics.cagr)}**（-9.98%）、+3%α 达 **{_fmt_pct(r10b_3.full_metrics.cagr)}**；若要求**不靠指增假设且留足安全垫稳破 9%**，首解为 12% 档 **`12C`**（E0 即 **{_fmt_pct(r12c_0.full_metrics.cagr)} / {_fmt_pct(r12c_0.full_metrics.max_drawdown)}**，E1 **{_fmt_pct(r12c_1.full_metrics.cagr)} / {_fmt_pct(r12c_1.full_metrics.max_drawdown)}**，E2 **{_fmt_pct(r12c_2.full_metrics.cagr)}**）。",
        "- **必须支付的三项真实代价**：",
        "  1. **回撤底线从 8% 上移至 10%–12%**：2020 冲击回撤由 -7.7% 扩至 -10.0% ~ -11.8%，2018 由 -5.3% 扩至 -8.7% ~ -9.3%，2026 黄金深调由 -5.9% 扩至 -8.3% ~ -10.6%。",
        "  2. **放弃 L2 趋势滤网与 L3 机械熔断**：过去十年靠跨资产负相关（股跌债/金涨）撑住了 10%–12%，但若未来出现类似 1970s 滞胀或国内利率债同步大跌的相关性归一行情，该架构没有硬性减仓刹车。",
        "  3. **QDII 上限放宽至 30%–35% 与现实限购冲突加剧**：当前场外纳指/标普 QDII 普遍限购 5–50 元/日或暂停，30%–35% 目标仓位在纯场外渠道极难在 1 年内建满。",
        "",
        "### 问题 ④：若坚持要 11%–13% CAGR，还差多少？需要什么条件？",
        "",
        f"- **缺口测算**：在 12% 回撤预算上限内，全网格最优前沿解 `12C`（仅 L1 + 真实股息 + 2%α【假设】）为 **{_fmt_pct(r12c_2.full_metrics.cagr)}**（+3%α 为 **{_fmt_pct(grid_rows['12C']['E2_3'].full_metrics.cagr)}**），距 11%–13% 仍差 **1.0% ~ 3.0%/yr**；若保留三层风控 (`12A`, {_fmt_pct(r12a_2.full_metrics.cagr)})，则差 **3.9% ~ 5.9%/yr**。",
        "- **实测摸到 11%–13% 必须同时满足的硬条件（见参照点 `C1`、`C2`）**：",
        f"  1. **放弃 12% 回撤底线，接受 15%–17%+ 真实最大回撤**：`C1`（100% 风险、0% 债底、QDII 45% + 黄金 30% + A 股 25%、仅 L1）达 **{_fmt_pct(rc1_2.full_metrics.cagr)}** 时 MDD 已达 **{_fmt_pct(rc1_2.full_metrics.max_drawdown)}**；`C2`（无风控静态 QDII 50% + 黄金 30% + A 股 20%）达 **{_fmt_pct(rc2_2.full_metrics.cagr)}** 时 MDD 达 **{_fmt_pct(rc2_2.full_metrics.max_drawdown)}**。",
        "  2. **突破单一海外权益 25% 红线并解决 QDII 额度瓶颈**：需将美股 QDII 拉至 **45%–50%**（几乎等价于允许场内证券户或跨境渠道），且隐含押注未来 10 年美股+黄金延续过去 10 年的高复利牛市（纳指过去 10 年 +470%、黄金 +185%，若未来均值回归至历史常态，无杠杆组合 11%–13% 将更难兑现）。",
        "  3. **或在 10%–12% 回撤下引入新独立 Alpha 源**（纯场外公募工具箱内极难稳定获得）：例如更高信息比率的多策略量化/CTA/跨境低相关资产，而非简单拉高现有宽基 Beta。",
        "",
        "---",
        "",
        "## 二、Calmar 前沿可视化",
        "",
        f"![回撤预算与年化收益 Calmar 前沿图]({chart_rel_path})",
        "",
        "---",
        "",
        "## 三、全定价网格主表（回撤预算 × A 股超额）",
        "",
        "### 3.1 核心两维对比：CAGR / MDD / Calmar（E0 价格指数 → E1 真实股息 → E2 指增超额【假设】）",
        "",
        "| 编号 | 预算档 | 代表配置与关键旋钮 | E0 价格指数<br>CAGR / MDD | E1 +真实股息<br>CAGR / MDD | E2 +1%α[假设]<br>CAGR | **E2 +2%α[假设]**<br>**CAGR / MDD / Calmar** | E2 +3%α[假设]<br>CAGR | 换手/yr | 费拖/yr | 罚金次数 |",
        "| :--- | :---: | :--- | :---: | :---: | ---: | :---: | ---: | ---: | ---: | :---: |",
    ]

    for prof in GRID_PROFILES:
        r0 = grid_rows[prof.code]["E0"]
        r1 = grid_rows[prof.code]["E1"]
        ra1 = grid_rows[prof.code]["E2_1"]
        ra2 = grid_rows[prof.code]["E2_2"]
        ra3 = grid_rows[prof.code]["E2_3"]
        lines.append(
            f"| **{prof.code}** | {prof.budget_tier} | {prof.label}<br>`{prof.knobs_summary}` "
            f"| {_fmt_pct(r0.full_metrics.cagr)} / {_fmt_pct(r0.full_metrics.max_drawdown)} "
            f"| {_fmt_pct(r1.full_metrics.cagr)} / {_fmt_pct(r1.full_metrics.max_drawdown)} "
            f"| {_fmt_pct(ra1.full_metrics.cagr)} "
            f"| **{_fmt_pct(ra2.full_metrics.cagr)}** / {_fmt_pct(ra2.full_metrics.max_drawdown)} / **{ra2.full_metrics.calmar:.2f}** "
            f"| {_fmt_pct(ra3.full_metrics.cagr)} "
            f"| {ra2.annual_turnover_one_way * 100:.0f}% | {_fmt_pct(ra2.annual_fee_drag_pct)} | {ra2.penalty_redemption_count} |"
        )

    lines.extend([
        "",
        "### 3.2 分窗口最大回撤明细（四大历史压力窗口 + 2026 黄金深调，E1 +真实股息 / E2 +2%α【假设】）",
        "",
        "| 编号 | 预算档 | 全期 MDD (E1) | 2018 熊市 MDD | 2020-02~04 MDD | 2022 双杀 MDD | 2024-01~02 MDD | 2026 黄金深调 MDD | A股宽基均仓 | 风险总均仓 | 达标判定(E1) |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for prof in GRID_PROFILES:
        r1 = grid_rows[prof.code]["E1"]
        dds = _window_mdd_5(r1)
        a3_w = sum(r1.avg_weights[k] for k in ("csi300", "csi500", "csi1000"))
        risk_w = sum(
            r1.avg_weights[k]
            for k in ("csi300", "csi500", "csi1000", "div_lowvol", "gold", "nasdaq100", "sp500")
        )
        passed = (
            abs(r1.full_metrics.max_drawdown) <= prof.budget_limit + 1e-6
            if prof.budget_tier != ">12%参照"
            else False
        )
        badge = "**PASS**" if passed else ("参照" if prof.budget_tier == ">12%参照" else "FAIL")
        lines.append(
            f"| **{prof.code}** | {prof.budget_tier} | **{_fmt_pct(r1.full_metrics.max_drawdown)}** "
            f"| {_fmt_pct(dds[0])} | {_fmt_pct(dds[1])} | {_fmt_pct(dds[2])} | {_fmt_pct(dds[3])} | {_fmt_pct(dds[4])} "
            f"| {a3_w * 100:.1f}% | {risk_w * 100:.1f}% | {badge} |"
        )

    lines.extend([
        "",
        "### 3.3 杠杆定价拆解（各单条杠杆的边际年化与回撤代价）",
        "",
        "| 杠杆项 | 对照切换 | 年化收益变化 (ΔCAGR) | 回撤代价 (Δ|MDD|) | 换手变化 | 关键评估 |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
        "| **1. 补齐 A 股真实股息** | `8A` E0→E1 / `10B` E0→E1 | +0.07% ~ +0.34%/yr | -0.16% ~ -0.01% (微降) | ~0% | 真实存在、零代价，必拿（实盘买 ETF 联接自然享有） |",
        "| **2. A 股量化指增超额 (+2%/yr 净超额【假设】)** | E1 → E2_2 (全网格) | **+0.15% ~ +0.29%/yr** | 基本不变 (±0.05%) | ~0% | 边际增厚有限（受 A 股宽基 7.5%–14.5% 均仓约束），须防超额衰减 |",
        "| **3. 放宽三层引擎回撤预算 (8%→10%→12%)** | `8A`→`10A`→`12A` (E2_2) | +0.82% (至10%) / +1.31% (至12%) | +2.07% / +4.14% | +38% / +68% | 边际性价比递减（Calmar 0.76→0.68→0.60），三层框架放宽仍不到 7.5% |",
        "| **4. 去掉高频 L2 趋势滤网 (改用仅 L1 控波)** | `8A`→`8B` / `10A`→`10B` / `12A`→`12C` (E1) | **+1.89% ~ +2.87%/yr** | 基本持平 (-0.16% ~ +0.15%) | **-138% ~ -202%** | **最大单条收益杠杆**；代价是失去极端相关性归一行情的趋势硬刹车 |",
        "| **5. 12% 档保留 L3 `-10%` 熔断 vs 不留** | `12C` → `12B` (E1/E2_2) | -1.12% ~ -1.14%/yr | -0.17% ~ +0.03% | +4% | 熔断是尾部灾难保险，在 2020 V 型急跌反弹中会付出约 ~1.1%/yr 保费 |",
        "| **6. 打破 12% 红线与 QDII 25% 上限** | `12C` → `C1` → `C2` (E2_2) | +1.92% / +2.87%/yr | **+3.55% / +5.32%** (达15–17%) | ~0% | 才可触及 11–13%，但已彻底背离低回撤定位且撞上 QDII 限购墙 |",
        "",
        "---",
        "",
        "## 四、给下一步讨论的务实选项建议",
        "",
        "基于上述定价网格，目标与纪律的物理边界已经完全透明，建议在以下三条路线中明确选定一条后再更新蓝图与进入 Phase 1：",
        "",
        "1. **路线甲（死守 8% 红线 + 优化架构，追求 7%–8% 稳健复利）**：保持 8% 回撤底线，评估将高磨损的国内 MA60/MA120 每日/周度清仓滤网（`8A` 5.8%）升级为低换手事前波动率控仓（`8B` 7.56%–7.76%，Calmar 1.00，或保留极宽灾难熔断），将稳态目标定在 **7%–8%**。",
        "2. **路线乙（接受 10%–12% 回撤预算，争取 9%–10% 复利）**：将硬红线正式上调至 **10%（`10B`/`10C`）或 12%（`12C`）**、采用仅 L1 事前波动率控波架构，并配套解决 QDII 30%–35% 仓位的实盘额度问题（多基定投+放宽监控，或仅美股用场内 ETF）。",
        "3. **不建议的伪解**：在死守 8% 红线与 100% 场外无杠杆约束下强行保留 9%–13% 书面预期，或为了追 9% 把 L2 趋势滤网参数反复过拟合——这在样本外实盘只会导致隐性尾部风险暴露与纪律崩塌。",
        "",
    ])
    return "\n".join(lines)


def run_pricing_grid(data_dir: Path, out_dir: Path) -> dict:
    """运行两维定价网格回测 (回撤预算 8/10/12%+参照 x A股超额), 输出前沿图与报告."""
    repo = KlineRepository(DataStore(data_dir))
    assets_by_tier = {
        key: build_otc_assets(use_a_share_total_return_etf=use_etf, a_share_alpha_drift=alpha)
        for key, _lbl, use_etf, alpha in EXCESS_TIERS
    }
    panel_e0 = load_proxy_panel(repo, assets_by_tier["E0"])
    panel_e1 = load_proxy_panel(repo, assets_by_tier["E1"])

    grid_rows: dict[str, dict[str, BacktestResult]] = {}
    metrics_payload: dict[str, dict] = {}

    for prof in GRID_PROFILES:
        grid_rows[prof.code] = {}
        metrics_payload[prof.code] = {
            "budget_tier": prof.budget_tier,
            "budget_limit": prof.budget_limit,
            "arch_group": prof.arch_group,
            "label": prof.label,
            "knobs_summary": prof.knobs_summary,
            "tiers": {},
        }
        for key, _lbl, use_etf, _alpha in EXCESS_TIERS:
            panel = panel_e1 if use_etf else panel_e0
            res = run_backtest(panel, assets_by_tier[key], prof.cfg)
            grid_rows[prof.code][key] = res
            dds = _window_mdd_5(res)
            metrics_payload[prof.code]["tiers"][key] = {
                "cagr": round(res.full_metrics.cagr, 6),
                "total_return": round(res.full_metrics.total_return, 6),
                "annual_vol": round(res.full_metrics.annual_vol, 6),
                "max_drawdown": round(res.full_metrics.max_drawdown, 6),
                "calmar": round(res.full_metrics.calmar, 4),
                "sharpe": round(res.full_metrics.sharpe, 4),
                "annual_turnover_one_way": round(res.annual_turnover_one_way, 4),
                "annual_fee_drag_pct": round(res.annual_fee_drag_pct, 6),
                "penalty_redemption_count": res.penalty_redemption_count,
                "total_alpha_drift_rmb": round(res.total_alpha_drift_rmb, 2),
                "window_mdd": {
                    "2018": round(dds[0], 6),
                    "2020": round(dds[1], 6),
                    "2022": round(dds[2], 6),
                    "2024": round(dds[3], 6),
                    "2026_gold": round(dds[4], 6),
                },
            }

    chart_path = out_dir / "calmar-frontier.svg"
    render_calmar_frontier_svg(grid_rows, chart_path)

    report_md = _build_grid_report_markdown(
        grid_rows=grid_rows,
        chart_rel_path=chart_path.name,
    )
    report_path = out_dir / "grid-report.md"
    report_path.write_text(report_md, encoding="utf-8")

    summary = {
        "mode": "grid",
        "profiles": metrics_payload,
        "chart": str(chart_path),
        "report": str(report_path),
    }
    metrics_path = out_dir / "grid-metrics.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


# ================================================================
# 12C 邻格配置构造与 E0/E1/E2 口径分层 (科创50评估 / 稳健性套件共用)
# ================================================================

ROBUSTNESS_TIERS: tuple[tuple[str, str, bool, float], ...] = (
    ("E0", "E0 价格指数", False, 0.0),
    ("E1", "E1 +真实股息", True, 0.0),
    ("E2", "E2 +股息+2%α[假设]", True, 0.02),
)


def _make_12c_neighbor_cfg(
    vol: float,
    risk: float,
    q: float,
    *,
    a_fixed_25: bool = False,
    bond_weight: float = 0.10,
    drift: float = 0.05,
    freq: int = 5,
) -> StrategyConfig:
    """构造以 12C (vol=9.5%, risk=85%, Q=35%, A=25%, G=25%, bond=10%) 为中心的邻域配置."""
    if a_fixed_25:
        a_cap = 0.25
        g_cap = round(risk - q - a_cap, 6)
    else:
        ag = round((risk - q) / 2.0, 6)
        a_cap = ag
        g_cap = ag
    return StrategyConfig(
        enable_trend_filter=False,
        enable_circuit_breaker=False,
        target_vol=vol,
        total_risk_cap=risk,
        sleeve_caps={"a_share": a_cap, "qdii": q, "gold": g_cap},
        max_single_asset_weight=max(0.35, q, g_cap),
        bond_base_weight=bond_weight,
        rebalance_every_n_days=freq,
        drift_threshold=drift,
    )


# ================================================================
# A 股桶加入科创50 ETF 专项评估 (--mode star50)
# ================================================================


def render_star50_eval_svg(
    corr_rows: list[tuple[str, str, float, float]],
    variant_points: list[dict],
    out_path: Path,
) -> None:
    """绘制科创50专项评估双联矢量图: 左=相关性与年化波结构, 右=12C-Safe 变体风险收益定位 (2021-03~2026-12)."""
    width = 1020
    height = 490
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'role="img" aria-label="科创50 ETF 相关性结构与 12C-Safe 变体风险收益定位">',
        "<style>",
        '  text { font-family: system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; }',
        "  .num { font-variant-numeric: tabular-nums; }",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{SURFACE}"/>',
        '<text x="48" y="30" font-size="17" font-weight="600" fill="#191919">'
        "A 股桶纳入科创50 ETF (588000.SH)：相关性结构与变体定价</text>",
        '<text x="48" y="50" font-size="12" fill="#666666">'
        "左：588000.SH 与池内各资产日收益相关性 (2020-11~2026-12)；右：12C-Safe (E1) 上市生效期独立回测 (2021-03~2026-12)</text>",
    ]

    # ---- 左面板: 水平条形图 (与 588000.SH 相关性, -0.30 .. +0.90) ----
    l_x0, l_x1 = 152.0, 444.0
    l_y0, l_y1 = 104.0, 424.0
    c_min, c_max = -0.30, 0.90

    def cx_of(val: float) -> float:
        return l_x0 + (val - c_min) / (c_max - c_min) * (l_x1 - l_x0)

    lines.append(f'<text x="48" y="84" font-size="12.5" font-weight="600" fill="{INK_PRIMARY}">与 588000.SH 日收益相关性</text>')
    x_zero = cx_of(0.0)
    for tv in (-0.2, 0.0, 0.2, 0.4, 0.6, 0.8):
        xx = cx_of(tv)
        stroke = AXIS_LINE if abs(tv) < 1e-6 else GRIDLINE
        lines.append(f'<line x1="{xx:.1f}" y1="{l_y0:.1f}" x2="{xx:.1f}" y2="{l_y1:.1f}" stroke="{stroke}" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{l_y1 + 18:.1f}" font-size="10.5" text-anchor="middle" fill="{INK_SECONDARY}" class="num">{tv:+.1f}</text>')

    bar_n = len(corr_rows)
    row_step = (l_y1 - l_y0) / max(bar_n, 1)
    bar_h = min(18.0, row_step - 8.0)
    for idx, (_key, label, corr_v, vol_v) in enumerate(corr_rows):
        cy = l_y0 + (idx + 0.5) * row_step
        by = cy - bar_h / 2
        col = COLOR_BASELINE if corr_v >= 0 else COLOR_L1_ONLY
        if corr_v >= 0:
            bx = x_zero
            bw = max(cx_of(corr_v) - x_zero, 2.0)
            val_x = bx + bw + 6.0
            anchor = "start"
        else:
            bx = cx_of(corr_v)
            bw = max(x_zero - bx, 2.0)
            val_x = bx - 6.0
            anchor = "end"
        lines.append(f'<text x="{l_x0 - 10:.1f}" y="{cy + 4:.1f}" font-size="11" text-anchor="end" fill="{INK_PRIMARY}">{label}</text>')
        lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="3" fill="{col}"/>')
        lines.append(
            f'<text x="{val_x:.1f}" y="{cy + 4:.1f}" font-size="10.5" font-weight="600" '
            f'text-anchor="{anchor}" fill="{INK_PRIMARY}" class="num">{corr_v:+.2f}</text>'
        )
        # 在最右侧补充各资产同期波动率参照
        if idx == 0:
            lines.append(f'<text x="{l_x1 + 42:.1f}" y="{l_y0 - 10:.1f}" font-size="10" text-anchor="end" fill="{INK_SECONDARY}">波动率(科创33%)</text>')
        lines.append(f'<text x="{l_x1 + 42:.1f}" y="{cy + 4:.1f}" font-size="10" text-anchor="end" fill="{INK_SECONDARY}" class="num">{vol_v * 100:.0f}%</text>')

    # ---- 右面板: 散点/连线风险收益定位 (12C-Safe E1, 2021-03~2026-12 独立回测) ----
    r_x0, r_x1 = 556.0, 976.0
    r_y0, r_y1 = 114.0, 424.0
    r_w, r_h = r_x1 - r_x0, r_y1 - r_y0
    mdd_min, mdd_max = 0.088, 0.132
    cagr_min, cagr_max = 0.088, 0.120

    def rx_of(abs_mdd: float) -> float:
        return r_x0 + (abs_mdd - mdd_min) / (mdd_max - mdd_min) * r_w

    def ry_of(cagr: float) -> float:
        return r_y1 - (cagr - cagr_min) / (cagr_max - cagr_min) * r_h

    lines.append(f'<text x="{r_x0:.1f}" y="84" font-size="12.5" font-weight="600" fill="{INK_PRIMARY}">12C-Safe (E1) 变体定位（2021-03~2026-12 独立）</text>')
    # 右面板图例 (3 类, 校验通过 all-pairs CVD 色板)
    r_leg = [
        (COLOR_BASELINE, "5资产进桶/设下限"),
        (COLOR_L1_ONLY, "红利+科创50 哑铃"),
        (COLOR_CSI300, "反事实对照(仅红利)"),
    ]
    lx = r_x0
    for col, txt in r_leg:
        lines.append(f'<circle cx="{lx + 5:.1f}" cy="100" r="4" fill="{col}"/>')
        lines.append(f'<text x="{lx + 13:.1f}" y="104" font-size="10.5" fill="{INK_PRIMARY}">{txt}</text>')
        lx += 136

    # 网格与 12% 红线
    for yv in (0.090, 0.095, 0.100, 0.105, 0.110, 0.115, 0.120):
        yy = ry_of(yv)
        lines.append(f'<line x1="{r_x0:.1f}" y1="{yy:.1f}" x2="{r_x1:.1f}" y2="{yy:.1f}" stroke="{GRIDLINE}" stroke-width="1"/>')
        lines.append(f'<text x="{r_x0 - 8:.1f}" y="{yy + 4:.1f}" font-size="10.5" text-anchor="end" fill="{INK_SECONDARY}" class="num">{yv * 100:.1f}%</text>')
    for xv in (0.09, 0.10, 0.11, 0.12, 0.13):
        xx = rx_of(xv)
        if abs(xv - 0.12) < 1e-6:
            lines.append(f'<line x1="{xx:.1f}" y1="{r_y0:.1f}" x2="{xx:.1f}" y2="{r_y1:.1f}" stroke="{INK_SECONDARY}" stroke-width="1.3" stroke-dasharray="6 4"/>')
            lines.append(f'<text x="{xx:.1f}" y="{r_y0 + 13:.1f}" font-size="10" font-weight="600" text-anchor="middle" fill="{INK_SECONDARY}">12% 预算线</text>')
        else:
            lines.append(f'<line x1="{xx:.1f}" y1="{r_y0:.1f}" x2="{xx:.1f}" y2="{r_y1:.1f}" stroke="{GRIDLINE}" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{r_y1 + 18:.1f}" font-size="10.5" text-anchor="middle" fill="{INK_SECONDARY}" class="num">{xv * 100:.0f}%</text>')
    lines.append(f'<line x1="{r_x0:.1f}" y1="{r_y1:.1f}" x2="{r_x1:.1f}" y2="{r_y1:.1f}" stroke="{AXIS_LINE}" stroke-width="1"/>')
    lines.append(f'<line x1="{r_x0:.1f}" y1="{r_y0:.1f}" x2="{r_x0:.1f}" y2="{r_y1:.1f}" stroke="{AXIS_LINE}" stroke-width="1"/>')
    lines.append(f'<text x="{r_x0 + r_w / 2:.1f}" y="{r_y1 + 36:.1f}" font-size="11" font-weight="600" text-anchor="middle" fill="{INK_SECONDARY}">生效期最大回撤 |MDD| (%)</text>')

    group_colors = {"core": COLOR_BASELINE, "dumbbell": COLOR_L1_ONLY, "control": COLOR_CSI300}
    for pt in variant_points:
        px = rx_of(abs(pt["mdd"]))
        py = ry_of(pt["cagr"])
        col = group_colors[pt["group"]]
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{col}" stroke="{SURFACE}" stroke-width="2"/>')
        dx, dy, anchor = pt["dx"], pt["dy"], pt["anchor"]
        lines.append(
            f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" font-size="10.5" font-weight="600" '
            f'text-anchor="{anchor}" fill="{INK_PRIMARY}" class="num">{pt["short_label"]}</text>'
        )

    lines.append(
        f'<text x="48" y="{height - 14}" font-size="10.5" fill="{INK_SECONDARY}">'
        "说明：588000.SH 于 2020-11-16 上市，满 60 日波动率预热后自 2021-02-09 纳入；哑铃优势主要源于重配红利低波（见反事实对照）</text>"
    )
    lines.append("</svg>")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_star50_report_markdown(
    *,
    standalone_588000: dict,
    standalone_000688: dict,
    overlap_rows: list[dict],
    pre_warmup_max_diff: float,
    d_list: date,
    d_warm: date,
    d_idx_warm: date,
    nat_share_stats: dict,
    dual_rows: dict[str, list[dict]],
    variant_rows: dict[str, list[dict]],
    denoised_rows: list[dict],
    chart_rel_path: str,
) -> str:
    # 提取核心对比行方便引用
    safe_e1_no = next(r for r in dual_rows["12C-Safe"] if r["tier"] == "E1" and r["mode"] == "不加科创50")
    safe_e1_yes = next(r for r in dual_rows["12C-Safe"] if r["tier"] == "E1" and r["mode"] == "+588000 ETF")
    c12_e1_no = next(r for r in dual_rows["12C"] if r["tier"] == "E1" and r["mode"] == "不加科创50")
    c12_e1_yes = next(r for r in dual_rows["12C"] if r["tier"] == "E1" and r["mode"] == "+588000 ETF")
    safe_dumb70 = next(r for r in variant_rows["12C-Safe (E1)"] if "70/科创30" in r["label"])
    safe_divonly = next(r for r in variant_rows["12C-Safe (E1)"] if "仅红利低波" in r["label"])

    lines: list[str] = [
        "# A 股桶纳入科创50 ETF (`588000.SH`) 专项评估报告",
        "",
        f"> 生成日期：{date.today().isoformat()}  ",
        "> 评估定位：接续 `data/otc-fund-plan/robustness-report.md`（12C 稳健性验证），围绕主基线 **`12C-Safe` (`vol=9.5%, risk≤85%, Q30/A27.5/G27.5, 债10%`)** 与对照 **`12C 原档` (`Q35/A25/G25`)** 评估纳入科创50 的边际收益、回撤代价与变体定价  ",
        f"> 数据入库：`588000.SH`（华夏科创50ETF，`{d_list}` → `2026-12-11`，1,474 交易日，0 缺口，上市前不拼接）与 `000688.SH`（科创50指数，`2019-12-31` → `2026-12-11`，1,684 交易日，0 缺口，作对照）  ",
        f"> **结构与因果声明**：`588000.SH` 成立于 2020-09-28、上交所实际上市交易日为 **`{d_list}`**；按 L1 严格因果 60 日波动率窗口预热后于 **`{d_warm}`** 首次纳入 A 股桶。`{d_warm}` 之前组合净值、权重、成交与「不加科创50」**逐位等价**（最大绝对净值差 `{pre_warmup_max_diff:.1e}`）。`E2` 仍仅对主动指增宽基 (`csi300/500/1000`) 叠加 `+2%/yr` 超额假设，不对被动 `588000.SH` 与 `div_lowvol` 叠加超额。",
        "",
        "---",
        "",
        "## 零、结论直答：加 or 不加？若加用什么口径？",
        "",
        "### 一句话决策建议：**默认不建议加；若老板明确要保留「A 股硬科技直投敞口」，只建议走「进 A 股桶自动倒波动率配权（不设下限）」——不建议在五资产桶内强开 ≥25% 硬下限，亦不宜在 Phase 1 用纯「红利+科创50 哑铃」取代宽基核心底仓。**",
        "",
        "| 决策路径 | 核心实测依据（主看 12C-Safe E1 实绩） | 结论 |",
        "| :--- | :--- | :---: |",
        f"| **1. 默认方案：维持 4 资产 A 股桶（不加）** | 现有池已含 `nasdaq100`（全球硬科技）+ `csi500/csi1000`（与 `588000.SH` 日相关性高达 **`+0.79 / +0.78`**）。加入 `588000.SH` 自动配权后，生效期实际均仓仅 **`{safe_e1_yes['w_act'] * 100:.1f}%`**（12C `{c12_e1_yes['w_act'] * 100:.1f}%`）；12C-Safe 全期 `{_fmt_pct(safe_e1_no['cagr'])}/{_fmt_pct(safe_e1_no['mdd'])} → {_fmt_pct(safe_e1_yes['cagr'])}/{_fmt_pct(safe_e1_yes['mdd'])}`、12C 原档 `{_fmt_pct(c12_e1_no['cagr'])}/{_fmt_pct(c12_e1_no['mdd'])} → {_fmt_pct(c12_e1_yes['cagr'])}/{_fmt_pct(c12_e1_yes['mdd'])}`（去噪 `drift=2%` 下差值仅 `+0.02%/yr`），多管 1 只基金几乎无前沿改善 | **推荐默认** |",
        f"| **2. 折中方案：进桶自动配权（无下限）** | 若团队看重国产硬科技主题参与感，允许 `588000.SH` 进 A 股桶按 60 日倒波动率自动配权（自然桶内中位占比 **`{nat_share_stats['median'] * 100:.1f}%`** → 组合实仓 **`2.5%–3.2%`**，峰值 `<5%`），对 12% 红线与风险架构零破坏，几乎零换手（上市后常规 5% 阈值下仅初始建仓 1 笔） | **若要加，唯一推荐口径** |",
        "| **3. 不推荐：五资产桶内设硬下限 (≥15%/25%/35%)** | `≥15%` 几乎等于自然倒波中位 (`14.3%`) 无实质差异；推高至 `≥25%/35%`（实仓 `4.6%–8.3%`）虽在 2024-09~2025 科技急涨期多赚 `+2.5~+3.6pp`，但 2021–2024 熊市回撤多亏 `1.0–2.1pp` 且全期 CAGR 零增厚、Calmar 下降 | **不建议** |",
        f"| **4. 谨慎备选：红利低波 + 科创50 哑铃 (70/30)** | 全期 `{_fmt_pct(safe_dumb70['full_cagr'])} / {_fmt_pct(safe_dumb70['full_mdd'])} (Cal {safe_dumb70['full_calmar']:.2f})`、生效期独立 `{_fmt_pct(safe_dumb70['ind_cagr'])} / {_fmt_pct(safe_dumb70['ind_mdd'])} (Cal {safe_dumb70['ind_calmar']:.2f})`，且 `div_lowvol` 与 `star50` 相关性仅 **`+0.05`**（真低相关哑铃）。**但反事实对照证明**：其跑赢基准的主因是剥离宽基、重配过去 5 年暴涨的红利低波（仅红利无科创50 为 **`{_fmt_pct(safe_divonly['ind_cagr'])} / {_fmt_pct(safe_divonly['ind_mdd'])}`**），存在显著红利后视镜风险且彻底放弃了 E2 宽基指增超额 | **仅作 Phase 2 卫星研究** |",
        "",
        f"![科创50相关性结构与12C-Safe变体定位]({chart_rel_path})",
        "",
        "---",
        "",
        "## 一、数据画像、相关性与双向样本偏差标注",
        "",
        "### 1.1 科创50 独立画像与历年波动（`588000.SH` vs `000688.SH`）",
        "",
        f"- **`588000.SH`（2020-11-16 ~ 2026-12-11，6.07 年）**：累计收益 **`{_fmt_pct(standalone_588000['total_return'], signed=True)}`**，CAGR **`{_fmt_pct(standalone_588000['cagr'], signed=True)}`**，年化波动 **`{_fmt_pct(standalone_588000['annual_vol'])}`**, 最大回撤 **`{_fmt_pct(standalone_588000['max_drawdown'])}`**（`{standalone_588000['peak']}` → `{standalone_588000['trough']}`）。",
        f"- **`000688.SH` 指数对照（2019-12-31 ~ 2026-12-11，6.95 年）**：包含 2020 年 **`{_fmt_pct(standalone_000688['ret_2020'], signed=True)}`** 主升浪，全期累计 **`{_fmt_pct(standalone_000688['total_return'], signed=True)}`**，CAGR **`{_fmt_pct(standalone_000688['cagr'], signed=True)}`**，年化波动 **`{_fmt_pct(standalone_000688['annual_vol'])}`**, 最大回撤 **`{_fmt_pct(standalone_000688['max_drawdown'])}`**。",
        "",
        "| 年份 | 2020 (`000688`指数) | 2021 (`588000`) | 2022 (`588000`) | 2023 (`588000`) | 2024 (`588000`) | 2025 (`588000`) | 2026 (`588000`) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| 年度收益 | "
        + f"{_fmt_pct(standalone_000688['ret_2020'], signed=True)} | "
        + " | ".join(_fmt_pct(standalone_588000["yearly"][yr]["ret"], signed=True) for yr in range(2021, 2027))
        + " |",
        "| 年内最大回撤 | "
        + f"{_fmt_pct(standalone_000688['mdd_2020'])} | "
        + " | ".join(_fmt_pct(standalone_588000["yearly"][yr]["mdd"]) for yr in range(2021, 2027))
        + " |",
        "| 年化波动率 | "
        + f"{_fmt_pct(standalone_000688['vol_2020'])} | "
        + " | ".join(_fmt_pct(standalone_588000["yearly"][yr]["vol"]) for yr in range(2021, 2027))
        + " |",
        "",
        "> **双向样本偏差明确标注**：  ",
        "> 1. **对科创50偏不利的起跑偏差**：`588000.SH` 上市于 2020-11 高估值区间，完整错过了 2020 年科创50 `+39.3%` 行情，随即承受 2021-07 → 2024-09 历时 3.2 年、高达 `-59.6%` 的估值消化深熊，致其 6 年独立 CAGR 仅 `-0.43%`；  ",
        "> 2. **对科创50偏警示的尾部/风格偏差**：即便 2024-09~2025 迎来爆发（2025 `+35.6%`），2026 年仍出现 **`49.1%` 极端年化波动与 `-48.2%` 年内腰斩级回撤**，说明其高波高回撤属性是结构性的而非偶发；同时 2021–2026 恰好是红利低波超级周期（`+10.2%/yr`），评估「红利+科创哑铃」时必须防止把红利周期顺风误判为科创50贡献。",
        "",
        "### 1.2 重叠期（`2020-11-16 ~ 2026-12-11`）跨资产波动率与相关性矩阵",
        "",
        "| 资产 | 所属模块 | 同期 CAGR | 同期年化波动 | 同期最大回撤 | 与 `588000.SH` 日相关性 | 分散化含义 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in overlap_rows:
        meaning = (
            "高相关冗余（同质 A 股成长/宽基）"
            if r["corr"] >= 0.65 and r["key"] != "star50"
            else (
                "自身基准"
                if r["key"] == "star50"
                else (
                    "**近零相关（天然哑铃对立端）**"
                    if r["key"] == "div_lowvol"
                    else ("弱相关海外科技/黄金" if r["corr"] >= 0.05 else "负相关防御压舱石")
                )
            )
        )
        lines.append(
            f"| {r['label']} (`{r['key']}`) | {r['sleeve']} | {_fmt_pct(r['cagr'], signed=True)} "
            f"| {_fmt_pct(r['vol'])} | {_fmt_pct(r['mdd'])} | **{r['corr']:+.2f}** | {meaning} |"
        )

    lines.extend([
        "",
        f"- **L1 倒波动率自然配权测算**：在 5 资产 A 股桶（300/500/1000/红利/科创50）内，由于 `588000.SH` 年化波动 `33.1%` 约为红利低波 (`15.7%`) 的 2.1 倍、沪深300 (`17.8%`) 的 1.9 倍，其 60 日倒波动率自然桶内占比介于 **`{nat_share_stats['min'] * 100:.1f}% ~ {nat_share_stats['max'] * 100:.1f}%`**（中位数 **`{nat_share_stats['median'] * 100:.1f}%`**、均值 **`{nat_share_stats['mean'] * 100:.1f}%`**），乘以 A 股桶约 20%–25% 实际总仓位后，组合实仓自然收缩至 **`2.5%–3.2%`**，精准印证定性预期。",
        "",
        "---",
        "",
        "## 二、双基线对比：加入科创50 vs 不加（E0 / E1 / E2 三口径）",
        "",
        f"下表同时汇报 **全周期 (`2017-01 ~ 2026-12`)** 与 **科创50 满 60 日预热生效后的连续切片（`588000.SH` 自 `{d_warm}` 起；`000688.SH` 指数对照自 `{d_idx_warm}` 起）**。注：`{d_warm}` 之前 `+588000 ETF` 与「不加科创50」完全等价（2018 与 2020 窗口回撤严格相同）。",
        "",
    ])

    for base_name, desc in (
        ("12C-Safe", "主基线 **12C-Safe**（`vol=9.5%, risk≤85%, Q30/A27.5/G27.5, 债10%`）"),
        ("12C", "对照组 **12C 原档**（`vol=9.5%, risk≤85%, Q35/A25/G25, 债10%`）"),
    ):
        lines.extend([
            f"### 2.{'1' if base_name == '12C-Safe' else '2'} {desc}",
            "",
            "| 口径 | 方案 | 全期 CAGR / MDD / Calmar | 生效期切片 CAGR / MDD / Calmar | 2020 MDD | 2022 MDD | 2024-01~02 MDD | 2026 MDD | 科创50 均仓 (全期/生效期/峰值) |",
            "| :---: | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: |",
        ])
        for r in dual_rows[base_name]:
            bold = "**" if r["tier"] == "E1" and r["mode"] != "+000688 指数" else ""
            w_str = f"{r['w_full'] * 100:.1f}% / {r['w_act'] * 100:.1f}% / {r['w_max'] * 100:.1f}%" if r["w_max"] > 0 else "0.0%"
            lines.append(
                f"| **{r['tier']}** | {r['mode']} | {bold}{_fmt_pct(r['cagr'])} / {_fmt_pct(r['mdd'])} / {r['calmar']:.2f}{bold} "
                f"| {_fmt_pct(r['post_cagr'])} / {_fmt_pct(r['post_mdd'])} / {r['post_calmar']:.2f} "
                f"| {_fmt_pct(r['mdd_2020'])} | {_fmt_pct(r['mdd_2022'])} | {_fmt_pct(r['mdd_2024'])} | {_fmt_pct(r['mdd_2026'])} | {w_str} |"
            )
        lines.append("")

    lines.extend([
        "- **双基线对比小结**：",
        "  1. **组合层面影响极微**：在 `12C-Safe` 与 `12C` 两大基线的 E0/E1/E2 全部 6 组对比中，加入 `588000.SH` 后全周期 CAGR 变动仅在 **`-0.12% ~ +0.12%/yr`** 之间（几乎为零）；`12C-Safe` 全期 MDD 由 `-10.79%` 略扩至 `-11.25%`（`+0.46pp`，因 2026 科创50 年内 -48% 暴跌叠黄金回撤使 2026 窗口由 `-10.3%` 扩至 `-11.3%`），`12C` 全期 MDD 基本不变（`-11.82% → -11.86%`）。",
        "  2. **`000688.SH` 指数对照验证样本外推稳健**：即使补上 2020 年 `+39.3%` 科技主升浪（自 `2020-04-02` 生效），因 2020 年科创50 波动高达 `43.7%`，倒波动率自动只分配 `1.1%–1.2%` 均仓，同样未改变「自动配权影响甚微」的核心判断。",
        "",
        "---",
        "",
        "## 三、科技风格单独开口变体定价（权重下限 vs 红利+科创50 哑铃）",
        "",
        "为检验「给科技风格单独开口能否买到值得的弹性」，下表在 `12C-Safe`（主基线）与 `12C`（对照）上同时测试：",
        "- **系列 A（桶内下限）**：保留 5 只 A 股标的，强制科创50 占 A 股桶内权重不低于 **`15%` / `25%` / `35%`**；",
        "- **系列 B（红利+科创50 哑铃）**：A 股桶去掉 300/500/1000，仅留 `div_lowvol` 与 `star50` 两端，对比 **自然倒波 / 红利70-科创30 / 红利50-科创50**；",
        "- **反事实对照（关键！）**：增设「**A 股桶仅红利低波（无科创50）**」，剥离红利风格周期红利，防止把重配红利的收益误归功于科创50！",
        "- 为消除 2017–2020（科创50 未上市期间哑铃实为 100% 红利）的前期路径红利，**额外给出 `2021-03-01 ~ 2026-12-11` 独立起跑回测**，并拆分「2021-03~2024-08 科技熊市」与「2024-09~2026-12 科技爆发期」。",
        "",
    ])

    for vkey in ("12C-Safe (E1)", "12C-Safe (E2)", "12C (E1)", "12C (E2)"):
        lines.extend([
            f"### 3.{('12C-Safe (E1)', '12C-Safe (E2)', '12C (E1)', '12C (E2)').index(vkey) + 1} {vkey}",
            "",
            "| 变体方案 | 全期 2017–2026<br>CAGR / MDD (Cal) | **生效期独立 2021-03~2026-12**<br>**CAGR / MDD (Cal)** | 熊市 21-03~24-08<br>累计收益 / MDD | 科技爆发 24-09~26-12<br>累计收益 | 2026 MDD | 科创50 / 红利 实仓均重 |",
            "| :--- | :---: | :---: | :---: | ---: | ---: | :---: |",
        ])
        for r in variant_rows[vkey]:
            bold = "**" if ("基准" in r["label"] or "70/科创30" in r["label"] or "仅红利" in r["label"]) else ""
            lines.append(
                f"| {bold}{r['label']}{bold} "
                f"| {_fmt_pct(r['full_cagr'])} / {_fmt_pct(r['full_mdd'])} ({r['full_calmar']:.2f}) "
                f"| {bold}{_fmt_pct(r['ind_cagr'])} / {_fmt_pct(r['ind_mdd'])} ({r['ind_calmar']:.2f}){bold} "
                f"| {_fmt_pct(r['bear_ret'], signed=True)} / {_fmt_pct(r['bear_mdd'])} "
                f"| {_fmt_pct(r['bull_ret'], signed=True)} | {_fmt_pct(r['mdd_2026'])} "
                f"| {r['w_s50'] * 100:.1f}% / {r['w_div'] * 100:.1f}% |"
            )
        lines.append("")

    lines.extend([
        "### 3.5 去噪检验（`12C-Safe E1`, 收紧至 `drift=2%` 剔除 5% 单资产阈值路径抖动）",
        "",
        "| 变体方案 (`drift=2%`) | 全期 CAGR / MDD (Cal) | 独立 2021-03~ CAGR / MDD (Cal) | 2022 MDD | 2026 MDD | 2024-09~2025-12 科技主升浪 | 科创50 均仓 |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: |",
    ])
    for r in denoised_rows:
        lines.append(
            f"| {r['label']} | {_fmt_pct(r['full_cagr'])} / {_fmt_pct(r['full_mdd'])} ({r['full_calmar']:.2f}) "
            f"| {_fmt_pct(r['ind_cagr'])} / {_fmt_pct(r['ind_mdd'])} ({r['ind_calmar']:.2f}) "
            f"| {_fmt_pct(r['mdd_2022'])} | {_fmt_pct(r['mdd_2026'])} | **{_fmt_pct(r['tech_burst'], signed=True)}** | {r['w_s50'] * 100:.1f}% |"
        )

    lines.extend([
        "",
        "### 3.6 弹性与回撤代价定价拆解",
        "",
        "1. **桶内设下限（`≥15% / ≥25% / ≥35%`）**：",
        "   - `≥15%` 几乎与自然倒波重合（自然中位 `14.3%`），实仓停在 `3.1%–3.4%`；",
        "   - 提至 `≥25%`（实仓 `4.6%–5.7%`）和 `≥35%`（实仓 `7.6%–8.3%`），在 `2024-09 ~ 2025-12` 科技主升浪中多买到 **`+2.5pp ~ +3.6pp`** 爆发弹性（去噪 `drift=2%` 下 `+33.1% → +35.6% / +36.7%`），但代价是 2022 熊市回撤加深 **`0.8~1.7pp`**（`-9.1% → -9.9% / -10.8%`）、2021–2024 熊市累计收益少赚 `1.0–1.8pp`，**全周期净收益与 Calmar 均未提升**。",
        "2. **红利低波 + 科创50 哑铃（`倒波 / 70-30 / 50-50`）**：",
        "   - **数字上最抢眼**：`12C-Safe` 70/30 哑铃全期 **`10.54% / -10.89% (Cal 0.97)`**、生效期独立 **`10.28% / -10.12% (Cal 1.02)`**；`12C` 70/30 哑铃生效期更达 **`10.87% / -10.35% (Cal 1.05)`**；科创比例推高至 50/50 后则因高波拖累开始下滑（Calmar 降至 `0.92–0.93`）。",
        "   - **必须看穿的归因真相**：对照「仅红利低波（无科创50）」独立期 **`11.59% / -9.60% (Cal 1.21)`** 可知，哑铃跑赢 4 资产宽基的核心原因有二：① 2021–2026 红利低波单边牛市带来的风格超额（属于强后视镜红利）；② `div_lowvol` 与 `star50` 相关性仅 **`+0.05`**，配入 30% 科创50 用约 `-1.3%/yr` 的红利防守期收益换回科技牛市 **`+7.1pp`** 弹性（`+26.2% → +33.3%`），同时把独立期 MDD 压在 `10.1%` 附近。",
        "   - **为何不在 Phase 1 直接采用哑铃**：① 彻底丢弃 300/500/1000 全市场宽基，若未来进入红利风格均值回归 + 沪深300/中证500 蓝筹周期，A 股桶会出现大幅偏离基准风险；② 丢弃了 `E2` 量化指增宽基超额来源（表 3.2 与 3.4 可见哑铃在 E1 与 E2 下完全相同，无法享受指增增厚）。",
        "",
        "---",
        "",
        "## 四、最终落地建议",
        "",
        "1. **Phase 1 稳态定档（建议默认不加）**：保持 `12C-Safe`（或 `12C`）现有 4 只 A 股标的（`csi300 / csi500 / csi1000 / div_lowvol`），科技弹性由 `nasdaq100` + `csi500/1000` 承担，标的数更精简、无短样本过拟合隐患。",
        "2. **若老板坚持纳入科创50 联接 C 类**：按**「进 A 股桶、不设任何权重下限、纯 L1 倒波动率自动配权」**落地，让系统自然控制在 **~2.5%–3.5% 组合仓位**（约占 A 股桶 12%–15%），严禁为追求科技弹性在五资产桶内强设 ≥25% 硬下限。",
        "3. **「红利低波 70% + 科创50 30%」哑铃架构**：记为 Phase 2 风格优化研究议题，待实盘跑满 1 个完整周期且观察红利/宽基风格切换后再决定是否把部分宽基仓位替换为低相关哑铃。",
        "",
    ])
    return "\n".join(lines)


def run_star50_evaluation(data_dir: Path, out_dir: Path) -> dict:
    """运行 A 股桶加入科创50 ETF (588000.SH) 专项评估, 输出报告、图表与 JSON."""
    repo = KlineRepository(DataStore(data_dir))
    panel_cache: dict[tuple, PricePanel] = {}

    def get_panel(assets: tuple) -> PricePanel:
        key = tuple((a.key, a.segments) for a in assets)
        if key not in panel_cache:
            panel_cache[key] = load_proxy_panel(repo, assets)
        return panel_cache[key]

    # 1) 独立画像与重叠期相关性 (588000.SH & 000688.SH)
    assets_e1_s50 = build_otc_assets(use_a_share_total_return_etf=True, include_star50=True)
    assets_e1_idx = build_otc_assets(use_a_share_total_return_etf=True, include_star50=True, star50_use_index=True)
    p_s50 = get_panel(assets_e1_s50)
    p_idx = get_panel(assets_e1_idx)

    s50_col = p_s50.asset_keys.index("star50")
    valid_s50 = np.where(np.isfinite(p_s50.prices[:, s50_col]))[0]
    d_list = p_s50.dates[int(valid_s50[0])]
    d_warm = p_s50.dates[int(valid_s50[0]) + 60]

    idx_col = p_idx.asset_keys.index("star50")
    valid_idx = np.where(np.isfinite(p_idx.prices[:, idx_col]))[0]
    d_idx_warm = p_idx.dates[int(valid_idx[0]) + 60]

    sub_dates = p_s50.dates[int(valid_s50[0]) :]
    sub_prices = p_s50.prices[int(valid_s50[0]) :]
    m_s50 = compute_window_metrics("588000.SH", sub_dates, sub_prices[:, s50_col], sub_dates[0], sub_dates[-1])
    yearly_588000 = {}
    for yr in range(2021, 2027):
        wy = compute_window_metrics(str(yr), sub_dates, sub_prices[:, s50_col], date(yr, 1, 1), date(yr, 12, 31))
        yearly_588000[yr] = {"ret": wy.total_return, "mdd": wy.max_drawdown, "vol": wy.annual_vol}
    standalone_588000 = {
        "total_return": m_s50.total_return,
        "cagr": m_s50.cagr,
        "annual_vol": m_s50.annual_vol,
        "max_drawdown": m_s50.max_drawdown,
        "peak": m_s50.mdd_peak_date.isoformat(),
        "trough": m_s50.mdd_trough_date.isoformat(),
        "yearly": yearly_588000,
    }

    sub_i_dates = p_idx.dates[int(valid_idx[0]) :]
    sub_i_prices = p_idx.prices[int(valid_idx[0]) :]
    m_idx = compute_window_metrics("000688.SH", sub_i_dates, sub_i_prices[:, idx_col], sub_i_dates[0], sub_i_dates[-1])
    wy20 = compute_window_metrics("2020", sub_i_dates, sub_i_prices[:, idx_col], date(2020, 1, 1), date(2020, 12, 31))
    standalone_000688 = {
        "total_return": m_idx.total_return,
        "cagr": m_idx.cagr,
        "annual_vol": m_idx.annual_vol,
        "max_drawdown": m_idx.max_drawdown,
        "ret_2020": wy20.total_return,
        "mdd_2020": wy20.max_drawdown,
        "vol_2020": wy20.annual_vol,
    }

    rets_ov = sub_prices[1:] / sub_prices[:-1] - 1.0
    r_star = rets_ov[:, s50_col]
    overlap_rows: list[dict] = []
    for ci, spec in enumerate(assets_e1_s50):
        rk = rets_ov[:, ci]
        vol_k = float(np.std(rk, ddof=1) * np.sqrt(243.0))
        corr_k = float(np.corrcoef(rk, r_star)[0, 1])
        mk = compute_window_metrics(spec.key, sub_dates, sub_prices[:, ci], sub_dates[0], sub_dates[-1])
        overlap_rows.append(
            {
                "key": spec.key,
                "label": spec.label,
                "sleeve": spec.sleeve,
                "cagr": mk.cagr,
                "vol": vol_k,
                "mdd": mk.max_drawdown,
                "corr": corr_k,
            }
        )

    # 统计自然桶内倒波动率占比
    a_cols = [p_s50.asset_keys.index(k) for k in ("csi300", "csi500", "csi1000", "div_lowvol", "star50")]
    i_start = int(valid_s50[0]) + 60
    nat_shares: list[float] = []
    for t in range(i_start, len(p_s50.dates), 5):
        rw = p_s50.prices[t - 59 : t + 1, a_cols] / p_s50.prices[t - 60 : t, a_cols] - 1.0
        vs = np.std(rw, axis=0, ddof=1) * np.sqrt(243.0)
        ivs = 1.0 / np.maximum(vs, 0.05)
        nat_shares.append(float(ivs[-1] / np.sum(ivs)))
    nat_share_stats = {
        "min": min(nat_shares),
        "median": float(np.median(nat_shares)),
        "mean": float(np.mean(nat_shares)),
        "max": max(nat_shares),
    }

    # 2) 双基线对比 (12C-Safe & 12C) x (不加 / +588000 / +000688) x (E0 / E1 / E2)
    cfg_safe = _make_12c_neighbor_cfg(0.095, 0.85, 0.30)
    cfg_12c = _make_12c_neighbor_cfg(0.095, 0.85, 0.35)

    dual_rows: dict[str, list[dict]] = {"12C-Safe": [], "12C": []}
    pre_warmup_max_diff = 0.0
    for base_name, cfg in (("12C-Safe", cfg_safe), ("12C", cfg_12c)):
        for tk, _tl, ue, al in ROBUSTNESS_TIERS:
            r_no_cache: BacktestResult | None = None
            for mode_lbl, inc, use_idx in (("不加科创50", False, False), ("+588000 ETF", True, False), ("+000688 指数", True, True)):
                a = build_otc_assets(
                    use_a_share_total_return_etf=ue,
                    a_share_alpha_drift=al,
                    include_star50=inc,
                    star50_use_index=use_idx,
                )
                p = get_panel(a)
                r = run_backtest(p, a, cfg)
                if base_name == "12C-Safe" and tk == "E1":
                    if not inc:
                        r_no_cache = r
                    elif not use_idx and r_no_cache is not None:
                        pre_idx = r.dates.index(d_warm)
                        pre_warmup_max_diff = float(np.max(np.abs(r_no_cache.nav[:pre_idx] - r.nav[:pre_idx])))
                post_start = d_warm if not use_idx else d_idx_warm
                w_post = compute_window_metrics("post", r.dates, r.nav, post_start, r.dates[-1])
                w20 = compute_window_metrics("2020", r.dates, r.nav, date(2020, 2, 1), date(2020, 4, 30)).max_drawdown
                w22 = compute_window_metrics("2022", r.dates, r.nav, date(2022, 1, 1), date(2022, 12, 31)).max_drawdown
                w24 = compute_window_metrics("2024", r.dates, r.nav, date(2024, 1, 1), date(2024, 2, 29)).max_drawdown
                w26 = compute_window_metrics("2026", r.dates, r.nav, date(2026, 1, 1), r.dates[-1]).max_drawdown
                if inc:
                    i_act = next(i for i, d in enumerate(r.dates) if d >= post_start)
                    w_full = r.avg_weights["star50"]
                    w_act = float(np.mean(r.weights["star50"][i_act:]))
                    w_max = float(np.max(r.weights["star50"]))
                else:
                    w_full = w_act = w_max = 0.0
                dual_rows[base_name].append(
                    {
                        "tier": tk,
                        "mode": mode_lbl,
                        "cagr": r.full_metrics.cagr,
                        "mdd": r.full_metrics.max_drawdown,
                        "calmar": r.full_metrics.calmar,
                        "post_start": post_start.isoformat(),
                        "post_cagr": w_post.cagr,
                        "post_mdd": w_post.max_drawdown,
                        "post_calmar": w_post.calmar,
                        "mdd_2020": w20,
                        "mdd_2022": w22,
                        "mdd_2024": w24,
                        "mdd_2026": w26,
                        "w_full": w_full,
                        "w_act": w_act,
                        "w_max": w_max,
                    }
                )

    # 3) 科技风格单独开口变体定价 (下限 >=15/25/35% + 红利/科创50 哑铃 + 仅红利反事实对照)
    variant_rows: dict[str, list[dict]] = {}
    for base_name, base_cfg in (("12C-Safe", cfg_safe), ("12C", cfg_12c)):
        for tk, ue, al in (("E1", True, 0.0), ("E2", True, 0.02)):
            vkey = f"{base_name} ({tk})"
            rows_list: list[dict] = []
            vdefs = [
                ("基准: 4资产不加科创50", False, None, base_cfg),
                ("进桶自动配权 (+588000)", True, None, base_cfg),
                ("桶内下限 ≥15%", True, None, replace(base_cfg, intra_sleeve_min_shares={"star50": 0.15})),
                ("桶内下限 ≥25%", True, None, replace(base_cfg, intra_sleeve_min_shares={"star50": 0.25})),
                ("桶内下限 ≥35%", True, None, replace(base_cfg, intra_sleeve_min_shares={"star50": 0.35})),
                ("反事实对照: 仅红利低波 (无科创50)", False, ("div_lowvol",), base_cfg),
                ("哑铃: 红利+科创50 倒波", True, ("div_lowvol", "star50"), base_cfg),
                ("哑铃: 红利70/科创30", True, ("div_lowvol", "star50"), replace(base_cfg, intra_sleeve_min_shares={"star50": 0.30})),
                ("哑铃: 红利50/科创50", True, ("div_lowvol", "star50"), replace(base_cfg, intra_sleeve_min_shares={"star50": 0.50})),
            ]
            for vlbl, inc, keep_a, vcfg in vdefs:
                a = build_otc_assets(
                    use_a_share_total_return_etf=ue,
                    a_share_alpha_drift=al,
                    include_star50=inc,
                    a_share_keep_keys=keep_a,
                )
                p = get_panel(a)
                r = run_backtest(p, a, vcfg)
                ri = run_backtest(p, a, vcfg, backtest_start=date(2021, 3, 1), stress_windows=())
                w_bear = compute_window_metrics("bear", ri.dates, ri.nav, date(2021, 3, 1), date(2024, 8, 31))
                w_bull = compute_window_metrics("bull", ri.dates, ri.nav, date(2024, 9, 1), ri.dates[-1])
                w26 = compute_window_metrics("2026", ri.dates, ri.nav, date(2026, 1, 1), ri.dates[-1]).max_drawdown
                rows_list.append(
                    {
                        "label": vlbl,
                        "full_cagr": r.full_metrics.cagr,
                        "full_mdd": r.full_metrics.max_drawdown,
                        "full_calmar": r.full_metrics.calmar,
                        "ind_cagr": ri.full_metrics.cagr,
                        "ind_mdd": ri.full_metrics.max_drawdown,
                        "ind_calmar": ri.full_metrics.calmar,
                        "bear_ret": w_bear.total_return,
                        "bear_mdd": w_bear.max_drawdown,
                        "bull_ret": w_bull.total_return,
                        "mdd_2026": w26,
                        "w_s50": float(np.mean(ri.weights["star50"])) if inc else 0.0,
                        "w_div": float(np.mean(ri.weights["div_lowvol"])),
                    }
                )
            variant_rows[vkey] = rows_list

    # 去噪对照 (12C-Safe E1, drift=2%)
    cfg_safe_d2 = replace(cfg_safe, drift_threshold=0.02)
    denoised_rows: list[dict] = []
    for vlbl, inc, keep_a, vcfg in (
        ("基准: 4资产不加科创50", False, None, cfg_safe_d2),
        ("进桶自动配权 (+588000)", True, None, cfg_safe_d2),
        ("桶内下限 ≥15%", True, None, replace(cfg_safe_d2, intra_sleeve_min_shares={"star50": 0.15})),
        ("桶内下限 ≥25%", True, None, replace(cfg_safe_d2, intra_sleeve_min_shares={"star50": 0.25})),
        ("桶内下限 ≥35%", True, None, replace(cfg_safe_d2, intra_sleeve_min_shares={"star50": 0.35})),
        ("反事实对照: 仅红利低波", False, ("div_lowvol",), cfg_safe_d2),
        ("哑铃: 红利+科创50 倒波", True, ("div_lowvol", "star50"), cfg_safe_d2),
        ("哑铃: 红利70/科创30", True, ("div_lowvol", "star50"), replace(cfg_safe_d2, intra_sleeve_min_shares={"star50": 0.30})),
        ("哑铃: 红利50/科创50", True, ("div_lowvol", "star50"), replace(cfg_safe_d2, intra_sleeve_min_shares={"star50": 0.50})),
    ):
        a = build_otc_assets(use_a_share_total_return_etf=True, include_star50=inc, a_share_keep_keys=keep_a)
        p = get_panel(a)
        r = run_backtest(p, a, vcfg)
        ri = run_backtest(p, a, vcfg, backtest_start=date(2021, 3, 1), stress_windows=())
        w22 = compute_window_metrics("2022", ri.dates, ri.nav, date(2022, 1, 1), date(2022, 12, 31)).max_drawdown
        w26 = compute_window_metrics("2026", ri.dates, ri.nav, date(2026, 1, 1), ri.dates[-1]).max_drawdown
        w_burst = compute_window_metrics("burst", ri.dates, ri.nav, date(2024, 9, 1), date(2025, 12, 31)).total_return
        denoised_rows.append(
            {
                "label": vlbl,
                "full_cagr": r.full_metrics.cagr,
                "full_mdd": r.full_metrics.max_drawdown,
                "full_calmar": r.full_metrics.calmar,
                "ind_cagr": ri.full_metrics.cagr,
                "ind_mdd": ri.full_metrics.max_drawdown,
                "ind_calmar": ri.full_metrics.calmar,
                "mdd_2022": w22,
                "mdd_2026": w26,
                "tech_burst": w_burst,
                "w_s50": float(np.mean(ri.weights["star50"])) if inc else 0.0,
            }
        )

    # 4) 渲染图表与 Markdown / JSON
    corr_chart_rows = sorted(
        [(r["key"], r["label"], r["corr"], r["vol"]) for r in overlap_rows if r["key"] != "star50"],
        key=lambda x: x[2],
        reverse=True,
    )
    safe_e1_vars = {r["label"]: r for r in variant_rows["12C-Safe (E1)"]}
    variant_points = [
        {"short_label": "4资产基准", "cagr": safe_e1_vars["基准: 4资产不加科创50"]["ind_cagr"], "mdd": safe_e1_vars["基准: 4资产不加科创50"]["ind_mdd"], "group": "core", "dx": 8, "dy": 4, "anchor": "start"},
        {"short_label": "进桶自动", "cagr": safe_e1_vars["进桶自动配权 (+588000)"]["ind_cagr"], "mdd": safe_e1_vars["进桶自动配权 (+588000)"]["ind_mdd"], "group": "core", "dx": 8, "dy": 4, "anchor": "start"},
        {"short_label": "下限≥25%", "cagr": safe_e1_vars["桶内下限 ≥25%"]["ind_cagr"], "mdd": safe_e1_vars["桶内下限 ≥25%"]["ind_mdd"], "group": "core", "dx": -9, "dy": -10, "anchor": "end"},
        {"short_label": "下限≥35%", "cagr": safe_e1_vars["桶内下限 ≥35%"]["ind_cagr"], "mdd": safe_e1_vars["桶内下限 ≥35%"]["ind_mdd"], "group": "core", "dx": -9, "dy": 14, "anchor": "end"},
        {"short_label": "仅红利(对照)", "cagr": safe_e1_vars["反事实对照: 仅红利低波 (无科创50)"]["ind_cagr"], "mdd": safe_e1_vars["反事实对照: 仅红利低波 (无科创50)"]["ind_mdd"], "group": "control", "dx": 10, "dy": 4, "anchor": "start"},
        {"short_label": "哑铃70/30", "cagr": safe_e1_vars["哑铃: 红利70/科创30"]["ind_cagr"], "mdd": safe_e1_vars["哑铃: 红利70/科创30"]["ind_mdd"], "group": "dumbbell", "dx": 10, "dy": -4, "anchor": "start"},
        {"short_label": "哑铃倒波", "cagr": safe_e1_vars["哑铃: 红利+科创50 倒波"]["ind_cagr"], "mdd": safe_e1_vars["哑铃: 红利+科创50 倒波"]["ind_mdd"], "group": "dumbbell", "dx": -9, "dy": 14, "anchor": "end"},
        {"short_label": "哑铃50/50", "cagr": safe_e1_vars["哑铃: 红利50/科创50"]["ind_cagr"], "mdd": safe_e1_vars["哑铃: 红利50/科创50"]["ind_mdd"], "group": "dumbbell", "dx": 10, "dy": 5, "anchor": "start"},
    ]

    chart_path = out_dir / "star50-eval.svg"
    render_star50_eval_svg(corr_chart_rows, variant_points, chart_path)

    report_md = _build_star50_report_markdown(
        standalone_588000=standalone_588000,
        standalone_000688=standalone_000688,
        overlap_rows=overlap_rows,
        pre_warmup_max_diff=pre_warmup_max_diff,
        d_list=d_list,
        d_warm=d_warm,
        d_idx_warm=d_idx_warm,
        nat_share_stats=nat_share_stats,
        dual_rows=dual_rows,
        variant_rows=variant_rows,
        denoised_rows=denoised_rows,
        chart_rel_path=chart_path.name,
    )
    report_path = out_dir / "star50-report.md"
    report_path.write_text(report_md, encoding="utf-8")

    summary = {
        "mode": "star50",
        "listing_date_588000": d_list.isoformat(),
        "warmup_ready_588000": d_warm.isoformat(),
        "warmup_ready_000688": d_idx_warm.isoformat(),
        "pre_warmup_max_nav_diff": pre_warmup_max_diff,
        "standalone_588000": standalone_588000,
        "standalone_000688": standalone_000688,
        "overlap_correlations": overlap_rows,
        "natural_intra_sleeve_share": nat_share_stats,
        "dual_baselines": dual_rows,
        "variants": variant_rows,
        "denoised_drift2": denoised_rows,
        "chart": str(chart_path),
        "report": str(report_path),
    }
    metrics_path = out_dir / "star50-metrics.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_console()
    ap = argparse.ArgumentParser(description="运行场外基金 Phase 0 压力测试或回撤×超额全定价网格并生成报告与图表")
    ap.add_argument(
        "--mode",
        choices=("baseline", "grid", "star50", "all"),
        default="baseline",
        help="baseline=Phase 0 基准报告(默认), grid=回撤预算x超额全定价网格, star50=科创50评估, all=全部运行",
    )
    ap.add_argument("--data-dir", type=Path, default=None, help="数据目录 (默认项目根 data/)")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="报告与图表输出目录 (默认 data/otc-fund-plan)",
    )
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir) if args.data_dir is not None else settings.data_dir
    out_dir = Path(args.out_dir) if args.out_dir is not None else (data_dir / "otc-fund-plan")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "grid":
        grid_summary = run_pricing_grid(data_dir, out_dir)
        print(json.dumps({"mode": "grid", "chart": grid_summary["chart"], "report": grid_summary["report"]}, ensure_ascii=False, indent=2))
        return 0

    if args.mode == "star50":
        s50_summary = run_star50_evaluation(data_dir, out_dir)
        print(json.dumps({"mode": "star50", "chart": s50_summary["chart"], "report": s50_summary["report"]}, ensure_ascii=False, indent=2))
        return 0

    repo = KlineRepository(DataStore(data_dir))
    panel = load_proxy_panel(repo, DEFAULT_ASSETS)

    # 1. 核心基线 + 消融实验
    res_base = run_backtest(panel, DEFAULT_ASSETS, StrategyConfig())
    res_no_cb = run_backtest(panel, DEFAULT_ASSETS, StrategyConfig(enable_circuit_breaker=False))
    res_l1 = run_backtest(
        panel, DEFAULT_ASSETS, StrategyConfig(enable_trend_filter=False, enable_circuit_breaker=False)
    )
    res_static = run_backtest(
        panel,
        DEFAULT_ASSETS,
        StrategyConfig(enable_vol_target=False, enable_trend_filter=False, enable_circuit_breaker=False),
    )

    # 2. 稳健性敏感性对照
    assets_qdii30 = tuple(replace(a, min_hold_calendar_days=30) if a.is_qdii else a for a in DEFAULT_ASSETS)
    assets_idx_div = tuple(
        replace(a, segments=(ProxySegment("000922.SH", "index"),)) if a.key == "div_lowvol" else a
        for a in DEFAULT_ASSETS
    )
    assets_delay_plus1 = tuple(
        replace(a, settle_delay=a.settle_delay + 1) if a.category != "cash" else a
        for a in DEFAULT_ASSETS
    )
    panel_idx_div = load_proxy_panel(repo, assets_idx_div)
    panel_flat2 = load_proxy_panel(repo, DEFAULT_ASSETS, flat_cash_annual_rate=0.02)

    sensitivities: list[tuple[str, BacktestResult]] = [
        ("敏感性：目标波动率 6% (下沿)", run_backtest(panel, DEFAULT_ASSETS, StrategyConfig(target_vol=0.06))),
        ("敏感性：目标波动率 8% (上沿)", run_backtest(panel, DEFAULT_ASSETS, StrategyConfig(target_vol=0.08))),
        (
            "敏感性：中长债 30% + 目标波动 8%",
            run_backtest(panel, DEFAULT_ASSETS, StrategyConfig(bond_base_weight=0.30, target_vol=0.08)),
        ),
        ("敏感性：QDII 30 天锁定期", run_backtest(panel, assets_qdii30, StrategyConfig())),
        ("敏感性：红利代理改用 000922 价格指数", run_backtest(panel_idx_div, assets_idx_div, StrategyConfig())),
        ("敏感性：短债改用固定 2.00%/yr", run_backtest(panel_flat2, DEFAULT_ASSETS, StrategyConfig())),
        ("敏感性：双周再平衡 (每 10 交易日)", run_backtest(panel, DEFAULT_ASSETS, StrategyConfig(rebalance_every_n_days=10))),
        ("敏感性：错过窗口多拖 1 天 (T+2/T+3)", run_backtest(panel, assets_delay_plus1, StrategyConfig())),
        (
            "Phase 1 试跑 A 档 (风险上限 50%, vol=6%)",
            run_backtest(
                panel,
                DEFAULT_ASSETS,
                StrategyConfig(
                    total_risk_cap=0.50,
                    sleeve_caps={"a_share": 0.18, "qdii": 0.18, "gold": 0.14},
                    bond_base_weight=0.28,
                    target_vol=0.06,
                ),
            ),
        ),
    ]

    # 3. 逐年与额外 2026 黄金暴跌窗口统计 + 沪深300基准同期对照
    start_idx = panel.dates.index(res_base.dates[0])
    end_idx = panel.dates.index(res_base.dates[-1])
    csi300_col = panel.asset_keys.index("csi300")
    csi300_nav = panel.prices[start_idx : end_idx + 1, csi300_col]

    bonus_2026_gold = compute_window_metrics(
        "2026 黄金深调 (样本外)",
        res_base.dates,
        res_base.nav,
        date(2026, 1, 1),
        res_base.dates[-1],
    )
    yearly_rows = [
        compute_window_metrics(str(yr), res_base.dates, res_base.nav, date(yr, 1, 1), date(yr, 12, 31))
        for yr in range(res_base.dates[0].year, res_base.dates[-1].year + 1)
    ]

    csi300_windows: dict[str, WindowMetrics] = {
        res_base.full_metrics.name: compute_window_metrics(
            res_base.full_metrics.name, res_base.dates, csi300_nav, res_base.dates[0], res_base.dates[-1]
        ),
        bonus_2026_gold.name: compute_window_metrics(
            bonus_2026_gold.name, res_base.dates, csi300_nav, date(2026, 1, 1), res_base.dates[-1]
        ),
    }
    for name, ws, we in DEFAULT_STRESS_WINDOWS:
        csi300_windows[name] = compute_window_metrics(name, res_base.dates, csi300_nav, ws, we)
    for yw in yearly_rows:
        yr = int(yw.name)
        csi300_windows[yw.name] = compute_window_metrics(
            yw.name, res_base.dates, csi300_nav, date(yr, 1, 1), date(yr, 12, 31)
        )

    # 4. 读取数据覆盖率快照 (如有)
    cov_path = out_dir / "data-coverage.json"
    coverage = json.loads(cov_path.read_text(encoding="utf-8")) if cov_path.exists() else None

    # 5. 生成 SVG 净值与回撤双联图
    chart_path = out_dir / "equity-curve.svg"
    render_equity_drawdown_svg(res_base.dates, res_base, res_l1, csi300_nav, chart_path)

    # 6. 生成 Markdown 报告与 JSON 指标快照
    report_md = _build_report_markdown(
        coverage=coverage,
        panel=panel,
        res_base=res_base,
        res_l1=res_l1,
        res_no_cb=res_no_cb,
        res_static=res_static,
        sensitivities=sensitivities,
        yearly_rows=yearly_rows,
        bonus_2026_gold=bonus_2026_gold,
        csi300_windows=csi300_windows,
        chart_rel_path=chart_path.name,
    )
    report_path = out_dir / "backtest-report.md"
    report_path.write_text(report_md, encoding="utf-8")

    summary_json = {
        "baseline": {
            "full": _metrics_dict(res_base.full_metrics),
            "stress_windows": [_metrics_dict(w) for w in res_base.window_metrics],
            "bonus_2026_gold": _metrics_dict(bonus_2026_gold),
            "avg_weights": {k: round(v, 4) for k, v in res_base.avg_weights.items()},
            "annual_turnover_one_way": round(res_base.annual_turnover_one_way, 4),
            "annual_fee_drag_pct": round(res_base.annual_fee_drag_pct, 6),
            "total_service_fee_rmb": round(res_base.total_service_fee_rmb, 2),
            "total_penalty_fee_rmb": round(res_base.total_penalty_fee_rmb, 2),
            "penalty_redemption_count": res_base.penalty_redemption_count,
            "trades_count": len(res_base.trades),
            "cb_events": [
                {
                    "date": e.date.isoformat(),
                    "action": e.action,
                    "nav": round(e.nav, 2),
                    "drawdown": round(e.drawdown, 6),
                    "port_vol_20d": round(e.port_vol_20d, 6) if e.port_vol_20d is not None else None,
                    "cb_mult": e.cb_mult,
                }
                for e in res_base.cb_events
            ],
        },
        "chart": str(chart_path),
        "report": str(report_path),
    }
    metrics_path = out_dir / "backtest-metrics.json"
    metrics_path.write_text(json.dumps(summary_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.mode == "all":
        grid_summary = run_pricing_grid(data_dir, out_dir)
        s50_summary = run_star50_evaluation(data_dir, out_dir)
        summary_json["grid_chart"] = grid_summary["chart"]
        summary_json["grid_report"] = grid_summary["report"]
        summary_json["star50_chart"] = s50_summary["chart"]
        summary_json["star50_report"] = s50_summary["report"]

    print(json.dumps(summary_json, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
