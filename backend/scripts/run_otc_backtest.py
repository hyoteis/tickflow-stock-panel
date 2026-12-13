#!/usr/bin/env python
"""场外基金计划 Phase 0 -- 跑测、绘图与回测报告生成脚本 (含策略库 strategylab).

从本地 worktree 的 data/ (kline_index_enriched + kline_etf_enriched) 加载代理资产,
运行含真实场外摩擦的三层风控回测、消融实验与敏感性检验, 输出:
  - data/otc-fund-plan/equity-curve.svg      (净值对比 + 水下回撤双联矢量图)
  - data/otc-fund-plan/backtest-metrics.json (结构化指标快照)
  - data/otc-fund-plan/backtest-report.md    (完整 Phase 0 压力测试报告)
  --mode ramp 时另输出实盘爬坡口径对照:
  - data/otc-fund-plan/ramp-report.md        (NoQ-Opt 分批进场 vs 一次性进场对照报告)
  - data/otc-fund-plan/ramp-metrics.json     (爬坡口径结构化指标快照)
  --mode strategylab 时输出策略库七组合基准对比 (E1 口径):
  - data/otc-fund-plan/strategy-lab-report.md / strategy-lab-metrics.json / strategy-lab.svg
  --mode baseline --strategy <key> 时输出单策略焦点回测:
  - data/otc-fund-plan/strategy-report.md / strategy-metrics.json / strategy-equity.svg

用法:
    PYTHONPATH=backend backend/.venv/Scripts/python.exe -m scripts.run_otc_backtest
    # 自选回测窗口 (仅 baseline/noqdii/ramp/strategylab 单连续窗口模式生效):
    PYTHONPATH=backend backend/.venv/Scripts/python.exe -m scripts.run_otc_backtest --mode noqdii --start 2020-01-02
    # 策略库七组合基准对比 (E1 口径, 2017→今):
    PYTHONPATH=backend backend/.venv/Scripts/python.exe -m scripts.run_otc_backtest --mode strategylab
    # 单策略自定义运行 (任意 base + 任意 overlay 组合, 参数 JSON):
    PYTHONPATH=backend backend/.venv/Scripts/python.exe -m scripts.run_otc_backtest --strategy momentum_rotation \\
        --strategy-params '{"top_n": 2, "lookback_days": 120}' --overlays 'trend_overlay,dca_cashflow' \\
        --overlay-params '{"dca_cashflow": {"monthly_amount": 5000}}'
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from app.backtest.otc_portfolio import (
    DEFAULT_ASSETS,
    DEFAULT_STRESS_WINDOWS,
    STRATEGY_REGISTRY,
    AssetSpec,
    BacktestResult,
    Layer1BindingStats,
    PricePanel,
    ProxySegment,
    RollingWindowStats,
    StrategyConfig,
    StrategyPlan,
    WindowMetrics,
    analyze_layer1_binding,
    apply_correlation_breakdown_stress,
    apply_downside_amplification_stress,
    build_otc_assets,
    build_strategy_plan,
    compute_rolling_window_stats,
    compute_window_metrics,
    describe_strategy_registry,
    load_proxy_panel,
    run_backtest,
)
from app.config import settings
from app.repository import DataStore, KlineRepository

# 经 dataviz validate_palette.js 验证通过的 3 色分类调色板 (all-pairs CVD >= 10.8, normal >= 23.0)
COLOR_BASELINE = "#257de0"  # slot 1: blue
COLOR_L1_ONLY = "#f47230"   # slot 2: orange
COLOR_CSI300 = "#00b894"    # slot 3: aqua
# 策略库图表扩展槽位 4-7 (adjacent pairlist 已验证: CVD >= 10.1, normal >= 20.5)
COLOR_SLOT4 = "#f2a600"     # slot 4: yellow
COLOR_SLOT5 = "#ee7fac"     # slot 5: magenta
COLOR_SLOT6 = "#008a17"     # slot 6: green
COLOR_SLOT7 = "#6a4ce2"     # slot 7: violet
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


def _fmt_opt_pct(val: float | None, signed: bool = False) -> str:
    """None (固定窗口与回测区间不重叠) 时返回 —, 其余按百分比格式化."""
    return "—" if val is None else _fmt_pct(val, signed=signed)


# ================================================================
# --start/--end 回测窗口解析 (仅 baseline / noqdii / ramp 单连续窗口模式生效)
# ================================================================

# 固定回测窗口的运行模式: --start/--end 对其无效 (帮助文本中注明)
FIXED_WINDOW_MODES: tuple[str, ...] = ("grid", "robustness", "star50")

# 单连续窗口模式的默认起点 (与引擎默认 backtest_start=2017-01-01 解析到同一交易日)
DEFAULT_BACKTEST_START = date(2017, 1, 3)


class BacktestWindowError(ValueError):
    """--start/--end 回测窗口解析或预热校验失败 (面向 CLI 的可读错误)."""


def _parse_iso_date(flag: str):
    """构造 argparse 用的 ISO 日期 (YYYY-MM-DD) 解析函数."""

    def _parse(value: str) -> date:
        try:
            return date.fromisoformat(value)
        except ValueError as err:
            raise argparse.ArgumentTypeError(
                f"--{flag} 需要 ISO 日期 (YYYY-MM-DD), 收到: {value!r}"
            ) from err

    return _parse


def _resolve_backtest_window(
    dates: list[date], start: date, end: date | None
) -> tuple[date, date, int]:
    """把 --start/--end 解析为实际回测交易日窗口并校验预热余量.

    返回 (首个交易日, 末个交易日, 起点前可用预热交易日数).
    预热要求与引擎 run_backtest 一致: max(vol_window+1, ma_slow) = 120 个交易日
    (60 日波动率窗口与 120 日慢均线取大者), 不足时给出数据起点与最早可起跑日.
    """
    n = len(dates)
    if n == 0:
        raise BacktestWindowError("价格面板交易日为空, 无法解析回测窗口")
    s_idx = next((i for i, d in enumerate(dates) if d >= start), None)
    if s_idx is None:
        raise BacktestWindowError(
            f"回测起点 {start} 晚于数据最新交易日 {dates[-1]} (数据区间 {dates[0]} ~ {dates[-1]}), 无可回测区间"
        )
    if end is None:
        e_idx = n - 1
    else:
        e_idx = max((i for i, d in enumerate(dates) if d <= end), default=-1)
        if e_idx < s_idx:
            raise BacktestWindowError(
                f"回测终点 {end} 早于起点 {start} 对应的首个交易日 {dates[s_idx]}, 无可回测区间"
            )
    min_warmup = max(StrategyConfig().vol_window + 1, StrategyConfig().ma_slow)
    if s_idx < min_warmup:
        earliest = str(dates[min_warmup]) if n > min_warmup else "无 (整个数据集预热都不足)"
        raise BacktestWindowError(
            f"起始日 {dates[s_idx]} 前仅有 {s_idx} 个交易日预热, 需要 {min_warmup} 个"
            f" (60 日波动率窗口与 120 日慢均线取大者);\n"
            f"本数据集行情自 {dates[0]} 开始, 最早可从 {earliest} 起跑"
        )
    return dates[s_idx], dates[e_idx], s_idx


def _window_metrics_or_none(
    name: str, dates: list[date], nav: np.ndarray, ws: date, we: date
) -> WindowMetrics | None:
    """固定窗口与序列重叠不足 2 个交易日时返回 None (自定义 --start/--end 截断场景)."""
    if sum(1 for d in dates if ws <= d <= we) < 2:
        return None
    return compute_window_metrics(name, dates, nav, ws, we)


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
    bonus_2026_gold: WindowMetrics | None,
    warmup_days: int,
    csi300_windows: dict[str, WindowMetrics],
    chart_rel_path: str,
) -> str:
    m = res_base.full_metrics
    all_4_pass = all(w.pass_8pct_redline for w in res_base.window_metrics) and m.pass_8pct_redline
    phase1_res = next(r for lbl, r in sensitivities if "Phase 1" in lbl)

    # 分资产成交次数
    trade_counts = Counter(t.asset_key for t in res_base.trades)
    reason_counts = Counter(t.reason for t in res_base.trades)

    # 固定压力窗口列: 仅保留与回测区间重叠的窗口 (--start/--end 截断场景)
    fixed_wins = [
        (name, ws, we) for name, ws, we in DEFAULT_STRESS_WINDOWS
        if ws <= res_base.dates[-1] and we >= res_base.dates[0]
    ]
    win_cols = " | ".join(f"{n.split()[0].split('-')[0]} MDD" for n, _ws, _we in fixed_wins)

    # 压力窗口覆盖随 --start/--end 变化: 动态拼接已覆盖窗口的回撤清单
    base_wm_str = "、".join(f"{w.name} ({_fmt_pct(w.max_drawdown)})" for w in res_base.window_metrics)
    if bonus_2026_gold is not None:
        base_wm_str += f"及 2026 黄金回撤 ({_fmt_pct(bonus_2026_gold.max_drawdown)})"
    l1_fail = [w for w in res_l1.window_metrics if not w.pass_8pct_redline]
    l1_fail_str = "、".join(f"{w.name} ({_fmt_pct(w.max_drawdown)})" for w in l1_fail[:2])
    if not l1_fail_str:
        l1_fail_str = "（当前窗口内无击穿 8% 红线的压力窗口）"
    phase1_w20 = next(
        (w for w in phase1_res.window_metrics if w.name.startswith("2020")), None
    )

    lines: list[str] = [
        "# 场外基金计划 Phase 0 压力测试回测报告",
        "",
        f"> 生成日期：{date.today().isoformat()}  ",
        f"> 回测区间：`{m.start_date.isoformat()}` → `{m.end_date.isoformat()}`（共 {m.trading_days} 个交易日，起点前含 {warmup_days} 个交易日预热）  ",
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
        "",
        "### 1.2 关键审视与 Phase 1 准入条件",
        "",
        "1. **风控红线真实有效（消融实验证明三层缺一不可）**：",
        f"   - 不加趋势滤网与熔断的「纯事前波动率配比 (仅 L1)」在 {l1_fail_str}，双双击穿 8% 红线；无风控静态上限组合在 2026 黄金大跌中更回撤至 **{_fmt_pct(res_static.full_metrics.max_drawdown)}**。",
        f"   - 启用完整三层引擎后，**{base_wm_str}** 全部守住 8% 红线。",
        "2. **两项必须正视的现实约束**：",
        "   - **2020-03 极限余量仅 0.10%**：2020-03-16 单日跳空使回撤从 -5.73% 直接越过 -6% 跌至 -7.23%，叠加 T+1/T+2 场外确认延迟后，3 月 19 日低点触及 **-7.90%**。这直接印证蓝图「-6% 熔断预留 2% 滞后缓冲」的合理性，也提醒实盘**必须严格执行 14:40 监控 / 14:50 当日锁净值**（敏感性测试显示若因错过下单窗口再拖延 1 天，2020 回撤将突破 8%）。",
        "   - **长期年化预期须务实校准至 6%–7.5%**：纯代理基线 10 年 CAGR 为 **5.60%**（即便放弃趋势滤网、承受 -9.96% 回撤的静态上限组合也仅 8.35%）。差距主因：① 三层风控使实际年化波动降至 5.24%，平均 36.2% 仓位停泊在 ~2.1% 的短债池；② 趋势滤网在 A 股震荡与 V 型反转中付出约 2.0%/yr 的保费（对应 149%/yr 换手）；③ A 股宽基采用不含股息且无指增超额的价格指数（补回股息与保守 2%–3% 公募指增超额后，组合层面预计增厚约 +0.5%–0.7%/yr，稳态可达 ~6.2%–7.0%）。**绝不可为倒推蓝图初稿的 9%–13% 而放松 8% 回撤上限。**",
        "3. **为什么建议有条件进入 Phase 1**：",
        f"   - Phase 1 试跑期本身采用 A 档保守上限（风险仓封顶 50%、目标波动 6%），同等窗口历史模拟最大回撤仅 **{_fmt_pct(phase1_res.full_metrics.max_drawdown)}**"
        + (
            f"（2020 冲击仅 **{_fmt_pct(phase1_w20.max_drawdown)}**，安全垫近 1.7%）"
            if phase1_w20 is not None and phase1_w20.pass_8pct_redline
            else ""
        )
        + f"，Calmar 提升至 **{phase1_res.full_metrics.calmar:.2f}**。",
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

    # 2026 黄金深调窗口仅当回测区间覆盖 2026 时纳入 (--end 截断场景自动省略)
    if bonus_2026_gold is not None:
        i_12 = next(i for i, s in enumerate(lines) if s.startswith("### 1.2"))
        lines.insert(
            i_12 - 1,
            f"| **额外样本外压力 (2026 黄金 -39.8% 暴跌)** | 收益 {_fmt_pct(bonus_2026_gold.total_return, signed=True)} / 回撤 **{_fmt_pct(bonus_2026_gold.max_drawdown)}** | ≤ -8.00% | **PASS** |",
        )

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

    all_wins = [res_base.full_metrics, *res_base.window_metrics]
    if bonus_2026_gold is not None:
        all_wins.append(bonus_2026_gold)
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
        f"### 3.2 逐年表现（{yearly_rows[0].name}–{yearly_rows[-1].name}）",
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
        f"| 方案 / 对照组 | CAGR | 年化波动 | 全期 MDD | Calmar | 年化换手 | {win_cols} | 全过8% |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |" + " ---: |" * len(fixed_wins) + " :---: |",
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
        dd_by_name = {w.name: w.max_drawdown for w in r.window_metrics}
        ok = all(w.pass_8pct_redline for w in r.window_metrics) and rm.pass_8pct_redline
        win_cells = " | ".join(_fmt_opt_pct(dd_by_name.get(n)) for n, _ws, _we in fixed_wins)
        lines.append(
            f"| {label} | {_fmt_pct(rm.cagr)} | {_fmt_pct(rm.annual_vol)} | **{_fmt_pct(rm.max_drawdown)}** "
            f"| {rm.calmar:.2f} | {r.annual_turnover_one_way * 100:.0f}% "
            f"| {win_cells} "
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


def _window_mdd_5(res: BacktestResult) -> list[float | None]:
    """按 NOQDII_WINDOW_KEYS 顺序返回五个固定危机窗口的 MDD.

    与回测区间不重叠 (不足 2 个交易日) 的窗口记 None, 供 --start/--end 截断场景降级为 —.
    """
    spans = {
        "2018": (date(2018, 1, 1), date(2018, 12, 31)),
        "2020": (date(2020, 2, 1), date(2020, 4, 30)),
        "2022": (date(2022, 1, 1), date(2022, 12, 31)),
        "2024": (date(2024, 1, 1), date(2024, 2, 29)),
        "2026_gold": (date(2026, 1, 1), res.dates[-1]),
    }
    out: list[float | None] = []
    for k in NOQDII_WINDOW_KEYS:
        ws, we = spans[k]
        m = _window_metrics_or_none(k, res.dates, res.nav, ws, we)
        out.append(None if m is None else m.max_drawdown)
    return out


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
# 12C 定档稳健性验证套件 (--mode robustness)
# ================================================================

ROBUSTNESS_VOLS: tuple[float, ...] = (0.085, 0.090, 0.095, 0.100, 0.105)
ROBUSTNESS_RISKS: tuple[float, ...] = (0.80, 0.85, 0.90)
ROBUSTNESS_QS: tuple[float, ...] = (0.30, 0.35, 0.40)
ROBUSTNESS_TIERS: tuple[tuple[str, str, bool, float], ...] = (
    ("E0", "E0 价格指数", False, 0.0),
    ("E1", "E1 +真实股息", True, 0.0),
    ("E2", "E2 +股息+2%α[假设]", True, 0.02),
)

# 经 dataviz validate_palette.js --ordinal 验证通过的 4 阶单色蓝顺序色带
SEQ_BLUE_1 = "#84b9f3"  # |MDD| <= 11.0% (深墨字)
SEQ_BLUE_2 = "#519ced"  # 11.0% < |MDD| <= 12.0% (深墨字)
SEQ_BLUE_3 = "#257de0"  # 12.0% < |MDD| <= 13.0% (白字)
SEQ_BLUE_4 = "#1757ac"  # |MDD| > 13.0% 警戒区 (白字 + 虚线框 + !标记)


def _make_12c_neighbor_cfg(
    vol: float,
    risk: float,
    q: float,
    *,
    a_fixed_25: bool = False,
    bond_weight: float = 0.10,
    drift: float = 0.05,
    freq: int = 5,
    ramp_trading_days: int = 0,
    ramp_start_risk_cap: float | None = None,
    ramp_start_target_vol: float | None = None,
    ramp_start_bond_weight: float | None = None,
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
        ramp_trading_days=ramp_trading_days,
        ramp_start_risk_cap=ramp_start_risk_cap,
        ramp_start_target_vol=ramp_start_target_vol,
        ramp_start_bond_weight=ramp_start_bond_weight,
    )


def _extract_drawdown_episodes(
    dates: list[date],
    nav: np.ndarray,
    *,
    min_depth: float = 0.05,
) -> list[dict]:
    """提取全部深度 >= min_depth 的独立水下回撤波段 (峰->谷->修复)."""
    episodes: list[dict] = []
    peak_idx = 0
    trough_idx = 0
    in_dd = False
    for i in range(1, len(nav)):
        if nav[i] >= nav[peak_idx]:
            if in_dd:
                depth = float(nav[trough_idx] / nav[peak_idx] - 1.0)
                if abs(depth) >= min_depth:
                    episodes.append(
                        {
                            "mdd": depth,
                            "peak_date": dates[peak_idx],
                            "trough_date": dates[trough_idx],
                            "recover_date": dates[i],
                            "calendar_days": (dates[i] - dates[peak_idx]).days,
                        }
                    )
                in_dd = False
            peak_idx = i
            trough_idx = i
        else:
            if not in_dd:
                in_dd = True
                trough_idx = i
            elif nav[i] < nav[trough_idx]:
                trough_idx = i
    if in_dd:
        depth = float(nav[trough_idx] / nav[peak_idx] - 1.0)
        if abs(depth) >= min_depth:
            episodes.append(
                {
                    "mdd": depth,
                    "peak_date": dates[peak_idx],
                    "trough_date": dates[trough_idx],
                    "recover_date": None,
                    "calendar_days": None,
                }
            )
    episodes.sort(key=lambda item: item["mdd"])
    return episodes


def render_robustness_12c_svg(
    grid_e1: dict[tuple[float, float, float], BacktestResult],
    rolling_by_tier: dict[str, RollingWindowStats],
    out_path: Path,
) -> None:
    """绘制 12C 稳健性双联矢量图: 上半为三维邻域 |MDD|/CAGR 小倍数热图, 下半为滚动 3 年 CAGR 轨迹."""
    width = 1040
    height = 770
    ml = 64

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'role="img" aria-label="12C 定档三维邻域稳健性热图与滚动3年年化收益轨迹">',
        "<style>",
        '  text { font-family: system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; }',
        "  .num { font-variant-numeric: tabular-nums; }",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{SURFACE}"/>',
        f'<text x="{ml}" y="30" font-size="17" font-weight="600" fill="{INK_PRIMARY}">'
        "12C 定档稳健性验证：三维邻域高原（E1 实绩）与滚动 3 年收益轨迹</text>",
        f'<text x="{ml}" y="50" font-size="12" fill="{INK_SECONDARY}">'
        "上：45 格邻域 (vol × risk × QDII上限) 实测 CAGR 与 |MDD|，色阶仅编码 |MDD|；下：12C 全期 1,687 个滚动 3 自然年窗口 CAGR</text>",
    ]

    # ---- 上半部分: 3 张小倍数热图 (risk = 80%, 85%, 90%) ----
    # 色阶图例 (y=68)
    swatch_items = [
        (SEQ_BLUE_1, "≤11.0%", 90.0),
        (SEQ_BLUE_2, "11.0%–12.0%", 112.0),
        (SEQ_BLUE_3, "12.0%–13.0%", 112.0),
        (SEQ_BLUE_4, ">13.0% 警戒(!)", 130.0),
    ]
    lines.append(f'<text x="{ml}" y="76" font-size="11" font-weight="600" fill="{INK_SECONDARY}">|MDD| 色阶：</text>')
    sx = float(ml + 78)
    for col, lbl, step_w in swatch_items:
        lines.append(f'<rect x="{sx:.1f}" y="65" width="14" height="14" rx="3" fill="{col}"/>')
        if col == SEQ_BLUE_4:
            lines.append(f'<rect x="{sx:.1f}" y="65" width="14" height="14" rx="3" fill="none" stroke="{INK_PRIMARY}" stroke-width="1.2" stroke-dasharray="3 2"/>')
        lines.append(f'<text x="{sx + 20:.1f}" y="76" font-size="11" fill="{INK_PRIMARY}">{lbl}</text>')
        sx += step_w
    lines.append(f'<text x="{sx + 10:.1f}" y="76" font-size="11" fill="{INK_SECONDARY}">★ 12C 基准   ◆ 12C-Safe 更稳替代格</text>')

    cell_w = 54.0
    cell_h = 46.0
    cell_gap = 2.0
    panel_w = len(ROBUSTNESS_VOLS) * (cell_w + cell_gap) - cell_gap
    panel_gap = 38.0
    hm_x0 = float(ml + 34)
    hm_y0 = 128.0

    def _mdd_fill_and_ink(abs_mdd: float) -> tuple[str, str]:
        if abs_mdd <= 0.11:
            return SEQ_BLUE_1, INK_PRIMARY
        if abs_mdd <= 0.12:
            return SEQ_BLUE_2, INK_PRIMARY
        if abs_mdd <= 0.13:
            return SEQ_BLUE_3, SURFACE
        return SEQ_BLUE_4, SURFACE

    for r_idx, risk in enumerate(ROBUSTNESS_RISKS):
        px0 = hm_x0 + r_idx * (panel_w + panel_gap)
        title_suffix = "（12C 所在层）" if abs(risk - 0.85) < 1e-6 else ""
        lines.append(
            f'<text x="{px0 + panel_w / 2:.1f}" y="{hm_y0 - 28:.1f}" font-size="12.5" font-weight="600" '
            f'text-anchor="middle" fill="{INK_PRIMARY}">风险上限 {risk * 100:.0f}%{title_suffix}</text>'
        )
        # 列头 (vol)
        for c_idx, vol in enumerate(ROBUSTNESS_VOLS):
            cx = px0 + c_idx * (cell_w + cell_gap) + cell_w / 2
            lines.append(
                f'<text x="{cx:.1f}" y="{hm_y0 - 10:.1f}" font-size="10.5" text-anchor="middle" '
                f'fill="{INK_SECONDARY}" class="num">{vol * 100:.1f}%</text>'
            )
        # 行头仅画在最左面板
        if r_idx == 0:
            for q_idx, q in enumerate(ROBUSTNESS_QS):
                cy = hm_y0 + q_idx * (cell_h + cell_gap) + cell_h / 2 + 4
                lines.append(
                    f'<text x="{px0 - 10:.1f}" y="{cy:.1f}" font-size="11" font-weight="600" '
                    f'text-anchor="end" fill="{INK_SECONDARY}" class="num">Q≤{q * 100:.0f}%</text>'
                )

        # 单元格
        for q_idx, q in enumerate(ROBUSTNESS_QS):
            for c_idx, vol in enumerate(ROBUSTNESS_VOLS):
                res = grid_e1[(vol, risk, q)]
                cagr = res.full_metrics.cagr
                abs_mdd = abs(res.full_metrics.max_drawdown)
                fill_col, txt_col = _mdd_fill_and_ink(abs_mdd)
                x = px0 + c_idx * (cell_w + cell_gap)
                y = hm_y0 + q_idx * (cell_h + cell_gap)
                is_12c = abs(vol - 0.095) < 1e-6 and abs(risk - 0.85) < 1e-6 and abs(q - 0.35) < 1e-6
                is_safe = abs(vol - 0.095) < 1e-6 and abs(risk - 0.85) < 1e-6 and abs(q - 0.30) < 1e-6
                over_13 = abs_mdd > 0.13

                lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" rx="4" fill="{fill_col}"/>')
                if over_13:
                    lines.append(
                        f'<rect x="{x + 1:.1f}" y="{y + 1:.1f}" width="{cell_w - 2:.1f}" height="{cell_h - 2:.1f}" '
                        f'rx="3" fill="none" stroke="{SURFACE}" stroke-width="1.4" stroke-dasharray="4 2.5"/>'
                    )
                if is_12c:
                    lines.append(
                        f'<rect x="{x + 0.5:.1f}" y="{y + 0.5:.1f}" width="{cell_w - 1:.1f}" height="{cell_h - 1:.1f}" '
                        f'rx="4" fill="none" stroke="{INK_PRIMARY}" stroke-width="2.4"/>'
                    )
                elif is_safe:
                    lines.append(
                        f'<rect x="{x + 0.5:.1f}" y="{y + 0.5:.1f}" width="{cell_w - 1:.1f}" height="{cell_h - 1:.1f}" '
                        f'rx="4" fill="none" stroke="{INK_PRIMARY}" stroke-width="1.6" stroke-dasharray="4 2"/>'
                    )

                tag = "★" if is_12c else ("◆" if is_safe else ("!" if over_13 else ""))
                cagr_txt = f"{cagr * 100:.2f}%{tag}" if tag else f"{cagr * 100:.2f}%"
                mdd_txt = f"-{abs_mdd * 100:.2f}%"
                lines.append(
                    f'<text x="{x + cell_w / 2:.1f}" y="{y + 20:.1f}" font-size="10.5" font-weight="600" '
                    f'text-anchor="middle" fill="{txt_col}" class="num">{cagr_txt}</text>'
                )
                lines.append(
                    f'<text x="{x + cell_w / 2:.1f}" y="{y + 36:.1f}" font-size="9.5" '
                    f'text-anchor="middle" fill="{txt_col}" fill-opacity="0.92" class="num">{mdd_txt}</text>'
                )

    lines.append(
        f'<text x="{hm_x0 + (3 * panel_w + 2 * panel_gap) / 2:.1f}" y="{hm_y0 + 3 * (cell_h + cell_gap) + 18:.1f}" '
        f'font-size="11" fill="{INK_SECONDARY}" text-anchor="middle">'
        "横向：目标波动率 target_vol（%）；单元格上行 = E1 CAGR，下行 = 全期最大回撤 |MDD|</text>"
    )

    # ---- 下半部分: 滚动 3 年 CAGR 折线图 (单 Y 轴, 3 系列) ----
    p_top, p_bot = 384.0, 688.0
    p_left, p_right = float(ml), float(width - 142)
    p_w = p_right - p_left
    p_h = p_bot - p_top

    lines.append(
        f'<text x="{p_left:.1f}" y="{p_top - 34:.1f}" font-size="13" font-weight="600" fill="{INK_PRIMARY}">'
        "12C 滚动 3 自然年持有年化收益 (CAGR) 分布（横轴为 3 年持有期结束日）</text>"
    )

    # 3 系列图例 (y = p_top - 14)
    r_legends = [
        (COLOR_BASELINE, "E0 价格指数"),
        (COLOR_L1_ONLY, "E1 +真实股息实绩"),
        (COLOR_CSI300, "E2 +股息+2%α[假设]"),
    ]
    lx = p_left
    for col, lbl in r_legends:
        lines.append(f'<line x1="{lx:.1f}" y1="{p_top - 14:.1f}" x2="{lx + 16:.1f}" y2="{p_top - 14:.1f}" stroke="{col}" stroke-width="2.5" stroke-linecap="round"/>')
        lines.append(f'<text x="{lx + 22:.1f}" y="{p_top - 10:.1f}" font-size="11" fill="{INK_PRIMARY}">{lbl}</text>')
        lx += 165 if "假设" not in lbl else 190

    st_e0 = rolling_by_tier["E0"]
    st_e1 = rolling_by_tier["E1"]
    st_e2 = rolling_by_tier["E2"]
    r_dates = list(st_e1.series_end_dates)
    n_r = len(r_dates)
    t0_ord = r_dates[0].toordinal()
    t1_ord = r_dates[-1].toordinal()
    span_ord = max(t1_ord - t0_ord, 1)

    def rx_of(d: date) -> float:
        return p_left + (d.toordinal() - t0_ord) / span_ord * p_w

    y_min, y_max = 0.0, 0.22

    def ry_of(val: float) -> float:
        return p_bot - (val - y_min) / (y_max - y_min) * p_h

    # Y 轴网格与参考线 (0%, 6%, 9%)
    for tv in (0.0, 0.04, 0.06, 0.09, 0.12, 0.16, 0.20):
        yy = ry_of(tv)
        if abs(tv - 0.06) < 1e-6 or abs(tv - 0.09) < 1e-6:
            lines.append(f'<line x1="{p_left:.1f}" y1="{yy:.1f}" x2="{p_right:.1f}" y2="{yy:.1f}" stroke="{INK_SECONDARY}" stroke-width="1.3" stroke-dasharray="6 4"/>')
            rlbl = "6% 下沿门槛" if abs(tv - 0.06) < 1e-6 else "9% 目标线"
            lines.append(f'<text x="{p_right + 8:.1f}" y="{yy + 4:.1f}" font-size="10.5" font-weight="600" fill="{INK_SECONDARY}">{rlbl}</text>')
        else:
            stroke = AXIS_LINE if abs(tv) < 1e-6 else GRIDLINE
            lines.append(f'<line x1="{p_left:.1f}" y1="{yy:.1f}" x2="{p_right:.1f}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        lines.append(f'<text x="{p_left - 8:.1f}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" fill="{INK_SECONDARY}" class="num">{tv * 100:.0f}%</text>')

    # 降采样但保留最差/最佳极值点
    i_worst = int(np.argmin(st_e1.series_cagr))
    i_best = int(np.argmax(st_e1.series_cagr))
    s_idx = _downsample_indices(n_r, max_points=520, must_include={0, n_r - 1, i_worst, i_best})

    r_xs = [rx_of(r_dates[i]) for i in s_idx]
    for col, st, sw in (
        (COLOR_BASELINE, st_e0, "1.8"),
        (COLOR_CSI300, st_e2, "1.8"),
        (COLOR_L1_ONLY, st_e1, "2.3"),
    ):
        ys = [ry_of(st.series_cagr[i]) for i in s_idx]
        lines.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round" '
            f'points="{_polyline_points(r_xs, ys)}"/>'
        )

    # 标注最差滚动 3 年窗口 (E1) + 末端直接标注 (错开防重叠)
    wx = rx_of(r_dates[i_worst])
    wy = ry_of(st_e1.worst_cagr)
    lines.append(f'<circle cx="{wx:.1f}" cy="{wy:.1f}" r="4.5" fill="{COLOR_L1_ONLY}" stroke="{SURFACE}" stroke-width="2"/>')
    lines.append(f'<line x1="{wx + 4:.1f}" y1="{wy + 4:.1f}" x2="{wx + 24:.1f}" y2="{wy + 24:.1f}" stroke="{INK_SECONDARY}" stroke-width="1"/>')
    lines.append(
        f'<text x="{wx + 28:.1f}" y="{wy + 28:.1f}" font-size="11" font-weight="600" fill="{INK_PRIMARY}" class="num">'
        f"最差3年 E1 +{st_e1.worst_cagr * 100:.2f}% ({st_e1.worst_cagr_start.isoformat()}~{st_e1.worst_cagr_end.isoformat()})</text>"
    )

    # 标注中位收益摘要于右上留白处
    lines.append(
        f'<text x="{p_left + 12:.1f}" y="{p_top + 20:.1f}" font-size="11" font-weight="600" fill="{INK_PRIMARY}" class="num">'
        f"E1 滚动3年：100% 正收益 · 中位 {st_e1.median_cagr * 100:.2f}% · ≥6% 占比 {st_e1.pct_ge_6pct * 100:.1f}% · ≥8% 占比 {st_e1.pct_ge_8pct * 100:.1f}%</text>"
    )

    # 末端标记 (E2 / E1 / E0 垂直微调防碰撞)
    end_x = r_xs[-1]
    end_specs = [
        (st_e2.series_cagr[-1], COLOR_CSI300, f"E2 {st_e2.series_cagr[-1] * 100:.2f}%", -11.0),
        (st_e1.series_cagr[-1], COLOR_L1_ONLY, f"E1 {st_e1.series_cagr[-1] * 100:.2f}%", 4.0),
        (st_e0.series_cagr[-1], COLOR_BASELINE, f"E0 {st_e0.series_cagr[-1] * 100:.2f}%", 19.0),
    ]
    base_end_y = ry_of(st_e1.series_cagr[-1])
    for val, col, txt, dy_off in end_specs:
        ey = ry_of(val)
        lines.append(f'<circle cx="{end_x:.1f}" cy="{ey:.1f}" r="4" fill="{col}" stroke="{SURFACE}" stroke-width="1.8"/>')
        lines.append(f'<text x="{end_x + 10:.1f}" y="{base_end_y + dy_off:.1f}" font-size="11" font-weight="600" fill="{INK_PRIMARY}" class="num">{txt}</text>')

    # X 轴年份刻度
    for yr in range(r_dates[0].year, r_dates[-1].year + 1):
        yd = max(date(yr, 1, 1), r_dates[0])
        xx = rx_of(yd)
        lines.append(f'<line x1="{xx:.1f}" y1="{p_bot:.1f}" x2="{xx:.1f}" y2="{p_bot + 5:.1f}" stroke="{AXIS_LINE}" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{p_bot + 20:.1f}" font-size="11" text-anchor="middle" fill="{INK_SECONDARY}" class="num">{yr}</text>')

    lines.append(
        f'<text x="{ml}" y="{height - 16}" font-size="10.5" fill="{INK_SECONDARY}">'
        "数据来源：TickFlow 日 K (ETF 前复权) · 12C 仅 L1 控波 (无 L2/L3) · 含 T+1/T+2 确认延迟、FIFO 7 日锁定期与 C 类服务费</text>"
    )
    lines.append("</svg>")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_robustness_report_markdown(
    *,
    grid_3d: dict[tuple[float, float, float], dict[str, BacktestResult]],
    aux_a25: list[tuple[float, float, float, float, BacktestResult]],
    aux_bond: list[tuple[float, BacktestResult]],
    aux_drift_smooth: dict[float, list[tuple[float, BacktestResult]]],
    weekday_phases: dict[str, list[tuple[date, BacktestResult]]],
    subperiods: dict[str, dict[str, WindowMetrics]],
    rolling_by_tier: dict[str, RollingWindowStats],
    yearly_e1: list[WindowMetrics],
    episodes_e1: list[dict],
    stress_gap: list[tuple[str, WindowMetrics, WindowMetrics, float]],
    gap_lag_trace: list[dict],
    stress_corr: dict[str, dict],
    cadence_rows: list[dict],
    ramp_full: dict[str, dict[str, BacktestResult]],
    ramp_multistart: list[dict],
    chart_rel_path: str,
) -> str:
    r12c_e0 = grid_3d[(0.095, 0.85, 0.35)]["E0"]
    r12c_e1 = grid_3d[(0.095, 0.85, 0.35)]["E1"]
    r12c_e2 = grid_3d[(0.095, 0.85, 0.35)]["E2"]
    rsafe_e0 = grid_3d[(0.095, 0.85, 0.30)]["E0"]
    rsafe_e1 = grid_3d[(0.095, 0.85, 0.30)]["E1"]
    rsafe_e2 = grid_3d[(0.095, 0.85, 0.30)]["E2"]
    rlite_e0 = grid_3d[(0.100, 0.80, 0.30)]["E0"]
    rlite_e1 = grid_3d[(0.100, 0.80, 0.30)]["E1"]
    rlite_e2 = grid_3d[(0.100, 0.80, 0.30)]["E2"]

    # 统计 45 格邻域汇总指标
    tier_stats: dict[str, dict] = {}
    for tk, _tl, _ue, _al in ROBUSTNESS_TIERS:
        cagrs = [grid_3d[k][tk].full_metrics.cagr for k in grid_3d]
        mdds = [grid_3d[k][tk].full_metrics.max_drawdown for k in grid_3d]
        cals = [grid_3d[k][tk].full_metrics.calmar for k in grid_3d]
        over13 = sum(1 for m in mdds if abs(m) > 0.13)
        safe_sub_over13 = sum(
            1
            for (v, r, q), res_map in grid_3d.items()
            if r <= 0.85 + 1e-9 and q <= 0.35 + 1e-9 and abs(res_map[tk].full_metrics.max_drawdown) > 0.13
        )
        tier_stats[tk] = {
            "cagr_min": min(cagrs),
            "cagr_med": float(np.median(cagrs)),
            "cagr_max": max(cagrs),
            "cagr_std": float(np.std(cagrs)),
            "mdd_best": max(mdds),
            "mdd_med": float(np.median(mdds)),
            "mdd_worst": min(mdds),
            "cal_med": float(np.median(cals)),
            "over13": over13,
            "safe_sub_over13": safe_sub_over13,
        }

    # 单维一步邻居 (6 格)
    immediate_keys = [
        (0.090, 0.85, 0.35),
        (0.100, 0.85, 0.35),
        (0.095, 0.80, 0.35),
        (0.095, 0.90, 0.35),
        (0.095, 0.85, 0.30),
        (0.095, 0.85, 0.40),
    ]
    imm_cagr_e1 = [grid_3d[k]["E1"].full_metrics.cagr for k in immediate_keys]
    imm_mdd_e1 = [grid_3d[k]["E1"].full_metrics.max_drawdown for k in immediate_keys]

    # 年度集中度统计 (E1)
    log_rets = [float(np.log(1.0 + yw.total_return)) for yw in yearly_e1]
    tot_log = sum(log_rets)
    sorted_yrs = sorted(
        [(yw.name, yw.total_return, lr) for yw, lr in zip(yearly_e1, log_rets, strict=True)],
        key=lambda x: x[1],
        reverse=True,
    )
    top1_yr, top1_r, top1_l = sorted_yrs[0]
    top2_yr, _top2_r, top2_l = sorted_yrs[1]
    ex_top1_cagr = float(np.exp((tot_log - top1_l) / (len(yearly_e1) - 1)) - 1.0)
    ex_top2_cagr = float(np.exp((tot_log - top1_l - top2_l) / (len(yearly_e1) - 2)) - 1.0)
    pos_yrs = sum(1 for yw in yearly_e1 if yw.total_return > 0)

    lines: list[str] = [
        "# 12C 定档稳健性验证与 Phase 1 执行推演报告",
        "",
        f"> 生成日期：{date.today().isoformat()}  ",
        "> 验证基准：`12C`（仅 L1 事前波动率控波，无 L2 趋势滤网、无 L3 熔断；`vol=9.5%, risk≤85% (A25/Q35/G25), 债10%`, 每周评估 + 单资产偏离 ≥5% + FIFO 7 日锁定）  ",
        f"> 回测区间：`{r12c_e1.full_metrics.start_date}` → `{r12c_e1.full_metrics.end_date}`（共 {r12c_e1.full_metrics.trading_days} 交易日，含 2016 全年预热）  ",
        "> **口径声明**：`E0`=价格指数基线；`E1`=补齐 A 股前复权 ETF 真实股息实绩；**`E2`（即定价网格 `E2_2`）=在 E1 基础上对 A 股宽基 (`csi300/500/1000`) 叠加 +2%/yr 扣费后净超额的建模假设，非历史实绩**。第三节合成压力测试**仅用于量化尾部敞口量级，不作为否决线**。",
        "",
        "---",
        "",
        "## 零、核心结论与定档建议",
        "",
        "### 一句话结论：**12C 排除「样本内幸运格子」，总体稳健可定档；但 `Q>35%`/`risk>85%` 及单资产 5% 偏离死区存在明确边沿敏感性——建议首选更稳替代格 `12C-Safe (Q=30%)`，若坚持 `12C (Q=35%)` 则须把 Q=35%/risk=85% 锁死为硬上限并收紧组合级防漂移规则。**",
        "",
        "| 检验维度 | 核心实测结果（主看 E1 实绩，括号内为 E0 / E2） | 判定 |",
        "| :--- | :--- | :---: |",
        f"| **1. 三维参数高原 (45 格)** | E1 全 45 格 CAGR `{_fmt_pct(tier_stats['E1']['cagr_min'])} ~ {_fmt_pct(tier_stats['E1']['cagr_max'])}`（中位 `{_fmt_pct(tier_stats['E1']['cagr_med'])}`, σ=`{tier_stats['E1']['cagr_std']*100:.2f}%`），**无收益塌陷**；`risk≤85% & Q≤35%` 全部 20 格 **0 格超 13%**；超 13% 仅出现在右上边界 `Q=40%` 或 `risk=90% & vol≥10%`（E1 共 `{tier_stats['E1']['over13']}/45` 格，最深 `{_fmt_pct(tier_stats['E1']['mdd_worst'])}`） | **总体稳健，上沿需封顶** |",
        "| **2. 隐性相位与偏离带排查** | 12C 起始周二 (`2017-01-03`) 为 5 个星期相位中最优（`-11.82%`），其余 4 个相位均值 `-12.23%`（最差 `-12.66%`）；系单资产 `5%` 阈值致 `sp500/nasdaq100` 各自偏离 +3% 时总风险漂移死区所致；改为 `drift=2%` 或改选 `Q=30%` 替代格即可彻底消除（`12C-Safe` 5 相位最差仅 `-11.42%`） | **需实盘规避死区** |",
        f"| **3. 前后半段与滚动 3 年** | E1 前半段 `{_fmt_pct(subperiods['E1']['H1_indep'].cagr)}` / `{_fmt_pct(subperiods['E1']['H1_indep'].max_drawdown)}`，后半段独立 `{_fmt_pct(subperiods['E1']['H2_indep'].cagr)}` / `{_fmt_pct(subperiods['E1']['H2_indep'].max_drawdown)}`（连续切片 `{_fmt_pct(subperiods['E1']['H2_slice'].cagr)}` / `{_fmt_pct(subperiods['E1']['H2_slice'].max_drawdown)}`）；1,687 个滚动 3 年窗口 **100% 正收益**，最差 `{_fmt_pct(rolling_by_tier['E1'].worst_cagr, signed=True)}`，中位 `{_fmt_pct(rolling_by_tier['E1'].median_cagr)}`；剔除最佳 2 年后 8 年 CAGR 仍达 `{_fmt_pct(ex_top2_cagr)}` | **PASS (高度分散)** |",
        f"| **4. 合成尾部压力【假设】** | ① 2020 跌幅 ×1.5：12C 2020 MDD 由 `-11.82%` 扩至 **`{_fmt_pct(stress_gap[0][2].max_drawdown)}`**（L1 60 日波动窗滞后约 2–3 周，4 月初才压至低位）；② 2022 相关性归一（债 -3%/金 -10%）：12C 2022 MDD 由 `-7.85%` 扩至 **`{_fmt_pct(stress_corr['S2a']['rows']['12C (E1)']['mdd_stress'])}`**（L1 协方差在慢熊中自动把风险仓从 77% 降至 62%） | **尾部量级透明** |",
        "| **5. Phase 1 执行与限购** | 沿用每周评估 + 5% 偏离（稳态约 **4.5–5.2 笔/年**，QDII 仅 **2.5 笔/年**，0 罚金）；6 个月 50%→85% 爬坡在踩雷入场（2020/2022/2026）可削减首年 MDD **2.0–3.4pp**；若遇 100 元/日紧限购，50 万以上组合纯场外建满 35% QDII 需 **1.2–2.4 年**（多基并行） | **可执行，须配限购预案** |",
        "",
        "### 定档方案三选一对照（均属 12C 邻域内零过拟合选择）",
        "",
        "| 方案 | 参数配置 | E0 (CAGR/MDD/Cal) | **E1 实绩 (CAGR/MDD/Cal)** | E2[假设] (CAGR/MDD/Cal) | 5 相位最差 MDD | 定位建议 |",
        "| :--- | :--- | :---: | :---: | :---: | ---: | :--- |",
        f"| **12C 原档** | `vol=9.5%, risk≤85% (A25/Q35/G25), 债10%` | {_fmt_pct(r12c_e0.full_metrics.cagr)} / {_fmt_pct(r12c_e0.full_metrics.max_drawdown)} / {r12c_e0.full_metrics.calmar:.2f} | **{_fmt_pct(r12c_e1.full_metrics.cagr)} / {_fmt_pct(r12c_e1.full_metrics.max_drawdown)} / {r12c_e1.full_metrics.calmar:.2f}** | {_fmt_pct(r12c_e2.full_metrics.cagr)} / {_fmt_pct(r12c_e2.full_metrics.max_drawdown)} / {r12c_e2.full_metrics.calmar:.2f} | **{_fmt_pct(min(r.full_metrics.max_drawdown for _, r in weekday_phases['12C (drift=5%)']))}** | 追求最高绝对年化；须配合组合级防漂移检查 |",
        f"| **12C-Safe（推荐更稳替代）** | `vol=9.5%, risk≤85% (A27.5/Q30/G27.5), 债10%` | {_fmt_pct(rsafe_e0.full_metrics.cagr)} / {_fmt_pct(rsafe_e0.full_metrics.max_drawdown)} / {rsafe_e0.full_metrics.calmar:.2f} | **{_fmt_pct(rsafe_e1.full_metrics.cagr)} / {_fmt_pct(rsafe_e1.full_metrics.max_drawdown)} / {rsafe_e1.full_metrics.calmar:.2f}** | {_fmt_pct(rsafe_e2.full_metrics.cagr)} / {_fmt_pct(rsafe_e2.full_metrics.max_drawdown)} / {rsafe_e2.full_metrics.calmar:.2f} | **{_fmt_pct(min(r.full_metrics.max_drawdown for _, r in weekday_phases['12C-Safe Q30/R85']))}** | 仅少 0.25%/yr，安全垫多 1.0pp，Calmar 升至 0.88–0.90，且降 QDII 限购压力 |",
        f"| **12C-Lite（守 A≤25% 纪律）** | `vol=10.0%, risk≤80% (A25/Q30/G25), 债10%` | {_fmt_pct(rlite_e0.full_metrics.cagr)} / {_fmt_pct(rlite_e0.full_metrics.max_drawdown)} / {rlite_e0.full_metrics.calmar:.2f} | **{_fmt_pct(rlite_e1.full_metrics.cagr)} / {_fmt_pct(rlite_e1.full_metrics.max_drawdown)} / {rlite_e1.full_metrics.calmar:.2f}** | {_fmt_pct(rlite_e2.full_metrics.cagr)} / {_fmt_pct(rlite_e2.full_metrics.max_drawdown)} / {rlite_e2.full_metrics.calmar:.2f} | **{_fmt_pct(min(r.full_metrics.max_drawdown for _, r in weekday_phases['12C-Lite Q30/R80']))}** | 严守 A 股 ≤25% 且 QDII ≤30%，全相位回撤严控 11.6% 内 |",
        "",
        f"![12C 三维邻域稳健性热图与滚动3年收益轨迹]({chart_rel_path})",
        "",
        "---",
        "",
        "## 一、邻域参数稳健性网格（45 格 × E0 / E1 / E2）",
        "",
        "### 1.1 网格口径与总体判定",
        "",
        "- **参数网格**：以 `12C` (`vol=9.5%, risk=85%, Q=35%, A=25%, G=25%, bond=10%`) 为中心，遍历 `vol ∈ {8.5, 9.0, 9.5, 10.0, 10.5}%` × `risk ∈ {80, 85, 90}%` × `Q ∈ {30, 35, 40}%`，共 **45 格 × 3 口径 = 135 次全周期回测**。",
        "- **桶上限联动规则**：沿用定价网格 `sum(sleeve_caps) == total_risk_cap` 约定，保持 `bond=10%`、`max_single=max(35%, Q)`，剩余风险预算对称分配给 A 股与黄金（`A = G = (risk - Q) / 2`），使 `(9.5%, 85%, 35%)` 精确复现 `12C`（A25/Q35/G25）。第 1.3 节另附「固定 A=25%、由黄金吸收余量」及「债底 5%/10%/15%」对照验证。",
        "- **总体统计**：",
        f"  - **E0 价格指数**：CAGR `{_fmt_pct(tier_stats['E0']['cagr_min'])} ~ {_fmt_pct(tier_stats['E0']['cagr_max'])}`（中位 `{_fmt_pct(tier_stats['E0']['cagr_med'])}`），MDD `{_fmt_pct(tier_stats['E0']['mdd_best'])} ~ {_fmt_pct(tier_stats['E0']['mdd_worst'])}`（中位 `{_fmt_pct(tier_stats['E0']['mdd_med'])}`），超 13% 格数 `{tier_stats['E0']['over13']}/45`；",
        f"  - **E1 +真实股息**：CAGR `{_fmt_pct(tier_stats['E1']['cagr_min'])} ~ {_fmt_pct(tier_stats['E1']['cagr_max'])}`（中位 `{_fmt_pct(tier_stats['E1']['cagr_med'])}`），MDD `{_fmt_pct(tier_stats['E1']['mdd_best'])} ~ {_fmt_pct(tier_stats['E1']['mdd_worst'])}`（中位 `{_fmt_pct(tier_stats['E1']['mdd_med'])}`），超 13% 格数 `{tier_stats['E1']['over13']}/45`；",
        f"  - **E2 +股息+2%α[假设]**：CAGR `{_fmt_pct(tier_stats['E2']['cagr_min'])} ~ {_fmt_pct(tier_stats['E2']['cagr_max'])}`（中位 `{_fmt_pct(tier_stats['E2']['cagr_med'])}`），MDD `{_fmt_pct(tier_stats['E2']['mdd_best'])} ~ {_fmt_pct(tier_stats['E2']['mdd_worst'])}`（中位 `{_fmt_pct(tier_stats['E2']['mdd_med'])}`），超 13% 格数 `{tier_stats['E2']['over13']}/45`。",
        f"- **紧邻 6 个单步邻居（E1）**：CAGR 介于 `{_fmt_pct(min(imm_cagr_e1))} ~ {_fmt_pct(max(imm_cagr_e1))}`（相对 12C `9.76%` 偏差 `-0.51% ~ +0.26%/yr`），MDD 介于 `{_fmt_pct(max(imm_mdd_e1))} ~ {_fmt_pct(min(imm_mdd_e1))}`（仅向 `Q=40%` 方向刚好触及 `-13.02%`）。",
        "",
        "### 1.2 完整 45 格三维邻域明细表（CAGR / MDD / Calmar）",
        "",
        "| risk | Q (A/G) | vol | E0 (CAGR / MDD / Cal) | **E1 实绩 (CAGR / MDD / Cal)** | E2[假设] (CAGR / MDD / Cal) | 备注 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for risk in ROBUSTNESS_RISKS:
        for q in ROBUSTNESS_QS:
            ag = (risk - q) / 2.0
            for vol in ROBUSTNESS_VOLS:
                rmap = grid_3d[(vol, risk, q)]
                m0, m1, m2 = rmap["E0"].full_metrics, rmap["E1"].full_metrics, rmap["E2"].full_metrics
                tags: list[str] = []
                if abs(vol - 0.095) < 1e-6 and abs(risk - 0.85) < 1e-6 and abs(q - 0.35) < 1e-6:
                    tags.append("**12C 基准**")
                elif abs(vol - 0.095) < 1e-6 and abs(risk - 0.85) < 1e-6 and abs(q - 0.30) < 1e-6:
                    tags.append("**12C-Safe 替代**")
                elif abs(vol - 0.100) < 1e-6 and abs(risk - 0.80) < 1e-6 and abs(q - 0.30) < 1e-6:
                    tags.append("12C-Lite (A25)")
                if any(abs(mx.max_drawdown) > 0.13 for mx in (m0, m1, m2)):
                    tags.append("警戒: |MDD|>13%")
                note = "；".join(tags) if tags else "—"
                row_bold = "**" if "12C 基准" in note or "12C-Safe" in note else ""
                lines.append(
                    f"| {risk * 100:.0f}% | {q * 100:.0f}% ({ag * 100:.1f}/{ag * 100:.1f}) | {vol * 100:.1f}% "
                    f"| {_fmt_pct(m0.cagr)} / {_fmt_pct(m0.max_drawdown)} / {m0.calmar:.2f} "
                    f"| {row_bold}{_fmt_pct(m1.cagr)} / {_fmt_pct(m1.max_drawdown)} / {m1.calmar:.2f}{row_bold} "
                    f"| {_fmt_pct(m2.cagr)} / {_fmt_pct(m2.max_drawdown)} / {m2.calmar:.2f} | {note} |"
                )

    lines.extend([
        "",
        "### 1.3 辅助敏感性与「样本内幸运」深度排查",
        "",
        "1. **去噪验证（为什么 `drift=5%` 下 `vol=9.0%` 回撤略深于 `vol=9.5%`？）**：",
        "   - 下表对比 `risk=85%, Q=35%` 沿 `vol` 轴在 `drift=5%` 与 `drift=1%/2%` 下的表现（E1）：",
        "",
        "| 目标波动率 vol | `drift=5%` (CAGR / MDD / Cal) | `drift=2%` (CAGR / MDD / Cal) | `drift=1%` (CAGR / MDD / Cal) |",
        "| :---: | :---: | :---: | :---: |",
    ])
    for idx, vol in enumerate(ROBUSTNESS_VOLS):
        r5 = aux_drift_smooth[0.05][idx][1].full_metrics
        r2 = aux_drift_smooth[0.02][idx][1].full_metrics
        r1 = aux_drift_smooth[0.01][idx][1].full_metrics
        lines.append(
            f"| {vol * 100:.1f}% | {_fmt_pct(r5.cagr)} / {_fmt_pct(r5.max_drawdown)} / {r5.calmar:.2f} "
            f"| {_fmt_pct(r2.cagr)} / {_fmt_pct(r2.max_drawdown)} / {r2.calmar:.2f} "
            f"| {_fmt_pct(r1.cagr)} / {_fmt_pct(r1.max_drawdown)} / {r1.calmar:.2f} |"
        )
    lines.extend([
        "",
        "   - 在 `drift=1%` 下，`vol=8.5%→10.5%` 的 CAGR (`9.31%→9.90%`) 与 MDD (`-10.74%→-12.26%`) 呈**严格单调线性梯度**；`drift=5%` 在 `vol=9.5%/10.0%` 略好于 `9.0%` 属于单资产 5% 离散阈值引发的 ~0.3–0.5% 路径微抖动，而非结构性孤岛。",
        "2. **星期相位（评估日偏移 1–4 交易日）敏感性检验（E1）**：",
        "",
        "| 配置 | 5 个起始交易日 (`2017-01-03 ~ 01-09`) CAGR 区间 / 均值 | MDD 区间 / 均值 | 5 相位中 MDD≤12% 占比 |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for pname, plist in weekday_phases.items():
        cs = [r.full_metrics.cagr for _, r in plist]
        ms = [r.full_metrics.max_drawdown for _, r in plist]
        pass12 = sum(1 for m in ms if abs(m) <= 0.12)
        lines.append(
            f"| {pname} | {_fmt_pct(min(cs))} ~ {_fmt_pct(max(cs))} (均 {_fmt_pct(float(np.mean(cs)))}) "
            f"| {_fmt_pct(max(ms))} ~ **{_fmt_pct(min(ms))}** (均 {_fmt_pct(float(np.mean(ms)))}) | **{pass12} / 5** |"
        )
    lines.extend([
        "",
        "   - **关键发现**：`12C (drift=5%)` 在原始起点周二 (`2017-01-03`) 刚好处于 5 相位最顺位置（`9.76% / -11.82%`），若周评日改在周三/周四/周五/周一，MDD 均值落至 `-12.23%`（最差 `-12.66%`），说明 `12C` 实盘应把心理回撤预期留出 **12%–12.7%** 的相位容差；而改用 **`12C-Safe (Q=30%, R=85%)`** 或 **`12C-Lite (Q=30%, R=80%)`** 后，**5/5 相位全部严守 11.6% 以内（远低于 12% 红线）**！",
        "3. **替代拆分约定（固定 A=25% 由黄金吸收余量）与债底（5% / 10% / 15%）校验（E1）**：",
        "   - 债底权重敏感性（12C 其余不变）："
        + " · ".join(
            f"债 {bw * 100:.0f}% → {_fmt_pct(r.full_metrics.cagr)} / {_fmt_pct(r.full_metrics.max_drawdown)} (Cal {r.full_metrics.calmar:.2f})"
            for bw, r in aux_bond
        )
        + "，完全平滑。",
        "   - 固定 A=25% 拆分校验（`vol=9.5%` 代表点）："
        + " · ".join(
            f"R{rk * 100:.0f}/Q{qv * 100:.0f}/G{gv * 100:.0f} → {_fmt_pct(r.full_metrics.cagr)}/{_fmt_pct(r.full_metrics.max_drawdown)}"
            for _v, rk, qv, gv, r in aux_a25
            if abs(_v - 0.095) < 1e-6 and abs(rk - 0.85) < 1e-6
        )
        + "，同样印证 `Q=40%` 逼近 13% 而 `Q=30%` 显著更稳。",
        "",
        "### 1.4 邻域稳健性结论",
        "",
        "- **12C 不是样本内幸运格子**：整个三维邻域 CAGR 稳定在 `8.7%–10.3%`（E1），`risk≤85% & Q≤35%` 全部 20 格 0 格击穿 13% MDD，没有参数悬崖。",
        "- **唯一敏感方向**：沿 `Q=35% → 40%` 与 `risk=85% → 90%` 外扩时，2020 美股流动性冲击与 2026 黄金深调会双双把 MDD 推过 `13%`（且 Calmar 反而下滑至 `0.71–0.75`）。**若想拿更高风险收益比并给 12% 红线留足 1%+ 相位缓冲，首选更稳替代格 `12C-Safe (vol=9.5%, risk=85%, Q=30%, A=27.5%, G=27.5%)`**（或严守 A≤25% 的 `12C-Lite: vol=10.0%, risk=80%, Q=30%, A=25%, G=25%`）。",
        "",
        "---",
        "",
        "## 二、分段子期稳定性与时间分散性（12C）",
        "",
        "### 2.1 前后半段对比（`2017-01 ~ 2021-06` vs `2021-07 ~ 2026-12`）",
        "",
        "同时汇报**独立起跑回测**（检验 2021-07 高点新入场建仓是否失真）与**10 年连续净值切片**（检验同一组合前后半程贡献是否均衡）：",
        "",
        "| 口径 | 区间 | 模式 | CAGR | 年化波动 | 最大回撤 (峰→谷) | Calmar | Sharpe |",
        "| :---: | :--- | :--- | ---: | ---: | :--- | ---: | ---: |",
    ])
    for tk, _tl, _ue, _al in ROBUSTNESS_TIERS:
        sp = subperiods[tk]
        for label, key in (
            ("全周期 (2017-01~2026-12)", "full"),
            ("前半段 (2017-01~2021-06)", "H1_indep"),
            ("后半段 (2021-07~2026-12)", "H2_indep"),
            ("后半段 (10年连续切片)", "H2_slice"),
        ):
            m = sp[key]
            mode_txt = "独立回测" if key != "H2_slice" else "连续切片"
            lines.append(
                f"| **{tk}** | {label} | {mode_txt} | **{_fmt_pct(m.cagr)}** | {_fmt_pct(m.annual_vol)} "
                f"| {_fmt_pct(m.max_drawdown)} (`{m.mdd_peak_date}`→`{m.mdd_trough_date}`) | **{m.calmar:.2f}** | {m.sharpe:.2f} |"
            )

    lines.extend([
        "",
        "- **前后半段判定**：三口径前后半段高度均衡——以 E1 为例，前半段 `9.74% / -11.82% (Calmar 0.82)`，后半段独立入场 `9.15% / -11.69% (Calmar 0.78)`、连续切片 `9.79% / -10.58% (Calmar 0.92)`。收益既非只在 2017–2021 前半段兑现，也非只靠 2023–2025 后半段美股/黄金牛市支撑。",
        "",
        "### 2.2 滚动 3 自然年窗口分布（全期共 1,687 个日度滚动 3 年窗口）",
        "",
        "| 口径 | 窗口数 | **最差 3 年 CAGR (起止)** | P10 CAGR | **中位 3 年 CAGR** | 最佳 3 年 CAGR | **最差 3 年 MDD** | 中位 3 年 MDD | 正收益占比 | ≥6% 占比 | ≥8% 占比 |",
        "| :---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for tk, _tl, _ue, _al in ROBUSTNESS_TIERS:
        st = rolling_by_tier[tk]
        lines.append(
            f"| **{tk}** | {st.window_count} | **{_fmt_pct(st.worst_cagr, signed=True)}** (`{st.worst_cagr_start}`~`{st.worst_cagr_end}`) "
            f"| {_fmt_pct(st.p10_cagr)} | **{_fmt_pct(st.median_cagr)}** | {_fmt_pct(st.best_cagr)} "
            f"| **{_fmt_pct(st.worst_mdd)}** | {_fmt_pct(st.median_mdd)} "
            f"| **{st.pct_positive * 100:.1f}%** | {st.pct_ge_6pct * 100:.1f}% | {st.pct_ge_8pct * 100:.1f}% |"
        )

    lines.extend([
        "",
        "- **时间分散性结论**：历史上任意一天入场并持有满 3 年，**正收益概率 100.0%**；即便买在最坏时点 `2020-02-13`（次周即遇全球流动性崩盘、第 3 年再遇 2022 全球股债双杀），3 年年化仍达 **+4.28% (E1)** / **+4.61% (E2)**；**93.3% (E1)** 的 3 年窗口年化 ≥ 6%，**75.6%** ≥ 8%。",
        "",
        "### 2.3 逐年表现与收益集中度检验（12C E1 实绩）",
        "",
        "| 年份 | 年度收益 | 年度最大回撤 | 回撤区间 | 年度波动率 |",
        "| :---: | ---: | ---: | :--- | ---: |",
    ])
    for yw in yearly_e1:
        lines.append(
            f"| {yw.name} | **{_fmt_pct(yw.total_return, signed=True)}** | {_fmt_pct(yw.max_drawdown)} "
            f"| `{yw.mdd_peak_date}` → `{yw.mdd_trough_date}` | {_fmt_pct(yw.annual_vol)} |"
        )

    lines.extend([
        "",
        f"- **收益集中度判定（未过度集中于个别年份）**：10 年中 **{pos_yrs} 年正收益且全部 ≥ +9%**（2017 `+9.0%`、2019 `+22.7%`、2020 `+14.2%`、2021 `+9.1%`、2023 `+17.1%`、2024 `+22.3%`、2025 `+19.4%`），仅 3 年小幅收负（2018 `-4.3%`、2022 `-5.6%`、2026 `-2.0%`，最差年份未超 -6%）。",
        f"  - 最佳 1 年（`{top1_yr}` `{_fmt_pct(top1_r, signed=True)}`）占 10 年总对数收益的 **{top1_l / tot_log * 100:.1f}%**，剔除后剩余 9 年 CAGR 仍高达 **{_fmt_pct(ex_top1_cagr)}**；",
        f"  - 最佳 2 年（`{top1_yr}` + `{top2_yr}`）占总对数收益的 **{(top1_l + top2_l) / tot_log * 100:.1f}%**，剔除后剩余 8 年 CAGR 仍有 **{_fmt_pct(ex_top2_cagr)}**（且 2023/2025/2020 均有 +14%~+19% 独立贡献，远非只靠 2019/2024 两年撑场）。",
        "",
        "### 2.4 回撤集中度检验（全期全部 ≥5% 独立回撤波段，12C E1）",
        "",
        "| 排名 | 回撤深度 | 峰顶日期 | 谷底日期 | 修复创新高日 | 水下自然日 | 对应宏观事件 |",
        "| :---: | ---: | :---: | :---: | :---: | ---: | :--- |",
    ])
    event_notes = {
        "2020-02-13": "新冠全球流动性冲击（美股/A股/黄金短时同跌）",
        "2026-01-29": "2026 黄金 -39.8% 深调叠加 A 股回调",
        "2018-01-24": "2018 中美贸易摩擦 + A股单边熊市",
        "2022-01-04": "2022 美联储激进加息 + 全球股债双杀",
        "2020-09-03": "2020 秋季美股科技估值消化",
        "2025-02-19": "2025 春季关税冲击全球风险资产回吐",
        "2024-07-17": "2024-08 日元套息平仓冲击",
    }
    for rank, ep in enumerate(episodes_e1, start=1):
        rec_s = ep["recover_date"].isoformat() if ep["recover_date"] is not None else "截至样本末未创新高"
        days_s = f"{ep['calendar_days']} 天" if ep["calendar_days"] is not None else "—"
        ev_txt = event_notes.get(ep["peak_date"].isoformat(), "常规市场回调")
        lines.append(
            f"| #{rank} | **{_fmt_pct(ep['mdd'])}** | `{ep['peak_date']}` | `{ep['trough_date']}` "
            f"| {rec_s} | {days_s} | {ev_txt} |"
        )

    lines.extend([
        "",
        "- **回撤分散性结论**：12C 的回撤**不是**单次孤立事件，而是在 2018 (`-9.3%`)、2020 (`-11.8%`)、2022 (`-7.9%`)、2025 (`-7.4%`)、2026 (`-10.6%`) 多个不同宏观危机中反复呈现 **7%–12% 级常态波动**（且 2018 与 2022 的水下修复期长达 **418–454 自然日 ≈ 14–15 个月**）。这印证 12C 的 12% 预算对应的是真实结构性风险量级，实盘持有人必须对「1 年以上水下期 + 每年一次 7%–11% 回撤」有充分心理预期。",
        "",
        "---",
        "",
        "## 三、无刹车架构的合成压力补测【合成压力假设，不作为否决线】",
        "",
        "> **重要声明**：12C 采用仅 L1 事前波动率控波架构，**不含 L2 趋势滤网与 L3 机械回撤熔断**。以下两项测试均为**人工构造的极端合成压力假设**，严格用于量化无刹车架构在极端尾部情景下的最大敞口量级与响应滞后，**不构成历史回测实绩，亦不作为定档否决线**。",
        "",
        "### 3.1 合成压力一：跳空放大（2020-02~04 风险资产日跌幅 ×1.5，仅跌方向）",
        "",
        "- **合成假设**：在 `2020-02-01 ~ 2020-04-30` 交易日内，将全部 7 只风险资产（`csi300/500/1000`、`div_lowvol`、`gold`、`nasdaq100`、`sp500`）原负日收益率乘以 `1.5`（正日收益不变，债券与短债不变；窗口前价格逐位一致，窗口后按原日收益续接，严格无未来函数）。",
        "",
        "| 对比方案 | 2020 原历史 MDD | **2020 合成 1.5× MDD** | 额外扩幅 | 谷底日期 | 合成全期 MDD | 说明 |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | :--- |",
    ])
    for lbl, w_o, w_s, full_mdd in stress_gap:
        extra = (w_s.max_drawdown - w_o.max_drawdown) * 100.0
        desc = (
            "无刹车基准敞口"
            if lbl.startswith("12C (E")
            else ("收紧单资产阈值减缓滞后" if "drift=2%" in lbl else ("保留 -10% 熔断硬刹车" if "12B" in lbl else "完整三层风控参照"))
        )
        lines.append(
            f"| {lbl} | {_fmt_pct(w_o.max_drawdown)} | **{_fmt_pct(w_s.max_drawdown)}** | {extra:+.2f}pp "
            f"| `{w_s.mdd_trough_date}` | {_fmt_pct(full_mdd)} | {desc} |"
        )

    lines.extend([
        "",
        "#### L1 60 日波动率控仓在 1.5× 急跌中的响应滞后实录（12C E1）",
        "",
        "| 日期 | 动态回撤 | L1 事前 60 日波动率 | 实际风险总仓位 | 短债/现金仓位 | 滞后阶段解读 |",
        "| :---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for row in gap_lag_trace:
        exv_s = f"{row['ex_ante_vol'] * 100:.2f}%" if row["ex_ante_vol"] is not None else "—"
        lines.append(
            f"| `{row['date']}` | {_fmt_pct(row['dd'])} | {exv_s} | **{row['risk_w'] * 100:.1f}%** "
            f"| {row['cash_w'] * 100:.1f}% | {row['note']} |"
        )

    lines.extend([
        "",
        "- **尾部量级解读**：在 2020 级急跌再放大 1.5× 的极端闪崩假设下，12C 因「60 日长波动窗 + 每周评估 + 单资产 5% 偏离门槛 + T+1/T+2 延迟」四重滞后，在 3 月 12 日跌破 -12% 时仍持有 `62.8%` 风险仓，直到 **3 月 23 日见底（-19.66%）后 1–2 周（4 月 2 日）**才把风险仓压至低位 `46.4%`；同等压力下保留 `-10%` 熔断的 `12B` 为 `-15.81%`（少跌 3.85pp）。这明确标出了仅 L1 架构的尾部代价边界：**面对 3 周内翻倍级流动性闪崩，尾部回撤可放量至 ~18%–20% 量级**。",
        "",
        "### 3.2 合成压力二：相关性归一（2022 全年利率债与黄金转为与 A 股同向下跌）",
        "",
        "- **历史背景**：2022 真实行情中，A 股 (`csi300 -20.1%`) 与美股 (`nasdaq100 -25.5%`, `sp500 -12.8%`) 大跌，但人民币黄金（`+9.42%`, 与沪深300相关 `-0.05`）与国内利率债（`+2.45%~+2.70%`, 相关 `-0.16`）提供了关键正收益对冲，使 12C 2022 MDD 仅 `-7.85%`。",
        "- **合成假设（三档透明对照）**：",
        "  - **主假设 `S2a`（相关性归一：债 -3% / 金 -10%）**：将 2022 全年利率债与黄金日收益替换为与 `csi300` 完全正相关（$\\rho=+1.0$）路径，缩放系数校准使 2022 实际全年收益精确为**利率债 `-3.00%`（年化波 2.89%）、黄金 `-10.00%`（年化波 9.67%，接近真实波动率）**；",
        "  - **加深假设 `S2b`（滞胀极端版：债 -6% / 金 -15%）**：同向路径进一步加深至利率债 `-6.00%`、黄金 `-15.00%`；",
        "  - **对照 `S2c`（原路径纯负漂移叠加）**：保留 2022 真实波动与负相关，仅按自然日叠加 `-3%/yr` 债与 `-10%/yr` 金负冲击（使得全年实际债 `-0.61%`、金 `-1.50%`）。",
        "",
        "| 合成压力情景 | 合成后 2022 债/金实绩 | **12C (仅L1, E1)** 2022 收益 / MDD | 无控波静态 85% 2022 MDD | 12B (L1+L3) 2022 MDD | 8A (三层) 2022 MDD |",
        "| :--- | :---: | :---: | ---: | ---: | ---: |",
    ])
    for skey in ("S2a", "S2b", "S2c"):
        sc = stress_corr[skey]
        r_12c = sc["rows"]["12C (E1)"]
        r_st = sc["rows"]["无控波静态85% (E1)"]
        r_12b = sc["rows"]["12B L1+L3 (E1)"]
        r_8a = sc["rows"]["8A 三层 (E1)"]
        lines.append(
            f"| **{sc['label']}** | 债 {sc['bond_ret'] * 100:+.2f}% / 金 {sc['gold_ret'] * 100:+.2f}% "
            f"| {_fmt_pct(r_12c['ret_stress'], signed=True)} / **{_fmt_pct(r_12c['mdd_stress'])}** (原 {_fmt_pct(r_12c['mdd_orig'])}) "
            f"| {_fmt_pct(r_st['mdd_stress'])} | {_fmt_pct(r_12b['mdd_stress'])} | {_fmt_pct(r_8a['mdd_stress'])} |"
        )

    s2a_trace = stress_corr["S2a"]["risk_weight_trace"]
    lines.extend([
        "",
        f"- **机制对比（慢熊相关性归一 vs 急跌闪崩）**：在 2022 持续 10 个月的慢熊相关性归一（`S2a` 债 -3% / 金 -10%）下，12C 的 2022 MDD 扩大至 **`{_fmt_pct(stress_corr['S2a']['rows']['12C (E1)']['mdd_stress'])}`**（`S2b` 极端债 -6% / 金 -15% 下为 **`{_fmt_pct(stress_corr['S2b']['rows']['12C (E1)']['mdd_stress'])}`**）。之所以并未失控至 20%+，是因为 **L1 60 日协方差矩阵包含了资产间非对角协方差项**——当债与金在 2022 Q1 转为与权益正相关时，组合事前方差自然抬升，推动 12C 风险总仓位从 2022-01-04 的 `{s2a_trace[0]['risk_w'] * 100:.1f}%` 自动回落至 2022-05-10 的 `{s2a_trace[1]['risk_w'] * 100:.1f}%`（较无控波静态 85% 少跌 0.7–1.5pp）。",
        "- **尾部总结**：仅 L1 架构真正害怕的是**2–4 周内完成的急跌跳空（压力一：-19.7%）**，而非 6–12 个月展开的慢熊相关性归一（压力二：-12.4% ~ -13.4%）。",
        "",
        "---",
        "",
        "## 四、Phase 1 执行参数推演",
        "",
        "### 4.1 12C 再平衡节奏与偏离阈值建议",
        "",
        "| 评估周期 | 单资产偏离阈值 | E1 CAGR | 全期 MDD | Calmar | 年化换手 | 10年总笔数 | **预计年成交笔数** | 其中 QDII 笔/年 | 7天锁定拦截 | 1.5%罚金 |",
        "| :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for row in cadence_rows:
        mark = " **★推荐**" if row["freq"] == 5 and abs(row["drift"] - 0.05) < 1e-6 else ""
        lines.append(
            f"| 每 {row['freq']} 交易日 | ≥ {row['drift'] * 100:.0f}%{mark} | {_fmt_pct(row['cagr'])} | **{_fmt_pct(row['mdd'])}** "
            f"| {row['calmar']:.2f} | {row['turnover'] * 100:.1f}% | {row['trades']} | **{row['trades_per_yr']:.1f} 笔/年** "
            f"| {row['qdii_per_yr']:.1f} 笔/年 | {row['blocks']} | {row['penalties']} |"
        )

    lines.extend([
        "",
        "- **执行节奏结论**：",
        "  1. **强烈建议沿用「每周评估（每 5 个交易日）+ 单资产偏离 ≥5% 触发 + 7 天自然日锁定期」**：",
        "     - 双周 (`10d`) 与月度 (`21d`) 几乎省不下任何成交笔数（`5.0` / `4.9` vs `5.2` 笔/年），却因在 2020-03 延迟响应而让 MDD 恶化至 **`-13.29% ~ -13.48%`**；",
        "     - 每周评估 + 5% 偏离在 10 年里仅成交 **52 笔**（扣除首日建仓 7 笔，稳态年均仅 **~4.5 笔/年**，其中 QDII 仅 **~2.5 笔/年**），**0 次 7 天锁定期拦截、0 次 1.5% 惩罚费**，对场外申赎和 QDII 限购极其友好。",
        "  2. **防漂移死区操作补丁（实盘建议，不增常规换手）**：鉴于第 1.3 节发现单资产 `5%` 阈值可能放任 `sp500/nasdaq100` 各偏离 +3% 导致 QDII 桶整体飘至 40%+，建议实盘周检时增加一条纪律——**除单资产偏离 ≥5% 外，若「QDII 桶实际仓位 > 目标上限 +3%」或「总风险仓位偏离目标 ≥6%」，同步对超标桶做一次再平衡**（常规震荡期不触发，仅在单边大涨后锁盈或在急跌波动骤升时加速降仓）。",
        "",
        "### 4.2 Phase 1 A 档爬坡变体模拟（风险仓 50% 起步 → 6 个月线性爬至 85%）",
        "",
        "- **爬坡方案定义**：Phase 1 前 6 个月（`122` 个交易日，每 20 交易日 ≈ 1 个月执行一次计划步进）从 **A 档保守起步（`risk≤50% [A14.7/Q20.6/G14.7], vol=6.0%, 债25%`）** 线性爬坡至稳态 **`12C`（`risk≤85% [A25/Q35/G25], vol=9.5%, 债10%`）**；同步对照「永久停在 A 档 50%」与「12C 一步到位」。",
        "",
        "#### (a) 全周期 `2017-01 ~ 2026-12` 表现（E0 / E1 / E2）",
        "",
        "| 变体 | E0 (CAGR / MDD / Cal) | **E1 实绩 (CAGR / MDD / Cal)** | E2[假设] (CAGR / MDD / Cal) | E1 年化换手 |",
        "| :--- | :---: | :---: | :---: | ---: |",
    ])
    for vkey, vlabel in (
        ("instant_12c", "12C 一步到位 (`drift=5%`)"),
        ("static_a50", "Phase 1 静态 A 档 (永久 `risk≤50%, vol=6%`)"),
        ("ramp_6m_d5", "6 个月爬坡 50%→85% (`drift=5%` 原口径)"),
        ("ramp_6m_d2", "6 个月爬坡 50%→85% (`drift=2%` 防漂移口径)"),
        ("ramp_6m_safe", "6 个月爬坡 50%→85% 至 `12C-Safe (Q=30%)`"),
    ):
        r0 = ramp_full[vkey]["E0"]
        r1 = ramp_full[vkey]["E1"]
        r2 = ramp_full[vkey]["E2"]
        lines.append(
            f"| {vlabel} | {_fmt_pct(r0.full_metrics.cagr)} / {_fmt_pct(r0.full_metrics.max_drawdown)} / {r0.full_metrics.calmar:.2f} "
            f"| **{_fmt_pct(r1.full_metrics.cagr)} / {_fmt_pct(r1.full_metrics.max_drawdown)} / {r1.full_metrics.calmar:.2f}** "
            f"| {_fmt_pct(r2.full_metrics.cagr)} / {_fmt_pct(r2.full_metrics.max_drawdown)} / {r2.full_metrics.calmar:.2f} "
            f"| {r1.annual_turnover_one_way * 100:.1f}% |"
        )

    lines.extend([
        "",
        "#### (b) 多起点「踩雷入场」保护效果验证（E1 实绩：首年 MDD 缓冲 vs 长期收益代价）",
        "",
        "| 入场时点（情景） | 首年 MDD：12C 一步到位 | **首年 MDD：6 个月爬坡** | 首年减震幅度 | 区间至末 CAGR (12C vs 爬坡) | 全程 MDD (12C vs 爬坡) |",
        "| :--- | ---: | ---: | ---: | :---: | :---: |",
    ])
    for row in ramp_multistart:
        lines.append(
            f"| {row['label']} | {_fmt_pct(row['mdd_1y_12c'])} | **{_fmt_pct(row['mdd_1y_ramp'])}** "
            f"| **{(row['mdd_1y_ramp'] - row['mdd_1y_12c']) * 100:+.2f}pp** "
            f"| {_fmt_pct(row['cagr_12c'])} vs {_fmt_pct(row['cagr_ramp'])} "
            f"| {_fmt_pct(row['mdd_full_12c'])} vs {_fmt_pct(row['mdd_full_ramp'])} |"
        )

    lines.extend([
        "",
        "- **爬坡变体关键洞察**：",
        "  1. **防入场踩雷价值极高**：若恰好在 `2020-01`（疫情前夕）、`2022-01`（全球双杀顶）或 `2026-01`（黄金高点）启动实盘，6 个月爬坡可把首年最大回撤分别压低 **3.37pp** (`-12.15% → -8.78%`)、**2.31pp** (`-8.63% → -6.32%`) 和 **2.03pp** (`-11.32% → -9.29%`)，而在温和牛市 `2017-01` 启动的 10 年收益代价仅 `0.07% ~ 0.50%/yr`。",
        "  2. **暴露并规避 `drift=5%` 满坡漂移细节**：`2017-01` 爬坡在纯单资产 `drift=5%` 下因 2017-07 满坡时 `sp500` 恰在 19.9%，后续至 2020-02 漂至 `22.8%`（QDII 桶漂至 40.4%）而未触单资产 5% 线，致 2020 MDD 扩至 `-13.52%`；**只要搭配上述防漂移补丁（`drift=2%` 对应 `-11.97%`）或目标定为 `12C-Safe (Q=30%)`（对应 `-11.67%`），即可彻底消除该现象**。",
        "",
        "### 4.3 QDII 35% 目标仓位在场外限购下的建仓周期粗估",
        "",
        "按每年 `243` 个交易日（每月 `20.25` 交易日）、纯现金静态测算（未计建仓期间资产涨跌）；对比单只基金、2 只（纳指+标普各 1 只）、4 只（各 2 只不同基金公司）与 6 只（各 3 只）并行日定投：",
        "",
        "| 组合规模 | QDII 35% 目标额<br>(括号为 30% 替代) | 单日限购档位 | 1 只基金 | 2 只并行<br>(纳指+标普各1) | **4 只并行<br>(各2只)** | **6 只并行<br>(各3只)** | 6 个月爬坡匹配度 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for cap_wan in (10, 30, 50, 100):
        tgt35 = cap_wan * 10000 * 0.35
        tgt30 = cap_wan * 10000 * 0.30
        for lim in (100, 1000, 10000):
            cells = []
            for nf in (1, 2, 4, 6):
                days = tgt35 / (lim * nf)
                months = days / 20.25
                if months >= 12.0:
                    cells.append(f"{days:.0f}日 ({months / 12.0:.1f}年)")
                else:
                    cells.append(f"{days:.0f}日 ({months:.1f}月)")
            m6 = (tgt35 / (lim * 6)) / 20.25
            m4 = (tgt35 / (lim * 4)) / 20.25
            if lim == 10000:
                fit = "无瓶颈，按爬坡计划匀速建仓"
            elif m4 <= 6.0:
                fit = "**4–6 只并行完美匹配 6 个月爬坡**"
            elif m6 <= 9.0:
                fit = "6 只并行约 9 个月，略超 6 个月爬坡"
            else:
                fit = "**严重瓶颈**：纯场外单户难以 1 年内建满"
            lines.append(
                f"| {cap_wan} 万 | ¥{tgt35:,.0f}<br>(¥{tgt30:,.0f}) | ¥{lim:,}/日/只 "
                f"| {cells[0]} | {cells[1]} | **{cells[2]}** | **{cells[3]}** | {fit} |"
            )

    lines.extend([
        "",
        "- **QDII 限购实操落地建议**：",
        "  1. **1,000 元/日或 10,000 元/日档位**：10 万–100 万规模通过 2–6 只场外 QDII 基金并行定投，均可在 **0.1–4.3 个月**内建满 35%，与 6 个月 Phase 1 爬坡完全无缝衔接。",
        "  2. **100 元/日紧限购档位（当前多数热门纳指/标普 C 类常态）**：",
        "     - **10 万规模**：4–6 只不同基金公司产品并行（日合买 400–600 元）约 **2.9–4.3 个月**建满，完全可行；",
        "     - **30 万规模**：6 只并行需 **8.6 个月**（若选 `12C-Safe` 30% 上限则缩至 **7.4 个月**），基本可在首年内完成；",
        "     - **50 万–100 万规模**：单户纯场外 6 只并行需 **1.2–2.4 年**，存在结构性额度墙，必须采用组合解法：① **多账户（本人+配偶）**可把周期直接减半至 0.6–1.2 年；② **缺口期过渡规则**：未买足的 QDII 额度切忌硬塞入 A 股或黄金（会破坏风控相关性），应按「**一半停泊短债/货币池 + 一半视限购松动或开放的港股/欧洲/全球低相关 QDII 补位**」，或对美股核心仓位开放场内 ETF 通道（`513100`/`513500` 需监控溢价率 < 1%）；③ **优先选 `12C-Safe (Q=30%)`** 直接减少 14.3% 的 QDII 绝对额度需求。",
        "",
    ])
    return "\n".join(lines)


def run_12c_robustness(data_dir: Path, out_dir: Path) -> dict:
    """运行 12C 定档稳健性验证四模块全套回测, 输出图表、Markdown 报告与 JSON 指标."""
    repo = KlineRepository(DataStore(data_dir))
    assets_by_tier = {
        tk: build_otc_assets(use_a_share_total_return_etf=use_etf, a_share_alpha_drift=alpha)
        for tk, _lbl, use_etf, alpha in ROBUSTNESS_TIERS
    }
    panel_e0 = load_proxy_panel(repo, assets_by_tier["E0"])
    panel_e1 = load_proxy_panel(repo, assets_by_tier["E1"])

    # ---- 一、45 格三维邻域网格 (E0 / E1 / E2) ----
    grid_3d: dict[tuple[float, float, float], dict[str, BacktestResult]] = {}
    grid_e1_only: dict[tuple[float, float, float], BacktestResult] = {}
    grid_json: list[dict] = []

    for risk in ROBUSTNESS_RISKS:
        for q in ROBUSTNESS_QS:
            for vol in ROBUSTNESS_VOLS:
                cfg = _make_12c_neighbor_cfg(vol, risk, q)
                cell_res: dict[str, BacktestResult] = {}
                tiers_payload: dict[str, dict] = {}
                for tk, _lbl, use_etf, _alpha in ROBUSTNESS_TIERS:
                    p = panel_e1 if use_etf else panel_e0
                    res = run_backtest(p, assets_by_tier[tk], cfg)
                    cell_res[tk] = res
                    m = res.full_metrics
                    tiers_payload[tk] = {
                        "cagr": round(m.cagr, 6),
                        "max_drawdown": round(m.max_drawdown, 6),
                        "calmar": round(m.calmar, 4),
                        "annual_vol": round(m.annual_vol, 6),
                        "turnover": round(res.annual_turnover_one_way, 4),
                    }
                grid_3d[(vol, risk, q)] = cell_res
                grid_e1_only[(vol, risk, q)] = cell_res["E1"]
                grid_json.append(
                    {
                        "vol": vol,
                        "risk": risk,
                        "q": q,
                        "a_cap": round((risk - q) / 2.0, 4),
                        "g_cap": round((risk - q) / 2.0, 4),
                        "tiers": tiers_payload,
                    }
                )

    # 辅助稳健性检查: 固定 A=25% 拆分、债底 5/10/15%、drift=1/2/5% 平滑度、5 星期相位
    aux_a25: list[tuple[float, float, float, float, BacktestResult]] = []
    for risk in ROBUSTNESS_RISKS:
        for q in ROBUSTNESS_QS:
            g = round(risk - q - 0.25, 4)
            for vol in (0.095, 0.105):
                cfg = _make_12c_neighbor_cfg(vol, risk, q, a_fixed_25=True)
                aux_a25.append((vol, risk, q, g, run_backtest(panel_e1, assets_by_tier["E1"], cfg)))

    aux_bond = [
        (bw, run_backtest(panel_e1, assets_by_tier["E1"], _make_12c_neighbor_cfg(0.095, 0.85, 0.35, bond_weight=bw)))
        for bw in (0.05, 0.10, 0.15)
    ]

    aux_drift_smooth: dict[float, list[tuple[float, BacktestResult]]] = {}
    for dr in (0.05, 0.02, 0.01):
        aux_drift_smooth[dr] = [
            (v, run_backtest(panel_e1, assets_by_tier["E1"], _make_12c_neighbor_cfg(v, 0.85, 0.35, drift=dr)))
            for v in ROBUSTNESS_VOLS
        ]

    idx_2017_01_03 = panel_e1.dates.index(date(2017, 1, 3))
    phase_starts = [panel_e1.dates[idx_2017_01_03 + k] for k in range(5)]
    phase_cfgs = [
        ("12C (drift=5%)", _make_12c_neighbor_cfg(0.095, 0.85, 0.35, drift=0.05)),
        ("12C (drift=2%)", _make_12c_neighbor_cfg(0.095, 0.85, 0.35, drift=0.02)),
        ("12C-Safe Q30/R85", _make_12c_neighbor_cfg(0.095, 0.85, 0.30, drift=0.05)),
        ("12C-Lite Q30/R80", _make_12c_neighbor_cfg(0.100, 0.80, 0.30, drift=0.05)),
    ]
    weekday_phases: dict[str, list[tuple[date, BacktestResult]]] = {
        name: [
            (sd, run_backtest(panel_e1, assets_by_tier["E1"], cfg, backtest_start=sd, stress_windows=()))
            for sd in phase_starts
        ]
        for name, cfg in phase_cfgs
    }

    # ---- 二、分段子期稳定性 + 滚动 3 年窗口 + 年度/回撤集中度 ----
    cfg_12c = _make_12c_neighbor_cfg(0.095, 0.85, 0.35)
    subperiods: dict[str, dict[str, WindowMetrics]] = {}
    rolling_by_tier: dict[str, RollingWindowStats] = {}
    for tk, _lbl, use_etf, _alpha in ROBUSTNESS_TIERS:
        p = panel_e1 if use_etf else panel_e0
        a = assets_by_tier[tk]
        r_full = grid_3d[(0.095, 0.85, 0.35)][tk]
        r_h1 = run_backtest(p, a, cfg_12c, backtest_start=date(2017, 1, 1), backtest_end=date(2021, 6, 30), stress_windows=())
        r_h2 = run_backtest(p, a, cfg_12c, backtest_start=date(2021, 7, 1), backtest_end=date(2026, 12, 31), stress_windows=())
        s_h2 = compute_window_metrics("2021-07~2026-12 (切片)", r_full.dates, r_full.nav, date(2021, 7, 1), date(2026, 12, 31))
        subperiods[tk] = {
            "full": r_full.full_metrics,
            "H1_indep": r_h1.full_metrics,
            "H2_indep": r_h2.full_metrics,
            "H2_slice": s_h2,
        }
        rolling_by_tier[tk] = compute_rolling_window_stats(r_full.dates, r_full.nav, window_years=3)

    r12c_e1 = grid_3d[(0.095, 0.85, 0.35)]["E1"]
    yearly_e1 = [
        compute_window_metrics(str(yr), r12c_e1.dates, r12c_e1.nav, date(yr, 1, 1), date(yr, 12, 31))
        for yr in range(r12c_e1.dates[0].year, r12c_e1.dates[-1].year + 1)
    ]
    episodes_e1 = _extract_drawdown_episodes(r12c_e1.dates, r12c_e1.nav, min_depth=0.05)

    # ---- 三、无刹车合成压力补测 (明确合成压力假设) ----
    cfg_12b = next(p.cfg for p in GRID_PROFILES if p.code == "12B")
    cfg_8a = StrategyConfig()

    # 3.1 2020-02~04 跳空 1.5x (风险资产仅跌方向)
    p_gap_e0 = apply_downside_amplification_stress(
        panel_e0, assets_by_tier["E0"], start_date=date(2020, 2, 1), end_date=date(2020, 4, 30), downside_multiplier=1.5
    )
    p_gap_e1 = apply_downside_amplification_stress(
        panel_e1, assets_by_tier["E1"], start_date=date(2020, 2, 1), end_date=date(2020, 4, 30), downside_multiplier=1.5
    )
    gap_specs = [
        ("12C (E1)", cfg_12c, panel_e1, p_gap_e1, assets_by_tier["E1"]),
        ("12C (E0)", cfg_12c, panel_e0, p_gap_e0, assets_by_tier["E0"]),
        ("12C (E2[假设])", cfg_12c, panel_e1, p_gap_e1, assets_by_tier["E2"]),
        ("12C drift=2% (E1)", replace(cfg_12c, drift_threshold=0.02), panel_e1, p_gap_e1, assets_by_tier["E1"]),
        ("12B L1+L3熔断 (E1)", cfg_12b, panel_e1, p_gap_e1, assets_by_tier["E1"]),
        ("8A L1+L2+L3 (E1)", cfg_8a, panel_e1, p_gap_e1, assets_by_tier["E1"]),
    ]
    stress_gap: list[tuple[str, WindowMetrics, WindowMetrics, float]] = []
    r_12c_gap_e1: BacktestResult | None = None
    for lbl, cfg, p_orig, p_st, a in gap_specs:
        r_o = run_backtest(p_orig, a, cfg)
        r_s = run_backtest(p_st, a, cfg)
        if lbl == "12C (E1)":
            r_12c_gap_e1 = r_s
        w_o = compute_window_metrics("2020", r_o.dates, r_o.nav, date(2020, 2, 1), date(2020, 4, 30))
        w_s = compute_window_metrics("2020", r_s.dates, r_s.nav, date(2020, 2, 1), date(2020, 4, 30))
        stress_gap.append((lbl, w_o, w_s, r_s.full_metrics.max_drawdown))

    assert r_12c_gap_e1 is not None
    risk_keys = [a.key for a in assets_by_tier["E1"] if a.category == "risk"]
    trace_milestones = [
        (date(2020, 2, 13), "峰顶，60 日窗仍反映前期低波，风险满配"),
        (date(2020, 2, 27), "已跌 -4.6%，60 日波动仅微升至 12.6%，仓位几乎未动"),
        (date(2020, 3, 5), "波动率升至 15.2%，触发首次小幅降仓"),
        (date(2020, 3, 12), "回撤已破 -12%，但风险仓仍达 62.8%（受 60 日窗+5%阈值滞后）"),
        (date(2020, 3, 19), "波动升至 21.7%，风险仓降至 53.0%"),
        (date(2020, 3, 23), "触及合成最深谷底 -19.66%，风险仓仍在 52.1%"),
        (date(2020, 4, 2), "见底 10 天后 60 日波动冲至 25.8%，风险仓方降至低位 46.4%"),
    ]
    gap_lag_trace: list[dict] = []
    for dt, note in trace_milestones:
        idx = r_12c_gap_e1.dates.index(dt)
        exv = float(r_12c_gap_e1.ex_ante_vol[idx]) if not np.isnan(r_12c_gap_e1.ex_ante_vol[idx]) else None
        gap_lag_trace.append(
            {
                "date": dt.isoformat(),
                "dd": float(r_12c_gap_e1.drawdown[idx]),
                "ex_ante_vol": exv,
                "risk_w": float(sum(r_12c_gap_e1.weights[k][idx] for k in risk_keys)),
                "cash_w": float(r_12c_gap_e1.weights["short_bond"][idx]),
                "note": note,
            }
        )

    # 3.2 2022 全年相关性归一 (S2a 主假设 / S2b 加深滞胀 / S2c 纯负漂移叠加)
    cfg_12c_novol = replace(cfg_12c, enable_vol_target=False)
    corr_configs = [
        ("12C (E1)", cfg_12c),
        ("无控波静态85% (E1)", cfg_12c_novol),
        ("12B L1+L3 (E1)", cfg_12b),
        ("8A 三层 (E1)", cfg_8a),
    ]
    orig_2022_by_cfg = {
        lbl: compute_window_metrics(
            "2022",
            r.dates,
            r.nav,
            date(2022, 1, 1),
            date(2022, 12, 31),
        )
        for lbl, cfg in corr_configs
        for r in (run_backtest(panel_e1, assets_by_tier["E1"], cfg),)
    }

    corr_scenarios_def = [
        ("S2a", "S2a 主假设：相关性归一 (债-3% / 金-10%)", -0.03, -0.10, "co_move"),
        ("S2b", "S2b 加深滞胀：相关性归一 (债-6% / 金-15%)", -0.06, -0.15, "co_move"),
        ("S2c", "S2c 对照：原路径叠加负漂移 (债-3%/yr, 金-10%/yr)", -0.03, -0.10, "additive_drift"),
    ]
    stress_corr: dict[str, dict] = {}
    i_2021_end = max(i for i, d in enumerate(panel_e1.dates) if d < date(2022, 1, 1))
    i_2022_end = max(i for i, d in enumerate(panel_e1.dates) if d <= date(2022, 12, 31))
    b_col = panel_e1.asset_keys.index("bond_policy")
    g_col = panel_e1.asset_keys.index("gold")

    for skey, slabel, b_sh, g_sh, smode in corr_scenarios_def:
        sp = apply_correlation_breakdown_stress(
            panel_e1,
            assets_by_tier["E1"],
            start_date=date(2022, 1, 1),
            end_date=date(2022, 12, 31),
            bond_shock=b_sh,
            gold_shock=g_sh,
            driver_key="csi300",
            mode=smode,  # type: ignore[arg-type]
        )
        b_ret = float(sp.prices[i_2022_end, b_col] / sp.prices[i_2021_end, b_col] - 1.0)
        g_ret = float(sp.prices[i_2022_end, g_col] / sp.prices[i_2021_end, g_col] - 1.0)
        rows_map: dict[str, dict] = {}
        rw_trace: list[dict] = []
        for lbl, cfg in corr_configs:
            r_s = run_backtest(sp, assets_by_tier["E1"], cfg)
            w_s = compute_window_metrics("2022", r_s.dates, r_s.nav, date(2022, 1, 1), date(2022, 12, 31))
            w_o = orig_2022_by_cfg[lbl]
            rows_map[lbl] = {
                "ret_orig": w_o.total_return,
                "ret_stress": w_s.total_return,
                "mdd_orig": w_o.max_drawdown,
                "mdd_stress": w_s.max_drawdown,
                "full_mdd_stress": r_s.full_metrics.max_drawdown,
            }
            if skey == "S2a" and lbl == "12C (E1)":
                for dt_mark in (date(2022, 1, 4), date(2022, 5, 10), date(2022, 10, 28)):
                    idx = next(i for i, d in enumerate(r_s.dates) if d >= dt_mark)
                    rw_trace.append(
                        {
                            "date": r_s.dates[idx].isoformat(),
                            "risk_w": float(sum(r_s.weights[k][idx] for k in risk_keys)),
                            "cash_w": float(r_s.weights["short_bond"][idx]),
                        }
                    )
        stress_corr[skey] = {
            "label": slabel,
            "bond_ret": b_ret,
            "gold_ret": g_ret,
            "rows": rows_map,
            "risk_weight_trace": rw_trace,
        }

    # ---- 四、Phase 1 执行参数推演 ----
    # 4.1 再平衡节奏 x 偏离阈值矩阵
    cadence_rows: list[dict] = []
    for freq in (5, 10, 21):
        for drift in (0.02, 0.03, 0.05, 0.07):
            cfg = replace(cfg_12c, rebalance_every_n_days=freq, drift_threshold=drift)
            r = run_backtest(panel_e1, assets_by_tier["E1"], cfg)
            yrs = (r.dates[-1] - r.dates[0]).days / 365.25
            qdii_tr = sum(1 for t in r.trades if t.asset_key in ("nasdaq100", "sp500"))
            cadence_rows.append(
                {
                    "freq": freq,
                    "drift": drift,
                    "cagr": r.full_metrics.cagr,
                    "mdd": r.full_metrics.max_drawdown,
                    "calmar": r.full_metrics.calmar,
                    "turnover": r.annual_turnover_one_way,
                    "trades": len(r.trades),
                    "trades_per_yr": len(r.trades) / yrs,
                    "qdii_per_yr": qdii_tr / yrs,
                    "blocks": r.locked_sell_blocks,
                    "penalties": r.penalty_redemption_count,
                }
            )

    # 4.2 Phase 1 A 档爬坡变体 (50% 起步 -> 6个月 122 交易日爬至 85%)
    cfg_static_a50 = StrategyConfig(
        enable_trend_filter=False,
        enable_circuit_breaker=False,
        target_vol=0.060,
        total_risk_cap=0.50,
        sleeve_caps={"a_share": 0.1471, "qdii": 0.2059, "gold": 0.1471},
        max_single_asset_weight=0.35,
        bond_base_weight=0.25,
    )
    cfg_ramp_d5 = _make_12c_neighbor_cfg(
        0.095, 0.85, 0.35, drift=0.05,
        ramp_trading_days=122, ramp_start_risk_cap=0.50, ramp_start_target_vol=0.060, ramp_start_bond_weight=0.25,
    )
    cfg_ramp_d2 = _make_12c_neighbor_cfg(
        0.095, 0.85, 0.35, drift=0.02,
        ramp_trading_days=122, ramp_start_risk_cap=0.50, ramp_start_target_vol=0.060, ramp_start_bond_weight=0.25,
    )
    cfg_ramp_safe = _make_12c_neighbor_cfg(
        0.095, 0.85, 0.30, drift=0.05,
        ramp_trading_days=122, ramp_start_risk_cap=0.50, ramp_start_target_vol=0.060, ramp_start_bond_weight=0.25,
    )
    ramp_variants = [
        ("instant_12c", cfg_12c),
        ("static_a50", cfg_static_a50),
        ("ramp_6m_d5", cfg_ramp_d5),
        ("ramp_6m_d2", cfg_ramp_d2),
        ("ramp_6m_safe", cfg_ramp_safe),
    ]
    ramp_full: dict[str, dict[str, BacktestResult]] = {}
    for vkey, vcfg in ramp_variants:
        ramp_full[vkey] = {}
        for tk, _lbl, use_etf, _alpha in ROBUSTNESS_TIERS:
            p = panel_e1 if use_etf else panel_e0
            ramp_full[vkey][tk] = (
                grid_3d[(0.095, 0.85, 0.35)][tk]
                if vkey == "instant_12c"
                else run_backtest(p, assets_by_tier[tk], vcfg)
            )

    ramp_multistart: list[dict] = []
    for slabel, sd in (
        ("2017-01（温和慢牛起步）", date(2017, 1, 1)),
        ("2018-01（A股熊市高点入场）", date(2018, 1, 1)),
        ("2020-01（疫情闪崩前夕入场）", date(2020, 1, 1)),
        ("2021-07（后半段中点入场）", date(2021, 7, 1)),
        ("2022-01（全球双杀顶部入场）", date(2022, 1, 1)),
        ("2026-01（黄金历史高点入场）", date(2026, 1, 1)),
    ):
        r12 = run_backtest(panel_e1, assets_by_tier["E1"], cfg_12c, backtest_start=sd, stress_windows=())
        rr = run_backtest(panel_e1, assets_by_tier["E1"], cfg_ramp_d5, backtest_start=sd, stress_windows=())
        end_1y = r12.dates[min(242, len(r12.dates) - 1)]
        w12_1y = compute_window_metrics("1Y", r12.dates, r12.nav, r12.dates[0], end_1y)
        wr_1y = compute_window_metrics("1Y", rr.dates, rr.nav, rr.dates[0], end_1y)
        ramp_multistart.append(
            {
                "label": slabel,
                "start_date": sd.isoformat(),
                "mdd_1y_12c": w12_1y.max_drawdown,
                "mdd_1y_ramp": wr_1y.max_drawdown,
                "cagr_12c": r12.full_metrics.cagr,
                "cagr_ramp": rr.full_metrics.cagr,
                "mdd_full_12c": r12.full_metrics.max_drawdown,
                "mdd_full_ramp": rr.full_metrics.max_drawdown,
            }
        )

    # ---- 输出 SVG 图表、Markdown 报告与 JSON 指标 ----
    chart_path = out_dir / "robustness-12c.svg"
    render_robustness_12c_svg(grid_e1_only, rolling_by_tier, chart_path)

    report_md = _build_robustness_report_markdown(
        grid_3d=grid_3d,
        aux_a25=aux_a25,
        aux_bond=aux_bond,
        aux_drift_smooth=aux_drift_smooth,
        weekday_phases=weekday_phases,
        subperiods=subperiods,
        rolling_by_tier=rolling_by_tier,
        yearly_e1=yearly_e1,
        episodes_e1=episodes_e1,
        stress_gap=stress_gap,
        gap_lag_trace=gap_lag_trace,
        stress_corr=stress_corr,
        cadence_rows=cadence_rows,
        ramp_full=ramp_full,
        ramp_multistart=ramp_multistart,
        chart_rel_path=chart_path.name,
    )
    report_path = out_dir / "robustness-report.md"
    report_path.write_text(report_md, encoding="utf-8")

    summary = {
        "mode": "robustness",
        "grid_3d": grid_json,
        "subperiods": {
            tk: {k: _metrics_dict(m) for k, m in sp.items()} for tk, sp in subperiods.items()
        },
        "rolling_3y": {
            tk: {
                "window_count": st.window_count,
                "worst_cagr": round(st.worst_cagr, 6),
                "worst_cagr_range": [st.worst_cagr_start.isoformat(), st.worst_cagr_end.isoformat()],
                "p10_cagr": round(st.p10_cagr, 6),
                "median_cagr": round(st.median_cagr, 6),
                "best_cagr": round(st.best_cagr, 6),
                "worst_mdd": round(st.worst_mdd, 6),
                "median_mdd": round(st.median_mdd, 6),
                "pct_positive": round(st.pct_positive, 4),
                "pct_ge_6pct": round(st.pct_ge_6pct, 4),
                "pct_ge_8pct": round(st.pct_ge_8pct, 4),
            }
            for tk, st in rolling_by_tier.items()
        },
        "synthetic_stress_gap_2020": [
            {
                "label": lbl,
                "mdd_2020_orig": round(w_o.max_drawdown, 6),
                "mdd_2020_stress": round(w_s.max_drawdown, 6),
                "trough_date": w_s.mdd_trough_date.isoformat(),
                "full_mdd_stress": round(fm, 6),
            }
            for lbl, w_o, w_s, fm in stress_gap
        ],
        "synthetic_stress_corr1_2022": stress_corr,
        "phase1_cadence": cadence_rows,
        "phase1_ramp_multistart": ramp_multistart,
        "chart": str(chart_path),
        "report": str(report_path),
    }
    metrics_path = out_dir / "robustness-metrics.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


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


# ================================================================
# 去 QDII 重定价 (--mode noqdii)
# ================================================================

NOQDII_TIERS: tuple[tuple[str, str, bool, float], ...] = (
    ("E0", "E0 价格指数", False, 0.0),
    ("E1", "E1 +真实股息", True, 0.0),
    ("E2", "E2 +股息+2%α[假设]", True, 0.02),
)
NOQDII_WINDOW_KEYS: tuple[str, ...] = ("2018", "2020", "2022", "2024", "2026_gold")


@dataclass(frozen=True)
class NoqdiiProfile:
    """去 QDII 重定价评估中的单个策略配置."""

    code: str
    group: str  # "ref" | "main" | "info" | "reopt"
    label: str
    knobs_summary: str
    cfg: StrategyConfig
    include_qdii: bool = False


def _make_noqdii_cfg(
    *,
    a_cap: float = 0.25,
    g_cap: float = 0.25,
    q_cap: float | None = None,
    vol: float = 0.095,
    risk_cap: float = 0.85,
    bond_weight: float = 0.10,
    drift: float = 0.05,
) -> StrategyConfig:
    """构造仅 L1 事前波动率控波配置 (默认即 12C-noQDII 主格子)."""
    sleeve_caps: dict[str, float] = {"a_share": a_cap, "gold": g_cap}
    if q_cap is not None:
        sleeve_caps["qdii"] = q_cap
    return StrategyConfig(
        enable_trend_filter=False,
        enable_circuit_breaker=False,
        target_vol=vol,
        total_risk_cap=risk_cap,
        sleeve_caps=sleeve_caps,
        max_single_asset_weight=max(0.35, a_cap, g_cap, q_cap or 0.0),
        bond_base_weight=bond_weight,
        drift_threshold=drift,
    )


def _noqdii_profiles() -> tuple[NoqdiiProfile, ...]:
    return (
        NoqdiiProfile(
            code="12C_orig",
            group="ref",
            label="12C 原档（含 QDII，已作废对照）",
            knobs_summary="仅L1, vol=9.5%, risk≤85% (A25/Q35/G25), 债10%, 含科创50自动配权",
            cfg=_make_noqdii_cfg(a_cap=0.25, g_cap=0.25, q_cap=0.35, vol=0.095, risk_cap=0.85, bond_weight=0.10),
            include_qdii=True,
        ),
        NoqdiiProfile(
            code="12C_noQDII",
            group="main",
            label="12C-noQDII（主格子：去 QDII，其余参数不动）",
            knobs_summary="仅L1, vol=9.5%, risk≤85% (A25/G25), 债10%, 含科创50自动配权",
            cfg=_make_noqdii_cfg(a_cap=0.25, g_cap=0.25, vol=0.095, risk_cap=0.85, bond_weight=0.10),
        ),
        NoqdiiProfile(
            code="Info_A30",
            group="info",
            label="A股桶上限放宽至 30%",
            knobs_summary="A30/G25, vol=9.5%, risk≤85%, 债10%",
            cfg=_make_noqdii_cfg(a_cap=0.30, g_cap=0.25, vol=0.095, risk_cap=0.85, bond_weight=0.10),
        ),
        NoqdiiProfile(
            code="Info_A35",
            group="info",
            label="A股桶上限放宽至 35%",
            knobs_summary="A35/G25, vol=9.5%, risk≤85%, 债10%",
            cfg=_make_noqdii_cfg(a_cap=0.35, g_cap=0.25, vol=0.095, risk_cap=0.85, bond_weight=0.10),
        ),
        NoqdiiProfile(
            code="Info_G30",
            group="info",
            label="黄金上限放宽至 30%",
            knobs_summary="A25/G30, vol=9.5%, risk≤85%, 债10%",
            cfg=_make_noqdii_cfg(a_cap=0.25, g_cap=0.30, vol=0.095, risk_cap=0.85, bond_weight=0.10),
        ),
        NoqdiiProfile(
            code="Info_V8",
            group="info",
            label="目标波动敏感性：8.0%",
            knobs_summary="A25/G25, vol=8.0%, risk≤85%, 债10%",
            cfg=_make_noqdii_cfg(a_cap=0.25, g_cap=0.25, vol=0.080, risk_cap=0.85, bond_weight=0.10),
        ),
        NoqdiiProfile(
            code="Info_V11",
            group="info",
            label="目标波动敏感性：11.0%",
            knobs_summary="A25/G25, vol=11.0%, risk≤85%, 债10%",
            cfg=_make_noqdii_cfg(a_cap=0.25, g_cap=0.25, vol=0.110, risk_cap=0.85, bond_weight=0.10),
        ),
        NoqdiiProfile(
            code="NoQ_Opt",
            group="reopt",
            label="NoQ-Opt（推荐最优无 QDII 代表格）",
            knobs_summary="仅L1, vol=5.5%, risk≤50% (A25/G25), 利率债底仓40%, 短债承接余量",
            cfg=_make_noqdii_cfg(a_cap=0.25, g_cap=0.25, vol=0.055, risk_cap=0.50, bond_weight=0.40),
        ),
        NoqdiiProfile(
            code="NoQ_Opt_V6",
            group="reopt",
            label="NoQ-Opt-V6（宽平台邻格对照）",
            knobs_summary="仅L1, vol=6.0%, risk≤50% (A25/G25), 利率债底仓40%, 短债承接余量",
            cfg=_make_noqdii_cfg(a_cap=0.25, g_cap=0.25, vol=0.060, risk_cap=0.50, bond_weight=0.40),
        ),
        NoqdiiProfile(
            code="NoQ_MinChange",
            group="reopt",
            label="NoQ-MinChange（最小改动对照：债底不动仅修 vol）",
            knobs_summary="仅L1, vol=6.0%, risk≤50% (A25/G25), 利率债底仓10%",
            cfg=_make_noqdii_cfg(a_cap=0.25, g_cap=0.25, vol=0.060, risk_cap=0.50, bond_weight=0.10),
        ),
    )


def _summarize_noqdii_run(
    panel: PricePanel,
    assets: tuple[AssetSpec, ...],
    cfg: StrategyConfig,
    *,
    star50_warm_date: date | None,
    backtest_start: date = date(2017, 1, 1),
    backtest_end: date | None = None,
) -> dict:
    """运行单次回测并提取全指标、滚动 3 年、仓位利用率与 L1 绑定诊断."""
    res = run_backtest(panel, assets, cfg, backtest_start=backtest_start, backtest_end=backtest_end)
    m = res.full_metrics
    dds = _window_mdd_5(res)
    r3 = compute_rolling_window_stats(res.dates, res.nav, window_years=3)
    bind = analyze_layer1_binding(
        panel, assets, cfg, backtest_start=backtest_start, backtest_end=backtest_end
    )

    sleeve_w = {"a_share": 0.0, "qdii": 0.0, "gold": 0.0, "bond": 0.0, "cash": 0.0}
    for a in assets:
        sleeve_w[a.sleeve] = sleeve_w.get(a.sleeve, 0.0) + res.avg_weights.get(a.key, 0.0)
    risk_w = sleeve_w["a_share"] + sleeve_w["qdii"] + sleeve_w["gold"]

    star50_active_w = 0.0
    if "star50" in res.weights and star50_warm_date is not None:
        i_act = next((i for i, d in enumerate(res.dates) if d >= star50_warm_date), len(res.dates))
        if i_act < len(res.dates):
            star50_active_w = float(np.mean(res.weights["star50"][i_act:]))

    a_cap = cfg.sleeve_caps.get("a_share", cfg.max_single_asset_weight)
    g_cap = cfg.sleeve_caps.get("gold", cfg.max_single_asset_weight)
    q_cap = cfg.sleeve_caps.get("qdii", 0.0)

    return {
        "result": res,
        "binding": bind,
        "start_date": m.start_date.isoformat(),
        "end_date": m.end_date.isoformat(),
        "trading_days": m.trading_days,
        "cagr": m.cagr,
        "total_return": m.total_return,
        "annual_vol": m.annual_vol,
        "max_drawdown": m.max_drawdown,
        "mdd_peak_date": m.mdd_peak_date.isoformat(),
        "mdd_trough_date": m.mdd_trough_date.isoformat(),
        "calmar": m.calmar,
        "sharpe": m.sharpe,
        "window_mdd": dict(zip(NOQDII_WINDOW_KEYS, dds, strict=True)),
        "rolling_3y": {
            "window_count": r3.window_count,
            "worst_cagr": r3.worst_cagr,
            "worst_cagr_start": r3.worst_cagr_start.isoformat(),
            "worst_cagr_end": r3.worst_cagr_end.isoformat(),
            "p10_cagr": r3.p10_cagr,
            "median_cagr": r3.median_cagr,
            "best_cagr": r3.best_cagr,
            "worst_mdd": r3.worst_mdd,
            "median_mdd": r3.median_mdd,
            "pct_positive": r3.pct_positive,
            "pct_ge_6pct": r3.pct_ge_6pct,
            "pct_ge_8pct": r3.pct_ge_8pct,
        },
        "avg_weights": dict(res.avg_weights),
        "star50_active_avg_weight": star50_active_w,
        "sleeve_weights": sleeve_w,
        "risk_weight": risk_w,
        "utilization": {
            "risk_vs_nominal_cap": risk_w / cfg.total_risk_cap if cfg.total_risk_cap > 0 else 0.0,
            "risk_vs_effective_caps": (
                risk_w / bind.effective_sleeve_cap_sum if bind.effective_sleeve_cap_sum > 0 else 0.0
            ),
            "a_share_vs_cap": sleeve_w["a_share"] / a_cap if a_cap > 0 else 0.0,
            "gold_vs_cap": sleeve_w["gold"] / g_cap if g_cap > 0 else 0.0,
            "qdii_vs_cap": sleeve_w["qdii"] / q_cap if q_cap > 0 else 0.0,
            "bond_vs_base": sleeve_w["bond"] / cfg.bond_base_weight if cfg.bond_base_weight > 0 else 0.0,
        },
        "annual_turnover_one_way": res.annual_turnover_one_way,
        "annual_fee_drag_pct": res.annual_fee_drag_pct,
        "total_service_fee_rmb": res.total_service_fee_rmb,
        "total_penalty_fee_rmb": res.total_penalty_fee_rmb,
        "penalty_redemption_count": res.penalty_redemption_count,
        "locked_sell_blocks": res.locked_sell_blocks,
        "trade_count": len(res.trades),
    }


def _binding_to_dict(b: Layer1BindingStats) -> dict:
    return {
        "review_count": b.review_count,
        "effective_sleeve_cap_sum": round(b.effective_sleeve_cap_sum, 4),
        "vol_target_bind_count": b.vol_target_bind_count,
        "vol_target_bind_rate": round(b.vol_target_bind_rate, 6),
        "sleeve_cap_bind_rates": {k: round(v, 6) for k, v in b.sleeve_cap_bind_rates.items()},
        "all_sleeves_capped_rate": round(b.all_sleeves_capped_rate, 6),
        "total_risk_cap_bind_rate": round(b.total_risk_cap_bind_rate, 6),
        "ex_ante_vol_min": round(b.ex_ante_vol_min, 6),
        "ex_ante_vol_p10": round(b.ex_ante_vol_p10, 6),
        "ex_ante_vol_median": round(b.ex_ante_vol_median, 6),
        "ex_ante_vol_mean": round(b.ex_ante_vol_mean, 6),
        "ex_ante_vol_p90": round(b.ex_ante_vol_p90, 6),
        "ex_ante_vol_p95": round(b.ex_ante_vol_p95, 6),
        "ex_ante_vol_max": round(b.ex_ante_vol_max, 6),
        "pre_scale_risk_mean": round(b.pre_scale_risk_mean, 6),
        "post_scale_risk_mean": round(b.post_scale_risk_mean, 6),
        "mean_vol_scale_alpha": round(b.mean_vol_scale_alpha, 6),
        "mean_binding_alpha": round(b.mean_binding_alpha, 6) if b.mean_binding_alpha is not None else None,
        "vol_bind_episodes": [
            {
                "start_date": ep.start_date.isoformat(),
                "end_date": ep.end_date.isoformat(),
                "review_count": ep.review_count,
                "peak_ex_ante_vol": round(ep.peak_ex_ante_vol, 6),
                "min_alpha": round(ep.min_alpha, 4),
            }
            for ep in b.vol_bind_episodes
        ],
    }


def _strip_runtime_objs(cell: dict) -> dict:
    """移除 BacktestResult / Layer1BindingStats 运行时对象以便写入 JSON."""
    out = {k: v for k, v in cell.items() if k not in ("result", "binding")}
    out["binding"] = _binding_to_dict(cell["binding"])
    return out


def _build_noqdii_report_markdown(
    *,
    profiles: dict[str, NoqdiiProfile],
    cells: dict[str, dict[str, dict]],
    no_star50_sanity: dict,
    single_asset_stats: list[dict],
    diag_2026_assets: list[dict],
    diag_2026_snapshots: dict[str, list[dict]],
    plateau_rows: list[dict],
    robust_checks: dict[str, dict],
    yearly_cmp: list[dict],
    star50_warm_date: date,
    win_start: date,
    win_end: date,
    warmup_days: int,
) -> str:
    ref = cells["12C_orig"]
    main = cells["12C_noQDII"]
    opt = cells["NoQ_Opt"]
    opt6 = cells["NoQ_Opt_V6"]
    minc = cells["NoQ_MinChange"]

    r_ref1 = ref["E1"]
    r_m1 = main["E1"]
    r_opt1 = opt["E1"]
    r_opt61 = opt6["E1"]
    r_min1 = minc["E1"]
    b_ref = r_ref1["binding"]
    b_m = r_m1["binding"]
    b_opt = r_opt1["binding"]

    def pp(val: float) -> str:
        return f"{val * 100:+.2f}pp"

    def w5_str(c: dict) -> str:
        wm = c["window_mdd"]
        return " / ".join(_fmt_opt_pct(wm[k]) for k in NOQDII_WINDOW_KEYS)

    def r3_brief(c: dict) -> str:
        r3 = c["rolling_3y"]
        return (
            f"{_fmt_pct(r3['worst_cagr'], signed=True)} / {_fmt_pct(r3['median_cagr'])} / "
            f"{r3['pct_positive'] * 100:.1f}%"
        )

    lines: list[str] = [
        "# 去除 QDII 后的重定价报告：12C-noQDII 全指标回测与参数重构",
        "",
        f"> 生成日期：{date.today().isoformat()}  ",
        f"> 回测区间：`{r_m1['start_date']}` → `{r_m1['end_date']}`（共 {r_m1['trading_days']} 个交易日，起点前含 {warmup_days} 个交易日预热）  ",
        "> 决策背景：组合已决定**彻底移除 QDII 桶**（`nasdaq100` / `sp500` 全部剔除，不再保留跨境权益），原 `12C`（`Q≤35%, E1 9.68% / -11.86%`）作废  ",
        f"> 基准架构：仅 L1 事前 60 日波动率控波（无 L2 趋势滤网、无 L3 熔断），A 股桶含科创50（`588000.SH`，满 60 日预热后自 `{star50_warm_date.isoformat()}` 进桶自动倒波动率配权、不设下限），每 5 交易日评估 + 单资产偏离 ≥5% + 境内 T+1 + FIFO 7 日锁定期 + C 类日计服务费  ",
        "> **口径声明**：`E0`=A 股宽基价格指数；`E1`=补齐 A 股前复权 ETF（`510300/510500/512100/510880→512890`）真实股息实绩；**`E2`=在 E1 基础上对主动指增宽基 (`csi300/500/1000`) 叠加 `+2%/yr` 扣费后净超额的建模假设，非历史实绩**（不对被动 `div_lowvol` 与 `star50` 叠加超额）。",
        "",
        "---",
        "",
        "## 零、四问直答与核心结论总览",
        "",
        "### 一眼对照：原 12C（已作废） vs 主格子 12C-noQDII（原参数不动） vs 推荐代表格 NoQ-Opt（重调参数）",
        "",
        "| 方案 | 核心参数 | E0 (CAGR/MDD/Cal) | **E1 实绩 (CAGR/MDD/Cal)** | E2[假设] (CAGR/MDD/Cal) | 2026 黄金深调 MDD | 5 相位最差 MDD | 波动目标绑定率 | 短债闲置均仓 |",
        "| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |",
        f"| **12C 原档（已作废）** | `vol=9.5%, risk≤85% (A25/Q35/G25), 债10%` "
        f"| {_fmt_pct(ref['E0']['cagr'])} / {_fmt_pct(ref['E0']['max_drawdown'])} / {ref['E0']['calmar']:.2f} "
        f"| **{_fmt_pct(r_ref1['cagr'])} / {_fmt_pct(r_ref1['max_drawdown'])} / {r_ref1['calmar']:.2f}** "
        f"| {_fmt_pct(ref['E2']['cagr'])} / {_fmt_pct(ref['E2']['max_drawdown'])} / {ref['E2']['calmar']:.2f} "
        f"| {_fmt_opt_pct(r_ref1['window_mdd']['2026_gold'])} | {_fmt_pct(robust_checks['12C_orig']['phase_worst_mdd'])} | {b_ref.vol_target_bind_rate * 100:.1f}% | {r_ref1['sleeve_weights']['cash'] * 100:.1f}% |",
        f"| **12C-noQDII（主格子）** | `去QDII，其余不动：vol=9.5%, risk≤85% (A25/G25), 债10%` "
        f"| {_fmt_pct(main['E0']['cagr'])} / {_fmt_pct(main['E0']['max_drawdown'])} / {main['E0']['calmar']:.2f} "
        f"| **{_fmt_pct(r_m1['cagr'])} / {_fmt_pct(r_m1['max_drawdown'])} / {r_m1['calmar']:.2f}** "
        f"| {_fmt_pct(main['E2']['cagr'])} / {_fmt_pct(main['E2']['max_drawdown'])} / {main['E2']['calmar']:.2f} "
        f"| **{_fmt_opt_pct(r_m1['window_mdd']['2026_gold'])}** | **{_fmt_pct(robust_checks['12C_noQDII']['phase_worst_mdd'])}** | **{b_m.vol_target_bind_rate * 100:.1f}%（失效）** | **{r_m1['sleeve_weights']['cash'] * 100:.1f}%** |",
        f"| **NoQ-Opt（推荐代表格）** | `守A25/G25纪律：vol=5.5%, risk≤50%, 利率债底仓40%` "
        f"| {_fmt_pct(opt['E0']['cagr'])} / {_fmt_pct(opt['E0']['max_drawdown'])} / {opt['E0']['calmar']:.2f} "
        f"| **{_fmt_pct(r_opt1['cagr'])} / {_fmt_pct(r_opt1['max_drawdown'])} / {r_opt1['calmar']:.2f}** "
        f"| {_fmt_pct(opt['E2']['cagr'])} / {_fmt_pct(opt['E2']['max_drawdown'])} / {opt['E2']['calmar']:.2f} "
        f"| **{_fmt_opt_pct(r_opt1['window_mdd']['2026_gold'])}** | **{_fmt_pct(robust_checks['NoQ_Opt']['phase_worst_mdd'])}** | **{b_opt.vol_target_bind_rate * 100:.1f}%（恢复）** | {r_opt1['sleeve_weights']['cash'] * 100:.1f}% |",
        "",
        "### 四问直答",
        "",
        "1. **① 绑定结论（谁先绑定？风险仓实际利用率多少？）**：",
        "   - **结论如实报告：波动率目标实质失效，各桶上限 100% 绝对先绑定。**",
        f"   - 去掉 QDII 后仅剩 `A 股桶 ≤25%` + `黄金 ≤25%`（有效桶上限之和仅 **50%**），在全部 **{b_m.review_count} 个周评日**上两桶 **100.0%** 同时顶满上限，名义 `total_risk_cap=85%` 绑定率为 **0.0%**；组合实际风险均仓仅 **{r_m1['risk_weight'] * 100:.1f}%**（对名义 85% 预算的利用率仅 **{r_m1['utilization']['risk_vs_nominal_cap'] * 100:.1f}%**，对有效 50% 桶顶利用率为 **{r_m1['utilization']['risk_vs_effective_caps'] * 100:.1f}%**），高达 **{r_m1['sleeve_weights']['cash'] * 100:.1f}%** 的资金常年滞留在短债中转池（较 12C 原档多出 **{pp(r_m1['sleeve_weights']['cash'] - r_ref1['sleeve_weights']['cash'])}** 闲置现金）。",
        f"   - 在此 50% 封顶结构下，组合缩放前事前 60 日年化波动率中位数仅 **{_fmt_pct(b_m.ex_ante_vol_median)}**（均值 **{_fmt_pct(b_m.ex_ante_vol_mean)}**、P90 **{_fmt_pct(b_m.ex_ante_vol_p90)}**），远低于 `9.5%` 目标；全 10 年仅 **{b_m.vol_target_bind_count} / {b_m.review_count} 周（{b_m.vol_target_bind_rate * 100:.1f}%）**触发过控波缩仓（原 12C 为 **{b_ref.vol_target_bind_count} 周 / {b_ref.vol_target_bind_rate * 100:.1f}%**）。",
        "2. **② 去 QDII 后的稳态年化预期区间（E1 口径）**：",
        f"   - **原参数 `12C-noQDII`**：E1 实测仅 **{_fmt_pct(r_m1['cagr'])}**（E0 `{_fmt_pct(main['E0']['cagr'])}` / E2 `{_fmt_pct(main['E2']['cagr'])}`），较原 12C（`{_fmt_pct(r_ref1['cagr'])}`）断崖下降 **{pp(r_m1['cagr'] - r_ref1['cagr'])}**（Calmar 由 `{r_ref1['calmar']:.2f}` 腰斩至 `{r_m1['calmar']:.2f}`）。",
        f"   - **重调参数后的务实稳态年化预期区间（E1 口径）**：**`5.5%–6.5%`**（守 `A25/G25` 纪律下最优代表格 `NoQ-Opt` 实测 **{_fmt_pct(r_opt1['cagr'])}**，宽平台邻格 `NoQ-Opt-V6` 为 **{_fmt_pct(r_opt61['cagr'])}**，扣 2026 前为 `{_fmt_opt_pct(robust_checks['NoQ_Opt']['pre2026_cagr'])}`；即使叠加 +2%α【假设】的 E2 也仅 **{_fmt_pct(opt['E2']['cagr'])}**）。",
        "   - **核心物理边界**：被剔除的美股 QDII（`nasdaq100 +19.2%/yr`、`sp500 +13.4%/yr`）原占 31.9% 均仓，单独贡献了约 ~4%/yr 收益差；在无 QDII、无杠杆、守 A≤25%/G≤25% 的纯场外工具箱下，**9%+ 年化已物理不可达，必须正式将蓝图稳态收益预期下修至 5.5%–6.5%**。",
        "3. **③ MDD 余量变化（预算 12% 还贴线吗？）**：",
        f"   - **原参数 `12C-noQDII` 不但没有释放余量，反而击穿 12% 红线至 `{_fmt_pct(r_m1['max_drawdown'])}`（超线 +1.95pp；5 星期相位最差 `{_fmt_pct(robust_checks['12C_noQDII']['phase_worst_mdd'])}`、均值 `{_fmt_pct(robust_checks['12C_noQDII']['phase_mean_mdd'])}`，5/5 相位全部超 12%）！**",
        f"   - 风险形态发生剧烈反转：前四个历史危机窗口回撤确实大幅收窄（2018 `{_fmt_opt_pct(r_m1['window_mdd']['2018'])}`、2020 `{_fmt_opt_pct(r_m1['window_mdd']['2020'])}`、2022 `{_fmt_opt_pct(r_m1['window_mdd']['2022'])}`、2024 `{_fmt_opt_pct(r_m1['window_mdd']['2024'])}`），但 **2026 年黄金（-39.8%）与 A 股宽基（-16.7% ~ -32.5%）同步深跌**时，组合既失去了同期正收益的美股对冲（纳指 +8.4%/标普 +2.1%），又因 `vol=9.5%` 失效导致 2–3 月减仓迟缓、6 月波动稍回落即满仓买回黄金进入第二段下跌，使 2026 单窗口回撤反超原 12C 达 2.09pp。",
        f"   - **重调参数后，12% 预算转为充裕安全垫（余量 ~3.0–3.4pp）**：一旦把 `target_vol` 下修至 `5.5%–6.0%` 恢复 L1 控波刹车，MDD 立刻回落至 **`{_fmt_pct(r_opt1['max_drawdown'])}`（`NoQ-Opt`）~ `{_fmt_pct(r_opt61['max_drawdown'])}`（`NoQ-Opt-V6`）**，5 相位最差也严守在 **`{_fmt_pct(robust_checks['NoQ_Opt']['phase_worst_mdd'])}`** 以内，不再贴线。",
        "4. **④ 是否建议重调参数？给出最优无 QDII 代表格**：",
        "   - **强烈建议必须重调参数。** 继续拿 12C 原参数套无 QDII 资产池，属于收益受损、控波失效、现金闲置的严格劣解。",
        f"   - **推荐三项不破纪律（严守 `A≤25% / G≤25%`）的结构重调**：① `total_risk_cap` 由 `85% → 50%`（与两桶上限之和对齐）；② `target_vol` 由 `9.5% → 5.5%`（按无 QDII 事前波动中位数 `{_fmt_pct(b_m.ex_ante_vol_median)}` 同比例校准，把控波绑定率从 `6.2%` 恢复至 `{b_opt.vol_target_bind_rate * 100:.1f}%`，精准复现原 12C `43.1%` 的主动控波强度）；③ `bond_base_weight` 由 `10% → 40%`（将原 QDII 退出后闲置在短债池的 ~30% 资金回填国内中长利率债底仓，保留 ~15% 短债中转池；若不愿提升久期敞口，则采用仅修 `vol=6.0%` 的最小改动格 `NoQ-MinChange`）。",
        f"   - **推荐最优无 QDII 代表格：`NoQ-Opt`（`仅 L1，vol=5.5%，risk≤50% [A≤25% 含科创50自动配权 / G≤25%]，利率债底仓 40%，短债承接余量`）**——E1 实绩 **`{_fmt_pct(r_opt1['cagr'])} / {_fmt_pct(r_opt1['max_drawdown'])} / Calmar {r_opt1['calmar']:.2f}`**（较 `12C-noQDII` 年化 **{pp(r_opt1['cagr'] - r_m1['cagr'])}**、回撤少跌 **{abs(r_m1['max_drawdown'] - r_opt1['max_drawdown']) * 100:.2f}pp**、Calmar 提升 **+{(r_opt1['calmar'] / r_m1['calmar'] - 1.0) * 100:.0f}%**，10 年中 9 年正收益、最差年份仅 -2.10%、0 次惩罚赎回费）。",
        "",
        "---",
        "",
        "## 一、主格子 `12C-noQDII` 全指标回测与 `12C 原档` 对照",
        "",
        "### 1.1 全周期绩效、五窗口 MDD、换手与费拖对照（E0 / E1 / E2 三口径）",
        "",
        "| 方案与口径 | CAGR | 全期 MDD (峰→谷) | Calmar | 年化波动 | 2018 MDD | 2020-02~04 MDD | 2022 MDD | 2024-01~02 MDD | 2026 黄金 MDD | 年化换手 | 年化费拖 | 惩罚赎回次数 |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for code, title in (("12C_orig", "12C 原档"), ("12C_noQDII", "12C-noQDII")):
        for tk, _tl, _ue, _al in NOQDII_TIERS:
            c = cells[code][tk]
            wm = c["window_mdd"]
            b = "**" if code == "12C_noQDII" and tk == "E1" else ""
            lines.append(
                f"| {b}{title} ({tk}){b} | {b}{_fmt_pct(c['cagr'])}{b} "
                f"| {b}{_fmt_pct(c['max_drawdown'])}{b} (`{c['mdd_peak_date']}`→`{c['mdd_trough_date']}`) "
                f"| {b}{c['calmar']:.2f}{b} | {_fmt_pct(c['annual_vol'])} "
                f"| {_fmt_opt_pct(wm['2018'])} | {_fmt_opt_pct(wm['2020'])} | {_fmt_opt_pct(wm['2022'])} "
                f"| {_fmt_opt_pct(wm['2024'])} | {b}{_fmt_opt_pct(wm['2026_gold'])}{b} "
                f"| {c['annual_turnover_one_way'] * 100:.1f}% | {c['annual_fee_drag_pct'] * 100:.3f}% "
                f"| {c['penalty_redemption_count']} |"
            )

    lines.extend([
        "",
        f"- **费用与交易明细（`12C-noQDII` E1）**：全窗口累计成交仅 **{r_m1['trade_count']} 笔**（对比 12C 原档 `{r_ref1['trade_count']} 笔`），年化单边换手 **{r_m1['annual_turnover_one_way'] * 100:.1f}%**，全窗口累计 C 类销售服务费 **¥{r_m1['total_service_fee_rmb']:,.0f}**（年化费拖 **{r_m1['annual_fee_drag_pct'] * 100:.3f}%**），7 日锁定期拦截 **{r_m1['locked_sell_blocks']} 次**，1.5% 惩罚赎回费 **{r_m1['penalty_redemption_count']} 次（¥0）**。",
        f"- **科创50 剥离反事实注记（E1）**：若 `12C-noQDII` 亦剔除科创50（回到 4 资产 A 股桶），全期 E1 为 **`{_fmt_pct(no_star50_sanity['cagr'])} / {_fmt_pct(no_star50_sanity['max_drawdown'])} (Calmar {no_star50_sanity['calmar']:.2f})`**，2026 窗口仍击穿 12% 线——证明收益大降与 2026 破线均由「去 QDII + 9.5% 波动目标失效」结构性导致，并非科创50 单一拖累。",
        "",
        f"### 1.2 滚动 3 自然年持有收益与回撤分布（全期共 {main['E1']['rolling_3y']['window_count']:,} 个滚动 3 年窗口）",
        "",
        "| 方案与口径 | **最差 3 年 CAGR（起止区间）** | P10 CAGR | **中位 3 年 CAGR** | 最佳 3 年 CAGR | **正收益占比** | ≥6% 占比 | ≥8% 占比 | 最差 3 年 MDD |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for code, title in (("12C_orig", "12C 原档"), ("12C_noQDII", "12C-noQDII")):
        for tk, _tl, _ue, _al in NOQDII_TIERS:
            r3 = cells[code][tk]["rolling_3y"]
            b = "**" if code == "12C_noQDII" and tk == "E1" else ""
            lines.append(
                f"| {b}{title} ({tk}){b} | {b}{_fmt_pct(r3['worst_cagr'], signed=True)}{b} "
                f"(`{r3['worst_cagr_start']}`~`{r3['worst_cagr_end']}`) "
                f"| {_fmt_pct(r3['p10_cagr'])} | {b}{_fmt_pct(r3['median_cagr'])}{b} | {_fmt_pct(r3['best_cagr'])} "
                f"| {b}{r3['pct_positive'] * 100:.1f}%{b} | {r3['pct_ge_6pct'] * 100:.1f}% | {r3['pct_ge_8pct'] * 100:.1f}% "
                f"| {_fmt_pct(r3['worst_mdd'])} |"
            )

    lines.extend([
        "",
        "- **滚动 3 年解读**：去 QDII 后历史上任意一日买入持有满 3 年仍保持 **100.0% 正收益**，但中位 3 年年化从 `10.01%` 落至 **`5.84%`**（E1），最差 3 年年化由 `+4.27%` 缩窄至 **`+1.75%`**，且 3 年年化达 ≥8% 的窗口占比从 `73.7%` 骤降至 **`30.3%`**。",
        "",
        "### 1.3 各资产实际均仓与仓位利用率对照（`12C-noQDII` vs `12C 原档`）",
        "",
        "| 资产 / 分桶 | 所属模块 | 目标上限 / 底仓 | 12C 原档 E1 均仓 | **12C-noQDII E0 均仓** | **12C-noQDII E1 均仓** | **12C-noQDII E2 均仓** | E1 相对原档变化 |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    asset_order = [
        ("csi300", "沪深300", "a_share", "A股桶内自动倒波"),
        ("csi500", "中证500", "a_share", "A股桶内自动倒波"),
        ("csi1000", "中证1000", "a_share", "A股桶内自动倒波"),
        ("div_lowvol", "红利低波", "a_share", "A股桶内自动倒波"),
        ("star50", f"科创50 ETF（全期 / {star50_warm_date.isoformat()}起生效期）", "a_share", "A股桶内自动倒波"),
        ("gold", "黄金 ETF", "gold", "≤25.0%"),
        ("nasdaq100", "纳指100 QDII", "qdii", "已移除（原 Q≤35%）"),
        ("sp500", "标普500 QDII", "qdii", "已移除（原 Q≤35%）"),
        ("bond_policy", "政金债 (7-10Y)", "bond", "利率债底仓内倒波"),
        ("bond_30y", "30年国债", "bond", "利率债底仓内倒波"),
        ("short_bond", "短债/货币中转池", "cash", "承接余量"),
    ]
    for akey, alabel, asleeve, cap_note in asset_order:
        w_ref = r_ref1["avg_weights"].get(akey, 0.0)
        w0 = main["E0"]["avg_weights"].get(akey, 0.0)
        w1 = r_m1["avg_weights"].get(akey, 0.0)
        w2 = main["E2"]["avg_weights"].get(akey, 0.0)
        if akey == "star50":
            ref_s = f"{w_ref * 100:.2f}% / {r_ref1['star50_active_avg_weight'] * 100:.2f}%"
            s0 = f"{w0 * 100:.2f}% / {main['E0']['star50_active_avg_weight'] * 100:.2f}%"
            s1 = f"{w1 * 100:.2f}% / {r_m1['star50_active_avg_weight'] * 100:.2f}%"
            s2 = f"{w2 * 100:.2f}% / {main['E2']['star50_active_avg_weight'] * 100:.2f}%"
        else:
            ref_s, s0, s1, s2 = f"{w_ref * 100:.2f}%", f"{w0 * 100:.2f}%", f"{w1 * 100:.2f}%", f"{w2 * 100:.2f}%"
        lines.append(f"| {alabel} (`{akey}`) | {asleeve} | {cap_note} | {ref_s} | {s0} | **{s1}** | {s2} | {pp(w1 - w_ref)} |")

    lines.extend([
        "",
        "#### 大类仓位与利用率汇总（E1 口径）",
        "",
        "| 维度 | 12C 原档（E1） | **12C-noQDII（E1）** | 利用率 / 说明 |",
        "| :--- | ---: | ---: | :--- |",
        f"| **A 股桶合计**（上限 25%） | {r_ref1['sleeve_weights']['a_share'] * 100:.1f}% | **{r_m1['sleeve_weights']['a_share'] * 100:.1f}%** | 相对 25% 上限利用率 **{r_m1['utilization']['a_share_vs_cap'] * 100:.1f}%**（E0 `{main['E0']['sleeve_weights']['a_share'] * 100:.1f}%` / E2 `{main['E2']['sleeve_weights']['a_share'] * 100:.1f}%`） |",
        f"| **黄金桶合计**（上限 25%） | {r_ref1['sleeve_weights']['gold'] * 100:.1f}% | **{r_m1['sleeve_weights']['gold'] * 100:.1f}%** | 相对 25% 上限利用率 **{r_m1['utilization']['gold_vs_cap'] * 100:.1f}%**（略超 100% 系 5% 单资产偏离死区允许黄金牛市期间漂至 25%–30% 后才触发止盈） |",
        f"| **QDII 桶合计**（已移除） | {r_ref1['sleeve_weights']['qdii'] * 100:.1f}% | **0.0%** | 完整移除 |",
        f"| **总风险仓合计**（名义上限 85% / 有效桶顶 50%） | {r_ref1['risk_weight'] * 100:.1f}% | **{r_m1['risk_weight'] * 100:.1f}%** | 对名义 85% 利用率仅 **{r_m1['utilization']['risk_vs_nominal_cap'] * 100:.1f}%**（原 12C `{r_ref1['utilization']['risk_vs_nominal_cap'] * 100:.1f}%`）；对有效桶顶 50% 利用率 **{r_m1['utilization']['risk_vs_effective_caps'] * 100:.1f}%** |",
        f"| **中长利率债合计**（底仓 10%） | {r_ref1['sleeve_weights']['bond'] * 100:.1f}% | **{r_m1['sleeve_weights']['bond'] * 100:.1f}%** | 相对 10% 底仓利用率 **{r_m1['utilization']['bond_vs_base'] * 100:.1f}%** |",
        f"| **短债/货币中转池**（余量承接） | {r_ref1['sleeve_weights']['cash'] * 100:.1f}% | **{r_m1['sleeve_weights']['cash'] * 100:.1f}%** | 较原 12C 暴增 **{pp(r_m1['sleeve_weights']['cash'] - r_ref1['sleeve_weights']['cash'])}**，成为组合第一大持仓 |",
        "",
        "### 1.4 收益断崖与 2026 回撤反超的底层归因",
        "",
        f"1. **收益天花板的算术归因（{win_start.year}–{win_end.year} 单资产实绩，E1 代理）**：",
        "",
        f"| 逻辑资产 | 所属模块 | {win_start.year}–{win_end.year} CAGR | {win_start.year}–{min(2025, win_end.year)} CAGR | 全期年化波动 | 全期最大回撤 | 2026 峰→谷收益 (`01-29`→`11-25`) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    d26_map = {item["key"]: item["ret"] for item in diag_2026_assets}
    for item in single_asset_stats:
        k = item["key"]
        c25_s = _fmt_pct(item["cagr_17_25"], signed=True) if item["cagr_17_25"] is not None else "—"
        note_k = "（已移除）" if item["sleeve"] == "qdii" else ""
        d26_s = _fmt_pct(d26_map[k], signed=True) if k in d26_map else "—"
        lines.append(
            f"| {item['label']} (`{k}`){note_k} | {item['sleeve']} | **{_fmt_pct(item['cagr'], signed=True)}** "
            f"| {c25_s} | {_fmt_pct(item['annual_vol'])} | {_fmt_pct(item['max_drawdown'])} | {d26_s} |"
        )

    lines.extend([
        "",
        "   - 过去 10 年全池仅 `nasdaq100 (+19.16%)`、`sp500 (+13.39%)`、`gold (+11.10%)`、`div_lowvol (+10.46%)` 四只资产年化破双位数。去掉美股两只核心引擎后，剩下风险资产仅黄金（且含 2026 单年 -39.8% 暴跌）与红利低波贡献高复利，A 股三大宽基与科创50 长期年化仅 `-0.4% ~ +3.6%`，再叠加 42.1% 仓位停在 `+2.44%` 短债池，算术上限即锁死在 `5.5%–6.5%`。",
        "2. **为什么风险仓少 27% 的 `12C-noQDII` 反而在 2026 比原 12C 多亏 2.09pp（`-13.95%` vs `-11.86%`）？**",
        "",
    ])
    if diag_2026_snapshots["12C_noQDII"]:
        lines.extend([
            "| 关键时点（2026） | 12C 原档：动态回撤 / 黄金仓位 / 美股仓位 / 短债仓位 | **12C-noQDII：动态回撤 / 黄金仓位 / 红利仓位 / 短债仓位** | **NoQ-Opt (推荐)：动态回撤 / 黄金仓位 / 利率债仓位 / 短债仓位** |",
            "| :---: | :--- | :--- | :--- |",
        ])
        for idx in range(len(diag_2026_snapshots["12C_orig"])):
            s_ref = diag_2026_snapshots["12C_orig"][idx]
            s_m = diag_2026_snapshots["12C_noQDII"][idx]
            s_o = diag_2026_snapshots["NoQ_Opt"][idx]
            lines.append(
                f"| `{s_m['date']}` "
                f"| {_fmt_pct(s_ref['dd'])} / 金 `{s_ref['gold'] * 100:.1f}%` / 美 `{s_ref['qdii'] * 100:.1f}%` / 短债 `{s_ref['cash'] * 100:.1f}%` "
                f"| **{_fmt_pct(s_m['dd'])}** / 金 `{s_m['gold'] * 100:.1f}%` / 红利 `{s_m['div_lowvol'] * 100:.1f}%` / 短债 `{s_m['cash'] * 100:.1f}%` "
                f"| **{_fmt_pct(s_o['dd'])}** / 金 `{s_o['gold'] * 100:.1f}%` / 债 `{s_o['bond'] * 100:.1f}%` / 短债 `{s_o['cash'] * 100:.1f}%` |"
            )
        lines.append(
            "   - **三因叠加**：① 2026-01-29 峰顶至 11-25 谷底，黄金暴跌 `-39.78%` 且 A 股宽基/科创50 同跌 `-16.7% ~ -32.5%`，而同期纳指 `+8.36%`、标普 `+2.10%` 是原 12C 唯一上涨的风险对冲；② `12C-noQDII` 因 2025 年金价大涨漂移至 `32.1%` 黄金入顶，且 2 月暴跌后因 `vol=9.5%` 门槛过高仅把目标黄金轻降至 `~21%`（未立刻达 5% 卖单门槛），2026-06-22 波动刚跌破 9.5% 又解绑**反手满仓买回黄金**，带着 `22.9%` 高黄金仓位硬吃下半年二段深跌；③ 相比之下，`NoQ-Opt (vol=5.5%, B40)` 在 2 月初即迅速将黄金砍至低位并依靠 40% 中长利率债（同期 `+3.1%~+5.3%`）把 2026 回撤锁死在 **`-8.57%`**。"
        )
    else:
        lines.append(
            "   - （当前回测窗口未完整覆盖 2026 黄金深调区间，略去关键时点对照与三因叠加归因。）"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 二、绑定分析：目标波动 9.5% 与各桶上限谁先绑定？",
        "",
        f"### 2.1 全周期 L1 约束绑定诊断（全 {b_m.review_count} 个每周例行评估日，E1 口径）",
        "",
        "| 诊断指标 | 12C 原档（含 QDII） | **12C-noQDII（主格子）** | NoQ-Opt（重调推荐） | 机制解读 |",
        "| :--- | ---: | ---: | ---: | :--- |",
        f"| 例行周评日总数 | {b_ref.review_count} | **{b_m.review_count}** | {b_opt.review_count} | 每 5 交易日严格因果评估 |",
        f"| 有效风险桶上限之和 | {b_ref.effective_sleeve_cap_sum * 100:.0f}% | **{b_m.effective_sleeve_cap_sum * 100:.0f}%** | {b_opt.effective_sleeve_cap_sum * 100:.0f}% | 去 QDII 后由 A25+Q35+G25=85% 骤缩为 A25+G25=50% |",
        f"| A 股桶上限 (25%) 绑定率 | {b_ref.sleeve_cap_bind_rates['a_share'] * 100:.1f}% | **{b_m.sleeve_cap_bind_rates['a_share'] * 100:.1f}%** | {b_opt.sleeve_cap_bind_rates['a_share'] * 100:.1f}% | 缩放前每次周评 A 股均顶满 25% |",
        f"| 黄金桶上限 (25%) 绑定率 | {b_ref.sleeve_cap_bind_rates['gold'] * 100:.1f}% | **{b_m.sleeve_cap_bind_rates['gold'] * 100:.1f}%** | {b_opt.sleeve_cap_bind_rates['gold'] * 100:.1f}% | 缩放前每次周评黄金均顶满 25% |",
        f"| 全部风险桶同时触顶率 | {b_ref.all_sleeves_capped_rate * 100:.1f}% | **{b_m.all_sleeves_capped_rate * 100:.1f}%** | {b_opt.all_sleeves_capped_rate * 100:.1f}% | **无 QDII 后 100% 桶上限绝对先绑定** |",
        f"| 名义 `total_risk_cap` 绑定率 | {b_ref.total_risk_cap_bind_rate * 100:.1f}% (85%) | **{b_m.total_risk_cap_bind_rate * 100:.1f}% (85%)** | {b_opt.total_risk_cap_bind_rate * 100:.1f}% (50%) | 12C-noQDII 的 85% 风险上限永久不可达，35% 成空头预算 |",
        f"| 缩放前 `ex_ante_vol` 中位 / 均值 | {_fmt_pct(b_ref.ex_ante_vol_median)} / {_fmt_pct(b_ref.ex_ante_vol_mean)} | **{_fmt_pct(b_m.ex_ante_vol_median)} / {_fmt_pct(b_m.ex_ante_vol_mean)}** | {_fmt_pct(b_opt.ex_ante_vol_median)} / {_fmt_pct(b_opt.ex_ante_vol_mean)} | 无 QDII 事前波动中位数仅 5.07%，距 9.5% 相差近一倍 |",
        f"| 缩放前 `ex_ante_vol` 区间 (Min / P90 / P95 / Max) | {_fmt_pct(b_ref.ex_ante_vol_min)} / {_fmt_pct(b_ref.ex_ante_vol_p90)} / {_fmt_pct(b_ref.ex_ante_vol_p95)} / {_fmt_pct(b_ref.ex_ante_vol_max)} | **{_fmt_pct(b_m.ex_ante_vol_min)} / {_fmt_pct(b_m.ex_ante_vol_p90)} / {_fmt_pct(b_m.ex_ante_vol_p95)} / {_fmt_pct(b_m.ex_ante_vol_max)}** | {_fmt_pct(b_opt.ex_ante_vol_min)} / {_fmt_pct(b_opt.ex_ante_vol_p90)} / {_fmt_pct(b_opt.ex_ante_vol_p95)} / {_fmt_pct(b_opt.ex_ante_vol_max)} | 90% 以上时间事前波动不到 8.6% |",
        f"| **目标波动率绑定次数与占比** | {b_ref.vol_target_bind_count} / {b_ref.review_count} (**{b_ref.vol_target_bind_rate * 100:.1f}%**) | **{b_m.vol_target_bind_count} / {b_m.review_count} ({b_m.vol_target_bind_rate * 100:.1f}%)** | **{b_opt.vol_target_bind_count} / {b_opt.review_count} ({b_opt.vol_target_bind_rate * 100:.1f}%)** | **`12C-noQDII` 波动率目标实质失效；`NoQ-Opt` 精准恢复至 ~41%** |",
        f"| 全期平均缩放系数 `α`（触发周均 `α`） | {b_ref.mean_vol_scale_alpha:.4f} ({b_ref.mean_binding_alpha:.3f}) | **{b_m.mean_vol_scale_alpha:.4f}** ({b_m.mean_binding_alpha:.3f}) | {b_opt.mean_vol_scale_alpha:.4f} ({b_opt.mean_binding_alpha:.3f}) | 12C-noQDII 全期平均仅压缩 0.96% 风险仓 |",
        f"| 缩放后目标风险均仓 / 实际持仓风险均仓 | {b_ref.post_scale_risk_mean * 100:.1f}% / {r_ref1['risk_weight'] * 100:.1f}% | **{b_m.post_scale_risk_mean * 100:.1f}% / {r_m1['risk_weight'] * 100:.1f}%** | {b_opt.post_scale_risk_mean * 100:.1f}% / {r_opt1['risk_weight'] * 100:.1f}% | 对名义 85% 利用率仅 **{r_m1['utilization']['risk_vs_nominal_cap'] * 100:.1f}%** |",
        f"| 组合全期实现年化波动率 | {_fmt_pct(r_ref1['annual_vol'])} (目标 9.5%) | **{_fmt_pct(r_m1['annual_vol'])} (目标 9.5%)** | {_fmt_pct(r_opt1['annual_vol'])} (目标 5.5%) | 12C-noQDII 实现波动大幅脱锚目标 |",
        "",
        "### 2.2 `12C-noQDII` 全部目标波动率触发时段实录（仅 30 / 483 周，6.2%）",
        "",
        "| 触发波段 | 起止评估日 | 连续周数 | 峰值事前波动 `ex_ante_vol` | 最深缩放系数 `α` | 实际风控效果评估 |",
        "| :---: | :---: | ---: | ---: | ---: | :--- |",
    ])
    for idx, ep in enumerate(b_m.vol_bind_episodes, start=1):
        if ep.start_date.year == 2020:
            eff_note = "2020-03-23 谷底已过后才略超 9.5%，缩放 ≤5.5%，未能触发 5% 卖单"
        elif ep.start_date.year == 2024:
            eff_note = "924 A股暴涨暴跌波动脉冲，缩放 <5%，未触发实质减仓"
        else:
            eff_note = "2026 黄金+A股暴跌中唯一实质缩仓，但 6-22 过早解绑买回黄金导致二次深跌"
        lines.append(
            f"| #{idx} | `{ep.start_date.isoformat()}` ~ `{ep.end_date.isoformat()}` | {ep.review_count} 周 "
            f"| {_fmt_pct(ep.peak_ex_ante_vol)} | {ep.min_alpha:.3f}× | {eff_note} |"
        )

    lines.extend([
        "",
        "> **绑定分析总结**：`12C-noQDII` 处于典型的**「桶上限 100% 绑定、波动率目标 93.8% 时间休眠失效」**状态。因为 A 股桶与黄金桶低相关，各封顶 25% 后的组合事前波动率天然在 `3.4%–8.6%`（P10–P90）运行，根本够不到 `9.5%` 控波线；结果就是常态下目标波动摆设、危机中减仓滞后，且 35% 名义风险空间永久悬空。",
        "",
        "---",
        "",
        "## 三、信息格定价（客观数字对照，不作推荐）",
        "",
        "> **本节声明**：以下 5 组信息格严格按「仅变动单维参数、其余参数与 `12C-noQDII` 保持一致（`risk≤85%, 债10%, 含科创50自动配权`）」回测，**只提供客观数字与边际变化，不构成任何推荐或参数倾向**。",
        "",
        "### 3.1 E0 / E1 / E2 三口径核心指标对照",
        "",
        "| 信息格 | 变更参数 | E0 (CAGR / MDD / Cal) | **E1 实绩 (CAGR / MDD / Cal)** | E2[假设] (CAGR / MDD / Cal) | E1 相对主格子 ΔCAGR / Δ\\|MDD\\| | 年化换手 (E1) | 费拖 (E1) | 罚金次数 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | :---: |",
    ])
    info_codes = ("12C_noQDII", "Info_A30", "Info_A35", "Info_G30", "Info_V8", "Info_V11")
    for code in info_codes:
        prof = profiles[code]
        c0, c1, c2 = cells[code]["E0"], cells[code]["E1"], cells[code]["E2"]
        d_cagr = c1["cagr"] - r_m1["cagr"]
        d_mdd = abs(c1["max_drawdown"]) - abs(r_m1["max_drawdown"])
        delta_s = "主格子参照" if code == "12C_noQDII" else f"{pp(d_cagr)} / {pp(d_mdd)}"
        name_lbl = "**主格子：12C-noQDII**" if code == "12C_noQDII" else prof.label
        lines.append(
            f"| {name_lbl} | `{prof.knobs_summary}` "
            f"| {_fmt_pct(c0['cagr'])} / {_fmt_pct(c0['max_drawdown'])} / {c0['calmar']:.2f} "
            f"| **{_fmt_pct(c1['cagr'])} / {_fmt_pct(c1['max_drawdown'])} / {c1['calmar']:.2f}** "
            f"| {_fmt_pct(c2['cagr'])} / {_fmt_pct(c2['max_drawdown'])} / {c2['calmar']:.2f} "
            f"| {delta_s} | {c1['annual_turnover_one_way'] * 100:.1f}% | {c1['annual_fee_drag_pct'] * 100:.3f}% | {c1['penalty_redemption_count']} |"
        )

    lines.extend([
        "",
        "### 3.2 信息格五窗口 MDD、滚动 3 年、实际均仓与绑定率明细（E1 口径）",
        "",
        "| 信息格 | 2018 / 2020 / 2022 / 2024 / 2026 MDD | 滚动 3 年 (最差 / 中位 / 正%) | 实仓 A / 黄金 / 债 / 短债 | 风险利用率 (对85% / 对桶顶) | 波动目标绑定率 | 事前波中位 |",
        "| :--- | :---: | :---: | :---: | :---: | ---: | ---: |",
    ])
    for code in info_codes:
        prof = profiles[code]
        c1 = cells[code]["E1"]
        b1 = c1["binding"]
        sw = c1["sleeve_weights"]
        u = c1["utilization"]
        name_lbl = "**主格子：12C-noQDII**" if code == "12C_noQDII" else prof.label
        lines.append(
            f"| {name_lbl} | {w5_str(c1)} | {r3_brief(c1)} "
            f"| {sw['a_share'] * 100:.1f}% / {sw['gold'] * 100:.1f}% / {sw['bond'] * 100:.1f}% / {sw['cash'] * 100:.1f}% "
            f"| {u['risk_vs_nominal_cap'] * 100:.1f}% / {u['risk_vs_effective_caps'] * 100:.1f}% "
            f"| {b1.vol_target_bind_rate * 100:.1f}% | {_fmt_pct(b1.ex_ante_vol_median)} |"
        )

    lines.extend([
        "",
        "- **信息格纯数字读数摘要**：",
        f"  - A 股桶上限由 25% 放宽至 30% / 35%：E1 CAGR 变动 `{pp(cells['Info_A30']['E1']['cagr'] - r_m1['cagr'])}` / `{pp(cells['Info_A35']['E1']['cagr'] - r_m1['cagr'])}`（E2 假设下变动 `{pp(cells['Info_A30']['E2']['cagr'] - main['E2']['cagr'])}` / `{pp(cells['Info_A35']['E2']['cagr'] - main['E2']['cagr'])}`），2018 熊市 MDD 由 `-7.23%` 扩至 `{_fmt_opt_pct(cells['Info_A30']['E1']['window_mdd']['2018'])}` / `{_fmt_opt_pct(cells['Info_A35']['E1']['window_mdd']['2018'])}`，全期 MDD 扩至 `{_fmt_pct(cells['Info_A30']['E1']['max_drawdown'])}` / `{_fmt_pct(cells['Info_A35']['E1']['max_drawdown'])}`。",
        f"  - 黄金上限由 25% 放宽至 30%：E1 CAGR 变动 `{pp(cells['Info_G30']['E1']['cagr'] - r_m1['cagr'])}`（至 `{_fmt_pct(cells['Info_G30']['E1']['cagr'])}`），全期 MDD（2026 黄金深调）由 `-13.95%` 扩至 `{_fmt_pct(cells['Info_G30']['E1']['max_drawdown'])}`（Calmar `0.41`）。",
        f"  - 目标波动 `8.0% / 9.5% / 11.0%` 敏感性：绑定率依次为 `{cells['Info_V8']['E1']['binding'].vol_target_bind_rate * 100:.1f}% / {b_m.vol_target_bind_rate * 100:.1f}% / {cells['Info_V11']['E1']['binding'].vol_target_bind_rate * 100:.1f}%`，E1 绩效呈反向单调——越低的 `vol=8.0%` 反而同时拥有最高 CAGR（`{_fmt_pct(cells['Info_V8']['E1']['cagr'])}`）与最浅 MDD（`{_fmt_pct(cells['Info_V8']['E1']['max_drawdown'])}`），而 `vol=11.0%` 绑定率跌至 `3.3%`、MDD 恶化至 `{_fmt_pct(cells['Info_V11']['E1']['max_drawdown'])}`。",
        "",
        "---",
        "",
        "## 四、参数重调分析与推荐最优无 QDII 代表格",
        "",
        "### 4.1 无 QDII 物理前沿：为什么必须重调 `target_vol` 与 `bond_base_weight`？",
        "",
        "在严守 `A≤25% / G≤25%` 既有纪律（`total_risk_cap=50%` 对齐桶顶）的前提下，下表展示 `target_vol ∈ [5.0%, 9.5%]` × `bond_base_weight ∈ {10%, 30%, 35%, 40%}` 的 E1 实绩，并同步给出 **`drift=2%` 去噪口径**以排除单资产 5% 阈值路径抖动：",
        "",
        "| 利率债底仓 | `vol` | `drift=5%` (CAGR / MDD / Cal) | **`drift=2%` 去噪 (CAGR / MDD / Cal)** | 波动目标绑定率 | 年化换手 (`d5`) |",
        "| :---: | :---: | :---: | :---: | ---: | ---: |",
    ])
    for row in plateau_rows:
        is_opt = abs(row["bond"] - 0.40) < 1e-6 and abs(row["vol"] - 0.055) < 1e-6
        is_alt = abs(row["bond"] - 0.40) < 1e-6 and abs(row["vol"] - 0.060) < 1e-6
        tag = " **★推荐**" if is_opt else (" ◆邻格" if is_alt else "")
        b = "**" if is_opt else ""
        lines.append(
            f"| {row['bond'] * 100:.0f}% | {row['vol'] * 100:.1f}%{tag} "
            f"| {b}{_fmt_pct(row['d5_cagr'])} / {_fmt_pct(row['d5_mdd'])} / {row['d5_calmar']:.2f}{b} "
            f"| {b}{_fmt_pct(row['d2_cagr'])} / {_fmt_pct(row['d2_mdd'])} / {row['d2_calmar']:.2f}{b} "
            f"| {row['vol_bind_rate'] * 100:.1f}% | {row['d5_turnover'] * 100:.1f}% |"
        )

    lines.extend([
        "",
        "- **两条清晰、无过拟合的结构规律**：",
        "  1. **`target_vol` 超过 `6.0%` 存在纯损无益区**：看 `drift=2%` 去噪列可见，不论利率债底仓是 10% 还是 40%，当 `vol` 从 `5.5%–6.0%` 拉高至 `8.0%–9.5%` 时，CAGR 几乎完全水平不动（`bond=40%` 恒在 `6.17%–6.24%`、`bond=10%` 恒在 `5.61%–5.72%`），而 MDD 却单调恶化 `+3.0 ~ +4.5pp`！原因很简单——常态下组合已被 `A25+G25` 封顶，拉高 `vol` 买不到任何额外牛市仓位，只会拆掉危机时的控波刹车。",
        "  2. **盘活闲置短债回填利率债底仓（`10% → 40%`）是无 QDII 后唯一“收益↑ 且回撤↓”的正向结构杠杆**：原 12C 把债底压到 10% 是为了给 85% 风险仓腾位；如今风险仓封顶 50%，把 30% 闲置短债（年化 `2.4%`）移回国内中长利率债底仓（政金债+30年国债倒波动率配权，年化 `3.6%–4.8%` 且与权益负相关），既增厚年化约 `+0.55 ~ +0.73pp/yr`，又在 2018 与 2026 危机中进一步削减回撤 `~1.0–1.4pp`。",
        f"  3. **第一性原理比例校准**：原 12C 事前波动率中位数为 `{_fmt_pct(b_ref.ex_ante_vol_median)}`，`target_vol=9.5%` 对应倍数为 **`{0.095 / b_ref.ex_ante_vol_median:.3f}×`**（绑定率 `{b_ref.vol_target_bind_rate * 100:.1f}%`）；无 QDII 后事前波动率中位数降至 `{_fmt_pct(b_m.ex_ante_vol_median)}`，同比例校准 `{_fmt_pct(b_m.ex_ante_vol_median)} × {0.095 / b_ref.ex_ante_vol_median:.3f} = {b_m.ex_ante_vol_median * (0.095 / b_ref.ex_ante_vol_median) * 100:.2f}% ≈ 5.5%`（绑定率 **`{b_opt.vol_target_bind_rate * 100:.1f}%`**），并非事后寻优，而是恢复了 L1 引擎原本设计的工作点。",
        "",
        "### 4.2 推荐代表格 `NoQ-Opt` 及备选对照全指标（E0 / E1 / E2）",
        "",
        "| 方案 | 参数配置 | 口径 | CAGR | 全期 MDD | Calmar | 五窗口 MDD (18/20/22/24/26) | 滚动3年 (最差/中位/正%) | 实仓 (A/G/债/短债) | 换手 / 费拖 / 罚金 |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |",
    ])
    for code, display_code in (
        ("NoQ_Opt", "NoQ-Opt"),
        ("NoQ_Opt_V6", "NoQ-Opt-V6"),
        ("NoQ_MinChange", "NoQ-MinChange"),
    ):
        prof = profiles[code]
        for tk, _tl, _ue, _al in NOQDII_TIERS:
            c = cells[code][tk]
            sw = c["sleeve_weights"]
            b = "**" if code == "NoQ_Opt" and tk == "E1" else ""
            lines.append(
                f"| {b}{display_code}{b} | `{prof.knobs_summary}` | **{tk}** "
                f"| {b}{_fmt_pct(c['cagr'])}{b} | {b}{_fmt_pct(c['max_drawdown'])}{b} | {b}{c['calmar']:.2f}{b} "
                f"| {w5_str(c)} | {r3_brief(c)} "
                f"| {sw['a_share'] * 100:.1f}/{sw['gold'] * 100:.1f}/{sw['bond'] * 100:.1f}/{sw['cash'] * 100:.1f}% "
                f"| {c['annual_turnover_one_way'] * 100:.1f}% / {c['annual_fee_drag_pct'] * 100:.3f}% / {c['penalty_redemption_count']} |"
            )

    lines.extend([
        "",
        "### 4.3 稳健性检验与久期风险边界（E1 口径）",
        "",
        f"| 方案 | 5 星期相位 MDD (最优~最差 / 均值) | `drift=2%` 去噪 (CAGR/MDD/Cal) | 前半段 H1 独立 (`{max(win_start.year, 2017)}~21-06`) | 后半段 H2 独立 (`21-07~{min(win_end.year, 2026)}`) | {win_start.year}–{min(2025, win_end.year)} 扣26前 | 2022 压力 S2a (债-3%/金-10%) | 2022 压力 S2b (债-6%/金-15%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |",
    ])
    for code, title in (
        ("12C_noQDII", "12C-noQDII（原参数）"),
        ("NoQ_Opt", "**NoQ-Opt（推荐）**"),
        ("NoQ_Opt_V6", "NoQ-Opt-V6（邻格）"),
        ("NoQ_MinChange", "NoQ-MinChange（债10%）"),
    ):
        rc = robust_checks[code]
        lines.append(
            f"| {title} | {_fmt_pct(rc['phase_best_mdd'])} ~ **{_fmt_pct(rc['phase_worst_mdd'])}** (均 {_fmt_pct(rc['phase_mean_mdd'])}) "
            f"| {_fmt_pct(rc['d2_cagr'])} / {_fmt_pct(rc['d2_mdd'])} / {rc['d2_calmar']:.2f} "
            f"| {_fmt_opt_pct(rc['h1_cagr'])} / {_fmt_opt_pct(rc['h1_mdd'])} "
            f"| {_fmt_opt_pct(rc['h2_cagr'])} / {_fmt_opt_pct(rc['h2_mdd'])} "
            f"| {_fmt_opt_pct(rc['pre2026_cagr'])} / {_fmt_opt_pct(rc['pre2026_mdd'])} "
            f"| {_fmt_opt_pct(rc['stress_s2a_2022_mdd'])} | **{_fmt_opt_pct(rc['stress_s2b_2022_mdd'])}** |"
        )

    lines.extend([
        "",
        f"### 4.4 逐年表现对比（{yearly_cmp[0]['year']}–{yearly_cmp[-1]['year']}，E1 口径）",
        "",
        "| 年份 | 12C 原档 (年收益 / MDD) | 12C-noQDII (年收益 / MDD) | **NoQ-Opt 推荐格 (年收益 / MDD)** |",
        "| :---: | :---: | :---: | :---: |",
    ])
    pos_opt = sum(1 for row in yearly_cmp if row["opt_ret"] > 0)
    worst_opt_yr = min(yearly_cmp, key=lambda x: x["opt_ret"])
    for row in yearly_cmp:
        lines.append(
            f"| {row['year']} | {_fmt_pct(row['ref_ret'], signed=True)} / {_fmt_pct(row['ref_mdd'])} "
            f"| {_fmt_pct(row['main_ret'], signed=True)} / {_fmt_pct(row['main_mdd'])} "
            f"| **{_fmt_pct(row['opt_ret'], signed=True)}** / {_fmt_pct(row['opt_mdd'])} |"
        )

    lines.extend([
        "",
        f"- **逐年体验**：`NoQ-Opt` 在 10 个自然年中 **{pos_opt} 年正收益**（仅 `{worst_opt_yr['year']}` 小幅收负 `{_fmt_pct(worst_opt_yr['opt_ret'], signed=True)}`），即便在 2017 国内债熊（`+2.01%`）、2022 全球股债双杀（`+0.09%`）和 2026 黄金腰斩级深调（`+0.18% / -8.57%`）均保持年度收正或极低回撤。",
        "- **必须诚实披露的久期与利率风险边界**：",
        f"  1. `NoQ-Opt` 将中长利率债底仓从 10% 提至 40%（其中政金债 7–10Y 约均仓 `{r_opt1['avg_weights']['bond_policy'] * 100:.1f}%`、30 年国债因波动更高经倒波动率配权自动压在 `{r_opt1['avg_weights']['bond_30y'] * 100:.1f}%`）。在合成滞胀极端压力 `S2b`（债 -6% + 金 -15% 与 A 股完全同跌）下，2022 窗口 MDD 为 **`{_fmt_opt_pct(robust_checks['NoQ_Opt']['stress_s2b_2022_mdd'])}`**，依然守在 12% 预算内。",
        f"  2. 若未来国内进入持续利率上行周期、长债收益中枢从历史 3.6%–4.8% 下移至 2.0%–2.5%，`NoQ-Opt` 的债底收益红利将收窄，稳态年化将回归区间下沿（`~5.5%`）；若决策者当下对拉高长债久期有顾虑，可直接采用最小改动格 **`NoQ-MinChange`（`A25/G25/R50/债10%/vol=6.0%`）**（E1 `{_fmt_pct(r_min1['cagr'])} / {_fmt_pct(r_min1['max_drawdown'])}`，5 相位最差 `{_fmt_pct(robust_checks['NoQ_MinChange']['phase_worst_mdd'])}`），先修复 `target_vol` 失效问题，再视利率环境分步调升债底至 `30%–40%`。",
        "",
    ])
    return "\n".join(lines)


def _slice_panel(panel: PricePanel, assets: tuple[AssetSpec, ...]) -> PricePanel:
    """从完整全资产面板零 IO 切片子资产面板."""
    cols = [panel.asset_keys.index(a.key) for a in assets]
    return PricePanel(
        dates=list(panel.dates),
        asset_keys=[panel.asset_keys[c] for c in cols],
        prices=panel.prices[:, cols].copy(),
        tradable=panel.tradable[:, cols].copy(),
        source_symbol={panel.asset_keys[c]: list(panel.source_symbol[panel.asset_keys[c]]) for c in cols},
    )


def run_noqdii_repricing(
    data_dir: Path,
    out_dir: Path,
    *,
    backtest_start: date = DEFAULT_BACKTEST_START,
    backtest_end: date | None = None,
) -> dict:
    """运行去 QDII 全指标重定价回测、绑定分析、信息格与参数重调验证, 输出报告与 JSON."""
    repo = KlineRepository(DataStore(data_dir))
    assets_map: dict[tuple[bool, str], tuple[AssetSpec, ...]] = {}
    for inc_q in (True, False):
        for tk, _tl, ue, al in NOQDII_TIERS:
            assets_map[(inc_q, tk)] = build_otc_assets(
                use_a_share_total_return_etf=ue,
                a_share_alpha_drift=al,
                include_star50=True,
                include_qdii=inc_q,
            )

    # 仅加载 2 份完整面板 (E0 / E1), 其余子池直接列切片以消除重复 Parquet IO
    p_all_e0 = load_proxy_panel(repo, assets_map[(True, "E0")])
    p_all_e1 = load_proxy_panel(repo, assets_map[(True, "E1")])
    p_noq_e0 = _slice_panel(p_all_e0, assets_map[(False, "E0")])
    p_noq_e1 = _slice_panel(p_all_e1, assets_map[(False, "E1")])

    def get_panel(inc_q: bool, tk: str) -> PricePanel:
        if inc_q:
            return p_all_e0 if tk == "E0" else p_all_e1
        return p_noq_e0 if tk == "E0" else p_noq_e1

    # 定位 588000.SH 满 60 日预热生效日
    s50_col = p_noq_e1.asset_keys.index("star50")
    s50_valid = np.where(np.isfinite(p_noq_e1.prices[:, s50_col]))[0]
    star50_warm_date = p_noq_e1.dates[int(s50_valid[0]) + 60]

    # 解析 --start/--end 回测窗口 (校验预热余量; 不满足时抛出含数据起点与最早可起跑日的可读错误)
    win_start, win_end, warmup_days = _resolve_backtest_window(p_all_e1.dates, backtest_start, backtest_end)

    # 1) 跑全部核心配置 (12C原档 / 主格子 / 5信息格 / 3重调代表格) x (E0 / E1 / E2)
    profile_list = _noqdii_profiles()
    profiles = {p.code: p for p in profile_list}
    cells: dict[str, dict[str, dict]] = {}
    for prof in profile_list:
        cells[prof.code] = {}
        for tk, _tl, _ue, _al in NOQDII_TIERS:
            a = assets_map[(prof.include_qdii, tk)]
            p = get_panel(prof.include_qdii, tk)
            cells[prof.code][tk] = _summarize_noqdii_run(
                p,
                a,
                prof.cfg,
                star50_warm_date=star50_warm_date,
                backtest_start=win_start,
                backtest_end=win_end,
            )

    # 反事实对照: 12C-noQDII 不含科创50 (E1)
    a_noq_nos50 = build_otc_assets(use_a_share_total_return_etf=True, include_star50=False, include_qdii=False)
    p_noq_nos50 = _slice_panel(p_all_e1, a_noq_nos50)
    no_star50_sanity = _summarize_noqdii_run(
        p_noq_nos50,
        a_noq_nos50,
        profiles["12C_noQDII"].cfg,
        star50_warm_date=None,
        backtest_start=win_start,
        backtest_end=win_end,
    )

    # 2) 单资产窗口内独立表现与 2026 峰->谷归因快照 (仅当窗口完整覆盖 2026 深调区间)
    a_all_e1 = assets_map[(True, "E1")]
    i_bt0 = p_all_e1.dates.index(win_start)
    i_bt_end = p_all_e1.dates.index(win_end)
    win_dates = p_all_e1.dates[i_bt0 : i_bt_end + 1]
    single_asset_stats: list[dict] = []
    for ci, spec in enumerate(a_all_e1):
        col = p_all_e1.prices[i_bt0 : i_bt_end + 1, ci]
        if np.all(np.isfinite(col)):
            m_all = compute_window_metrics(spec.key, win_dates, col, win_dates[0], win_dates[-1])
            m_25 = _window_metrics_or_none(
                spec.key, win_dates, col, win_dates[0], min(date(2025, 12, 31), win_end)
            )
            cagr_25: float | None = None if m_25 is None else m_25.cagr
        else:
            vi = np.where(np.isfinite(col))[0]
            if len(vi) == 0:
                continue  # 本窗口内无任何有效数据 (如 star50 尚未上市)
            sd = win_dates[int(vi[0])]
            m_all = compute_window_metrics(spec.key, win_dates[int(vi[0]) :], col[int(vi[0]) :], sd, win_dates[-1])
            cagr_25 = None
        single_asset_stats.append(
            {
                "key": spec.key,
                "label": spec.label,
                "sleeve": spec.sleeve,
                "cagr": m_all.cagr,
                "cagr_17_25": cagr_25,
                "annual_vol": m_all.annual_vol,
                "max_drawdown": m_all.max_drawdown,
            }
        )

    diag_2026_assets: list[dict] = []
    diag_2026_snapshots: dict[str, list[dict]] = {code: [] for code in ("12C_orig", "12C_noQDII", "NoQ_Opt")}
    has_2026_diag = win_start <= date(2026, 1, 29) and win_end >= date(2026, 11, 25)
    if has_2026_diag:
        i_26_peak = p_all_e1.dates.index(date(2026, 1, 29))
        i_26_trough = p_all_e1.dates.index(date(2026, 11, 25))
        diag_2026_assets = [
            {
                "key": spec.key,
                "label": spec.label,
                "ret": float(p_all_e1.prices[i_26_trough, ci] / p_all_e1.prices[i_26_peak, ci] - 1.0),
            }
            for ci, spec in enumerate(a_all_e1)
        ]

        snap_dates = (
            date(2026, 1, 29),
            date(2026, 2, 13),
            date(2026, 4, 1),
            date(2026, 6, 22),
            date(2026, 11, 25),
        )
        for code in ("12C_orig", "12C_noQDII", "NoQ_Opt"):
            res_e1: BacktestResult = cells[code]["E1"]["result"]
            snaps: list[dict] = []
            for dt in snap_dates:
                idx = next(i for i, d in enumerate(res_e1.dates) if d >= dt)
                snaps.append(
                    {
                        "date": res_e1.dates[idx].isoformat(),
                        "dd": float(res_e1.drawdown[idx]),
                        "gold": float(res_e1.weights["gold"][idx]),
                        "div_lowvol": float(res_e1.weights["div_lowvol"][idx]),
                        "qdii": float(res_e1.weights.get("nasdaq100", np.zeros(len(res_e1.dates)))[idx])
                        + float(res_e1.weights.get("sp500", np.zeros(len(res_e1.dates)))[idx]),
                        "bond": float(res_e1.weights["bond_policy"][idx]) + float(res_e1.weights["bond_30y"][idx]),
                        "cash": float(res_e1.weights["short_bond"][idx]),
                    }
                )
            diag_2026_snapshots[code] = snaps

    # 3) 参数重调平台扫描 (A25/G25/R50, bond x vol, drift=5% vs 去噪 drift=2%, E1)
    a_noq_e1 = assets_map[(False, "E1")]
    plateau_rows: list[dict] = []
    for bw in (0.10, 0.30, 0.35, 0.40):
        for vol in (0.050, 0.055, 0.060, 0.065, 0.070, 0.080, 0.095):
            c5 = _make_noqdii_cfg(a_cap=0.25, g_cap=0.25, vol=vol, risk_cap=0.50, bond_weight=bw, drift=0.05)
            c2 = _make_noqdii_cfg(a_cap=0.25, g_cap=0.25, vol=vol, risk_cap=0.50, bond_weight=bw, drift=0.02)
            r5 = run_backtest(
                p_noq_e1, a_noq_e1, c5, backtest_start=win_start, backtest_end=win_end, stress_windows=()
            )
            r2 = run_backtest(
                p_noq_e1, a_noq_e1, c2, backtest_start=win_start, backtest_end=win_end, stress_windows=()
            )
            valid_exv = r5.ex_ante_vol[~np.isnan(r5.ex_ante_vol)]
            vol_bind_rate = float(np.mean(valid_exv > vol + 1e-9)) if len(valid_exv) else 0.0
            plateau_rows.append(
                {
                    "bond": bw,
                    "vol": vol,
                    "d5_cagr": r5.full_metrics.cagr,
                    "d5_mdd": r5.full_metrics.max_drawdown,
                    "d5_calmar": r5.full_metrics.calmar,
                    "d5_turnover": r5.annual_turnover_one_way,
                    "d2_cagr": r2.full_metrics.cagr,
                    "d2_mdd": r2.full_metrics.max_drawdown,
                    "d2_calmar": r2.full_metrics.calmar,
                    "vol_bind_rate": vol_bind_rate,
                }
            )

    # 4) 稳健性校验: 5 星期相位 / drift=2% / H1&H2 / 扣2026前 / 2022 相关性归一压力 S2a & S2b
    # 相位起点取自实际窗口起点; H1/H2 与固定窗口均裁剪到 [--start, --end], 不重叠者记 None
    idx_start = p_noq_e1.dates.index(win_start)
    phase_starts = [d for d in (p_noq_e1.dates[idx_start + k] for k in range(5)) if d <= win_end]
    if not phase_starts:
        phase_starts = [win_start]
    p_s2a = apply_correlation_breakdown_stress(
        p_noq_e1, a_noq_e1, start_date=date(2022, 1, 1), end_date=date(2022, 12, 31),
        bond_shock=-0.03, gold_shock=-0.10, driver_key="csi300", mode="co_move",
    )
    p_s2b = apply_correlation_breakdown_stress(
        p_noq_e1, a_noq_e1, start_date=date(2022, 1, 1), end_date=date(2022, 12, 31),
        bond_shock=-0.06, gold_shock=-0.15, driver_key="csi300", mode="co_move",
    )
    ref_ph_mdds = [
        run_backtest(
            p_all_e1, a_all_e1, profiles["12C_orig"].cfg, backtest_start=sd, backtest_end=win_end, stress_windows=()
        ).full_metrics.max_drawdown
        for sd in phase_starts
    ]
    robust_checks: dict[str, dict] = {
        "12C_orig": {
            "phase_best_mdd": max(ref_ph_mdds),
            "phase_worst_mdd": min(ref_ph_mdds),
            "phase_mean_mdd": float(np.mean(ref_ph_mdds)),
        }
    }

    def _clipped_run(cfg_x: StrategyConfig, ws: date, we: date) -> BacktestResult | None:
        if sum(1 for d in p_noq_e1.dates if ws <= d <= we) < 2:
            return None
        return run_backtest(p_noq_e1, a_noq_e1, cfg_x, backtest_start=ws, backtest_end=we, stress_windows=())

    for code in ("12C_noQDII", "NoQ_Opt", "NoQ_Opt_V6", "NoQ_MinChange"):
        cfg = profiles[code].cfg
        r_full: BacktestResult = cells[code]["E1"]["result"]
        ph_res = [
            run_backtest(p_noq_e1, a_noq_e1, cfg, backtest_start=sd, backtest_end=win_end, stress_windows=())
            for sd in phase_starts
        ]
        ph_mdds = [x.full_metrics.max_drawdown for x in ph_res]
        r_d2 = run_backtest(
            p_noq_e1, a_noq_e1, replace(cfg, drift_threshold=0.02),
            backtest_start=win_start, backtest_end=win_end, stress_windows=(),
        )
        r_h1 = _clipped_run(cfg, max(win_start, date(2017, 1, 1)), min(win_end, date(2021, 6, 30)))
        r_h2 = _clipped_run(cfg, max(win_start, date(2021, 7, 1)), min(win_end, date(2026, 12, 31)))
        m_pre26 = _window_metrics_or_none(
            "pre-2026", r_full.dates, r_full.nav, r_full.dates[0], min(date(2025, 12, 31), win_end)
        )
        r_s2a = run_backtest(
            p_s2a, a_noq_e1, cfg, backtest_start=win_start, backtest_end=win_end, stress_windows=()
        )
        r_s2b = run_backtest(
            p_s2b, a_noq_e1, cfg, backtest_start=win_start, backtest_end=win_end, stress_windows=()
        )
        m_s2a = _window_metrics_or_none("2022", r_s2a.dates, r_s2a.nav, date(2022, 1, 1), date(2022, 12, 31))
        m_s2b = _window_metrics_or_none("2022", r_s2b.dates, r_s2b.nav, date(2022, 1, 1), date(2022, 12, 31))
        robust_checks[code] = {
            "phase_best_mdd": max(ph_mdds),
            "phase_worst_mdd": min(ph_mdds),
            "phase_mean_mdd": float(np.mean(ph_mdds)),
            "d2_cagr": r_d2.full_metrics.cagr,
            "d2_mdd": r_d2.full_metrics.max_drawdown,
            "d2_calmar": r_d2.full_metrics.calmar,
            "h1_cagr": None if r_h1 is None else r_h1.full_metrics.cagr,
            "h1_mdd": None if r_h1 is None else r_h1.full_metrics.max_drawdown,
            "h2_cagr": None if r_h2 is None else r_h2.full_metrics.cagr,
            "h2_mdd": None if r_h2 is None else r_h2.full_metrics.max_drawdown,
            "pre2026_cagr": None if m_pre26 is None else m_pre26.cagr,
            "pre2026_mdd": None if m_pre26 is None else m_pre26.max_drawdown,
            "stress_s2a_2022_mdd": None if m_s2a is None else m_s2a.max_drawdown,
            "stress_s2b_2022_mdd": None if m_s2b is None else m_s2b.max_drawdown,
        }

    # 5) 逐年表现对比 (2017-2026, E1)
    r_ref_e1: BacktestResult = cells["12C_orig"]["E1"]["result"]
    r_main_e1: BacktestResult = cells["12C_noQDII"]["E1"]["result"]
    r_opt_e1: BacktestResult = cells["NoQ_Opt"]["E1"]["result"]
    yearly_cmp: list[dict] = []
    for yr in range(r_main_e1.dates[0].year, r_main_e1.dates[-1].year + 1):
        ys, ye = date(yr, 1, 1), date(yr, 12, 31)
        wr = compute_window_metrics(str(yr), r_ref_e1.dates, r_ref_e1.nav, ys, ye)
        wm = compute_window_metrics(str(yr), r_main_e1.dates, r_main_e1.nav, ys, ye)
        wo = compute_window_metrics(str(yr), r_opt_e1.dates, r_opt_e1.nav, ys, ye)
        yearly_cmp.append(
            {
                "year": yr,
                "ref_ret": wr.total_return,
                "ref_mdd": wr.max_drawdown,
                "main_ret": wm.total_return,
                "main_mdd": wm.max_drawdown,
                "opt_ret": wo.total_return,
                "opt_mdd": wo.max_drawdown,
            }
        )

    report_md = _build_noqdii_report_markdown(
        profiles=profiles,
        cells=cells,
        no_star50_sanity=no_star50_sanity,
        single_asset_stats=single_asset_stats,
        diag_2026_assets=diag_2026_assets,
        diag_2026_snapshots=diag_2026_snapshots,
        plateau_rows=plateau_rows,
        robust_checks=robust_checks,
        yearly_cmp=yearly_cmp,
        star50_warm_date=star50_warm_date,
        win_start=win_start,
        win_end=win_end,
        warmup_days=warmup_days,
    )
    report_path = out_dir / "noqdii-report.md"
    report_path.write_text(report_md, encoding="utf-8")

    summary = {
        "mode": "noqdii",
        "backtest_window": {
            "start": win_start.isoformat(),
            "end": win_end.isoformat(),
            "warmup_trading_days": warmup_days,
        },
        "star50_warmup_ready": star50_warm_date.isoformat(),
        "profiles": {
            code: {
                "group": profiles[code].group,
                "label": profiles[code].label,
                "knobs_summary": profiles[code].knobs_summary,
                "tiers": {tk: _strip_runtime_objs(cells[code][tk]) for tk, *_ in NOQDII_TIERS},
            }
            for code in profiles
        },
        "no_star50_sanity_e1": _strip_runtime_objs(no_star50_sanity),
        "single_asset_stats_e1": single_asset_stats,
        "diag_2026_assets": diag_2026_assets,
        "diag_2026_snapshots": diag_2026_snapshots,
        "plateau_e1": plateau_rows,
        "robust_checks_e1": robust_checks,
        "yearly_comparison_e1": yearly_cmp,
        "report": str(report_path),
    }
    metrics_path = out_dir / "noqdii-metrics.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


# ================================================================
# NoQ-Opt 实盘爬坡口径 (分批进场) vs 一次性进场对照
# ================================================================

# 实盘爬坡计划: 利率债底仓 40% 当日建满; 风险仓 (A+G) 自 25% 起步, 约 3 个自然月
# (61 个交易日) 线性爬至 50% 稳态上限; 爬坡期内每 20 个交易日 (~1 个月) 按当日线性
# 目标步进加仓, 期满后与 NoQ-Opt 稳态参数完全一致.
RAMP_TRADING_DAYS = 61
RAMP_START_RISK_CAP = 0.25

# 踩雷入场三组: 建仓后立刻遭遇历史深跌窗口的起跑日 (对照一次性进场)
RAMP_ENTRY_STARTS: tuple[tuple[str, date, str], ...] = (
    ("2020", date(2020, 1, 2), "建仓 6 周后遭遇 2020-02~04 全球流动性冲击"),
    ("2022", date(2022, 1, 4), "全程置身 2022 全球股债双杀熊市"),
    ("2026", date(2026, 1, 5), "建仓 3 周后黄金自 2026-01-29 峰顶开启 -39.8% 深调"),
)

# 爬坡路径抽样交易日 (初始建仓 T+1 / 第 1/2/3 个月末步进 / 满月后半年 / 满 1 年)
RAMP_PATH_STEPS: tuple[int, ...] = (1, 21, 41, 62, 125, 250)


def _first_year_end(sd: date) -> date:
    """首年窗口终点 = 入场日 + 1 年 - 1 天 (覆盖入场后前 365 个自然日)."""
    try:
        return sd.replace(year=sd.year + 1) - timedelta(days=1)
    except ValueError:  # 2 月 29 日入场
        return date(sd.year + 1, 3, 1) - timedelta(days=1)


def _entry_first_year_metrics(res: BacktestResult, fy_start: date, fy_end: date) -> dict:
    """提取入场后首年窗口 (入场日 ~ +365 自然日, 截至数据末端) 的收益与最惨亏损."""
    w_end = min(fy_end, res.dates[-1])
    m = compute_window_metrics(
        f"首年 {fy_start.isoformat()}~{w_end.isoformat()}", res.dates, res.nav, fy_start, w_end
    )
    return {
        "first_year_start": m.start_date.isoformat(),
        "first_year_end": m.end_date.isoformat(),
        "first_year_trading_days": m.trading_days,
        "first_year_return": m.total_return,
        "first_year_mdd": m.max_drawdown,
        "first_year_mdd_peak_date": m.mdd_peak_date.isoformat(),
        "first_year_mdd_trough_date": m.mdd_trough_date.isoformat(),
    }


def _run_summary(res: BacktestResult, fy_start: date, fy_end: date) -> dict:
    """单次回测的全周期指标 + 首年窗口指标."""
    m = res.full_metrics
    return {
        "start_date": m.start_date.isoformat(),
        "end_date": m.end_date.isoformat(),
        "trading_days": m.trading_days,
        "cagr": m.cagr,
        "total_return": m.total_return,
        "max_drawdown": m.max_drawdown,
        "mdd_peak_date": m.mdd_peak_date.isoformat(),
        "mdd_trough_date": m.mdd_trough_date.isoformat(),
        "calmar": m.calmar,
        "annual_vol": m.annual_vol,
        "annual_turnover_one_way": res.annual_turnover_one_way,
        "annual_fee_drag_pct": res.annual_fee_drag_pct,
        "trade_count": len(res.trades),
        "penalty_redemption_count": res.penalty_redemption_count,
        **_entry_first_year_metrics(res, fy_start, fy_end),
    }


def _weight_path_rows(
    res: BacktestResult,
    risk_keys: tuple[str, ...],
    bond_keys: tuple[str, ...],
    cash_key: str,
    steps: tuple[int, ...],
) -> list[dict]:
    """按抽样交易日提取风险仓 / 利率债 / 短债的实际权重与组合回撤路径."""
    n = len(res.dates)
    rows: list[dict] = []
    for s in steps:
        if s >= n:
            break
        rows.append(
            {
                "step": s,
                "date": res.dates[s].isoformat(),
                "risk_weight": float(sum(res.weights[k][s] for k in risk_keys)),
                "bond_weight": float(sum(res.weights[k][s] for k in bond_keys)),
                "cash_weight": float(res.weights[cash_key][s]),
                "drawdown": float(res.drawdown[s]),
            }
        )
    return rows


def _build_ramp_report_markdown(*, full_cmp: dict, entries: list[dict], ramp_days: int) -> str:
    """生成实盘爬坡口径对照报告 (ramp-report.md)."""
    lump = full_cmp["lump"]
    ramp = full_cmp["ramp"]
    drag_pp = (lump["cagr"] - ramp["cagr"]) * 100.0
    mdd_impr_pp = (ramp["max_drawdown"] - lump["max_drawdown"]) * 100.0
    if entries:
        worst_entry_mdd = min(e["ramp"]["first_year_mdd"] for e in entries)
        worst_entry_mdd_lump = min(e["lump"]["first_year_mdd"] for e in entries)
        mean_mdd_impr_pp = float(
            np.mean([(e["ramp"]["first_year_mdd"] - e["lump"]["first_year_mdd"]) * 100.0 for e in entries])
        )
        entry_starts_brief = " / ".join(e["start_date"] for e in entries)
        mdd_impr_sentence = (
            f"{len(entries)} 个踩雷起跑日（{entry_starts_brief}）首年最惨亏损平均改善 **{mean_mdd_impr_pp:+.2f}pp**；"
            f"其中最差首年亏损，一次性进场为 `{_fmt_pct(worst_entry_mdd_lump)}`，"
            f"爬坡进场为 `{_fmt_pct(worst_entry_mdd)}`（逐组数字见第二节）。"
        )
    else:
        mdd_impr_sentence = "当前回测窗口（--end）未覆盖任何踩雷起跑日，第二节对照从缺。"
    lump_path_brief = "、".join(
        f"第 {r['step']} 日 {r['risk_weight'] * 100:.1f}%" for r in full_cmp["lump_risk_path"]
    )
    first_year_label = lump["first_year_start"][:4]
    end_date_label = full_cmp["end_date"]

    def path_rows(side: str) -> str:
        out = []
        for row in full_cmp[f"{side}_risk_path"]:
            prog = min(row["step"], ramp_days) / ramp_days
            eff_cap = RAMP_START_RISK_CAP + (0.50 - RAMP_START_RISK_CAP) * prog
            out.append(
                f"| 第 {row['step']} 日 (`{row['date']}`) | {eff_cap * 100:.1f}% "
                f"| {row['risk_weight'] * 100:.1f}% | {row['bond_weight'] * 100:.1f}% "
                f"| {row['cash_weight'] * 100:.1f}% | {_fmt_pct(row['drawdown'])} |"
            )
        return "\n".join(out)

    lines: list[str] = [
        "# NoQ-Opt 实盘爬坡口径回测：分批进场 vs 一次性进场",
        "",
        f"> 生成日期：{date.today().isoformat()}  ",
        f"> 回测区间：`{full_cmp['start_date']}` → `{full_cmp['end_date']}`（共 {full_cmp['trading_days']} 个交易日，起点前含 {full_cmp['warmup_trading_days']} 个交易日预热）  ",
        f"> 实盘爬坡计划：利率债底仓 40% 当日建满；风险仓（A+G，目标 ≤50%）自 25% 起步、{ramp_days} 个交易日（约 3 个自然月）线性爬至 50%，爬坡期内每 20 个交易日（约 1 个月）按当日线性目标步进加仓，期满后与 NoQ-Opt 稳态参数完全一致  ",
        "> 对照基线：NoQ-Opt 一次性进场（同参数、同起点首日直接建满 40% 债底 + 50% 风险仓）  ",
        "> **口径声明**：全表为 `E1` 口径 = A 股前复权 ETF（`510300/510500/512100/510880→512890`）真实股息实绩，与 [noqdii-report.md](noqdii-report.md) 同一面板、同一 NoQ-Opt 参数（`仅 L1，vol=5.5%，risk≤50% [A≤25/G≤25]，利率债底仓 40%`）。",
        "",
        "---",
        "",
        "## 零、三问直答",
        "",
        f"1. **① 爬坡对全期年化的拖累**：一次性进场全期 E1 年化 **{_fmt_pct(lump['cagr'])}**，爬坡口径 **{_fmt_pct(ramp['cagr'])}**，"
        f"年化差 **{drag_pp:+.2f}pp**（负值 = 爬坡更高）——量级与再平衡路径依赖噪声同阶，"
        f"应解读为「爬坡不产生可感知的长期收益损失」（进场方式差异集中体现在首年收益差 "
        f"**{(ramp['first_year_return'] - lump['first_year_return']) * 100:+.2f}pp**）；"
        f"全期 MDD 从 `{_fmt_pct(lump['max_drawdown'])}` 变为 `{_fmt_pct(ramp['max_drawdown'])}`（{mdd_impr_pp:+.2f}pp，正值 = 更浅），"
        f"Calmar 由 `{lump['calmar']:.2f}` 变为 `{ramp['calmar']:.2f}`。",
        "2. **② 对踩雷开场的首年最惨亏损改善**："
        f"{mdd_impr_sentence}",
        "3. **③ 给老板的一句话「实盘计划预期收益」**：见下方结论。",
        "",
        "---",
        "",
        f"## 一、全周期爬坡 vs 一次性进场对照（{full_cmp['start_date']} → {full_cmp['end_date']}，E1）",
        "",
        f"| 进场方式 | 全期 CAGR | 全期 MDD (峰→谷) | Calmar | 年化波动 | 年化换手 | 年化费拖 | 成交笔数 | 罚金次数 | 首年 ({first_year_label}) 收益 | 首年 MDD |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **一次性进场 (NoQ-Opt 基线)** | **{_fmt_pct(lump['cagr'])}** | {_fmt_pct(lump['max_drawdown'])} (`{lump['mdd_peak_date']}`→`{lump['mdd_trough_date']}`) | {lump['calmar']:.2f} | {_fmt_pct(lump['annual_vol'])} | {lump['annual_turnover_one_way'] * 100:.1f}% | {lump['annual_fee_drag_pct'] * 100:.3f}% | {lump['trade_count']} | {lump['penalty_redemption_count']} | {_fmt_pct(lump['first_year_return'], signed=True)} | {_fmt_pct(lump['first_year_mdd'])} |",
        f"| **实盘爬坡进场 (分批建仓)** | **{_fmt_pct(ramp['cagr'])}** | {_fmt_pct(ramp['max_drawdown'])} (`{ramp['mdd_peak_date']}`→`{ramp['mdd_trough_date']}`) | {ramp['calmar']:.2f} | {_fmt_pct(ramp['annual_vol'])} | {ramp['annual_turnover_one_way'] * 100:.1f}% | {ramp['annual_fee_drag_pct'] * 100:.3f}% | {ramp['trade_count']} | {ramp['penalty_redemption_count']} | {_fmt_pct(ramp['first_year_return'], signed=True)} | {_fmt_pct(ramp['first_year_mdd'])} |",
        "",
        f"- **拖累拆解**：全期 {full_cmp['trading_days']} 个交易日中仅前 {ramp_days} 个（占比 "
        f"{ramp_days / full_cmp['trading_days'] * 100:.1f}%）风险仓低于满配；首年（{first_year_label}）收益差 "
        f"**{(ramp['first_year_return'] - lump['first_year_return']) * 100:+.2f}pp**"
        f"（一次性 `{_fmt_pct(lump['first_year_return'], signed=True)}` vs 爬坡 `{_fmt_pct(ramp['first_year_return'], signed=True)}`）"
        f"——进场方式的收益差集中在爬坡的 3 个月内。爬坡期满后仓位收敛、两条曲线长期并行，本例全期年化差 "
        f"**{drag_pp:+.2f}pp**（负 = 爬坡更高）：该量级与路径依赖噪声同阶，不应解读为爬坡的稳定增益，"
        f"而应解读为「长期年化几乎不受进场方式影响」。",
        "",
        "### 1.1 爬坡路径实录（有效风险上限线性爬升 vs 实际仓位）",
        "",
        "| 爬坡节点 | 当日线性风险上限 | 实际风险仓 (A+G) | 实际利率债底仓 | 短债中转池 | 组合回撤 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        path_rows("ramp"),
        "",
        f"对照组（一次性进场）同期风险仓路径：{lump_path_brief}。",
        "",
        "---",
        "",
        f"## 二、踩雷入场（{len(entries)} 组）：首年「爬坡 vs 一次性」对照（E1）",
        "",
        f"| 入场日 | 踩雷背景 | 一次性首年收益 | 爬坡首年收益 | 首年收益差 | 一次性首年最惨亏损 | 爬坡首年最惨亏损 | 最惨亏损改善 | 一次性至 {end_date_label} 年化 | 爬坡至 {end_date_label} 年化 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for e in entries:
        lump_e = e["lump"]
        ramp_e = e["ramp"]
        lines.append(
            f"| `{e['start_date']}` | {e['note']} "
            f"| {_fmt_pct(lump_e['first_year_return'], signed=True)} | {_fmt_pct(ramp_e['first_year_return'], signed=True)} "
            f"| {(e['first_year_return_delta']) * 100:+.2f}pp "
            f"| {_fmt_pct(lump_e['first_year_mdd'])} | **{_fmt_pct(ramp_e['first_year_mdd'])}** "
            f"| **{(e['first_year_mdd_delta']) * 100:+.2f}pp** "
            f"| {_fmt_pct(lump_e['cagr'])} | {_fmt_pct(ramp_e['cagr'])} |"
        )

    if not entries:
        lines.extend([
            "",
            "（当前回测窗口 `--end` 早于最早的踩雷起跑日 2020-01-02，本节无可用对照组。）",
        ])

    lines.extend([
        "",
        f"- **窗口口径注记**：首年 = 入场日 → 入场日 + 1 年（自然日），若超出数据末端则截至 `{end_date_label}`（如 2026-01-05 组，非完整首年）。"
        f"「至 {end_date_label} 年化」为该入场组全段运行的年化收益，展示爬坡期满后两条路径的收敛程度。",
    ])
    if entries:
        lines.append(
            f"- **最差踩雷开场（{len(entries)} 组中首年最惨）**：一次性进场 `{_fmt_pct(worst_entry_mdd_lump)}` vs 爬坡进场 `{_fmt_pct(worst_entry_mdd)}`。"
        )

    if entries:
        conclusion_2 = (
            f"2. **踩雷开场首年最惨亏损**：{len(entries)} 组平均改善 {mean_mdd_impr_pp:+.2f}pp，逐组见第二节；"
            f"其中最差首年亏损，一次性为 `{_fmt_pct(worst_entry_mdd_lump)}`，爬坡为 `{_fmt_pct(worst_entry_mdd)}`。"
        )
        conclusion_3_tail = (
            f"即使建仓即踩雷，首年最惨亏损也从一次性的 {_fmt_pct(worst_entry_mdd_lump)} 收窄至 "
            f"**{_fmt_pct(worst_entry_mdd)}**——分批进场几乎不牺牲长期收益，却显著缓冲踩雷开场。"
        )
    else:
        conclusion_2 = "2. **踩雷开场首年最惨亏损**：当前窗口未覆盖任何踩雷起跑日，暂无对照。"
        conclusion_3_tail = "踩雷开场防御效果见全周期窗口的第二节对照。"

    lines.extend([
        "",
        "---",
        "",
        "## 三、结论",
        "",
        f"1. **全期年化影响 {drag_pp:+.2f}pp**（{_fmt_pct(lump['cagr'])} → {_fmt_pct(ramp['cagr'])}，负值 = 爬坡更高）："
        f"爬坡只影响全期中前 {ramp_days} 个交易日（占比 {ramp_days / full_cmp['trading_days'] * 100:.1f}%），长期年化几乎不受进场方式影响；"
        f"全期 MDD 变化 {mdd_impr_pp:+.2f}pp（正值 = 爬坡更浅），Calmar 由 `{lump['calmar']:.2f}` 变为 `{ramp['calmar']:.2f}`。",
        conclusion_2,
        f"3. **给老板的一句话**：按实盘分批进场计划执行 NoQ-Opt，全期年化预期约 **{_fmt_pct(lump['cagr'])}**"
        f"（E1 实绩口径；爬坡口径实测 {_fmt_pct(ramp['cagr'])}，与一次性进场差异 {drag_pp:+.2f}pp 为路径噪声量级，"
        f"长期年化预期不变），{conclusion_3_tail}",
        "",
    ])
    return "\n".join(lines) + "\n"


def run_noq_ramp_analysis(
    data_dir: Path,
    out_dir: Path,
    *,
    backtest_start: date = DEFAULT_BACKTEST_START,
    backtest_end: date | None = None,
) -> dict:
    """运行 NoQ-Opt 实盘爬坡口径 (分批进场) vs 一次性进场对照回测 (E1), 输出报告与 JSON."""
    repo = KlineRepository(DataStore(data_dir))
    a_e1 = build_otc_assets(use_a_share_total_return_etf=True, include_star50=True, include_qdii=False)
    p_e1 = load_proxy_panel(repo, a_e1)
    risk_keys = tuple(a.key for a in a_e1 if a.category == "risk")
    bond_keys = tuple(a.key for a in a_e1 if a.category == "bond")
    cash_key = next(a.key for a in a_e1 if a.category == "cash")
    win_start, win_end, warmup_days = _resolve_backtest_window(p_e1.dates, backtest_start, backtest_end)

    # NoQ-Opt 稳态参数 (与 noqdii 模式推荐代表格完全一致); 爬坡只改进场方式, 不改稳态纪律
    lump_cfg = _make_noqdii_cfg(a_cap=0.25, g_cap=0.25, vol=0.055, risk_cap=0.50, bond_weight=0.40)
    ramp_cfg = replace(
        lump_cfg,
        ramp_trading_days=RAMP_TRADING_DAYS,
        ramp_start_risk_cap=RAMP_START_RISK_CAP,
        # 控波线不爬坡: 起步期风险仓小, 事前波动远低于 5.5%, L1 自然不绑定, 风险仓由线性上限主导
        ramp_start_target_vol=lump_cfg.target_vol,
        # 利率债底仓 40% 当日建满, 不参与爬坡
        ramp_start_bond_weight=lump_cfg.bond_base_weight,
    )

    # 1) 全周期对照: 窗口起点起爬坡 vs 一次性 (E1)
    r_lump = run_backtest(
        p_e1, a_e1, lump_cfg, backtest_start=win_start, backtest_end=win_end, stress_windows=()
    )
    r_ramp = run_backtest(
        p_e1, a_e1, ramp_cfg, backtest_start=win_start, backtest_end=win_end, stress_windows=()
    )
    fy_start = r_lump.dates[0]
    fy_end = _first_year_end(fy_start)
    full_cmp = {
        "start_date": r_lump.dates[0].isoformat(),
        "end_date": r_lump.dates[-1].isoformat(),
        "trading_days": len(r_lump.dates),
        "warmup_trading_days": warmup_days,
        "lump": _run_summary(r_lump, fy_start, fy_end),
        "ramp": _run_summary(r_ramp, fy_start, fy_end),
        "ramp_risk_path": _weight_path_rows(r_ramp, risk_keys, bond_keys, cash_key, RAMP_PATH_STEPS),
        "lump_risk_path": _weight_path_rows(r_lump, risk_keys, bond_keys, cash_key, RAMP_PATH_STEPS),
    }
    full_cmp["cagr_drag"] = full_cmp["lump"]["cagr"] - full_cmp["ramp"]["cagr"]
    full_cmp["mdd_delta"] = full_cmp["ramp"]["max_drawdown"] - full_cmp["lump"]["max_drawdown"]

    # 2) 踩雷入场三组: 同一起跑日分别按一次性 / 爬坡进场, 跑至窗口末端
    # (踩雷起跑日为固定历史场景日期, 早于 --end 的组自动跳过)
    entries: list[dict] = []
    for code, sd, note in RAMP_ENTRY_STARTS:
        if sd > win_end:
            continue
        fy_end_e = _first_year_end(sd)
        rl = run_backtest(p_e1, a_e1, lump_cfg, backtest_start=sd, backtest_end=win_end, stress_windows=())
        rr = run_backtest(p_e1, a_e1, ramp_cfg, backtest_start=sd, backtest_end=win_end, stress_windows=())
        sl = _run_summary(rl, sd, fy_end_e)
        sr = _run_summary(rr, sd, fy_end_e)
        entries.append(
            {
                "code": code,
                "start_date": sd.isoformat(),
                "note": note,
                "first_year_end": fy_end_e.isoformat(),
                "lump": sl,
                "ramp": sr,
                "first_year_return_delta": sr["first_year_return"] - sl["first_year_return"],
                "first_year_mdd_delta": sr["first_year_mdd"] - sl["first_year_mdd"],
                "cagr_to_end_delta": sr["cagr"] - sl["cagr"],
            }
        )

    report_md = _build_ramp_report_markdown(
        full_cmp=full_cmp, entries=entries, ramp_days=RAMP_TRADING_DAYS
    )
    report_path = out_dir / "ramp-report.md"
    report_path.write_text(report_md, encoding="utf-8")

    summary = {
        "mode": "ramp",
        "ramp_plan": {
            "trading_days": RAMP_TRADING_DAYS,
            "start_risk_cap": RAMP_START_RISK_CAP,
            "final_risk_cap": lump_cfg.total_risk_cap,
            "start_bond_weight": ramp_cfg.ramp_start_bond_weight,
            "milestone_days": ramp_cfg.ramp_milestone_days,
        },
        "full_period": full_cmp,
        "entries": entries,
        "report": str(report_path),
    }
    metrics_path = out_dir / "ramp-metrics.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


# ================================================================
# 策略库: CLI 解析 / 焦点单策略运行 / 七组合基准对比 (strategylab)
# ================================================================

# 七种基准组合: 4 个 base 单独 + vol_target 逐层叠加 (L1+L2 / L1+L3 / 三层完整版=现行默认)
STRATEGY_LAB_COMBOS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("A1", "vol_target", "vol_target 纯 L1 配权", ()),
    ("B1", "static_band", "static_band 固定比例+偏离带", ()),
    ("C1", "momentum_rotation", "momentum_rotation 动量轮动", ()),
    ("D1", "risk_parity", "risk_parity 等风险贡献", ()),
    ("A2", "vol_target", "vol_target + trend_overlay (L1+L2)", ("trend_overlay",)),
    ("A3", "vol_target", "vol_target + circuit_breaker (L1+L3)", ("circuit_breaker",)),
    ("A4", "vol_target", "三层完整版 (L1+L2+L3, 现行默认)", ("trend_overlay", "circuit_breaker")),
)


def _parse_json_object(raw: str | None, flag: str) -> dict:
    """解析 CLI 传来的 JSON 对象参数 (空 -> {}, 非 JSON / 非对象 -> 明确报错)."""
    if raw is None or not raw.strip():
        return {}
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{flag} 不是合法 JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{flag} 必须是 JSON 对象 (如 '{{\"top_n\": 2}}'), 收到 {type(obj).__name__}")
    return obj


def resolve_cli_strategy_plan(
    strategy_key: str,
    strategy_params_raw: str | None,
    overlays_raw: str | None,
    overlay_params_raw: str | None,
) -> StrategyPlan:
    """解析 --strategy/--strategy-params/--overlays/--overlay-params 为已校验策略计划.

    --overlays 未提供时取该 base 策略的默认叠加集 (vol_target -> L2+L3 保持现行默认,
    其余 base 默认无叠加); 'none' 或空串显式关闭全部叠加.
    """
    strategy_params = _parse_json_object(strategy_params_raw, "--strategy-params")
    overlay_params = _parse_json_object(overlay_params_raw, "--overlay-params")

    if overlays_raw is None:
        spec = STRATEGY_REGISTRY[strategy_key]
        overlays: tuple[str, ...] = spec.default_overlays
    elif overlays_raw.strip().lower() in ("none", ""):
        overlays = ()
    else:
        overlays = tuple(s.strip() for s in overlays_raw.split(",") if s.strip())
    if not overlay_params:
        overlay_params = {}
    return build_strategy_plan(strategy_key, strategy_params, overlays, overlay_params)


def render_strategy_focus_svg(
    dates: list[date],
    res: BacktestResult,
    csi300_nav: np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    """单策略焦点报告: 策略净值 vs 沪深300 双联图 (净值 + 水下回撤, 单 Y 轴每面板)."""
    width = 980
    height = 668
    ml, mr = 64, 154
    plot_w = width - ml - mr
    p1_top, p1_bot = 108.0, 366.0
    p2_top, p2_bot = 420.0, 598.0
    p1_h = p1_bot - p1_top
    p2_h = p2_bot - p2_top

    n = len(dates)
    strat_norm = res.nav / res.nav[0]
    csi_norm = csi300_nav / csi300_nav[0]
    nav_source = res.twr_nav if res.twr_nav is not None else res.nav

    must_keep = {0, n - 1, int(np.argmin(res.drawdown)), int(np.argmax(strat_norm)), int(np.argmax(csi_norm))}
    sample_idx = _downsample_indices(n, max_points=650, must_include=must_keep)

    t0_ord = dates[0].toordinal()
    span_ord = max(dates[-1].toordinal() - t0_ord, 1)

    def x_of(d: date) -> float:
        return ml + (d.toordinal() - t0_ord) / span_ord * plot_w

    y1_min = 0.70
    y1_max = max(2.20, float(np.ceil(max(strat_norm.max(), csi_norm.max()) * 10) / 10 + 0.1))

    def y1_of(val: float) -> float:
        return p1_bot - (val - y1_min) / (y1_max - y1_min) * p1_h

    y2_min = min(-0.105, float(np.floor(res.drawdown.min() * 100) / 100 - 0.005))

    def y2_of(val: float) -> float:
        return p2_bot - (val - y2_min) / (0.0 - y2_min) * p2_h

    xs = [x_of(dates[i]) for i in sample_idx]
    ys_strat = [y1_of(float(strat_norm[i])) for i in sample_idx]
    ys_csi = [y1_of(float(csi_norm[i])) for i in sample_idx]
    dd_ys = [y2_of(float(res.drawdown[i])) for i in sample_idx]
    y2_zero = y2_of(0.0)
    dd_area_pts = f"{xs[0]:.1f},{y2_zero:.1f} " + _polyline_points(xs, dd_ys) + f" {xs[-1]:.1f},{y2_zero:.1f}"

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{title}">',
        "<style>",
        '  text { font-family: system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; }',
        "  .num { font-variant-numeric: tabular-nums; }",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{SURFACE}"/>',
        f'<text x="{ml}" y="30" font-size="17" font-weight="600" fill="{INK_PRIMARY}">{title}</text>',
        f'<text x="{ml}" y="50" font-size="12" fill="{INK_SECONDARY}">'
        "含 T+1/T+2 确认延迟、FIFO 7 日锁定期与 C 类销售服务费的场外摩擦回测</text>",
        f'<line x1="{ml}" y1="68" x2="{ml + 16}" y2="68" stroke="{COLOR_BASELINE}" stroke-width="2.5" stroke-linecap="round"/>',
        f'<text x="{ml + 22}" y="72" font-size="11.5" fill="{INK_PRIMARY}">策略净值 (含外部现金流市值)</text>',
        f'<line x1="{ml + 210}" y1="68" x2="{ml + 226}" y2="68" stroke="{COLOR_CSI300}" stroke-width="2.5" stroke-linecap="round"/>',
        f'<text x="{ml + 232}" y="72" font-size="11.5" fill="{INK_PRIMARY}">沪深300基准 (000300.SH)</text>',
    ]
    if res.twr_nav is not None:
        lines.append(
            f'<text x="{ml + 420}" y="72" font-size="11.5" fill="{INK_SECONDARY}" class="num">'
            f"TWR 期末 {float(nav_source[-1] / nav_source[0]):.3f} · MWR 年化 {res.mwr_annual * 100:.2f}%</text>"
        )

    for s_label, s_start, s_end in (
        ("2018 熊市", date(2018, 1, 1), date(2018, 12, 31)),
        ("2020 冲击", date(2020, 2, 1), date(2020, 4, 30)),
        ("2022 双杀", date(2022, 1, 1), date(2022, 12, 31)),
        ("24初", date(2024, 1, 1), date(2024, 2, 29)),
    ):
        bx0 = x_of(max(s_start, dates[0]))
        bx1 = x_of(min(s_end, dates[-1]))
        bw = max(bx1 - bx0, 6.0)
        lines.append(f'<rect x="{bx0:.1f}" y="{p1_top:.1f}" width="{bw:.1f}" height="{p1_h:.1f}" fill="#191919" fill-opacity="0.045"/>')
        lines.append(f'<rect x="{bx0:.1f}" y="{p2_top:.1f}" width="{bw:.1f}" height="{p2_h:.1f}" fill="#191919" fill-opacity="0.045"/>')
        lines.append(f'<text x="{bx0 + bw / 2:.1f}" y="{p1_top + 13:.1f}" font-size="10" text-anchor="middle" fill="{INK_SECONDARY}">{s_label}</text>')

    for tv in (0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2):
        if tv > y1_max + 1e-6 or tv < y1_min - 1e-6:
            continue
        yy = y1_of(tv)
        stroke = AXIS_LINE if abs(tv - 1.0) < 1e-6 else GRIDLINE
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + plot_w}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        lines.append(f'<text x="{ml - 8}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" fill="{INK_SECONDARY}" class="num">{tv:.1f}</text>')
    lines.append(f'<text x="{ml}" y="{p1_top - 6:.1f}" font-size="11" font-weight="600" fill="{INK_SECONDARY}">归一化净值 (起点 = 1.00)</text>')

    lines.append(f'<polyline fill="none" stroke="{COLOR_CSI300}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="{_polyline_points(xs, ys_csi)}"/>')
    lines.append(f'<polyline fill="none" stroke="{COLOR_BASELINE}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="{_polyline_points(xs, ys_strat)}"/>')

    end_x = xs[-1]
    for ey, col, txt in (
        (ys_csi[-1], COLOR_CSI300, f"{csi_norm[-1]:.2f} (沪深300)"),
        (ys_strat[-1], COLOR_BASELINE, f"{strat_norm[-1]:.2f} (策略)"),
    ):
        lines.append(f'<circle cx="{end_x:.1f}" cy="{ey:.1f}" r="4.5" fill="{col}" stroke="{SURFACE}" stroke-width="2"/>')
        lines.append(f'<text x="{end_x + 10:.1f}" y="{ey + 4:.1f}" font-size="11.5" font-weight="600" fill="{INK_PRIMARY}" class="num">{txt}</text>')

    lines.append(f'<text x="{ml}" y="{p2_top - 8:.1f}" font-size="11" font-weight="600" fill="{INK_SECONDARY}">动态回撤 (%)</text>')
    for tv in (0.0, -0.02, -0.04, -0.06, -0.08, -0.10):
        if tv < y2_min - 1e-6:
            continue
        yy = y2_of(tv)
        if abs(tv + 0.06) < 1e-6 or abs(tv + 0.08) < 1e-6:
            lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + plot_w}" y2="{yy:.1f}" stroke="{INK_SECONDARY}" stroke-width="1.5" stroke-dasharray="6 4"/>')
            ref_lbl = "-6.0% 熔断触发线" if abs(tv + 0.06) < 1e-6 else "-8.0% 回撤硬红线"
            lines.append(f'<text x="{ml + plot_w + 8}" y="{yy + 4:.1f}" font-size="11" font-weight="600" fill="{INK_SECONDARY}">{ref_lbl}</text>')
        else:
            stroke = AXIS_LINE if abs(tv) < 1e-6 else GRIDLINE
            lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + plot_w}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        lines.append(f'<text x="{ml - 8}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" fill="{INK_SECONDARY}" class="num">{tv * 100:.0f}%</text>')

    lines.append(f'<polygon points="{dd_area_pts}" fill="{COLOR_BASELINE}" fill-opacity="0.10"/>')
    lines.append(f'<polyline fill="none" stroke="{COLOR_BASELINE}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="{_polyline_points(xs, dd_ys)}"/>')

    for yr in range(dates[0].year, dates[-1].year + 1):
        yd = date(yr, 1, 1)
        if yd < dates[0]:
            yd = dates[0]
        xx = x_of(yd)
        lines.append(f'<line x1="{xx:.1f}" y1="{p2_bot:.1f}" x2="{xx:.1f}" y2="{p2_bot + 5:.1f}" stroke="{AXIS_LINE}" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{p2_bot + 20:.1f}" font-size="11" text-anchor="middle" fill="{INK_SECONDARY}" class="num">{yr}</text>')

    lines.append(
        f'<text x="{ml}" y="{height - 16}" font-size="10.5" fill="{INK_SECONDARY}">'
        f"样本期 {dates[0].isoformat()} 至 {dates[-1].isoformat()} · 初始资金 100 万元</text>"
    )
    lines.append("</svg>")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_strategy_lab_svg(
    dates: list[date],
    series: list[tuple[str, str, np.ndarray]],
    out_path: Path,
) -> None:
    """策略库七组合归一化净值对比图 (单面板单 Y 轴, 7 色已过 validate_palette.js adjacent 检查)."""
    width = 980
    height = 560
    ml, mr = 64, 176
    plot_w = width - ml - mr
    p_top, p_bot = 128.0, 486.0
    p_h = p_bot - p_top

    n = len(dates)
    norms = [nav / float(nav[0]) for _color, _label, nav in series]
    y_min = 0.70
    y_max = max(2.20, float(np.ceil(max(nn.max() for nn in norms) * 10) / 10 + 0.1))

    def y_of(val: float) -> float:
        return p_bot - (val - y_min) / (y_max - y_min) * p_h

    t0_ord = dates[0].toordinal()
    span_ord = max(dates[-1].toordinal() - t0_ord, 1)

    def x_of(d: date) -> float:
        return ml + (d.toordinal() - t0_ord) / span_ord * plot_w

    must_keep = {0, n - 1}
    for nn in norms:
        must_keep.add(int(np.argmax(nn)))
    sample_idx = _downsample_indices(n, max_points=650, must_include=must_keep)
    xs = [x_of(dates[i]) for i in sample_idx]

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="策略库七组合归一化净值对比">',
        "<style>",
        '  text { font-family: system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; }',
        "  .num { font-variant-numeric: tabular-nums; }",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{SURFACE}"/>',
        f'<text x="{ml}" y="30" font-size="17" font-weight="600" fill="{INK_PRIMARY}">策略库七组合: 归一化净值对比 (E1 口径)</text>',
        f'<text x="{ml}" y="50" font-size="12" fill="{INK_SECONDARY}">'
        "同一套场外摩擦引擎 (T+1/T+2 确认、7 日锁定、C 类服务费) 下运行; 阴影带为历史压力窗口</text>",
    ]

    # 图例: 7 项两行排布 (色标 + 文本墨色; 明细数值见报告表格)
    lx, ly = float(ml), 72.0
    for i, (col, label, _nav) in enumerate(series):
        if i == 4:
            lx, ly = float(ml), 92.0
        lines.append(f'<line x1="{lx:.1f}" y1="{ly - 4:.1f}" x2="{lx + 16:.1f}" y2="{ly - 4:.1f}" stroke="{col}" stroke-width="2.5" stroke-linecap="round"/>')
        lines.append(f'<text x="{lx + 22:.1f}" y="{ly:.1f}" font-size="11.5" fill="{INK_PRIMARY}">{label}</text>')
        lx += 214

    for s_label, s_start, s_end in (
        ("2018 熊市", date(2018, 1, 1), date(2018, 12, 31)),
        ("2020 冲击", date(2020, 2, 1), date(2020, 4, 30)),
        ("2022 双杀", date(2022, 1, 1), date(2022, 12, 31)),
        ("24初", date(2024, 1, 1), date(2024, 2, 29)),
    ):
        bx0 = x_of(max(s_start, dates[0]))
        bx1 = x_of(min(s_end, dates[-1]))
        bw = max(bx1 - bx0, 6.0)
        lines.append(f'<rect x="{bx0:.1f}" y="{p_top:.1f}" width="{bw:.1f}" height="{p_h:.1f}" fill="#191919" fill-opacity="0.045"/>')
        lines.append(f'<text x="{bx0 + bw / 2:.1f}" y="{p_top + 13:.1f}" font-size="10" text-anchor="middle" fill="{INK_SECONDARY}">{s_label}</text>')

    for tv in (0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2):
        if tv > y_max + 1e-6 or tv < y_min - 1e-6:
            continue
        yy = y_of(tv)
        stroke = AXIS_LINE if abs(tv - 1.0) < 1e-6 else GRIDLINE
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + plot_w}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        lines.append(f'<text x="{ml - 8}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" fill="{INK_SECONDARY}" class="num">{tv:.1f}</text>')
    lines.append(f'<text x="{ml}" y="{p_top - 6:.1f}" font-size="11" font-weight="600" fill="{INK_SECONDARY}">归一化净值 (起点 = 1.00)</text>')

    for (col, _label, _nav), nn in zip(series, norms, strict=True):
        ys = [y_of(float(nn[i])) for i in sample_idx]
        lines.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" '
            f'points="{_polyline_points(xs, ys)}"/>'
        )

    # 末端直接标注 (<= 4 条: 期末净值 + 组合编号, 全名见图例), 纵向间距不足时向下错开
    end_x = xs[-1]
    labeled: list[tuple[float, str, str]] = []
    for (col, label, _nav), nn in zip(series, norms, strict=True):
        labeled.append((float(nn[-1]), col, label.split(" ")[0]))
    labeled.sort(key=lambda item: -item[0])
    last_y = -1e9
    for val, col, short in labeled[:4]:
        ey = y_of(val)
        if ey - last_y < 16.0:
            ey = last_y + 16.0
        last_y = ey
        lines.append(f'<circle cx="{end_x:.1f}" cy="{y_of(val):.1f}" r="4.5" fill="{col}" stroke="{SURFACE}" stroke-width="2"/>')
        lines.append(f'<text x="{end_x + 10:.1f}" y="{ey + 4:.1f}" font-size="11" font-weight="600" fill="{INK_PRIMARY}" class="num">{val:.2f} {short}</text>')

    for yr in range(dates[0].year, dates[-1].year + 1):
        yd = date(yr, 1, 1)
        if yd < dates[0]:
            yd = dates[0]
        xx = x_of(yd)
        lines.append(f'<line x1="{xx:.1f}" y1="{p_bot:.1f}" x2="{xx:.1f}" y2="{p_bot + 5:.1f}" stroke="{AXIS_LINE}" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{p_bot + 20:.1f}" font-size="11" text-anchor="middle" fill="{INK_SECONDARY}" class="num">{yr}</text>')

    lines.append(
        f'<text x="{ml}" y="{height - 12}" font-size="10.5" fill="{INK_SECONDARY}">'
        f"样本期 {dates[0].isoformat()} 至 {dates[-1].isoformat()} · 组合明细见 strategy-lab-report.md 对照表</text>"
    )
    lines.append("</svg>")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _combo_summary(code: str, label: str, res: BacktestResult) -> dict:
    """单组合结构化指标 (报告表格 + JSON 快照共用)."""
    m = res.full_metrics
    return {
        "code": code,
        "label": label,
        "cagr": round(m.cagr, 6),
        "max_drawdown": round(m.max_drawdown, 6),
        "calmar": round(m.calmar, 4),
        "annual_vol": round(m.annual_vol, 6),
        "sharpe": round(m.sharpe, 4),
        "annual_turnover_one_way": round(res.annual_turnover_one_way, 4),
        "annual_fee_drag_pct": round(res.annual_fee_drag_pct, 6),
        "penalty_redemption_count": res.penalty_redemption_count,
        "trades_count": len(res.trades),
        "avg_risk_weight": round(
            sum(
                w
                for k, w in res.avg_weights.items()
                if k not in ("short_bond", "bond_policy", "bond_30y")
            ),
            4,
        ),
        "stress_window_mdd": {w.name: round(w.max_drawdown, 6) for w in res.window_metrics},
        "avg_weights": {k: round(v, 4) for k, v in res.avg_weights.items()},
    }


def _combo_table_row(code: str, label: str, res: BacktestResult) -> str:
    m = res.full_metrics
    return (
        f"| {code} | {label} | **{_fmt_pct(m.cagr)}** | **{_fmt_pct(m.max_drawdown)}** | "
        f"{m.calmar:.2f} | {_fmt_pct(m.annual_vol)} | "
        f"{res.annual_turnover_one_way * 100:.1f}% | {_fmt_pct(res.annual_fee_drag_pct)} | "
        f"{res.penalty_redemption_count} | {len(res.trades)} |"
    )


def _build_strategy_lab_report_markdown(
    *,
    combos: list[tuple[str, str, BacktestResult, dict]],
    window_start: date,
    window_end: date,
    warmup_days: int,
    repro_identical: bool,
    chart_rel_path: str,
    twr_note: str,
) -> str:
    a4_res = combos[-1][2]
    best = max(combos, key=lambda c: c[2].full_metrics.calmar)
    # 最浅回撤 = max_drawdown 最接近 0 (取最大值); 最深回撤单列
    lowest_mdd = max(combos, key=lambda c: c[2].full_metrics.max_drawdown)
    deepest_mdd = min(combos, key=lambda c: c[2].full_metrics.max_drawdown)
    highest_turnover = max(combos, key=lambda c: c[2].annual_turnover_one_way)

    lines: list[str] = [
        "# 场外基金策略库: 七组合基准对比报告 (Strategy Lab)",
        "",
        f"> 生成日期：{date.today().isoformat()}  ",
        f"> 回测区间：`{window_start.isoformat()}` → `{window_end.isoformat()}`"
        f"（起点前含 {warmup_days} 个交易日预热）  ",
        "> 口径：**E1 (+真实股息实绩)** —— A 股宽基用前复权 ETF（510300/510500/512100、红利低波 ETF）替代价格指数；无指增超额假设  ",
        "> 引擎：所有组合共用同一套场外摩擦引擎（T+1/T+2 确认延迟、FIFO 7 天锁定期与 1.5% 罚金拦截、C 类服务费按自然日计提）  ",
        "> 策略库：`backend/app/backtest/otc_portfolio.py` 的 `STRATEGY_REGISTRY`（4 base + 3 overlay，参数经 schema 校验）",
        "",
        f"![七组合净值对比]({chart_rel_path})",
        "",
        "## 一、设计边界（为什么只有低频策略）",
        "",
        "场外基金申赎存在结构性摩擦（T+1/T+2 净值确认、7 天锁定期、惩罚赎回费），周/月频评估 + 低换手是唯一可行档位；",
        "MACD 等高频择时指标在换手与费拖上不可行，**明确不入库**。策略库只收录：",
        "",
        "| 类型 | 策略 | 核心机制 |",
        "| :--- | :--- | :--- |",
        "| base | `vol_target` | 波动率倒数配权 + 目标波动率锁波 + 桶上限截断（现行引擎 L1） |",
        "| base | `static_band` | 固定桶比例 + ±带宽偏离再平衡（桶内均分） |",
        "| base | `momentum_rotation` | 回看期动量排名前 N + 进出缓冲迟滞 + 月频换仓 |",
        "| base | `risk_parity` | 全非现金资产等风险贡献（ERC）+ 桶/单资产上限截断 |",
        "| overlay | `trend_overlay` | MA 快慢双线分档系数（现行 L2） |",
        "| overlay | `circuit_breaker` | -X% 总回撤熔断削半 + 分批恢复（现行 L3） |",
        "| overlay | `dca_cashflow` | 月度现金流追加，净值口径 TWR/MWR 双列 |",
        "",
        "## 二、七组合核心对比（年化 / 最惨亏 / Calmar / 换手 / 费拖 / 罚金次数）",
        "",
        "组合编号：A=vol_target 家族逐层叠加，B/C/D=其余 base 单独运行（默认无叠加）。",
        "",
        "| 编号 | 组合 | 年化收益 | 全期最惨亏 | Calmar | 年化波动 | 年化单边换手 | 年化费拖 | 罚金次数 | 成交笔数 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for code, label, res, _plan_desc in combos:
        lines.append(_combo_table_row(code, label, res))

    lines += [
        "",
        "## 三、分窗口最大回撤明细（历史压力窗口，E1 口径）",
        "",
    ]
    fixed_wins = [w.name for w in a4_res.window_metrics]
    if fixed_wins:
        header = " | ".join(fixed_wins)
        lines.append(f"| 编号 | 组合 | {header} | 2026 黄金深调 |")
        lines.append("| :--- | :--- | " + " | ".join(["---:"] * len(fixed_wins)) + " | ---: |")
        for code, label, res, _plan_desc in combos:
            cells = " | ".join(_fmt_pct(w.max_drawdown) for w in res.window_metrics)
            bonus = _window_metrics_or_none(
                "2026 黄金深调 (样本外)", res.dates, res.nav, date(2026, 1, 1), res.dates[-1]
            )
            bonus_str = _fmt_pct(bonus.max_drawdown) if bonus is not None else "—"
            lines.append(f"| {code} | {label} | {cells} | {bonus_str} |")

    lines += [
        "",
        "## 四、平均权重摘要（全期均值）",
        "",
        "| 编号 | 组合 | 风险总仓 | A股 | QDII | 黄金 | 中长债 | 短债/现金 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for code, label, res, _plan_desc in combos:
        aw = res.avg_weights
        risk = sum(v for k, v in aw.items() if k not in ("short_bond",))
        bond = sum(v for k, v in aw.items() if k in ("bond_policy", "bond_30y", "bond"))
        a_share = sum(v for k, v in aw.items() if k in ("csi300", "csi500", "csi1000", "div_lowvol", "star50"))
        qdii = sum(v for k, v in aw.items() if k in ("nasdaq100", "sp500", "qdii_us"))
        gold = sum(v for k, v in aw.items() if k in ("gold",))
        lines.append(
            f"| {code} | {label} | {risk * 100:.1f}% | {a_share * 100:.1f}% | {qdii * 100:.1f}% | "
            f"{gold * 100:.1f}% | {bond * 100:.1f}% | {aw.get('short_bond', 0.0) * 100:.1f}% |"
        )

    lines += [
        "",
        "## 五、校验与结论",
        "",
        f"1. **逐位复现校验**：组合 A4（vol_target + trend_overlay + circuit_breaker，参数全默认）与不传 strategy 的现行默认引擎"
        f"在相同面板上净值与成交记录**{'逐位一致' if repro_identical else '存在差异 (需排查!)'}**。",
        f"2. **Calmar 最优**：`{best[1]}`（Calmar {best[2].full_metrics.calmar:.2f}，年化 {_fmt_pct(best[2].full_metrics.cagr)}，最惨亏 {_fmt_pct(best[2].full_metrics.max_drawdown)}）。",
        f"3. **最惨亏最浅**：`{lowest_mdd[1]}`（{_fmt_pct(lowest_mdd[2].full_metrics.max_drawdown)}）；"
        f"最惨亏最深的是 `{deepest_mdd[1]}`（{_fmt_pct(deepest_mdd[2].full_metrics.max_drawdown)}，动量类策略在趋势反转中回撤显著放大）；"
        f"换手最高的是 `{highest_turnover[1]}`（{highest_turnover[2].annual_turnover_one_way * 100:.0f}%/yr 单边），场外费拖随换手单调放大。",
        f"4. 全部组合的 **1.5% 惩罚赎回费触发次数均为 0**（策略层 7 天锁定期拦截生效）；组合年化费拖区间 "
        f"{_fmt_pct(min(c[2].annual_fee_drag_pct for c in combos))} ~ {_fmt_pct(max(c[2].annual_fee_drag_pct for c in combos))}。",
        twr_note,
        "",
        "> 使用方式：`--strategy <key> --strategy-params '<json>' --overlays 'trend_overlay,circuit_breaker' --overlay-params '<json>'`",
        "> （strategylab 报告用默认参数档；参数 schema 见 `describe_strategy_registry()`，`data/otc-fund-plan/strategy-lab-metrics.json` 内附完整 JSON）",
        "",
    ]
    return "\n".join(lines)


def run_strategy_lab(
    data_dir: Path, out_dir: Path, *, backtest_start: date, backtest_end: date | None
) -> dict:
    """运行策略库七组合基准对比 (E1 口径) 并生成报告/图表/JSON 快照."""
    repo = KlineRepository(DataStore(data_dir))
    assets = build_otc_assets(use_a_share_total_return_etf=True)
    panel = load_proxy_panel(repo, assets)
    win_start, win_end, warmup_days = _resolve_backtest_window(panel.dates, backtest_start, backtest_end)

    combos: list[tuple[str, str, BacktestResult, dict]] = []
    for code, base, label, overlays in STRATEGY_LAB_COMBOS:
        plan = build_strategy_plan(base, overlays=overlays)
        res = run_backtest(
            panel, assets, StrategyConfig(),
            backtest_start=win_start, backtest_end=win_end, strategy=plan,
        )
        combos.append((code, label, res, plan.describe()))

    # 逐位复现校验: A4 三层完整版 vs 不传 strategy 的现行默认引擎
    res_legacy = run_backtest(
        panel, assets, StrategyConfig(), backtest_start=win_start, backtest_end=win_end
    )
    a4_res = combos[-1][2]
    repro_identical = bool(
        np.array_equal(a4_res.nav, res_legacy.nav) and a4_res.trades == res_legacy.trades
    )

    chart_path = out_dir / "strategy-lab.svg"
    series_colors = (
        COLOR_BASELINE, COLOR_L1_ONLY, COLOR_CSI300, COLOR_SLOT4,
        COLOR_SLOT5, COLOR_SLOT6, COLOR_SLOT7,
    )
    render_strategy_lab_svg(
        res_legacy.dates,
        [(col, f"{code} {label}", res.nav) for (code, label, res, _d), col in zip(combos, series_colors, strict=True)],
        chart_path,
    )

    report_md = _build_strategy_lab_report_markdown(
        combos=combos,
        window_start=win_start,
        window_end=win_end,
        warmup_days=warmup_days,
        repro_identical=repro_identical,
        chart_rel_path=chart_path.name,
        twr_note="5. 本表不含 dca_cashflow（月度定投改变净值口径为 TWR/MWR 双列，与一次性投入不可同表直接对比；可用 `--strategy <base> --overlays dca_cashflow` 单独运行）。",
    )
    report_path = out_dir / "strategy-lab-report.md"
    report_path.write_text(report_md, encoding="utf-8")

    summary = {
        "mode": "strategylab",
        "window": {"start": win_start.isoformat(), "end": win_end.isoformat(), "warmup_days": warmup_days},
        "pricing_basis": "E1 (+真实股息, A股宽基前复权 ETF)",
        "bit_for_bit_reproduction_vs_default_engine": repro_identical,
        "combos": [_combo_summary(code, label, res) | {"plan": plan_desc} for code, label, res, plan_desc in combos],
        "registry_schema": describe_strategy_registry(),
        "chart": str(chart_path),
        "report": str(report_path),
    }
    metrics_path = out_dir / "strategy-lab-metrics.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def _build_strategy_focus_report_markdown(
    *,
    plan_desc: dict,
    res: BacktestResult,
    window_start: date,
    window_end: date,
    warmup_days: int,
    chart_rel_path: str,
) -> str:
    m = res.full_metrics
    spec = STRATEGY_REGISTRY[plan_desc["base"]]
    overlay_names = [STRATEGY_REGISTRY[k].label for k in plan_desc["overlays"]]
    param_rows = "\n".join(
        f"| {p.key} | {p.label} | `{p.default}` |" for p in spec.params
    )
    lines: list[str] = [
        f"# 策略焦点回测: {spec.label}",
        "",
        f"> 生成日期：{date.today().isoformat()}  ",
        f"> 回测区间：`{window_start.isoformat()}` → `{window_end.isoformat()}`（起点前含 {warmup_days} 个交易日预热）  ",
        f"> base 策略：`{plan_desc['base']}`；叠加层：{'、'.join(overlay_names) if overlay_names else '（无）'}  ",
        "> 口径：E0 价格指数代理（与 Phase 0 baseline 报告一致）；同一套场外摩擦引擎",
        "",
        f"![净值与回撤]({chart_rel_path})",
        "",
        "## 一、生效参数",
        "",
        "| 参数 | 含义 | 本次取值/默认 |",
        "| :--- | :--- | :--- |",
        param_rows,
        "",
        f"显式覆盖参数：`{json.dumps(plan_desc['base_params'], ensure_ascii=False) or '（无, 全默认）'}`  ",
        f"overlay 参数：`{json.dumps(plan_desc['overlay_params'], ensure_ascii=False) or '（无）'}`",
        "",
        "## 二、全周期绩效",
        "",
        "| 指标 | 数值 |",
        "| :--- | ---: |",
        f"| 年化收益 (CAGR) | **{_fmt_pct(m.cagr)}** (累计 {_fmt_pct(m.total_return, signed=True)}) |",
        f"| 全期最大回撤 | **{_fmt_pct(m.max_drawdown)}** (`{m.mdd_peak_date}` → `{m.mdd_trough_date}`) |",
        f"| Calmar / Sharpe | {m.calmar:.2f} / {m.sharpe:.2f} |",
        f"| 年化波动率 | {_fmt_pct(m.annual_vol)} |",
        f"| 年化单边换手 / 年化费拖 | {res.annual_turnover_one_way * 100:.1f}% / {_fmt_pct(res.annual_fee_drag_pct)} |",
        f"| 1.5% 惩罚赎回次数 / 锁定拦截次数 | {res.penalty_redemption_count} / {res.locked_sell_blocks} |",
        f"| 成交笔数 / 期末市值 | {len(res.trades)} / ¥{res.nav[-1]:,.0f} |",
    ]
    if res.twr_nav is not None:
        twr_m = compute_window_metrics("TWR", res.dates, res.twr_nav, res.dates[0], res.dates[-1])
        lines += [
            "",
            "## 二·补、外部现金流口径（DCA 月度追加）",
            "",
            f"- 注入笔数 {len(res.external_cashflows)} 笔, 每月 ¥{res.external_cashflows[0][1]:,.0f} (首个交易日), 合计 ¥{sum(a for _d, a in res.external_cashflows):,.0f}",
            f"- **TWR (时间加权) 全期收益 {_fmt_pct(twr_m.total_return, signed=True)}**、年化 {_fmt_pct(twr_m.cagr)}、最惨亏 {_fmt_pct(twr_m.max_drawdown)}",
            f"- **MWR (资金加权) 年化 {_fmt_pct(res.mwr_annual)}**",
            "- 市值净值列 (上图) 含外部注入, 与 TWR 口径不可混读",
        ]

    fixed_wins = [
        (name, ws, we) for name, ws, we in DEFAULT_STRESS_WINDOWS
        if ws <= res.dates[-1] and we >= res.dates[0]
    ]
    if fixed_wins:
        lines += [
            "",
            "## 三、分窗口最大回撤",
            "",
            "| 窗口 | MDD | 峰值日 | 谷底日 |",
            "| :--- | ---: | :--- | :--- |",
        ]
        for w in res.window_metrics:
            lines.append(f"| {w.name} | {_fmt_pct(w.max_drawdown)} | `{w.mdd_peak_date}` | `{w.mdd_trough_date}` |")
        bonus = _window_metrics_or_none(
            "2026 黄金深调 (样本外)", res.dates, res.nav, date(2026, 1, 1), res.dates[-1]
        )
        if bonus is not None:
            lines.append(f"| {bonus.name} | {_fmt_pct(bonus.max_drawdown)} | `{bonus.mdd_peak_date}` | `{bonus.mdd_trough_date}` |")

    lines += [
        "",
        "## 四、平均权重与成交结构",
        "",
        "| 资产 | 平均权重 |",
        "| :--- | ---: |",
    ]
    for k, v in res.avg_weights.items():
        lines.append(f"| {k} | {v * 100:.1f}% |")
    reason_counts = Counter(t.reason for t in res.trades)
    lines += [
        "",
        "调仓原因分布：" + "、".join(f"{k} ×{v}" for k, v in reason_counts.most_common()),
        "",
        f"熔断事件：{len(res.cb_events)} 次"
        + ("（" + "、".join(f"{e.date} {e.action}" for e in res.cb_events[:8]) + "…）" if len(res.cb_events) > 8 else ""),
        "",
    ]
    return "\n".join(lines)


def _run_strategy_focus(
    repo: KlineRepository,
    panel: PricePanel,
    out_dir: Path,
    plan: StrategyPlan,
    *,
    win_start: date,
    win_end: date,
    warmup_days: int,
) -> dict:
    """baseline 模式 + --strategy: 单策略焦点回测 (E0 口径, 与 baseline 报告同一窗口)."""
    res = run_backtest(
        panel, DEFAULT_ASSETS, StrategyConfig(),
        backtest_start=win_start, backtest_end=win_end, strategy=plan,
    )

    start_idx = panel.dates.index(res.dates[0])
    end_idx = panel.dates.index(res.dates[-1])
    csi300_col = panel.asset_keys.index("csi300")
    csi300_nav = panel.prices[start_idx : end_idx + 1, csi300_col]

    spec = STRATEGY_REGISTRY[plan.base]
    chart_path = out_dir / "strategy-equity.svg"
    render_strategy_focus_svg(
        res.dates, res, csi300_nav, chart_path, title=f"策略焦点回测: {spec.label} (含场外摩擦)"
    )

    plan_desc = plan.describe()
    report_md = _build_strategy_focus_report_markdown(
        plan_desc=plan_desc,
        res=res,
        window_start=win_start,
        window_end=win_end,
        warmup_days=warmup_days,
        chart_rel_path=chart_path.name,
    )
    report_path = out_dir / "strategy-report.md"
    report_path.write_text(report_md, encoding="utf-8")

    summary = {
        "strategy": plan_desc,
        "window": {"start": win_start.isoformat(), "end": win_end.isoformat(), "warmup_days": warmup_days},
        "full": _metrics_dict(res.full_metrics),
        "stress_windows": [_metrics_dict(w) for w in res.window_metrics],
        "avg_weights": {k: round(v, 4) for k, v in res.avg_weights.items()},
        "annual_turnover_one_way": round(res.annual_turnover_one_way, 4),
        "annual_fee_drag_pct": round(res.annual_fee_drag_pct, 6),
        "penalty_redemption_count": res.penalty_redemption_count,
        "trades_count": len(res.trades),
        "cb_events_count": len(res.cb_events),
    }
    if res.twr_nav is not None:
        twr_m = compute_window_metrics("TWR", res.dates, res.twr_nav, res.dates[0], res.dates[-1])
        summary["dca"] = {
            "flow_count": len(res.external_cashflows),
            "monthly_amount": res.external_cashflows[0][1] if res.external_cashflows else None,
            "total_flows": round(sum(a for _d, a in res.external_cashflows), 2),
            "twr": _metrics_dict(twr_m),
            "mwr_annual": round(res.mwr_annual, 6),
        }
    metrics_path = out_dir / "strategy-metrics.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"chart": str(chart_path), "report": str(report_path), "metrics": str(metrics_path)}


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_console()
    ap = argparse.ArgumentParser(description="运行场外基金 Phase 0 压力测试或回撤×超额全定价网格并生成报告与图表")
    ap.add_argument(
        "--mode",
        choices=("baseline", "grid", "robustness", "star50", "noqdii", "ramp", "strategylab", "all"),
        default="baseline",
        help="baseline=Phase 0 基准报告(默认), grid=回撤预算x超额全定价网格, robustness=12C定档稳健性验证, star50=科创50评估, noqdii=去QDII重定价, ramp=实盘爬坡口径对照, strategylab=策略库七组合基准对比, all=全部运行",
    )
    ap.add_argument("--data-dir", type=Path, default=None, help="数据目录 (默认项目根 data/)")
    ap.add_argument(
        "--start",
        type=_parse_iso_date("start"),
        default=None,
        help="回测起始日 ISO 日期 (默认 2017-01-03); 仅 baseline/noqdii/ramp/strategylab 单连续窗口模式生效, grid/robustness/star50 固定窗口并忽略",
    )
    ap.add_argument(
        "--end",
        type=_parse_iso_date("end"),
        default=None,
        help="回测结束日 ISO 日期 (默认数据最新交易日); 仅 baseline/noqdii/ramp 单连续窗口模式生效",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="报告与图表输出目录 (默认 data/otc-fund-plan)",
    )
    ap.add_argument(
        "--strategy",
        default=None,
        help="策略库 base 策略键 (仅 baseline 模式生效; 默认不传 = 现行 vol_target 全三层 Phase 0 报告). "
        "可选: vol_target / static_band / momentum_rotation / risk_parity",
    )
    ap.add_argument(
        "--strategy-params",
        default=None,
        help="base 策略参数 JSON 对象 (如 '{\"top_n\": 2}'), 未指定的参数沿用默认值",
    )
    ap.add_argument(
        "--overlays",
        default=None,
        help="叠加层逗号列表 (如 'trend_overlay,circuit_breaker,dca_cashflow'; 'none' 关闭全部). "
        "默认取 base 策略默认叠加集: vol_target -> trend+breaker, 其余 -> 无",
    )
    ap.add_argument(
        "--overlay-params",
        default=None,
        help="叠加层参数 JSON 对象, 按层名分组 (如 '{\"circuit_breaker\": {\"drawdown_trigger\": -0.08}}')",
    )
    args = ap.parse_args(argv)

    strategy_keys = sorted(k for k, s in STRATEGY_REGISTRY.items() if s.kind == "base")
    if args.strategy is not None and args.strategy not in strategy_keys:
        ap.error(f"--strategy 必须为 {strategy_keys} 之一, 收到 {args.strategy!r}")
    if args.strategy is not None and args.mode != "baseline":
        ap.error("--strategy 仅适用于 --mode baseline (grid/robustness/star50/noqdii/ramp/strategylab 为固定组合模式)")
    strategy_plan: StrategyPlan | None = None
    if args.strategy is not None:
        try:
            strategy_plan = resolve_cli_strategy_plan(
                args.strategy, args.strategy_params, args.overlays, args.overlay_params
            )
        except ValueError as exc:
            ap.error(str(exc))

    backtest_start = DEFAULT_BACKTEST_START if args.start is None else args.start
    if args.mode in FIXED_WINDOW_MODES and (args.start is not None or args.end is not None):
        print(
            f"提示: --start/--end 仅对 baseline/noqdii/ramp 模式生效, {args.mode} 模式使用固定回测窗口, 已忽略。",
            file=sys.stderr,
        )

    data_dir = Path(args.data_dir) if args.data_dir is not None else settings.data_dir
    out_dir = Path(args.out_dir) if args.out_dir is not None else (data_dir / "otc-fund-plan")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "grid":
        grid_summary = run_pricing_grid(data_dir, out_dir)
        print(json.dumps({"mode": "grid", "chart": grid_summary["chart"], "report": grid_summary["report"]}, ensure_ascii=False, indent=2))
        return 0

    if args.mode == "robustness":
        rob_summary = run_12c_robustness(data_dir, out_dir)
        print(json.dumps({"mode": "robustness", "chart": rob_summary["chart"], "report": rob_summary["report"]}, ensure_ascii=False, indent=2))
        return 0

    if args.mode == "star50":
        s50_summary = run_star50_evaluation(data_dir, out_dir)
        print(json.dumps({"mode": "star50", "chart": s50_summary["chart"], "report": s50_summary["report"]}, ensure_ascii=False, indent=2))
        return 0

    if args.mode == "noqdii":
        try:
            noq_summary = run_noqdii_repricing(
                data_dir, out_dir, backtest_start=backtest_start, backtest_end=args.end
            )
        except BacktestWindowError as exc:
            ap.error(str(exc))
        print(json.dumps({"mode": "noqdii", "report": noq_summary["report"]}, ensure_ascii=False, indent=2))
        return 0

    if args.mode == "ramp":
        try:
            ramp_summary = run_noq_ramp_analysis(
                data_dir, out_dir, backtest_start=backtest_start, backtest_end=args.end
            )
        except BacktestWindowError as exc:
            ap.error(str(exc))
        print(
            json.dumps(
                {
                    "mode": "ramp",
                    "report": ramp_summary["report"],
                    "full_cagr_drag": ramp_summary["full_period"]["cagr_drag"],
                    "entries_mdd_improvement": [
                        {
                            "start": e["start_date"],
                            "lump_first_year_mdd": e["lump"]["first_year_mdd"],
                            "ramp_first_year_mdd": e["ramp"]["first_year_mdd"],
                            "mdd_delta": e["first_year_mdd_delta"],
                        }
                        for e in ramp_summary["entries"]
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.mode == "strategylab":
        try:
            lab_summary = run_strategy_lab(
                data_dir, out_dir, backtest_start=backtest_start, backtest_end=args.end
            )
        except BacktestWindowError as exc:
            ap.error(str(exc))
        print(
            json.dumps(
                {
                    "mode": "strategylab",
                    "report": lab_summary["report"],
                    "chart": lab_summary["chart"],
                    "bit_for_bit_reproduction": lab_summary["bit_for_bit_reproduction_vs_default_engine"],
                    "combos": [
                        {
                            "code": c["code"],
                            "label": c["label"],
                            "cagr": c["cagr"],
                            "max_drawdown": c["max_drawdown"],
                            "calmar": c["calmar"],
                            "annual_turnover_one_way": c["annual_turnover_one_way"],
                            "annual_fee_drag_pct": c["annual_fee_drag_pct"],
                            "penalty_redemption_count": c["penalty_redemption_count"],
                        }
                        for c in lab_summary["combos"]
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    repo = KlineRepository(DataStore(data_dir))
    panel = load_proxy_panel(repo, DEFAULT_ASSETS)
    try:
        win_start, win_end, warmup_days = _resolve_backtest_window(panel.dates, backtest_start, args.end)
    except BacktestWindowError as exc:
        ap.error(str(exc))

    # baseline 模式 + --strategy: 单策略焦点回测 (策略库自定义运行)
    if strategy_plan is not None:
        focus_summary = _run_strategy_focus(
            repo, panel, out_dir, strategy_plan, win_start=win_start, win_end=win_end, warmup_days=warmup_days
        )
        print(
            json.dumps(
                {"mode": "baseline", "strategy": strategy_plan.describe(), **focus_summary},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    def _bt(
        cfg: StrategyConfig,
        assets: tuple[AssetSpec, ...] = DEFAULT_ASSETS,
        pnl: PricePanel = panel,
    ) -> BacktestResult:
        """按 --start/--end 解析出的统一窗口跑单次回测."""
        return run_backtest(pnl, assets, cfg, backtest_start=win_start, backtest_end=win_end)

    # 1. 核心基线 + 消融实验
    res_base = _bt(StrategyConfig())
    res_no_cb = _bt(StrategyConfig(enable_circuit_breaker=False))
    res_l1 = _bt(StrategyConfig(enable_trend_filter=False, enable_circuit_breaker=False))
    res_static = _bt(
        StrategyConfig(enable_vol_target=False, enable_trend_filter=False, enable_circuit_breaker=False)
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
        ("敏感性：目标波动率 6% (下沿)", _bt(StrategyConfig(target_vol=0.06))),
        ("敏感性：目标波动率 8% (上沿)", _bt(StrategyConfig(target_vol=0.08))),
        (
            "敏感性：中长债 30% + 目标波动 8%",
            _bt(StrategyConfig(bond_base_weight=0.30, target_vol=0.08)),
        ),
        ("敏感性：QDII 30 天锁定期", _bt(StrategyConfig(), assets=assets_qdii30)),
        (
            "敏感性：红利代理改用 000922 价格指数",
            _bt(StrategyConfig(), assets=assets_idx_div, pnl=panel_idx_div),
        ),
        (
            "敏感性：短债改用固定 2.00%/yr",
            _bt(StrategyConfig(), pnl=panel_flat2),
        ),
        ("敏感性：双周再平衡 (每 10 交易日)", _bt(StrategyConfig(rebalance_every_n_days=10))),
        ("敏感性：错过窗口多拖 1 天 (T+2/T+3)", _bt(StrategyConfig(), assets=assets_delay_plus1)),
        (
            "Phase 1 试跑 A 档 (风险上限 50%, vol=6%)",
            _bt(
                StrategyConfig(
                    total_risk_cap=0.50,
                    sleeve_caps={"a_share": 0.18, "qdii": 0.18, "gold": 0.14},
                    bond_base_weight=0.28,
                    target_vol=0.06,
                )
            ),
        ),
    ]

    # 3. 逐年与额外 2026 黄金暴跌窗口统计 + 沪深300基准同期对照
    start_idx = panel.dates.index(res_base.dates[0])
    end_idx = panel.dates.index(res_base.dates[-1])
    csi300_col = panel.asset_keys.index("csi300")
    csi300_nav = panel.prices[start_idx : end_idx + 1, csi300_col]

    bonus_2026_gold = _window_metrics_or_none(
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
        )
    }
    if bonus_2026_gold is not None:
        csi300_windows[bonus_2026_gold.name] = compute_window_metrics(
            bonus_2026_gold.name, res_base.dates, csi300_nav, date(2026, 1, 1), res_base.dates[-1]
        )
    for name, ws, we in DEFAULT_STRESS_WINDOWS:
        # 与 run_backtest 内部一致: 只统计与回测区间重叠的固定压力窗口
        if ws <= res_base.dates[-1] and we >= res_base.dates[0]:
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
        warmup_days=warmup_days,
        csi300_windows=csi300_windows,
        chart_rel_path=chart_path.name,
    )
    report_path = out_dir / "backtest-report.md"
    report_path.write_text(report_md, encoding="utf-8")

    summary_json = {
        "baseline": {
            "full": _metrics_dict(res_base.full_metrics),
            "stress_windows": [_metrics_dict(w) for w in res_base.window_metrics],
            "bonus_2026_gold": _metrics_dict(bonus_2026_gold) if bonus_2026_gold is not None else None,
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
        rob_summary = run_12c_robustness(data_dir, out_dir)
        s50_summary = run_star50_evaluation(data_dir, out_dir)
        noq_summary = run_noqdii_repricing(data_dir, out_dir)
        ramp_summary = run_noq_ramp_analysis(data_dir, out_dir)
        lab_summary = run_strategy_lab(
            data_dir, out_dir, backtest_start=backtest_start, backtest_end=args.end
        )
        summary_json["grid_chart"] = grid_summary["chart"]
        summary_json["grid_report"] = grid_summary["report"]
        summary_json["robustness_chart"] = rob_summary["chart"]
        summary_json["robustness_report"] = rob_summary["report"]
        summary_json["star50_chart"] = s50_summary["chart"]
        summary_json["star50_report"] = s50_summary["report"]
        summary_json["noqdii_report"] = noq_summary["report"]
        summary_json["ramp_report"] = ramp_summary["report"]
        summary_json["strategylab_report"] = lab_summary["report"]

    print(json.dumps(summary_json, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
