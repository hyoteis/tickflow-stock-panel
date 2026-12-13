"""run_otc_backtest CLI --start/--end 日期窗口解析与预热校验单测.

覆盖 ISO 日期解析、窗口对齐到实际交易日、预热不足的友好报错
(含数据起点与最早可起跑日)、端点顺序校验以及不重叠固定窗口的 None 降级.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta

import numpy as np
import pytest

from scripts.run_otc_backtest import (
    DEFAULT_BACKTEST_START,
    FIXED_WINDOW_MODES,
    BacktestWindowError,
    _parse_iso_date,
    _resolve_backtest_window,
    _window_metrics_or_none,
)


def _biz_dates(n: int, start: date = date(2020, 1, 1)) -> list[date]:
    """生成 n 个连续工作日 (跳过周六/周日) 的合成交易日历."""
    out: list[date] = []
    d = start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


class TestParseIsoDate:
    def test_valid_iso_date(self) -> None:
        assert _parse_iso_date("start")("2020-01-02") == date(2020, 1, 2)

    def test_invalid_format_raises_argument_type_error(self) -> None:
        with pytest.raises(argparse.ArgumentTypeError, match="YYYY-MM-DD"):
            _parse_iso_date("start")("2020/01/02")

    def test_nonsense_string_raises(self) -> None:
        with pytest.raises(argparse.ArgumentTypeError, match="--end"):
            _parse_iso_date("end")("not-a-date")


class TestResolveBacktestWindow:
    def test_start_aligns_to_first_trading_day_and_end_defaults_to_last(self) -> None:
        dates = _biz_dates(300)
        # 2020-07-04 是周六 (预热 120 交易日已满足), 起点应顺延到下一个交易日 2020-07-06
        win_start, win_end, warmup = _resolve_backtest_window(dates, date(2020, 7, 4), None)
        assert win_start == date(2020, 7, 6)
        assert win_end == dates[-1]
        assert warmup == dates.index(date(2020, 7, 6))

    def test_end_beyond_data_clips_to_last_trading_day(self) -> None:
        dates = _biz_dates(200)
        win_start, win_end, _ = _resolve_backtest_window(dates, dates[150], date(2021, 6, 30))
        assert win_start == dates[150]
        assert win_end == dates[-1]

    def test_end_before_start_raises_with_clear_message(self) -> None:
        dates = _biz_dates(200)
        with pytest.raises(BacktestWindowError, match="早于起点"):
            _resolve_backtest_window(dates, dates[150], dates[100])

    def test_start_after_data_end_raises_with_data_range(self) -> None:
        dates = _biz_dates(200)
        with pytest.raises(BacktestWindowError, match=str(dates[-1])):
            _resolve_backtest_window(dates, dates[-1] + timedelta(days=10), None)

    def test_insufficient_warmup_reports_data_start_and_earliest_runnable(self) -> None:
        dates = _biz_dates(200)  # 100 个交易日 < 预热要求 120
        s_idx = 100
        with pytest.raises(BacktestWindowError) as excinfo:
            _resolve_backtest_window(dates, dates[s_idx], None)
        msg = str(excinfo.value)
        # 错误信息必须说明: 数据从哪天开始、需要多少预热、最早可从哪天起跑
        assert str(dates[0]) in msg
        assert str(dates[120]) in msg
        assert "120" in msg
        assert f"仅有 {s_idx} 个交易日预热" in msg

    def test_exact_minimum_warmup_passes(self) -> None:
        dates = _biz_dates(200)
        win_start, win_end, warmup = _resolve_backtest_window(dates, dates[120], None)
        assert warmup == 120
        assert win_start == dates[120]
        assert win_end == dates[-1]

    def test_end_partial_window(self) -> None:
        dates = _biz_dates(300)
        win_start, win_end, _ = _resolve_backtest_window(dates, dates[150], dates[200])
        assert (win_start, win_end) == (dates[150], dates[200])


class TestWindowMetricsOrNone:
    def test_overlapping_window_computes_metrics(self) -> None:
        dates = _biz_dates(20)
        nav = np.linspace(1.0, 1.2, 20)
        m = _window_metrics_or_none("w", dates, nav, dates[5], dates[10])
        assert m is not None
        assert m.trading_days == 6

    def test_disjoint_window_returns_none(self) -> None:
        dates = _biz_dates(20)
        nav = np.linspace(1.0, 1.2, 20)
        assert _window_metrics_or_none("w", dates, nav, date(2019, 1, 1), date(2019, 12, 31)) is None

    def test_single_day_overlap_returns_none(self) -> None:
        dates = _biz_dates(20)
        nav = np.linspace(1.0, 1.2, 20)
        # 窗口只覆盖最后一个交易日 (不足 2 天)
        assert _window_metrics_or_none("w", dates, nav, dates[19], dates[19]) is None


class TestModeWindowContract:
    def test_default_start_is_2017_01_03(self) -> None:
        assert DEFAULT_BACKTEST_START.isoformat() == "2017-01-03"

    def test_fixed_window_modes_do_not_include_windowed_modes(self) -> None:
        assert set(FIXED_WINDOW_MODES) == {"grid", "robustness", "star50"}
