"""ETF 前复权因子反推与同步降级路径单元测试。"""
from __future__ import annotations

from datetime import date, datetime

import polars as pl
import pytest

from app.indicators.pipeline import _apply_adj_factor
from app.services import index_sync, kline_sync
from app.tickflow.capabilities import Cap, CapabilityLimits, CapabilitySet
from app.tickflow.repository import DataStore, KlineRepository


def _make_daily(symbol: str, dates: list[date], closes: list[float]) -> pl.DataFrame:
    return pl.DataFrame({
        "symbol": [symbol] * len(dates),
        "date": dates,
        "open": closes,
        "high": [c * 1.01 for c in closes],
        "low": [c * 0.99 for c in closes],
        "close": closes,
        "volume": [1000.0] * len(dates),
        "amount": [10000.0] * len(dates),
    })


def test_derive_adj_factors_split_and_dividend_roundtrip():
    """拆分(5x) + 分红(1.05x)双事件反推后, 经 _apply_adj_factor 应精确还原前复权价。"""
    dates = [
        date(2022, 1, 10),
        date(2022, 1, 11),
        date(2022, 1, 12),  # 1:5 拆分
        date(2022, 1, 13),
        date(2022, 6, 15),  # 5% 分红除息
        date(2022, 6, 16),
    ]
    raw_closes = [5.00, 5.10, 1.04, 1.06, 1.00, 1.02]
    # 真实累积因子: [1, 1, 5, 5, 5.25, 5.25], total = 5.25
    ratios = [1 / 5.25, 1 / 5.25, 5 / 5.25, 5 / 5.25, 1.0, 1.0]
    fwd_closes = [c * r for c, r in zip(raw_closes, ratios, strict=True)]

    raw_none = _make_daily("513100.SH", dates, raw_closes)
    raw_fwd = _make_daily("513100.SH", dates, fwd_closes)

    derived = kline_sync.derive_adj_factors_from_forward(raw_none, raw_fwd)
    assert derived.height == 2
    assert derived["trade_date"].to_list() == [date(2022, 1, 12), date(2022, 6, 15)]
    assert derived["ex_factor"].to_list()[0] == pytest.approx(5.0, rel=1e-12)
    assert derived["ex_factor"].to_list()[1] == pytest.approx(1.05, rel=1e-12)

    reconstructed = _apply_adj_factor(raw_none, derived)
    for got, want in zip(reconstructed["close"].to_list(), fwd_closes, strict=True):
        assert got == pytest.approx(want, rel=1e-12)


def test_derive_adj_factors_no_events_and_edge_cases():
    """无除权事件、空表、单行、零价均安全返回空表。"""
    dates = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
    raw_same = _make_daily("518880.SH", dates, [4.5, 4.6, 4.55])
    assert kline_sync.derive_adj_factors_from_forward(raw_same, raw_same).is_empty()

    empty = pl.DataFrame()
    assert kline_sync.derive_adj_factors_from_forward(empty, raw_same).is_empty()
    assert kline_sync.derive_adj_factors_from_forward(raw_same, empty).is_empty()

    single = _make_daily("518880.SH", [date(2024, 1, 2)], [4.5])
    assert kline_sync.derive_adj_factors_from_forward(single, single).is_empty()

    zero_df = _make_daily("518880.SH", dates, [0.0, 4.5, 4.6])
    assert kline_sync.derive_adj_factors_from_forward(zero_df, zero_df).is_empty()


def test_sync_etf_adj_factor_from_forward_persists_and_merges(tmp_path, monkeypatch):
    """验证 sync_etf_adj_factor_from_forward 原子写入 adj_factor_etf/all.parquet 且幂等合并。"""
    repo = KlineRepository(DataStore(tmp_path))
    capset = CapabilitySet({Cap.KLINE_DAILY_BATCH: CapabilityLimits(rpm=60, batch=50)})

    dates = [date(2022, 1, 12), date(2022, 1, 14)]
    raw_none = _make_daily("513100.SH", dates, [5.0, 1.0])
    raw_fwd = _make_daily("513100.SH", dates, [1.0, 1.0])

    def fake_sync_daily_batch(symbols, **kwargs):
        assert symbols == ["513100.SH"]
        return raw_fwd if kwargs.get("adjust") == "forward" else raw_none

    monkeypatch.setattr(kline_sync, "sync_daily_batch", fake_sync_daily_batch)

    added, affected = index_sync.sync_etf_adj_factor_from_forward(
        ["513100.SH"],
        repo,
        capset,
        start_time=datetime(2022, 1, 1),
        end_time=datetime(2022, 12, 31),
    )
    assert added == 1
    assert affected == ["513100.SH"]

    out = tmp_path / "adj_factor_etf" / "all.parquet"
    assert out.exists()
    saved = pl.read_parquet(out)
    assert saved.height == 1
    assert saved["trade_date"][0] == date(2022, 1, 14)
    assert saved["ex_factor"][0] == pytest.approx(5.0, rel=1e-12)

    # 幂等重跑不产生重复行
    added2, affected2 = index_sync.sync_etf_adj_factor_from_forward(
        ["513100.SH"],
        repo,
        capset,
        start_time=datetime(2022, 1, 1),
        end_time=datetime(2022, 12, 31),
    )
    assert added2 == 0
    assert affected2 == ["513100.SH"]
    assert pl.read_parquet(out).height == 1


def test_sync_etf_adj_factor_from_forward_skips_without_batch_cap(tmp_path):
    """无 KLINE_DAILY_BATCH 能力时 fail-closed 返回空。"""
    repo = KlineRepository(DataStore(tmp_path))
    empty_capset = CapabilitySet({})
    added, affected = index_sync.sync_etf_adj_factor_from_forward(
        ["513100.SH"], repo, empty_capset,
    )
    assert added == 0
    assert affected == []
