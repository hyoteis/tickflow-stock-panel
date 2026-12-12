"""ETF 前复权因子反推与同步降级路径单元测试 (适配 upstream deadline/明细列/merge store)."""
from __future__ import annotations

import functools
import time
from datetime import date, datetime
from types import SimpleNamespace

import polars as pl
import pytest

from app.data_providers.capability_set import Cap, CapabilityLimits, CapabilitySet
from app.indicators.pipeline import _apply_adj_factor
from app.repository import DataStore, KlineRepository
from app.services import index_sync, kline_sync
from app.services.kline_sync import ADJ_DETAIL_COLS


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


def test_sync_daily_batch_passes_adjust_through_deadline_wrapper(monkeypatch):
    """验证 sync_daily_batch 将 adjust 参数透传给 SDK 且保留 deadline 包装与紧凑解析。"""
    seen_kwargs: list[dict] = []
    ts_ms = int(datetime(2022, 1, 14, 15, 0).timestamp() * 1000)

    class _FakeKlines:
        @staticmethod
        def batch(symbols, **kwargs):
            seen_kwargs.append({"symbols": list(symbols), **kwargs})
            return {
                symbols[0]: {
                    "timestamp": [ts_ms],
                    "open": [1.0],
                    "high": [1.02],
                    "low": [0.99],
                    "close": [1.01],
                    "volume": [1000.0],
                    "amount": [1010.0],
                }
            }

    monkeypatch.setattr(kline_sync, "get_client", lambda: SimpleNamespace(klines=_FakeKlines))

    df_range = kline_sync.sync_daily_batch(
        ["513100.SH"],
        start_time=datetime(2022, 1, 1),
        end_time=datetime(2022, 1, 31),
        adjust="forward",
    )
    df_count = kline_sync.sync_daily_batch(["513100.SH"], count=10, adjust="forward")
    df_default = kline_sync.sync_daily_batch(["513100.SH"], count=10)

    assert not df_range.is_empty()
    assert not df_count.is_empty()
    assert not df_default.is_empty()
    assert seen_kwargs[0]["adjust"] == "forward"
    assert seen_kwargs[0]["as_dataframe"] is False
    assert seen_kwargs[1]["adjust"] == "forward"
    assert seen_kwargs[2]["adjust"] == "none"


def test_sync_daily_batch_adjust_forward_timeout_keeps_heartbeat(monkeypatch):
    """adjust='forward' 分块挂死超时时同样走 deadline 失败路径、上报 failed_out 并推进心跳。"""
    real = kline_sync._sdk_call_with_deadline
    monkeypatch.setattr(kline_sync, "_sdk_call_with_deadline", functools.partial(real, timeout_s=0.1))

    class _HangingKlines:
        @staticmethod
        def batch(*args, **kwargs):
            assert kwargs.get("adjust") == "forward"
            time.sleep(2)

    monkeypatch.setattr(kline_sync, "get_client", lambda: SimpleNamespace(klines=_HangingKlines))

    beats: list[tuple[int, int]] = []
    failed: list[str] = []
    df = kline_sync.sync_daily_batch(
        ["513100.SH", "513500.SH"],
        count=10,
        batch_size=1,
        rpm=None,
        on_chunk_done=lambda cur, tot: beats.append((cur, tot)),
        failed_out=failed,
        adjust="forward",
    )
    assert df.is_empty()
    assert sorted(failed) == ["513100.SH", "513500.SH"]
    assert beats == [(1, 2), (2, 2)]


def test_sync_etf_adj_factor_from_forward_persists_with_detail_schema_and_merge_semantics(
    tmp_path, monkeypatch
):
    """验证 sync_etf_adj_factor_from_forward 复用 _merge_adj_factor_store:
    - 写入统一 ADJ_DETAIL_COLS schema
    - 首次写入返回新增行数与变化标的
    - 同值幂等重跑返回 (0, []), 不触发无谓 enriched 重算
    - 因子值修正时返回 (0, [sym])
    """
    repo = KlineRepository(DataStore(tmp_path))
    capset = CapabilitySet({Cap.KLINE_DAILY_BATCH: CapabilityLimits(rpm=60, batch=50)})

    dates = [date(2022, 1, 12), date(2022, 1, 14)]
    factor_box = [5.0]

    def fake_sync_daily_batch(symbols, **kwargs):
        assert symbols == ["513100.SH"]
        if kwargs.get("adjust") == "forward":
            return _make_daily("513100.SH", dates, [5.0 / factor_box[0], 1.0])
        return _make_daily("513100.SH", dates, [5.0, 1.0])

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
    assert saved.columns == ["symbol", "trade_date", "ex_factor", *ADJ_DETAIL_COLS]
    assert saved.height == 1
    assert saved["trade_date"][0] == date(2022, 1, 14)
    assert saved["ex_factor"][0] == pytest.approx(5.0, rel=1e-12)
    assert all(saved[c][0] is None for c in ADJ_DETAIL_COLS)

    # 幂等重跑: 行数不增、ex_factor 未变 -> affected 为空 (对齐 upstream _merge_adj_factor_store 契约)
    added2, affected2 = index_sync.sync_etf_adj_factor_from_forward(
        ["513100.SH"],
        repo,
        capset,
        start_time=datetime(2022, 1, 1),
        end_time=datetime(2022, 12, 31),
    )
    assert added2 == 0
    assert affected2 == []
    assert pl.read_parquet(out).height == 1

    # 同键因子值修正 (>1e-9) -> 行数不增, 但该标的计入 changed
    factor_box[0] = 5.01
    added3, affected3 = index_sync.sync_etf_adj_factor_from_forward(
        ["513100.SH"],
        repo,
        capset,
        start_time=datetime(2022, 1, 1),
        end_time=datetime(2022, 12, 31),
    )
    assert added3 == 0
    assert affected3 == ["513100.SH"]
    assert pl.read_parquet(out)["ex_factor"][0] == pytest.approx(5.01, rel=1e-12)


def test_sync_etf_adj_factor_from_forward_surfaces_failures_and_heartbeat(tmp_path, monkeypatch):
    """部分分块失败时透出 failed_out 且保持 on_chunk_done 心跳推进。"""
    repo = KlineRepository(DataStore(tmp_path))
    capset = CapabilitySet({Cap.KLINE_DAILY_BATCH: CapabilityLimits(rpm=None, batch=1)})

    def fake_sync_daily_batch(symbols, **kwargs):
        if kwargs.get("failed_out") is not None:
            kwargs["failed_out"].extend(symbols)
        return pl.DataFrame()

    monkeypatch.setattr(kline_sync, "sync_daily_batch", fake_sync_daily_batch)
    monkeypatch.setattr(index_sync.preferences, "get_index_daily_batch_size", lambda: 1)

    beats: list[tuple[int, int]] = []
    failed: list[str] = []
    added, affected = index_sync.sync_etf_adj_factor_from_forward(
        ["513100.SH", "513500.SH"],
        repo,
        capset,
        on_chunk_done=lambda cur, tot: beats.append((cur, tot)),
        failed_out=failed,
    )
    assert added == 0
    assert affected == []
    assert sorted(failed) == ["513100.SH", "513500.SH"]
    assert beats == [(1, 2), (2, 2)]


def test_sync_etf_adj_factor_from_forward_skips_without_batch_cap(tmp_path):
    """无 KLINE_DAILY_BATCH 能力时 fail-closed 返回空。"""
    repo = KlineRepository(DataStore(tmp_path))
    empty_capset = CapabilitySet({})
    added, affected = index_sync.sync_etf_adj_factor_from_forward(
        ["513100.SH"], repo, empty_capset,
    )
    assert added == 0
    assert affected == []
