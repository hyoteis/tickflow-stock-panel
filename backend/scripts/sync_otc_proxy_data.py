#!/usr/bin/env python
"""场外基金计划 Phase 0 -- 代理资产池历史数据同步脚本.

复用项目现有的数据源与存储管道 (TickFlow + index_sync + KlineRepository):
  - 指数写入 data/kline_index_daily 与 data/kline_index_enriched
  - ETF 写入 data/kline_etf_daily, data/adj_factor_etf 与 data/kline_etf_enriched
  - 免费档无 ex_factors 权限时自动通过不复权/前复权日K比值推导 adj_factor_etf

默认起始日期 2016-01-01, 为 2017-01-01 起跑的 MA120 与 60 日波动率提供完整预热期.

用法 (从仓库根目录或 backend/ 运行):
    backend/.venv/Scripts/python.exe -m scripts.sync_otc_proxy_data
    backend/.venv/Scripts/python.exe -m scripts.sync_otc_proxy_data --start 2016-01-01 --dry-run
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
from datetime import date, datetime
from pathlib import Path

import polars as pl

from app.config import settings
from app.data_providers.capability_set import Cap
from app.repository import DataStore, KlineRepository
from app.services import index_sync
from app.tickflow import policy

logger = logging.getLogger(__name__)

# A 股宽基与基准指数代理 (存于 kline_index_*)
INDEX_PROXY_SYMBOLS: tuple[str, ...] = (
    "000300.SH",  # 沪深300
    "000905.SH",  # 中证500
    "000852.SH",  # 中证1000
    "000688.SH",  # 科创50指数 (2019-12-31 起, 供 588000 对照评估)
    "000922.SH",  # 中证红利 (H30269 在 TickFlow 缺失, 保留红利指数作对照)
    "000012.SH",  # 上证国债指数 (长久期利率债对照)
)

# 跨资产 ETF 代理 (存于 kline_etf_* + adj_factor_etf)
ETF_PROXY_SYMBOLS: tuple[str, ...] = (
    "510300.SH",  # 沪深300ETF华泰柏瑞 (A股宽基含股息全收益代理)
    "510500.SH",  # 中证500ETF南方 (A股宽基含股息全收益代理)
    "512100.SH",  # 中证1000ETF南方 (2016-11-04 起, A股宽基含股息全收益代理)
    "588000.SH",  # 科创50ETF华夏 (2020-11-16 上市, A股科技成长代理, 上市前不拼接)
    "518880.SH",  # 黄金ETF华安
    "513100.SH",  # 纳指ETF国泰 (QDII)
    "513500.SH",  # 标普500ETF博时 (QDII)
    "511090.SH",  # 30年国债ETF鹏扬 (2023-06-13 起)
    "511520.SH",  # 政金债ETF富国 (2022-10-25 起)
    "511260.SH",  # 十年国债ETF国泰 (2017-08-24 起, 利率债上市前代理)
    "511010.SH",  # 国债ETF国泰/5年 (2016 起, 早期利率债代理)
    "512890.SH",  # 红利低波ETF华泰柏瑞 (2019-01-18 起, 直接跟踪 H30269)
    "510880.SH",  # 红利ETF华泰柏瑞 (2016 起, 512890 上市前总收益代理)
    "511360.SH",  # 短融ETF海富通 (2020-09-25 起, 短债池代理)
    "511880.SH",  # 银华日利ETF (2016 起, 511360 上市前短债/现金代理)
)


def _configure_utf8_console() -> None:
    """避免 Windows GBK 控制台打印 TickFlow Free 提示 emoji 时抛出 UnicodeEncodeError."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            with contextlib.suppress(Exception):
                reconfigure(encoding="utf-8", errors="replace")


def summarize_coverage(
    repo: KlineRepository,
    index_symbols: list[str],
    etf_symbols: list[str],
    start: date,
    end: date,
) -> dict:
    """核对已落盘的指数/ETF 覆盖区间, 缺口与复权因子数量."""
    ref_df = repo.get_index_daily("000300.SH", start, end, columns=["symbol", "date", "close"])
    ref_dates = set(ref_df["date"].to_list()) if not ref_df.is_empty() else set()

    adj_path = repo.store.data_dir / "adj_factor_etf" / "all.parquet"
    adj_counts: dict[str, int] = {}
    if adj_path.exists():
        adj_df = pl.read_parquet(adj_path)
        if not adj_df.is_empty():
            for sym, cnt in adj_df.group_by("symbol").len().iter_rows():
                adj_counts[str(sym)] = int(cnt)

    def _inspect(asset_type: str, symbols: list[str]) -> list[dict]:
        rows: list[dict] = []
        for sym in symbols:
            df = repo.get_daily_asset(asset_type, sym, start, end, columns=["symbol", "date", "close", "raw_close"])
            if df.is_empty():
                rows.append({
                    "symbol": sym,
                    "asset_type": asset_type,
                    "rows": 0,
                    "min_date": None,
                    "max_date": None,
                    "missing_dates": [],
                    "adj_events": adj_counts.get(sym, 0),
                })
                continue
            dates = sorted(df["date"].to_list())
            dmin, dmax = dates[0], dates[-1]
            expected = {d for d in ref_dates if dmin <= d <= dmax}
            missing = sorted(d.isoformat() for d in (expected - set(dates)))
            rows.append({
                "symbol": sym,
                "asset_type": asset_type,
                "rows": len(dates),
                "min_date": dmin.isoformat(),
                "max_date": dmax.isoformat(),
                "missing_dates": missing,
                "adj_events": adj_counts.get(sym, 0),
            })
        return rows

    return {
        "data_dir": str(repo.store.data_dir),
        "requested_start": start.isoformat(),
        "requested_end": end.isoformat(),
        "reference_trading_days": len(ref_dates),
        "indices": _inspect("index", index_symbols),
        "etfs": _inspect("etf", etf_symbols),
    }


def run_sync(
    *,
    start: date,
    end: date,
    data_dir: Path | None = None,
    dry_run: bool = False,
) -> dict:
    """执行代理资产池日 K + ETF 复权因子同步."""
    target_dir = Path(data_dir) if data_dir is not None else settings.data_dir
    index_symbols = list(INDEX_PROXY_SYMBOLS)
    etf_symbols = list(ETF_PROXY_SYMBOLS)

    if dry_run:
        return {
            "mode": "dry_run",
            "data_dir": str(target_dir),
            "start": start.isoformat(),
            "end": end.isoformat(),
            "index_symbols": index_symbols,
            "etf_symbols": etf_symbols,
        }

    store = DataStore(target_dir)
    repo = KlineRepository(store)
    capset = policy.detect_capabilities(force=False)
    if not capset.has(Cap.KLINE_DAILY_BATCH):
        raise RuntimeError("当前数据源无 KLINE_DAILY_BATCH 能力, 无法批量拉取代理日 K")

    start_dt = datetime.combine(start, datetime.min.time())
    end_dt = datetime.combine(end, datetime.max.time().replace(microsecond=0))

    logger.info("同步指数与 ETF 标的维表...")
    inst_total = index_sync.sync_index_instruments(repo, pull_index=True, pull_etf=True)
    logger.info("维表同步完成: %d 只", inst_total)

    logger.info("同步 %d 只指数日 K [%s ~ %s]...", len(index_symbols), start, end)
    index_rows = index_sync.sync_and_persist_index_daily(
        repo,
        capset,
        start_date=start_dt,
        end_date=end_dt,
        symbols_override=index_symbols,
    )
    logger.info("指数日 K 写入完成: %d 行", index_rows)

    if capset.has(Cap.ADJ_FACTOR):
        logger.info("使用 ex_factors 接口同步 ETF 复权因子...")
        adj_rows, adj_syms = index_sync.sync_etf_adj_factor(
            etf_symbols,
            repo,
            capset,
            start_time=start_dt,
            end_time=end_dt,
        )
        adj_mode = "ex_factors"
    else:
        logger.info("无 ADJ_FACTOR 权限, 使用不复权/前复权比值推导 ETF 复权因子...")
        adj_rows, adj_syms = index_sync.sync_etf_adj_factor_from_forward(
            etf_symbols,
            repo,
            capset,
            start_time=start_dt,
            end_time=end_dt,
        )
        adj_mode = "derived_from_forward"
    logger.info("ETF 复权因子完成 (%s): +%d 条事件, %d 只标的", adj_mode, adj_rows, len(adj_syms))

    logger.info("同步 %d 只 ETF 日 K 与前复权 enriched [%s ~ %s]...", len(etf_symbols), start, end)
    etf_rows = index_sync.sync_and_persist_etf_daily(
        repo,
        capset,
        start_date=start_dt,
        end_date=end_dt,
        symbols_override=etf_symbols,
    )
    logger.info("ETF 日 K 写入完成: %d 行", etf_rows)

    repo.refresh_index_views()
    coverage = summarize_coverage(repo, index_symbols, etf_symbols, start, end)
    coverage["sync_stats"] = {
        "instruments_total": inst_total,
        "index_rows_written": index_rows,
        "etf_rows_written": etf_rows,
        "etf_adj_mode": adj_mode,
        "etf_adj_events_added": adj_rows,
        "etf_adj_symbols": adj_syms,
    }
    return coverage


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_console()
    ap = argparse.ArgumentParser(description="同步场外基金 Phase 0 代理资产池历史日 K 与复权因子")
    ap.add_argument("--start", default="2016-01-01", help="起始日期 YYYY-MM-DD (默认 2016-01-01 含预热)")
    ap.add_argument("--end", default=date.today().isoformat(), help="截止日期 YYYY-MM-DD (默认今天)")
    ap.add_argument("--data-dir", type=Path, default=None, help="覆盖数据目录 (默认项目根 data/)")
    ap.add_argument("--dry-run", action="store_true", help="仅输出计划, 不拉取网络也不写盘")
    ap.add_argument("--summary-out", type=Path, default=None, help="可选: 把覆盖率摘要 JSON 落盘到该路径")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    result = run_sync(
        start=date.fromisoformat(args.start),
        end=date.fromisoformat(args.end),
        data_dir=args.data_dir,
        dry_run=args.dry_run,
    )
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
