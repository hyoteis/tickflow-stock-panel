"""场外基金跨资产三层风控回测引擎单元测试.

覆盖 CONTRIBUTING.md 回测验证矩阵要求:
  - 严格因果性 (未来价格剧变不影响截断日前任意净值/权重/信号/成交)
  - 信号日与成交日分离 (境内 T+1, QDII T+2, 停牌日顺延)
  - FIFO 7 天自然日锁定期拦截与 1.5% 惩罚赎回费
  - C 类销售服务费按自然日年化计提
  - 第一层波动率倒数 + 桶/单资产上限 + 目标波动率缩放
  - 第二层 MA60/MA120 分档 + QDII MA120 +/-2% 滞回缓冲带
  - 第三层 -6% 熔断触发与波动率/均线双条件分批恢复
  - 代理资产无缝收益率拼接
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from app.backtest.otc_portfolio import (
    AssetSpec,
    Lot,
    PricePanel,
    ProxySegment,
    StrategyConfig,
    _sell_fifo,
    analyze_layer1_binding,
    apply_correlation_breakdown_stress,
    apply_downside_amplification_stress,
    build_otc_assets,
    compute_layer1_target_weights,
    compute_rolling_window_stats,
    compute_trend_multipliers,
    resolve_ramped_config,
    run_backtest,
    splice_price_series,
)


def _trading_calendar(start: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _mini_assets() -> tuple[AssetSpec, ...]:
    return (
        AssetSpec(
            key="dom_eq",
            label="A股代理",
            sleeve="a_share",
            category="risk",
            segments=(ProxySegment("000300.SH", "index"),),
            settle_delay=1,
            min_hold_calendar_days=7,
            annual_service_fee=0.0030,
        ),
        AssetSpec(
            key="qdii_us",
            label="美股QDII",
            sleeve="qdii",
            category="risk",
            segments=(ProxySegment("513100.SH", "etf"),),
            settle_delay=2,
            min_hold_calendar_days=7,
            annual_service_fee=0.0040,
            is_qdii=True,
        ),
        AssetSpec(
            key="gold",
            label="黄金",
            sleeve="gold",
            category="risk",
            segments=(ProxySegment("518880.SH", "etf"),),
            settle_delay=1,
            min_hold_calendar_days=7,
            annual_service_fee=0.0030,
        ),
        AssetSpec(
            key="bond",
            label="利率债",
            sleeve="bond",
            category="bond",
            segments=(ProxySegment("511520.SH", "etf"),),
            settle_delay=1,
            min_hold_calendar_days=7,
            annual_service_fee=0.0010,
        ),
        AssetSpec(
            key="short_bond",
            label="短债池",
            sleeve="cash",
            category="cash",
            segments=(ProxySegment("511880.SH", "etf"),),
            settle_delay=1,
            min_hold_calendar_days=0,
            annual_service_fee=0.0010,
        ),
    )


def _synthetic_panel(n: int = 420, seed: int = 42) -> PricePanel:
    rng = np.random.default_rng(seed)
    dates = _trading_calendar(date(2020, 1, 2), n)
    assets = _mini_assets()
    m = len(assets)
    prices = np.ones((n, m), dtype=np.float64)
    vols = [0.012, 0.014, 0.009, 0.002, 0.0002]
    drifts = [0.0004, 0.0006, 0.0003, 0.00015, 0.00008]
    for col in range(m):
        rets = drifts[col] + vols[col] * rng.standard_normal(n - 1)
        prices[1:, col] = np.cumprod(1.0 + rets)
    tradable = np.ones((n, m), dtype=bool)
    return PricePanel(
        dates=dates,
        asset_keys=[a.key for a in assets],
        prices=prices,
        tradable=tradable,
    )


def test_strict_causality_no_lookahead():
    """截断日之后注入极端暴跌 (-90%), 截断日及之前所有净值/权重/成交必须逐位一致."""
    assets = _mini_assets()
    panel_orig = _synthetic_panel(n=450, seed=7)
    bt_start = panel_orig.dates[140]
    cutoff_idx = 300
    cutoff_date = panel_orig.dates[cutoff_idx]

    # 构造未来被严重篡改的面板
    mutated_prices = panel_orig.prices.copy()
    mutated_prices[cutoff_idx + 1 :, :3] *= 0.10
    panel_mut = PricePanel(
        dates=list(panel_orig.dates),
        asset_keys=list(panel_orig.asset_keys),
        prices=mutated_prices,
        tradable=panel_orig.tradable.copy(),
    )

    cfg = StrategyConfig()
    res_orig = run_backtest(panel_orig, assets, cfg, backtest_start=bt_start, stress_windows=())
    res_mut = run_backtest(panel_mut, assets, cfg, backtest_start=bt_start, stress_windows=())

    cut_pos = res_orig.dates.index(cutoff_date)
    np.testing.assert_allclose(res_orig.nav[: cut_pos + 1], res_mut.nav[: cut_pos + 1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(res_orig.drawdown[: cut_pos + 1], res_mut.drawdown[: cut_pos + 1], rtol=0, atol=1e-12)
    for k in res_orig.weights:
        np.testing.assert_allclose(
            res_orig.weights[k][: cut_pos + 1], res_mut.weights[k][: cut_pos + 1], rtol=0, atol=1e-12
        )

    trades_orig = [t for t in res_orig.trades if t.exec_date <= cutoff_date]
    trades_mut = [t for t in res_mut.trades if t.exec_date <= cutoff_date]
    assert trades_orig == trades_mut


def test_t1_domestic_and_t2_qdii_execution_and_suspension_rollover():
    """验证境内按 T+1、QDII 按 T+2 收盘价成交, 且停牌日自动顺延至下一可交易日."""
    assets = _mini_assets()
    panel = _synthetic_panel(n=200, seed=11)
    # 制造稳定上升趋势, 确保首日(index 140)即对 dom_eq 与 qdii_us 发出买入信号
    for col in range(3):
        panel.prices[:, col] = np.linspace(1.0, 2.0, 200)
    panel.prices[:, 3] = np.linspace(1.0, 1.05, 200)
    panel.prices[:, 4] = np.linspace(1.0, 1.02, 200)

    start_idx = 140
    # 故意让 qdii_us 在 start_idx + 2 (T+2) 停牌, 应顺延到 start_idx + 3 成交
    panel.tradable[start_idx + 2, 1] = False

    res = run_backtest(
        panel,
        assets,
        StrategyConfig(),
        backtest_start=panel.dates[start_idx],
        backtest_end=panel.dates[start_idx + 10],
        stress_windows=(),
    )
    sig_date = panel.dates[start_idx]
    dom_trades = [t for t in res.trades if t.asset_key == "dom_eq" and t.signal_date == sig_date]
    qdii_trades = [t for t in res.trades if t.asset_key == "qdii_us" and t.signal_date == sig_date]

    assert len(dom_trades) == 1
    assert dom_trades[0].exec_date == panel.dates[start_idx + 1]
    assert dom_trades[0].price == pytest.approx(panel.prices[start_idx + 1, 0], rel=1e-12)

    assert len(qdii_trades) == 1
    assert qdii_trades[0].exec_date == panel.dates[start_idx + 3]  # T+2 停牌顺延至 T+3
    assert qdii_trades[0].price == pytest.approx(panel.prices[start_idx + 3, 1], rel=1e-12)


def test_fifo_7day_lock_and_penalty_fee():
    """持有不足 7 自然日时策略层拦截 (0 罚金); 允许强赎时精确扣除 1.5% 惩罚赎回费."""
    lots = [
        Lot(shares=100.0, confirm_date=date(2024, 1, 1)),  # 已满 7 天
        Lot(shares=100.0, confirm_date=date(2024, 1, 6)),  # 仅持 4 天 (受锁)
    ]
    exec_d = date(2024, 1, 10)

    # 策略层拦截: 只卖已解锁的 100 份, 拦截另外 50 份, 0 罚金
    lots_safe = [Lot(item.shares, item.confirm_date) for item in lots]
    sold, pen_sh, blocked = _sell_fifo(
        lots_safe, 150.0, exec_d, min_hold_days=7, allow_penalty=False, penalty_rate=0.015
    )
    assert sold == pytest.approx(100.0)
    assert pen_sh == pytest.approx(0.0)
    assert blocked == pytest.approx(50.0)
    assert len(lots_safe) == 1 and lots_safe[0].shares == pytest.approx(100.0)

    # 强赎模式: 卖出 150 份, 后 50 份收取 1.5% 惩罚费
    lots_force = [Lot(item.shares, item.confirm_date) for item in lots]
    sold_f, pen_sh_f, blocked_f = _sell_fifo(
        lots_force, 150.0, exec_d, min_hold_days=7, allow_penalty=True, penalty_rate=0.015
    )
    assert sold_f == pytest.approx(150.0)
    assert pen_sh_f == pytest.approx(50.0 * 0.015)
    assert blocked_f == pytest.approx(0.0)


def test_c_class_service_fee_accrual_accuracy():
    """恒定净值资产持有 1 个自然年, 计提 0.30%/yr C 类服务费后净值与费用精度正确."""
    dates = _trading_calendar(date(2021, 1, 4), 400)
    assets = (
        AssetSpec(
            key="short_bond",
            label="短债",
            sleeve="cash",
            category="cash",
            segments=(ProxySegment("511880.SH", "etf"),),
            min_hold_calendar_days=0,
            annual_service_fee=0.0030,
        ),
    )
    panel = PricePanel(
        dates=dates,
        asset_keys=["short_bond"],
        prices=np.ones((len(dates), 1), dtype=np.float64),
        tradable=np.ones((len(dates), 1), dtype=bool),
    )
    start_d = dates[130]
    # 找最接近 +365 自然日的交易日
    end_d = min(dates[131:], key=lambda d: abs((d - start_d).days - 365))
    cal_days = (end_d - start_d).days

    res = run_backtest(
        panel,
        assets,
        StrategyConfig(bond_base_weight=0.0, total_risk_cap=0.0, sleeve_caps={}),
        backtest_start=start_d,
        backtest_end=end_d,
        stress_windows=(),
    )
    expected_nav = 1_000_000.0 * (1.0 - 0.0030 * (cal_days / 365.0))
    assert res.nav[-1] == pytest.approx(expected_nav, rel=5e-5)
    assert res.annual_fee_drag_pct == pytest.approx(0.0030, rel=1e-2)


def test_layer1_caps_and_vol_targeting():
    """验证单资产 <=25%、风险桶上限与组合 7% 事前波动率锁波."""
    assets = _mini_assets()
    rng = np.random.default_rng(123)
    # 高波动环境 (风险资产年化 ~35%)
    rets = np.column_stack([
        0.022 * rng.standard_normal(60),
        0.024 * rng.standard_normal(60),
        0.018 * rng.standard_normal(60),
        0.002 * rng.standard_normal(60),
        0.0002 * rng.standard_normal(60),
    ])
    cfg = StrategyConfig(target_vol=0.07, max_single_asset_weight=0.25)
    w, ex_vol = compute_layer1_target_weights(rets, assets, cfg)

    assert ex_vol > 0.07  # 缩放前高于目标波动率
    for a in assets:
        if a.category == "risk":
            assert w[a.key] <= cfg.max_single_asset_weight + 1e-12
    # 验证缩放后组合事前波动率 <= target_vol (留极小浮点容差)
    cov = np.cov(rets, rowvar=False, ddof=1) * 243.0
    w_vec = np.array([w[a.key] if a.category != "cash" else 0.0 for a in assets])
    post_vol = float(np.sqrt(w_vec @ cov @ w_vec))
    assert post_vol <= cfg.target_vol + 1e-4
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-12)


def test_layer2_tiered_trend_and_qdii_hysteresis():
    """验证境内 MA60/MA120 三档系数与 QDII MA120 +/-2% 缓冲带不来回翻转."""
    assets = (
        AssetSpec("dom", "境内", "a_share", "risk", (ProxySegment("000300.SH", "index"),)),
        AssetSpec("qdii", "QDII", "qdii", "risk", (ProxySegment("513100.SH", "etf"),), is_qdii=True),
    )
    n = 160
    dates = _trading_calendar(date(2022, 1, 4), n)
    p_dom = np.ones(n, dtype=np.float64) * 100.0
    # 前 130 天平稳 100 -> 130..144 急涨到 120 (双线上方=1.0) -> 145 跌到 104 (介于 MA60/MA120 间) -> 150 跌到 80 (双线下方=0.0)
    p_dom[120:145] = 120.0
    p_dom[145:150] = 104.0  # MA120 ~ 104.1, MA60 ~ 108.3; 改为 106 使 >MA120 且 <MA60
    p_dom[145:150] = 106.0
    p_dom[150:] = 80.0

    # QDII: 先稳在 100, 125 日冲到 105 (>1.02*MA120 -> ON=1.0), 130 日回落至 100.5 (仍在 [0.98, 1.02]*MA120 缓冲带内 -> 保持 1.0),
    # 140 日跌至 90 (<0.98*MA120 -> OFF=0.0), 150 日反抽至 100.5 (仍在缓冲带内 -> 保持 0.0)
    p_qdii = np.ones(n, dtype=np.float64) * 100.0
    p_qdii[125:130] = 105.0
    p_qdii[130:140] = 100.5
    p_qdii[140:150] = 90.0
    p_qdii[150:] = 99.0

    panel = PricePanel(
        dates=dates,
        asset_keys=["dom", "qdii"],
        prices=np.column_stack([p_dom, p_qdii]),
        tradable=np.ones((n, 2), dtype=bool),
    )
    mults = compute_trend_multipliers(panel, assets, StrategyConfig())
    assert mults[140, 0] == 1.0
    assert mults[146, 0] == 0.5
    assert mults[155, 0] == 0.0

    assert mults[126, 1] == 1.0
    assert mults[135, 1] == 1.0  # 缓冲带内保持 ON
    assert mults[142, 1] == 0.0  # 跌穿 -2% 切 OFF
    assert mults[155, 1] == 0.0  # 缓冲带内保持 OFF


def test_layer3_circuit_breaker_trigger_and_clean_recovery():
    """验证 -6% 熔断立即触发并在波动率回落 + 站回均线后平滑分 3 批恢复 (不乒乓重复触发)."""
    assets = _mini_assets()
    n = 300
    dates = _trading_calendar(date(2021, 1, 4), n)
    p = np.ones((n, len(assets)), dtype=np.float64)
    # 0..170 温和上行 -> 171..178 风险资产同步急跌 -15% 触发 -6% 熔断 -> 179..299 温和稳定回升
    for col in range(3):
        p[:171, col] = np.linspace(1.0, 1.35, 171)
        p[171:179, col] = np.linspace(1.30, 1.05, 8)
        p[179:, col] = np.linspace(1.06, 1.45, n - 179)
    p[:, 3] = np.linspace(1.0, 1.06, n)
    p[:, 4] = np.linspace(1.0, 1.03, n)

    panel = PricePanel(
        dates=dates,
        asset_keys=[a.key for a in assets],
        prices=p,
        tradable=np.ones((n, len(assets)), dtype=bool),
    )
    cfg = StrategyConfig(enable_vol_target=False, enable_trend_filter=False, enable_circuit_breaker=True)
    res = run_backtest(panel, assets, cfg, backtest_start=dates[140], stress_windows=())

    actions = [e.action for e in res.cb_events]
    assert "TRIGGER" in actions
    assert "RECOVERED" in actions
    assert "RETRIGGER" not in actions  # 温和回升途中不得出现乒乓重复触发
    assert res.penalty_redemption_count == 0


def test_splice_price_series_seamless_transition():
    """验证代理段切换日无人工跳空, 停牌日标记 tradable=False."""
    cal = _trading_calendar(date(2023, 6, 8), 7)
    old_map = {
        cal[0]: 100.0,
        cal[1]: 101.0,  # +1%
        cal[2]: 102.01,  # +1% (切换日, 收益沿用旧代理)
        cal[3]: 103.0,
    }
    new_map = {
        cal[2]: 50.0,  # 新代理上市首日 (价位不同, 不应导致净值跳空)
        cal[3]: 51.0,  # +2%
        # cal[4] 缺失 -> 停牌
        cal[5]: 52.02,  # 相对 51.0 涨 +2%
        cal[6]: 52.02,
    }
    segs = [
        (ProxySegment("OLD.SH", "etf", None), old_map),
        (ProxySegment("NEW.SH", "etf", cal[2]), new_map),
    ]
    prices, tradable, syms = splice_price_series(cal, segs)

    assert prices[0] == pytest.approx(1.0)
    assert prices[1] == pytest.approx(1.01)
    assert prices[2] == pytest.approx(1.0201)  # 无跳空!
    assert prices[3] == pytest.approx(1.0201 * (51.0 / 50.0))
    assert not tradable[4]
    assert prices[4] == pytest.approx(prices[3])  # 停牌日沿用前净值
    assert tradable[5]
    assert prices[5] == pytest.approx(prices[3] * (52.02 / 51.0))
    assert syms[1] == "OLD.SH"
    assert syms[2] == "NEW.SH"


def test_alpha_drift_accrues_on_held_shares_without_contaminating_signals():
    """指增超额建模假设仅作用于持有份额收益, 精确复利计提且不改变基准趋势信号."""
    dates = _trading_calendar(date(2021, 1, 4), 400)
    assets_base = (
        AssetSpec(
            key="short_bond",
            label="短债",
            sleeve="cash",
            category="cash",
            segments=(ProxySegment("511880.SH", "etf"),),
            min_hold_calendar_days=0,
            annual_service_fee=0.0,
            annual_alpha_drift=0.0,
        ),
    )
    assets_alpha = (
        AssetSpec(
            key="short_bond",
            label="短债",
            sleeve="cash",
            category="cash",
            segments=(ProxySegment("511880.SH", "etf"),),
            min_hold_calendar_days=0,
            annual_service_fee=0.0,
            annual_alpha_drift=0.02,
        ),
    )
    panel = PricePanel(
        dates=dates,
        asset_keys=["short_bond"],
        prices=np.ones((len(dates), 1), dtype=np.float64),
        tradable=np.ones((len(dates), 1), dtype=bool),
    )
    start_d = dates[130]
    end_d = min(dates[131:], key=lambda d: abs((d - start_d).days - 365))
    cal_days = (end_d - start_d).days

    cfg = StrategyConfig(bond_base_weight=0.0, total_risk_cap=0.0, sleeve_caps={})
    r_base = run_backtest(panel, assets_base, cfg, backtest_start=start_d, backtest_end=end_d, stress_windows=())
    r_alpha = run_backtest(panel, assets_alpha, cfg, backtest_start=start_d, backtest_end=end_d, stress_windows=())

    expected_nav = 1_000_000.0 * ((1.02) ** (cal_days / 365.0))
    assert r_base.nav[-1] == pytest.approx(1_000_000.0, rel=1e-12)
    assert r_alpha.nav[-1] == pytest.approx(expected_nav, rel=1e-9)
    assert r_alpha.total_alpha_drift_rmb == pytest.approx(expected_nav - 1_000_000.0, rel=1e-9)

    # 验证 build_otc_assets 只对 A 股宽基 (csi300/500/1000) 替换全收益 ETF 与叠加超额, 不重复叠加红利低波
    built = {a.key: a for a in build_otc_assets(use_a_share_total_return_etf=True, a_share_alpha_drift=0.02)}
    assert built["csi300"].segments[0].symbol == "510300.SH"
    assert built["csi500"].segments[0].symbol == "510500.SH"
    assert built["csi1000"].segments[-1].symbol == "512100.SH"
    assert built["csi300"].annual_alpha_drift == 0.02
    assert built["div_lowvol"].annual_alpha_drift == 0.0
    assert built["gold"].annual_alpha_drift == 0.0


def test_ramp_up_config_interpolation_and_backtest_causality():
    """验证 Phase 1 爬坡参数严格按已运行交易日线性插值, 满期回归稳态且无未来函数."""
    cfg = StrategyConfig(
        enable_trend_filter=False,
        enable_circuit_breaker=False,
        target_vol=0.095,
        total_risk_cap=0.85,
        sleeve_caps={"a_share": 0.25, "qdii": 0.35, "gold": 0.25},
        bond_base_weight=0.10,
        ramp_trading_days=120,
        ramp_start_risk_cap=0.50,
        ramp_start_target_vol=0.060,
        ramp_start_bond_weight=0.25,
    )
    c0 = resolve_ramped_config(cfg, 0)
    assert c0.total_risk_cap == pytest.approx(0.50)
    assert c0.target_vol == pytest.approx(0.060)
    assert c0.bond_base_weight == pytest.approx(0.25)
    assert sum(c0.sleeve_caps.values()) == pytest.approx(0.50)

    c_mid = resolve_ramped_config(cfg, 60)
    assert c_mid.total_risk_cap == pytest.approx(0.675)
    assert c_mid.target_vol == pytest.approx(0.0775)
    assert c_mid.bond_base_weight == pytest.approx(0.175)

    c_end = resolve_ramped_config(cfg, 120)
    assert c_end is cfg  # 满期原样返回稳态配置

    # 在合成面板上验证爬坡起初风险仓明显低于一步到位, 满期后贴近稳态
    assets = _mini_assets()
    panel = _synthetic_panel(n=400, seed=19)
    cfg_mini_steady = StrategyConfig(
        enable_trend_filter=False,
        enable_circuit_breaker=False,
        enable_vol_target=False,
        total_risk_cap=0.85,
        sleeve_caps={"a_share": 0.25, "qdii": 0.35, "gold": 0.25},
        max_single_asset_weight=0.35,
        bond_base_weight=0.10,
    )
    cfg_mini_ramp = StrategyConfig(
        enable_trend_filter=False,
        enable_circuit_breaker=False,
        enable_vol_target=False,
        total_risk_cap=0.85,
        sleeve_caps={"a_share": 0.25, "qdii": 0.35, "gold": 0.25},
        max_single_asset_weight=0.35,
        bond_base_weight=0.10,
        ramp_trading_days=100,
        ramp_start_risk_cap=0.50,
        ramp_start_bond_weight=0.25,
    )
    r_steady = run_backtest(panel, assets, cfg_mini_steady, backtest_start=panel.dates[130], stress_windows=())
    r_ramp = run_backtest(panel, assets, cfg_mini_ramp, backtest_start=panel.dates[130], stress_windows=())

    risk_keys = ("dom_eq", "qdii_us", "gold")
    rw_steady_d5 = sum(r_steady.weights[k][5] for k in risk_keys)
    rw_ramp_d5 = sum(r_ramp.weights[k][5] for k in risk_keys)
    rw_ramp_d110 = sum(r_ramp.weights[k][110] for k in risk_keys)
    assert rw_ramp_d5 < rw_steady_d5 - 0.20  # 起步阶段风控减仓生效 (~50% vs ~85%)
    assert rw_ramp_d110 > 0.78  # 满期后已平滑爬至 85% 稳态附近


def test_synthetic_stress_panels_downside_and_correlation():
    """验证跳空 1.5x 与相关性归一合成压力面板不污染窗口前价格并精确达成冲击目标."""
    assets = _mini_assets()
    n = 300
    dates = _trading_calendar(date(2021, 1, 4), n)
    prices = np.ones((n, len(assets)), dtype=np.float64)
    # 构造确定性波动: 偶日 -2%, 奇日 +1% (整体下跌)
    for t in range(1, n):
        r_eq = -0.02 if t % 2 == 0 else 0.01
        prices[t, 0] = prices[t - 1, 0] * (1.0 + r_eq)
        prices[t, 1] = prices[t - 1, 1] * (1.0 + r_eq)
        prices[t, 2] = prices[t - 1, 2] * (1.0 + 0.0005)  # 黄金原本微涨
        prices[t, 3] = prices[t - 1, 3] * (1.0 + 0.0002)  # 利率债原本微涨
        prices[t, 4] = prices[t - 1, 4] * (1.0 + 0.0001)
    panel = PricePanel(
        dates=dates,
        asset_keys=[a.key for a in assets],
        prices=prices,
        tradable=np.ones((n, len(assets)), dtype=bool),
    )

    ws, we = dates[100], dates[200]
    p_gap = apply_downside_amplification_stress(
        panel, assets, start_date=ws, end_date=we, downside_multiplier=1.5
    )
    # 窗口前价格逐位一致
    np.testing.assert_allclose(p_gap.prices[:100], panel.prices[:100], rtol=0, atol=1e-12)
    # 窗口内偶日 (原 -2%) 变为 -3%, 奇日 (原 +1%) 保持 +1%, 债券不受影响
    assert p_gap.prices[100, 0] / p_gap.prices[99, 0] - 1.0 == pytest.approx(-0.03, abs=1e-12)
    assert p_gap.prices[101, 0] / p_gap.prices[100, 0] - 1.0 == pytest.approx(0.01, abs=1e-12)
    np.testing.assert_allclose(p_gap.prices[:, 3], panel.prices[:, 3], rtol=0, atol=1e-12)

    p_corr = apply_correlation_breakdown_stress(
        panel,
        assets,
        start_date=ws,
        end_date=we,
        bond_shock=-0.03,
        gold_shock=-0.10,
        driver_key="dom_eq",
        mode="co_move",
    )
    np.testing.assert_allclose(p_corr.prices[:100], panel.prices[:100], rtol=0, atol=1e-12)
    bond_cum = p_corr.prices[200, 3] / p_corr.prices[99, 3] - 1.0
    gold_cum = p_corr.prices[200, 2] / p_corr.prices[99, 2] - 1.0
    assert bond_cum == pytest.approx(-0.03, abs=1e-4)
    assert gold_cum == pytest.approx(-0.10, abs=1e-4)


def test_rolling_window_stats_exact_calendar_span():
    """验证精确 3 自然年滚动统计的 CAGR、MDD 与胜率计算."""
    dates = _trading_calendar(date(2020, 1, 2), 1100)  # 约 4.2 年
    # 恒定 10% 年化复利净值曲线
    nav = np.array(
        [(1.10 ** ((d - dates[0]).days / 365.25)) for d in dates],
        dtype=np.float64,
    )
    stats = compute_rolling_window_stats(dates, nav, window_years=3)
    assert stats.window_count > 200
    assert stats.worst_cagr == pytest.approx(0.10, abs=1e-4)
    assert stats.best_cagr == pytest.approx(0.10, abs=1e-4)
    assert stats.worst_mdd == pytest.approx(0.0, abs=1e-12)
    assert stats.pct_positive == 1.0
    assert stats.pct_ge_8pct == 1.0


def test_unlisted_mid_period_asset_pre_listing_equivalence_and_floor():
    """中途上市资产在满 60 日预热前不得影响既有组合 (逐位一致), 满期后自动纳桶并支持桶内下限."""
    base_assets = _mini_assets()
    star_spec = AssetSpec(
        key="star50",
        label="科创50",
        sleeve="a_share",
        category="risk",
        segments=(ProxySegment("588000.SH", "etf"),),
        settle_delay=1,
        min_hold_calendar_days=7,
        annual_service_fee=0.0030,
    )
    ext_assets = (base_assets[0], star_spec, *base_assets[1:])

    n = 420
    base_panel = _synthetic_panel(n=n, seed=31)
    rng = np.random.default_rng(99)
    list_idx = 220  # 回测起点为 140, 中途在 220 才上市, 220+60=280 满 60 日预热
    star_col = np.full(n, np.nan, dtype=np.float64)
    star_tradable = np.zeros(n, dtype=bool)
    # 构造明显高波动 (日波 3.5% ≈ 年化 55%), 使其自然倒波权重远低于 25%
    star_rets = 0.0005 + 0.035 * rng.standard_normal(n - list_idx - 1)
    star_col[list_idx] = 1.0
    star_col[list_idx + 1 :] = np.cumprod(1.0 + star_rets)
    star_tradable[list_idx:] = True

    ext_prices = np.column_stack([base_panel.prices[:, 0], star_col, base_panel.prices[:, 1:]])
    ext_tradable = np.column_stack([base_panel.tradable[:, 0], star_tradable, base_panel.tradable[:, 1:]])
    ext_panel = PricePanel(
        dates=list(base_panel.dates),
        asset_keys=[a.key for a in ext_assets],
        prices=ext_prices,
        tradable=ext_tradable,
    )

    cfg = StrategyConfig(
        enable_trend_filter=False,
        enable_circuit_breaker=False,
        target_vol=0.095,
        total_risk_cap=0.85,
        sleeve_caps={"a_share": 0.275, "qdii": 0.30, "gold": 0.275},
        max_single_asset_weight=0.35,
        bond_base_weight=0.10,
    )
    bt_start = base_panel.dates[140]
    r_base = run_backtest(base_panel, base_assets, cfg, backtest_start=bt_start, stress_windows=())
    r_ext = run_backtest(ext_panel, ext_assets, cfg, backtest_start=bt_start, stress_windows=())

    # 满 60 日预热日 (list_idx + 60 = 280) 之前净值与权重要求逐位一致, star50 权重恒为 0
    warm_step = (list_idx + 60) - 140
    np.testing.assert_allclose(r_base.nav[:warm_step], r_ext.nav[:warm_step], rtol=0, atol=1e-12)
    np.testing.assert_allclose(r_ext.weights["star50"][:warm_step], 0.0, rtol=0, atol=1e-12)
    # 满 60 日预热后成功纳桶并产生真实持仓
    assert float(np.mean(r_ext.weights["star50"][warm_step + 10 :])) > 0.01
    assert np.all(np.isfinite(r_ext.nav))

    # 验证桶内最低占比下限 (intra_sleeve_min_shares={"star50": 0.40}): 上市后 star50 在 A 股桶占比 >= 40%
    cfg_floor = StrategyConfig(
        enable_trend_filter=False,
        enable_circuit_breaker=False,
        target_vol=0.095,
        total_risk_cap=0.85,
        sleeve_caps={"a_share": 0.275, "qdii": 0.30, "gold": 0.275},
        max_single_asset_weight=0.35,
        bond_base_weight=0.10,
        intra_sleeve_min_shares={"star50": 0.40},
    )
    ret_win = np.zeros((60, len(ext_assets)), dtype=np.float64)
    p_win = ext_prices[list_idx + 1 : list_idx + 62]
    ret_win = p_win[1:] / p_win[:-1] - 1.0
    w_nat, _ = compute_layer1_target_weights(ret_win, ext_assets, cfg)
    w_flr, _ = compute_layer1_target_weights(ret_win, ext_assets, cfg_floor)
    nat_share = w_nat["star50"] / (w_nat["dom_eq"] + w_nat["star50"])
    flr_share = w_flr["star50"] / (w_flr["dom_eq"] + w_flr["star50"])
    assert nat_share < 0.35  # 高波资产自然倒波占比显著偏低
    assert flr_share == pytest.approx(0.40, abs=1e-9)

    # 验证 build_otc_assets 支持 include_star50 与红利+科创50 哑铃白名单, 且不向被动 star50 叠加指增超额
    built_s50 = {a.key: a for a in build_otc_assets(use_a_share_total_return_etf=True, a_share_alpha_drift=0.02, include_star50=True)}
    assert "star50" in built_s50
    assert built_s50["star50"].segments[0].symbol == "588000.SH"
    assert built_s50["star50"].annual_alpha_drift == 0.0

    built_dumb = [a.key for a in build_otc_assets(include_star50=True, a_share_keep_keys=("div_lowvol", "star50")) if a.sleeve == "a_share"]
    assert built_dumb == ["div_lowvol", "star50"]


def test_no_qdii_assets_and_layer1_binding_analysis():
    """验证移除 QDII 后的资产构建、无 QDII 回测以及 L1 桶上限 vs 目标波动率绑定诊断一致性."""
    noq_assets = build_otc_assets(
        use_a_share_total_return_etf=True,
        a_share_alpha_drift=0.02,
        include_star50=True,
        include_qdii=False,
    )
    keys = [a.key for a in noq_assets]
    assert "nasdaq100" not in keys
    assert "sp500" not in keys
    assert all(a.sleeve != "qdii" for a in noq_assets)
    assert "star50" in keys and "gold" in keys and "short_bond" in keys

    # 构造去掉 QDII 的合成面板 (A股 + 黄金 + 利率债 + 短债)
    full_assets = _mini_assets()
    full_panel = _synthetic_panel(n=360, seed=55)
    keep_idx = [i for i, a in enumerate(full_assets) if a.sleeve != "qdii"]
    mini_noq = tuple(full_assets[i] for i in keep_idx)
    panel_noq = PricePanel(
        dates=list(full_panel.dates),
        asset_keys=[full_panel.asset_keys[i] for i in keep_idx],
        prices=full_panel.prices[:, keep_idx].copy(),
        tradable=full_panel.tradable[:, keep_idx].copy(),
    )
    bt_start = panel_noq.dates[140]

    # 情形 1: 高目标波动 (vol=20%) + A25/G25 < risk_cap=85% -> 桶上限 100% 先绑定, 波动目标 0% 绑定
    cfg_cap_bound = StrategyConfig(
        enable_trend_filter=False,
        enable_circuit_breaker=False,
        target_vol=0.20,
        total_risk_cap=0.85,
        sleeve_caps={"a_share": 0.25, "gold": 0.25},
        max_single_asset_weight=0.35,
        bond_base_weight=0.10,
    )
    res_cap = run_backtest(panel_noq, mini_noq, cfg_cap_bound, backtest_start=bt_start, stress_windows=())
    bind_cap = analyze_layer1_binding(panel_noq, mini_noq, cfg_cap_bound, backtest_start=bt_start)
    valid_exv = res_cap.ex_ante_vol[~np.isnan(res_cap.ex_ante_vol)]
    assert bind_cap.review_count == len(valid_exv)
    assert bind_cap.ex_ante_vol_mean == pytest.approx(float(np.mean(valid_exv)), abs=1e-12)
    assert bind_cap.effective_sleeve_cap_sum == pytest.approx(0.50)
    assert bind_cap.all_sleeves_capped_rate == pytest.approx(1.0)
    assert bind_cap.total_risk_cap_bind_rate == pytest.approx(0.0)
    assert bind_cap.vol_target_bind_count == 0
    assert bind_cap.vol_target_bind_rate == 0.0
    assert bind_cap.mean_binding_alpha is None
    assert bind_cap.vol_bind_episodes == ()
    assert bind_cap.pre_scale_risk_mean == pytest.approx(0.50, abs=1e-9)
    assert bind_cap.post_scale_risk_mean == pytest.approx(0.50, abs=1e-9)

    # 情形 2: 低目标波动 (vol=3%) -> 目标波动率频繁绑定, post_scale_risk < pre_scale_risk
    cfg_vol_bound = StrategyConfig(
        enable_trend_filter=False,
        enable_circuit_breaker=False,
        target_vol=0.03,
        total_risk_cap=0.50,
        sleeve_caps={"a_share": 0.25, "gold": 0.25},
        max_single_asset_weight=0.35,
        bond_base_weight=0.40,
    )
    bind_vol = analyze_layer1_binding(panel_noq, mini_noq, cfg_vol_bound, backtest_start=bt_start)
    assert bind_vol.vol_target_bind_rate > 0.90
    assert bind_vol.post_scale_risk_mean < bind_vol.pre_scale_risk_mean - 0.10
    assert bind_vol.mean_binding_alpha is not None and bind_vol.mean_binding_alpha < 0.80
    assert len(bind_vol.vol_bind_episodes) >= 1
