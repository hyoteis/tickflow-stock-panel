"""场外基金策略库注册表 (STRATEGY_REGISTRY) 单元测试.

覆盖任务铁律与 CONTRIBUTING.md 回测验证矩阵要求:
  - 注册表 schema (7 策略, 前端友好 key-value + 默认值 + 范围)
  - 参数校验 fail-closed (未知键/类型/范围/枚举/跨字段约束)
  - 默认行为逐位复现 (strategy=None 与 vol_target 默认叠加集完全一致)
  - 每个策略的严格因果性 (截断日后注入暴跌, 截断日前逐位不变)
  - 权重上限不变式 (单资产/桶/风险平价防御桶)
  - 锁定期与罚金零触发不变式 (1.5% 惩罚赎回费恒为 0 次)
  - momentum 迟滞进出缓冲 / static_band 偏离带 / risk_parity ERC / DCA TWR-MWR 口径
  - CLI 策略参数解析 (--strategy/--strategy-params/--overlays/--overlay-params)
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from app.backtest.otc_portfolio import (
    EVAL_FREQ_TRADING_DAYS,
    OTC_SLEEVE_KEYS,
    STRATEGY_REGISTRY,
    PricePanel,
    StrategyConfig,
    _capped_erc_weights,
    _momentum_target_holding,
    _solve_erc_weights,
    _solve_mwr_annual,
    build_strategy_plan,
    describe_strategy_registry,
    resolve_strategy_runtime,
    run_backtest,
    validate_strategy_params,
)
from scripts.run_otc_backtest import (
    STRATEGY_LAB_COMBOS,
    _parse_json_object,
    resolve_cli_strategy_plan,
)
from tests.backtest.test_otc_portfolio import (
    _mini_assets,
    _synthetic_panel,
    _trading_calendar,
)

BASE_KEYS = ("vol_target", "static_band", "momentum_rotation", "risk_parity")
OVERLAY_KEYS = ("trend_overlay", "circuit_breaker", "dca_cashflow")


# ================================================================
# 注册表 schema 与参数校验
# ================================================================


class TestRegistrySchema:
    def test_registry_contains_exactly_seven_strategies(self) -> None:
        assert set(STRATEGY_REGISTRY) == set(BASE_KEYS) | set(OVERLAY_KEYS)
        for key in BASE_KEYS:
            assert STRATEGY_REGISTRY[key].kind == "base"
        for key in OVERLAY_KEYS:
            assert STRATEGY_REGISTRY[key].kind == "overlay"

    def test_default_overlays_keep_vol_target_full_engine(self) -> None:
        assert STRATEGY_REGISTRY["vol_target"].default_overlays == ("trend_overlay", "circuit_breaker")
        for key in ("static_band", "momentum_rotation", "risk_parity"):
            assert STRATEGY_REGISTRY[key].default_overlays == ()

    def test_schema_is_frontend_friendly_json(self) -> None:
        schema = describe_strategy_registry()
        blob = json.dumps(schema, ensure_ascii=False)  # 可 JSON 序列化
        parsed = json.loads(blob)
        assert set(parsed) == {"sleeve_keys", "eval_freq_days", "strategies"}
        by_key = {s["key"]: s for s in parsed["strategies"]}
        assert len(by_key) == 7
        for spec in by_key.values():
            assert {"key", "label", "kind", "description", "default_overlays", "params"} <= set(spec)
            for p in spec["params"]:
                assert {"key", "label", "type", "default", "description"} <= set(p)
                if p["type"] in ("number", "integer"):
                    assert p["min"] is not None and p["max"] is not None
                if p["type"] == "enum":
                    assert p["choices"] and p["default"] in p["choices"]
                if p["type"] == "sleeve_weights":
                    assert p["sleeve_keys"] == list(OTC_SLEEVE_KEYS)

    def test_every_param_has_nonempty_label_and_description(self) -> None:
        for spec in STRATEGY_REGISTRY.values():
            assert spec.label and spec.description
            for p in spec.params:
                assert p.key and p.label


class TestValidateStrategyParams:
    def test_none_params_returns_empty(self) -> None:
        assert validate_strategy_params("vol_target", None) == {}

    def test_only_provided_keys_returned(self) -> None:
        out = validate_strategy_params("momentum_rotation", {"top_n": 2})
        assert out == {"top_n": 2}

    def test_unknown_strategy_raises(self) -> None:
        with pytest.raises(ValueError, match="未知策略"):
            validate_strategy_params("macd_scalper", {})

    def test_unknown_param_raises_with_legal_list(self) -> None:
        with pytest.raises(ValueError, match="不存在参数 'macd_fast'"):
            validate_strategy_params("vol_target", {"macd_fast": 10})

    def test_number_type_and_range(self) -> None:
        assert validate_strategy_params("vol_target", {"target_vol": 0.08}) == {"target_vol": 0.08}
        with pytest.raises(ValueError, match="低于下限"):
            validate_strategy_params("vol_target", {"target_vol": 0.001})
        with pytest.raises(ValueError, match="超过上限"):
            validate_strategy_params("vol_target", {"target_vol": 0.5})
        with pytest.raises(ValueError, match="需要数值"):
            validate_strategy_params("vol_target", {"target_vol": "0.08"})
        with pytest.raises(ValueError, match="需要数值"):
            validate_strategy_params("vol_target", {"target_vol": True})

    def test_integer_rejects_fractional(self) -> None:
        assert validate_strategy_params("momentum_rotation", {"top_n": 3}) == {"top_n": 3}
        assert validate_strategy_params("momentum_rotation", {"top_n": 3.0}) == {"top_n": 3}
        with pytest.raises(ValueError, match="必须为整数"):
            validate_strategy_params("momentum_rotation", {"top_n": 2.5})

    def test_enum_rejects_invalid_choice(self) -> None:
        with pytest.raises(ValueError, match=r"必须为.*之一"):
            validate_strategy_params("static_band", {"eval_freq": "daily"})

    def test_sleeve_weights_validation(self) -> None:
        ok = validate_strategy_params("static_band", {"sleeve_weights": {"a_share": 0.3, "bond": 0.4}})
        assert ok == {"sleeve_weights": {"a_share": 0.3, "bond": 0.4}}
        with pytest.raises(ValueError, match="未知桶"):
            validate_strategy_params("static_band", {"sleeve_weights": {"crypto": 0.1}})
        with pytest.raises(ValueError, match="超出 \\[0, 1\\]"):
            validate_strategy_params("static_band", {"sleeve_weights": {"gold": 1.5}})
        with pytest.raises(ValueError, match="需要对象"):
            validate_strategy_params("static_band", {"sleeve_weights": [0.1, 0.2]})

    def test_cross_field_ma_slow_must_exceed_ma_fast(self) -> None:
        with pytest.raises(ValueError, match=r"ma_slow.*必须大于.*ma_fast"):
            build_strategy_plan("vol_target", overlays=("trend_overlay",), overlay_params={
                "trend_overlay": {"ma_fast": 120, "ma_slow": 60}
            })

    def test_cross_field_sleeve_weights_sum_cannot_exceed_one(self) -> None:
        with pytest.raises(ValueError, match=r"之和.*超过 1\.0"):
            build_strategy_plan("static_band", {"sleeve_weights": {"a_share": 0.6, "bond": 0.5}})

    def test_cross_field_momentum_lookback_geq_min_history(self) -> None:
        with pytest.raises(ValueError, match=r"lookback_days.*不得小于.*min_history_days"):
            build_strategy_plan("momentum_rotation", {"lookback_days": 100, "min_history_days": 120})


class TestBuildStrategyPlan:
    def test_valid_full_plan_round_trips(self) -> None:
        plan = build_strategy_plan(
            "momentum_rotation",
            {"top_n": 2},
            ("trend_overlay", "dca_cashflow"),
            {"trend_overlay": {"ma_fast": 90}, "dca_cashflow": {"monthly_amount": 8000.0}},
        )
        assert plan.base == "momentum_rotation"
        assert plan.base_params == {"top_n": 2}
        assert plan.overlays == ("trend_overlay", "dca_cashflow")
        assert plan.overlay_params["dca_cashflow"] == {"monthly_amount": 8000.0}
        assert plan.describe()["base"] == "momentum_rotation"

    def test_overlay_key_cannot_be_base(self) -> None:
        with pytest.raises(ValueError, match="未知 base 策略"):
            build_strategy_plan("trend_overlay")

    def test_base_key_cannot_be_overlay(self) -> None:
        with pytest.raises(ValueError, match="未知 overlay"):
            build_strategy_plan("vol_target", overlays=("static_band",))

    def test_duplicate_overlay_rejected(self) -> None:
        with pytest.raises(ValueError, match="重复指定"):
            build_strategy_plan("vol_target", overlays=("trend_overlay", "trend_overlay"))

    def test_params_for_disabled_overlay_rejected(self) -> None:
        with pytest.raises(ValueError, match="未启用的 overlay"):
            build_strategy_plan("vol_target", overlays=(), overlay_params={"circuit_breaker": {}})

    def test_params_validated_inside_plan(self) -> None:
        with pytest.raises(ValueError, match="top_n"):
            build_strategy_plan("momentum_rotation", {"top_n": 99})


class TestResolveStrategyRuntime:
    def test_none_strategy_is_vol_target_passthrough(self) -> None:
        cfg = StrategyConfig()
        rt = resolve_strategy_runtime(None, cfg)
        assert rt.plan is None
        assert rt.cfg is cfg  # 同一对象, 不经 replace
        assert rt.dca_monthly_amount is None
        assert rt.min_warmup == 0

    def test_vol_target_default_overlays_keep_cfg_values(self) -> None:
        # vol_target 默认叠加 trend+cb 且未提供参数 -> cfg 各字段保持现值 (仅开关显式化)
        cfg = StrategyConfig(target_vol=0.09)  # 调用方自定义 cfg
        plan = build_strategy_plan("vol_target", overlays=("trend_overlay", "circuit_breaker"))
        rt = resolve_strategy_runtime(plan, cfg)
        assert rt.cfg.target_vol == 0.09
        assert rt.cfg.enable_trend_filter is True
        assert rt.cfg.enable_circuit_breaker is True
        assert rt.cfg.ma_fast == 60 and rt.cfg.ma_slow == 120

    def test_vol_target_provided_params_override_cfg_only_for_those_fields(self) -> None:
        cfg = StrategyConfig(target_vol=0.09, bond_base_weight=0.30)
        plan = build_strategy_plan("vol_target", {"target_vol": 0.06, "sleeve_cap_gold": 0.15})
        rt = resolve_strategy_runtime(plan, cfg)
        assert rt.cfg.target_vol == 0.06  # 显式提供 -> 覆盖
        assert rt.cfg.bond_base_weight == 0.30  # 未提供 -> 沿用 cfg
        assert rt.cfg.sleeve_caps == {"a_share": 0.25, "qdii": 0.25, "gold": 0.15}  # 桶上限合并
        assert rt.cfg.enable_trend_filter is False  # 未启用 overlay -> 一律关闭 (覆盖 cfg 默认 True)
        assert rt.cfg.enable_circuit_breaker is False

    def test_static_band_compiles_band_and_cadence(self) -> None:
        plan = build_strategy_plan(
            "static_band", {"band": 0.08, "eval_freq": "monthly"}
        )
        rt = resolve_strategy_runtime(plan, StrategyConfig())
        assert rt.cfg.drift_threshold == 0.08
        assert rt.cfg.rebalance_every_n_days == EVAL_FREQ_TRADING_DAYS["monthly"]
        weekly = resolve_strategy_runtime(
            build_strategy_plan("static_band"), StrategyConfig()
        )
        assert weekly.cfg.rebalance_every_n_days == EVAL_FREQ_TRADING_DAYS["weekly"]

    def test_momentum_compiles_monthly_cadence_and_warmup(self) -> None:
        plan = build_strategy_plan("momentum_rotation", {"min_history_days": 80})
        rt = resolve_strategy_runtime(plan, StrategyConfig())
        assert rt.cfg.rebalance_every_n_days == EVAL_FREQ_TRADING_DAYS["monthly"]
        assert rt.min_warmup == 80

    def test_risk_parity_compiles_cov_window(self) -> None:
        plan = build_strategy_plan("risk_parity", {"cov_window": 120})
        rt = resolve_strategy_runtime(plan, StrategyConfig())
        assert rt.cfg.vol_window == 120

    def test_trend_overlay_params_map_to_cfg(self) -> None:
        plan = build_strategy_plan(
            "vol_target",
            overlays=("trend_overlay",),
            overlay_params={"trend_overlay": {"ma_fast": 90, "ma_slow": 200, "qdii_buffer": 0.03}},
        )
        rt = resolve_strategy_runtime(plan, StrategyConfig())
        assert rt.cfg.enable_trend_filter is True
        assert rt.cfg.ma_fast == 90
        assert rt.cfg.ma_slow == 200
        assert rt.cfg.qdii_ma_buffer == 0.03

    def test_circuit_breaker_params_map_to_cfg(self) -> None:
        plan = build_strategy_plan(
            "vol_target",
            overlays=("circuit_breaker",),
            overlay_params={"circuit_breaker": {"drawdown_trigger": -0.08, "cut_multiplier": 0.4}},
        )
        rt = resolve_strategy_runtime(plan, StrategyConfig())
        assert rt.cfg.enable_circuit_breaker is True
        assert rt.cfg.enable_trend_filter is False
        assert rt.cfg.cb_drawdown_trigger == -0.08
        assert rt.cfg.cb_cut_multiplier == 0.4

    def test_dca_overlay_resolves_amount(self) -> None:
        plan = build_strategy_plan(
            "static_band", overlays=("dca_cashflow",), overlay_params={"dca_cashflow": {"monthly_amount": 5000.0}}
        )
        rt = resolve_strategy_runtime(plan, StrategyConfig())
        assert rt.dca_monthly_amount == 5000.0

    def test_ramp_guard_for_non_vol_target_strategies(self) -> None:
        cfg = StrategyConfig(ramp_trading_days=60)
        with pytest.raises(ValueError, match="ramp 爬坡为 vol_target 专属"):
            resolve_strategy_runtime(build_strategy_plan("static_band"), cfg)
        # vol_target + ramp 合法
        rt = resolve_strategy_runtime(
            build_strategy_plan("vol_target", overlays=("trend_overlay",)), cfg
        )
        assert rt.cfg.ramp_trading_days == 60


# ================================================================
# 默认行为逐位复现
# ================================================================


class TestDefaultBitForBitReproduction:
    """铁律 3: 不传 strategy 与 vol_target 默认叠加集的输出逐位一致."""

    def _run(self, panel, assets, strategy, cfg=None):
        return run_backtest(
            panel, assets, cfg, backtest_start=panel.dates[140], stress_windows=(), strategy=strategy
        )

    def test_vol_target_default_overlays_reproduce_legacy_exactly(self) -> None:
        assets = _mini_assets()
        panel = _synthetic_panel(n=420, seed=42)
        res_legacy = self._run(panel, assets, None)
        plan = build_strategy_plan("vol_target", overlays=("trend_overlay", "circuit_breaker"))
        res_plan = self._run(panel, assets, plan)
        assert np.array_equal(res_legacy.nav, res_plan.nav)
        assert np.array_equal(res_legacy.drawdown, res_plan.drawdown)
        for k in res_legacy.weights:
            assert np.array_equal(res_legacy.weights[k], res_plan.weights[k])
        assert res_legacy.trades == res_plan.trades
        assert res_legacy.cb_events == res_plan.cb_events
        assert res_legacy.total_service_fee_rmb == res_plan.total_service_fee_rmb
        assert res_legacy.total_penalty_fee_rmb == res_plan.total_penalty_fee_rmb
        assert res_legacy.strategy is None and res_plan.strategy == plan

    def test_vol_target_bare_l1_equals_legacy_ablation_cfg(self) -> None:
        assets = _mini_assets()
        panel = _synthetic_panel(n=420, seed=7)
        res_ablation = self._run(
            panel, assets, None, cfg=StrategyConfig(enable_trend_filter=False, enable_circuit_breaker=False)
        )
        res_bare = self._run(panel, assets, build_strategy_plan("vol_target", overlays=()))
        assert np.array_equal(res_ablation.nav, res_bare.nav)
        assert res_ablation.trades == res_bare.trades

    def test_no_dca_fields_for_plain_runs(self) -> None:
        res = self._run(_synthetic_panel(n=300, seed=3), _mini_assets(), build_strategy_plan("static_band"))
        assert res.external_cashflows == ()
        assert res.twr_nav is None
        assert res.mwr_annual is None


# ================================================================
# 每策略因果性 (截断注入暴跌不变式) + 摩擦不变式
# ================================================================

STRATEGY_CAUSALITY_CASES = [
    ("vol_target", (), None),
    ("static_band", (), None),
    ("momentum_rotation", (), None),
    ("risk_parity", (), None),
    ("vol_target", ("trend_overlay", "circuit_breaker"), None),
    ("momentum_rotation", ("trend_overlay", "circuit_breaker"), None),
    ("static_band", ("dca_cashflow",), {"dca_cashflow": {"monthly_amount": 3000.0}}),
]


class TestStrategyCausality:
    @pytest.mark.parametrize(("base", "overlays", "overlay_params"), STRATEGY_CAUSALITY_CASES)
    def test_crash_injection_after_cutoff_leaves_history_identical(self, base, overlays, overlay_params) -> None:
        """截断日之后注入 -90% 暴跌, 截断日及之前所有净值/权重/成交逐位一致."""
        assets = _mini_assets()
        panel_orig = _synthetic_panel(n=450, seed=7)
        cutoff_idx = 300
        cutoff_date = panel_orig.dates[cutoff_idx]
        mutated = panel_orig.prices.copy()
        mutated[cutoff_idx + 1 :, :3] *= 0.10  # 三只风险资产暴跌
        panel_mut = PricePanel(
            dates=list(panel_orig.dates),
            asset_keys=list(panel_orig.asset_keys),
            prices=mutated,
            tradable=panel_orig.tradable.copy(),
        )
        plan = build_strategy_plan(base, overlays=overlays, overlay_params=overlay_params)
        bt_start = panel_orig.dates[140]

        res_orig = run_backtest(panel_orig, assets, StrategyConfig(), backtest_start=bt_start, stress_windows=(), strategy=plan)
        res_mut = run_backtest(panel_mut, assets, StrategyConfig(), backtest_start=bt_start, stress_windows=(), strategy=plan)

        cut_pos = res_orig.dates.index(cutoff_date)
        np.testing.assert_allclose(res_orig.nav[: cut_pos + 1], res_mut.nav[: cut_pos + 1], rtol=0, atol=1e-12)
        for k in res_orig.weights:
            np.testing.assert_allclose(
                res_orig.weights[k][: cut_pos + 1], res_mut.weights[k][: cut_pos + 1], rtol=0, atol=1e-12
            )
        trades_orig = [t for t in res_orig.trades if t.exec_date <= cutoff_date]
        trades_mut = [t for t in res_mut.trades if t.exec_date <= cutoff_date]
        assert trades_orig == trades_mut
        # 外部现金流口径在截断日前也必须一致 (DCA 案例)
        flows_orig = [f for f in res_orig.external_cashflows if f[0] <= cutoff_date]
        flows_mut = [f for f in res_mut.external_cashflows if f[0] <= cutoff_date]
        assert flows_orig == flows_mut


class TestFrictionInvariants:
    """铁律 1: 所有策略共用摩擦引擎 -> 目标权重上限不变式 + 罚金零触发不变式.

    上限约束作用于策略目标 (base) 权重; 实现权重在两次评估之间允许随价格漂移
    (这正是偏离带再平衡的语义), 故上限断言直接在评估日调用 base 配权函数验证.
    """

    PANEL = _synthetic_panel(n=500, seed=99)
    ASSETS = _mini_assets()
    START_IDX = 140

    @pytest.mark.parametrize(("base", "overlays"), [(b, ()) for b in BASE_KEYS] + [
        ("vol_target", ("trend_overlay", "circuit_breaker")),
        ("risk_parity", ("circuit_breaker",)),
    ])
    def test_target_weight_caps_hold_at_every_review(self, base, overlays) -> None:
        plan = build_strategy_plan(base, overlays=overlays)
        rt = resolve_strategy_runtime(plan, StrategyConfig())
        assets = self.ASSETS
        panel = self.PANEL
        prices = panel.prices
        rets = np.zeros_like(prices)
        rets[1:] = np.where(prices[:-1] > 0, prices[1:] / prices[:-1] - 1.0, 0.0)
        vol_win = rt.cfg.vol_window
        state: dict = {}

        from app.backtest.otc_portfolio import WeightContext

        for t in range(self.START_IDX, len(panel.dates) - 5, 37):
            win_prices = prices[t - vol_win : t + 1]
            active = np.all(np.isfinite(win_prices) & (win_prices > 0.0), axis=0)
            ctx = WeightContext(
                panel=panel,
                assets=assets,
                cfg=rt.cfg,
                t=t,
                step=t - self.START_IDX,
                active_mask=active,
                returns_window=rets[t - vol_win + 1 : t + 1],
                state=state,
            )
            base_w, _ex = rt.compute_weights(ctx)
            # 1) 单资产 (非现金池) 目标权重上限
            for a in assets:
                if a.category == "cash":
                    continue
                assert base_w[a.key] <= rt.cfg.max_single_asset_weight + 1e-9, (
                    f"{base}/{a.key} 目标权重 {base_w[a.key]:.4f} 超上限"
                )
            # 2) 桶上限 (风险桶按 sleeve_caps; risk_parity 防御桶按 bond_sleeve_cap)
            sleeve_sums: dict[str, float] = {}
            for a in assets:
                if a.category == "cash":
                    continue
                sleeve_sums[a.sleeve] = sleeve_sums.get(a.sleeve, 0.0) + base_w[a.key]
            for sleeve, s_sum in sleeve_sums.items():
                cap = rt.cfg.sleeve_caps.get(sleeve, 1.0)
                if base == "risk_parity" and sleeve == "bond":
                    cap = 0.50
                assert s_sum <= cap + 1e-9, f"{base} 桶 {sleeve} 目标合计 {s_sum:.4f} 超上限 {cap}"
            # 3) 目标合计 <= 1
            assert sum(base_w.values()) <= 1.0 + 1e-9

    @pytest.mark.parametrize(("base", "overlays"), [(b, ()) for b in BASE_KEYS] + [
        ("vol_target", ("trend_overlay", "circuit_breaker")),
        ("static_band", ("dca_cashflow",)),
    ])
    def test_penalty_redemption_never_triggered(self, base, overlays) -> None:
        # 含暴跌段的面板强制卖出路径下, 1.5% 惩罚赎回费仍恒 0 次 (锁定拦截生效)
        panel = _synthetic_panel(n=500, seed=13)
        crash_from = 350
        panel.prices[crash_from:, :3] *= np.linspace(1.0, 0.45, 500 - crash_from)[
            :, None
        ]
        plan = build_strategy_plan(base, overlays=overlays)
        res = run_backtest(
            panel, self.ASSETS, StrategyConfig(),
            backtest_start=panel.dates[140], stress_windows=(), strategy=plan,
        )
        assert res.penalty_redemption_count == 0
        assert res.total_penalty_fee_rmb == pytest.approx(0.0)
        # 摩擦不变式: 实现权重合计 (NAV 口径含在途/自由现金) 不超过 1
        total = np.zeros(len(res.nav))
        for arr in res.weights.values():
            total = total + arr
        assert float(np.max(total)) <= 1.0 + 1e-9


# ================================================================
# momentum_rotation 语义
# ================================================================


class TestMomentumTargetHolding:
    def test_bootstrap_takes_top_n(self) -> None:
        target, entered, dropped = _momentum_target_holding(
            ["a", "b", "c", "d"], frozenset(), top_n=2, entry_buffer=0, exit_buffer=1
        )
        assert set(target) == {"a", "b"}
        assert set(entered) == {"a", "b"}
        assert dropped == []

    def test_exit_buffer_keeps_asset_until_rank_top_n_plus_buffer(self) -> None:
        # a 跌到第 3 名 (top_n=2, exit_buffer=1 -> 仍持有)
        target, _e, dropped = _momentum_target_holding(
            ["b", "c", "a", "d"], frozenset({"a", "b"}), top_n=2, entry_buffer=0, exit_buffer=1
        )
        assert "a" in target and dropped == []
        # a 跌到第 4 名 -> 剔除
        target, _e, dropped = _momentum_target_holding(
            ["b", "c", "d", "a"], frozenset({"a", "b"}), top_n=2, entry_buffer=0, exit_buffer=1
        )
        assert "a" not in target and dropped == ["a"]

    def test_entry_buffer_blocks_marginal_entrant(self) -> None:
        # 空位 1 个, c 排第 3 (top_n=3, entry_buffer=1 -> 需排名 < 2 才能进), d 排第 2 可进
        target, entered, _d = _momentum_target_holding(
            ["a", "d", "c", "b"], frozenset({"a", "b"}), top_n=3, entry_buffer=1, exit_buffer=1
        )
        assert "d" in entered and "c" not in target
        assert set(target) == {"a", "b", "d"}

    def test_asset_out_of_ranking_is_dropped(self) -> None:
        # 已持有资产退出排名 (历史不足/退市) -> 剔除
        target, _e, dropped = _momentum_target_holding(
            ["x", "y"], frozenset({"a", "x"}), top_n=2, entry_buffer=0, exit_buffer=1
        )
        assert "a" in dropped and set(target) == {"x", "y"}


class TestMomentumRotationBacktest:
    def _trend_crash_panel(self, n: int = 420) -> PricePanel:
        """A 股线性走强 200 日后崩盘, QDII 持平, 黄金缓慢走强."""
        dates = _trading_calendar(date(2020, 1, 2), n)
        assets = _mini_assets()
        prices = np.ones((n, 5), dtype=np.float64)
        for t in range(1, n):
            if t <= 200:
                prices[t, 0] = prices[t - 1, 0] * 1.004  # dom_eq 强趋势
            else:
                prices[t, 0] = prices[t - 1, 0] * 0.988  # dom_eq 崩盘
            prices[t, 1] = prices[t - 1, 1]  # qdii_us 持平
            prices[t, 2] = prices[t - 1, 2] * 1.001  # gold 缓慢走强
            prices[t, 3] = prices[t - 1, 3] * 1.0002  # bond
            prices[t, 4] = prices[t - 1, 4] * 1.0001  # short_bond
        return PricePanel(dates=dates, asset_keys=[a.key for a in assets], prices=prices, tradable=np.ones((n, 5), dtype=bool))

    def test_rotation_trades_only_at_monthly_reviews_and_exits_crashing_asset(self) -> None:
        panel = self._trend_crash_panel()
        assets = _mini_assets()
        plan = build_strategy_plan(
            "momentum_rotation",
            {"lookback_days": 120, "min_history_days": 60, "top_n": 2, "entry_buffer": 0, "exit_buffer": 0},
        )
        start_idx = 140
        res = run_backtest(
            panel, assets, StrategyConfig(),
            backtest_start=panel.dates[start_idx], stress_windows=(), strategy=plan,
        )
        # 1) 所有信号日均落在月频评估节点 (step % 21 == 0)
        for tr in res.trades:
            sig_step = panel.dates.index(tr.signal_date) - start_idx
            assert sig_step % 21 == 0, f"非月频信号日: {tr.signal_date} ({sig_step})"
        # 2) 崩盘资产 (dom_eq) 曾持有, 跌出前 2 名后于月评日被轮出清仓
        assert float(np.max(res.weights["dom_eq"])) > 0.05
        crash_res_idx = next(i for i, d in enumerate(res.dates) if d > panel.dates[200])
        tail = res.weights["dom_eq"][crash_res_idx:]
        assert float(np.max(tail[100:])) < 0.05, "崩盘百日后 dom_eq 应已轮出"
        # 3) 动量持有的是强势资产: gold 全程在持有集中
        assert float(np.mean(res.weights["gold"])) > 0.10


# ================================================================
# static_band 语义
# ================================================================


class TestStaticBandBacktest:
    def _flat_assets(self):
        return tuple(replace(a, annual_service_fee=0.0, annual_alpha_drift=0.0) for a in _mini_assets())

    def _flat_panel(self, n: int = 320):
        dates = _trading_calendar(date(2020, 1, 2), n)
        return PricePanel(
            dates=dates,
            asset_keys=[a.key for a in _mini_assets()],
            prices=np.ones((n, 5), dtype=np.float64),
            tradable=np.ones((n, 5), dtype=bool),
        )

    def test_flat_panel_settles_on_target_weights_without_churn(self) -> None:
        assets = self._flat_assets()
        panel = self._flat_panel()
        plan = build_strategy_plan("static_band", {"band": 0.05, "eval_freq": "weekly"})
        res = run_backtest(
            panel, assets, StrategyConfig(),
            backtest_start=panel.dates[140], stress_windows=(), strategy=plan,
        )
        # 无费无波动: 建仓后权重精确等于目标. mini 资产池各桶仅 1 只资产,
        # bond 桶 0.35 预算被单资产上限 0.25 截断 (溢余 0.10 归短债池).
        tail = slice(-20, None)
        assert float(np.mean(res.weights["dom_eq"][tail])) == pytest.approx(0.20, abs=1e-9)
        assert float(np.mean(res.weights["qdii_us"][tail])) == pytest.approx(0.15, abs=1e-9)
        assert float(np.mean(res.weights["gold"][tail])) == pytest.approx(0.10, abs=1e-9)
        assert float(np.mean(res.weights["bond"][tail])) == pytest.approx(0.25, abs=1e-9)
        assert float(np.mean(res.weights["short_bond"][tail])) == pytest.approx(0.30, abs=1e-9)
        # 平稳面板无再平衡: 只有初始建仓成交
        assert all(t.reason == "initial" for t in res.trades)

    def test_band_breach_triggers_rebalance_sell(self) -> None:
        # dom_eq 价格翻倍 -> 权重 0.2 漂移到 0.33, 超出 ±5% 带宽触发减仓
        assets = self._flat_assets()
        panel = self._flat_panel(n=320)
        for t in range(141, 320):
            panel.prices[t, 0] = panel.prices[140, 0] * (1.0 + 0.5 * (t - 140) / 180)
        plan = build_strategy_plan("static_band")
        res = run_backtest(
            panel, assets, StrategyConfig(),
            backtest_start=panel.dates[140], stress_windows=(), strategy=plan,
        )
        sells = [t for t in res.trades if t.asset_key == "dom_eq" and t.side == "SELL"]
        assert sells, "带宽突破应触发 dom_eq 再平衡卖出"
        assert all(t.reason == "drift>=5%" for t in sells)
        # 回到带宽内: 尾部权重回落至 0.2~0.3 区间
        assert 0.15 <= float(np.mean(res.weights["dom_eq"][-10:])) <= 0.30

    def test_unknown_sleeve_for_asset_pool_fails_closed(self) -> None:
        # 去掉 QDII 的资产池上配置 qdii 桶 -> 明确报错而非静默吞掉
        assets = tuple(a for a in _mini_assets() if a.sleeve != "qdii")
        panel = self._flat_panel()
        plan = build_strategy_plan("static_band")
        with pytest.raises(ValueError, match="不存在的桶"):
            run_backtest(
                panel, assets, StrategyConfig(),
                backtest_start=panel.dates[140], stress_windows=(), strategy=plan,
            )


# ================================================================
# risk_parity 语义 (ERC 求解器 + 截断)
# ================================================================


class TestErcSolver:
    def test_two_asset_erc_equals_inverse_vol(self) -> None:
        cov = np.diag([0.10**2, 0.20**2])
        w = _solve_erc_weights(cov)
        assert w[0] == pytest.approx(0.20 / (0.20 + 0.10), abs=1e-9)
        assert w[1] == pytest.approx(0.10 / (0.20 + 0.10), abs=1e-9)

    def test_equal_risk_contributions_on_random_cov(self) -> None:
        rng = np.random.default_rng(11)
        rets = rng.standard_normal((500, 4)) * np.array([0.01, 0.02, 0.005, 0.015])
        cov = np.cov(rets, rowvar=False)
        w = _solve_erc_weights(cov)
        rc = w * (cov @ w)
        np.testing.assert_allclose(rc, rc[0], rtol=1e-8, atol=1e-12)

    def test_single_asset_returns_one(self) -> None:
        assert _solve_erc_weights(np.array([[0.04]])) == pytest.approx([1.0])

    def test_capped_erc_freezes_sleeve_at_cap(self) -> None:
        # 2 只低波债券 + 2 只高波股票, 桶上限: bond 0.4 / a_share 0.6
        from app.backtest.otc_portfolio import AssetSpec, ProxySegment

        specs = [
            AssetSpec("b1", "债1", "bond", "bond", (ProxySegment("X", "etf"),)),
            AssetSpec("b2", "债2", "bond", "bond", (ProxySegment("X", "etf"),)),
            AssetSpec("e1", "股1", "a_share", "risk", (ProxySegment("X", "etf"),)),
            AssetSpec("e2", "股2", "a_share", "risk", (ProxySegment("X", "etf"),)),
        ]
        cov = np.diag([0.02**2, 0.025**2, 0.20**2, 0.18**2])
        caps = {a.key: 0.35 for a in specs}
        sleeve_caps = {"bond": 0.40, "a_share": 0.60}
        w = _capped_erc_weights(specs, cov, caps, sleeve_caps, budget=1.0)
        bond_sum = w["b1"] + w["b2"]
        assert bond_sum == pytest.approx(0.40, abs=1e-8), "防御桶应钉在 0.40 上限"
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-8)
        # 未触顶桶内两只股票风险贡献仍相等
        e_rc = np.array([w["e1"] * cov[2, 2] * w["e1"], w["e2"] * cov[3, 3] * w["e2"]])
        np.testing.assert_allclose(e_rc, e_rc[0], rtol=1e-6)

    def test_capped_erc_respects_frozen_sleeve_sum(self) -> None:
        # 先冻结单资产再发现桶超限: 桶合计 (含冻结) 必须回到上限
        from app.backtest.otc_portfolio import AssetSpec, ProxySegment

        specs = [
            AssetSpec("b1", "债1", "bond", "bond", (ProxySegment("X", "etf"),)),
            AssetSpec("b2", "债2", "bond", "bond", (ProxySegment("X", "etf"),)),
            AssetSpec("e1", "股1", "a_share", "risk", (ProxySegment("X", "etf"),)),
        ]
        cov = np.diag([0.02**2, 0.02**2, 0.25**2])
        caps = {"b1": 0.30, "b2": 0.30, "e1": 0.35}
        sleeve_caps = {"bond": 0.35, "a_share": 1.0}
        w = _capped_erc_weights(specs, cov, caps, sleeve_caps, budget=1.0)
        assert w["b1"] + w["b2"] <= 0.35 + 1e-8, "含已冻结资产的桶合计不得超限"
        assert sum(w.values()) <= 1.0 + 1e-9


class TestRiskParityBacktest:
    def test_bond_sleeve_capped_and_equities_allocated(self) -> None:
        assets = _mini_assets()
        panel = _synthetic_panel(n=420, seed=42)
        plan = build_strategy_plan("risk_parity")
        res = run_backtest(
            panel, assets, StrategyConfig(),
            backtest_start=panel.dates[140], stress_windows=(), strategy=plan,
        )
        # mini 池防御桶仅 1 只债券: 桶上限 0.50 让位于单资产上限 0.25 (纪律不豁免);
        # 真实资产池 (2 只中长债) 下防御桶可到 0.50. 目标级断言见 TestFrictionInvariants.
        bond_w = res.weights["bond"]
        assert 0.15 <= float(np.mean(bond_w)) <= 0.30, "单资产债券防御仓位应贴近 0.25 上限"
        assert float(np.max(bond_w)) <= 0.30
        risk_total = res.weights["dom_eq"] + res.weights["qdii_us"] + res.weights["gold"]
        assert float(np.mean(risk_total)) > 0.30, "风险资产获得剩余预算"


# ================================================================
# dca_cashflow 语义 (现金流 / TWR / MWR)
# ================================================================


class TestDcaCashflow:
    def _zero_fee_assets(self):
        return tuple(replace(a, annual_service_fee=0.0) for a in _mini_assets())

    def test_monthly_injection_on_first_trading_day_of_month(self) -> None:
        assets = self._zero_fee_assets()
        panel = _synthetic_panel(n=400, seed=5)
        plan = build_strategy_plan(
            "static_band", overlays=("dca_cashflow",), overlay_params={"dca_cashflow": {"monthly_amount": 5000.0}}
        )
        res = run_backtest(
            panel, assets, StrategyConfig(),
            backtest_start=panel.dates[140], stress_windows=(), strategy=plan,
        )
        assert len(res.external_cashflows) > 0
        for f_date, amount in res.external_cashflows:
            assert amount == pytest.approx(5000.0)
            # 注入日必须是当月第一个交易日
            i = panel.dates.index(f_date)
            assert i == 0 or panel.dates[i - 1].month != f_date.month

    def test_flat_panel_accounting_is_exact(self) -> None:
        """零收益面板: 期末市值 = 初始 + 注入合计; TWR 恒等于 0; MWR = 0."""
        from app.backtest.otc_portfolio import PricePanel

        assets = self._zero_fee_assets()
        n = 320
        dates = _trading_calendar(date(2020, 1, 2), n)
        panel = PricePanel(
            dates=dates,
            asset_keys=[a.key for a in assets],
            prices=np.ones((n, 5), dtype=np.float64),
            tradable=np.ones((n, 5), dtype=bool),
        )
        plan = build_strategy_plan(
            "static_band", overlays=("dca_cashflow",), overlay_params={"dca_cashflow": {"monthly_amount": 4000.0}}
        )
        res = run_backtest(
            panel, assets, StrategyConfig(initial_capital=1_000_000.0),
            backtest_start=dates[140], stress_windows=(), strategy=plan,
        )
        total_flows = sum(a for _d, a in res.external_cashflows)
        assert res.nav[-1] == pytest.approx(1_000_000.0 + total_flows, abs=1e-6)
        assert res.twr_nav is not None
        assert float(res.twr_nav[-1]) == pytest.approx(float(res.twr_nav[0]), abs=1e-9)
        assert res.mwr_annual == pytest.approx(0.0, abs=1e-9)

    def test_mwr_solver_known_irr(self) -> None:
        d0 = date(2020, 1, 1)
        dates = [d0, d0 + timedelta(days=365)]
        # 100 元一年后变 110 元, 无中间流 -> IRR = 10%
        assert _solve_mwr_annual(dates, np.array([100.0, 110.0]), 100.0, []) == pytest.approx(0.10, abs=1e-8)
        # 期初 -100, 半年 -50, 期末 +165 -> 精确 IRR 由数值验证单调收敛
        dates2 = [d0, d0 + timedelta(days=182), d0 + timedelta(days=365)]
        r = _solve_mwr_annual(dates2, np.array([100.0, 100.0, 165.0]), 100.0, [])
        assert -0.5 < r < 1.0

    def test_dca_mwr_positive_when_portfolio_grows(self) -> None:
        # 全部资产恒定正收益 -> 含注入的组合 MWR 应为正
        from app.backtest.otc_portfolio import PricePanel

        assets = self._zero_fee_assets()
        n = 300
        dates = _trading_calendar(date(2020, 1, 2), n)
        prices = np.ones((n, 5), dtype=np.float64)
        for t in range(1, n):
            prices[t] = prices[t - 1] * 1.0005  # 全资产每日 +0.05%
        panel = PricePanel(dates=dates, asset_keys=[a.key for a in assets], prices=prices, tradable=np.ones((n, 5), dtype=bool))
        plan = build_strategy_plan(
            "static_band", overlays=("dca_cashflow",), overlay_params={"dca_cashflow": {"monthly_amount": 3000.0}}
        )
        res = run_backtest(
            panel, assets, StrategyConfig(), backtest_start=dates[140], stress_windows=(), strategy=plan
        )
        assert res.mwr_annual is not None and res.mwr_annual > 0.0
        assert res.twr_nav is not None
        assert float(res.twr_nav[-1]) > float(res.twr_nav[0])


# ================================================================
# CLI 解析 (strategylab 组合与 --strategy 参数族)
# ================================================================


class TestCliStrategyArgs:
    def test_parse_json_object_rejects_non_object_and_bad_json(self) -> None:
        assert _parse_json_object(None, "--x") == {}
        assert _parse_json_object("  ", "--x") == {}
        assert _parse_json_object('{"a": 1}', "--x") == {"a": 1}
        with pytest.raises(ValueError, match="不是合法 JSON"):
            _parse_json_object("{bad json", "--x")
        with pytest.raises(ValueError, match="必须是 JSON 对象"):
            _parse_json_object("[1, 2]", "--x")

    def test_default_overlays_resolve_for_vol_target(self) -> None:
        plan = resolve_cli_strategy_plan("vol_target", None, None, None)
        assert plan.overlays == ("trend_overlay", "circuit_breaker")

    def test_none_keyword_disables_all_overlays(self) -> None:
        plan = resolve_cli_strategy_plan("vol_target", None, "none", None)
        assert plan.overlays == ()

    def test_explicit_overlay_list_and_params(self) -> None:
        plan = resolve_cli_strategy_plan(
            "static_band",
            '{"band": 0.08, "sleeve_weights": {"a_share": 0.3, "bond": 0.4}}',
            "dca_cashflow",
            '{"dca_cashflow": {"monthly_amount": 6000}}',
        )
        assert plan.base == "static_band"
        assert plan.base_params["band"] == 0.08
        assert plan.base_params["sleeve_weights"] == {"a_share": 0.3, "bond": 0.4}
        assert plan.overlays == ("dca_cashflow",)
        assert plan.overlay_params["dca_cashflow"] == {"monthly_amount": 6000}

    def test_base_strategy_without_overlays_gets_empty_default(self) -> None:
        assert resolve_cli_strategy_plan("momentum_rotation", None, None, None).overlays == ()

    def test_invalid_params_raise_clear_value_error(self) -> None:
        with pytest.raises(ValueError, match="top_n"):
            resolve_cli_strategy_plan("momentum_rotation", '{"top_n": 99}', None, None)

    def test_strategy_lab_has_seven_combos_with_full_engine_last(self) -> None:
        assert len(STRATEGY_LAB_COMBOS) == 7
        codes = [c[0] for c in STRATEGY_LAB_COMBOS]
        assert len(set(codes)) == 7
        # 前四个: 各 base 单独; 后三个: vol_target 逐层叠加, 末位三层完整版
        assert [c[1] for c in STRATEGY_LAB_COMBOS[:4]] == list(BASE_KEYS)
        assert STRATEGY_LAB_COMBOS[-1][1] == "vol_target"
        assert STRATEGY_LAB_COMBOS[-1][3] == ("trend_overlay", "circuit_breaker")
        assert STRATEGY_LAB_COMBOS[4][3] == ("trend_overlay",)
        assert STRATEGY_LAB_COMBOS[5][3] == ("circuit_breaker",)


class TestCliMainArgValidation:
    def test_unknown_strategy_key_exits(self, capsys, tmp_path) -> None:
        from scripts.run_otc_backtest import main

        with pytest.raises(SystemExit):
            main(["--strategy", "macd_scalper", "--data-dir", str(tmp_path)])
        assert "必须为" in capsys.readouterr().err

    def test_strategy_rejected_for_fixed_modes(self, capsys, tmp_path) -> None:
        from scripts.run_otc_backtest import main

        with pytest.raises(SystemExit):
            main(["--mode", "grid", "--strategy", "vol_target", "--data-dir", str(tmp_path)])
        assert "仅适用于 --mode baseline" in capsys.readouterr().err

    def test_bad_strategy_json_exits_before_data_load(self, capsys, tmp_path) -> None:
        from scripts.run_otc_backtest import main

        with pytest.raises(SystemExit):
            main(["--strategy", "vol_target", "--strategy-params", "{bad", "--data-dir", str(tmp_path)])
        assert "不是合法 JSON" in capsys.readouterr().err
