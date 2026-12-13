"""场外基金计划 Phase 0 -- 跨资产低回撤三层风控回测引擎 + 策略库注册表.

严格隔离信号生成与成交模拟, 杜绝未来函数:
  - 信号日 t 仅使用 <= t 的收盘价、均线、波动率与组合净值
  - 境内基金按 T+1 收盘净值成交; QDII 按 T+2 收盘净值成交
  - FIFO 持仓批次追踪自然日持有期, 策略层拦截 <7 天赎回 (防止触发 1.5% 惩罚费)
  - 按实际自然日逐日计提 C 类销售服务费 (销售服务费按年化 / 365 折算)
  - 常规再平衡按每 5 个交易日例行评估, 单资产偏离 >= 5% 或趋势档位变化才调仓
  - 任意交易日总净值回撤触及 -6% 时立即触发熔断 (风险仓位减半转入短债池),
    恢复须同时满足近 20 日组合波动率回落与资产站回均线, 分 3 批恢复.

策略库 (STRATEGY_REGISTRY, 见「Stage 2: 策略库注册表」):
  - base 配权策略: vol_target (现行) / static_band / momentum_rotation / risk_parity;
  - overlay 叠加层: trend_overlay (L2) / circuit_breaker (L3) / dca_cashflow (月度定投);
  - 所有策略共用上述摩擦引擎保证对比公平; 只收录周/月频低换手策略 (高频择时
    在场外申赎摩擦下不可行, MACD 类高频指标明确不入库);
  - run_backtest 不传 strategy 参数时逐位复现现行 vol_target 全三层默认行为.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

import numpy as np

from app.repository import KlineRepository

TRADING_DAYS_PER_YEAR = 243.0

AssetCategory = Literal["risk", "bond", "cash"]


@dataclass(frozen=True)
class ProxySegment:
    """单一逻辑资产的历史代理映射段 (支持上市前无缝收益率拼接)."""

    symbol: str
    asset_type: Literal["index", "etf"]
    start_date: date | None = None  # None 表示从数据起点开始


@dataclass(frozen=True)
class AssetSpec:
    """组合中单个逻辑资产的配置与场外摩擦参数."""

    key: str
    label: str
    sleeve: str
    category: AssetCategory
    segments: tuple[ProxySegment, ...]
    settle_delay: int = 1  # 成交延迟交易日数: 境内 T+1, QDII T+2
    min_hold_calendar_days: int = 7  # 0 赎回费所需自然日持有期
    annual_service_fee: float = 0.003  # C 类年化销售服务费 (小数制)
    is_qdii: bool = False  # QDII 使用 MA120 +/-2% 缓冲带主开关
    # 扣费后净超额年化假设 (仅作用于持有份额收益, 不污染基准均线/波动信号; 仅用于超额情景建模)
    annual_alpha_drift: float = 0.0


# 默认代理资产池映射 (与蓝图 2.1 / Phase 0 数据补齐清单一一对应)
DEFAULT_ASSETS: tuple[AssetSpec, ...] = (
    # ---- A 股权益 sleeve (稳态合计上限 25%) ----
    AssetSpec(
        key="csi300",
        label="沪深300",
        sleeve="a_share",
        category="risk",
        segments=(ProxySegment("000300.SH", "index"),),
        settle_delay=1,
        min_hold_calendar_days=7,
        annual_service_fee=0.0030,
    ),
    AssetSpec(
        key="csi500",
        label="中证500",
        sleeve="a_share",
        category="risk",
        segments=(ProxySegment("000905.SH", "index"),),
        settle_delay=1,
        min_hold_calendar_days=7,
        annual_service_fee=0.0030,
    ),
    AssetSpec(
        key="csi1000",
        label="中证1000",
        sleeve="a_share",
        category="risk",
        segments=(ProxySegment("000852.SH", "index"),),
        settle_delay=1,
        min_hold_calendar_days=7,
        annual_service_fee=0.0030,
    ),
    AssetSpec(
        key="div_lowvol",
        label="红利低波",
        sleeve="a_share",
        category="risk",
        segments=(
            ProxySegment("510880.SH", "etf"),
            ProxySegment("512890.SH", "etf", start_date=date(2019, 1, 18)),
        ),
        settle_delay=1,
        min_hold_calendar_days=7,
        annual_service_fee=0.0030,
    ),
    # ---- 黄金 sleeve (稳态上限 20%) ----
    AssetSpec(
        key="gold",
        label="黄金ETF",
        sleeve="gold",
        category="risk",
        segments=(ProxySegment("518880.SH", "etf"),),
        settle_delay=1,
        min_hold_calendar_days=7,
        annual_service_fee=0.0030,
    ),
    # ---- 跨境 QDII sleeve (稳态合计上限 25%) ----
    AssetSpec(
        key="nasdaq100",
        label="纳指100 QDII",
        sleeve="qdii",
        category="risk",
        segments=(ProxySegment("513100.SH", "etf"),),
        settle_delay=2,
        min_hold_calendar_days=7,
        annual_service_fee=0.0040,
        is_qdii=True,
    ),
    AssetSpec(
        key="sp500",
        label="标普500 QDII",
        sleeve="qdii",
        category="risk",
        segments=(ProxySegment("513500.SH", "etf"),),
        settle_delay=2,
        min_hold_calendar_days=7,
        annual_service_fee=0.0040,
        is_qdii=True,
    ),
    # ---- 中长利率债压舱石 sleeve (稳态 25%) ----
    AssetSpec(
        key="bond_policy",
        label="政金债(7-10Y)",
        sleeve="bond",
        category="bond",
        segments=(
            ProxySegment("511010.SH", "etf"),
            ProxySegment("511260.SH", "etf", start_date=date(2017, 8, 24)),
            ProxySegment("511520.SH", "etf", start_date=date(2022, 10, 25)),
        ),
        settle_delay=1,
        min_hold_calendar_days=7,
        annual_service_fee=0.0010,
    ),
    AssetSpec(
        key="bond_30y",
        label="30年国债",
        sleeve="bond",
        category="bond",
        segments=(
            ProxySegment("511010.SH", "etf"),
            ProxySegment("511260.SH", "etf", start_date=date(2017, 8, 24)),
            ProxySegment("511090.SH", "etf", start_date=date(2023, 6, 13)),
        ),
        settle_delay=1,
        min_hold_calendar_days=7,
        annual_service_fee=0.0010,
    ),
    # ---- 短债 / 活期宝中转池 ----
    AssetSpec(
        key="short_bond",
        label="短债/货币中转池",
        sleeve="cash",
        category="cash",
        segments=(
            ProxySegment("511880.SH", "etf"),
            ProxySegment("511360.SH", "etf", start_date=date(2020, 9, 25)),
        ),
        settle_delay=1,
        min_hold_calendar_days=0,  # 活期宝/超短债超级转换中转站无 7 天惩罚锁
        annual_service_fee=0.0010,
    ),
)


@dataclass(frozen=True)
class StrategyConfig:
    """三层风控与场外摩擦参数."""

    initial_capital: float = 1_000_000.0
    # Layer 1: 事前波动率配比
    vol_window: int = 60
    vol_floor: float = 0.05  # 防止极低波动资产权重畸高
    target_vol: float = 0.07  # 组合目标年化波动率 (蓝图 6%-8% 中值)
    max_single_asset_weight: float = 0.25
    total_risk_cap: float = 0.70  # 蓝图稳态风险上限 65%-75%
    sleeve_caps: dict[str, float] = field(
        default_factory=lambda: {"a_share": 0.25, "qdii": 0.25, "gold": 0.20}
    )
    bond_base_weight: float = 0.25  # 蓝图中长债底仓 20%-35%
    bond_vol_floor: float = 0.015
    # Layer 2: 分档趋势滤网
    ma_fast: int = 60
    ma_slow: int = 120
    qdii_ma_buffer: float = 0.02  # +/-2% 滞回缓冲带
    # 再平衡节奏与偏离阈值
    rebalance_every_n_days: int = 5  # 每 5 个交易日例行评估 (约每周一次)
    drift_threshold: float = 0.05  # 单资产偏离 >= 5% 或档位变化才执行
    # Layer 3: -6% 总回撤熔断
    cb_drawdown_trigger: float = -0.06
    cb_cut_multiplier: float = 0.50
    cb_recover_vol_window: int = 20
    cb_recover_vol_max: float = 0.08
    cb_recover_steps: tuple[float, ...] = (0.67, 0.84, 1.00)
    cb_step_cooldown_days: int = 10  # 每次恢复阶梯至少间隔 10 个交易日
    # 惩罚赎回费
    penalty_redemption_fee: float = 0.015
    # 可选: 用固定年化收益率替代短债 ETF 序列 (如 0.02 作敏感性对照)
    flat_cash_annual_rate: float | None = None
    # 是否启用三层引擎 (用于消融对照实验)
    enable_vol_target: bool = True
    enable_trend_filter: bool = True
    enable_circuit_breaker: bool = True
    # 可选: 风险桶内单资产相对桶预算的最低占比下限 (如 {"star50": 0.15} 表示至少占所属风险桶的 15%)
    intra_sleeve_min_shares: dict[str, float] = field(default_factory=dict)
    # 可选: Phase 1 试跑爬坡配置 (ramp_trading_days > 0 时按交易日进度线性爬坡至稳态参数)
    ramp_trading_days: int = 0
    ramp_start_risk_cap: float | None = None
    ramp_start_target_vol: float | None = None
    ramp_start_bond_weight: float | None = None
    ramp_milestone_days: int = 20  # 爬坡期内每 20 交易日 (~1个月) 允许按新目标步进调仓


def resolve_ramped_config(cfg: StrategyConfig, step: int) -> StrategyConfig:
    """按已运行交易日数 step 严格因果解析爬坡期内的有效 L1 参数.

    未启用爬坡 (ramp_trading_days <= 0) 或已满期时原样返回 cfg.
    """
    if cfg.ramp_trading_days <= 0 or step >= cfg.ramp_trading_days:
        return cfg

    from dataclasses import replace

    prog = max(0.0, min(1.0, step / float(cfg.ramp_trading_days)))
    start_risk = cfg.total_risk_cap if cfg.ramp_start_risk_cap is None else cfg.ramp_start_risk_cap
    start_vol = cfg.target_vol if cfg.ramp_start_target_vol is None else cfg.ramp_start_target_vol
    start_bond = cfg.bond_base_weight if cfg.ramp_start_bond_weight is None else cfg.ramp_start_bond_weight

    eff_risk = start_risk + prog * (cfg.total_risk_cap - start_risk)
    eff_vol = start_vol + prog * (cfg.target_vol - start_vol)
    eff_bond = start_bond + prog * (cfg.bond_base_weight - start_bond)
    risk_ratio = (eff_risk / cfg.total_risk_cap) if cfg.total_risk_cap > 1e-12 else 1.0
    eff_sleeves = {k: v * risk_ratio for k, v in cfg.sleeve_caps.items()}

    return replace(
        cfg,
        total_risk_cap=eff_risk,
        target_vol=eff_vol,
        bond_base_weight=eff_bond,
        sleeve_caps=eff_sleeves,
    )


@dataclass
class PricePanel:
    """对齐到统一交易日历的价格与可交易状态矩阵."""

    dates: list[date]
    asset_keys: list[str]
    prices: np.ndarray  # shape (T, M), 前复权 / 拼接后净值
    tradable: np.ndarray  # shape (T, M), bool, 停牌/无成交日为 False
    source_symbol: dict[str, list[str]] = field(default_factory=dict)


# ================================================================
# Stage 2: 策略库注册表 (base 配权策略 + overlay 叠加层)
# ================================================================
#
# 设计铁律:
#   1. 所有策略共享同一套场外摩擦引擎 (T+1/T+2 确认、7/30 天锁定与 1.5% 罚金、
#      C 类服务费日计提), 保证横向对比公平;
#   2. 只收录周/月频低换手策略 (场外申赎结构排斥高频择时);
#   3. 不传 strategy 参数时保持现行 vol_target 全三层引擎, 逐位复现默认行为.


ParamType = Literal["number", "integer", "enum", "sleeve_weights"]

# 场外基金计划标准资产桶 (sleeve_weights 参数的合法键)
OTC_SLEEVE_KEYS: tuple[str, ...] = ("a_share", "qdii", "gold", "bond")

# 评估频率 -> 例行评估间隔交易日数
EVAL_FREQ_TRADING_DAYS: dict[str, int] = {"weekly": 5, "monthly": 21}


@dataclass(frozen=True)
class ParamSpec:
    """单个策略参数的前端友好 schema (key-value, 带默认值与取值范围)."""

    key: str
    label: str
    type: ParamType
    default: float | int | str | dict[str, float]
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] | None = None  # enum 合法取值
    sleeve_keys: tuple[str, ...] | None = None  # sleeve_weights 合法键
    description: str = ""

    def to_dict(self) -> dict:
        out: dict = {
            "key": self.key,
            "label": self.label,
            "type": self.type,
            "default": self.default,
            "description": self.description,
        }
        if self.minimum is not None:
            out["min"] = self.minimum
        if self.maximum is not None:
            out["max"] = self.maximum
        if self.choices is not None:
            out["choices"] = list(self.choices)
        if self.sleeve_keys is not None:
            out["sleeve_keys"] = list(self.sleeve_keys)
        return out


@dataclass(frozen=True)
class StrategySpec:
    """策略注册表条目: base 决定目标配权, overlay 叠加在任意 base 之上."""

    key: str
    label: str
    kind: Literal["base", "overlay"]
    description: str
    params: tuple[ParamSpec, ...] = ()
    # base 策略不显式指定 overlay 时的默认叠加集 (vol_target 保持现行 L2+L3 默认)
    default_overlays: tuple[str, ...] = ()


STRATEGY_REGISTRY: dict[str, StrategySpec] = {
    # ---- base: 配权策略 (决定目标权重) ----
    "vol_target": StrategySpec(
        key="vol_target",
        label="波动率配权 (现行引擎)",
        kind="base",
        description=(
            "事前波动率倒数配比 + 组合目标波动率锁波 + 桶/单资产上限截断, "
            "即现行三层引擎的第一层; NoQ-Opt / 12C 均为该策略的参数实例."
        ),
        default_overlays=("trend_overlay", "circuit_breaker"),
        params=(
            ParamSpec("vol_window", "波动率窗口 (交易日)", "integer", 60, 20, 250),
            ParamSpec("target_vol", "组合目标年化波动率", "number", 0.07, 0.01, 0.30),
            ParamSpec("total_risk_cap", "风险资产总上限", "number", 0.70, 0.10, 1.00),
            ParamSpec("bond_base_weight", "中长债压舱底仓", "number", 0.25, 0.0, 0.60),
            ParamSpec("max_single_asset_weight", "单资产权重上限", "number", 0.25, 0.05, 1.00),
            ParamSpec("sleeve_cap_a_share", "A 股桶上限", "number", 0.25, 0.05, 1.00),
            ParamSpec("sleeve_cap_qdii", "QDII 桶上限", "number", 0.25, 0.05, 1.00),
            ParamSpec("sleeve_cap_gold", "黄金桶上限", "number", 0.20, 0.05, 1.00),
            ParamSpec("drift_threshold", "再平衡偏离阈值", "number", 0.05, 0.005, 0.50),
            ParamSpec("rebalance_every_n_days", "例行评估间隔 (交易日)", "integer", 5, 1, 63),
        ),
    ),
    "static_band": StrategySpec(
        key="static_band",
        label="固定比例 + 偏离带再平衡",
        kind="base",
        description=(
            "按各桶固定比例持有, 单桶权重偏离带宽 ±X% 时回到目标比例; "
            "桶内多资产均分并受单资产上限约束."
        ),
        params=(
            ParamSpec(
                "sleeve_weights",
                "各桶目标权重",
                "sleeve_weights",
                {"a_share": 0.20, "qdii": 0.15, "gold": 0.10, "bond": 0.35},
                sleeve_keys=OTC_SLEEVE_KEYS,
                description="未指定的桶权重为 0; 剩余权重归短债/现金中转池.",
            ),
            ParamSpec("band", "偏离带宽度 (绝对权重)", "number", 0.05, 0.005, 0.50),
            ParamSpec(
                "eval_freq", "评估频率", "enum", "weekly", choices=("weekly", "monthly")
            ),
        ),
    ),
    "momentum_rotation": StrategySpec(
        key="momentum_rotation",
        label="跨资产动量轮动",
        kind="base",
        description=(
            "按回看期总收益对全部风险资产排名, 持有前 N 名 (进出带缓冲防频繁换仓); "
            "持有集均分风险预算并受桶/单资产上限约束, 其余资金停泊中长债与短债池."
        ),
        params=(
            ParamSpec("lookback_days", "动量回看期 (交易日)", "integer", 243, 60, 504),
            ParamSpec("min_history_days", "最少动量历史 (交易日)", "integer", 60, 20, 252),
            ParamSpec("top_n", "持有前 N 名", "integer", 3, 1, 8),
            ParamSpec("entry_buffer", "进入缓冲 (名次)", "integer", 0, 0, 5),
            ParamSpec("exit_buffer", "退出缓冲 (名次)", "integer", 1, 0, 5),
            ParamSpec("risk_budget", "轮动仓总预算", "number", 0.60, 0.10, 1.00),
            ParamSpec("bond_weight", "中长债底仓", "number", 0.25, 0.0, 0.80),
            ParamSpec(
                "eval_freq",
                "换仓评估频率",
                "enum",
                "monthly",
                choices=("weekly", "monthly"),
                description="例行换仓节奏; 熔断触发/恢复当日引擎会额外重估目标权重 (仍只用 <= t 数据).",
            ),
        ),
    ),
    "risk_parity": StrategySpec(
        key="risk_parity",
        label="等风险贡献配权",
        kind="base",
        description=(
            "全部非现金资产 (风险 + 中长债) 求解等风险贡献权重 (ERC), "
            "桶上限与单资产上限触顶后其余资产在剩余预算内重新求解; "
            "防御 (中长债) 桶有独立上限; 短债承接余量."
        ),
        params=(
            ParamSpec("cov_window", "协方差窗口 (交易日)", "integer", 60, 20, 250),
            ParamSpec("bond_sleeve_cap", "防御 (中长债) 桶上限", "number", 0.50, 0.05, 0.95),
        ),
    ),
    # ---- overlay: 叠加层 (可与任意 base 组合) ----
    "trend_overlay": StrategySpec(
        key="trend_overlay",
        label="MA 双线分档趋势滤网 (L2)",
        kind="overlay",
        description=(
            "现行第二层趋势滤网: 现价站上快慢双线满仓系数 1.0, 仅站稳一条 0.5, "
            "双线下方 0.0; QDII 以慢线为主开关并带 ±X% 滞回缓冲带."
        ),
        params=(
            ParamSpec("ma_fast", "快均线 (交易日)", "integer", 60, 5, 250),
            ParamSpec("ma_slow", "慢均线 (交易日)", "integer", 120, 20, 500),
            ParamSpec("qdii_buffer", "QDII 滞回缓冲带 (±)", "number", 0.02, 0.0, 0.20),
        ),
    ),
    "circuit_breaker": StrategySpec(
        key="circuit_breaker",
        label="总回撤熔断削半 + 分批恢复 (L3)",
        kind="overlay",
        description=(
            "现行第三层熔断: 组合自参考峰回撤触及触发线时风险仓位乘削减系数, "
            "近 20 日组合波动率回落且风险资产站回均线后分 3 批恢复."
        ),
        params=(
            ParamSpec("drawdown_trigger", "回撤触发线", "number", -0.06, -0.50, -0.005),
            ParamSpec("cut_multiplier", "触发后风险仓系数", "number", 0.50, 0.05, 0.95),
            ParamSpec("recover_vol_max", "恢复波动率上限", "number", 0.08, 0.01, 0.50),
            ParamSpec("step_cooldown_days", "恢复阶梯间隔 (交易日)", "integer", 10, 1, 60),
        ),
    ),
    "dca_cashflow": StrategySpec(
        key="dca_cashflow",
        label="月度现金流追加 (定投)",
        kind="overlay",
        description=(
            "每月首个交易日向组合追加固定金额外部现金流; 净值口径改为 "
            "TWR (时间加权) / MWR (资金加权内部收益率) 双列, 可叠加于任意 base."
        ),
        params=(
            ParamSpec("monthly_amount", "每月追加金额 (元)", "number", 10_000.0, 100.0, 10_000_000.0),
        ),
    ),
}


def describe_strategy_registry() -> dict:
    """导出注册表 schema (前端可直接渲染策略下拉与参数表单)."""
    return {
        "sleeve_keys": list(OTC_SLEEVE_KEYS),
        "eval_freq_days": dict(EVAL_FREQ_TRADING_DAYS),
        "strategies": [
            {
                "key": spec.key,
                "label": spec.label,
                "kind": spec.kind,
                "description": spec.description,
                "default_overlays": list(spec.default_overlays),
                "params": [p.to_dict() for p in spec.params],
            }
            for spec in STRATEGY_REGISTRY.values()
        ],
    }


def _validate_param_value(spec: ParamSpec, value: object, *, owner: str) -> float | int | str | dict[str, float]:
    """校验并归一单个参数值 (fail-closed, 报错信息含参数名与合法范围)."""
    if spec.type in ("number", "integer"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{owner} 参数 {spec.key} 需要数值, 收到 {type(value).__name__}")
        if not math.isfinite(float(value)):
            raise ValueError(f"{owner} 参数 {spec.key} 必须为有限数值")
        if spec.type == "integer" and int(value) != value:
            raise ValueError(f"{owner} 参数 {spec.key} 必须为整数, 收到 {value}")
        val: float | int = int(value) if spec.type == "integer" else float(value)
        if spec.minimum is not None and val < spec.minimum:
            raise ValueError(f"{owner} 参数 {spec.key}={val} 低于下限 {spec.minimum}")
        if spec.maximum is not None and val > spec.maximum:
            raise ValueError(f"{owner} 参数 {spec.key}={val} 超过上限 {spec.maximum}")
        return val
    if spec.type == "enum":
        if value not in (spec.choices or ()):
            raise ValueError(
                f"{owner} 参数 {spec.key} 必须为 {list(spec.choices or ())} 之一, 收到 {value!r}"
            )
        return str(value)
    if spec.type == "sleeve_weights":
        if not isinstance(value, dict):
            raise ValueError(f"{owner} 参数 {spec.key} 需要对象 (桶名 -> 权重), 收到 {type(value).__name__}")
        legal = spec.sleeve_keys or OTC_SLEEVE_KEYS
        out: dict[str, float] = {}
        for k, v in value.items():
            if k not in legal:
                raise ValueError(f"{owner} 参数 {spec.key} 含未知桶 {k!r} (合法桶: {list(legal)})")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"{owner} 参数 {spec.key}[{k}] 需要数值")
            if v < 0.0 or v > 1.0:
                raise ValueError(f"{owner} 参数 {spec.key}[{k}]={v} 超出 [0, 1]")
            out[str(k)] = float(v)
        return out
    raise ValueError(f"{owner} 参数 {spec.key} 类型 {spec.type} 未支持")  # pragma: no cover


def validate_strategy_params(
    strategy_key: str,
    params: object,
    *,
    strict_unknown: bool = True,
) -> dict:
    """按注册表 schema 校验用户提供的参数, 返回仅含已提供键的合法参数 dict.

    - 未知策略 / 未知参数 / 类型与范围违规均抛 ValueError (中文报错);
    - 返回值不含未提供键 (默认值仅在 `_strategy_full_params` 中合并),
      以保证未指定的 vol_target 旋钮继续沿用调用方 StrategyConfig 的现值.
    """
    spec = STRATEGY_REGISTRY.get(strategy_key)
    if spec is None:
        legal = sorted(STRATEGY_REGISTRY)
        raise ValueError(f"未知策略 {strategy_key!r} (合法键: {legal})")
    if params is None:
        return {}
    if not isinstance(params, dict):
        raise ValueError(f"策略 {strategy_key} 参数必须是 JSON 对象, 收到 {type(params).__name__}")
    known = {p.key: p for p in spec.params}
    if strict_unknown:
        for k in params:
            if k not in known:
                raise ValueError(
                    f"策略 {strategy_key} 不存在参数 {k!r} (合法参数: {sorted(known)})"
                )
    return {
        k: _validate_param_value(known[k], v, owner=strategy_key)
        for k, v in params.items()
        if k in known
    }


def _strategy_full_params(strategy_key: str, provided: dict) -> dict:
    """合并默认值与已提供参数, 供策略内部逻辑使用 (含跨字段约束校验)."""
    spec = STRATEGY_REGISTRY[strategy_key]
    full: dict = {p.key: p.default for p in spec.params}
    for p in spec.params:
        if p.key in provided:
            if p.type == "sleeve_weights":
                merged = dict(p.default) if isinstance(p.default, dict) else {}
                merged.update(provided[p.key])
                full[p.key] = merged
            else:
                full[p.key] = provided[p.key]
    _validate_cross_fields(strategy_key, full)
    return full


def _validate_cross_fields(strategy_key: str, full: dict) -> None:
    """跨字段约束校验 (ma_slow > ma_fast / 权重和 / 回看期 >= 最少历史)."""
    owner = strategy_key
    if (
        strategy_key == "trend_overlay"
        and full.get("ma_fast")
        and full.get("ma_slow")
        and full["ma_slow"] <= full["ma_fast"]
    ):
        raise ValueError(
            f"{owner} 参数 ma_slow ({full['ma_slow']}) 必须大于 ma_fast ({full['ma_fast']})"
        )
    if strategy_key == "static_band":
        w = full.get("sleeve_weights") or {}
        total = sum(v for v in w.values())
        if total > 1.0 + 1e-9:
            raise ValueError(f"{owner} 参数 sleeve_weights 之和 {total:.4f} 超过 1.0 (短债池无负权重)")
    if strategy_key == "momentum_rotation" and full["lookback_days"] < full["min_history_days"]:
        raise ValueError(
            f"{owner} 参数 lookback_days ({full['lookback_days']}) 不得小于 "
            f"min_history_days ({full['min_history_days']})"
        )


@dataclass(frozen=True)
class StrategyPlan:
    """一次回测的完整策略组合: base + overlays (参数已经 schema 校验)."""

    base: str
    base_params: dict[str, float | int | str | dict[str, float]] = field(default_factory=dict)
    overlays: tuple[str, ...] = ()
    overlay_params: dict[str, dict[str, float | int | str | dict[str, float]]] = field(
        default_factory=dict
    )

    def describe(self) -> dict:
        """人读摘要 (报告 / 日志用)."""
        return {
            "base": self.base,
            "base_params": self.base_params,
            "overlays": list(self.overlays),
            "overlay_params": self.overlay_params,
        }


def build_strategy_plan(
    base: str,
    base_params: dict | None = None,
    overlays: tuple[str, ...] | list[str] | None = None,
    overlay_params: dict[str, dict] | None = None,
) -> StrategyPlan:
    """构建并整体校验策略组合计划 (base 必须为 base 策略, overlay 必须为 overlay 策略)."""
    base_spec = STRATEGY_REGISTRY.get(base)
    if base_spec is None or base_spec.kind != "base":
        legal = sorted(k for k, s in STRATEGY_REGISTRY.items() if s.kind == "base")
        raise ValueError(f"未知 base 策略 {base!r} (合法键: {legal})")

    ov_list: list[str] = []
    for ov in overlays or ():
        ov_spec = STRATEGY_REGISTRY.get(ov)
        if ov_spec is None or ov_spec.kind != "overlay":
            legal = sorted(k for k, s in STRATEGY_REGISTRY.items() if s.kind == "overlay")
            raise ValueError(f"未知 overlay {ov!r} (合法键: {legal})")
        if ov in ov_list:
            raise ValueError(f"overlay {ov!r} 重复指定")
        ov_list.append(ov)

    if overlay_params:
        for ov_key in overlay_params:
            if ov_key not in ov_list:
                raise ValueError(f"overlay_params 含未启用的 overlay {ov_key!r} 的参数")

    validated_base = validate_strategy_params(base, base_params)
    validated_overlays: dict[str, dict] = {
        ov: validate_strategy_params(ov, (overlay_params or {}).get(ov)) for ov in ov_list
    }
    # 触发跨字段约束校验 (ma_slow > ma_fast / 权重和 / 回看期约束), fail-closed 于构建期
    _strategy_full_params(base, validated_base)
    for ov, ov_params in validated_overlays.items():
        _strategy_full_params(ov, ov_params)

    return StrategyPlan(
        base=base,
        base_params=validated_base,
        overlays=tuple(ov_list),
        overlay_params=validated_overlays,
    )


# vol_target 策略参数 -> StrategyConfig 字段映射 (仅显式提供的键覆盖 cfg)
_VOL_TARGET_CFG_FIELDS: dict[str, str] = {
    "vol_window": "vol_window",
    "target_vol": "target_vol",
    "total_risk_cap": "total_risk_cap",
    "bond_base_weight": "bond_base_weight",
    "max_single_asset_weight": "max_single_asset_weight",
    "drift_threshold": "drift_threshold",
    "rebalance_every_n_days": "rebalance_every_n_days",
}
_VOL_TARGET_SLEEVE_PARAM_TO_KEY = {
    "sleeve_cap_a_share": "a_share",
    "sleeve_cap_qdii": "qdii",
    "sleeve_cap_gold": "gold",
}
_TREND_CFG_FIELDS: dict[str, str] = {
    "ma_fast": "ma_fast",
    "ma_slow": "ma_slow",
    "qdii_buffer": "qdii_ma_buffer",
}
_CB_CFG_FIELDS: dict[str, str] = {
    "drawdown_trigger": "cb_drawdown_trigger",
    "cut_multiplier": "cb_cut_multiplier",
    "recover_vol_max": "cb_recover_vol_max",
    "step_cooldown_days": "cb_step_cooldown_days",
}


@dataclass
class WeightContext:
    """base 策略在例行评估日收到的因果上下文 (仅含 <= t 的数据)."""

    panel: PricePanel
    assets: tuple[AssetSpec, ...]
    cfg: StrategyConfig
    t: int  # 当前评估日在价格面板中的索引
    step: int  # 回测内交易日步数
    active_mask: np.ndarray  # 已上市且满预热窗口的资产 (shape: M)
    returns_window: np.ndarray  # 近 vol_window 个交易日收益率矩阵 (仅 vol_target 使用)
    state: dict  # 跨评估日持久状态 (momentum 迟滞等)


def _base_vol_target_weights(ctx: WeightContext) -> tuple[dict[str, float], float]:
    """base=vol_target: 现行第一层事前波动率配权 (逐位复现 compute_layer1_target_weights)."""
    return compute_layer1_target_weights(
        ctx.returns_window, ctx.assets, ctx.cfg, active_mask=ctx.active_mask
    )


def _asset_col_map(assets: tuple[AssetSpec, ...]) -> dict[str, int]:
    return {a.key: i for i, a in enumerate(assets)}


def _active_non_cash(
    assets: tuple[AssetSpec, ...], active: np.ndarray, *, sleeves: tuple[str, ...] | None = None
) -> list[AssetSpec]:
    """筛选已上市/已预热且属于指定桶的非现金资产."""
    return [
        a
        for i, a in enumerate(assets)
        if a.category != "cash" and active[i] and (sleeves is None or a.sleeve in sleeves)
    ]


def _sleeve_weights_to_asset_weights(
    sleeve_budgets: dict[str, float],
    members: dict[str, list[AssetSpec]],
    *,
    single_cap: float,
    equal_split: bool,
    inv_vols: dict[str, float] | None = None,
) -> dict[str, float]:
    """桶预算 -> 桶内单资产权重 (均分或倒波动率, 单资产上限截断并桶内重分配)."""
    out: dict[str, float] = {}
    for sleeve, budget in sleeve_budgets.items():
        spec_list = members.get(sleeve, [])
        if not spec_list or budget <= 1e-12:
            continue
        if equal_split or inv_vols is None:
            iv = {a.key: 1.0 for a in spec_list}
        else:
            iv = {a.key: max(inv_vols.get(a.key, 1.0), 1e-6) for a in spec_list}
        caps = {a.key: single_cap for a in spec_list}
        allocated = _allocate_capped_inverse_vol(iv, caps, budget)
        for k, w in allocated.items():
            out[k] = w
    return out


def _make_static_band_fn(params: dict):
    """base=static_band: 固定桶比例 + 桶内均分 (单资产上限截断)."""
    sleeve_w: dict[str, float] = {k: float(v) for k, v in params["sleeve_weights"].items()}

    def fn(ctx: WeightContext) -> tuple[dict[str, float], float]:
        assets = ctx.assets
        pool_sleeves = {a.sleeve for a in assets}
        unknown = sorted(set(sleeve_w) - pool_sleeves)
        if unknown:
            raise ValueError(
                f"static_band 参数 sleeve_weights 引用了资产池中不存在的桶 {unknown} "
                f"(资产池实际桶: {sorted(pool_sleeves)})"
            )
        base_w: dict[str, float] = {a.key: 0.0 for a in assets}
        members: dict[str, list[AssetSpec]] = {
            sleeve: _active_non_cash(assets, ctx.active_mask, sleeves=(sleeve,)) for sleeve in sleeve_w
        }
        allocated = _sleeve_weights_to_asset_weights(
            dict(sleeve_w), members, single_cap=ctx.cfg.max_single_asset_weight, equal_split=True
        )
        base_w.update(allocated)
        ex_vol = _ex_ante_portfolio_vol(base_w, assets, ctx.returns_window, ctx.active_mask)
        return base_w, ex_vol

    return fn


def _momentum_target_holding(
    ranked_keys: list[str],
    held: frozenset[str],
    top_n: int,
    entry_buffer: int,
    exit_buffer: int,
) -> tuple[list[str], list[str], list[str]]:
    """带进出缓冲的轮动持有集选择.

    - 排名 (0 起) < top_n + exit_buffer 的已持有资产继续持有;
    - 空位由排名 < top_n - entry_buffer 的未持有资产递补;
    - 首次建仓 (held 为空) 直接取前 top_n.
    返回 (目标持有集, 新进入, 被剔除).
    """
    rank = {k: i for i, k in enumerate(ranked_keys)}
    if not held:
        target = list(ranked_keys[:top_n])
        return target, list(target), []
    keep = [k for k in held if k in rank and rank[k] < top_n + exit_buffer]
    dropped = [k for k in held if k not in keep]
    candidates = [k for k in ranked_keys if k not in held and rank[k] < top_n - entry_buffer]
    vacancies = max(0, top_n - len(keep))
    entered = candidates[:vacancies]
    target = keep + entered
    return target, entered, dropped


def _make_momentum_fn(params: dict):
    """base=momentum_rotation: 回看期动量排名 + 迟滞持有集 + 均分风险预算."""
    lookback = int(params["lookback_days"])
    min_hist = int(params["min_history_days"])
    top_n = int(params["top_n"])
    entry_buf = int(params["entry_buffer"])
    exit_buf = int(params["exit_buffer"])
    risk_budget = float(params["risk_budget"])
    bond_weight = float(params["bond_weight"])

    def fn(ctx: WeightContext) -> tuple[dict[str, float], float]:
        assets = ctx.assets
        panel = ctx.panel
        t = ctx.t
        prices = panel.prices
        base_w: dict[str, float] = {a.key: 0.0 for a in assets}

        # 1) 严格因果动量打分: 回看窗口内首个有效价 -> t 收盘的总收益 (历史不足 min_hist 剔除)
        scores: list[tuple[float, str]] = []
        key_to_col = _asset_col_map(assets)
        risk_specs = [
            a for i, a in enumerate(assets) if a.category == "risk" and ctx.active_mask[i]
        ]
        for a in risk_specs:
            col = key_to_col[a.key]
            win_start = max(0, t - lookback + 1)
            ref_p: float | None = None
            valid_days = 0
            for tt in range(win_start, t + 1):
                p = prices[tt, col]
                if np.isfinite(p) and p > 0:
                    if ref_p is None:
                        ref_p = float(p)
                    valid_days += 1
            p_now = float(prices[t, col]) if np.isfinite(prices[t, col]) else 0.0
            if ref_p is not None and ref_p > 0 and valid_days >= min_hist and p_now > 0:
                scores.append((p_now / ref_p - 1.0, a.key))
        ranked_keys = [k for _s, k in sorted(scores, key=lambda x: (-x[0], x[1]))]

        held = ctx.state.get("momentum_held", frozenset())
        target, entered, dropped = _momentum_target_holding(
            ranked_keys, held, top_n, entry_buf, exit_buf
        )
        ctx.state["momentum_held"] = frozenset(target)
        # 成员变动无论偏离阈值大小都强制调仓 (轮动语义)
        if entered or dropped:
            ctx.state["force_trade_keys"] = set(entered) | set(dropped)

        # 2) 持有集均分风险预算: 先按桶 (持有个数) 分桶预算并执行桶上限, 桶内均分并截断单资产上限
        hold_set = set(target)
        if hold_set:
            by_sleeve: dict[str, list[AssetSpec]] = {}
            for a in risk_specs:
                if a.key in hold_set:
                    by_sleeve.setdefault(a.sleeve, []).append(a)
            inv_vols = {s: float(len(members)) for s, members in by_sleeve.items()}
            sleeve_caps = {s: ctx.cfg.sleeve_caps.get(s, ctx.cfg.max_single_asset_weight) for s in by_sleeve}
            sleeve_budgets = _allocate_capped_inverse_vol(inv_vols, sleeve_caps, risk_budget)
            allocated = _sleeve_weights_to_asset_weights(
                sleeve_budgets,
                by_sleeve,
                single_cap=ctx.cfg.max_single_asset_weight,
                equal_split=True,
            )
            base_w.update(allocated)

        # 3) 中长债底仓: 桶内倒波动率配权 (与 vol_target 防御端同法)
        bond_assets = _active_non_cash(assets, ctx.active_mask, sleeves=("bond",))
        if bond_assets and bond_weight > 0:
            vols = _window_annualized_vols(ctx.returns_window, assets)
            bond_iv = {a.key: 1.0 / max(vols[a.key], ctx.cfg.bond_vol_floor) for a in bond_assets}
            bond_alloc = _allocate_capped_inverse_vol(
                bond_iv, {a.key: ctx.cfg.max_single_asset_weight for a in bond_assets}, bond_weight
            )
            base_w.update(bond_alloc)

        ex_vol = _ex_ante_portfolio_vol(base_w, assets, ctx.returns_window, ctx.active_mask)
        return base_w, ex_vol

    return fn


def _window_annualized_vols(returns_window: np.ndarray, assets: tuple[AssetSpec, ...]) -> dict[str, float]:
    """近窗口各资产年化波动率 (与 L1 同口径: sample std, ddof=1)."""
    clean = np.where(np.isfinite(returns_window), returns_window, 0.0)
    vols = np.std(clean, axis=0, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)
    return {a.key: float(v) for a, v in zip(assets, vols, strict=False)}


def _ex_ante_portfolio_vol(
    base_w: dict[str, float],
    assets: tuple[AssetSpec, ...],
    returns_window: np.ndarray,
    active: np.ndarray,
) -> float:
    """给定权重的组合事前年化波动率 (不缩放, 供报表连续性)."""
    clean = np.where(np.isfinite(returns_window), returns_window, 0.0)
    w_vec = np.array([base_w.get(a.key, 0.0) for a in assets], dtype=np.float64)
    cov = np.atleast_2d(np.cov(clean, rowvar=False, ddof=1)) * TRADING_DAYS_PER_YEAR
    cov = np.where(np.isfinite(cov), cov, 0.0)
    inactive = np.where(~np.asarray(active, dtype=bool))[0]
    if inactive.size:
        cov[inactive, :] = 0.0
        cov[:, inactive] = 0.0
    return math.sqrt(max(float(w_vec @ cov @ w_vec), 0.0))


def _solve_erc_weights(cov: np.ndarray, max_iter: int = 200, tol: float = 1e-10) -> np.ndarray:
    """等风险贡献 (ERC) 权重: Spinu 凸问题 0.5 y'Σy - (1/n)Σln(y) 的坐标轮换精确解.

    返回归一化权重 (各资产风险贡献相等); 协方差必须已剔除无效资产行列.
    """
    n = cov.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.ones(1, dtype=np.float64)
    y = np.full(n, 1.0 / n, dtype=np.float64)
    for _ in range(max_iter):
        y_prev = y.copy()
        for i in range(n):
            a = max(float(cov[i, i]), 1e-16)
            b = float(cov[i] @ y) - a * y[i]
            y[i] = (-b + math.sqrt(b * b + 4.0 * a / n)) / (2.0 * a)
        if float(np.max(np.abs(y - y_prev))) <= tol * max(float(np.max(y)), 1e-12):
            break
    total = float(y.sum())
    if total <= 0 or not math.isfinite(total):
        return np.full(n, 1.0 / n, dtype=np.float64)
    return y / total


def _capped_erc_weights(
    spec_list: list[AssetSpec],
    cov: np.ndarray,  # 仅含 spec_list 对应资产, 已剔除无效行列
    asset_caps: dict[str, float],
    sleeve_caps: dict[str, float],
    budget: float,
) -> dict[str, float]:
    """ERC + 桶上限/单资产上限迭代截断: 触顶桶整体钉在上限, 其余资产在剩余预算内重解 ERC."""
    n = len(spec_list)
    if n == 0 or budget <= 1e-12:
        return {}
    keys = [a.key for a in spec_list]
    sleeve_of = {a.key: a.sleeve for a in spec_list}
    frozen: dict[str, float] = {}
    free_idx = list(range(n))

    for _ in range(n + 1):
        remaining_budget = budget - sum(frozen.values())
        if remaining_budget <= 1e-12 or not free_idx:
            for i in free_idx:
                frozen.setdefault(keys[i], 0.0)
            break
        sub_cov = cov[np.ix_(free_idx, free_idx)]
        w_free = _solve_erc_weights(sub_cov) * remaining_budget
        weights = dict(frozen)
        for pos, i in enumerate(free_idx):
            weights[keys[i]] = float(w_free[pos])

        # 先检查桶上限违例 (桶合计需含已冻结部分) -> 整桶钉顶 (保留桶内相对权重)
        frozen_sleeve_sum: dict[str, float] = {}
        for k, w in frozen.items():
            s = sleeve_of[k]
            frozen_sleeve_sum[s] = frozen_sleeve_sum.get(s, 0.0) + w
        free_sleeve_sum: dict[str, float] = {}
        sleeve_sums = dict(frozen_sleeve_sum)
        for i in free_idx:
            s = sleeve_of[keys[i]]
            free_sleeve_sum[s] = free_sleeve_sum.get(s, 0.0) + weights[keys[i]]
            sleeve_sums[s] = sleeve_sums.get(s, 0.0) + weights[keys[i]]
        violated_sleeves = [
            s
            for s, s_sum in sleeve_sums.items()
            if s_sum > sleeve_caps.get(s, 1.0) + 1e-9
        ]
        if violated_sleeves:
            for s in violated_sleeves:
                cap = sleeve_caps.get(s, 1.0)
                f_sum = frozen_sleeve_sum.get(s, 0.0)
                s_free = free_sleeve_sum.get(s, 0.0)
                if s_free > 1e-12:
                    scale = max(0.0, cap - f_sum) / s_free
                    for i in list(free_idx):
                        if sleeve_of[keys[i]] == s:
                            # 桶内钉顶时单资产上限仍然生效 (桶上限不豁免单资产纪律)
                            frozen[keys[i]] = min(
                                weights[keys[i]] * scale, asset_caps.get(keys[i], 1.0)
                            )
                            free_idx.remove(i)
                elif f_sum > cap + 1e-9:
                    # 已冻结部分自身超限: 等比缩回桶上限
                    for k in list(frozen):
                        if sleeve_of[k] == s:
                            frozen[k] *= cap / f_sum
            continue
        # 再检查单资产上限违例 -> 单资产钉顶
        over_assets = [
            i for i in free_idx if weights[keys[i]] > asset_caps.get(keys[i], 1.0) + 1e-9
        ]
        if over_assets:
            for i in over_assets:
                frozen[keys[i]] = asset_caps.get(keys[i], 1.0)
                free_idx.remove(i)
            continue
        return weights

    return frozen


def _make_risk_parity_fn(params: dict):
    """base=risk_parity: 全部非现金资产等风险贡献 + 桶/单资产上限截断."""
    bond_sleeve_cap = float(params["bond_sleeve_cap"])

    def fn(ctx: WeightContext) -> tuple[dict[str, float], float]:
        assets = ctx.assets
        base_w: dict[str, float] = {a.key: 0.0 for a in assets}
        specs = _active_non_cash(assets, ctx.active_mask)
        if specs:
            key_to_col = _asset_col_map(assets)
            clean = np.where(np.isfinite(ctx.returns_window), ctx.returns_window, 0.0)
            cov = np.atleast_2d(np.cov(clean, rowvar=False, ddof=1)) * TRADING_DAYS_PER_YEAR
            cov = np.where(np.isfinite(cov), cov, 0.0)
            sub = cov[np.ix_([key_to_col[a.key] for a in specs], [key_to_col[a.key] for a in specs])]
            asset_caps = {a.key: ctx.cfg.max_single_asset_weight for a in specs}
            sleeve_caps = {
                s: (bond_sleeve_cap if s == "bond" else ctx.cfg.sleeve_caps.get(s, ctx.cfg.max_single_asset_weight))
                for s in {a.sleeve for a in specs}
            }
            base_w.update(_capped_erc_weights(specs, sub, asset_caps, sleeve_caps, budget=1.0))

        cash_keys = [a.key for a in assets if a.category == "cash"]
        if cash_keys:
            used = sum(v for k, v in base_w.items() if k not in cash_keys)
            base_w[cash_keys[0]] = max(0.0, 1.0 - used)

        ex_vol = _ex_ante_portfolio_vol(base_w, assets, ctx.returns_window, ctx.active_mask)
        return base_w, ex_vol

    return fn


_BASE_STRATEGY_FACTORIES = {
    "vol_target": lambda full: _base_vol_target_weights,
    "static_band": _make_static_band_fn,
    "momentum_rotation": _make_momentum_fn,
    "risk_parity": _make_risk_parity_fn,
}

_BASE_STRATEGY_MIN_WARMUP = {
    # 各 base 策略在 vol_window/ma_slow 之外额外要求的预热交易日
    "vol_target": 0,
    "static_band": 0,
    "momentum_rotation": None,  # 运行期按 min_history_days 解析
    "risk_parity": 0,
}


@dataclass(frozen=True)
class StrategyRuntime:
    """已编译的策略运行时: 生效配置 + base 配权函数 + DCA 参数.

    strategy=None 时 runtime 为 vol_target 直通 (cfg 原样返回, 无 DCA/强制调仓),
    保证不传 strategy 的默认路径逐位复现现行引擎.
    """

    plan: StrategyPlan | None
    cfg: StrategyConfig
    compute_weights: Callable[[WeightContext], tuple[dict[str, float], float]]
    min_warmup: int
    dca_monthly_amount: float | None


def resolve_strategy_runtime(
    strategy: StrategyPlan | None, cfg: StrategyConfig
) -> StrategyRuntime:
    """把策略计划编译为运行时 (cfg 覆盖规则: 显式提供的参数覆盖, 未提供沿用 cfg 现值)."""
    if strategy is None:
        return StrategyRuntime(
            plan=None,
            cfg=cfg,
            compute_weights=_base_vol_target_weights,
            min_warmup=0,
            dca_monthly_amount=None,
        )

    plan = strategy
    if plan.base not in STRATEGY_REGISTRY or STRATEGY_REGISTRY[plan.base].kind != "base":
        raise ValueError(f"策略计划 base {plan.base!r} 不是已注册的 base 策略")

    from dataclasses import replace

    overrides: dict[str, object] = {}
    full = _strategy_full_params(plan.base, plan.base_params)

    if plan.base == "vol_target":
        for p_key, cfg_field in _VOL_TARGET_CFG_FIELDS.items():
            if p_key in plan.base_params:
                overrides[cfg_field] = full[p_key]
        for p_key, sleeve in _VOL_TARGET_SLEEVE_PARAM_TO_KEY.items():
            if p_key in plan.base_params:
                merged_caps = dict(cfg.sleeve_caps)
                merged_caps[sleeve] = full[p_key]
                overrides["sleeve_caps"] = merged_caps
    else:
        if cfg.ramp_trading_days > 0:
            raise ValueError(
                f"ramp 爬坡为 vol_target 专属参数, 策略 {plan.base} 不支持 (请置 ramp_trading_days=0)"
            )
        if plan.base == "static_band":
            overrides["drift_threshold"] = full["band"]
            overrides["rebalance_every_n_days"] = EVAL_FREQ_TRADING_DAYS[full["eval_freq"]]
        elif plan.base == "momentum_rotation":
            overrides["rebalance_every_n_days"] = EVAL_FREQ_TRADING_DAYS[full["eval_freq"]]
        elif plan.base == "risk_parity":
            overrides["vol_window"] = full["cov_window"]

    # overlay 编译: 显式启用的 overlay 覆盖 cfg 开关 (未启用的一律关闭)
    overlays = plan.overlays
    if "trend_overlay" in overlays:
        overrides["enable_trend_filter"] = True
        trend_full = _strategy_full_params("trend_overlay", plan.overlay_params.get("trend_overlay", {}))
        for p_key, cfg_field in _TREND_CFG_FIELDS.items():
            if "trend_overlay" in plan.overlay_params and p_key in plan.overlay_params["trend_overlay"]:
                overrides[cfg_field] = trend_full[p_key]
    else:
        overrides["enable_trend_filter"] = False

    if "circuit_breaker" in overlays:
        overrides["enable_circuit_breaker"] = True
        cb_full = _strategy_full_params("circuit_breaker", plan.overlay_params.get("circuit_breaker", {}))
        for p_key, cfg_field in _CB_CFG_FIELDS.items():
            if "circuit_breaker" in plan.overlay_params and p_key in plan.overlay_params["circuit_breaker"]:
                overrides[cfg_field] = cb_full[p_key]
    else:
        overrides["enable_circuit_breaker"] = False

    dca_amount: float | None = None
    if "dca_cashflow" in overlays:
        dca_full = _strategy_full_params("dca_cashflow", plan.overlay_params.get("dca_cashflow", {}))
        dca_amount = float(dca_full["monthly_amount"])

    eff_cfg = replace(cfg, **overrides) if overrides else cfg
    compute_fn = _BASE_STRATEGY_FACTORIES[plan.base](full)

    min_warmup = _BASE_STRATEGY_MIN_WARMUP[plan.base]
    if min_warmup is None:  # momentum: min_history_days
        min_warmup = int(full["min_history_days"])

    return StrategyRuntime(
        plan=plan,
        cfg=eff_cfg,
        compute_weights=compute_fn,
        min_warmup=min_warmup,
        dca_monthly_amount=dca_amount,
    )


@dataclass(frozen=True)
class CashflowEvent:
    """外部现金流注入记录 (DCA 月度追加)."""

    date: date
    amount: float


@dataclass
class Lot:
    """FIFO 份额批次."""

    shares: float
    confirm_date: date


@dataclass
class PendingOrder:
    """在途场外申赎指令 (信号日下单, T+1/T+2 收盘净值成交)."""

    asset_key: str
    side: Literal["BUY", "SELL"]
    signal_idx: int
    exec_idx: int
    shares: float = 0.0  # SELL 目标份额
    cash_amount: float = 0.0  # BUY 目标金额 (已从现金/短债预留)
    reason: str = ""
    allow_penalty: bool = False
    funded_at_idx: int = -1  # 资金从短债划出的交易日索引 (QDII 买入在 t+1 扣款, t+2 确认)
    funded: bool = False


@dataclass
class TradeEvent:
    """已成交的场外申赎记录."""

    signal_date: date
    exec_date: date
    asset_key: str
    side: Literal["BUY", "SELL"]
    amount: float
    shares: float
    price: float
    penalty_fee: float
    reason: str


@dataclass
class CircuitBreakerEvent:
    """熔断触发 / 恢复日志."""

    date: date
    action: str  # "TRIGGER" | "STEP_UP" | "RECOVERED" | "RETRIGGER"
    nav: float
    drawdown: float
    port_vol_20d: float | None
    cb_mult: float


@dataclass
class WindowMetrics:
    """单区间绩效与风控指标."""

    name: str
    start_date: date
    end_date: date
    trading_days: int
    total_return: float
    cagr: float
    annual_vol: float
    max_drawdown: float
    mdd_peak_date: date
    mdd_trough_date: date
    calmar: float
    sharpe: float
    win_rate_monthly: float | None
    pass_8pct_redline: bool


@dataclass
class BacktestResult:
    """完整回测结果."""

    dates: list[date]
    nav: np.ndarray
    drawdown: np.ndarray
    weights: dict[str, np.ndarray]
    trend_mults: dict[str, np.ndarray]
    cb_active: np.ndarray
    cb_mult: np.ndarray
    ex_ante_vol: np.ndarray
    port_vol_20d: np.ndarray
    trades: list[TradeEvent]
    cb_events: list[CircuitBreakerEvent]
    total_service_fee_rmb: float
    total_penalty_fee_rmb: float
    penalty_redemption_count: int
    locked_sell_blocks: int
    annual_turnover_one_way: float
    annual_fee_drag_pct: float
    avg_weights: dict[str, float]
    full_metrics: WindowMetrics
    window_metrics: list[WindowMetrics]
    total_alpha_drift_rmb: float = 0.0
    # 策略库: 本次回测使用的策略组合 (None = 现行 vol_target 直通)
    strategy: StrategyPlan | None = None
    # DCA 外部现金流 (仅 dca_cashflow overlay 启用时非空)
    external_cashflows: tuple[tuple[date, float], ...] = ()
    # 剥离外部现金流后的时间加权净值序列 (TWR 口径; 无 DCA 时为 None)
    twr_nav: np.ndarray | None = None
    # 资金加权年化内部收益率 (MWR; 无 DCA 时为 None)
    mwr_annual: float | None = None


def build_otc_assets(
    *,
    use_a_share_total_return_etf: bool = False,
    a_share_alpha_drift: float = 0.0,
    alpha_asset_keys: tuple[str, ...] = ("csi300", "csi500", "csi1000"),
    include_star50: bool = False,
    star50_use_index: bool = False,
    a_share_keep_keys: tuple[str, ...] | None = None,
    include_qdii: bool = True,
) -> tuple[AssetSpec, ...]:
    """按 A 股全收益代理、指增超额假设、科创50与 QDII 开关构建逻辑资产清单 (不修改 DEFAULT_ASSETS).

    - use_a_share_total_return_etf=True: 将沪深300/中证500/中证1000 价格指数替换为
      实盘前复权 ETF (510300 / 510500 / 000852->512100), 真实计入股息再投资;
      红利低波 (510880->512890) 已是前复权 ETF, 不重复叠加股息。
    - a_share_alpha_drift: 在指定 A 股标的持有份额上按自然日叠加扣费后净超额假设
      (严格作为建模假设标注, 不影响基准趋势/波动信号)。
    - include_star50=True: 在 A 股桶内加入科创50 (`588000.SH` 上市前不拼接, 或
      `star50_use_index=True` 时使用 `000688.SH` 指数作对照)。
    - a_share_keep_keys: 可选白名单, 仅保留指定的 A 股桶内标的 (如 `("div_lowvol", "star50")` 哑铃变体)。
    - include_qdii=False: 从资产池完整移除跨境 QDII 桶 (`nasdaq100` / `sp500`)。
    """
    from dataclasses import replace

    etf_overrides: dict[str, tuple[ProxySegment, ...]] = {
        "csi300": (ProxySegment("510300.SH", "etf"),),
        "csi500": (ProxySegment("510500.SH", "etf"),),
        "csi1000": (
            ProxySegment("000852.SH", "index"),
            ProxySegment("512100.SH", "etf", start_date=date(2016, 11, 4)),
        ),
    }
    star50_spec = AssetSpec(
        key="star50",
        label="科创50 ETF" if not star50_use_index else "科创50指数",
        sleeve="a_share",
        category="risk",
        segments=(
            (ProxySegment("000688.SH", "index"),)
            if star50_use_index
            else (ProxySegment("588000.SH", "etf"),)
        ),
        settle_delay=1,
        min_hold_calendar_days=7,
        annual_service_fee=0.0030,
    )

    alpha_set = set(alpha_asset_keys)
    keep_a_set = set(a_share_keep_keys) if a_share_keep_keys is not None else None
    out: list[AssetSpec] = []
    inserted_star50 = False
    for spec in DEFAULT_ASSETS:
        if not include_qdii and spec.sleeve == "qdii":
            continue
        if spec.sleeve == "a_share" and keep_a_set is not None and spec.key not in keep_a_set:
            continue
        updated = spec
        if use_a_share_total_return_etf and spec.key in etf_overrides:
            updated = replace(updated, segments=etf_overrides[spec.key])
        if a_share_alpha_drift != 0.0 and spec.key in alpha_set:
            updated = replace(updated, annual_alpha_drift=a_share_alpha_drift)
        out.append(updated)
        # 将科创50紧邻红利低波置于 A 股桶末尾
        if include_star50 and not inserted_star50 and spec.key == "div_lowvol":
            if keep_a_set is None or "star50" in keep_a_set:
                out.append(star50_spec)
            inserted_star50 = True
    if include_star50 and not inserted_star50 and (keep_a_set is None or "star50" in keep_a_set):
        out.insert(0, star50_spec)
    return tuple(out)


# ================================================================
# Stage 1: 数据加载与无缝收益率拼接
# ================================================================


def splice_price_series(
    calendar: list[date],
    segment_frames: list[tuple[ProxySegment, dict[date, float]]],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """按交易日历无缝拼接多个历史代理段.

    原则:
      - 切换日 d_switch 当天仍沿用旧代理收益 (避免跳空与未来函数),
        自 d_switch 之后起切换为新代理的日收益率连乘.
      - 若某交易日当前生效代理无报价 (如 ETF 份额折算停牌日), 价格向前填充用于估值,
        同时标记 tradable=False 禁止当日成交.
    """
    n = len(calendar)
    prices = np.full(n, np.nan, dtype=np.float64)
    tradable = np.zeros(n, dtype=bool)
    active_syms: list[str] = []

    # 按切换日期升序排列 (None 在最前)
    ordered = sorted(
        segment_frames,
        key=lambda item: date.min if item[0].start_date is None else item[0].start_date,
    )

    prev_active_idx = -1
    prev_raw_for_seg: dict[int, float] = {}
    nav_val = 1.0
    initialized = False

    for t, d in enumerate(calendar):
        # 选择当前已生效的最新代理段 (要求该段已到 start_date 且至迟在当日已有首个报价)
        chosen = -1
        for idx, (seg, price_map) in enumerate(ordered):
            if seg.start_date is not None and d < seg.start_date:
                continue
            if idx in prev_raw_for_seg or d in price_map:
                chosen = idx

        if chosen < 0:
            active_syms.append("")
            continue

        seg, price_map = ordered[chosen]
        active_syms.append(seg.symbol)
        raw_today = price_map.get(d)

        if raw_today is not None and raw_today > 0:
            tradable[t] = True
            if not initialized:
                nav_val = 1.0
                initialized = True
            elif chosen == prev_active_idx and chosen in prev_raw_for_seg:
                nav_val *= raw_today / prev_raw_for_seg[chosen]
            elif prev_active_idx >= 0:
                # 刚切换到新代理的第一天: 当天收益用旧代理补齐 (若旧代理当日有价),
                # 否则平滑接续; 同时把新代理当日收盘设为明日基准
                old_map = ordered[prev_active_idx][1]
                old_today = old_map.get(d)
                old_prev = prev_raw_for_seg.get(prev_active_idx)
                if old_today is not None and old_prev is not None and old_prev > 0:
                    nav_val *= old_today / old_prev
            prev_raw_for_seg[chosen] = raw_today
            prev_active_idx = chosen
            prices[t] = nav_val
        else:
            # 当日停牌/缺失: 估值沿用上一净值, 禁止成交
            if initialized:
                prices[t] = nav_val
            # 若仍处于同一段, prev_active_idx 保持不变

        # 顺便更新旧段的最新价以便切换日使用
        for idx, (_s, pmap) in enumerate(ordered):
            val = pmap.get(d)
            if val is not None and val > 0:
                prev_raw_for_seg[idx] = val

    return prices, tradable, active_syms


def load_proxy_panel(
    repo: KlineRepository,
    assets: tuple[AssetSpec, ...] = DEFAULT_ASSETS,
    *,
    fetch_start: date = date(2016, 1, 1),
    fetch_end: date = date(2026, 12, 31),
    calendar_symbol: str = "000300.SH",
    flat_cash_annual_rate: float | None = None,
) -> PricePanel:
    """从 KlineRepository 读取已落盘的指数/ETF 前复权数据并构建对齐的价格面板."""
    cal_df = repo.get_index_daily(calendar_symbol, fetch_start, fetch_end, columns=["symbol", "date", "close"])
    if cal_df.is_empty():
        raise ValueError(f"基准交易日历 {calendar_symbol} 在 [{fetch_start}, {fetch_end}] 无数据")

    calendar = sorted(cal_df["date"].to_list())
    n = len(calendar)
    m = len(assets)
    price_mat = np.full((n, m), np.nan, dtype=np.float64)
    tradable_mat = np.zeros((n, m), dtype=bool)
    source_map: dict[str, list[str]] = {}

    for col_idx, spec in enumerate(assets):
        if spec.category == "cash" and flat_cash_annual_rate is not None:
            # 固定年化复利短债近似 (按实际自然日计息)
            vals = np.ones(n, dtype=np.float64)
            for t in range(1, n):
                dt_days = (calendar[t] - calendar[t - 1]).days
                vals[t] = vals[t - 1] * ((1.0 + flat_cash_annual_rate) ** (dt_days / 365.0))
            price_mat[:, col_idx] = vals
            tradable_mat[:, col_idx] = True
            source_map[spec.key] = [f"FLAT_{flat_cash_annual_rate * 100:.2f}%"] * n
            continue

        seg_frames: list[tuple[ProxySegment, dict[date, float]]] = []
        for seg in spec.segments:
            df = repo.get_daily_asset(
                seg.asset_type,
                seg.symbol,
                fetch_start,
                fetch_end,
                columns=["symbol", "date", "close"],
            )
            if df.is_empty():
                raise ValueError(f"代理资产 {spec.key} 所需标的 {seg.symbol} ({seg.asset_type}) 缺失数据")
            pmap = {
                row_d: float(row_c)
                for row_d, row_c in df.select(["date", "close"]).iter_rows()
                if row_c is not None and float(row_c) > 0
            }
            seg_frames.append((seg, pmap))

        p_col, tr_col, syms = splice_price_series(calendar, seg_frames)
        price_mat[:, col_idx] = p_col
        tradable_mat[:, col_idx] = tr_col
        source_map[spec.key] = syms

    return PricePanel(
        dates=calendar,
        asset_keys=[a.key for a in assets],
        prices=price_mat,
        tradable=tradable_mat,
        source_symbol=source_map,
    )


# ================================================================
# Stage 2: 因果信号计算 (严禁未来函数)
# ================================================================


def _allocate_capped_inverse_vol(
    inv_vols: dict[str, float],
    caps: dict[str, float],
    total_budget: float,
) -> dict[str, float]:
    """按倒波动率比例分配总预算, 严格执行单桶上限截断并把溢余分配给未触顶桶."""
    if not inv_vols or total_budget <= 0:
        return {k: 0.0 for k in inv_vols}

    weights = {k: 0.0 for k in inv_vols}
    remaining_keys = [k for k, v in inv_vols.items() if v > 0 and caps.get(k, 1.0) > 0]
    remaining_budget = total_budget

    while remaining_keys and remaining_budget > 1e-12:
        total_iv = sum(inv_vols[k] for k in remaining_keys)
        if total_iv <= 0:
            break
        capped_this_round: list[str] = []
        for k in remaining_keys:
            proposed = remaining_budget * (inv_vols[k] / total_iv)
            cap_left = caps.get(k, 1.0) - weights[k]
            if proposed >= cap_left - 1e-12:
                weights[k] += cap_left
                remaining_budget -= cap_left
                capped_this_round.append(k)
        if not capped_this_round:
            for k in remaining_keys:
                weights[k] += remaining_budget * (inv_vols[k] / total_iv)
            remaining_budget = 0.0
            break
        remaining_keys = [k for k in remaining_keys if k not in capped_this_round]

    return weights


def _apply_intra_sleeve_floors(
    uw: dict[str, float],
    floors: dict[str, float],
) -> dict[str, float]:
    """在风险桶内强制执行单资产最低占比下限, 其余未锁定资产按原倒波动率比例缩放至和为 1."""
    active_floors = {k: max(0.0, float(floors[k])) for k in uw if k in floors and floors[k] > 0}
    if not active_floors:
        return uw
    if len(uw) == 1:
        return {next(iter(uw)): 1.0}

    out = dict(uw)
    pinned: set[str] = set()
    # 迭代锁定低于下限的资产 (防重新缩放后另一资产跌破自身下限)
    while True:
        newly_pinned = [k for k, fl in active_floors.items() if k not in pinned and out[k] < fl - 1e-12]
        if not newly_pinned:
            break
        pinned.update(newly_pinned)
        pinned_sum = sum(active_floors[k] for k in pinned)
        if pinned_sum >= 1.0 - 1e-12:
            # 极端情况: 下限之和 >= 1, 按下限归一化
            return {k: (active_floors[k] / pinned_sum if k in pinned else 0.0) for k in uw}
        free_keys = [k for k in uw if k not in pinned]
        free_orig = sum(uw[k] for k in free_keys)
        rem = 1.0 - pinned_sum
        for k in pinned:
            out[k] = active_floors[k]
        if free_orig > 1e-12:
            for k in free_keys:
                out[k] = rem * (uw[k] / free_orig)
        elif free_keys:
            for k in free_keys:
                out[k] = rem / len(free_keys)
    return out


def compute_layer1_target_weights(
    returns_window: np.ndarray,
    assets: tuple[AssetSpec, ...],
    cfg: StrategyConfig,
    *,
    active_mask: np.ndarray | None = None,
) -> tuple[dict[str, float], float]:
    """第一层: 事前 60 日波动率倒数配比 + 桶/单资产上限 + 组合目标波动率缩放.

    仅接收过去 vol_window 个交易日的收益率矩阵 (shape: W x M), 严格因果.
    当提供 active_mask 时, 尚未上市或预热不足 vol_window 日的资产权重恒为 0 且不污染协方差矩阵.
    返回 (各资产基础目标权重 dict, 缩放前组合事前年化波动率).
    """
    key_to_idx = {a.key: i for i, a in enumerate(assets)}
    m = len(assets)
    active = np.ones(m, dtype=bool) if active_mask is None else np.asarray(active_mask, dtype=bool)

    clean_rets = np.where(np.isfinite(returns_window), returns_window, 0.0)

    # 各资产 60 日年化波动率 (sample std, ddof=1)
    vols = np.std(clean_rets, axis=0, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)
    vols = np.where(np.isfinite(vols) & (vols > 0), vols, 0.20)

    # 1) 风险资产按 sleeve 分组 (仅纳入已上市且满 60 日预热的活跃资产), 桶内倒波动率分配
    risk_sleeves: dict[str, list[AssetSpec]] = {}
    for a in assets:
        if a.category == "risk" and active[key_to_idx[a.key]]:
            risk_sleeves.setdefault(a.sleeve, []).append(a)

    intra_weights: dict[str, dict[str, float]] = {}
    sleeve_inv_vols: dict[str, float] = {}
    for sleeve, members in risk_sleeves.items():
        iv = {a.key: 1.0 / max(float(vols[key_to_idx[a.key]]), cfg.vol_floor) for a in members}
        s_iv = sum(iv.values())
        uw = {k: v / s_iv for k, v in iv.items()}
        if cfg.intra_sleeve_min_shares:
            uw = _apply_intra_sleeve_floors(uw, cfg.intra_sleeve_min_shares)
        intra_weights[sleeve] = uw

        # 用桶内加权日收益率计算该风险桶的真实 60 日波动率 (自然包含桶内相关性)
        sleeve_ret = np.zeros(clean_rets.shape[0], dtype=np.float64)
        for k, w in uw.items():
            sleeve_ret += w * clean_rets[:, key_to_idx[k]]
        s_vol = float(np.std(sleeve_ret, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
        sleeve_inv_vols[sleeve] = 1.0 / max(s_vol if math.isfinite(s_vol) else 0.20, cfg.vol_floor)

    # 2) 跨风险桶按倒波动率分配总风险预算, 执行桶上限 (A股<=25%, QDII<=25%, 黄金<=20%)
    sleeve_caps = {s: cfg.sleeve_caps.get(s, cfg.max_single_asset_weight) for s in risk_sleeves}
    sleeve_budgets = _allocate_capped_inverse_vol(sleeve_inv_vols, sleeve_caps, cfg.total_risk_cap)

    base_weights: dict[str, float] = {a.key: 0.0 for a in assets}
    for sleeve, members in risk_sleeves.items():
        budget = sleeve_budgets.get(sleeve, 0.0)
        uw = intra_weights[sleeve]
        # 桶内再次截断单资产 <= max_single_asset_weight
        member_caps = {a.key: cfg.max_single_asset_weight for a in members}
        allocated = _allocate_capped_inverse_vol(uw, member_caps, budget)
        for k, w in allocated.items():
            base_weights[k] = w

    # 3) 中长利率债压舱石: 桶内按倒波动率加权 (防止 30Y 国债高波绑架防御端)
    bond_assets = [a for a in assets if a.category == "bond" and active[key_to_idx[a.key]]]
    if bond_assets and cfg.bond_base_weight > 0:
        bond_iv = {
            a.key: 1.0 / max(float(vols[key_to_idx[a.key]]), cfg.bond_vol_floor)
            for a in bond_assets
        }
        bond_caps = {a.key: cfg.max_single_asset_weight for a in bond_assets}
        bond_alloc = _allocate_capped_inverse_vol(bond_iv, bond_caps, cfg.bond_base_weight)
        for k, w in bond_alloc.items():
            base_weights[k] = w

    # 4) 组合事前年化波动率估算 & 目标波动率锁波 (6%-8%, 锚定 target_vol)
    w_vec = np.array([base_weights[a.key] for a in assets], dtype=np.float64)
    # 现金/短债不计入事前风险缩放前权重, 先算风险+中长债组合的事前波动率
    cov = np.atleast_2d(np.cov(clean_rets, rowvar=False, ddof=1)) * TRADING_DAYS_PER_YEAR
    cov = np.where(np.isfinite(cov), cov, 0.0)
    if not np.all(active):
        inactive_idx = np.where(~active)[0]
        cov[inactive_idx, :] = 0.0
        cov[:, inactive_idx] = 0.0
    var_pre = float(w_vec @ cov @ w_vec)
    ex_ante_vol = math.sqrt(max(var_pre, 0.0))

    if cfg.enable_vol_target and ex_ante_vol > cfg.target_vol and ex_ante_vol > 1e-8:
        # 仅缩放风险资产, 保留中长债防御底仓; 用二次方程精确求解缩放系数 alpha in [0, 1]
        w_risk = np.array(
            [base_weights[a.key] if a.category == "risk" else 0.0 for a in assets],
            dtype=np.float64,
        )
        w_bond = np.array(
            [base_weights[a.key] if a.category == "bond" else 0.0 for a in assets],
            dtype=np.float64,
        )
        a_coef = float(w_risk @ cov @ w_risk)
        b_coef = 2.0 * float(w_risk @ cov @ w_bond)
        c_coef = float(w_bond @ cov @ w_bond) - cfg.target_vol ** 2
        if a_coef > 1e-12:
            disc = b_coef ** 2 - 4.0 * a_coef * c_coef
            if disc <= 0:
                alpha = 0.0
            else:
                alpha = (-b_coef + math.sqrt(disc)) / (2.0 * a_coef)
                alpha = max(0.0, min(1.0, alpha))
        else:
            alpha = min(1.0, cfg.target_vol / ex_ante_vol)
        for a in assets:
            if a.category == "risk":
                base_weights[a.key] *= alpha

    # 短债/现金承接余量
    cash_keys = [a.key for a in assets if a.category == "cash"]
    if cash_keys:
        used = sum(v for k, v in base_weights.items() if k not in cash_keys)
        base_weights[cash_keys[0]] = max(0.0, 1.0 - used)

    return base_weights, ex_ante_vol


def compute_trend_multipliers(
    panel: PricePanel,
    assets: tuple[AssetSpec, ...],
    cfg: StrategyConfig,
) -> np.ndarray:
    """第二层: 预计算每日因果趋势滤网系数矩阵 (T x M).

    - 境内风险资产: 现价 > MA60 且 > MA120 -> 1.0; 仅站稳一条 -> 0.5; 双线下方 -> 0.0
    - QDII 风险资产: 以 MA120 为主开关 + +/-2% 滞回缓冲带 (>1.02*MA120 -> 1.0, <0.98*MA120 -> 0.0)
    - 非风险资产 (债基/短债): 恒定 1.0
    """
    n, m = panel.prices.shape
    mults = np.ones((n, m), dtype=np.float64)
    if not cfg.enable_trend_filter:
        return mults

    for col_idx, spec in enumerate(assets):
        if spec.category != "risk":
            continue
        p = panel.prices[:, col_idx]
        # 严格因果滚动均值 (t 日仅含 [t-win+1 .. t], 且窗口内必须全部有效非 NaN)
        valid_f = np.isfinite(p) & (p > 0)
        csum = np.concatenate([[0.0], np.cumsum(np.where(valid_f, p, 0.0))])
        ccnt = np.concatenate([[0], np.cumsum(valid_f.astype(np.int64))])
        ma_fast = np.full(n, np.nan, dtype=np.float64)
        ma_slow = np.full(n, np.nan, dtype=np.float64)
        if n >= cfg.ma_fast:
            cnt_f = ccnt[cfg.ma_fast :] - ccnt[: n - cfg.ma_fast + 1]
            ma_fast[cfg.ma_fast - 1 :] = np.where(
                cnt_f == cfg.ma_fast,
                (csum[cfg.ma_fast :] - csum[: n - cfg.ma_fast + 1]) / cfg.ma_fast,
                np.nan,
            )
        if n >= cfg.ma_slow:
            cnt_s = ccnt[cfg.ma_slow :] - ccnt[: n - cfg.ma_slow + 1]
            ma_slow[cfg.ma_slow - 1 :] = np.where(
                cnt_s == cfg.ma_slow,
                (csum[cfg.ma_slow :] - csum[: n - cfg.ma_slow + 1]) / cfg.ma_slow,
                np.nan,
            )

        if spec.is_qdii:
            state = 1.0
            initialized = False
            for t in range(n):
                if np.isnan(ma_slow[t]) or np.isnan(p[t]):
                    mults[t, col_idx] = 0.0
                    continue
                if not initialized:
                    state = 1.0 if p[t] > ma_slow[t] else 0.0
                    initialized = True
                else:
                    if p[t] > ma_slow[t] * (1.0 + cfg.qdii_ma_buffer):
                        state = 1.0
                    elif p[t] < ma_slow[t] * (1.0 - cfg.qdii_ma_buffer):
                        state = 0.0
                mults[t, col_idx] = state
        else:
            for t in range(n):
                if np.isnan(ma_fast[t]) or np.isnan(ma_slow[t]) or np.isnan(p[t]):
                    mults[t, col_idx] = 0.0
                    continue
                above_f = p[t] > ma_fast[t]
                above_s = p[t] > ma_slow[t]
                if above_f and above_s:
                    mults[t, col_idx] = 1.0
                elif above_f or above_s:
                    mults[t, col_idx] = 0.5
                else:
                    mults[t, col_idx] = 0.0

    return mults


# ================================================================
# Stage 3: 场外真实摩擦成交模拟 + 回撤熔断状态机
# ================================================================


def _total_shares(lots: list[Lot]) -> float:
    return sum(lot.shares for lot in lots)


def _unlocked_shares(lots: list[Lot], exec_date: date, min_hold_days: int) -> float:
    if min_hold_days <= 0:
        return _total_shares(lots)
    return sum(
        lot.shares for lot in lots if (exec_date - lot.confirm_date).days >= min_hold_days
    )


def _sell_fifo(
    lots: list[Lot],
    shares_to_sell: float,
    exec_date: date,
    min_hold_days: int,
    *,
    allow_penalty: bool,
    penalty_rate: float,
) -> tuple[float, float, float]:
    """按 FIFO 扣减批次份额. 返回 (实际卖出份额, 惩罚赎回费率加权份额, 因锁定期被拦截份额)."""
    if shares_to_sell <= 1e-12 or not lots:
        return 0.0, 0.0, 0.0

    sold = 0.0
    penalty_shares = 0.0
    locked_avail = 0.0
    remaining = shares_to_sell
    new_lots: list[Lot] = []

    for lot in lots:
        if remaining <= 1e-12:
            new_lots.append(lot)
            continue
        held_days = (exec_date - lot.confirm_date).days
        is_locked = min_hold_days > 0 and held_days < min_hold_days
        if is_locked and not allow_penalty:
            locked_avail += lot.shares
            new_lots.append(lot)
            continue
        take = min(lot.shares, remaining)
        sold += take
        if is_locked:
            penalty_shares += take * penalty_rate
        remaining -= take
        left = lot.shares - take
        if left > 1e-12:
            new_lots.append(Lot(shares=left, confirm_date=lot.confirm_date))

    lots[:] = new_lots
    blocked_by_lock = min(max(0.0, remaining), locked_avail)
    return sold, penalty_shares, blocked_by_lock


def compute_window_metrics(
    name: str,
    dates: list[date],
    nav: np.ndarray,
    start: date,
    end: date,
    rf_annual: float = 0.02,
) -> WindowMetrics:
    """计算指定时间窗口的年化收益、最大回撤、Calmar 与红线通过状态."""
    indices = [i for i, d in enumerate(dates) if start <= d <= end]
    if len(indices) < 2:
        raise ValueError(f"窗口 {name} [{start}, {end}] 有效交易日不足 2 天")

    i0, i1 = indices[0], indices[-1]
    sub_dates = dates[i0 : i1 + 1]
    sub_nav = nav[i0 : i1 + 1]

    # 若窗口起点在全周期中间, 收益从窗口前一日收盘 (若有) 或窗口首日计起
    base_nav = nav[i0 - 1] if i0 > 0 else sub_nav[0]
    curve = np.concatenate([[base_nav], sub_nav]) if i0 > 0 else sub_nav
    curve_dates = [dates[i0 - 1], *sub_dates] if i0 > 0 else sub_dates

    total_ret = float(curve[-1] / curve[0] - 1.0)
    cal_days = max((sub_dates[-1] - sub_dates[0]).days, 1)
    years = cal_days / 365.25
    cagr = (curve[-1] / curve[0]) ** (1.0 / years) - 1.0 if years > 0 and curve[-1] > 0 else 0.0

    daily_rets = np.diff(curve) / curve[:-1]
    ann_vol = float(np.std(daily_rets, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)) if len(daily_rets) > 1 else 0.0

    running_max = np.maximum.accumulate(curve)
    dds = curve / running_max - 1.0
    trough_pos = int(np.argmin(dds))
    mdd = float(dds[trough_pos])
    peak_pos = int(np.argmax(curve[: trough_pos + 1]))

    calmar = cagr / abs(mdd) if abs(mdd) > 1e-9 else float("inf")
    sharpe = (cagr - rf_annual) / ann_vol if ann_vol > 1e-9 else 0.0

    # 月度胜率 (跨度 >= 60 交易日时统计)
    win_rate_monthly: float | None = None
    if len(sub_dates) >= 60:
        ym_last: dict[tuple[int, int], float] = {}
        for d, v in zip(curve_dates, curve, strict=True):
            ym_last[(d.year, d.month)] = float(v)
        m_vals = [ym_last[k] for k in sorted(ym_last)]
        if len(m_vals) >= 3:
            m_rets = [m_vals[i] / m_vals[i - 1] - 1.0 for i in range(1, len(m_vals))]
            win_rate_monthly = sum(1 for r in m_rets if r > 0) / len(m_rets)

    return WindowMetrics(
        name=name,
        start_date=sub_dates[0],
        end_date=sub_dates[-1],
        trading_days=len(sub_dates),
        total_return=total_ret,
        cagr=cagr,
        annual_vol=ann_vol,
        max_drawdown=mdd,
        mdd_peak_date=curve_dates[peak_pos],
        mdd_trough_date=curve_dates[trough_pos],
        calmar=calmar,
        sharpe=sharpe,
        win_rate_monthly=win_rate_monthly,
        pass_8pct_redline=mdd >= -0.08,
    )


DEFAULT_STRESS_WINDOWS: tuple[tuple[str, date, date], ...] = (
    ("2018 A股单边熊市", date(2018, 1, 1), date(2018, 12, 31)),
    ("2020-02~04 全球流动性冲击", date(2020, 2, 1), date(2020, 4, 30)),
    ("2022 全球股债双杀", date(2022, 1, 1), date(2022, 12, 31)),
    ("2024-01~02 小微盘踩踏", date(2024, 1, 1), date(2024, 2, 29)),
)


def _solve_mwr_annual(
    dates: list[date],
    nav: np.ndarray,
    initial_capital: float,
    flows: list[CashflowEvent],
) -> float:
    """资金加权年化内部收益率 (MWR): ACT/365 日折现, 二分求解现金流 NPV=0.

    现金流约定: 期初 -initial_capital, 各 DCA 注入日 -amount, 期末 +期末市值.
    早期为负 / 期末为正的标准符号结构下 NPV 随折现率单调递减, 二分必收敛.
    """
    t0 = dates[0]
    day_off = [(t0 - t0).days]
    amounts = [-float(initial_capital)]
    for f in flows:
        day_off.append((f.date - t0).days)
        amounts.append(-float(f.amount))
    day_off.append((dates[-1] - t0).days)
    amounts.append(float(nav[-1]))

    def npv(rate: float) -> float:
        return sum(amt / (1.0 + rate) ** (days / 365.0) for days, amt in zip(day_off, amounts, strict=True))

    lo, hi = -0.95, 10.0
    f_lo = npv(lo)
    f_hi = npv(hi)
    if f_lo * f_hi > 0:
        return 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f_mid = npv(mid)
        if abs(f_mid) < 1e-10:
            return mid
        if (f_mid > 0) == (f_lo > 0):
            lo, f_lo = mid, f_mid
        else:
            hi, f_hi = mid, f_mid
    return 0.5 * (lo + hi)


def run_backtest(
    panel: PricePanel,
    assets: tuple[AssetSpec, ...] = DEFAULT_ASSETS,
    cfg: StrategyConfig | None = None,
    *,
    backtest_start: date = date(2017, 1, 1),
    backtest_end: date | None = None,
    stress_windows: tuple[tuple[str, date, date], ...] = DEFAULT_STRESS_WINDOWS,
    strategy: StrategyPlan | None = None,
) -> BacktestResult:
    """运行全周期含真实场外摩擦的三层风控回测.

    strategy=None (默认) 时逐位复现现行 vol_target 引擎; 传入策略组合时
    base 配权函数与 overlay 参数经注册表编译, 但摩擦引擎 (T+1/T+2 确认、
    锁定期拦截、C 类服务费日计提、偏离阈值调仓) 与默认路径完全一致.
    """
    cfg = cfg or StrategyConfig()
    runtime = resolve_strategy_runtime(strategy, cfg)
    cfg = runtime.cfg
    key_to_idx = {a.key: i for i, a in enumerate(assets)}
    spec_by_key = {a.key: a for a in assets}
    cash_key = next(a.key for a in assets if a.category == "cash")

    dates = panel.dates
    prices = panel.prices
    tradable = panel.tradable
    n_total, _m = prices.shape

    # 定位回测起止索引 (要求起点之前已有足够预热窗口)
    start_idx = next((i for i, d in enumerate(dates) if d >= backtest_start), None)
    if start_idx is None:
        raise ValueError(f"价格面板中找不到 >= {backtest_start} 的交易日")
    min_warmup = max(cfg.vol_window + 1, cfg.ma_slow, runtime.min_warmup)
    if start_idx < min_warmup:
        raise ValueError(
            f"预热交易日不足: start_idx={start_idx} < 所需 {min_warmup} (请从更早日期拉取数据)"
        )
    end_idx = (
        max(i for i, d in enumerate(dates) if d <= backtest_end)
        if backtest_end is not None
        else n_total - 1
    )

    # 预计算所有资产日收益率矩阵 (仅用于提取 [t-vol_window+1 .. t] 的历史窗口)
    daily_rets_all = np.zeros_like(prices)
    valid_pair = np.isfinite(prices[1:]) & np.isfinite(prices[:-1]) & (prices[:-1] > 0.0)
    daily_rets_all[1:] = np.where(valid_pair, np.divide(prices[1:], prices[:-1], out=np.ones_like(prices[1:]), where=valid_pair) - 1.0, 0.0)

    # 预计算严格因果的趋势系数矩阵
    trend_matrix = compute_trend_multipliers(panel, assets, cfg)

    # ---- 组合运行时状态 ----
    lots: dict[str, list[Lot]] = {a.key: [] for a in assets}
    # 起始资金全部停泊在短债/货币中转池, 首日盘后按信号下单 (次日 T+1/T+2 建仓)
    init_cash_price = float(prices[start_idx, key_to_idx[cash_key]])
    lots[cash_key].append(Lot(shares=cfg.initial_capital / init_cash_price, confirm_date=dates[start_idx]))
    free_cash = 0.0
    pending_orders: list[PendingOrder] = []

    # 记录每只资产上次下单时的趋势档位 (用于判断"档位变化") & 历史上是否已进入活跃池 (用于中途新上市资产首次建仓)
    last_tier: dict[str, float] = {a.key: -1.0 for a in assets if a.category == "risk"}
    ever_active: set[str] = set()

    # 第三层熔断状态
    cb_active = False
    cb_stage = 0  # 0 = 减半, 1..len(cb_recover_steps) = 分批恢复
    cb_mult = 1.0
    last_cb_change_idx = -999
    true_peak_nav = cfg.initial_capital
    cb_ref_peak = cfg.initial_capital
    cb_trough_nav = cfg.initial_capital
    cb_recovery_peak = cfg.initial_capital

    # 输出数组
    n_bt = end_idx - start_idx + 1
    out_dates = dates[start_idx : end_idx + 1]
    out_nav = np.zeros(n_bt, dtype=np.float64)
    out_dd = np.zeros(n_bt, dtype=np.float64)
    out_weights = {a.key: np.zeros(n_bt, dtype=np.float64) for a in assets}
    out_trends = {a.key: np.zeros(n_bt, dtype=np.float64) for a in assets}
    out_cb_active = np.zeros(n_bt, dtype=bool)
    out_cb_mult = np.ones(n_bt, dtype=np.float64)
    out_ex_ante_vol = np.full(n_bt, np.nan, dtype=np.float64)
    out_port_vol_20d = np.full(n_bt, np.nan, dtype=np.float64)

    trades: list[TradeEvent] = []
    cb_events: list[CircuitBreakerEvent] = []
    total_service_fee_rmb = 0.0
    total_penalty_fee_rmb = 0.0
    total_alpha_drift_rmb = 0.0
    penalty_redemption_count = 0
    locked_sell_blocks = 0
    total_turnover_buy = 0.0
    total_turnover_sell = 0.0
    port_daily_rets: list[float] = []

    # 策略库运行期状态: base 策略跨评估日持久状态 + DCA 外部现金流
    strategy_state: dict = {}
    external_flows: list[CashflowEvent] = []
    flow_today = np.zeros(n_bt, dtype=np.float64)  # 当日外部注入金额 (TWR 剥离用)
    dca_amount = runtime.dca_monthly_amount
    # 剥离外部现金流后的业绩净值 (无 DCA 时与市值净值恒等, 保持现行口径)
    perf_nav_prev: float | None = None

    def _holding_value(asset_key: str, t_idx: int) -> float:
        sh = _total_shares(lots[asset_key])
        if sh <= 1e-12:
            return 0.0
        return sh * float(prices[t_idx, key_to_idx[asset_key]])

    def _portfolio_nav(t_idx: int) -> float:
        reserved = sum(o.cash_amount for o in pending_orders if o.side == "BUY" and o.funded)
        holdings = sum(_holding_value(a.key, t_idx) for a in assets)
        return free_cash + reserved + holdings

    def _fund_from_short_bond(amount: float, t_idx: int) -> float:
        """从自由现金或短债中转池划出资金 (按当日收盘净值)."""
        nonlocal free_cash
        if amount <= 1e-8:
            return 0.0
        taken = min(free_cash, amount)
        free_cash -= taken
        need = amount - taken
        if need <= 1e-8:
            return taken
        sb_price = float(prices[t_idx, key_to_idx[cash_key]])
        if sb_price <= 0 or not tradable[t_idx, key_to_idx[cash_key]]:
            return taken
        sb_shares_avail = _total_shares(lots[cash_key])
        req_shares = min(need / sb_price, sb_shares_avail)
        if req_shares <= 1e-12:
            return taken
        sold, _, _ = _sell_fifo(
            lots[cash_key], req_shares, dates[t_idx], 0, allow_penalty=True, penalty_rate=0.0
        )
        taken += sold * sb_price
        return taken

    for step, t in enumerate(range(start_idx, end_idx + 1)):
        today = dates[t]

        # ---- 0. DCA 月度现金流追加 (每月首个交易日注入自由现金, 当日扫入短债池) ----
        if dca_amount is not None and step > 0 and dates[t].month != dates[t - 1].month:
            free_cash += dca_amount
            external_flows.append(CashflowEvent(date=today, amount=dca_amount))
            flow_today[step] = dca_amount

        # ---- 1. 按自然日计提 C 类销售服务费 & (可选)超额漂移假设 ----
        if step > 0:
            cal_days = (today - dates[t - 1]).days
            if cal_days > 0:
                for a in assets:
                    if not lots[a.key]:
                        continue
                    p_now = float(prices[t, key_to_idx[a.key]])
                    if a.annual_service_fee > 0:
                        fee_frac = a.annual_service_fee * (cal_days / 365.0)
                        for lot in lots[a.key]:
                            fee_shares = lot.shares * fee_frac
                            lot.shares -= fee_shares
                            total_service_fee_rmb += fee_shares * p_now
                    if a.annual_alpha_drift != 0.0:
                        alpha_frac = (1.0 + a.annual_alpha_drift) ** (cal_days / 365.0) - 1.0
                        for lot in lots[a.key]:
                            alpha_shares = lot.shares * alpha_frac
                            lot.shares += alpha_shares
                            total_alpha_drift_rmb += alpha_shares * p_now

        # ---- 2. 执行到期挂单 (先卖后买, 模拟同日超级转换 + QDII T+2 延迟) ----
        # 2a) 先执行到期 SELL
        still_pending: list[PendingOrder] = []
        for order in pending_orders:
            if order.side != "SELL":
                still_pending.append(order)
                continue
            c_idx = key_to_idx[order.asset_key]
            if t < order.exec_idx or not tradable[t, c_idx]:
                still_pending.append(order)
                continue
            spec = spec_by_key[order.asset_key]
            exec_price = float(prices[t, c_idx])
            sold_sh, pen_sh, blocked_sh = _sell_fifo(
                lots[order.asset_key],
                order.shares,
                today,
                spec.min_hold_calendar_days,
                allow_penalty=order.allow_penalty,
                penalty_rate=cfg.penalty_redemption_fee,
            )
            if blocked_sh > 1e-8:
                locked_sell_blocks += 1
            if sold_sh > 1e-12:
                gross = sold_sh * exec_price
                pen_rmb = pen_sh * exec_price
                if pen_rmb > 1e-8:
                    total_penalty_fee_rmb += pen_rmb
                    penalty_redemption_count += 1
                free_cash += gross - pen_rmb
                total_turnover_sell += gross
                trades.append(
                    TradeEvent(
                        signal_date=dates[order.signal_idx],
                        exec_date=today,
                        asset_key=order.asset_key,
                        side="SELL",
                        amount=gross,
                        shares=sold_sh,
                        price=exec_price,
                        penalty_fee=pen_rmb,
                        reason=order.reason,
                    )
                )

        # 2b) 为今日需要划款的 BUY 挂单从短债池预留资金 (QDII 在 t+1 扣款, 经历 1 天在途后于 t+2 成交)
        for order in still_pending:
            if order.side == "BUY" and not order.funded and t >= order.funded_at_idx:
                got = _fund_from_short_bond(order.cash_amount, t)
                order.cash_amount = got
                order.funded = True

        # 2c) 执行今日到期的 BUY 挂单
        next_pending: list[PendingOrder] = []
        for order in still_pending:
            if order.side != "BUY":
                next_pending.append(order)
                continue
            c_idx = key_to_idx[order.asset_key]
            if t < order.exec_idx or not tradable[t, c_idx]:
                next_pending.append(order)
                continue
            if not order.funded:
                got = _fund_from_short_bond(order.cash_amount, t)
                order.cash_amount = got
                order.funded = True
            exec_price = float(prices[t, c_idx])
            if order.cash_amount > 1e-8 and exec_price > 0:
                buy_sh = order.cash_amount / exec_price
                lots[order.asset_key].append(Lot(shares=buy_sh, confirm_date=today))
                total_turnover_buy += order.cash_amount
                trades.append(
                    TradeEvent(
                        signal_date=dates[order.signal_idx],
                        exec_date=today,
                        asset_key=order.asset_key,
                        side="BUY",
                        amount=order.cash_amount,
                        shares=buy_sh,
                        price=exec_price,
                        penalty_fee=0.0,
                        reason=order.reason,
                    )
                )
        pending_orders = next_pending

        # 2d) 将剩余自由现金扫入短债/货币中转池
        sb_idx = key_to_idx[cash_key]
        if free_cash > 1e-8 and tradable[t, sb_idx]:
            sb_price = float(prices[t, sb_idx])
            lots[cash_key].append(Lot(shares=free_cash / sb_price, confirm_date=today))
            free_cash = 0.0

        # ---- 3. 收盘市值与回撤统计 ----
        nav_now = _portfolio_nav(t)
        flow_amt = float(flow_today[step])
        if step > 0 and out_nav[step - 1] > 0:
            # 剔除当日外部注入后的业绩日收益 (无 DCA 时 flow=0, 与原口径逐位一致)
            port_daily_rets.append((nav_now - flow_amt) / out_nav[step - 1] - 1.0)
        # 业绩净值: 无 DCA 时恒等于市值净值 (逐位复现); 有 DCA 时为 TWR 指数
        if dca_amount is None:
            perf_nav_now = nav_now
        elif step > 0 and out_nav[step - 1] > 0:
            perf_nav_now = perf_nav_prev * (nav_now - flow_amt) / out_nav[step - 1]
        else:
            perf_nav_now = nav_now
        perf_nav_prev = perf_nav_now
        true_peak_nav = max(true_peak_nav, perf_nav_now)
        cb_ref_peak = max(cb_ref_peak, perf_nav_now)

        true_dd = perf_nav_now / true_peak_nav - 1.0
        cb_dd = perf_nav_now / cb_ref_peak - 1.0

        port_vol_20d: float | None = None
        if len(port_daily_rets) >= cfg.cb_recover_vol_window:
            window_r = np.array(port_daily_rets[-cfg.cb_recover_vol_window :], dtype=np.float64)
            port_vol_20d = float(np.std(window_r, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))

        out_nav[step] = nav_now
        out_dd[step] = true_dd
        for a in assets:
            val = _holding_value(a.key, t)
            out_weights[a.key][step] = val / nav_now if nav_now > 0 else 0.0
            out_trends[a.key][step] = float(trend_matrix[t, key_to_idx[a.key]])
        out_cb_active[step] = cb_active
        out_cb_mult[step] = cb_mult
        if port_vol_20d is not None:
            out_port_vol_20d[step] = port_vol_20d

        # 最后一天不发盘后新单 (次日已超出回测区间)
        if t >= end_idx:
            break

        # ---- 4. 盘后信号评估 (仅用 <= t 数据, 次日/T+2 成交) ----
        is_weekly_review = (step == 0) or (step % cfg.rebalance_every_n_days == 0)

        # 4a) 检查第三层 -6% 总回撤熔断 (每日检查)
        cb_changed_today = False
        cb_just_triggered = False
        if cfg.enable_circuit_breaker:
            if cb_active:
                cb_trough_nav = min(cb_trough_nav, perf_nav_now)
                if cb_stage > 0:
                    cb_recovery_peak = max(cb_recovery_peak, perf_nav_now)

            if not cb_active and cb_dd <= cfg.cb_drawdown_trigger:
                cb_active = True
                cb_stage = 0
                cb_mult = cfg.cb_cut_multiplier
                cb_trough_nav = perf_nav_now
                cb_recovery_peak = perf_nav_now
                last_cb_change_idx = t
                cb_changed_today = True
                cb_just_triggered = True
                cb_events.append(
                    CircuitBreakerEvent(
                        date=today,
                        action="TRIGGER",
                        nav=nav_now,
                        drawdown=true_dd,
                        port_vol_20d=port_vol_20d,
                        cb_mult=cb_mult,
                    )
                )
            elif (
                cb_active
                and cb_stage > 0
                and (
                    (perf_nav_now / cb_recovery_peak - 1.0 <= cfg.cb_drawdown_trigger)
                    or (perf_nav_now < cb_trough_nav * 0.995)
                )
            ):
                # 恢复途中遭遇新一轮 -6% 回撤或击穿前低 -> 重回减半档
                cb_stage = 0
                cb_mult = cfg.cb_cut_multiplier
                cb_trough_nav = min(cb_trough_nav, perf_nav_now)
                cb_recovery_peak = perf_nav_now
                last_cb_change_idx = t
                cb_changed_today = True
                cb_just_triggered = True
                cb_events.append(
                    CircuitBreakerEvent(
                        date=today,
                        action="RETRIGGER",
                        nav=nav_now,
                        drawdown=true_dd,
                        port_vol_20d=port_vol_20d,
                        cb_mult=cb_mult,
                    )
                )
            elif cb_active and is_weekly_review and (t - last_cb_change_idx) >= cfg.cb_step_cooldown_days:
                # 恢复双条件: (1) 近20日组合波动率回落至目标上限内; (2) 至少一只风险资产站回双均线
                vol_ok = port_vol_20d is not None and port_vol_20d <= cfg.cb_recover_vol_max
                trend_ok = any(
                    trend_matrix[t, key_to_idx[a.key]] >= 1.0
                    for a in assets
                    if a.category == "risk"
                )
                if vol_ok and trend_ok and cb_stage < len(cfg.cb_recover_steps):
                    if cb_stage == 0:
                        cb_recovery_peak = perf_nav_now
                    cb_mult = cfg.cb_recover_steps[cb_stage]
                    cb_stage += 1
                    last_cb_change_idx = t
                    cb_changed_today = True
                    if cb_stage >= len(cfg.cb_recover_steps) and cb_mult >= 1.0 - 1e-9:
                        cb_active = False
                        cb_mult = 1.0
                        cb_ref_peak = nav_now
                        action = "RECOVERED"
                    else:
                        action = "STEP_UP"
                    cb_events.append(
                        CircuitBreakerEvent(
                            date=today,
                            action=action,
                            nav=nav_now,
                            drawdown=true_dd,
                            port_vol_20d=port_vol_20d,
                            cb_mult=cb_mult,
                        )
                    )

        # 更新今日盘后记录的熔断状态 (反映盘后触发后的目标状态)
        out_cb_active[step] = cb_active
        out_cb_mult[step] = cb_mult

        is_ramp_milestone = (
            cfg.ramp_trading_days > 0
            and 0 < step <= cfg.ramp_trading_days
            and (
                step == cfg.ramp_trading_days
                or (cfg.ramp_milestone_days > 0 and step % cfg.ramp_milestone_days == 0)
            )
        )
        if not (is_weekly_review or cb_changed_today or is_ramp_milestone):
            continue

        # 4b) 计算第一层 + 第二层 + 第三层目标权重 (爬坡期内按交易日进度线性解析有效 L1 参数)
        eff_cfg = resolve_ramped_config(cfg, step)
        win_prices = prices[t - cfg.vol_window : t + 1]
        active_mask = np.all(np.isfinite(win_prices) & (win_prices > 0.0), axis=0)
        # 识别中途新上市且首次满 60 日预热的资产, 在该周评日触发所属风险桶的一次性纳入再平衡
        newly_active_sleeves: set[str] = set()
        for a in assets:
            if active_mask[key_to_idx[a.key]] and a.key not in ever_active:
                ever_active.add(a.key)
                if step > 0 and a.category != "cash":
                    newly_active_sleeves.add(a.sleeve)

        ret_win = daily_rets_all[t - cfg.vol_window + 1 : t + 1]
        base_w, ex_vol = runtime.compute_weights(
            WeightContext(
                panel=panel,
                assets=assets,
                cfg=eff_cfg,
                t=t,
                step=step,
                active_mask=active_mask,
                returns_window=ret_win,
                state=strategy_state,
            )
        )
        out_ex_ante_vol[step] = ex_vol
        # base 策略可标记强制调仓键 (如 momentum 持有集成员变动), 不受偏离阈值约束
        force_trade_keys = strategy_state.pop("force_trade_keys", set())

        target_w: dict[str, float] = {}
        for a in assets:
            if a.category == "risk":
                t_mult = float(trend_matrix[t, key_to_idx[a.key]])
                # 恢复途中, 仅对已站回双均线 (t_mult >= 1.0) 的资产放开阶梯恢复系数
                eff_cb = cb_mult if (not cb_active or t_mult >= 1.0) else cfg.cb_cut_multiplier
                target_w[a.key] = base_w[a.key] * t_mult * eff_cb
            elif a.category == "bond":
                target_w[a.key] = base_w[a.key]
        used_non_cash = sum(target_w.values())
        target_w[cash_key] = max(0.0, 1.0 - used_non_cash)

        # 若刚触发熔断, 立即撤销尚未成交的风险资产买入挂单并退回预留资金
        if cb_just_triggered:
            kept: list[PendingOrder] = []
            for o in pending_orders:
                if o.side == "BUY" and spec_by_key[o.asset_key].category == "risk":
                    if o.funded:
                        free_cash += o.cash_amount
                    continue
                kept.append(o)
            pending_orders = kept
            if free_cash > 1e-8 and tradable[t, sb_idx]:
                sb_price = float(prices[t, sb_idx])
                lots[cash_key].append(Lot(shares=free_cash / sb_price, confirm_date=today))
                free_cash = 0.0

        # 4c) 估算当前有效仓位 (含已有挂单), 避免在途重复下单
        pending_keys = {o.asset_key for o in pending_orders}
        curr_val: dict[str, float] = {a.key: _holding_value(a.key, t) for a in assets}

        sell_requests: list[tuple[AssetSpec, float, str]] = []
        buy_requests: list[tuple[AssetSpec, float, str]] = []

        for a in assets:
            if a.category == "cash":
                continue
            if a.key in pending_keys:
                continue

            cur_w = curr_val[a.key] / nav_now if nav_now > 0 else 0.0
            tgt_w = target_w[a.key]
            drift = tgt_w - cur_w

            t_mult = float(trend_matrix[t, key_to_idx[a.key]]) if a.category == "risk" else 1.0
            tier_changed = (
                a.category == "risk"
                and last_tier.get(a.key, -1.0) >= 0
                and abs(t_mult - last_tier[a.key]) > 1e-9
            )
            is_initial = step == 0
            is_sleeve_entry = a.sleeve in newly_active_sleeves
            # 熔断减半/恢复强制触发风险资产调仓; 爬坡期月度节点/新资产首次纳桶按目标步进; 常规要求偏离 >= 5% 或档位变化
            should_trade = (
                is_initial
                or is_sleeve_entry
                or is_ramp_milestone
                or (cb_changed_today and a.category == "risk")
                or tier_changed
                or a.key in force_trade_keys
                or abs(drift) >= cfg.drift_threshold
            )
            if not should_trade:
                continue

            delta_rmb = drift * nav_now
            if abs(delta_rmb) < 100.0:  # 过滤极小零头 (<100 元)
                if a.category == "risk":
                    last_tier[a.key] = t_mult
                continue

            reason = (
                "circuit_breaker"
                if cb_just_triggered and a.category == "risk"
                else (
                    "cb_recover"
                    if cb_changed_today and a.category == "risk"
                    else (
                        "tier_change"
                        if tier_changed
                        else (
                            "initial"
                            if is_initial
                            else (
                                "new_asset_entry"
                                if is_sleeve_entry and abs(drift) < cfg.drift_threshold
                                else ("ramp_step" if is_ramp_milestone and abs(drift) < cfg.drift_threshold else "drift>=5%")
                            )
                        )
                    )
                )
            )
            if delta_rmb < 0:
                sell_requests.append((a, -delta_rmb, reason))
            else:
                buy_requests.append((a, delta_rmb, reason))

            if a.category == "risk":
                last_tier[a.key] = t_mult

        # 4d) 生成 SELL 挂单 (严格检查预计成交日是否已过 7 天锁定期)
        expected_domestic_sell_cash = 0.0
        for a, sell_rmb, reason in sell_requests:
            c_idx = key_to_idx[a.key]
            exec_idx = t + a.settle_delay
            planned_exec_date = (
                dates[exec_idx]
                if exec_idx <= end_idx
                else today + timedelta(days=a.settle_delay)
            )
            p_now = float(prices[t, c_idx])
            if p_now <= 0:
                continue
            want_shares = min(sell_rmb / p_now, _total_shares(lots[a.key]))
            avail_shares = _unlocked_shares(lots[a.key], planned_exec_date, a.min_hold_calendar_days)
            if avail_shares < want_shares - 1e-8:
                locked_sell_blocks += 1
            order_shares = min(want_shares, avail_shares)
            if order_shares * p_now < 100.0:
                continue
            pending_orders.append(
                PendingOrder(
                    asset_key=a.key,
                    side="SELL",
                    signal_idx=t,
                    exec_idx=exec_idx,
                    shares=order_shares,
                    reason=reason,
                    allow_penalty=False,
                )
            )
            if a.settle_delay == 1:
                expected_domestic_sell_cash += order_shares * p_now

        # 4e) 生成 BUY 挂单 (按短债池可用额度 + 次日境内卖单回款等比约束, 不加杠杆)
        if buy_requests:
            sb_avail_rmb = _total_shares(lots[cash_key]) * float(prices[t, sb_idx]) + free_cash
            pending_unfunded_buys = sum(
                o.cash_amount for o in pending_orders if o.side == "BUY" and not o.funded
            )
            buy_budget = max(0.0, sb_avail_rmb + expected_domestic_sell_cash - pending_unfunded_buys)
            total_buy_req = sum(val for _, val, _ in buy_requests)
            scale = min(1.0, buy_budget / total_buy_req) if total_buy_req > 0 else 0.0
            for a, buy_rmb, reason in buy_requests:
                amt = buy_rmb * scale
                if amt < 100.0:
                    continue
                exec_idx = t + a.settle_delay
                funded_idx = t + 1  # 境内 t+1 同步超级转换; QDII t+1 扣款 t+2 确认
                pending_orders.append(
                    PendingOrder(
                        asset_key=a.key,
                        side="BUY",
                        signal_idx=t,
                        exec_idx=exec_idx,
                        cash_amount=amt,
                        reason=reason,
                        funded_at_idx=funded_idx,
                        funded=False,
                    )
                )

    # ---- 5. 汇总绩效与风控指标 ----
    # DCA (含外部现金流) 时: NAV 口径双列 -- 市值净值 + 剥离注入的 TWR 业绩净值 + MWR 年化
    twr_nav_out: np.ndarray | None = None
    mwr_annual_out: float | None = None
    if external_flows:
        twr_nav_out = np.zeros(n_bt, dtype=np.float64)
        twr_nav_out[0] = out_nav[0]
        for i in range(1, n_bt):
            if out_nav[i - 1] > 0:
                twr_nav_out[i] = twr_nav_out[i - 1] * (out_nav[i] - flow_today[i]) / out_nav[i - 1]
            else:
                twr_nav_out[i] = twr_nav_out[i - 1]
        mwr_annual_out = _solve_mwr_annual(
            out_dates, out_nav, cfg.initial_capital, external_flows
        )

    full_metrics = compute_window_metrics(
        f"全周期 ({out_dates[0].year}-{out_dates[-1].year})",
        out_dates,
        out_nav,
        out_dates[0],
        out_dates[-1],
    )
    w_metrics = [
        compute_window_metrics(name, out_dates, out_nav, ws, we)
        for name, ws, we in stress_windows
        if ws <= out_dates[-1] and we >= out_dates[0]
    ]

    cal_years = max((out_dates[-1] - out_dates[0]).days / 365.25, 1e-6)
    avg_nav = float(np.mean(out_nav))
    annual_turnover_one_way = (0.5 * (total_turnover_buy + total_turnover_sell) / avg_nav) / cal_years
    annual_fee_drag_pct = ((total_service_fee_rmb + total_penalty_fee_rmb) / avg_nav) / cal_years
    avg_weights = {a.key: float(np.mean(out_weights[a.key])) for a in assets}

    return BacktestResult(
        dates=out_dates,
        nav=out_nav,
        drawdown=out_dd,
        weights=out_weights,
        trend_mults=out_trends,
        cb_active=out_cb_active,
        cb_mult=out_cb_mult,
        ex_ante_vol=out_ex_ante_vol,
        port_vol_20d=out_port_vol_20d,
        trades=trades,
        cb_events=cb_events,
        total_service_fee_rmb=total_service_fee_rmb,
        total_penalty_fee_rmb=total_penalty_fee_rmb,
        penalty_redemption_count=penalty_redemption_count,
        locked_sell_blocks=locked_sell_blocks,
        annual_turnover_one_way=annual_turnover_one_way,
        annual_fee_drag_pct=annual_fee_drag_pct,
        avg_weights=avg_weights,
        full_metrics=full_metrics,
        window_metrics=w_metrics,
        total_alpha_drift_rmb=total_alpha_drift_rmb,
        strategy=strategy,
        external_cashflows=tuple((f.date, f.amount) for f in external_flows),
        twr_nav=twr_nav_out,
        mwr_annual=mwr_annual_out,
    )


# ================================================================
# Stage 4: 稳健性滚动统计与合成尾部压力面板构造
# ================================================================


@dataclass(frozen=True)
class RollingWindowStats:
    """日度滚动 N 年窗口的收益与回撤分布汇总."""

    window_years: int
    window_count: int
    worst_cagr: float
    worst_cagr_start: date
    worst_cagr_end: date
    p10_cagr: float
    median_cagr: float
    best_cagr: float
    best_cagr_start: date
    best_cagr_end: date
    worst_mdd: float
    worst_mdd_start: date
    worst_mdd_end: date
    median_mdd: float
    pct_positive: float
    pct_ge_6pct: float
    pct_ge_8pct: float
    series_end_dates: tuple[date, ...]
    series_cagr: tuple[float, ...]
    series_mdd: tuple[float, ...]


def compute_rolling_window_stats(
    dates: list[date],
    nav: np.ndarray,
    *,
    window_years: int = 3,
) -> RollingWindowStats:
    """按精确自然年跨度滑动计算全部滚动 N 年持有窗口的 CAGR 与 MDD 分布."""
    n = len(dates)
    if n < 2 or len(nav) != n:
        raise ValueError("dates 与 nav 长度不匹配或样本不足")

    end_dates: list[date] = []
    cagrs: list[float] = []
    mdds: list[float] = []
    starts: list[date] = []

    j = 0
    for i in range(n):
        d0 = dates[i]
        try:
            target_end = date(d0.year + window_years, d0.month, d0.day)
        except ValueError:
            # 闰年 2 月 29 日回落至 2 月 28 日
            target_end = date(d0.year + window_years, d0.month, 28)
        while j < n and dates[j] < target_end:
            j += 1
        if j >= n:
            break
        sub = nav[i : j + 1]
        if sub[0] <= 0 or sub[-1] <= 0:
            continue
        yrs = max((dates[j] - dates[i]).days / 365.25, 1e-6)
        cagr = float((sub[-1] / sub[0]) ** (1.0 / yrs) - 1.0)
        rmax = np.maximum.accumulate(sub)
        mdd = float(np.min(sub / rmax - 1.0))
        starts.append(d0)
        end_dates.append(dates[j])
        cagrs.append(cagr)
        mdds.append(mdd)

    if not cagrs:
        raise ValueError(f"样本跨度不足 {window_years} 个自然年, 无法计算滚动窗口")

    c_arr = np.array(cagrs, dtype=np.float64)
    m_arr = np.array(mdds, dtype=np.float64)
    i_worst_c = int(np.argmin(c_arr))
    i_best_c = int(np.argmax(c_arr))
    i_worst_m = int(np.argmin(m_arr))

    return RollingWindowStats(
        window_years=window_years,
        window_count=len(cagrs),
        worst_cagr=float(c_arr[i_worst_c]),
        worst_cagr_start=starts[i_worst_c],
        worst_cagr_end=end_dates[i_worst_c],
        p10_cagr=float(np.percentile(c_arr, 10)),
        median_cagr=float(np.median(c_arr)),
        best_cagr=float(c_arr[i_best_c]),
        best_cagr_start=starts[i_best_c],
        best_cagr_end=end_dates[i_best_c],
        worst_mdd=float(m_arr[i_worst_m]),
        worst_mdd_start=starts[i_worst_m],
        worst_mdd_end=end_dates[i_worst_m],
        median_mdd=float(np.median(m_arr)),
        pct_positive=float(np.mean(c_arr > 0.0)),
        pct_ge_6pct=float(np.mean(c_arr >= 0.06)),
        pct_ge_8pct=float(np.mean(c_arr >= 0.08)),
        series_end_dates=tuple(end_dates),
        series_cagr=tuple(float(x) for x in c_arr),
        series_mdd=tuple(float(x) for x in m_arr),
    )


def apply_downside_amplification_stress(
    panel: PricePanel,
    assets: tuple[AssetSpec, ...],
    *,
    start_date: date,
    end_date: date,
    downside_multiplier: float = 1.5,
) -> PricePanel:
    """【合成压力假设】在指定窗口内将全部风险资产的负日收益率放大指定倍数 (仅跌方向).

    严格保持窗口之前价格序列不变, 窗口后按原日收益率续接, 避免污染前期因果状态.
    """
    if downside_multiplier <= 0:
        raise ValueError("downside_multiplier 必须大于 0")
    prices = panel.prices.copy()
    dates = panel.dates
    n = len(dates)
    orig_rets = np.zeros_like(prices)
    orig_rets[1:] = np.where(prices[:-1] > 0, prices[1:] / prices[:-1] - 1.0, 0.0)
    mod_rets = orig_rets.copy()

    risk_cols = [i for i, a in enumerate(assets) if a.category == "risk"]
    win_idx = [t for t in range(1, n) if start_date <= dates[t] <= end_date]
    if not win_idx:
        raise ValueError(f"价格面板在 [{start_date}, {end_date}] 内无有效交易日")

    for t in win_idx:
        for c in risk_cols:
            if mod_rets[t, c] < 0.0:
                mod_rets[t, c] = max(mod_rets[t, c] * downside_multiplier, -0.99)

    new_prices = prices.copy()
    for t in range(win_idx[0], n):
        new_prices[t] = new_prices[t - 1] * (1.0 + mod_rets[t])

    return PricePanel(
        dates=list(dates),
        asset_keys=list(panel.asset_keys),
        prices=new_prices,
        tradable=panel.tradable.copy(),
        source_symbol=dict(panel.source_symbol),
    )


def _solve_comove_beta(driver_returns: np.ndarray, target_cum_return: float) -> float:
    """二分求解正相关系数 beta >= 0 使 prod(1 + beta * driver_returns) - 1 == target_cum_return."""
    if target_cum_return >= 0.0:
        return 0.0
    lo, hi = 0.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.any(1.0 + mid * driver_returns <= 1e-6):
            hi = mid
            continue
        cum = float(np.prod(1.0 + mid * driver_returns) - 1.0)
        if cum > target_cum_return:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def apply_correlation_breakdown_stress(
    panel: PricePanel,
    assets: tuple[AssetSpec, ...],
    *,
    start_date: date,
    end_date: date,
    bond_shock: float = -0.03,
    gold_shock: float = -0.10,
    driver_key: str = "csi300",
    mode: Literal["co_move", "additive_drift"] = "co_move",
) -> PricePanel:
    """【合成压力假设】相关性归一压力测试: 窗口内利率债与黄金与 A 股同向下跌或叠加负冲击.

    - mode="co_move": 窗口内利率债与黄金日收益替换为与 driver_key (默认 csi300) 完全正相关路径,
      缩放系数校准使窗口累计收益精确等于 bond_shock (-3%) 与 gold_shock (-10%).
    - mode="additive_drift": 保留窗口内真实日波动路径, 按自然日复利叠加 bond_shock / gold_shock 年化负冲击.
    """
    prices = panel.prices.copy()
    dates = panel.dates
    n = len(dates)
    orig_rets = np.zeros_like(prices)
    orig_rets[1:] = np.where(prices[:-1] > 0, prices[1:] / prices[:-1] - 1.0, 0.0)
    mod_rets = orig_rets.copy()

    win_idx = [t for t in range(1, n) if start_date <= dates[t] <= end_date]
    if not win_idx:
        raise ValueError(f"价格面板在 [{start_date}, {end_date}] 内无有效交易日")

    bond_cols = [i for i, a in enumerate(assets) if a.category == "bond"]
    gold_cols = [i for i, a in enumerate(assets) if a.sleeve == "gold"]

    if mode == "co_move":
        if driver_key not in panel.asset_keys:
            raise ValueError(f"driver_key {driver_key} 不在价格面板资产清单中")
        driver_col = panel.asset_keys.index(driver_key)
        r_driver = orig_rets[win_idx, driver_col]
        beta_bond = _solve_comove_beta(r_driver, bond_shock)
        beta_gold = _solve_comove_beta(r_driver, gold_shock)
        for t in win_idx:
            rd = orig_rets[t, driver_col]
            for c in bond_cols:
                mod_rets[t, c] = max(beta_bond * rd, -0.99)
            for c in gold_cols:
                mod_rets[t, c] = max(beta_gold * rd, -0.99)
    elif mode == "additive_drift":
        for t in win_idx:
            cal_days = max((dates[t] - dates[t - 1]).days, 0)
            b_drag = (1.0 + bond_shock) ** (cal_days / 365.0) - 1.0
            g_drag = (1.0 + gold_shock) ** (cal_days / 365.0) - 1.0
            for c in bond_cols:
                mod_rets[t, c] = max((1.0 + mod_rets[t, c]) * (1.0 + b_drag) - 1.0, -0.99)
            for c in gold_cols:
                mod_rets[t, c] = max((1.0 + mod_rets[t, c]) * (1.0 + g_drag) - 1.0, -0.99)
    else:
        raise ValueError(f"不支持的相关性压力模式: {mode}")

    new_prices = prices.copy()
    for t in range(win_idx[0], n):
        new_prices[t] = new_prices[t - 1] * (1.0 + mod_rets[t])

    return PricePanel(
        dates=list(dates),
        asset_keys=list(panel.asset_keys),
        prices=new_prices,
        tradable=panel.tradable.copy(),
        source_symbol=dict(panel.source_symbol),
    )


@dataclass(frozen=True)
class Layer1BindingEpisode:
    """连续触发 L1 目标波动率缩放的周评区间记录."""

    start_date: date
    end_date: date
    review_count: int
    peak_ex_ante_vol: float
    min_alpha: float


@dataclass(frozen=True)
class Layer1BindingStats:
    """第一层 (L1) 桶上限、总风险上限与目标波动率绑定诊断统计."""

    review_count: int
    effective_sleeve_cap_sum: float
    vol_target_bind_count: int
    vol_target_bind_rate: float
    sleeve_cap_bind_rates: dict[str, float]
    all_sleeves_capped_rate: float
    total_risk_cap_bind_rate: float
    ex_ante_vol_min: float
    ex_ante_vol_p10: float
    ex_ante_vol_median: float
    ex_ante_vol_mean: float
    ex_ante_vol_p90: float
    ex_ante_vol_p95: float
    ex_ante_vol_max: float
    pre_scale_risk_mean: float
    post_scale_risk_mean: float
    mean_vol_scale_alpha: float
    mean_binding_alpha: float | None
    vol_bind_episodes: tuple[Layer1BindingEpisode, ...]


def analyze_layer1_binding(
    panel: PricePanel,
    assets: tuple[AssetSpec, ...],
    cfg: StrategyConfig,
    *,
    backtest_start: date = date(2017, 1, 1),
    backtest_end: date | None = None,
) -> Layer1BindingStats:
    """按与 run_backtest 严格一致的因果例行评估日, 量化 L1 桶上限与目标波动率谁先绑定."""
    from dataclasses import replace

    dates = panel.dates
    prices = panel.prices
    n_total = len(dates)

    start_idx = next((i for i, d in enumerate(dates) if d >= backtest_start), None)
    if start_idx is None:
        raise ValueError(f"价格面板中找不到 >= {backtest_start} 的交易日")
    min_warmup = max(cfg.vol_window + 1, cfg.ma_slow)
    if start_idx < min_warmup:
        raise ValueError(f"预热交易日不足: start_idx={start_idx} < 所需 {min_warmup}")
    end_idx = (
        max(i for i, d in enumerate(dates) if d <= backtest_end)
        if backtest_end is not None
        else n_total - 1
    )

    daily_rets_all = np.zeros_like(prices)
    valid_pair = np.isfinite(prices[1:]) & np.isfinite(prices[:-1]) & (prices[:-1] > 0.0)
    daily_rets_all[1:] = np.where(
        valid_pair,
        np.divide(prices[1:], prices[:-1], out=np.ones_like(prices[1:]), where=valid_pair) - 1.0,
        0.0,
    )

    risk_sleeves = sorted({a.sleeve for a in assets if a.category == "risk"})
    sleeve_bind_counts = {s: 0 for s in risk_sleeves}
    all_sleeves_capped = 0
    total_risk_cap_binds = 0
    vol_bind_count = 0
    review_count = 0

    ex_vols: list[float] = []
    pre_risks: list[float] = []
    post_risks: list[float] = []
    alphas: list[float] = []
    binding_alphas: list[float] = []

    episodes: list[Layer1BindingEpisode] = []
    ep_start: date | None = None
    ep_end: date | None = None
    ep_cnt = 0
    ep_peak_vol = 0.0
    ep_min_alpha = 1.0

    # 与 run_backtest 保持一致: 最后一天 t == end_idx 不发盘后新单
    for step, t in enumerate(range(start_idx, end_idx)):
        if not ((step == 0) or (step % cfg.rebalance_every_n_days == 0)):
            continue
        review_count += 1
        eff_cfg = resolve_ramped_config(cfg, step)
        win_prices = prices[t - cfg.vol_window : t + 1]
        active_mask = np.all(np.isfinite(win_prices) & (win_prices > 0.0), axis=0)
        ret_win = daily_rets_all[t - cfg.vol_window + 1 : t + 1]

        w_pre, ex_vol = compute_layer1_target_weights(
            ret_win, assets, replace(eff_cfg, enable_vol_target=False), active_mask=active_mask
        )
        w_post, _ = compute_layer1_target_weights(ret_win, assets, eff_cfg, active_mask=active_mask)

        ex_vols.append(ex_vol)
        r_pre = sum(w_pre[a.key] for a in assets if a.category == "risk")
        r_post = sum(w_post[a.key] for a in assets if a.category == "risk")
        pre_risks.append(r_pre)
        post_risks.append(r_post)

        all_hit = True
        for s in risk_sleeves:
            s_cap = eff_cfg.sleeve_caps.get(s, eff_cfg.max_single_asset_weight)
            s_w = sum(w_pre[a.key] for a in assets if a.sleeve == s)
            if s_w >= s_cap - 1e-6:
                sleeve_bind_counts[s] += 1
            else:
                all_hit = False
        if risk_sleeves and all_hit:
            all_sleeves_capped += 1
        if r_pre >= eff_cfg.total_risk_cap - 1e-6:
            total_risk_cap_binds += 1

        alpha = (r_post / r_pre) if r_pre > 1e-12 else 1.0
        alphas.append(alpha)
        is_vol_bound = eff_cfg.enable_vol_target and ex_vol > eff_cfg.target_vol + 1e-9
        if is_vol_bound:
            vol_bind_count += 1
            binding_alphas.append(alpha)
            if ep_start is None:
                ep_start = dates[t]
                ep_end = dates[t]
                ep_cnt = 1
                ep_peak_vol = ex_vol
                ep_min_alpha = alpha
            else:
                ep_end = dates[t]
                ep_cnt += 1
                ep_peak_vol = max(ep_peak_vol, ex_vol)
                ep_min_alpha = min(ep_min_alpha, alpha)
        elif ep_start is not None and ep_end is not None:
            episodes.append(
                Layer1BindingEpisode(
                    start_date=ep_start,
                    end_date=ep_end,
                    review_count=ep_cnt,
                    peak_ex_ante_vol=ep_peak_vol,
                    min_alpha=ep_min_alpha,
                )
            )
            ep_start = None
            ep_end = None

    if ep_start is not None and ep_end is not None:
        episodes.append(
            Layer1BindingEpisode(
                start_date=ep_start,
                end_date=ep_end,
                review_count=ep_cnt,
                peak_ex_ante_vol=ep_peak_vol,
                min_alpha=ep_min_alpha,
            )
        )

    if review_count == 0:
        raise ValueError("有效周评日数量为 0, 无法进行 L1 绑定分析")

    ev = np.array(ex_vols, dtype=np.float64)
    eff_cap_sum = sum(cfg.sleeve_caps.get(s, cfg.max_single_asset_weight) for s in risk_sleeves)

    return Layer1BindingStats(
        review_count=review_count,
        effective_sleeve_cap_sum=eff_cap_sum,
        vol_target_bind_count=vol_bind_count,
        vol_target_bind_rate=vol_bind_count / review_count,
        sleeve_cap_bind_rates={s: cnt / review_count for s, cnt in sleeve_bind_counts.items()},
        all_sleeves_capped_rate=all_sleeves_capped / review_count,
        total_risk_cap_bind_rate=total_risk_cap_binds / review_count,
        ex_ante_vol_min=float(np.min(ev)),
        ex_ante_vol_p10=float(np.percentile(ev, 10)),
        ex_ante_vol_median=float(np.median(ev)),
        ex_ante_vol_mean=float(np.mean(ev)),
        ex_ante_vol_p90=float(np.percentile(ev, 90)),
        ex_ante_vol_p95=float(np.percentile(ev, 95)),
        ex_ante_vol_max=float(np.max(ev)),
        pre_scale_risk_mean=float(np.mean(pre_risks)),
        post_scale_risk_mean=float(np.mean(post_risks)),
        mean_vol_scale_alpha=float(np.mean(alphas)),
        mean_binding_alpha=float(np.mean(binding_alphas)) if binding_alphas else None,
        vol_bind_episodes=tuple(episodes),
    )
