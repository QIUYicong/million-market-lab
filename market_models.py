from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def make_run_id() -> str:
    return uuid4().hex


DEFAULT_SECTORS: List[str] = [
    "科技",
    "金融",
    "医药",
    "能源",
    "消费",
    "工业",
    "材料",
    "公用事业",
    "房地产",
    "通信",
]


STYLE_NAMES: List[str] = [
    "趋势跟踪",
    "价值挖掘",
    "恐慌抛售",
    "抄底买入",
    "追涨杀入",
    "量化流向",
    "收益保守",
    "消息驱动",
]


class OrderBookLevel(BaseModel):
    price: float = Field(ge=0)
    quantity: int = Field(ge=0)


class OrderBookSnapshot(BaseModel):
    bids: List[OrderBookLevel] = Field(default_factory=list)
    asks: List[OrderBookLevel] = Field(default_factory=list)


class StockSpec(BaseModel):
    code: str
    name: str
    sector: str
    base_price: float = Field(gt=0)
    float_shares: int = Field(default=100_000_000, ge=1)


class MarketConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    run_id: str = Field(default_factory=make_run_id)
    seed: int = Field(default=42)
    num_investors: int = Field(default=1_000_000, ge=1)
    num_stocks: int = Field(default=100, ge=1)
    num_sectors: int = Field(default=10, ge=1)
    step_seconds: float = Field(default=1.0, gt=0)
    realtime_interval_seconds: float = Field(default=0.20, gt=0)
    initial_holding_ratio: float = Field(default=0.62, ge=0, le=1)
    max_active_fraction: float = Field(default=0.16, ge=0, le=1)
    max_active_orders: int = Field(default=120_000, ge=1)
    min_price: float = Field(default=1.0, gt=0)
    base_cash_min: float = Field(default=3_000.0, ge=0)
    base_cash_max: float = Field(default=300_000.0, ge=0)
    event_probability: float = Field(default=0.08, ge=0, le=1)
    manipulator_budget: float = Field(default=2_500_000_000.0, ge=0)
    manipulator_stealth: float = Field(default=0.55, ge=0, le=1)
    sectors: List[str] = Field(default_factory=lambda: DEFAULT_SECTORS.copy())
    style_names: List[str] = Field(default_factory=lambda: STYLE_NAMES.copy())
    created_at: datetime = Field(default_factory=utc_now)


class StockState(BaseModel):
    code: str
    name: str
    sector: str
    price: float = Field(ge=0)
    prev_close: float = Field(ge=0)
    open: float = Field(ge=0)
    high: float = Field(ge=0)
    low: float = Field(ge=0)
    volume: int = Field(ge=0)
    turnover: float = Field(ge=0)
    change_pct: float
    momentum: float
    volatility: float
    sentiment: float
    buy_pressure: int = Field(ge=0)
    sell_pressure: int = Field(ge=0)
    imbalance: float
    depth: float = Field(ge=0)
    manipulated: bool = False
    order_book: Optional[OrderBookSnapshot] = None


class InvestorStyleStat(BaseModel):
    style_id: int
    style_name: str
    active_count: int = Field(ge=0)
    buy_count: int = Field(ge=0)
    sell_count: int = Field(ge=0)
    avg_cash: float = Field(ge=0)
    avg_position_value: float = Field(ge=0)
    avg_pnl: float
    net_flow: float
    avg_risk: float


class SegmentStats(BaseModel):
    styles: List[InvestorStyleStat] = Field(default_factory=list)
    overall_active: int = Field(ge=0)
    overall_buy: int = Field(ge=0)
    overall_sell: int = Field(ge=0)
    avg_cash: float = Field(ge=0)
    avg_portfolio_value: float = Field(ge=0)
    net_flow: float
    average_risk: float
    sector_heat: List[float] = Field(default_factory=list)


class ManipulatorState(BaseModel):
    enabled: bool = True
    mode: Literal["idle", "pump", "dump", "support", "wash", "split", "shock"] = "idle"
    budget_remaining: float = Field(ge=0)
    stealth: float = Field(default=0.5, ge=0, le=1)
    inventory_value: float = Field(default=0, ge=0)
    target_stocks: List[str] = Field(default_factory=list)
    target_sector: Optional[str] = None
    active_until_step: int = 0
    last_action: str = ""
    last_note: str = ""
    intensity: float = 0.0
    inventory_by_stock: Dict[str, int] = Field(default_factory=dict)


class ScenarioEvent(BaseModel):
    id: str = Field(default_factory=make_run_id)
    event_type: str
    title: str
    timestamp: datetime = Field(default_factory=utc_now)
    target_sector: Optional[str] = None
    target_stocks: List[str] = Field(default_factory=list)
    magnitude: float
    description: str = ""
    remaining_steps: int = 0


class MarketFrame(BaseModel):
    run_id: str
    timestamp: datetime = Field(default_factory=utc_now)
    step_index: int
    market_index: float
    total_volume: int = Field(ge=0)
    total_turnover: float = Field(ge=0)
    breadth_up: int = Field(ge=0)
    breadth_down: int = Field(ge=0)
    limit_up: int = Field(ge=0)
    limit_down: int = Field(ge=0)
    avg_volatility: float
    sentiment_index: float
    manipulator_activity: float = Field(ge=0)
    sector_heat: List[float] = Field(default_factory=list)
    running: bool = False
    paused: bool = False
    step_seconds: float = Field(gt=0)


class TradeTapeItem(BaseModel):
    stock_code: str
    side: Literal["buy", "sell", "wash", "impact"]
    quantity: int = Field(ge=0)
    price: float = Field(ge=0)
    notional: float = Field(ge=0)
    impact: float
    note: str = ""


class SnapshotFrame(BaseModel):
    run_id: str
    step_index: int
    timestamp: datetime = Field(default_factory=utc_now)
    status: Literal["idle", "running", "paused", "finished"] = "idle"
    market_frame: MarketFrame
    stock_delta: List[StockState] = Field(default_factory=list)
    orderbook_delta: Dict[str, OrderBookSnapshot] = Field(default_factory=dict)
    trade_tape: List[TradeTapeItem] = Field(default_factory=list)
    segment_stats: SegmentStats
    manipulator_state: ManipulatorState
    recent_events: List[ScenarioEvent] = Field(default_factory=list)


class ReplayChunk(BaseModel):
    run_id: str
    config: MarketConfig
    created_at: datetime = Field(default_factory=utc_now)
    frames: List[SnapshotFrame] = Field(default_factory=list)
    final_frame: Optional[SnapshotFrame] = None


class SimulationStartRequest(BaseModel):
    config: Optional[MarketConfig] = None


class SimulationPauseRequest(BaseModel):
    paused: Optional[bool] = None


class SimulationResetRequest(BaseModel):
    config: Optional[MarketConfig] = None


class SimulationStepRequest(BaseModel):
    steps: int = Field(default=1, ge=1, le=100)


class ManipulatorActionRequest(BaseModel):
    action_type: Literal["pump", "dump", "support", "wash", "split", "shock"]
    target_stocks: List[str] = Field(default_factory=list)
    target_sector: Optional[str] = None
    strength: float = Field(default=0.5, ge=0, le=10)
    duration_steps: int = Field(default=20, ge=1, le=10_000)
    stealth: float = Field(default=0.5, ge=0, le=1)
    note: str = ""


class SimStatusResponse(BaseModel):
    run_id: str
    running: bool
    paused: bool
    step_index: int
    message: str
    config: MarketConfig


class ManipulatorActionResponse(BaseModel):
    run_id: str
    status: str
    event: ScenarioEvent
    manipulator_state: ManipulatorState
    market_frame: MarketFrame


class StepResponse(BaseModel):
    run_id: str
    step_index: int
    frame: SnapshotFrame


# ═══════════════════════════════════════════════════════════════
#  扩展：用户账户 / AI 决策流 / 庄家剧本 / 新闻流
# ═══════════════════════════════════════════════════════════════


class Trade(BaseModel):
    step: int
    code: str
    name: str = ""
    side: Literal["buy", "sell"]
    qty: int = Field(ge=0)
    price: float = Field(ge=0)
    notional: float = Field(ge=0)
    reason: str = ""
    source: Literal["advisor", "user", "rule"] = "advisor"


class Position(BaseModel):
    code: str
    name: str = ""
    sector: str = ""
    shares: int = Field(default=0, ge=0)
    avg_cost: float = Field(default=0.0, ge=0)
    last_price: float = Field(default=0.0, ge=0)

    @property
    def market_value(self) -> float:
        return float(self.shares) * float(self.last_price)

    @property
    def unrealized_pnl(self) -> float:
        return float(self.shares) * (float(self.last_price) - float(self.avg_cost))


class EquityPoint(BaseModel):
    step: int
    cash: float
    market_value: float
    equity: float


class UserAccount(BaseModel):
    initial_cash: float = 1_000_000.0
    cash: float = 1_000_000.0
    realized_pnl: float = 0.0
    positions: Dict[str, Position] = Field(default_factory=dict)
    trade_log: List[Trade] = Field(default_factory=list)
    equity_curve: List[EquityPoint] = Field(default_factory=list)
    user_hint: str = Field(default="", description="用户给顾问的最新指令")


class AdvisorDecision(BaseModel):
    step: int
    decision: Literal["buy", "sell", "hold", "reduce", "close"]
    code: Optional[str] = None
    qty: Optional[int] = None
    reasoning: str = ""
    confidence: float = 0.5
    signals: Dict[str, float] = Field(default_factory=dict)
    source: Literal["llm", "rule"] = "llm"


class PlaybookPhase(BaseModel):
    name: Literal["accumulate", "pump", "distribute", "dump", "cooldown"]
    remaining_steps: int = Field(ge=0)
    target_change: float = 0.0
    budget_allocated: float = Field(default=0.0, ge=0)


class Playbook(BaseModel):
    id: str = Field(default_factory=make_run_id)
    created_step: int = 0
    target_sector: Optional[str] = None
    target_stocks: List[str] = Field(default_factory=list)
    phases: List[PlaybookPhase] = Field(default_factory=list)
    current_phase_idx: int = 0
    total_budget: float = Field(default=0.0, ge=0)
    budget_used: float = Field(default=0.0, ge=0)
    rationale: str = ""
    status: Literal["active", "completed", "aborted"] = "active"
    stealth: float = Field(default=0.6, ge=0, le=1)


class NewsItem(BaseModel):
    id: str = Field(default_factory=make_run_id)
    step: int
    source: Literal["director_rumor", "director_research", "system_event", "user"]
    headline: str
    body: str = ""
    sentiment: float = 0.0
    target_sector: Optional[str] = None
    target_stocks: List[str] = Field(default_factory=list)
    is_fake: bool = False
    impact_magnitude: float = 0.0


