from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from market_models import (
    MarketConfig,
    MarketFrame,
    ManipulatorActionRequest,
    ManipulatorState,
    OrderBookLevel,
    OrderBookSnapshot,
    ReplayChunk,
    ScenarioEvent,
    SegmentStats,
    SimStatusResponse,
    SnapshotFrame,
    StockSpec,
    StockState,
    TradeTapeItem,
    InvestorStyleStat,
    make_run_id,
)
from replay_store import ReplayStore


@dataclass(frozen=True)
class StyleProfile:
    name: str
    base_activity: float
    buy_threshold: float
    sell_threshold: float
    allocation: float
    sell_fraction: float
    momentum_weight: float
    value_weight: float
    volatility_penalty: float
    noise: float
    cooldown: int
    bias: float


STYLE_PROFILES: List[StyleProfile] = [
    StyleProfile("趋势跟踪", 0.018, 0.055, -0.055, 0.10, 0.35, 1.55, 0.12, 0.40, 0.025, 2, 0.02),
    StyleProfile("价值挖掘", 0.013, 0.045, -0.065, 0.12, 0.30, 0.45, 1.50, 0.20, 0.020, 2, 0.01),
    StyleProfile("恐慌抛售", 0.016, 0.060, -0.025, 0.08, 0.75, 0.40, 0.10, 0.55, 0.040, 1, -0.02),
    StyleProfile("抄底买入", 0.014, 0.050, -0.050, 0.11, 0.25, 0.95, 0.95, 0.22, 0.028, 2, 0.00),
    StyleProfile("追涨杀入", 0.020, 0.060, -0.050, 0.13, 0.32, 1.35, 0.20, 0.32, 0.024, 1, 0.03),
    StyleProfile("量化流向", 0.017, 0.050, -0.050, 0.09, 0.28, 1.05, 0.50, 0.28, 0.020, 1, 0.00),
    StyleProfile("收益保守", 0.010, 0.040, -0.050, 0.07, 0.20, 0.25, 1.10, 0.18, 0.015, 3, 0.00),
    StyleProfile("消息驱动", 0.022, 0.065, -0.060, 0.12, 0.40, 1.15, 0.18, 0.35, 0.035, 1, 0.01),
]


@dataclass
class ManipulatorBurst:
    action_type: str
    stock_ids: np.ndarray
    sector_id: Optional[int]
    strength: float
    remaining_steps: int
    stealth: float
    note: str


def _build_stock_specs(sectors: Sequence[str], num_stocks: int, rng: np.random.Generator) -> Tuple[np.ndarray, List[StockSpec]]:
    sector_ids = np.repeat(np.arange(len(sectors), dtype=np.int16), max(1, num_stocks // len(sectors)))
    if sector_ids.size < num_stocks:
        extra = np.arange(num_stocks - sector_ids.size, dtype=np.int16) % len(sectors)
        sector_ids = np.concatenate([sector_ids, extra])
    sector_ids = sector_ids[:num_stocks]
    specs: List[StockSpec] = []
    counts = {sector: 0 for sector in sectors}
    base_prices = np.linspace(18.0, 160.0, num_stocks)
    for idx in range(num_stocks):
        sector = sectors[int(sector_ids[idx])]
        counts[sector] += 1
        code = f"{sector[:3].upper()}{counts[sector]:02d}"
        name = f"{sector} {counts[sector]:02d}"
        base_price = float(base_prices[idx] * (0.85 + 0.3 * rng.random()))
        specs.append(StockSpec(code=code, name=name, sector=sector, base_price=base_price))
    return sector_ids, specs


class MarketSimulation:
    def __init__(self, config: MarketConfig, replay_store: Optional[ReplayStore] = None) -> None:
        self.replay_store = replay_store or ReplayStore()
        self._initial_config = config
        self.reset(config)

    def reset(self, config: Optional[MarketConfig] = None) -> SnapshotFrame:
        self.config = config.model_copy(deep=True) if config is not None else self._initial_config.model_copy(deep=True)
        self.config.run_id = make_run_id()
        self.run_id = self.config.run_id
        self.rng = np.random.default_rng(self.config.seed)
        self.step_index = 0
        self.running = False
        self.paused = False
        self.started_at = datetime.now(timezone.utc)

        self._style_count = len(self.config.style_names)
        self._sector_count = len(self.config.sectors)
        self._stock_count = self.config.num_stocks
        self._investor_count = self.config.num_investors
        self._stocks_per_sector = max(1, self._stock_count // self._sector_count)

        self.sector_ids, specs = _build_stock_specs(self.config.sectors, self._stock_count, self.rng)
        self.stock_specs = specs
        self.stock_codes = np.array([spec.code for spec in specs], dtype=object)
        self.stock_names = np.array([spec.name for spec in specs], dtype=object)
        self.stock_sector_names = np.array([spec.sector for spec in specs], dtype=object)
        self.base_prices = np.array([spec.base_price for spec in specs], dtype=np.float32)
        self.fundamental_values = self.base_prices * self.rng.uniform(0.88, 1.28, size=self._stock_count).astype(np.float32)

        self.prices = self.base_prices.copy()
        self.index_base_prices = self.base_prices.copy()
        self.prev_close = self.base_prices.copy()
        self.open_prices = self.base_prices.copy()
        self.high_prices = self.base_prices.copy()
        self.low_prices = self.base_prices.copy()
        self.session_length = 240
        self.day_anchor_step = 0
        self.volume = np.zeros(self._stock_count, dtype=np.int64)
        self.turnover = np.zeros(self._stock_count, dtype=np.float64)
        self.momentum = np.zeros(self._stock_count, dtype=np.float32)
        self.volatility = np.full(self._stock_count, 0.02, dtype=np.float32)
        self.sentiment = np.zeros(self._stock_count, dtype=np.float32)
        self.buy_pressure = np.zeros(self._stock_count, dtype=np.int64)
        self.sell_pressure = np.zeros(self._stock_count, dtype=np.int64)
        self.depth = self.rng.uniform(180_000, 620_000, size=self._stock_count).astype(np.float32)
        self.manipulator_buy_pressure = np.zeros(self._stock_count, dtype=np.float32)
        self.manipulator_sell_pressure = np.zeros(self._stock_count, dtype=np.float32)
        self.stock_event_signal = np.zeros(self._stock_count, dtype=np.float32)
        self.manipulated = np.zeros(self._stock_count, dtype=bool)
        self.order_imbalance = np.zeros(self._stock_count, dtype=np.float32)
        self.last_trade_qty = np.zeros(self._stock_count, dtype=np.int64)
        self.last_trade_side = np.zeros(self._stock_count, dtype=np.int8)
        self.total_volume = int(self.volume.sum())
        self.total_turnover = float(self.turnover.sum())

        self.sector_shock = np.zeros(self._sector_count, dtype=np.float32)
        self.market_sentiment = np.zeros(self._sector_count, dtype=np.float32)
        self.market_activity = np.zeros(self._sector_count, dtype=np.float32)
        self._bursts: List[ManipulatorBurst] = []
        self.pending_events: List[ScenarioEvent] = []

        self.style_id = self.rng.integers(0, self._style_count, size=self._investor_count, dtype=np.int16)
        self.sector_pref = self.rng.integers(0, self._sector_count, size=self._investor_count, dtype=np.int16)
        self.favorite_stock = np.minimum(
            self.sector_pref * self._stocks_per_sector
            + self.rng.integers(0, self._stocks_per_sector, size=self._investor_count, dtype=np.int16),
            self._stock_count - 1,
        ).astype(np.int32)
        self.cash = self.rng.lognormal(mean=9.95, sigma=0.78, size=self._investor_count).astype(np.float32)
        self.initial_cash = self.cash.copy()
        self.risk = np.clip(self.rng.normal(0.55, 0.20, size=self._investor_count), 0.05, 0.98).astype(np.float32)
        self.activity_bias = np.clip(self.rng.lognormal(mean=-3.35, sigma=0.62, size=self._investor_count), 0.002, 0.055).astype(np.float32)
        self.allocation_bias = np.clip(self.rng.normal(0.11, 0.045, size=self._investor_count), 0.02, 0.38).astype(np.float32)
        self.stop_loss = np.clip(self.rng.normal(0.085, 0.03, size=self._investor_count), 0.02, 0.22).astype(np.float32)
        self.take_profit = np.clip(self.rng.normal(0.14, 0.06, size=self._investor_count), 0.04, 0.35).astype(np.float32)
        self.cooldown = np.zeros(self._investor_count, dtype=np.int16)
        self.holding_stock = np.full(self._investor_count, -1, dtype=np.int32)
        self.shares = np.zeros(self._investor_count, dtype=np.int32)
        self.entry_price = np.zeros(self._investor_count, dtype=np.float32)
        self.last_trade_step = np.full(self._investor_count, -1, dtype=np.int32)
        self.portfolio_value = self.cash.copy()
        self.pnl = np.zeros(self._investor_count, dtype=np.float32)
        self.active_mask = np.zeros(self._investor_count, dtype=bool)

        holding_mask = self.rng.random(self._investor_count) < self.config.initial_holding_ratio
        holder_idx = np.flatnonzero(holding_mask)
        if holder_idx.size:
            stock_idx = self.favorite_stock[holder_idx]
            buy_qty = np.floor((self.cash[holder_idx] * self.allocation_bias[holder_idx]) / self.prices[stock_idx]).astype(np.int32)
            valid = buy_qty > 0
            if np.any(valid):
                holder_idx = holder_idx[valid]
                stock_idx = stock_idx[valid]
                buy_qty = buy_qty[valid]
                spent = buy_qty.astype(np.float32) * self.prices[stock_idx]
                self.cash[holder_idx] -= spent
                self.shares[holder_idx] = buy_qty
                self.holding_stock[holder_idx] = stock_idx
                self.entry_price[holder_idx] = self.prices[stock_idx]
                self.last_trade_step[holder_idx] = 0

        self.initial_wealth = self.cash.copy()
        invested = self.holding_stock >= 0
        if np.any(invested):
            self.initial_wealth[invested] += self.shares[invested].astype(np.float32) * self.prices[self.holding_stock[invested]]

        self.manipulator_state = ManipulatorState(
            budget_remaining=self.config.manipulator_budget,
            stealth=self.config.manipulator_stealth,
        )
        zeros_investor = np.zeros(self._investor_count, dtype=np.float32)
        self.segment_stats = self._build_segment_stats(
            np.zeros(self._investor_count, dtype=bool),
            np.zeros(self._investor_count, dtype=bool),
            np.zeros(self._investor_count, dtype=bool),
            zeros_investor,
            zeros_investor,
        )
        self.last_market_frame = self._market_frame()
        self.replay_store.create_run(self.config)
        initial_snapshot = self._snapshot(status="idle")
        self.replay_store.append_frame(self.run_id, initial_snapshot)
        return initial_snapshot

    def start(self) -> SnapshotFrame:
        self.running = True
        self.paused = False
        self.last_market_frame = self._market_frame()
        snapshot = self._snapshot(status="running")
        self.replay_store.append_frame(self.run_id, snapshot)
        return snapshot

    def pause(self, paused: Optional[bool] = None) -> SimStatusResponse:
        self.paused = not self.paused if paused is None else paused
        self.running = not self.paused
        return self.status_response("paused" if self.paused else "running")

    def status_response(self, message: str = "") -> SimStatusResponse:
        return SimStatusResponse(
            run_id=self.run_id,
            running=self.running,
            paused=self.paused,
            step_index=self.step_index,
            message=message,
            config=self.config,
        )

    def _style_arrays(self) -> Dict[str, np.ndarray]:
        return {
            "base_activity": np.array([p.base_activity for p in STYLE_PROFILES], dtype=np.float32),
            "buy_threshold": np.array([p.buy_threshold for p in STYLE_PROFILES], dtype=np.float32),
            "sell_threshold": np.array([p.sell_threshold for p in STYLE_PROFILES], dtype=np.float32),
            "allocation": np.array([p.allocation for p in STYLE_PROFILES], dtype=np.float32),
            "sell_fraction": np.array([p.sell_fraction for p in STYLE_PROFILES], dtype=np.float32),
            "momentum_weight": np.array([p.momentum_weight for p in STYLE_PROFILES], dtype=np.float32),
            "value_weight": np.array([p.value_weight for p in STYLE_PROFILES], dtype=np.float32),
            "volatility_penalty": np.array([p.volatility_penalty for p in STYLE_PROFILES], dtype=np.float32),
            "noise": np.array([p.noise for p in STYLE_PROFILES], dtype=np.float32),
            "cooldown": np.array([p.cooldown for p in STYLE_PROFILES], dtype=np.int16),
            "bias": np.array([p.bias for p in STYLE_PROFILES], dtype=np.float32),
        }

    def _sector_heat(self, returns: np.ndarray) -> np.ndarray:
        heat = np.zeros(self._sector_count, dtype=np.float32)
        counts = np.zeros(self._sector_count, dtype=np.int32)
        np.add.at(heat, self.sector_ids, returns.astype(np.float32))
        np.add.at(counts, self.sector_ids, 1)
        return heat / np.maximum(counts, 1)

    def _order_book(self, stock_id: int) -> OrderBookSnapshot:
        price = float(self.prices[stock_id])
        spread = max(0.02, price * (0.002 + float(self.volatility[stock_id]) * 0.05 + abs(float(self.order_imbalance[stock_id])) * 0.01))
        bid_anchor = price - spread / 2
        ask_anchor = price + spread / 2
        base_qty = max(1_000, int(self.depth[stock_id] // 5))
        bids: List[OrderBookLevel] = []
        asks: List[OrderBookLevel] = []
        for level in range(5):
            scale = 1.0 - 0.12 * level
            bids.append(OrderBookLevel(price=max(self.config.min_price, bid_anchor * (1 - 0.0012 * level)), quantity=max(1, int(base_qty * scale * (1 + max(0.0, float(self.order_imbalance[stock_id])))))))
            asks.append(OrderBookLevel(price=max(self.config.min_price, ask_anchor * (1 + 0.0012 * level)), quantity=max(1, int(base_qty * scale * (1 + max(0.0, -float(self.order_imbalance[stock_id])))))))
        return OrderBookSnapshot(bids=bids, asks=asks)

    def _stock_state(self, stock_id: int) -> StockState:
        change_pct = float((self.prices[stock_id] - self.prev_close[stock_id]) / max(self.prev_close[stock_id], 1e-6))
        return StockState(
            code=str(self.stock_codes[stock_id]),
            name=str(self.stock_names[stock_id]),
            sector=str(self.stock_sector_names[stock_id]),
            price=float(self.prices[stock_id]),
            prev_close=float(self.prev_close[stock_id]),
            open=float(self.open_prices[stock_id]),
            high=float(self.high_prices[stock_id]),
            low=float(self.low_prices[stock_id]),
            volume=int(self.volume[stock_id]),
            turnover=float(self.turnover[stock_id]),
            change_pct=change_pct,
            momentum=float(self.momentum[stock_id]),
            volatility=float(self.volatility[stock_id]),
            sentiment=float(self.sentiment[stock_id]),
            buy_pressure=int(self.buy_pressure[stock_id]),
            sell_pressure=int(self.sell_pressure[stock_id]),
            imbalance=float(self.order_imbalance[stock_id]),
            depth=float(self.depth[stock_id]),
            manipulated=bool(self.manipulated[stock_id]),
            order_book=self._order_book(stock_id),
        )

    def _build_segment_stats(
        self,
        active_mask: np.ndarray,
        buy_mask: np.ndarray,
        sell_mask: np.ndarray,
        buy_notional: np.ndarray,
        sell_notional: np.ndarray,
    ) -> SegmentStats:
        counts = np.bincount(self.style_id, minlength=self._style_count).astype(np.float64)
        active_counts = np.bincount(self.style_id[active_mask], minlength=self._style_count).astype(np.int64) if active_mask.any() else np.zeros(self._style_count, dtype=np.int64)
        buy_counts = np.bincount(self.style_id[buy_mask], minlength=self._style_count).astype(np.int64) if buy_mask.any() else np.zeros(self._style_count, dtype=np.int64)
        sell_counts = np.bincount(self.style_id[sell_mask], minlength=self._style_count).astype(np.int64) if sell_mask.any() else np.zeros(self._style_count, dtype=np.int64)
        portfolio = self.cash.copy()
        invested = self.holding_stock >= 0
        if np.any(invested):
            portfolio[invested] += self.shares[invested].astype(np.float32) * self.prices[self.holding_stock[invested]]
        self.portfolio_value = portfolio
        self.pnl = portfolio - self.initial_wealth
        cash_sum = np.bincount(self.style_id, weights=self.cash.astype(np.float64), minlength=self._style_count)
        port_sum = np.bincount(self.style_id, weights=portfolio.astype(np.float64), minlength=self._style_count)
        pnl_sum = np.bincount(self.style_id, weights=self.pnl.astype(np.float64), minlength=self._style_count)
        risk_sum = np.bincount(self.style_id, weights=self.risk.astype(np.float64), minlength=self._style_count)
        buy_flow = (
            np.bincount(self.style_id[buy_mask], weights=buy_notional[buy_mask].astype(np.float64), minlength=self._style_count)
            if buy_mask.any()
            else np.zeros(self._style_count)
        )
        sell_flow = (
            np.bincount(self.style_id[sell_mask], weights=sell_notional[sell_mask].astype(np.float64), minlength=self._style_count)
            if sell_mask.any()
            else np.zeros(self._style_count)
        )
        styles: List[InvestorStyleStat] = []
        for idx, name in enumerate(self.config.style_names):
            denom = max(1.0, counts[idx])
            styles.append(
                InvestorStyleStat(
                    style_id=idx,
                    style_name=name,
                    active_count=int(active_counts[idx]),
                    buy_count=int(buy_counts[idx]),
                    sell_count=int(sell_counts[idx]),
                    avg_cash=float(cash_sum[idx] / denom),
                    avg_position_value=float((port_sum[idx] - cash_sum[idx]) / denom),
                    avg_pnl=float(pnl_sum[idx] / denom),
                    net_flow=float((buy_flow[idx] - sell_flow[idx]) / denom),
                    avg_risk=float(risk_sum[idx] / denom),
                )
            )
        return SegmentStats(
            styles=styles,
            overall_active=int(active_mask.sum()),
            overall_buy=int(buy_mask.sum()),
            overall_sell=int(sell_mask.sum()),
            avg_cash=float(self.cash.mean()),
            avg_portfolio_value=float(portfolio.mean()),
            net_flow=float(buy_notional.sum() - sell_notional.sum()),
            average_risk=float(self.risk.mean()),
            sector_heat=self._sector_heat((self.prices - self.prev_close) / np.maximum(self.prev_close, 1e-6)).tolist(),
        )

    def _market_frame(self) -> MarketFrame:
        returns = (self.prices - self.prev_close) / np.maximum(self.prev_close, 1e-6)
        return MarketFrame(
            run_id=self.run_id,
            step_index=self.step_index,
            market_index=float(np.mean(self.prices / np.maximum(self.index_base_prices, 1e-6)) * 100.0),
            total_volume=int(self.volume.sum()),
            total_turnover=float(self.turnover.sum()),
            breadth_up=int(np.sum(returns > 0)),
            breadth_down=int(np.sum(returns < 0)),
            limit_up=int(np.sum(returns >= 0.099)),
            limit_down=int(np.sum(returns <= -0.099)),
            avg_volatility=float(np.mean(self.volatility)),
            sentiment_index=float(np.mean(self.sentiment)),
            manipulator_activity=float(np.mean(self.manipulator_buy_pressure + self.manipulator_sell_pressure)),
            sector_heat=self._sector_heat(returns).tolist(),
            running=self.running,
            paused=self.paused,
            step_seconds=self.config.step_seconds,
        )

    def _snapshot(self, status: str, trade_tape: Optional[List[TradeTapeItem]] = None) -> SnapshotFrame:
        self.last_market_frame = self._market_frame()
        if not hasattr(self, "segment_stats"):
            zeros = np.zeros(self._investor_count, dtype=bool)
            self.segment_stats = self._build_segment_stats(
                zeros,
                zeros,
                zeros,
                np.zeros(self._investor_count, dtype=np.float32),
                np.zeros(self._investor_count, dtype=np.float32),
            )
        frame = SnapshotFrame(
            run_id=self.run_id,
            step_index=self.step_index,
            status=status,  # type: ignore[arg-type]
            market_frame=self.last_market_frame,
            stock_delta=[self._stock_state(stock_id) for stock_id in range(self._stock_count)],
            orderbook_delta={str(self.stock_codes[stock_id]): self._order_book(stock_id) for stock_id in range(self._stock_count)},
            trade_tape=trade_tape or [],
            segment_stats=self.segment_stats,
            manipulator_state=self.manipulator_state.model_copy(deep=True),
            recent_events=[event.model_copy(deep=True) for event in self.pending_events[-8:]],
        )
        return frame

    def _generate_event(self) -> Optional[ScenarioEvent]:
        if self.rng.random() > self.config.event_probability:
            return None
        event_type = str(self.rng.choice(["业绩超预期", "政策冲击", "行业轮动", "流动性波动", "谣言异动"]))
        sector_id = int(self.rng.integers(0, self._sector_count))
        sector = self.config.sectors[sector_id]
        if event_type == "行业轮动":
            magnitude = float(self.rng.uniform(0.015, 0.045))
        elif event_type == "政策冲击":
            magnitude = float(self.rng.uniform(-0.035, 0.035))
        elif event_type == "流动性波动":
            magnitude = float(self.rng.uniform(0.01, 0.03))
        elif event_type == "谣言异动":
            magnitude = float(self.rng.uniform(-0.04, 0.04))
        else:
            magnitude = float(self.rng.uniform(-0.03, 0.05))
        stocks = np.flatnonzero(self.sector_ids == sector_id)
        target_stock_ids = self.rng.choice(stocks, size=min(3, stocks.size), replace=False).tolist()
        return ScenarioEvent(
            event_type=event_type,
            title=f"{event_type} / {sector}",
            target_sector=sector,
            target_stocks=[str(self.stock_codes[idx]) for idx in target_stock_ids],
            magnitude=magnitude,
            description=f"{event_type} 作用于 {sector}",
            remaining_steps=int(self.rng.integers(5, 18)),
        )

    def _apply_event(self, event: ScenarioEvent) -> None:
        if event.target_sector not in self.config.sectors:
            return
        sector_id = self.config.sectors.index(event.target_sector)
        mask = self.sector_ids == sector_id
        if event.event_type == "行业轮动":
            self.sector_shock[sector_id] += event.magnitude
            self.market_sentiment[sector_id] += event.magnitude * 0.8
        elif event.event_type == "政策冲击":
            self.sector_shock[sector_id] += event.magnitude
        elif event.event_type == "流动性波动":
            self.market_activity[sector_id] += event.magnitude
            self.depth[mask] *= 1.0 + event.magnitude * 0.12
        elif event.event_type == "谣言异动":
            self.sector_shock[sector_id] += event.magnitude * 1.2
        else:
            self.sector_shock[sector_id] += event.magnitude * 0.7
        self.stock_event_signal[mask] += event.magnitude * 0.55
        self.manipulated[mask] |= np.abs(event.magnitude) > 0.02
        self.pending_events.append(event)

    def _tick_events(self) -> None:
        self.sector_shock *= 0.96
        self.market_sentiment *= 0.98
        self.market_activity *= 0.95
        self.stock_event_signal *= 0.95
        for event in list(self.pending_events):
            event.remaining_steps -= 1
        self.pending_events = [event for event in self.pending_events if event.remaining_steps > 0]

    def _tick_bursts(self) -> None:
        kept: List[ManipulatorBurst] = []
        for burst in self._bursts:
            if burst.remaining_steps <= 0:
                continue
            if burst.action_type == "pump":
                self.manipulator_buy_pressure[burst.stock_ids] += burst.strength * 0.20
            elif burst.action_type == "support":
                self.manipulator_buy_pressure[burst.stock_ids] += burst.strength * 0.10
            elif burst.action_type == "dump":
                self.manipulator_sell_pressure[burst.stock_ids] += burst.strength * 0.18
            elif burst.action_type == "wash":
                self.manipulator_buy_pressure[burst.stock_ids] += burst.strength * 0.06
                self.manipulator_sell_pressure[burst.stock_ids] += burst.strength * 0.06
            elif burst.action_type == "split":
                self.manipulator_buy_pressure[burst.stock_ids] += burst.strength * 0.03
                self.manipulator_sell_pressure[burst.stock_ids] += burst.strength * 0.03
            elif burst.action_type == "shock":
                self.stock_event_signal[burst.stock_ids] += burst.strength * 0.08
            burst.remaining_steps -= 1
            if burst.remaining_steps > 0:
                kept.append(burst)
        self._bursts = kept

    def _trade_tape(self, net_qty: np.ndarray, price_change: np.ndarray) -> List[TradeTapeItem]:
        tape: List[TradeTapeItem] = []
        for stock_id in np.argsort(np.abs(net_qty))[::-1][: min(8, self._stock_count)]:
            qty = int(abs(net_qty[stock_id]))
            if qty <= 0:
                continue
            tape.append(
                TradeTapeItem(
                    stock_code=str(self.stock_codes[stock_id]),
                    side="buy" if net_qty[stock_id] >= 0 else "sell",
                    quantity=qty,
                    price=float(self.prices[stock_id]),
                    notional=float(qty * self.prices[stock_id]),
                    impact=float(price_change[stock_id]),
                    note="庄家" if self.manipulated[stock_id] else "流向",
                )
            )
        return tape

    def apply_manipulator_action(self, request: ManipulatorActionRequest) -> ScenarioEvent:
        target_ids: List[int] = []
        for code in request.target_stocks:
            match = np.flatnonzero(self.stock_codes == code)
            if match.size:
                target_ids.append(int(match[0]))
        if not target_ids and request.target_sector in self.config.sectors:
            target_ids = np.flatnonzero(self.sector_ids == self.config.sectors.index(request.target_sector)).tolist()
        if not target_ids:
            target_ids = [int(self.rng.integers(0, self._stock_count))]
        stock_ids = np.array(target_ids, dtype=np.int32)
        sector_id = self.config.sectors.index(request.target_sector) if request.target_sector in self.config.sectors else None
        burst = ManipulatorBurst(
            action_type=request.action_type,
            stock_ids=stock_ids,
            sector_id=sector_id,
            strength=float(request.strength),
            remaining_steps=int(request.duration_steps),
            stealth=float(request.stealth),
            note=request.note,
        )
        self._bursts.append(burst)
        self.manipulator_state.mode = request.action_type
        self.manipulator_state.target_stocks = [str(self.stock_codes[idx]) for idx in stock_ids.tolist()]
        self.manipulator_state.target_sector = request.target_sector
        self.manipulator_state.active_until_step = self.step_index + request.duration_steps
        self.manipulator_state.stealth = request.stealth
        self.manipulator_state.last_action = request.action_type
        self.manipulator_state.last_note = request.note
        self.manipulator_state.intensity = request.strength

        if request.action_type == "pump":
            self.manipulator_buy_pressure[stock_ids] += request.strength * 1.2
            self.manipulator_state.budget_remaining = max(0.0, self.manipulator_state.budget_remaining - request.strength * 5_000_000)
        elif request.action_type == "support":
            self.manipulator_buy_pressure[stock_ids] += request.strength * 0.8
            self.manipulator_state.budget_remaining = max(0.0, self.manipulator_state.budget_remaining - request.strength * 2_500_000)
        elif request.action_type == "dump":
            self.manipulator_sell_pressure[stock_ids] += request.strength * 1.2
            self.manipulator_state.budget_remaining = max(0.0, self.manipulator_state.budget_remaining - request.strength * 1_500_000)
        elif request.action_type == "wash":
            self.manipulator_buy_pressure[stock_ids] += request.strength * 0.7
            self.manipulator_sell_pressure[stock_ids] += request.strength * 0.7
            self.manipulator_state.budget_remaining = max(0.0, self.manipulator_state.budget_remaining - request.strength * 1_000_000)
        elif request.action_type == "split":
            self.manipulator_buy_pressure[stock_ids] += request.strength * 0.25
            self.manipulator_sell_pressure[stock_ids] += request.strength * 0.20
            self.manipulator_state.stealth = min(1.0, self.manipulator_state.stealth + 0.08)
            self.manipulator_state.budget_remaining = max(0.0, self.manipulator_state.budget_remaining - request.strength * 750_000)
        elif request.action_type == "shock":
            self.stock_event_signal[stock_ids] += request.strength * 1.5
            self.manipulator_state.budget_remaining = max(0.0, self.manipulator_state.budget_remaining - request.strength * 2_000_000)
        self.manipulated[stock_ids] = True
        self.manipulator_state.inventory_by_stock = {
            str(self.stock_codes[idx]): int(max(0.0, self.manipulator_buy_pressure[idx] - self.manipulator_sell_pressure[idx]) * 1_000)
            for idx in stock_ids.tolist()
        }
        event = ScenarioEvent(
            event_type=f"manipulation_{request.action_type}",
            title=f"庄家 {request.action_type}",
            target_sector=request.target_sector,
            target_stocks=[str(self.stock_codes[idx]) for idx in stock_ids.tolist()],
            magnitude=float(request.strength),
            description=request.note or f"{request.action_type} 作用于 {len(stock_ids)} 只股票",
            remaining_steps=int(request.duration_steps),
        )
        self.pending_events.append(event)
        return event

    def inject_direct_event(
        self,
        event_type: str,
        target_sector: str | None = None,
        magnitude: float | None = None,
    ) -> dict[str, Any]:
        """Directly inject a market event (used by Director agent)."""
        if target_sector is None or target_sector not in self.config.sectors:
            sector_id = int(self.rng.integers(0, self._sector_count))
            target_sector = self.config.sectors[sector_id]
        else:
            sector_id = self.config.sectors.index(target_sector)

        if magnitude is None:
            if event_type == "行业轮动":
                magnitude = float(self.rng.uniform(0.015, 0.045))
            elif event_type == "政策冲击":
                magnitude = float(self.rng.uniform(-0.035, 0.035))
            elif event_type == "流动性波动":
                magnitude = float(self.rng.uniform(0.01, 0.03))
            elif event_type == "谣言异动":
                magnitude = float(self.rng.uniform(-0.04, 0.04))
            else:
                magnitude = float(self.rng.uniform(-0.03, 0.05))

        stocks = np.flatnonzero(self.sector_ids == sector_id)
        target_stock_ids = self.rng.choice(stocks, size=min(3, stocks.size), replace=False).tolist()

        event = ScenarioEvent(
            event_type=event_type,
            title=f"{event_type} / {target_sector}",
            target_sector=target_sector,
            target_stocks=[str(self.stock_codes[idx]) for idx in target_stock_ids],
            magnitude=magnitude,
            description=f"{event_type} 作用于 {target_sector}",
            remaining_steps=int(self.rng.integers(5, 18)),
        )
        self._apply_event(event)
        return {
            "event": event.model_dump(mode="json"),
            "target_sector": target_sector,
            "magnitude": magnitude,
            "affected_stocks": [str(self.stock_codes[idx]) for idx in target_stock_ids],
        }

    def adjust_conditions(
        self,
        sector_bias: dict[str, float] | None = None,
        volatility_mult: float = 1.0,
        momentum_shift: float = 0.0,
    ) -> dict[str, Any]:
        """Adjust market conditions (used by Director agent)."""
        changes: list[str] = []
        if sector_bias is not None:
            for sector_name, bias in sector_bias.items():
                if sector_name in self.config.sectors:
                    sid = self.config.sectors.index(sector_name)
                    self.sector_shock[sid] += bias
                    changes.append(f"{sector_name} 偏移 {bias:+.4f}")

        if volatility_mult != 1.0:
            self.volatility *= volatility_mult
            changes.append(f"波动率倍率 {volatility_mult}")

        if momentum_shift != 0.0:
            self.momentum += momentum_shift
            changes.append(f"动量偏移 {momentum_shift:+}")

        return {"applied": True, "changes": changes}

    def _update_investors(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        styles = self._style_arrays()
        stock = self.favorite_stock
        price = self.prices[stock]
        value_gap = (self.fundamental_values[stock] - price) / np.maximum(self.fundamental_values[stock], 1e-6)
        style = self.style_id
        score = (
            styles["bias"][style]
            + styles["momentum_weight"][style] * self.momentum[stock]
            + styles["value_weight"][style] * value_gap
            + self.sector_shock[self.sector_ids[stock]] * 0.90
            + self.stock_event_signal[stock] * 0.80
            + (self.manipulator_buy_pressure[stock] - self.manipulator_sell_pressure[stock]) * 0.40
            - styles["volatility_penalty"][style] * self.volatility[stock]
            + self.rng.normal(0, styles["noise"][style], size=self._investor_count)
        )
        activity_prob = styles["base_activity"][style] + np.abs(self.momentum[stock]) * 0.45 + np.abs(self.stock_event_signal[stock]) * 0.55
        activity_prob *= 1.0 - np.minimum(self.cooldown, 5).astype(np.float32) * 0.12
        activity_prob = np.clip(activity_prob, 0.001, self.config.max_active_fraction)
        active = self.rng.random(self._investor_count) < activity_prob
        if int(active.sum()) > self.config.max_active_orders:
            active_idx = np.flatnonzero(active)
            chosen = self.rng.choice(active_idx, size=self.config.max_active_orders, replace=False)
            active[:] = False
            active[chosen] = True
        active_idx = np.flatnonzero(active)
        buy = np.zeros(self._investor_count, dtype=bool)
        sell = np.zeros(self._investor_count, dtype=bool)
        buy_qty = np.zeros(self._investor_count, dtype=np.int32)
        sell_qty = np.zeros(self._investor_count, dtype=np.int32)
        buy_notional = np.zeros(self._investor_count, dtype=np.float32)
        sell_notional = np.zeros(self._investor_count, dtype=np.float32)
        if active_idx.size == 0:
            self.active_mask = active
            return active, buy, sell, buy_qty, sell_qty, buy_notional, sell_notional
        active_style = style[active_idx]
        current_stock = self.holding_stock[active_idx]
        hold_mask = current_stock >= 0
        hold_return = np.zeros(active_idx.size, dtype=np.float32)
        if np.any(hold_mask):
            hold_return[hold_mask] = (self.prices[current_stock[hold_mask]] - self.entry_price[active_idx[hold_mask]]) / np.maximum(self.entry_price[active_idx[hold_mask]], 1e-6)
        buy_signal = score[active_idx] > styles["buy_threshold"][active_style]
        sell_signal = hold_mask & (
            (score[active_idx] < styles["sell_threshold"][active_style])
            | (hold_return <= -self.stop_loss[active_idx])
            | (hold_return >= self.take_profit[active_idx])
        )
        buy_signal &= ~sell_signal

        sell_idx = active_idx[sell_signal]
        if sell_idx.size:
            q = np.maximum(1, np.floor(self.shares[sell_idx].astype(np.float32) * np.clip(styles["sell_fraction"][self.style_id[sell_idx]] + np.clip(-score[sell_idx], 0.0, 1.5) * 0.3, 0.15, 1.0)).astype(np.int32))
            q = np.minimum(q, self.shares[sell_idx])
            sold_stock = self.holding_stock[sell_idx]
            proceeds = q.astype(np.float32) * self.prices[sold_stock]
            self.cash[sell_idx] += proceeds
            sell_notional[sell_idx] = proceeds
            self.shares[sell_idx] -= q
            closed = self.shares[sell_idx] <= 0
            if np.any(closed):
                closed_idx = sell_idx[closed]
                self.holding_stock[closed_idx] = -1
                self.entry_price[closed_idx] = 0.0
                self.shares[closed_idx] = 0
            sell[sell_idx] = True
            sell_qty[sell_idx] = q
            self.cooldown[sell_idx] = np.maximum(self.cooldown[sell_idx], styles["cooldown"][self.style_id[sell_idx]])
            self.last_trade_step[sell_idx] = self.step_index

        buy_idx = active_idx[buy_signal]
        if buy_idx.size:
            buy_stock = stock[buy_idx]
            buy_fraction = np.clip(
                styles["allocation"][self.style_id[buy_idx]]
                * (0.8 + self.risk[buy_idx] * 0.45)
                * (1.0 + np.clip(score[buy_idx], 0.0, 1.8) * 0.45),
                0.01,
                0.60,
            )
            desired_cash = self.cash[buy_idx] * buy_fraction
            q = np.floor(desired_cash / np.maximum(self.prices[buy_stock], 1e-6)).astype(np.int32)
            q = np.maximum(q, 1)
            q = np.minimum(q, np.floor(self.cash[buy_idx] / np.maximum(self.prices[buy_stock], 1e-6)).astype(np.int32))
            valid = q > 0
            if np.any(valid):
                buy_idx = buy_idx[valid]
                buy_stock = buy_stock[valid]
                q = q[valid]
                spend = q.astype(np.float32) * self.prices[buy_stock]
                self.cash[buy_idx] -= spend
                buy_notional[buy_idx] = spend
                same_stock = self.holding_stock[buy_idx] == buy_stock
                if np.any(~same_stock):
                    new_idx = buy_idx[~same_stock]
                    new_stock = buy_stock[~same_stock]
                    self.holding_stock[new_idx] = new_stock
                    self.entry_price[new_idx] = self.prices[new_stock]
                if np.any(same_stock):
                    same_idx = buy_idx[same_stock]
                    same_stock_ids = buy_stock[same_stock]
                    prev_qty = self.shares[same_idx]
                    weighted = (
                        self.entry_price[same_idx] * prev_qty.astype(np.float32)
                        + self.prices[same_stock_ids] * q[same_stock].astype(np.float32)
                    ) / np.maximum((prev_qty + q[same_stock]).astype(np.float32), 1.0)
                    self.entry_price[same_idx] = weighted
                self.shares[buy_idx] += q
                buy[buy_idx] = True
                buy_qty[buy_idx] = q
                self.cooldown[buy_idx] = np.maximum(self.cooldown[buy_idx], styles["cooldown"][self.style_id[buy_idx]])
                self.last_trade_step[buy_idx] = self.step_index

        self.active_mask = active
        return active, buy, sell, buy_qty, sell_qty, buy_notional, sell_notional

    def step(self) -> SnapshotFrame:
        self.step_index += 1
        self.running = True
        self.paused = False
        if (self.step_index - self.day_anchor_step) >= self.session_length:
            self.index_base_prices = self.prices.copy()
            self.prev_close = self.prices.copy()
            self.open_prices = self.prices.copy()
            self.high_prices = self.prices.copy()
            self.low_prices = self.prices.copy()
            self.volume[:] = 0
            self.turnover[:] = 0.0
            self.day_anchor_step = self.step_index
        self._tick_events()
        if self.rng.random() < self.config.event_probability or self.step_index % 37 == 0:
            event = self._generate_event()
            if event is not None:
                self._apply_event(event)
        self._tick_bursts()
        self.cooldown = np.maximum(self.cooldown - 1, 0)
        active, buy, sell, buy_qty, sell_qty, buy_notional, sell_notional = self._update_investors()
        buy_qty_by_stock = np.bincount(self.favorite_stock[buy], weights=buy_qty[buy].astype(np.float64), minlength=self._stock_count) if buy.any() else np.zeros(self._stock_count)
        sell_qty_by_stock = np.bincount(self.favorite_stock[sell], weights=sell_qty[sell].astype(np.float64), minlength=self._stock_count) if sell.any() else np.zeros(self._stock_count)
        buy_qty_by_stock += self.manipulator_buy_pressure
        sell_qty_by_stock += self.manipulator_sell_pressure
        net_qty = buy_qty_by_stock - sell_qty_by_stock
        flow_impact = net_qty / np.maximum(self.depth, 1.0)
        sector_effect = self.sector_shock[self.sector_ids]
        event_effect = self.stock_event_signal
        manip_effect = self.manipulator_buy_pressure - self.manipulator_sell_pressure
        noise = self.rng.normal(0, self.volatility * 0.2 + 0.0015, size=self._stock_count).astype(np.float32)
        change = 0.0012 * sector_effect + 0.0060 * flow_impact + 0.0035 * event_effect + 0.0100 * manip_effect + noise
        change = np.clip(change, -0.10, 0.10).astype(np.float32)
        self.prices = np.maximum(self.config.min_price, self.prices * (1.0 + change.astype(np.float32)))
        self.high_prices = np.maximum(self.high_prices, self.prices)
        self.low_prices = np.minimum(self.low_prices, self.prices)
        self.volume += buy_qty_by_stock.astype(np.int64) + sell_qty_by_stock.astype(np.int64)
        self.turnover += (buy_qty_by_stock + sell_qty_by_stock) * self.prices.astype(np.float64)
        self.momentum = 0.90 * self.momentum + 0.10 * change.astype(np.float32)
        self.volatility = np.clip(0.90 * self.volatility + 0.10 * np.abs(change.astype(np.float32)), 0.005, 0.75)
        self.sentiment = np.clip(0.92 * self.sentiment + 0.08 * np.tanh(net_qty / np.maximum(self.depth, 1.0)).astype(np.float32), -1.5, 1.5)
        self.order_imbalance = np.clip(net_qty / np.maximum(buy_qty_by_stock + sell_qty_by_stock + 1.0, 1.0), -1.0, 1.0).astype(np.float32)
        self.manipulated = np.abs(manip_effect) > 0.05
        self.buy_pressure = buy_qty_by_stock.astype(np.int64)
        self.sell_pressure = sell_qty_by_stock.astype(np.int64)
        self.last_trade_qty = (buy_qty_by_stock + sell_qty_by_stock).astype(np.int64)
        self.last_trade_side = np.sign(net_qty).astype(np.int8)
        self.stock_event_signal *= 0.92
        self.manipulator_buy_pressure = np.clip(self.manipulator_buy_pressure * 0.88, 0.0, 6.0).astype(np.float32)
        self.manipulator_sell_pressure = np.clip(self.manipulator_sell_pressure * 0.88, 0.0, 6.0).astype(np.float32)
        self.market_activity *= 0.95
        self.total_volume = int(self.volume.sum())
        self.total_turnover = float(self.turnover.sum())
        self.segment_stats = self._build_segment_stats(active, buy, sell, buy_notional, sell_notional)
        self.last_market_frame = self._market_frame()
        price_change = (self.prices - self.prev_close) / np.maximum(self.prev_close, 1e-6)
        tape = self._trade_tape(net_qty, price_change)
        snapshot = self._snapshot(status="running", trade_tape=tape)
        self.replay_store.append_frame(self.run_id, snapshot)
        return snapshot

    def step_many(self, steps: int) -> SnapshotFrame:
        frame = None
        for _ in range(steps):
            frame = self.step()
        assert frame is not None
        return frame

    def export_current_state(self) -> SnapshotFrame:
        return self._snapshot(status="running" if self.running else "idle")
