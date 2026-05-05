"""两个 AI 的自主循环：每 N tick 触发一次 advisor / director。"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional

from market_agent.advisor.node import advisor_decide
from market_agent.advisor.portfolio import portfolio
from market_agent.director.budget import apply_phase_cost, decay_stealth
from market_agent.director.node import (
    director_generate_playbook,
    director_generate_rumor,
)
from market_agent.director.opponent_sensing import (
    choose_target_sector,
    read_opponent_signals,
)
from market_agent.director.playbook import advance_phase, phase_to_action
from market_models import (
    AdvisorDecision,
    ManipulatorActionRequest,
    NewsItem,
    Playbook,
)


class AgentLoop:
    ADVISOR_INTERVAL = 80  # 从 20 改为 80 (约 10 秒)
    DIRECTOR_INTERVAL = 120  # 从 36 改为 120 (约 15 秒)
    RUMOR_INTERVAL = 100  # 从 30 改为 100 (约 12.5 秒)

    def __init__(self, hub_provider: Callable[[], Any]) -> None:
        self._hub_provider = hub_provider
        self._last_advisor_tick = -999
        self._last_director_tick = -999
        self._last_rumor_tick = -999
        self._recent_styles: list[str] = []
        self._running = False
        self._task: Optional[asyncio.Task[None]] = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._run())

    def stop(self) -> None:
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()

    def reset_counters(self) -> None:
        self._last_advisor_tick = -999
        self._last_director_tick = -999
        self._last_rumor_tick = -999
        self._recent_styles.clear()

    # ── 对外只读视图 ──────────────────────────────────────

    def recent_activity(self) -> dict[str, Any]:
        return {
            "last_advisor_tick": self._last_advisor_tick,
            "last_director_tick": self._last_director_tick,
            "recent_styles": self._recent_styles[-5:],
        }

    # ── 主循环 ────────────────────────────────────────────

    async def _run(self) -> None:
        while self._running:
            await asyncio.sleep(0.4)
            try:
                hub = self._hub_provider()
                if not hub or not hub.simulation.running or hub.simulation.paused:
                    continue
                tick = hub.simulation.step_index
                # tick 被重置（reset/start 清零）→ 同步清空计数器，避免永远触发不了
                if tick < self._last_advisor_tick or tick < self._last_director_tick:
                    self.reset_counters()
                # advisor
                if tick - self._last_advisor_tick >= self.ADVISOR_INTERVAL:
                    self._last_advisor_tick = tick
                    asyncio.create_task(self._run_advisor(hub, tick))
                # director playbook
                if tick - self._last_director_tick >= self.DIRECTOR_INTERVAL:
                    self._last_director_tick = tick
                    asyncio.create_task(self._run_director(hub, tick))
                # director rumor (mid-phase)
                if tick - self._last_rumor_tick >= self.RUMOR_INTERVAL:
                    self._last_rumor_tick = tick
                    asyncio.create_task(self._run_rumor(hub, tick))
            except Exception as exc:
                print(f"[AgentLoop error] {exc}")

    # ── Advisor 触发 ──────────────────────────────────────

    async def _run_advisor(self, hub: Any, tick: int) -> None:
        try:
            market = self._build_market(hub)
            self._sync_portfolio_prices(hub, market)
            port_snap = portfolio.snapshot()
            news_feed_snap = [n.model_dump(mode="json") for n in portfolio.news_feed[-10:]]
            active_pb = portfolio.active_playbook()
            active_pb_dict = active_pb.model_dump(mode="json") if active_pb else None
            decision = await advisor_decide(
                step=tick,
                market=market,
                portfolio_snap=port_snap,
                news_feed=news_feed_snap,
                active_playbook=active_pb_dict,
                user_hint=portfolio.account.user_hint,
                recent_decisions=portfolio.advisor_decisions[-8:],
            )
            self._execute_decision(hub, decision, market)
            portfolio.push_decision(decision)
            portfolio.mark_equity(tick)
            await self._broadcast_advisor(hub, decision)
        except Exception as exc:
            print(f"[advisor tick] {exc}")

    def _execute_decision(self, hub: Any, decision: AdvisorDecision, market: dict[str, Any]) -> None:
        if decision.decision == "hold":
            return
        if not decision.code:
            return
        price_map = {s["code"]: float(s["price"]) for s in market.get("stocks", [])}
        name_map = {s["code"]: s.get("name", s["code"]) for s in market.get("stocks", [])}
        sector_map = {s["code"]: s.get("sector", "") for s in market.get("stocks", [])}
        # 规范化 code：LLM 可能返回"科技 04" 带空格，系统存的是"科技04"
        raw_code = decision.code
        normalized = raw_code.replace(" ", "").replace("　", "")
        if normalized not in price_map:
            # 再尝试按 name 匹配
            for code, name in name_map.items():
                if raw_code.replace(" ", "") == name.replace(" ", ""):
                    normalized = code
                    break
        if normalized not in price_map:
            return
        decision.code = normalized
        price = price_map[normalized]
        qty = int(decision.qty or 0)
        if qty <= 0 and decision.decision == "buy":
            qty = max(1, int(portfolio.account.cash * 0.20 / max(price, 0.01)))
        if decision.decision == "buy":
            portfolio.buy(
                step=hub.simulation.step_index,
                code=normalized,
                qty=qty,
                price=price,
                name=name_map.get(normalized, normalized),
                sector=sector_map.get(normalized, ""),
                reason=decision.reasoning,
                source="advisor",
            )
        elif decision.decision in {"sell", "reduce", "close"}:
            pos = portfolio.account.positions.get(normalized)
            if pos is None:
                return
            if decision.decision == "close":
                qty = pos.shares
            elif decision.decision == "reduce":
                qty = qty if qty > 0 else max(1, pos.shares // 2)
            else:
                qty = qty if qty > 0 else pos.shares
            portfolio.sell(
                step=hub.simulation.step_index,
                code=normalized,
                qty=qty,
                price=price,
                reason=decision.reasoning,
                source="advisor",
            )

    async def _broadcast_advisor(self, hub: Any, decision: AdvisorDecision) -> None:
        msg = {
            "type": "advisor_update",
            "decision": decision.model_dump(mode="json"),
            "portfolio": portfolio.snapshot(),
        }
        await _broadcast_to_market_ws(hub, msg)

    # ── Director 触发 ─────────────────────────────────────

    async def _run_director(self, hub: Any, tick: int) -> None:
        try:
            market = self._build_market(hub)
            active = portfolio.active_playbook()
            if active is None:
                await self._generate_new_playbook(hub, tick, market)
            else:
                self._execute_phase(hub, tick, active)
        except Exception as exc:
            print(f"[director tick] {exc}")

    async def _generate_new_playbook(self, hub: Any, tick: int, market: dict[str, Any]) -> None:
        port_snap = portfolio.snapshot()
        opponent = read_opponent_signals(port_snap, market.get("segments", []))
        candidates = sorted(
            market.get("stocks", []),
            key=lambda s: abs(float(s.get("change", 0))) + abs(float(s.get("order_bias", 0))) * 0.1,
            reverse=True,
        )[:20]
        budget = max(1e8, float(hub.simulation.manipulator_state.budget_remaining) * 0.35)
        pb, news = await director_generate_playbook(
            step=tick,
            market=market,
            opponent=opponent,
            candidates=candidates,
            recent_styles=self._recent_styles,
            total_budget=budget,
        )
        portfolio.push_playbook(pb)
        style_tag = _infer_style_from_phases(pb)
        if style_tag:
            self._recent_styles.append(style_tag)
            if len(self._recent_styles) > 10:
                self._recent_styles = self._recent_styles[-10:]
        if news is not None:
            portfolio.push_news(news)
            self._inject_news_effect(hub, news, market)
        # 立即执行首个 phase 的动作
        self._execute_phase(hub, tick, pb)
        await _broadcast_to_market_ws(hub, {
            "type": "director_playbook",
            "playbook": pb.model_dump(mode="json"),
            "new_news": news.model_dump(mode="json") if news else None,
        })

    def _execute_phase(self, hub: Any, tick: int, pb: Playbook) -> None:
        phases = pb.phases
        if not phases or pb.current_phase_idx >= len(phases):
            pb.status = "completed"
            return
        phase = phases[pb.current_phase_idx]
        action = phase_to_action(phase)
        strength = float(action["strength"])
        duration = int(action["duration"])
        stealth = float(action["stealth"])
        request = ManipulatorActionRequest(
            action_type=action["action_type"],  # type: ignore[arg-type]
            target_stocks=pb.target_stocks[:4],
            target_sector=pb.target_sector,
            strength=strength,
            duration_steps=duration,
            stealth=stealth,
            note=f"剧本 #{pb.id[:6]} 阶段 {phase.name}",
        )
        try:
            event = hub.simulation.apply_manipulator_action(request)
            cost = _estimate_action_cost(action["action_type"], strength)
            apply_phase_cost(pb, cost)
            decay_stealth(pb, phase.name)
            advance_phase(pb, tick)
        except Exception as exc:
            print(f"[director execute] {exc}")

    async def _run_rumor(self, hub: Any, tick: int) -> None:
        active = portfolio.active_playbook()
        if active is None or not active.phases:
            return
        phase = active.phases[min(active.current_phase_idx, len(active.phases) - 1)]
        market = self._build_market(hub)
        brief = f"指数 {market.get('market_index',0):.2f}，板块 {active.target_sector or '无'}"
        news = await director_generate_rumor(tick, active.target_sector, phase.name, brief)
        portfolio.push_news(news)
        self._inject_news_effect(hub, news, market)
        await _broadcast_to_market_ws(hub, {
            "type": "director_rumor",
            "news": news.model_dump(mode="json"),
        })

    def _inject_news_effect(self, hub: Any, news: NewsItem, market: dict[str, Any]) -> None:
        """把新闻的情绪注入到 sector_shock/stock_event_signal。"""
        try:
            sectors = hub.simulation.config.sectors
            magnitude = news.sentiment * (news.impact_magnitude or 0.02)
            if news.target_sector and news.target_sector in sectors:
                sid = sectors.index(news.target_sector)
                hub.simulation.sector_shock[sid] += magnitude
            import numpy as np
            if news.target_stocks:
                for code in news.target_stocks:
                    idx = np.flatnonzero(hub.simulation.stock_codes == code)
                    if idx.size:
                        hub.simulation.stock_event_signal[int(idx[0])] += magnitude * 1.5
        except Exception as exc:
            print(f"[news inject] {exc}")

    # ── market / portfolio helpers ────────────────────────

    def _build_market(self, hub: Any) -> dict[str, Any]:
        snapshot = hub.simulation.export_current_state()
        mf = snapshot.market_frame
        stocks = [hub._stock_payload(s) for s in snapshot.stock_delta]
        sorted_by_change = sorted(stocks, key=lambda s: s.get("change", 0), reverse=True)
        return {
            "tick": int(snapshot.step_index),
            "market_index": round(float(mf.market_index), 2),
            "breadth_up": int(mf.breadth_up),
            "breadth_down": int(mf.breadth_down),
            "avg_volatility": round(float(mf.avg_volatility), 4),
            "sectors": list(hub.simulation.config.sectors),
            "sector_heat": list(mf.sector_heat),
            "stocks": stocks,
            "top_gainers": sorted_by_change[:5],
            "top_losers": sorted(stocks, key=lambda s: s.get("change", 0))[:5],
            "top_flow": sorted(stocks, key=lambda s: s.get("flow", 0), reverse=True)[:5],
            "segments": hub._segments_payload(snapshot.segment_stats),
        }

    def _sync_portfolio_prices(self, hub: Any, market: dict[str, Any]) -> None:
        price_map = {s["code"]: float(s["price"]) for s in market.get("stocks", [])}
        name_map = {s["code"]: s.get("name", s["code"]) for s in market.get("stocks", [])}
        sector_map = {s["code"]: s.get("sector", "") for s in market.get("stocks", [])}
        portfolio.refresh_prices(price_map, name_map, sector_map)


def _estimate_action_cost(action_type: str, strength: float) -> float:
    table = {
        "pump": 5_000_000.0,
        "support": 2_500_000.0,
        "dump": 1_500_000.0,
        "wash": 1_000_000.0,
        "split": 750_000.0,
        "shock": 2_000_000.0,
    }
    return table.get(action_type, 1_000_000.0) * strength


def _infer_style_from_phases(pb: Playbook) -> str | None:
    if not pb.phases:
        return None
    first = pb.phases[0]
    if first.name == "accumulate" and first.remaining_steps >= 60:
        return "stealth"
    if len(pb.phases) == 4:
        return "ambush"
    pump_phase = next((p for p in pb.phases if p.name == "pump"), None)
    if pump_phase and pump_phase.target_change >= 0.07:
        return "aggressive"
    return "balanced"


async def _broadcast_to_market_ws(hub: Any, msg: dict[str, Any]) -> None:
    stale = []
    for conn in list(hub.connections):
        try:
            await conn.websocket.send_json(msg)
        except Exception:
            stale.append(conn)
    for conn in stale:
        try:
            await hub.unregister(conn)
        except Exception:
            pass
