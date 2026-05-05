"""用户虚拟账户 - 全局单例。顾问 AI 代客下单、维护持仓、盈亏。"""
from __future__ import annotations

import threading
from typing import Any

from market_models import (
    AdvisorDecision,
    EquityPoint,
    NewsItem,
    Playbook,
    Position,
    Trade,
    UserAccount,
)


class PortfolioManager:
    """全局账户状态 + 决策流 + 剧本 + 新闻流。线程安全。"""

    def __init__(self, initial_cash: float = 1_000_000.0) -> None:
        self._lock = threading.RLock()
        self.account = UserAccount(initial_cash=initial_cash, cash=initial_cash)
        self.advisor_decisions: list[AdvisorDecision] = []
        self.director_playbooks: list[Playbook] = []
        self.news_feed: list[NewsItem] = []
        self.advisor_messages: list[dict[str, Any]] = []
        self.director_messages: list[dict[str, Any]] = []

    # ── 账户操作 ──────────────────────────────────────────

    def reset(self, initial_cash: float = 1_000_000.0) -> None:
        with self._lock:
            self.account = UserAccount(initial_cash=initial_cash, cash=initial_cash)
            self.advisor_decisions.clear()
            self.director_playbooks.clear()
            self.news_feed.clear()
            self.advisor_messages.clear()
            self.director_messages.clear()

    def refresh_prices(self, price_map: dict[str, float], name_map: dict[str, str], sector_map: dict[str, str]) -> None:
        with self._lock:
            for code, pos in self.account.positions.items():
                if code in price_map:
                    pos.last_price = float(price_map[code])
                    if not pos.name and code in name_map:
                        pos.name = name_map[code]
                    if not pos.sector and code in sector_map:
                        pos.sector = sector_map[code]

    def mark_equity(self, step: int) -> float:
        with self._lock:
            market_value = sum(p.market_value for p in self.account.positions.values())
            equity = self.account.cash + market_value
            if not self.account.equity_curve or self.account.equity_curve[-1].step != step:
                self.account.equity_curve.append(
                    EquityPoint(step=step, cash=self.account.cash, market_value=market_value, equity=equity)
                )
                if len(self.account.equity_curve) > 480:
                    self.account.equity_curve = self.account.equity_curve[-480:]
            return equity

    def buy(
        self,
        step: int,
        code: str,
        qty: int,
        price: float,
        name: str = "",
        sector: str = "",
        reason: str = "",
        source: str = "advisor",
    ) -> Trade | None:
        with self._lock:
            qty = max(0, int(qty))
            if qty <= 0:
                return None
            max_affordable = int(self.account.cash // max(price, 0.01))
            qty = min(qty, max_affordable)
            if qty <= 0:
                return None
            notional = qty * price
            self.account.cash -= notional
            pos = self.account.positions.get(code)
            if pos is None:
                pos = Position(code=code, name=name, sector=sector, shares=qty, avg_cost=price, last_price=price)
                self.account.positions[code] = pos
            else:
                new_qty = pos.shares + qty
                pos.avg_cost = (pos.avg_cost * pos.shares + price * qty) / max(new_qty, 1)
                pos.shares = new_qty
                pos.last_price = price
                if not pos.name and name:
                    pos.name = name
                if not pos.sector and sector:
                    pos.sector = sector
            trade = Trade(
                step=step,
                code=code,
                name=name or code,
                side="buy",
                qty=qty,
                price=price,
                notional=notional,
                reason=reason,
                source=source,  # type: ignore[arg-type]
            )
            self.account.trade_log.append(trade)
            if len(self.account.trade_log) > 200:
                self.account.trade_log = self.account.trade_log[-200:]
            return trade

    def sell(
        self,
        step: int,
        code: str,
        qty: int,
        price: float,
        reason: str = "",
        source: str = "advisor",
    ) -> Trade | None:
        with self._lock:
            pos = self.account.positions.get(code)
            if pos is None or pos.shares <= 0:
                return None
            qty = min(int(qty), pos.shares)
            if qty <= 0:
                return None
            notional = qty * price
            self.account.cash += notional
            self.account.realized_pnl += (price - pos.avg_cost) * qty
            pos.shares -= qty
            pos.last_price = price
            if pos.shares <= 0:
                del self.account.positions[code]
            trade = Trade(
                step=step,
                code=code,
                name=pos.name,
                side="sell",
                qty=qty,
                price=price,
                notional=notional,
                reason=reason,
                source=source,  # type: ignore[arg-type]
            )
            self.account.trade_log.append(trade)
            if len(self.account.trade_log) > 200:
                self.account.trade_log = self.account.trade_log[-200:]
            return trade

    # ── 决策流 / 剧本 / 新闻 ──────────────────────────────

    def push_decision(self, decision: AdvisorDecision) -> None:
        with self._lock:
            self.advisor_decisions.append(decision)
            if len(self.advisor_decisions) > 60:
                self.advisor_decisions = self.advisor_decisions[-60:]

    def push_playbook(self, playbook: Playbook) -> None:
        with self._lock:
            self.director_playbooks.append(playbook)
            if len(self.director_playbooks) > 20:
                self.director_playbooks = self.director_playbooks[-20:]

    def active_playbook(self) -> Playbook | None:
        with self._lock:
            for pb in reversed(self.director_playbooks):
                if pb.status == "active":
                    return pb
            return None

    def push_news(self, news: NewsItem) -> None:
        with self._lock:
            self.news_feed.append(news)
            if len(self.news_feed) > 80:
                self.news_feed = self.news_feed[-80:]

    def push_advisor_message(self, role: str, content: str, step: int) -> None:
        with self._lock:
            self.advisor_messages.append({"role": role, "content": content, "step": step})
            if len(self.advisor_messages) > 40:
                self.advisor_messages = self.advisor_messages[-40:]

    def push_director_message(self, role: str, content: str, step: int) -> None:
        with self._lock:
            self.director_messages.append({"role": role, "content": content, "step": step})
            if len(self.director_messages) > 40:
                self.director_messages = self.director_messages[-40:]

    def set_user_hint(self, hint: str) -> None:
        with self._lock:
            self.account.user_hint = hint[:300]

    # ── 序列化 ────────────────────────────────────────────

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            market_value = sum(p.market_value for p in self.account.positions.values())
            equity = self.account.cash + market_value
            total_pnl = equity - self.account.initial_cash
            return {
                "cash": round(self.account.cash, 2),
                "market_value": round(market_value, 2),
                "equity": round(equity, 2),
                "initial_cash": round(self.account.initial_cash, 2),
                "total_pnl": round(total_pnl, 2),
                "total_pnl_pct": round(total_pnl / max(self.account.initial_cash, 1.0) * 100, 3),
                "realized_pnl": round(self.account.realized_pnl, 2),
                "positions": [
                    {
                        "code": p.code,
                        "name": p.name,
                        "sector": p.sector,
                        "shares": p.shares,
                        "avg_cost": round(p.avg_cost, 3),
                        "last_price": round(p.last_price, 3),
                        "market_value": round(p.market_value, 2),
                        "unrealized_pnl": round(p.unrealized_pnl, 2),
                        "pnl_pct": round((p.last_price - p.avg_cost) / max(p.avg_cost, 1e-6) * 100, 3),
                    }
                    for p in self.account.positions.values()
                ],
                "trades": [t.model_dump(mode="json") for t in self.account.trade_log[-20:]],
                "equity_curve": [p.model_dump(mode="json") for p in self.account.equity_curve[-200:]],
                "user_hint": self.account.user_hint,
                "decisions": [d.model_dump(mode="json") for d in self.advisor_decisions[-15:]],
            }


portfolio = PortfolioManager()
