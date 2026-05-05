"""顾问 AI 的规则兜底策略：当 LLM 不可用时，基于技术指标/资金流/庄家痕迹做决策。"""
from __future__ import annotations

import math
from typing import Any

from market_models import AdvisorDecision


def _score_stock(stock: dict[str, Any], sector_heat: dict[str, float]) -> float:
    """综合打分：动量 + 资金流 + 情绪 + 行业热度 - 波动惩罚。"""
    change = float(stock.get("change", 0.0))
    flow = float(stock.get("flow", 0.0))
    volatility = max(0.001, float(stock.get("volatility", 0.02)))
    order_bias = float(stock.get("order_bias", 0.0))
    sector = stock.get("sector", "")
    heat = sector_heat.get(sector, 0.0)
    manipulated = 1.0 if stock.get("manipulated") else 0.0

    score = (
        change * 0.30
        + math.tanh(flow / 1e6) * 0.25
        + order_bias * 0.15
        + heat * 0.20
        - volatility * 2.0
        + manipulated * 0.10
    )
    return float(score)


def rule_decide(
    step: int,
    market: dict[str, Any],
    portfolio_snap: dict[str, Any],
    user_hint: str = "",
) -> AdvisorDecision:
    """规则版决策：选最高分股票买入 / 亏损超 5% 卖出。"""
    stocks: list[dict[str, Any]] = market.get("stocks", []) or []
    positions: list[dict[str, Any]] = portfolio_snap.get("positions", []) or []
    cash = float(portfolio_snap.get("cash", 0.0))
    equity = max(float(portfolio_snap.get("equity", 1.0)), 1.0)

    sector_items = market.get("sector_heat", []) or []
    sectors = market.get("sectors", []) or []
    sector_heat: dict[str, float] = {}
    if isinstance(sector_items, list) and sectors:
        for idx, s in enumerate(sectors):
            if idx < len(sector_items):
                sector_heat[s] = float(sector_items[idx])

    # 1. 先看持仓：止损/止盈
    for pos in positions:
        pnl_pct = float(pos.get("pnl_pct", 0.0))
        code = pos.get("code", "")
        shares = int(pos.get("shares", 0))
        if pnl_pct <= -5.0 and shares > 0:
            return AdvisorDecision(
                step=step,
                decision="close",
                code=code,
                qty=shares,
                reasoning=f"{pos.get('name', code)} 亏损 {pnl_pct:.1f}%，触发规则止损，全部卖出。",
                confidence=0.65,
                signals={"pnl_pct": pnl_pct, "stop_loss": -5.0},
                source="rule",
            )
        if pnl_pct >= 8.0 and shares > 0:
            half = max(1, shares // 2)
            return AdvisorDecision(
                step=step,
                decision="reduce",
                code=code,
                qty=half,
                reasoning=f"{pos.get('name', code)} 盈利 {pnl_pct:.1f}%，规则止盈减半。",
                confidence=0.65,
                signals={"pnl_pct": pnl_pct, "take_profit": 8.0},
                source="rule",
            )

    # 2. 现金够且未持仓过多：寻找买入机会
    if cash < equity * 0.20 or len(positions) >= 5:
        return AdvisorDecision(
            step=step,
            decision="hold",
            reasoning=f"现金剩余 {cash/max(equity,1)*100:.1f}% 或持仓数 {len(positions)}，暂不开新仓。",
            confidence=0.4,
            signals={"cash_ratio": cash / max(equity, 1)},
            source="rule",
        )

    held_codes = {p["code"] for p in positions}
    scored = sorted(
        [(_score_stock(s, sector_heat), s) for s in stocks if s.get("code") not in held_codes],
        key=lambda x: x[0],
        reverse=True,
    )

    # 用户暗示屏蔽某板块
    hint = (user_hint or "").strip()
    blocked_sectors: list[str] = []
    if hint:
        for sec in sectors:
            if (f"别买{sec}" in hint) or (f"不买{sec}" in hint) or (f"看空{sec}" in hint):
                blocked_sectors.append(sec)
    if blocked_sectors:
        scored = [(s, st) for s, st in scored if st.get("sector") not in blocked_sectors]

    if not scored or scored[0][0] <= 0.02:
        return AdvisorDecision(
            step=step,
            decision="hold",
            reasoning="当前市场无明显机会，继续观望。",
            confidence=0.45,
            signals={"top_score": scored[0][0] if scored else 0.0},
            source="rule",
        )

    top_score, top_stock = scored[0]
    price = float(top_stock.get("price", 1.0))
    budget = cash * 0.25
    qty = max(1, int(budget / max(price, 0.01)))
    code = str(top_stock.get("code", ""))
    name = str(top_stock.get("name", code))

    return AdvisorDecision(
        step=step,
        decision="buy",
        code=code,
        qty=qty,
        reasoning=(
            f"{name} 综合评分 {top_score:.2f}，涨幅 {float(top_stock.get('change', 0)):+.2f}%，"
            f"资金流入 {float(top_stock.get('flow', 0))/1e4:+.1f}万，建仓 ~25% 现金。"
        ),
        confidence=min(0.85, 0.45 + top_score * 0.5),
        signals={
            "score": top_score,
            "change_pct": float(top_stock.get("change", 0)),
            "sector_heat": sector_heat.get(top_stock.get("sector", ""), 0.0),
            "order_bias": float(top_stock.get("order_bias", 0)),
        },
        source="rule",
    )
