"""庄家 AI 感知对手盘：顾问持仓 + 散户情绪。"""
from __future__ import annotations

from typing import Any


def read_opponent_signals(portfolio_snap: dict[str, Any], segments: list[dict[str, Any]]) -> dict[str, Any]:
    """返回庄家可用的对手盘情报。"""
    positions = portfolio_snap.get("positions", []) or []
    advisor_sectors: dict[str, float] = {}
    advisor_stocks: list[str] = []
    for p in positions:
        s = p.get("sector", "")
        advisor_stocks.append(p.get("code", ""))
        if s:
            advisor_sectors[s] = advisor_sectors.get(s, 0.0) + float(p.get("market_value", 0.0))

    top_advisor_sector = max(advisor_sectors.items(), key=lambda x: x[1])[0] if advisor_sectors else None

    dominant_style = None
    max_flow = 0.0
    for seg in segments or []:
        flow = float(seg.get("netBuy", 0.0) or seg.get("net_flow", 0.0))
        if abs(flow) > abs(max_flow):
            max_flow = flow
            dominant_style = seg.get("name", "")

    return {
        "advisor_stocks": advisor_stocks,
        "advisor_sectors": advisor_sectors,
        "advisor_top_sector": top_advisor_sector,
        "advisor_equity": float(portfolio_snap.get("equity", 0.0)),
        "advisor_cash_ratio": float(portfolio_snap.get("cash", 0.0)) / max(float(portfolio_snap.get("equity", 1.0)), 1.0),
        "dominant_style": dominant_style,
        "dominant_flow": max_flow,
    }


def choose_target_sector(
    opponent: dict[str, Any],
    sectors: list[str],
    sector_heat: list[float],
    rng_choice,
) -> str:
    """决定这轮剧本针对哪个板块。策略：
    - 50% 概率反手针对顾问重仓板块（出货砸盘诱空）
    - 30% 概率选最冷板块（低吸建仓）
    - 20% 随机
    """
    if not sectors:
        return ""
    top = opponent.get("advisor_top_sector")
    roll = rng_choice(100)
    if top and top in sectors and roll < 50:
        return top
    if roll < 80 and sector_heat:
        idx = int(min(range(len(sector_heat)), key=lambda i: sector_heat[i]))
        return sectors[idx]
    return sectors[rng_choice(len(sectors))]
