"""顾问 AI LLM 节点：异步调 LLM 产出 AdvisorDecision。失败自动回退 rule。"""
from __future__ import annotations

import asyncio
from typing import Any

from market_agent.advisor.prompts import ADVISOR_SYSTEM, build_user_prompt
from market_agent.advisor.strategy import rule_decide
from market_agent.json_utils import extract_first_json_object
from market_agent.llm_client import invoke_llm_text
from market_models import AdvisorDecision


def _fmt_market(market: dict[str, Any]) -> str:
    lines: list[str] = []
    mi = market.get("market_index", 0.0)
    up = market.get("breadth_up", 0)
    down = market.get("breadth_down", 0)
    vol = market.get("avg_volatility", 0)
    lines.append(f"指数 {mi:.2f}，涨 {up} 跌 {down}，平均波动 {vol:.4f}")
    top = market.get("top_gainers", []) or []
    if top:
        lines.append("涨幅前五：" + "、".join(f"{s['name']}({s.get('change',0):+.2f}%)" for s in top[:5]))
    losers = market.get("top_losers", []) or []
    if losers:
        lines.append("跌幅前五：" + "、".join(f"{s['name']}({s.get('change',0):+.2f}%)" for s in losers[:5]))
    flow = market.get("top_flow", []) or []
    if flow:
        lines.append("主力净流入前五：" + "、".join(f"{s['name']}({float(s.get('flow',0))/1e4:+.1f}万)" for s in flow[:5]))
    sectors = market.get("sectors", []) or []
    heat = market.get("sector_heat", []) or []
    if sectors and heat:
        sector_lines = [f"{s}({heat[i]*100:+.2f}%)" for i, s in enumerate(sectors) if i < len(heat)]
        lines.append("板块：" + "、".join(sector_lines))
    return "\n".join(lines)


def _fmt_portfolio(snap: dict[str, Any]) -> str:
    lines = [
        f"现金 {snap.get('cash',0):,.0f}，市值 {snap.get('market_value',0):,.0f}，总市值 {snap.get('equity',0):,.0f}",
        f"总盈亏 {snap.get('total_pnl',0):+,.0f} ({snap.get('total_pnl_pct',0):+.2f}%)",
    ]
    positions = snap.get("positions", []) or []
    if positions:
        lines.append("持仓：")
        for p in positions:
            lines.append(
                f"  - {p.get('name') or p.get('code')} {p.get('shares',0)} 股 成本 {p.get('avg_cost',0):.2f} 现价 {p.get('last_price',0):.2f} ({p.get('pnl_pct',0):+.2f}%)"
            )
    else:
        lines.append("持仓：空仓")
    return "\n".join(lines)


def _fmt_news(news_feed: list[dict[str, Any]], limit: int = 6) -> str:
    if not news_feed:
        return ""
    lines = []
    for item in news_feed[-limit:]:
        tag = "🔴假" if item.get("is_fake") else "🟢真"
        src = item.get("source", "")
        target = item.get("target_sector") or ",".join(item.get("target_stocks", [])[:2]) or "市场"
        lines.append(f"[T+{item.get('step','?')}] {tag} {src} - {target}: {item.get('headline','')}")
    return "\n".join(lines)


def _fmt_director_hint(playbook: dict[str, Any] | None) -> str:
    if not playbook:
        return ""
    phases = playbook.get("phases", []) or []
    idx = playbook.get("current_phase_idx", 0)
    phase = phases[idx] if 0 <= idx < len(phases) else None
    phase_name = phase.get("name", "?") if phase else "?"
    target = playbook.get("target_sector") or ",".join(playbook.get("target_stocks", [])[:3])
    return (
        f"活跃剧本：目标={target}，当前阶段={phase_name}，"
        f"预算 {playbook.get('budget_used',0):.0f}/{playbook.get('total_budget',0):.0f}，"
        f"隐蔽度 {playbook.get('stealth',0):.2f}"
    )


def _fmt_memory(decisions: list[AdvisorDecision], limit: int = 5) -> str:
    if not decisions:
        return ""
    return "\n".join(
        f"T+{d.step} {d.decision} {d.code or ''} {d.qty or ''} — {d.reasoning[:50]}"
        for d in decisions[-limit:]
    )


def _parse_decision(step: int, raw: str) -> AdvisorDecision | None:
    if not raw:
        return None
    data = extract_first_json_object(raw, required_keys=("decision", "code", "qty", "reasoning"))
    if data is None:
        return None
    decision = str(data.get("decision", "hold")).lower()
    if decision not in {"buy", "sell", "hold", "reduce", "close"}:
        decision = "hold"
    try:
        qty = int(data.get("qty")) if data.get("qty") is not None else None
    except Exception:
        qty = None
    confidence = float(data.get("confidence", 0.5) or 0.5)
    signals_raw = data.get("signals") or {}
    signals = {k: float(v) for k, v in signals_raw.items() if isinstance(v, (int, float))} if isinstance(signals_raw, dict) else {}
    return AdvisorDecision(
        step=step,
        decision=decision,  # type: ignore[arg-type]
        code=str(data["code"]) if data.get("code") else None,
        qty=qty,
        reasoning=str(data.get("reasoning", ""))[:400],
        confidence=max(0.0, min(1.0, confidence)),
        signals=signals,
        source="llm",
    )


async def _call_llm_async(system: str, user: str, timeout: float = 12.0) -> str:
    loop = asyncio.get_event_loop()

    def _invoke() -> str:
        return invoke_llm_text(
            system=system,
            user=user,
            temperature=0.55,
            max_tokens=600,
            timeout=timeout,
        )

    return await asyncio.wait_for(loop.run_in_executor(None, _invoke), timeout=timeout)


async def advisor_decide(
    step: int,
    market: dict[str, Any],
    portfolio_snap: dict[str, Any],
    news_feed: list[dict[str, Any]],
    active_playbook: dict[str, Any] | None,
    user_hint: str,
    recent_decisions: list[AdvisorDecision],
) -> AdvisorDecision:
    """主入口：先尝试 LLM，失败降级 rule。"""
    rule_fallback = lambda: rule_decide(step, market, portfolio_snap, user_hint)

    try:
        user_prompt = build_user_prompt(
            step=step,
            market_summary=_fmt_market(market),
            portfolio_summary=_fmt_portfolio(portfolio_snap),
            recent_news=_fmt_news(news_feed),
            director_hint=_fmt_director_hint(active_playbook),
            user_hint=user_hint,
            memory_summary=_fmt_memory(recent_decisions),
        )
        raw = await _call_llm_async(ADVISOR_SYSTEM, user_prompt, timeout=20.0)
        decision = _parse_decision(step, raw)
        if decision is None:
            return rule_fallback()
        return decision
    except asyncio.TimeoutError:
        decision = rule_fallback()
        decision.reasoning = "[LLM 超时，规则兜底] " + decision.reasoning
        return decision
    except Exception as exc:
        decision = rule_fallback()
        err_name = type(exc).__name__
        if err_name in {"AuthenticationError", "PermissionDeniedError"}:
            decision.reasoning = (
                f"[LLM 鉴权失败 {err_name}，规则兜底；请检查 ANTHROPIC_AUTH_TOKEN / ANTHROPIC_BASE_URL / ANTHROPIC_MODEL] "
                + decision.reasoning
            )
        else:
            decision.reasoning = f"[LLM 错误 {err_name}，规则兜底] " + decision.reasoning
        return decision
