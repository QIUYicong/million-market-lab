"""庄家 AI 的 LLM 节点：决定新剧本 or 舆论。"""
from __future__ import annotations

import asyncio
import random
import uuid
from typing import Any

from market_agent.director.prompts import DIRECTOR_SYSTEM
from market_agent.director.playbook import default_phases
from market_agent.json_utils import extract_first_json_object
from market_agent.llm_client import invoke_llm_text
from market_models import NewsItem, Playbook


STYLES = ["balanced", "aggressive", "stealth", "ambush"]


def _fallback_new_playbook(
    step: int,
    sectors: list[str],
    sector_heat: list[float],
    candidate_stocks: list[dict[str, Any]],
    opponent: dict[str, Any],
    total_budget: float,
) -> tuple[Playbook, NewsItem | None]:
    """规则兜底生成剧本。"""
    rnd = random.Random(step)
    # 优先针对顾问重仓板块
    top_sec = opponent.get("advisor_top_sector")
    if top_sec and top_sec in sectors:
        target_sector = top_sec
    elif sectors:
        target_sector = sectors[rnd.randrange(len(sectors))]
    else:
        target_sector = ""
    target_stocks = [s["code"] for s in candidate_stocks if s.get("sector") == target_sector][:3]
    if not target_stocks and candidate_stocks:
        target_stocks = [candidate_stocks[0]["code"]]
    style = STYLES[rnd.randrange(len(STYLES))]
    pb = Playbook(
        id=uuid.uuid4().hex,
        created_step=step,
        target_sector=target_sector or None,
        target_stocks=target_stocks,
        phases=default_phases(total_budget, style),
        total_budget=total_budget,
        rationale=f"[规则] 风格 {style}，针对 {target_sector or '随机板块'}。",
        stealth=0.65,
    )
    news = NewsItem(
        step=step,
        source="director_rumor",
        headline=f"传闻 {target_sector or '某板块'} 龙头获得政策支持",
        body=f"市场传闻 {target_sector} 板块将迎来利好，成交量异动。",
        sentiment=0.5,
        target_sector=target_sector or None,
        target_stocks=target_stocks,
        is_fake=True,
        impact_magnitude=0.03,
    )
    return pb, news


def _fallback_rumor(step: int, sector: str | None, phase_name: str) -> NewsItem:
    import random as _r
    tone = -0.6 if phase_name in ("distribute", "dump") else 0.5
    headline_pool = {
        "accumulate": ["量化席位异动", "行业研报偏多", "机构席位悄然入场"],
        "pump": ["某券商上调目标价", "传闻获大单", "北向资金持续流入"],
        "distribute": ["减持公告即将发布", "高位筹码松动", "机构获利了结"],
        "dump": ["评级下调", "监管关注传闻", "技术面破位警报"],
        "cooldown": ["交投回归平静", "观望气氛浓厚", "资金重新审视"],
    }
    choices = headline_pool.get(phase_name, headline_pool["cooldown"])
    headline = _r.choice(choices)
    if sector:
        headline = f"{sector}：{headline}"
    return NewsItem(
        step=step,
        source="director_rumor",
        headline=headline,
        body=f"[规则生成] {headline}。",
        sentiment=tone,
        target_sector=sector,
        is_fake=True,
        impact_magnitude=0.02,
    )


async def _call_llm_async(system: str, user: str, timeout: float = 14.0) -> str:
    loop = asyncio.get_event_loop()

    def _invoke() -> str:
        return invoke_llm_text(
            system=system,
            user=user,
            temperature=0.75,
            max_tokens=700,
            timeout=timeout,
        )

    return await asyncio.wait_for(loop.run_in_executor(None, _invoke), timeout=timeout)


def _extract_json(raw: str) -> dict[str, Any] | None:
    return extract_first_json_object(raw, required_keys=("mode", "style", "news", "target_sector"))


def _fmt_market_brief(market: dict[str, Any], candidates: list[dict[str, Any]]) -> str:
    sectors = market.get("sectors", [])
    heat = market.get("sector_heat", [])
    sector_line = "、".join(
        f"{s}({heat[i]*100:+.2f}%)" for i, s in enumerate(sectors) if i < len(heat)
    )
    candidate_line = "、".join(
        f"{c.get('code')}({c.get('sector')}, {c.get('change',0):+.2f}%)"
        for c in candidates[:12]
    )
    return f"板块：{sector_line}\n候选股票：{candidate_line}"


def _fmt_opponent(opponent: dict[str, Any]) -> str:
    return (
        f"顾问持仓股票：{opponent.get('advisor_stocks') or '空仓'}；"
        f"顾问重仓板块：{opponent.get('advisor_top_sector') or '无'}；"
        f"顾问权益：{opponent.get('advisor_equity',0):,.0f}；"
        f"顾问现金比：{opponent.get('advisor_cash_ratio',0)*100:.1f}%；"
        f"散户主导风格：{opponent.get('dominant_style') or '均衡'}（净流 {opponent.get('dominant_flow',0):+,.0f}）"
    )


def _fmt_history(recent: list[str]) -> str:
    if not recent:
        return ""
    return "最近 3 次风格：" + "、".join(recent[-3:])


async def director_generate_playbook(
    step: int,
    market: dict[str, Any],
    opponent: dict[str, Any],
    candidates: list[dict[str, Any]],
    recent_styles: list[str],
    total_budget: float,
) -> tuple[Playbook, NewsItem | None]:
    sectors = market.get("sectors", []) or []
    sector_heat = market.get("sector_heat", []) or []

    try:
        user_prompt = (
            f"【mode】new_playbook\n"
            f"【当前 tick】T+{step}\n\n"
            f"【市场】\n{_fmt_market_brief(market, candidates)}\n\n"
            f"【对手情报】\n{_fmt_opponent(opponent)}\n\n"
            f"{_fmt_history(recent_styles)}\n\n"
            f"【可用预算】{total_budget:,.0f}\n\n"
            f"请输出严格 JSON（mode=new_playbook），包含 style / target_sector / target_stocks / rationale / news。"
        )
        raw = await _call_llm_async(DIRECTOR_SYSTEM, user_prompt, timeout=22.0)
        data = _extract_json(raw)
        if not data:
            return _fallback_new_playbook(step, sectors, sector_heat, candidates, opponent, total_budget)

        style = str(data.get("style", "balanced")).lower()
        if style not in STYLES:
            style = "balanced"
        target_sector = data.get("target_sector") if data.get("target_sector") in sectors else None
        tstocks = data.get("target_stocks") or []
        valid_codes = {c["code"] for c in candidates}
        norm_tstocks = [str(s).replace(" ", "").replace("　", "") for s in tstocks]
        target_stocks = [s for s in norm_tstocks if s in valid_codes][:4]
        if not target_stocks:
            if target_sector:
                target_stocks = [c["code"] for c in candidates if c.get("sector") == target_sector][:3]
            if not target_stocks and candidates:
                target_stocks = [candidates[0]["code"]]

        pb = Playbook(
            id=uuid.uuid4().hex,
            created_step=step,
            target_sector=target_sector,
            target_stocks=target_stocks,
            phases=default_phases(total_budget, style),
            total_budget=total_budget,
            rationale=str(data.get("rationale", ""))[:300],
            stealth=0.65,
        )
        news = None
        news_data = data.get("news") or {}
        if isinstance(news_data, dict) and news_data.get("headline"):
            news = NewsItem(
                step=step,
                source="director_rumor",
                headline=str(news_data.get("headline", ""))[:60],
                body=str(news_data.get("body", ""))[:300],
                sentiment=float(news_data.get("sentiment", 0.0) or 0.0),
                target_sector=news_data.get("target_sector") or target_sector,
                target_stocks=target_stocks,
                is_fake=bool(news_data.get("is_fake", True)),
                impact_magnitude=0.03,
            )
        return pb, news
    except Exception:
        return _fallback_new_playbook(step, sectors, sector_heat, candidates, opponent, total_budget)


async def director_generate_rumor(
    step: int,
    sector: str | None,
    phase_name: str,
    market_brief: str,
) -> NewsItem:
    try:
        user_prompt = (
            f"【mode】rumor_only\n"
            f"【当前 tick】T+{step}\n"
            f"【当前阶段】{phase_name}\n"
            f"【目标板块】{sector or '无'}\n\n"
            f"{market_brief}\n\n"
            f"请输出一条符合阶段 {phase_name} 的舆论 JSON（mode=rumor_only）。"
        )
        raw = await _call_llm_async(DIRECTOR_SYSTEM, user_prompt, timeout=18.0)
        data = _extract_json(raw)
        if data and isinstance(data.get("news"), dict):
            nd = data["news"]
            return NewsItem(
                step=step,
                source="director_rumor",
                headline=str(nd.get("headline", ""))[:60] or "市场传闻",
                body=str(nd.get("body", ""))[:300],
                sentiment=float(nd.get("sentiment", 0.0) or 0.0),
                target_sector=nd.get("target_sector") or sector,
                is_fake=bool(nd.get("is_fake", True)),
                impact_magnitude=0.02,
            )
    except Exception:
        pass
    return _fallback_rumor(step, sector, phase_name)
