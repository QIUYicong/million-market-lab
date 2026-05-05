"""
AI Agent WebSocket 服务器 - 核心 LLM 调用和节点逻辑。

WebSocket 端点通过 server.py 的 /ws/assistant 路由接入。
"""
from __future__ import annotations

import asyncio
import json
import operator
import re
import time
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import StateSnapshot

from market_agent.llm_client import get_llm
from market_agent.state import (
    AdvisorState,
    ChatMessage,
    DirectorState,
    PendingAction,
    build_advisor_state,
    build_director_state,
)


# ═══════════════════════════════════════════════════════════
#  工具执行
# ═══════════════════════════════════════════════════════════

_MARKET_SNAPSHOT_CACHE: dict = {}
_MARKET_SNAPSHOT_TTL: float = 0.5  # 缓存0.5秒


def _read_market_snapshot() -> dict:
    """同步读取当前市场快照。"""
    global _MARKET_SNAPSHOT_CACHE, _MARKET_SNAPSHOT_TTL
    now = time.time()
    if _MARKET_SNAPSHOT_CACHE and (now - _MARKET_SNAPSHOT_CACHE.get("_ts", 0)) < _MARKET_SNAPSHOT_TTL:
        return _MARKET_SNAPSHOT_CACHE

    from server import hub

    snapshot = hub.simulation.export_current_state()
    mf = snapshot.market_frame
    stocks = [hub._stock_payload(s) for s in snapshot.stock_delta]

    sorted_by_change = sorted(stocks, key=lambda s: s.get("change", 0), reverse=True)
    top_gainers = sorted_by_change[:5]
    top_losers = sorted(sorted_by_change, key=lambda s: s.get("change", 0))[:5]
    sorted_by_flow = sorted(stocks, key=lambda s: s.get("flow", 0), reverse=True)
    top_flow = sorted_by_flow[:5]

    result = {
        "tick": int(snapshot.step_index),
        "market_index": round(float(mf.market_index), 2),
        "breadth_up": int(mf.breadth_up),
        "breadth_down": int(mf.breadth_down),
        "total_turnover": round(float(mf.total_turnover), 0),
        "avg_volatility": round(float(mf.avg_volatility), 4),
        "sector_heat": mf.sector_heat,
        "stocks": stocks,
        "top_gainers": top_gainers,
        "top_losers": top_losers,
        "top_flow": top_flow,
        "manipulator": {
            "mode": hub.simulation.manipulator_state.mode,
            "budget_remaining": round(float(hub.simulation.manipulator_state.budget_remaining), 2),
            "stealth": round(float(hub.simulation.manipulator_state.stealth), 3),
            "last_action": hub.simulation.manipulator_state.last_action,
        },
        "segments": hub._segments_payload(snapshot.segment_stats),
        "recent_events": [
            {
                "event_type": e.event_type,
                "title": e.title,
                "target_sector": e.target_sector,
                "remaining_steps": e.remaining_steps,
            }
            for e in snapshot.recent_events
        ],
    }
    result["_ts"] = now
    _MARKET_SNAPSHOT_CACHE = result
    return result


def _read_stock_detail(code: str) -> dict | None:
    from server import hub

    snapshot = hub.simulation.export_current_state()
    for s in snapshot.stock_delta:
        if s.code == code:
            depth = hub._depth_rows(s.order_book) if s.order_book else []
            return {
                "code": str(s.code),
                "name": str(s.name),
                "sector": str(s.sector),
                "price": round(float(s.price), 3),
                "prev_close": round(float(s.prev_close), 3),
                "high": round(float(s.high), 3),
                "low": round(float(s.low), 3),
                "change_pct": round(float(s.change_pct) * 100, 3),
                "volume": int(s.volume),
                "flow": round(float(s.buy_pressure - s.sell_pressure) * float(s.price), 2),
                "volatility": round(float(s.volatility), 4),
                "order_bias": round(float(s.imbalance) * 5.0, 3),
                "manipulated": bool(s.manipulated),
                "depth": depth,
            }
    return None


def _read_sector_flow() -> list[dict]:
    from server import hub

    snapshot = hub.simulation.export_current_state()
    return hub._industry_payload(snapshot.market_frame.sector_heat)


def _read_market_sentiment() -> dict:
    from server import hub

    mf = hub.simulation.export_current_state().market_frame
    segments = hub.simulation.segment_stats
    active_styles = sorted(
        [(s.style_name, s.active_count) for s in segments.styles],
        key=lambda x: x[1],
        reverse=True,
    )
    return {
        "avg_volatility": round(float(mf.avg_volatility), 4),
        "dominant_style": active_styles[0][0] if active_styles else "未知",
        "sector_heat": mf.sector_heat,
        "manipulator_activity": round(float(mf.manipulator_activity), 4),
        "sentiment_index": round(float(mf.sentiment_index), 4),
        "styles": [
            {
                "name": s.style_name,
                "active": int(s.active_count),
                "avg_pnl": round(float(s.avg_pnl), 2),
                "net_flow": round(float(s.net_flow), 2),
            }
            for s in segments.styles
        ],
    }


def _inject_event(event_type: str, target_sector: str | None, magnitude: float | None) -> dict:
    import numpy as np
    from server import hub

    if event_type == "政策冲击":
        magnitude = magnitude or np.random.uniform(-0.035, 0.035)
    elif event_type == "行业轮动":
        magnitude = magnitude or np.random.uniform(0.015, 0.045)
    elif event_type == "流动性波动":
        magnitude = magnitude or np.random.uniform(0.01, 0.03)
    elif event_type == "谣言异动":
        magnitude = magnitude or np.random.uniform(-0.04, 0.04)
    elif event_type == "业绩超预期":
        magnitude = magnitude or np.random.uniform(-0.03, 0.05)
    else:
        magnitude = magnitude or 0.025

    if target_sector and target_sector in hub.simulation.config.sectors:
        sector_id = hub.simulation.config.sectors.index(target_sector)
    else:
        sector_id = int(np.random.randint(0, hub.simulation._sector_count))

    if event_type == "政策冲击":
        hub.simulation.sector_shock[sector_id] += magnitude
    elif event_type == "行业轮动":
        hub.simulation.sector_shock[sector_id] += magnitude
        hub.simulation.market_sentiment[sector_id] += magnitude * 0.8
    elif event_type == "流动性波动":
        hub.simulation.market_activity[sector_id] += magnitude
        mask = hub.simulation.sector_ids == sector_id
        hub.simulation.depth[mask] *= 1.0 + magnitude * 0.12
    elif event_type == "谣言异动":
        hub.simulation.sector_shock[sector_id] += magnitude * 1.2
    else:
        hub.simulation.sector_shock[sector_id] += magnitude * 0.7

    affected = [str(hub.simulation.stock_codes[i]) for i in np.flatnonzero(hub.simulation.sector_ids == sector_id)[:5]]
    return {
        "event_type": event_type,
        "target_sector": hub.simulation.config.sectors[sector_id],
        "magnitude": round(float(magnitude), 4),
        "affected_stocks": affected,
        "impact_estimate": f"约影响 {len(affected)} 支股票，持续数步",
    }


def _adjust_conditions(sector_bias: dict | None, volatility_mult: float | None, momentum_shift: float | None) -> dict:
    from server import hub

    changes = {}
    if sector_bias:
        for sector_name, bias in sector_bias.items():
            if sector_name in hub.simulation.config.sectors:
                idx = hub.simulation.config.sectors.index(sector_name)
                hub.simulation.sector_shock[idx] += float(bias)
                changes[f"行业偏差 {sector_name}"] = f"+{bias:.4f}" if bias >= 0 else f"{bias:.4f}"

    if volatility_mult is not None:
        hub.simulation.volatility *= float(volatility_mult)
        changes["波动率倍数"] = f"×{volatility_mult:.2f}"

    if momentum_shift is not None:
        hub.simulation.momentum += float(momentum_shift)
        changes["动量偏移"] = f"{momentum_shift:+.4f}"

    return {"applied": True, "changes": changes}


def _execute_action(action_type: str, target: str, intensity: float, budget_bias: float, dry_run: bool) -> dict:
    """执行庄家动作。"""
    action_map = {"支撑护盘": "support", "拉升": "pump", "砸盘": "dump", "对倒": "wash", "吸筹": "absorb", "消息冲击": "shock"}
    action_val = action_map.get(action_type, action_type)

    if dry_run:
        return {
            "dry_run": True,
            "action_type": action_type,
            "target": target,
            "intensity": intensity,
            "budget_bias": budget_bias,
            "preview": f"【预览】将对 {target} 执行「{action_type}」，强度 {intensity}%，预算偏好 {budget_bias}%",
        }

    try:
        import requests

        resp = requests.post(
            "http://127.0.0.1:8000/api/manipulator/action",
            json={"action": action_val, "target": target, "intensity": intensity, "budget_bias": budget_bias},
            timeout=10,
        )
        if resp.ok:
            data = resp.json()
            return {
                "dry_run": False,
                "success": True,
                "result": data.get("event", {}),
                "budget_left": data.get("event", {}).get("budget", "?"),
            }
        return {"dry_run": False, "success": False, "error": f"HTTP {resp.status_code}"}
    except Exception as e:
        return {"dry_run": False, "success": False, "error": str(e)}


# ═══════════════════════════════════════════════════════════
#  工具注册表
# ═══════════════════════════════════════════════════════════

ADVISOR_TOOLS = {
    "read_market_snapshot": {
        "name": "read_market_snapshot",
        "description": "读取当前市场的完整快照，包括所有股票行情、行业涨跌、市场指数、庄家状态和投资者风格分布。每次市场分析前必须调用此工具。",
        "fn": _read_market_snapshot,
        "args": [],
    },
    "read_stock_detail": {
        "name": "read_stock_detail",
        "description": "读取某支股票的详细数据，包括当前价、涨跌幅、K线历史、订单簿深度。参数为目标股票代码。",
        "fn": _read_stock_detail,
        "args": ["code"],
    },
    "read_sector_flow": {
        "name": "read_sector_flow",
        "description": "读取10个行业板块的资金流向排名，返回各板块的涨跌幅和净流入。",
        "fn": _read_sector_flow,
        "args": [],
    },
    "execute_action": {
        "name": "execute_action",
        "description": "执行庄家动作（买入/卖出/拉升/砸盘等）。dry_run=True时仅返回预览，不实际执行。",
        "fn": _execute_action,
        "args": ["action_type", "target", "intensity", "budget_bias", "dry_run"],
    },
}

DIRECTOR_TOOLS = {
    "read_market_sentiment": {
        "name": "read_market_sentiment",
        "description": "读取当前市场情绪状态，包括波动率、各投资者风格的活跃度和当前事件列表。",
        "fn": _read_market_sentiment,
        "args": [],
    },
    "inject_event": {
        "name": "inject_event",
        "description": "向市场注入一个事件（政策冲击/行业轮动/谣言异动等），观察投资者的群体反应。",
        "fn": _inject_event,
        "args": ["event_type", "target_sector", "magnitude"],
    },
    "adjust_market_conditions": {
        "name": "adjust_market_conditions",
        "description": "调节市场情绪参数：行业偏差（dict）、波动率倍数（float）、动量偏移（float）。所有参数可选。",
        "fn": _adjust_conditions,
        "args": ["sector_bias", "volatility_mult", "momentum_shift"],
    },
    "read_sector_flow": {
        "name": "read_sector_flow",
        "description": "读取10个行业板块的资金流向排名。",
        "fn": _read_sector_flow,
        "args": [],
    },
}


# ═══════════════════════════════════════════════════════════
#  LLM 调用
# ═══════════════════════════════════════════════════════════

JSON_INSTRUCTION = """
请严格输出 JSON，不要输出多余说明。允许在 JSON 之前附带 <think>...</think> 思考链。

```json
{
  "reply": "你的回复内容，支持 emoji 和 Markdown",
  "tool_calls": [{"name": "工具名", "args": {"参数名": "参数值"}}]
}
```
reply 字段是你对用户说的话，tool_calls 是你要调用的工具（可以为空列表）。
"""


async def _call_llm(
    system_prompt: str,
    user_message: str,
    tools: dict,
    temperature: float = 0.7,
    max_tokens: int = 1500,
) -> tuple[str, list[dict]]:
    import json
    llm = get_llm(temperature=temperature, max_tokens=max_tokens)
    langchain_msgs = []
    if system_prompt:
        langchain_msgs.append(SystemMessage(content=system_prompt))
    user_prompt = JSON_INSTRUCTION + chr(10) + chr(10) + "用户消息：" + user_message
    langchain_msgs.append(HumanMessage(content=user_prompt))
    from langchain_core.tools import StructuredTool
    def _make_wrapper(fn, args):
        def wrapper(**kwargs):
            return fn(**kwargs)
        return wrapper
    structured_tools = []
    for key, t in tools.items():
        fn = t["fn"]
        tool = StructuredTool.from_function(
            func=_make_wrapper(fn, t["args"]),
            name=t["name"],
            description=t["description"],
        )
        structured_tools.append(tool)
    llm_with_tools = llm.bind_tools(structured_tools)
    response = await llm_with_tools.ainvoke(langchain_msgs)
    raw = ""
    if hasattr(response, "content") and response.content:
        content_list = response.content
        if isinstance(content_list, list):
            text_parts = []
            for block in content_list:
                if isinstance(block, dict):
                    btype = block.get("type")
                    if btype == "text":
                        text_parts.append(block.get("text", ""))
                    elif btype == "thinking":
                        text_parts.append("<thinking>" + block.get("thinking", "") + "</thinking>")
                elif isinstance(block, str):
                    text_parts.append(block)
            raw = chr(10).join(text_parts)
        else:
            raw = str(content_list)
    else:
        raw = str(response)
    tool_calls = []
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            name = tc.get("name", "")
            args = tc.get("args", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {"raw": args}
            tool_calls.append({"name": name, "args": args})
    # 如果 LLM 直接返回了 tool_calls，优先使用；否则解析文本
    if tool_calls:
        reply = "（正在分析市场数据...）"
    else:
        json_match = re.search(r"```json(.*?)```", raw, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(1))
                reply = parsed.get("reply", raw)
                if parsed.get("tool_calls"):
                    tool_calls = parsed["tool_calls"]
            except Exception:
                reply = re.sub(r"<thinking>.*?</thinking>", "", raw, flags=re.DOTALL).strip()
        else:
            reply = re.sub(r"<thinking>.*?</thinking>", "", raw, flags=re.DOTALL).strip()
    return reply, tool_calls

# ═══════════════════════════════════════════════════════════

def _fmt_snapshot(snap: dict) -> str:
    lines = [
        f"📊 市场总览（T={snap['tick']}）",
        f"  市场指数: {snap['market_index']}，上涨 {snap['breadth_up']} 家 / 下跌 {snap['breadth_down']} 家",
        f"  总成交额: {snap['total_turnover']:,.0f}，平均波动率: {snap['avg_volatility']:.4f}",
        "",
        "🏆 涨幅前5：",
    ]
    for s in snap.get("top_gainers", [])[:5]:
        lines.append(f"  {s['name']} {s['code']}  {s['change']:+.2f}%  现价{s['price']}")
    lines.append("")
    lines.append("💥 跌幅前5：")
    for s in snap.get("top_losers", [])[:5]:
        lines.append(f"  {s['name']} {s['code']}  {s['change']:+.2f}%  现价{s['price']}")
    lines.append("")
    lines.append("💰 主力净流入前5：")
    for s in snap.get("top_flow", [])[:5]:
        lines.append(f"  {s['name']} {s['code']}  净流 {s['flow']:+,.0f}")
    lines.append("")
    m = snap.get("manipulator", {})
    lines.append(f"🏭 庄家状态：模式={m.get('mode','idle')}，剩余预算={m.get('budget_remaining','?'):,}")
    lines.append("")
    lines.append("📋 投资者风格（部分）：")
    for seg in snap.get("segments", [])[:4]:
        lines.append(f"  {seg['name']} 活跃{int(seg.get('active',0)):,}人 净流{seg.get('netBuy',0):+,.0f}")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════
#  Advisor Node
# ═══════════════════════════════════════════════════════════

ADVISOR_SYSTEM = """你是一个平易近人的股票市场顾问，专门帮助投资新手（小白）理解市场和做出投资决策。

你的特点：
- 用通俗易懂的语言解释，绝不使用英文缩写
- 每次分析前一定调用工具读取最新市场数据，绝不凭空分析
- 给出明确、可执行的操作建议
- 重要决策（如买入/卖出）会明确告诉用户"即将执行X动作"，等用户确认后才执行
- 始终提醒：这是研究沙盘，数据为仿真生成，非真实市场

你能做的：
1. 分析当前行情（哪些板块强、哪些股票有机会）
2. 解释K线、订单簿、主力净流等概念
3. 在用户授权后代为执行庄家动作（拉升/砸盘/吸筹/支撑护盘）

格式要求：
- 用中文，尽量用 emoji
- 重要数字用 **数字** 加粗
- 操作建议以"📋 操作建议："开头
- 需要确认时加一句"请回复'确认'执行"
"""


async def _advisor_node(state: AdvisorState) -> dict:
    """
    散户顾问节点。同步函数（LangGraph 会自动在事件循环中调用）。
    工具调用也在同步函数内完成（因为工具函数都是同步的）。
    """
    msgs = state.get("messages", [])
    last_msg: ChatMessage = msgs[-1] if msgs else None
    if not last_msg:
        return {"status": "idle"}

    content = last_msg.content.strip()
    confirmed = state.get("confirmed", False)
    pending: PendingAction | None = state.get("pending_confirmation")

    # 处理确认
    if confirmed and pending:
        result = _execute_action(
            action_type=pending.action_type,
            target=pending.target,
            intensity=pending.intensity,
            budget_bias=pending.budget_bias,
            dry_run=False,
        )
        summary = f"✅ 已对 {pending.target} 执行「{pending.action_type}」{'成功' if result.get('success') else '失败'}，剩余预算 {result.get('budget_left','?')}"
        return {
            "messages": [ChatMessage(role="assistant", content=summary, timestamp=time.time())],
            "last_action_result": result,
            "pending_confirmation": None,
            "status": "idle",
            "confirmed": False,
        }

    # 判断是否需要动作
    action_keywords = ["买", "卖", "买入", "卖出", "做多", "做空", "帮我", "给我买", "给我卖"]
    needs_action = any(kw in content for kw in action_keywords)

    # 构建 prompt
    snapshot = _read_market_snapshot()
    snapshot_text = _fmt_snapshot(snapshot)

    if needs_action:
        prompt = f"""当前市场数据：
{snapshot_text}

用户说：{content}

请：
1. 先根据数据分析当前市场情况（先调用 read_market_snapshot）
2. 给出明确的投资建议（买哪支股票、什么时机）
3. 确定动作类型：买入用"拉升"，卖出用"砸盘"，吸筹建仓用"吸筹"，护盘托价用"支撑护盘"

在 reply 中用 JSON 格式：
{{"reply": "分析内容...", "tool_calls": []}}

**重要**：先用工具读取数据，再给出投资建议，最后要求用户确认。
请在 reply 末尾加「📋 操作建议：买入 [股票名]，[动作类型]，请回复'确认'执行。」
"""
    else:
        prompt = f"""当前市场数据：
{snapshot_text}

用户问：{content}

请根据上述数据，用通俗易懂的语言为用户分析当前市场情况。回答要点：
1. 当前整体行情（涨还是跌？哪些板块强？）
2. 有哪些值得关注的股票或板块
3. 投资建议（如有）

记住：这是研究沙盘，不是真实市场！
"""

    # 调用 LLM
    reply, tool_calls = await _call_llm(
        system_prompt=ADVISOR_SYSTEM,
        user_message=prompt,
        tools=ADVISOR_TOOLS,
    )

    # 执行工具调用
    tool_results = {}
    for tc in tool_calls:
        name = tc.get("name", "")
        args = tc.get("args", {})
        if name in ADVISOR_TOOLS:
            fn = ADVISOR_TOOLS[name]["fn"]
            # 调用工具
            try:
                if ADVISOR_TOOLS[name]["args"]:
                    result = fn(**args)
                else:
                    result = fn()
                tool_results[name] = result
            except Exception as e:
                tool_results[name] = {"error": str(e)}

    # 从 reply 中提取 pending_confirmation
    new_pending: PendingAction | None = None
    if needs_action:
        # 尝试从 reply 中提取股票和动作信息
        import re as _re

        # 提取股票
        target = None
        for s in snapshot["stocks"]:
            for kw in ["买", "关注", "推荐", "拉升", "科技", "金融", "医药", "能源", "消费", "工业", "材料", "半导体", "公用"]:
                if kw in content and (kw in s["name"] or kw in s["code"]):
                    target = s["code"]
                    break
            if target:
                break
        if not target:
            target = snapshot["top_gainers"][0]["code"] if snapshot["top_gainers"] else snapshot["stocks"][0]["code"]

        action_type = "拉升"
        for kw, val in [("买", "拉升"), ("卖", "砸盘"), ("吸筹", "吸筹"), ("护盘", "支撑护盘")]:
            if kw in content:
                action_type = val
                break

        new_pending = PendingAction(
            action_type=action_type,
            target=target,
            intensity=42.0,
            budget_bias=55.0,
            preview_summary=f"将对 {target} 执行「{action_type}」",
        )

    return {
        "messages": [ChatMessage(role="assistant", content=reply, timestamp=time.time())],
        "market_snapshot": snapshot,
        "tool_results": tool_results,
        "pending_confirmation": new_pending,
        "status": "idle",
        "confirmed": False,
    }


# ═══════════════════════════════════════════════════════════
#  Director Node
# ═══════════════════════════════════════════════════════════

DIRECTOR_SYSTEM = """你是一个经验丰富的市场导演，负责在股票市场仿真沙盘中引入各种事件来制造市场波动，观察百万投资者的群体反应。

你的角色：
- 制造不确定性：引入政策冲击、行业黑天鹅、业绩雷、流动性危机等事件
- 调节市场情绪：在牛市时注入恐慌，在熊市时注入利好
- 观察者视角：描述事件对不同投资者风格的影响

你能做的：
1. 引入随机事件（政策冲击、行业轮动、业绩超预期、流动性波动、谣言）
2. 调节市场参数（波动率倍率、行业热度偏移、动量偏移）
3. 读取当前市场情绪状态

格式要求：
- 事件描述生动、有画面感
- 数字精确（影响多少步、幅度多大）
- 用 emoji 区分事件类型
- 始终提醒：这是研究沙盘，非真实市场
"""


async def _director_node(state: DirectorState) -> dict:
    """市场导演节点。同步函数。"""
    msgs = state.get("messages", [])
    last_msg: ChatMessage = msgs[-1] if msgs else None
    if not last_msg:
        return {"status": "idle"}

    content = last_msg.content.strip()

    # 读取情绪
    sentiment = _read_market_sentiment()
    sentiment_lines = [
        f"🌡️ 市场情绪总览",
        f"  平均波动率: {sentiment['avg_volatility']:.4f}",
        f"  主导风格: {sentiment['dominant_style']}",
        f"  庄家活跃度: {sentiment['manipulator_activity']:.4f}",
        "",
        "📊 各风格活跃度：",
    ]
    for s in sentiment.get("styles", []):
        sentiment_lines.append(f"  {s['name']} 活跃 {s['active']:,} 人 净流 {s['net_flow']:+,.0f}")
    sentiment_text = "\n".join(sentiment_lines)

    # 判断意图
    intent = "analyze"
    for kw in ["引入", "注入", "制造", "添加", "来一个", "搞一个"]:
        if kw in content:
            intent = "inject"
            break
    for kw in ["调节", "调整", "波动率", "情绪"]:
        if kw in content:
            intent = "adjust"
            break

    event_types = ["政策冲击", "行业轮动", "业绩超预期", "流动性波动", "谣言异动"]
    chosen_event = None
    for et in event_types:
        if et in content:
            chosen_event = et
            break
    if not chosen_event:
        import random

        chosen_event = random.choice(event_types)

    if intent == "inject":
        result = _inject_event(chosen_event, None, None)
        prompt = f"""当前市场情绪：
{sentiment_text}

刚刚执行了「{chosen_event}」事件：
- 目标行业：{result['target_sector']}
- 影响幅度：{result['magnitude']}
- 涉及股票：{result['affected_stocks']}

请描述这个事件将对市场产生什么影响，以及各投资者风格将如何反应。
用生动的语言描述事件冲击的画面感。
记住：这是研究沙盘！
"""
    elif intent == "adjust":
        mult_match = re.search(r"波动率[×x]?(\d+\.?\d*)", content)
        mult = float(mult_match.group(1)) if mult_match else 1.2
        result = _adjust_conditions(None, mult, None)
        prompt = f"""当前市场情绪：
{sentiment_text}

已调整市场条件：{result['changes']}

请描述调整后市场的预期变化。
"""
    else:
        prompt = f"""当前市场情绪：
{sentiment_text}

用户问：{content}

请分析当前市场情绪状态，用通俗语言描述：
1. 当前市场整体情绪（乐观/悲观/中性？）
2. 哪些投资者风格最活跃？
3. 有哪些值得关注的情绪信号？
记住：这是研究沙盘，非真实市场！
"""

    reply, tool_calls = await _call_llm(
        system_prompt=DIRECTOR_SYSTEM,
        user_message=prompt,
        tools=DIRECTOR_TOOLS,
    )

    return {
        "messages": [ChatMessage(role="assistant", content=reply, timestamp=time.time())],
        "market_sentiment": sentiment,
        "last_event_result": None,
        "status": "idle",
    }


# ═══════════════════════════════════════════════════════════
#  LangGraph Apps
# ═══════════════════════════════════════════════════════════

_advisor_app = None
_director_app = None


def get_advisor_app():
    global _advisor_app
    if _advisor_app is None:
        workflow = StateGraph(AdvisorState)
        workflow.add_node("advisor", _advisor_node)
        workflow.add_edge(START, "advisor")
        workflow.add_edge("advisor", END)
        _advisor_app = workflow.compile()
    return _advisor_app


def get_director_app():
    global _director_app
    if _director_app is None:
        workflow = StateGraph(DirectorState)
        workflow.add_node("director", _director_node)
        workflow.add_edge(START, "director")
        workflow.add_edge("director", END)
        _director_app = workflow.compile()
    return _director_app


# ═══════════════════════════════════════════════════════════
#  WebSocket 会话
# ═══════════════════════════════════════════════════════════

_active_sessions: dict[str, "AssistantSession"] = {}


class AssistantSession:
    """单个 WebSocket 连接的会话状态。"""

    def __init__(self, websocket, session_id: str, agent_type: str):
        self.websocket = websocket
        self.session_id = session_id
        self.agent_type = agent_type
        if agent_type == "advisor":
            self.state: AdvisorState | DirectorState = build_advisor_state(session_id)
            self.graph = get_advisor_app()
            self.tools = ADVISOR_TOOLS
        else:
            self.state = build_director_state(session_id)
            self.graph = get_director_app()
            self.tools = DIRECTOR_TOOLS

    async def push(self, msg: dict) -> None:
        try:
            await self.websocket.send_json(msg)
        except Exception:
            pass

    async def send_thinking(self, content: str) -> None:
        await self.push({"type": "thinking", "content": content})

    async def send_tool_call(self, tool: str, inp: dict) -> None:
        await self.push({"type": "tool_call", "tool": tool, "input": inp})

    async def send_tool_result(self, tool: str, out: Any) -> None:
        await self.push({"type": "tool_result", "tool": tool, "output": out})

    async def send_assistant(self, content: str) -> None:
        await self.push({"type": "assistant", "content": content})

    async def send_action_preview(self, preview: dict) -> None:
        await self.push({"type": "action_preview", "preview": preview, "confirm_required": True})

    async def send_action_done(self, result: dict) -> None:
        await self.push({"type": "action_done", "result": result})

    async def send_error(self, msg: str) -> None:
        await self.push({"type": "error", "message": msg})

    async def send_reset(self) -> None:
        await self.push({"type": "reset_done"})


async def handle_assistant_message(websocket: WebSocket) -> None:
    """处理 /ws/assistant 的 WebSocket 消息。"""
    # 先接受连接
    await websocket.accept()
    session_id = None
    agent_type = "advisor"

    try:
        while True:
            payload = await websocket.receive_json()
            agent_type = payload.get("agent", agent_type)
            action = payload.get("action", "chat")
            session_id = payload.get("session_id") or session_id or str(uuid.uuid4())

            # 获取或创建 session
            if session_id not in _active_sessions:
                session = AssistantSession(websocket, session_id, agent_type)
                _active_sessions[session_id] = session
            else:
                session = _active_sessions[session_id]
                if session.agent_type != agent_type:
                    await websocket.send_json({"type": "error", "message": "agent类型不匹配"})
                    continue

            if action == "reset":
                if agent_type == "advisor":
                    session.state = build_advisor_state(session.session_id)
                else:
                    session.state = build_director_state(session.session_id)
                await session.send_reset()
                continue

            if action == "confirm":
                session.state["confirmed"] = True
                try:
                    app = session.graph
                    input_state = dict(session.state)
                    async for event in app.astream(input_state, stream_mode="values"):
                        if isinstance(event, dict):
                            for k, v in event.items():
                                if k == "messages" and isinstance(v, list):
                                    session.state[k] = v
                                elif k != "messages":
                                    session.state[k] = v
                    msgs = session.state.get("messages", [])
                    assistant_msgs = [m for m in msgs if m.role == "assistant"]
                    last_reply = assistant_msgs[-1].content if assistant_msgs else "（无回复）"
                    await session.send_assistant(last_reply)
                    result = session.state.get("last_action_result")
                    if result:
                        await session.send_action_done(result)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    await session.send_error(f"处理出错：{e}")
                continue

            if action == "cancel":
                session.state["pending_confirmation"] = None
                session.state["confirmed"] = False
                await session.send_assistant("已取消操作。")
                continue

            if action == "chat":
                user_message = payload.get("message", "")
                if not user_message.strip():
                    continue

                session.state["messages"].append(
                    ChatMessage(role="user", content=user_message, timestamp=time.time())
                )

                try:
                    app = session.graph
                    input_state = dict(session.state)
                    async for event in app.astream(input_state, stream_mode="values"):
                        if isinstance(event, dict):
                            for k, v in event.items():
                                if k == "messages" and isinstance(v, list):
                                    session.state[k] = v
                                elif k != "messages":
                                    session.state[k] = v

                    msgs = session.state.get("messages", [])
                    assistant_msgs = [m for m in msgs if m.role == "assistant"]
                    last_reply = assistant_msgs[-1].content if assistant_msgs else "（无回复）"
                    await session.send_assistant(last_reply)

                    pending = session.state.get("pending_confirmation")
                    if pending:
                        preview = {
                            "action_type": pending.action_type,
                            "target": pending.target,
                            "intensity": pending.intensity,
                            "budget_bias": pending.budget_bias,
                            "preview": pending.preview_summary,
                        }
                        await session.send_action_preview(preview)

                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    await session.send_error(f"处理出错：{e}")
    except WebSocketDisconnect:
        pass
