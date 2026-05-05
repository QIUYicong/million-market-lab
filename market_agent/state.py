"""
Shared chat state definitions for both agents.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str = Field(description="'user' 或 'assistant'")
    content: str = Field(description="消息正文")
    timestamp: float = Field(description="Unix timestamp")


class PendingAction(BaseModel):
    action_type: str = Field(description="动作类型：pump/dump/support/wash/absorb/shock")
    target: str = Field(description="目标股票代码")
    intensity: float = Field(description="强度 0-10")
    budget_bias: float = Field(description="预算偏好 0-100")
    preview_summary: str = Field(description="操作的预览说明")


# ── Advisor State ──────────────────────────────────────────────

class AdvisorState(TypedDict):
    session_id: str
    messages: Annotated[List[ChatMessage], operator.add]
    market_snapshot: Dict[str, Any] | None
    last_action_result: Dict[str, Any] | None
    pending_confirmation: PendingAction | None
    status: str  # "idle" | "reading" | "confirming" | "executing"
    confirmed: bool  # 用户是否确认了 pending action


# ── Director State ──────────────────────────────────────────────

class DirectorState(TypedDict):
    session_id: str
    messages: Annotated[List[ChatMessage], operator.add]
    market_sentiment: Dict[str, Any] | None
    last_event_result: Dict[str, Any] | None
    status: str  # "idle" | "reading" | "executing"


def merge_dict(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """LangGraph 状态更新时使用的浅合并。"""
    merged = a.copy()
    merged.update(b)
    return merged


def build_advisor_state(session_id: str) -> AdvisorState:
    return {
        "session_id": session_id,
        "messages": [],
        "market_snapshot": None,
        "last_action_result": None,
        "pending_confirmation": None,
        "status": "idle",
        "confirmed": False,
    }


def build_director_state(session_id: str) -> DirectorState:
    return {
        "session_id": session_id,
        "messages": [],
        "market_sentiment": None,
        "last_event_result": None,
        "status": "idle",
    }
