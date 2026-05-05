"""庄家 AI 剧本：多阶段操盘状态机。"""
from __future__ import annotations

from typing import Any, List

from market_models import Playbook, PlaybookPhase


def default_phases(total_budget: float, seed_style: str = "balanced") -> List[PlaybookPhase]:
    """根据 style 生成 4 阶段默认剧本。"""
    styles: dict[str, list[dict[str, Any]]] = {
        "balanced": [
            {"name": "accumulate", "steps": 48, "target": 0.012, "budget_pct": 0.35},
            {"name": "pump",       "steps": 36, "target": 0.05,  "budget_pct": 0.30},
            {"name": "distribute", "steps": 30, "target": -0.002,"budget_pct": 0.15},
            {"name": "dump",       "steps": 24, "target": -0.03, "budget_pct": 0.15},
            {"name": "cooldown",   "steps": 18, "target": 0.0,   "budget_pct": 0.05},
        ],
        "aggressive": [
            {"name": "accumulate", "steps": 28, "target": 0.008, "budget_pct": 0.25},
            {"name": "pump",       "steps": 50, "target": 0.08,  "budget_pct": 0.45},
            {"name": "distribute", "steps": 20, "target": 0.0,   "budget_pct": 0.10},
            {"name": "dump",       "steps": 30, "target": -0.05, "budget_pct": 0.15},
            {"name": "cooldown",   "steps": 12, "target": 0.0,   "budget_pct": 0.05},
        ],
        "stealth": [
            {"name": "accumulate", "steps": 80, "target": 0.005, "budget_pct": 0.45},
            {"name": "pump",       "steps": 40, "target": 0.03,  "budget_pct": 0.25},
            {"name": "distribute", "steps": 60, "target": 0.0,   "budget_pct": 0.20},
            {"name": "dump",       "steps": 20, "target": -0.02, "budget_pct": 0.10},
            {"name": "cooldown",   "steps": 24, "target": 0.0,   "budget_pct": 0.0},
        ],
        "ambush": [
            {"name": "accumulate", "steps": 18, "target": 0.003, "budget_pct": 0.15},
            {"name": "pump",       "steps": 24, "target": 0.09,  "budget_pct": 0.50},
            {"name": "dump",       "steps": 36, "target": -0.06, "budget_pct": 0.30},
            {"name": "cooldown",   "steps": 20, "target": 0.0,   "budget_pct": 0.05},
        ],
    }
    template = styles.get(seed_style, styles["balanced"])
    return [
        PlaybookPhase(
            name=p["name"],
            remaining_steps=int(p["steps"]),
            target_change=float(p["target"]),
            budget_allocated=float(total_budget) * float(p["budget_pct"]),
        )
        for p in template
    ]


def phase_to_action(phase: PlaybookPhase) -> dict[str, Any]:
    """把当前 phase 翻译成 simulation 可执行的动作参数。"""
    mapping = {
        "accumulate": {"action_type": "split",   "strength": 1.8, "duration": 12, "stealth": 0.80},
        "pump":       {"action_type": "pump",    "strength": 3.5, "duration": 12, "stealth": 0.40},
        "distribute": {"action_type": "wash",    "strength": 1.8, "duration": 10, "stealth": 0.65},
        "dump":       {"action_type": "dump",    "strength": 3.2, "duration": 12, "stealth": 0.30},
        "cooldown":   {"action_type": "support", "strength": 0.8, "duration": 10, "stealth": 0.85},
    }
    return mapping.get(phase.name, mapping["cooldown"])


def advance_phase(playbook: Playbook, step: int) -> bool:
    """推进剧本进度。返回 True 表示剧本仍然活跃。"""
    if playbook.status != "active":
        return False
    phases = playbook.phases
    if not phases or playbook.current_phase_idx >= len(phases):
        playbook.status = "completed"
        return False
    current = phases[playbook.current_phase_idx]
    current.remaining_steps = max(0, current.remaining_steps - 1)
    if current.remaining_steps <= 0:
        playbook.current_phase_idx += 1
        if playbook.current_phase_idx >= len(phases):
            playbook.status = "completed"
            return False
    if playbook.budget_used >= playbook.total_budget > 0:
        playbook.status = "completed"
        return False
    return True
