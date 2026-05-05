"""庄家 AI 预算与隐蔽度管理。"""
from __future__ import annotations

from market_models import Playbook


def apply_phase_cost(playbook: Playbook, cost: float) -> None:
    playbook.budget_used = min(playbook.total_budget, playbook.budget_used + max(0.0, cost))


def decay_stealth(playbook: Playbook, phase_name: str) -> None:
    table = {
        "accumulate": +0.02,
        "pump": -0.04,
        "distribute": -0.01,
        "dump": -0.05,
        "cooldown": +0.03,
    }
    playbook.stealth = float(max(0.0, min(1.0, playbook.stealth + table.get(phase_name, 0.0))))
