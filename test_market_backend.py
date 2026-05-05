from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from market_models import MarketConfig, ManipulatorActionRequest  # noqa: E402
from market_agent.advisor.node import _parse_decision  # noqa: E402
from market_agent.director.node import _extract_json  # noqa: E402
from server import app, manager  # noqa: E402
from simulation import MarketSimulation  # noqa: E402


client = TestClient(app)


def test_defaults_endpoint() -> None:
    response = client.get("/api/config/defaults")
    assert response.status_code == 200
    data = response.json()
    assert data["num_stocks"] == 100
    assert data["num_investors"] == 1_000_000
    assert len(data["sectors"]) == 10


def test_start_step_and_replay() -> None:
    start = client.post("/api/sim/start", json={})
    assert start.status_code == 200
    payload = start.json()
    run_id = payload["status"]["run_id"]
    assert payload["status"]["running"] is True
    assert payload["frame"]["stock_delta"]

    step = client.post("/api/sim/step", json={"steps": 2})
    assert step.status_code == 200
    frame = step.json()["frame"]
    assert frame["step_index"] >= 2
    assert len(frame["stock_delta"]) == 100

    action = client.post(
        "/api/manipulator/action",
        json={
            "action_type": "pump",
            "target_sector": "Technology",
            "strength": 0.9,
            "duration_steps": 8,
            "stealth": 0.7,
            "note": "test pump",
        },
    )
    assert action.status_code == 200
    assert action.json()["event"]["event_type"] == "manipulation_pump"

    replay = client.get(f"/api/replay/{run_id}")
    assert replay.status_code == 200
    replay_data = replay.json()
    assert replay_data["run_id"] == run_id
    assert len(replay_data["frames"]) >= 3

    client.post("/api/sim/reset", json={})


def test_websocket_initial_messages() -> None:
    client.post("/api/sim/reset", json={})
    with client.websocket_connect("/ws/market") as websocket:
        first = websocket.receive_json()
        second = websocket.receive_json()
        assert first["type"] == "sim_status"
        assert second["type"] == "market_frame"
        seen_stock = False
        for _ in range(6):
            message = websocket.receive_json()
            if message["type"] == "stock_delta":
                seen_stock = True
                break
        assert seen_stock


def test_simulation_vectorized_step_changes_prices() -> None:
    sim = MarketSimulation(MarketConfig(num_investors=50_000, realtime_interval_seconds=0.01))
    before = sim.prices.copy()
    frame = sim.step()
    assert frame.step_index == 1
    assert len(frame.stock_delta) == 100
    assert np.any(sim.prices != before)
    assert sim.segment_stats.overall_active >= 0


def test_manipulator_action_updates_state() -> None:
    sim = MarketSimulation(MarketConfig(num_investors=20_000))
    event = sim.apply_manipulator_action(
        ManipulatorActionRequest(
            action_type="support",
            target_sector="Finance",
            strength=0.6,
            duration_steps=5,
            stealth=0.4,
            note="support finance",
        )
    )
    assert event.event_type == "manipulation_support"
    assert sim.manipulator_state.mode == "support"
    assert sim.manipulator_state.budget_remaining < sim.config.manipulator_budget


def test_advisor_parse_decision_ignores_thinking_braces() -> None:
    payload = {
        "decision": "buy",
        "code": "TECH01",
        "qty": 100,
        "reasoning": "ok",
        "confidence": 0.8,
        "signals": {"momentum": 0.3},
    }
    raw = "思考草稿 {先列要点}\n" + json.dumps(payload, ensure_ascii=False)
    decision = _parse_decision(step=12, raw=raw)
    assert decision is not None
    assert decision.decision == "buy"
    assert decision.code == "TECH01"


def test_director_extract_json_ignores_thinking_braces() -> None:
    payload = {
        "mode": "new_playbook",
        "style": "balanced",
        "target_sector": "Technology",
        "target_stocks": ["TECH01"],
        "rationale": "ok",
        "news": {"headline": "h", "body": "b", "sentiment": 0.2, "is_fake": True},
    }
    raw = "推理片段 {草稿}\n" + json.dumps(payload, ensure_ascii=False)
    data = _extract_json(raw)
    assert data is not None
    assert data["mode"] == "new_playbook"
