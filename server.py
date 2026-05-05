from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from market_agent.advisor.portfolio import portfolio
from market_agent.loop import AgentLoop
from market_models import (
    ManipulatorActionRequest,
    MarketConfig,
    SimulationStepRequest,
)
from replay_store import ReplayStore
from simulation import MarketSimulation


INDEX_PATH = Path(__file__).with_name("index.html")


@dataclass
class ConnectionState:
    websocket: WebSocket


class SimulationHub:
    def __init__(self) -> None:
        self.replay_store = ReplayStore()
        self.defaults = MarketConfig()
        self.simulation = MarketSimulation(self.defaults, replay_store=self.replay_store)
        self.connections: list[ConnectionState] = []
        self._loop_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self.steps_per_broadcast = 3
        self.scenario = "baseline"
        self._sent_event_ids: set[str] = set()
        self.agent_loop = AgentLoop(lambda: self)

    async def ensure_loop(self) -> None:
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._background_loop())
        self.agent_loop.start()

    async def _background_loop(self) -> None:
        while True:
            await asyncio.sleep(self.simulation.config.realtime_interval_seconds)
            if not self.simulation.running or self.simulation.paused:
                continue
            async with self._lock:
                frame = self.simulation.step_many(self.steps_per_broadcast)
            await self.broadcast_frame(frame, status_message="")

    def _build_config(self, payload: dict[str, Any] | None = None) -> MarketConfig:
        payload = payload or {}
        if isinstance(payload.get("config"), dict):
            config = MarketConfig.model_validate(payload["config"])
        else:
            config = self.defaults.model_copy(deep=True)
        num_investors = payload.get("investor_count") or payload.get("num_investors")
        if num_investors is not None:
            config.num_investors = int(num_investors)
        num_stocks = payload.get("stock_count") or payload.get("num_stocks")
        if num_stocks is not None:
            config.num_stocks = int(num_stocks)
        seed = payload.get("seed") or payload.get("random_seed")
        if seed is not None:
            config.seed = int(seed)
        realtime = payload.get("realtime_interval_seconds")
        if realtime is not None:
            config.realtime_interval_seconds = float(realtime)
        return config

    def _apply_scenario(self, scenario: str) -> None:
        self.scenario = scenario
        if scenario == "bull":
            self.simulation.sector_shock += 0.02
            self.simulation.stock_event_signal += 0.01
            self.simulation.momentum += 0.006
        elif scenario == "bear":
            self.simulation.sector_shock -= 0.02
            self.simulation.stock_event_signal -= 0.01
            self.simulation.momentum -= 0.008
            self.simulation.volatility *= 1.12
        elif scenario == "stress":
            self.simulation.sector_shock += self.simulation.rng.normal(
                0.0, 0.03, size=self.simulation._sector_count
            ).astype("float32")
            self.simulation.stock_event_signal += self.simulation.rng.normal(
                0.0, 0.02, size=self.simulation._stock_count
            ).astype("float32")
            self.simulation.volatility *= 1.28
        else:
            self.scenario = "baseline"

    def _state_label(self) -> str:
        if self.simulation.paused:
            return "paused"
        if self.simulation.running:
            return "running"
        return "idle"

    def _depth_rows(self, snapshot: Any) -> list[dict[str, int]]:
        return [
            {"buy": int(bid.quantity), "sell": int(ask.quantity)}
            for bid, ask in zip(snapshot.bids, snapshot.asks)
        ]

    def _default_payload(self) -> dict[str, Any]:
        snapshot = self.simulation.export_current_state()
        return {
            "run_id": self.simulation.run_id,
            "scenario": self.scenario,
            "config": self.simulation.config.model_dump(mode="json"),
            "stocks": [self._stock_payload(stock) for stock in snapshot.stock_delta],
            "industries": self._industry_payload(snapshot.market_frame.sector_heat),
            "segments": self._segments_payload(snapshot.segment_stats),
            "account": portfolio.snapshot(),
        }

    def _industry_payload(self, sector_heat: list[float]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for idx, name in enumerate(self.simulation.config.sectors):
            mask = self.simulation.sector_ids == idx
            turnover = float(self.simulation.turnover[mask].sum())
            flow = float((self.simulation.buy_pressure[mask] - self.simulation.sell_pressure[mask]).sum())
            items.append(
                {
                    "name": name,
                    "heat": round(float(sector_heat[idx]) * 100.0, 3),
                    "chg": round(float(sector_heat[idx]) * 100.0, 3),
                    "volume": int(self.simulation.volume[mask].sum()),
                    "flow": round(flow, 2),
                }
            )
        return items

    def _segments_payload(self, segment_stats: Any) -> list[dict[str, Any]]:
        return [
            {
                "name": item.style_name,
                "active": int(item.active_count),
                "avgPos": round(float(item.avg_position_value / max(item.avg_cash + item.avg_position_value, 1e-6)), 4),
                "netBuy": round(float(item.net_flow), 2),
                "pnl": round(float(item.avg_pnl), 2),
            }
            for item in segment_stats.styles
        ]

    def _stock_payload(self, stock: Any) -> dict[str, Any]:
        depth = self._depth_rows(stock.order_book) if stock.order_book else []
        flow = (float(stock.buy_pressure) - float(stock.sell_pressure)) * float(stock.price)
        return {
            "id": str(stock.code),
            "code": str(stock.code),
            "name": str(stock.name),
            "sector": str(stock.sector),
            "price": round(float(stock.price), 3),
            "prev_close": round(float(stock.prev_close), 3),
            "open": round(float(stock.open), 3),
            "high": round(float(stock.high), 3),
            "low": round(float(stock.low), 3),
            "change": round(float(stock.change_pct) * 100.0, 3),
            "volume": int(stock.volume),
            "flow": round(flow, 2),
            "order_bias": round(float(stock.imbalance) * 5.0, 3),
            "volatility": round(float(stock.volatility), 4),
            "manipulated": bool(stock.manipulated),
            "depth": depth,
        }

    def _market_message(self, frame: Any) -> dict[str, Any]:
        summary = ""
        if frame.step_index % 16 == 0:
            summary = (
                f"指数 {frame.market_index:.2f}，上涨 {frame.breadth_up} / 下跌 {frame.breadth_down}，"
                f"成交额 {frame.total_turnover:,.0f}。"
            )
        return {
            "type": "market_frame",
            "time": int(frame.step_index),
            "index": round(float(frame.market_index), 3),
            "summary": summary,
            "breadth_up": int(frame.breadth_up),
            "breadth_down": int(frame.breadth_down),
            "turnover": float(frame.total_turnover),
            "avg_volatility": float(frame.avg_volatility),
            "sectors": list(self.simulation.config.sectors),
            "sector_heat": [float(x) for x in frame.sector_heat],
            "manipulator_activity": float(frame.manipulator_activity),
        }

    def _stock_messages(self, snapshot: Any) -> list[dict[str, Any]]:
        return [{"type": "stock_delta", **self._stock_payload(stock)} for stock in snapshot.stock_delta]

    def _trade_tape_message(self, snapshot: Any) -> dict[str, Any]:
        return {
            "type": "trade_tape",
            "trades": [
                {
                    "code": item.stock_code,
                    "price": round(float(item.price), 3),
                    "qty": int(item.quantity),
                    "side": item.side,
                    "source": item.note,
                    "note": f"冲击 {float(item.impact) * 100:.2f}%",
                    "time": int(snapshot.step_index),
                }
                for item in snapshot.trade_tape
            ],
        }

    def _segments_message(self, snapshot: Any) -> dict[str, Any]:
        return {"type": "segment_stats", "segments": self._segments_payload(snapshot.segment_stats), "summary": ""}

    def _event_messages(self, snapshot: Any) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        for event in snapshot.recent_events:
            if event.id in self._sent_event_ids:
                continue
            self._sent_event_ids.add(event.id)
            target = ",".join(event.target_stocks[:3]) if event.target_stocks else (event.target_sector or "market")
            messages.append({
                "type": "manipulation_event",
                "action": event.event_type,
                "target": target,
                "summary": event.description or event.title,
                "budget": round(float(self.simulation.manipulator_state.budget_remaining), 2),
                "stealth": round(float(self.simulation.manipulator_state.stealth), 3),
                "phase": f"{max(event.remaining_steps, 0)} 步剩余",
                "status": self._state_label(),
            })
        return messages

    def _status_message(self, message: str = "") -> dict[str, Any]:
        return {
            "type": "sim_status",
            "status": self._state_label(),
            "running": bool(self.simulation.running and not self.simulation.paused),
            "paused": bool(self.simulation.paused),
            "run_id": self.simulation.run_id,
            "scenario": self.scenario,
            "tick": int(self.simulation.step_index),
            "demo": False,
            "message": message,
            "investors": int(self.simulation.config.num_investors),
        }

    def _account_message(self) -> dict[str, Any]:
        return {"type": "account_snapshot", "account": portfolio.snapshot()}

    def _playbook_message(self) -> dict[str, Any]:
        pb = portfolio.active_playbook()
        return {
            "type": "playbook_state",
            "active": pb.model_dump(mode="json") if pb else None,
            "recent": [p.model_dump(mode="json") for p in portfolio.director_playbooks[-5:]],
            "manipulator": {
                "budget_remaining": round(float(self.simulation.manipulator_state.budget_remaining), 2),
                "mode": self.simulation.manipulator_state.mode,
                "last_action": self.simulation.manipulator_state.last_action,
            },
        }

    def _news_message(self) -> dict[str, Any]:
        return {
            "type": "news_feed",
            "news": [n.model_dump(mode="json") for n in portfolio.news_feed[-20:]],
        }

    async def broadcast_frame(self, snapshot: Any, status_message: str = "") -> None:
        # 刷新账户价格
        price_map = {str(s.code): float(s.price) for s in snapshot.stock_delta}
        name_map = {str(s.code): str(s.name) for s in snapshot.stock_delta}
        sector_map = {str(s.code): str(s.sector) for s in snapshot.stock_delta}
        portfolio.refresh_prices(price_map, name_map, sector_map)
        portfolio.mark_equity(int(snapshot.step_index))

        stale: list[ConnectionState] = []
        messages = [
            self._status_message(status_message),
            self._market_message(snapshot.market_frame),
            *self._stock_messages(snapshot),
            self._trade_tape_message(snapshot),
            self._segments_message(snapshot),
            *self._event_messages(snapshot),
            self._account_message(),
            self._playbook_message(),
            self._news_message(),
        ]
        for conn in list(self.connections):
            try:
                for message in messages:
                    await conn.websocket.send_json(message)
            except Exception:
                stale.append(conn)
        for conn in stale:
            await self.unregister(conn)

    async def register(self, websocket: WebSocket) -> ConnectionState:
        await websocket.accept()
        conn = ConnectionState(websocket=websocket)
        self.connections.append(conn)
        snapshot = self.simulation.export_current_state()
        await self.broadcast_frame(snapshot, status_message="")
        return conn

    async def unregister(self, conn: ConnectionState) -> None:
        if conn in self.connections:
            self.connections.remove(conn)

    async def start(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            speed = payload.get("speed") or payload.get("auto_speed")
            if speed is not None:
                self.steps_per_broadcast = max(1, min(10, int(round(float(speed)))))
            scenario = str(payload.get("scenario", self.scenario))
            needs_reset = any(
                key in payload for key in ("config", "investor_count", "num_investors", "seed", "random_seed")
            ) or scenario != self.scenario
            if needs_reset:
                config = self._build_config(payload)
                self.simulation = MarketSimulation(config, replay_store=self.replay_store)
                self._sent_event_ids.clear()
                portfolio.reset()
                self.agent_loop.reset_counters()
                self._apply_scenario(scenario)
            snapshot = self.simulation.start()
        status = self._status_message("仿真已启动")
        await self.broadcast_frame(snapshot, status_message="仿真已启动")
        return {"status": status, "sim_status": status, "frame": snapshot.model_dump(mode="json")}

    async def pause(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            paused = payload.get("paused")
            result = self.simulation.pause(paused)
            snapshot = self.simulation.export_current_state()
        status = {
            "status": self._state_label(),
            "run_id": result.run_id,
            "scenario": self.scenario,
            "tick": int(result.step_index),
            "demo": False,
            "message": result.message or ("已暂停" if result.paused else "运行中"),
        }
        await self.broadcast_frame(snapshot, status_message=status["message"])
        return {"status": status, "sim_status": status, "frame": snapshot.model_dump(mode="json")}

    async def reset(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            config = self._build_config(payload)
            self.simulation = MarketSimulation(config, replay_store=self.replay_store)
            self._sent_event_ids.clear()
            portfolio.reset()
            self.agent_loop.reset_counters()
            self.steps_per_broadcast = max(1, min(10, int(round(float(payload.get("speed", self.steps_per_broadcast))))))
            self._apply_scenario(str(payload.get("scenario", "baseline")))
            snapshot = self.simulation.export_current_state()
        status = self._status_message("仿真已重置")
        await self.broadcast_frame(snapshot, status_message="仿真已重置")
        return {"status": status, "sim_status": status, "frame": snapshot.model_dump(mode="json")}

    async def step(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = SimulationStepRequest(steps=int(payload.get("steps", 1)))
        async with self._lock:
            was_running = self.simulation.running and not self.simulation.paused
            snapshot = self.simulation.step_many(request.steps)
            if not was_running:
                self.simulation.running = False
                self.simulation.paused = True
        status = self._status_message("手动步进")
        await self.broadcast_frame(snapshot, status_message="手动步进")
        return {"status": status, "sim_status": status, "frame": snapshot.model_dump(mode="json")}

    async def manipulator_action(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_action = str(payload.get("action") or payload.get("action_type") or "support").lower()
        action_map = {
            "支撑护盘": "support", "拉升": "pump", "砸盘": "dump",
            "对倒": "wash", "吸筹": "split", "消息冲击": "shock",
        }
        action_type = action_map.get(raw_action) or {"absorb": "split", "shock": "shock"}.get(raw_action, raw_action)
        target = str(payload.get("target", "")).upper()
        targets = payload.get("target_stocks") or ([target] if target else [])
        request = ManipulatorActionRequest(
            action_type=action_type,
            target_stocks=targets,
            target_sector=payload.get("target_sector"),
            strength=max(0.05, min(10.0, float(payload.get("strength") or payload.get("intensity", 1.0)) / 20.0)),
            duration_steps=max(1, min(10_000, int(payload.get("duration_steps") or 18))),
            stealth=max(0.0, min(1.0, float(payload.get("stealth") or payload.get("budget_bias", 50)) / 100.0)),
            note=str(payload.get("note") or ""),
        )
        async with self._lock:
            try:
                event = self.simulation.apply_manipulator_action(request)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            snapshot = self.simulation.export_current_state()
        status = self._status_message(f"人工操盘 {action_type}")
        manipulation_event = {
            "action": event.event_type,
            "target": ",".join(event.target_stocks[:3]) if event.target_stocks else (event.target_sector or "market"),
            "summary": event.description or event.title,
            "budget": round(float(self.simulation.manipulator_state.budget_remaining), 2),
            "stealth": round(float(self.simulation.manipulator_state.stealth), 3),
            "phase": f"{event.remaining_steps} 步剩余",
            "status": self._state_label(),
        }
        await self.broadcast_frame(snapshot, status_message=f"人工操盘 {action_type}")
        return {
            "status": status,
            "sim_status": status,
            "frame": snapshot.model_dump(mode="json"),
            "event": event.model_dump(mode="json"),
            "manipulation_event": manipulation_event,
        }


hub = SimulationHub()

app = FastAPI(title="Million Market Lab")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup() -> None:
    await hub.ensure_loop()


@app.get("/")
async def root() -> FileResponse:
    return FileResponse(INDEX_PATH)


@app.get("/index.html")
async def index() -> FileResponse:
    return FileResponse(INDEX_PATH)


@app.get("/api/config/defaults")
async def defaults() -> dict[str, Any]:
    payload = hub._default_payload()
    payload["num_stocks"] = hub.simulation.config.num_stocks
    payload["num_investors"] = hub.simulation.config.num_investors
    payload["sectors"] = hub.simulation.config.sectors
    return payload


@app.post("/api/sim/start")
async def start_sim(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
    await hub.ensure_loop()
    return await hub.start(payload)


@app.post("/api/sim/pause")
async def pause_sim(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
    return await hub.pause(payload)


@app.post("/api/sim/reset")
async def reset_sim(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
    return await hub.reset(payload)


@app.post("/api/sim/step")
async def step_sim(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
    return await hub.step(payload)


@app.post("/api/manipulator/action")
async def manipulator_action(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
    return await hub.manipulator_action(payload)


@app.get("/api/account/snapshot")
async def account_snapshot() -> dict[str, Any]:
    return portfolio.snapshot()


@app.get("/api/playbook/active")
async def playbook_active() -> dict[str, Any]:
    pb = portfolio.active_playbook()
    return {
        "active": pb.model_dump(mode="json") if pb else None,
        "recent": [p.model_dump(mode="json") for p in portfolio.director_playbooks[-5:]],
    }


@app.get("/api/news/recent")
async def news_recent(limit: int = 30) -> dict[str, Any]:
    limit = max(1, min(100, limit))
    return {"news": [n.model_dump(mode="json") for n in portfolio.news_feed[-limit:]]}


@app.post("/api/user/hint")
async def user_hint(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
    hint = str(payload.get("hint", "")).strip()
    portfolio.set_user_hint(hint)
    portfolio.push_advisor_message("user", hint, int(hub.simulation.step_index))
    return {"ok": True, "hint": portfolio.account.user_hint}


@app.post("/api/user/manual_trade")
async def user_manual_trade(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
    """允许用户亲自下单（覆盖顾问决策）。"""
    code = str(payload.get("code", ""))
    side = str(payload.get("side", "buy")).lower()
    qty = int(payload.get("qty", 0) or 0)
    snapshot = hub.simulation.export_current_state()
    price_map = {str(s.code): (float(s.price), str(s.name), str(s.sector)) for s in snapshot.stock_delta}
    if code not in price_map:
        raise HTTPException(status_code=400, detail="股票不存在")
    price, name, sector = price_map[code]
    if side == "buy":
        trade = portfolio.buy(
            step=int(hub.simulation.step_index),
            code=code,
            qty=qty,
            price=price,
            name=name,
            sector=sector,
            reason="用户手动下单",
            source="user",
        )
    else:
        trade = portfolio.sell(
            step=int(hub.simulation.step_index),
            code=code,
            qty=qty,
            price=price,
            reason="用户手动下单",
            source="user",
        )
    if trade is None:
        raise HTTPException(status_code=400, detail="成交失败：资金/持仓不足")
    await hub.broadcast_frame(snapshot, status_message=f"用户 {side} {code}")
    return {"ok": True, "trade": trade.model_dump(mode="json"), "account": portfolio.snapshot()}


@app.get("/api/replay/{run_id}")
async def replay(run_id: str) -> dict[str, Any]:
    record = hub.replay_store.latest() if run_id == "latest" else hub.replay_store.get_replay(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Replay run not found")
    return record.model_dump(mode="json")


@app.websocket("/ws/market")
async def market_ws(websocket: WebSocket) -> None:
    conn = await hub.register(websocket)
    try:
        while True:
            payload = await websocket.receive_json()
            action = payload.get("action")
            if action == "subscribe":
                speed = payload.get("speed")
                if speed is not None:
                    hub.steps_per_broadcast = max(1, min(10, int(round(float(speed)))))
                await hub.broadcast_frame(hub.simulation.export_current_state(), status_message="")
            elif action == "ping":
                await websocket.send_json({"type": "pong", "tick": int(hub.simulation.step_index)})
            elif action == "hint":
                hint = str(payload.get("message", ""))
                portfolio.set_user_hint(hint)
                portfolio.push_advisor_message("user", hint, int(hub.simulation.step_index))
                await websocket.send_json({
                    "type": "user_hint_ack",
                    "hint": portfolio.account.user_hint,
                })
    except WebSocketDisconnect:
        await hub.unregister(conn)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)


manager = hub
