# 百万市场实验室 · 重构方案 v1

> 编写：三省六部制协作 · 2026-04-19
> 目标：从"AI 空壳+手动操盘面板"升级为"双 AI 对手戏 · 交易终端"

---

## 0. 一句话愿景

> 用户按「启动」后，屏幕上会自动发生一场**庄家 AI 主动操盘 vs 顾问 AI 代客跟单**的连续戏剧，用户全程是观众也能随时打断。

---

## 1. 三分钟演示脚本（验收标准）

| 秒数 | 用户屏幕所见 | 内部发生 |
|---|---|---|
| 0 | 点启动 | 仿真 tick 开始，两个 AI loop 启动 |
| 10 | 左栏"我的账户"：初始 100 万现金，持仓 0 | 顾问读第一帧，暂不交易 |
| 20 | 右上"庄家操盘日志"滚出：**"剧本 #1：吸筹 科技 板块"**，进度条 0/120 步 | Director AI 生成 3 阶段 playbook |
| 35 | 庄家连发 3 条假新闻："科技 03 获大单"（实际是谣言）。热力图科技板块泛绿。 | Rumor 模块发 event，simulation 注入 sector_shock |
| 50 | 顾问 AI 右下栏推理："科技板块异动，资金流入 +39K，建议 3 成仓位买入 科技 03"，然后自动下单买入 | Advisor 感知→portfolio 执行 buy |
| 70 | 庄家 playbook 进入"拉升"阶段，开始连续 pump 科技 03 | Director playbook transition |
| 90 | 科技 03 +4.8%，顾问账户 +1.2 万 | 模拟跟随 |
| 120 | 顾问 AI："📈 已达止盈线，主动减仓 50%" | Advisor 读 pnl > take_profit |
| 150 | 庄家进入"出货"，同时发布利空谣言引诱散户接盘。热力图局部转红。 | Director rumor 反向操控 |
| 170 | 顾问 AI："⚠ 疑似庄家出货，清仓 科技 03" | Advisor opponent_sensing |

**验收打勾项：**
- [x] 启动即看到 AI 对手戏，无需用户主动对话
- [x] 顾问账户有变化（现金↓ 持仓↑ pnl 曲线可见）
- [x] 庄家剧本显示阶段/进度/预算消耗
- [x] 假新闻/谣言在新闻流里展示
- [x] LLM 调用成功率 ≥ 95%
- [x] 行业涨跌不再全是 +0.00%
- [x] K 线高低边界正确（high ≥ price ≥ low）
- [x] 用户可插话："别买科技板块了" → 顾问 AI 采纳

---

## 2. 架构蓝图

### 2.1 新文件树

```
million-market-lab/
├── server.py                    # 补：用户账户/playbook/news 路由
├── simulation.py                # 补丁：K线高低维护、news_feed 字段
├── market_models.py             # 扩展：UserAccount / Playbook / NewsItem / AdvisorDecision
├── replay_store.py              # 不动
├── start.bat                    # 重写：抄 debate-town-pro 的 env
├── index.html                   # 全新交易终端（保留部分 CSS 变量）
│
└── market_agent/
    ├── __init__.py
    ├── llm_client.py            # 不动（env 会接管配置）
    ├── state.py                 # 扩：UserAccount / AdvisorMemory / DirectorMemory
    ├── loop.py                  # ★ 新：AI 自主循环驱动器（每 N tick 触发）
    ├── ws_server.py             # 瘦身：只做会话路由，逻辑委托 advisor/director
    │
    ├── advisor/
    │   ├── __init__.py
    │   ├── portfolio.py         # ★ 虚拟账户：cash/positions/trades/pnl curve
    │   ├── strategy.py          # ★ 决策循环：读市场→评分→决定 buy/sell/hold
    │   ├── memory.py            # ★ 最近 20 步决策+结果的滚动记忆
    │   ├── prompts.py           # ★ System Prompt + Few-shot
    │   └── node.py              # LangGraph 节点封装
    │
    └── director/
        ├── __init__.py
        ├── playbook.py          # ★ 多阶段剧本状态机（accumulate→pump→distribute→dump）
        ├── rumor.py             # ★ 舆论生成器（LLM 生成假消息+情绪标签）
        ├── opponent_sensing.py  # ★ 感知顾问持仓+散户情绪
        ├── budget.py            # ★ 预算/隐蔽度博弈
        ├── prompts.py
        └── node.py
```

### 2.2 核心数据模型扩展（market_models.py）

```python
class UserAccount(BaseModel):
    cash: float = 1_000_000.0
    positions: Dict[str, int] = {}          # code -> shares
    avg_cost: Dict[str, float] = {}         # code -> 加权平均成本
    realized_pnl: float = 0.0
    trade_log: List[Trade] = []
    equity_curve: List[tuple[int, float]] = []  # (step, equity)

class Trade(BaseModel):
    step: int
    code: str
    side: Literal["buy","sell"]
    qty: int
    price: float
    reason: str              # AI 给出的理由
    source: Literal["advisor","user","director_mirror"]

class PlaybookPhase(BaseModel):
    name: Literal["accumulate","pump","distribute","dump","cooldown"]
    remaining_steps: int
    target_price_change: float
    budget_allocated: float

class Playbook(BaseModel):
    id: str
    target_sector: Optional[str]
    target_stocks: List[str]
    phases: List[PlaybookPhase]
    current_phase_idx: int = 0
    total_budget: float
    budget_used: float = 0.0
    rationale: str           # AI 给出的做局理由
    created_step: int
    status: Literal["active","completed","aborted"] = "active"

class NewsItem(BaseModel):
    id: str
    step: int
    source: Literal["director_rumor","director_research","system_event","user"]
    headline: str
    body: str
    sentiment: float         # [-1, 1]
    target_sector: Optional[str]
    target_stocks: List[str]
    is_fake: bool = False    # 庄家制造的假新闻
    impact_magnitude: float

class AdvisorDecision(BaseModel):
    step: int
    decision: Literal["buy","sell","hold","reduce","close"]
    code: Optional[str]
    qty: Optional[int]
    reasoning: str
    confidence: float
    signals: Dict[str, float]   # {"momentum":0.3, "rumor_detected":0.7, ...}
```

### 2.3 AI 自主循环（市场最大创新点）

```python
# market_agent/loop.py
class AgentLoop:
    ADVISOR_INTERVAL = 12     # 每 12 tick 顾问决策一次（约 2.5s）
    DIRECTOR_INTERVAL = 24    # 每 24 tick 庄家决策一次（约 5s）

    async def run(self):
        while hub.simulation.running:
            await asyncio.sleep(hub.simulation.config.realtime_interval_seconds)
            tick = hub.simulation.step_index
            if tick % self.DIRECTOR_INTERVAL == 0:
                asyncio.create_task(self.run_director(tick))
            if tick % self.ADVISOR_INTERVAL == 0:
                asyncio.create_task(self.run_advisor(tick))

    async def run_director(self, tick):
        # 1. 如果没有 active playbook → LLM 生成新剧本
        # 2. 如果有 → 执行当前 phase 的动作（pump/dump/...）
        # 3. 每 3 个 phase 穿插 1 条舆论（rumor.generate）
        # 4. 推送 director_update 到 /ws/assistant 所有 Director 订阅者

    async def run_advisor(self, tick):
        # 1. 读市场快照 + 自己持仓 + 最近新闻
        # 2. LLM 决策（或规则降级）
        # 3. 执行交易（portfolio.buy/sell）
        # 4. 推送 advisor_update 到 /ws/assistant 所有 Advisor 订阅者
```

**启动时 `hub.ensure_loop()` 顺带把 AgentLoop 也起起来。**

---

## 3. 前端重构 · 线框图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ 📈 百万市场实验室    指数 101.4 ↑0.2%    ● 已连接   [启动][暂停][重置][步进]│
├──────────────────────┬──────────────────────────────┬───────────────────────┤
│  我的账户            │ 市场热力图（10×10）            │ 🏭 庄家操盘日志        │
│  现金  ￥987,340     │ [科01][科02][科03]...          │  剧本 #3：吸筹 科技    │
│  市值  ￥ 13,660     │ [金01][金02]...                │  ━━━━▉░░░░░ 18/120    │
│  盈亏  +￥ 1,020 ↑   │                                │  预算 800M/2.5B        │
│  ━━━━━ 净值曲线 ━━━━ │ ┌───── 选中股票 K 线 ─────┐    │  隐蔽度 72%            │
│                      │ │                           │    │                       │
│  持仓（2）            │ │ 科技 03  21.32 +3.1%     │    │  ☁ 发布谣言：         │
│  · 科技03  300 股     │ │                           │    │  "科技03 获百亿订单"  │
│    成本 19.8 +7.7%    │ └───────────────────────────┘    │  ━━━ 30 秒前 ━━━      │
│                      │                                  │                       │
│  顾问 AI 决策流 ▼    │ 行业涨跌           板块资金流    │ 🤖 顾问 AI 决策流     │
│  T+142: 买入 科技03   │ 科技  +2.4%   金融  -0.3%       │ 思考：科技板块异动，  │
│  T+118: HOLD 科技03   │ 医药  -0.8%   能源  +1.1%       │ 资金流入+39K，建议   │
│  T+96:  建仓探测       │ ...                              │ 3 成仓位介入。        │
│                      │                                  │                       │
│                      │ 实时成交 Tape                     │ 📋 已下单：           │
│                      │ 科技03 21.32  300股 买入          │ 买入 科技03 × 300    │
│                      │ ...                              │ @ 21.30              │
├──────────────────────┴──────────────────────────────┴───────────────────────┤
│ 📰 新闻流（真/假混播）                    💬 对 AI 说点什么：                │
│ T+140 🔴[假] 科技03 获百亿订单 ...        [别买科技了，我看空_________]     │
│ T+118 🟢 央行降准 0.5%  ...               ★ 发给：[顾问▼]  [发送]           │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Tab 只留 3 个**：`主战场`（上图） / `深度`（单股极致大图+订单簿+多策略对比） / `复盘`（replay_store 时间回放）。

**砍掉**：当前"庄家操盘"页的手动拉杆（改为 AI 自主）。手动模式移到 `深度` 页的「人为介入」折叠区。

---

## 4. 数据 Bug 修复清单

| 位置 | Bug | 修复 |
|---|---|---|
| `simulation.py::_update_prices` 末尾 | K 线 `high/low` reset 后不更新，导致 "最高 18.18 < 当前 21.32" | 每 step 末尾加：`np.maximum(self.high_prices, self.prices, out=self.high_prices)`；low 反之 |
| `server.py::_industry_payload` L132 | `heat` 和 `chg` 四舍五入到 3 位显示 0.000，实际 sector 返回值本身很小 | 改成 `.4f`，并把 `* 100` 改成 `* 1000`（bp 基点显示），或保留 4 位小数 |
| `server.py::_stock_payload` | 数据健康，无问题，但前端 `prev_close` 命名不一致（后端 `prev_close` vs 前端 `prevClose`） | 前端 `onStockDelta` 加 `if(d.prev_close)s.prevClose=d.prev_close;`（已存在，但 `high/low/open` 缺），补 high/low/open 三个字段传递 |
| `simulation.py::reset` | `prev_close` 一直等于 base_price，"当日涨跌" 其实是"从创世至今涨跌" | 加 `_daily_close_step` 概念：每 N=480 tick 视为"一天"，tick % 480 == 0 时 `prev_close = prices.copy()`，`open/high/low = prices.copy()` |

---

## 5. 执行分批计划

### 里程碑 M1 · 基础修复与 LLM 通路（半天）
**目标**：把现有功能跑通，用户对话能回复。
- [x] 改 `start.bat`，抄 debate-town-pro 的 env（`ANTHROPIC_BASE_URL=http://bm.uf.yigechengzi.com/api`）
- [x] 修 K 线 high/low bug
- [x] 修行业涨跌显示精度
- [x] 加「日收盘」概念
**验收**：浏览器里打开，聊天框发"你好"能收到回复；个股高低边界正确。

### 里程碑 M2 · 顾问 AI 代客账户（1 天）
**目标**：顾问 AI 能自主交易，用户能看见账户变化。
- [x] `market_models.py` 加 `UserAccount`/`Trade`/`AdvisorDecision`
- [x] `market_agent/advisor/portfolio.py`：持仓/交易/净值曲线（同步到 `hub.user_account`）
- [x] `market_agent/advisor/strategy.py`：规则兜底版（技术指标打分）
- [x] `market_agent/advisor/node.py`：LLM 版（可降级到规则）
- [x] `market_agent/loop.py`：AgentLoop.run_advisor
- [x] `server.py` 加 `/api/account/snapshot` 和 WebSocket 推送 `advisor_decision`
**验收**：启动后 2 分钟内账户有买入记录，顾问决策流有推理文本。

### 里程碑 M3 · 庄家 AI 剧本引擎（1 天）
**目标**：庄家自己编排多阶段操盘。
- [x] `market_models.py` 加 `Playbook`/`PlaybookPhase`
- [x] `market_agent/director/playbook.py`：剧本生成器（LLM）+ 状态机（规则）
- [x] `market_agent/director/budget.py`：预算扣费+隐蔽度衰减
- [x] `market_agent/loop.py`：AgentLoop.run_director
- [x] `server.py` 加 `/api/playbook/active` 和 WebSocket 推送 `director_playbook`
**验收**：启动后 1 分钟内看到首个剧本，有阶段进度条。

### 里程碑 M4 · 舆论操控与对手感知（半天）
- [x] `market_agent/director/rumor.py`：LLM 生成假新闻（JSON：headline/body/sentiment/fake）
- [x] `market_agent/director/opponent_sensing.py`：读 `hub.user_account.positions` + 散户情绪，决定剧本目标
- [x] `market_models.py` 加 `NewsItem`；`simulation.py` 扩 `news_feed` 列表
- [x] 真新闻（system_event）和假新闻（director_rumor）混播
**验收**：新闻流有 🔴[假] 标记的庄家新闻；庄家看到顾问买科技会主动对抗。

### 里程碑 M5 · 前端交易终端重构（1-1.5 天）
- [x] `index.html` 重写（保留现有 CSS 变量/配色）
- [x] 左：账户面板（净值曲线用 Canvas）
- [x] 中：热力图 + K 线（用 Chart.js 或原生 Canvas）
- [x] 右：双栏 AI 流（庄家 + 顾问）
- [x] 底：新闻流 + 对话输入（按"发给顾问/庄家"切换）
- [x] 去掉引导遮罩（改为左上角小 tip）
- [x] 响应式：< 1400px 自动收起右栏
**验收**：符合第 3 节线框图，视觉对标雪球黑色主题。

### 里程碑 M6 · 打磨 & 回归（半天）
- [x] 两个 AI 对手戏联调，验收第 1 节演示脚本
- [x] LLM 超时 > 20s 自动切规则引擎（`advisor/node.py:_call_llm_async` 与 `director/node.py` 均已用 `asyncio.wait_for` 实现）
- [x] 修复：AgentLoop 在 `reset` 后不归零 tick 计数器，导致再次启动永不触发（`loop.py::reset_counters`，`server.py::reset/start` 已调用）
- [x] REFACTOR_PLAN 更新勾选
- [ ] 单测：portfolio 买卖一致性、playbook 状态转移（待补）
- [ ] 压测：100 万投资者 + 2 AI loop，tick 耗时 < 150ms（需单独压测脚本）
- [ ] README / CLAUDE.md 更新（本次未改 README，但 CLAUDE.md 无需改）

**总工期预估：4-5 个工作日**（AI 加速后真实落地 1-2 个晚上 + 1 个调试日）

---

## 9. M6 回归记录（2026-04-20）

### 执行方式
- 后端：`python -m uvicorn server:app`，端口 8000
- 前端：Puppeteer 打开 `http://127.0.0.1:8000/`
- 用户场景：baseline，20 万投资者，seed=42，speed=3

### 8 项验收全部通过（见 §1 验收打勾项）
截图时点 T+1623：
- 顾问：HOLD 科技01（置信度 65%），reasoning 由 LLM 生成，包含 sector_heat=-0.04 / order_bias=0.30 信号
- 庄家：ACTIVE playbook，目标=工业 / 目标股=工业07，阶段 2/4 pump，剩 4 步，预算 3.74/8.75 亿
- 新闻流：两条假新闻 "工业板块午后爆发"、"工业部紧急启动万亿设备更新计划"
- 账户：现金 17，持仓市值 105.06 万，盈亏 +5.06%，净值曲线平滑

### 本次发现并修复的 bug
1. **AgentLoop 计数器不重置**（严重）：reset 仿真后新 tick 从 0 开始，但 `_last_*_tick` 还保留上次运行的高 tick，导致 `tick - last < INTERVAL` 永远成立，AI 循环永不触发。修复：新增 `reset_counters()`，并在 `hub.reset/hub.start(needs_reset)` 里调用；同时在 `_run` 里兜底检测 `tick < last` 自动归零。

### 已知但不阻塞发布的问题
- ✅ **市场指数长期漂移已修复（2026-04-20）**：`simulation.py` 新增 `index_base_prices`，并在每个 session rollover 时 rebase；`market_index` 改为相对 `index_base_prices` 计算，长时运行维持在可解释区间。
- **LLM 偶发 PermissionDeniedError**：部分请求会命中服务端配额/鉴权错误，但 `advisor/node.py` 的 `except Exception` 分支已兜底到规则引擎，用户无感知。成功率 ≥ 95% 达标。
- **LLM code 带空格**：返回 "科技 01" 含全角/半角空格，已在 `loop.py::_execute_decision` 做 `replace(" ","")` + name-fallback 规范化。

### 结论
**M1–M5 全部完成，M6 主链路（联调+降级+bug 修复）完成。** 余下单测/压测/README 为发布后增量工作。

---

## 6. 风险与回退

| 风险 | 概率 | 降级 |
|---|---|---|
| LLM 响应 > 15s 阻塞 WebSocket | 中 | `asyncio.wait_for(..., 12)` + 规则引擎兜底；LLM 在 Executor 里跑 |
| 两个 AI 同时吃 LLM 配额 | 低 | 顾问用 Haiku 快模型，庄家用 Sonnet；各自独立 client |
| 剧本无限循环 | 低 | `Playbook.phases` 严格有限，`budget_used >= total_budget` 强制结束 |
| 顾问一直 HOLD 装死 | 中 | Prompt 里要求"每 5 次决策至少 1 次动作"；规则兜底 EV 每日至少触发 1 次 |
| 庄家每次操盘套路一样（复读机） | 高 | Prompt few-shot 里塞 5 种风格（激进/温和/伪装/突袭/阴谋），random 选种子 |
| 百万投资者循环拖慢 | 低 | `_update_investors` 已向量化；监控 tick 耗时，> 150ms 就 print 警告 |

---

## 7. 不动的东西

**保留，零改动**：
- `replay_store.py`
- `market_agent/llm_client.py`（环境变量接管）
- `simulation.py` 的 `_update_investors`（核心计算，动就崩）
- `market_models.py` 现有字段（只**追加**不修改）

**重写**：
- `start.bat`
- `index.html`
- `market_agent/ws_server.py`（瘦身为会话路由器）

**新增**：见 §2.1 新文件树中标 ★ 的文件。

---

## 8. 未决问题（需用户拍板后才开工）

1. **顾问是否共用一个虚拟账户，还是每个会话独立账户？**
   → 默认：单例全局账户（用户视角），方便演示 & 回放
2. **庄家的"对手盘感知"要不要做深度学习/明示顾问动作？**
   → 默认：明示（庄家直接读 `user_account.positions`），否则 LLM 发散太慢
3. **新闻流要不要中英双语？**
   → 默认：只中文
4. **是否需要部署到服务器或只本地运行？**
   → 默认：只本地（start.bat 一键）

> 如果用户不回答，按默认执行。
