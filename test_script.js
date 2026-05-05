// ═══════════════════════════════════════════════════════════════
// 全局状态
// ═══════════════════════════════════════════════════════════════
const API = '';
const WS = 'ws://' + location.host + '/ws/market';

const state = {
  ws: null, connected: false, tick: 0, scenario:'baseline', running: false, paused: false,
  stocks: [],  // 当前所有股票
  selected: 0,
  sectors: [], sectorHeat: [],
  marketIndex: 0, breadthUp: 0, breadthDown: 0, turnover: 0, avgVol: 0, manipActivity: 0,
  account: { cash:1e6, equity:1e6, market_value:0, positions:[], trades:[], equity_curve:[], decisions:[], user_hint:'' },
  playbook: null,      // 当前活跃剧本
  playbooks: [],       // 全部剧本
  news: [],
  directorEvents: [],  // 庄家动作 + 舆论的合并流
  seriesByCode: new Map(), // 本地 k 线历史 code -> array of {t,price,open,high,low,close}
  chatMsgs: [],
  renderScheduled: false,
};

const $ = id => document.getElementById(id);
const compact = v => {
  const a = Math.abs(v);
  if (a >= 1e8) return (v/1e8).toFixed(2)+'亿';
  if (a >= 1e4) return (v/1e4).toFixed(2)+'万';
  if (a >= 1e3) return (v/1e3).toFixed(1)+'K';
  return Math.round(v).toString();
};
const fmtNum = v => (v>=0?'+':'') + compact(v);
const fmtPct = v => (v>=0?'+':'') + v.toFixed(2) + '%';
const clamp = (v,a,b) => Math.max(a, Math.min(b, v));
const escapeHTML = s => String(s||'').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

// ═══════════════════════════════════════════════════════════════
// WebSocket
// ═══════════════════════════════════════════════════════════════
function connect(){
  if(state.ws){ try{state.ws.close();}catch(e){} }
  const ws = new WebSocket(WS);
  state.ws = ws;
  ws.onopen = () => {
    state.connected = true;
    ws.send(JSON.stringify({action:'subscribe'}));
    updateConn();
  };
  ws.onmessage = e => {
    try { handleMessage(JSON.parse(e.data)); } catch(err){ console.warn('parse err', err); }
  };
  ws.onclose = () => { state.connected=false; updateConn(); setTimeout(connect, 1500); };
  ws.onerror = () => { state.connected=false; updateConn(); };
}

function handleMessage(m){
  if (!m || typeof m !== 'object') return;
  const t = m.type;
  if (t === 'market_frame') onMarket(m);
  else if (t === 'stock_delta') onStock(m);
  else if (t === 'trade_tape') onTape(m);
  else if (t === 'segment_stats') {}
  else if (t === 'account_snapshot') onAccount(m);
  else if (t === 'playbook_state') onPlaybookState(m);
  else if (t === 'news_feed') onNewsFeed(m);
  else if (t === 'director_playbook') onNewPlaybook(m);
  else if (t === 'director_rumor') onRumor(m);
  else if (t === 'advisor_update') onAdvisorUpdate(m);
  else if (t === 'manipulation_event') onManipEvent(m);
  else if (t === 'sim_status') onSim(m);
  else if (t === 'user_hint_ack') addChat('system', '已将你的指令发给顾问 AI');
  schedule();
}

function onMarket(m){
  state.tick = m.time ?? state.tick;
  state.marketIndex = m.index ?? state.marketIndex;
  state.breadthUp = m.breadth_up ?? state.breadthUp;
  state.breadthDown = m.breadth_down ?? state.breadthDown;
  state.turnover = m.turnover ?? state.turnover;
  state.avgVol = m.avg_volatility ?? state.avgVol;
  state.manipActivity = m.manipulator_activity ?? state.manipActivity;
  if (m.sectors) state.sectors = m.sectors;
  if (m.sector_heat) state.sectorHeat = m.sector_heat;
}

function onStock(s){
  // 找或建
  let existing = state.stocks.find(x => x.code === s.code);
  if (!existing){ state.stocks.push(s); existing = s; }
  else Object.assign(existing, s);

  // K 线历史（以 tick 为节拍，聚合成短 bar）
  const series = state.seriesByCode.get(s.code) || [];
  const last = series[series.length-1];
  if (last && last.t === state.tick){
    last.close = s.price;
    last.high = Math.max(last.high, s.price);
    last.low = Math.min(last.low, s.price);
  } else {
    series.push({t: state.tick, open: last?last.close:s.price, high: s.price, low: s.price, close: s.price});
    if (series.length > 240) series.shift();
  }
  state.seriesByCode.set(s.code, series);
}

function onTape(m){ /* 目前不显示逐笔，留给复盘 */ }

function onAccount(m){
  if (m.account) state.account = m.account;
}
function onAdvisorUpdate(m){
  // 已经被 account_snapshot 覆盖，单独推送只做动画提示
  if (m.decision && m.decision.decision !== 'hold'){
    flashDecision(m.decision);
  }
}

function onPlaybookState(m){
  state.playbook = m.active || null;
  state.playbooks = m.recent || state.playbooks;
}

function onNewsFeed(m){
  state.news = m.news || [];
}
function onRumor(m){
  if (m.news) {
    state.directorEvents.unshift({kind:'news', data:m.news, t: m.news.step});
    if (state.directorEvents.length > 60) state.directorEvents.pop();
    state.news.push(m.news);
    if (state.news.length > 80) state.news = state.news.slice(-80);
  }
}
function onNewPlaybook(m){
  if (m.playbook) {
    state.playbook = m.playbook;
    state.playbooks.unshift(m.playbook);
    if (state.playbooks.length > 20) state.playbooks.pop();
    state.directorEvents.unshift({kind:'playbook', data:m.playbook, t: m.playbook.created_step});
  }
  if (m.new_news) {
    state.directorEvents.unshift({kind:'news', data:m.new_news, t:m.new_news.step});
    state.news.push(m.new_news);
  }
}
function onManipEvent(m){
  state.directorEvents.unshift({kind:'action', data:m, t: state.tick});
  if (state.directorEvents.length > 60) state.directorEvents.pop();
}
function onSim(m){
  if (m.scenario) state.scenario = m.scenario;
  if (typeof m.tick === 'number') state.tick = m.tick;
  if (typeof m.running === 'boolean') state.running = m.running;
  if (typeof m.paused === 'boolean') state.paused = m.paused;
  $('scenarioLabel').textContent = state.scenario;
}

// ═══════════════════════════════════════════════════════════════
// 渲染调度
// ═══════════════════════════════════════════════════════════════
function schedule(){
  if (state.renderScheduled) return;
  state.renderScheduled = true;
  requestAnimationFrame(() => { state.renderScheduled = false; renderAll(); });
}

function renderAll(){
  updateConn();
  updateControls();
  renderAccount();
  renderPositions();
  renderDecisions();
  renderReasonings();
  renderHeat();
  renderMarketStrip();
  renderKChart();
  renderSectors();
  renderPlaybook();
  renderDirectorFeed();
  renderNews();
  renderReplay();
  // 同步二级页面内容
  const hash = window.location.hash.slice(1);
  if (hash && hash !== 'battle' && hash !== 'replay'){
    syncSubpageContent(hash);
  }
}

function updateConn(){
  $('connDot').className = 'dot ' + (state.connected ? 'ok' : 'bad');
  $('connText').textContent = state.connected ? '已连接后端' : '未连接';
  $('tickLabel').textContent = 'T+'+state.tick;
}

function updateControls(){
  const pauseBtn = $('btnPause');
  const startBtn = $('btnStart');
  if (!pauseBtn || !startBtn) return;
  pauseBtn.disabled = !state.running;
  pauseBtn.textContent = state.paused ? '已暂停' : '暂停';
  startBtn.textContent = state.paused ? '继续' : '启动';
}

function renderAccount(){
  const a = state.account || {};
  const equity = Number(a.equity||0);
  const initial = Number(a.initial_cash||1e6);
  const pnl = Number(a.total_pnl||0);
  const pnlPct = Number(a.total_pnl_pct||0);

  const kEquity = $('kEquity');
  const kInitial = $('kInitial');
  const kPnl = $('kPnl');
  const kRealized = $('kRealized');
  const kCash = $('kCash');
  const kCashRatio = $('kCashRatio');
  const kMV = $('kMV');
  const kPosCount = $('kPosCount');
  const posCountLabel = $('posCountLabel');
  const chip = $('totalPnlChip');

  if (kEquity) kEquity.textContent = compact(equity);
  if (kInitial) kInitial.textContent = '初始 '+compact(initial);
  if (kPnl) {
    kPnl.textContent = fmtNum(pnl);
    kPnl.className = 'value mono ' + (pnl>=0?'up':'down');
  }
  if (kRealized) kRealized.textContent = '已实现 ' + fmtNum(Number(a.realized_pnl||0));
  if (kCash) kCash.textContent = compact(a.cash||0);
  const ratio = equity>0 ? (a.cash/equity*100).toFixed(1) : '0';
  if (kCashRatio) kCashRatio.textContent = ratio + '% 仓位比';
  if (kMV) kMV.textContent = compact(a.market_value||0);
  const n = (a.positions||[]).length;
  if (kPosCount) kPosCount.textContent = n + ' 只股票';
  if (posCountLabel) posCountLabel.textContent = n;
  if (chip) {
    chip.textContent = fmtPct(pnlPct);
    chip.className = 'chip mono ' + (pnl>=0?'up':'down');
  }
  drawEquityChart(a.equity_curve || []);
}

function drawEquityChart(curve){
  const cvs = $('equityCanvas');
  if (!cvs) return;
  const dpr = window.devicePixelRatio || 1;
  const w = cvs.clientWidth, h = cvs.clientHeight;
  cvs.width = w*dpr; cvs.height = h*dpr;
  const ctx = cvs.getContext('2d'); ctx.scale(dpr, dpr);
  ctx.clearRect(0,0,w,h);
  if (!curve || curve.length < 2) return;
  const ys = curve.map(p=>Number(p.equity||0));
  const mn = Math.min(...ys), mx = Math.max(...ys);
  const rng = Math.max(1, mx-mn);
  const pad = 8;
  ctx.beginPath();
  for (let i=0;i<ys.length;i++){
    const x = pad + (w-2*pad) * i / Math.max(1, ys.length-1);
    const y = h - pad - (h-2*pad) * (ys[i]-mn)/rng;
    if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
  }
  const last = ys[ys.length-1], initial = ys[0];
  const isUp = last >= initial;
  ctx.strokeStyle = isUp ? '#2dd4bf' : '#fb7185';
  ctx.lineWidth = 1.6;
  ctx.stroke();
  ctx.lineTo(w-pad, h-pad);
  ctx.lineTo(pad, h-pad);
  ctx.closePath();
  const grd = ctx.createLinearGradient(0, 0, 0, h);
  grd.addColorStop(0, isUp ? 'rgba(45,212,191,.35)' : 'rgba(251,113,133,.35)');
  grd.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = grd;
  ctx.fill();
}

function renderPositions(){
  const pos = state.account.positions || [];
  const html = pos.length ? pos.map((p,i) => {
    const pct = Number(p.pnl_pct||0);
    const cls = pct>=0 ? 'up' : 'down';
    return `<div class="pos-row" onclick="selectByCode('${escapeHTML(p.code)}')">
      <div class="name">${escapeHTML(p.name||p.code)} <span class="muted mono" style="font-size:10px">${escapeHTML(p.code)}</span></div>
      <div class="pnl ${cls}">${fmtPct(pct)}</div>
      <div class="meta">${p.shares} 股 @ ${Number(p.avg_cost||0).toFixed(2)} · 现价 ${Number(p.last_price||0).toFixed(2)}</div>
      <div class="right-sub ${cls}">${fmtNum(Number(p.unrealized_pnl||0))}</div>
    </div>`;
  }).join('') : '<div class="empty">— 空仓 —<br>顾问 AI 启动后会自动建仓</div>';

  const positions = $('positions');
  if (positions) positions.innerHTML = html;
  const positions2 = $('positions2');
  if (positions2) positions2.innerHTML = html;
}

function renderDecisions(){
  const decs = state.account.decisions || [];
  const html = decs.length ? (() => {
    const recent = decs.slice(-6).reverse();
    return recent.map(d => {
      const tag = d.decision;
      const color = (tag==='buy' ? 'buy' : tag==='sell'||tag==='close'||tag==='reduce'?'sell':'rumor');
      return `<div class="decision-item">
        <div class="top-line"><span class="tag ${color}">${escapeHTML(tag)}</span><span class="muted mono" style="font-size:10px">T+${d.step}</span></div>
        <div class="reason">${escapeHTML((d.reason||'').slice(0,100))}</div>
      </div>`;
    }).join('');
  })() : '<div class="empty">等待顾问第一次出手…</div>';

  $('decisions').innerHTML = html;
  if ($('decisions2')) $('decisions2').innerHTML = html;
}

function renderReasonings(){
  const decs = state.account.decisions || [];
  const recent = decs.slice(-5).reverse();
  const html = recent.length ? recent.map(d => {
    const conf = Math.round((d.confidence||0)*100);
    const sigs = d.signals || {};
    const sigLine = Object.keys(sigs).slice(0,3).map(k=>`${k}=${Number(sigs[k]||0).toFixed(2)}`).join(' · ');
    return `<div class="decision-item">
      <div class="top-line">
        <span><span class="tag ${d.decision==='buy'?'buy':(d.decision==='hold'?'rumor':'sell')}">${d.decision}</span> ${escapeHTML(d.code||'')} <span class="muted mono" style="font-size:10px">${conf}% 置信</span></span>
        <span class="mono muted" style="font-size:10px">T+${d.step}</span>
      </div>
      <div class="reason">${escapeHTML(d.reasoning||'')}</div>
      ${sigLine?`<div class="mono muted" style="font-size:10px;margin-top:3px">${escapeHTML(sigLine)}</div>`:''}
    </div>`;
  }).join('') : '<div class="empty">顾问 AI 尚未开始推理</div>';

  $('reasonings').innerHTML = html;
  if ($('reasonings2')) $('reasonings2').innerHTML = html;
}

function renderHeat(){
  const heat = $('heat');
  $('heatCount').textContent = state.stocks.length + ' 支';
  const heldCodes = new Set((state.account.positions||[]).map(p=>p.code));
  heat.innerHTML = state.stocks.map((s,i) => {
    const c = Number(s.change||0);
    const cls = c >= 0 ? 'pos' : 'neg';
    const active = i === state.selected ? 'active' : '';
    const held = heldCodes.has(s.code) ? 'held' : '';
    const manip = s.manipulated ? 'manip' : '';
    return `<div class="tile ${cls} ${active} ${held} ${manip}" onclick="select(${i})" title="${escapeHTML(s.name)} ${escapeHTML(s.code)}">
      <div class="code">${escapeHTML(s.code||'')}</div>
      <div>
        <div class="price">${Number(s.price||0).toFixed(2)}</div>
        <div class="chg ${c>=0?'up':'down'}">${fmtPct(c)}</div>
      </div>
    </div>`;
  }).join('');
}

function renderMarketStrip(){
  $('mkIndex').textContent = Number(state.marketIndex||0).toFixed(2);
  const idxChange = state.marketIndex - 100;
  $('mkIdxSub').textContent = (idxChange>=0?'+':'') + idxChange.toFixed(2);
  $('mkIdxSub').className = 's ' + (idxChange>=0?'up':'down');
  $('mkUp').textContent = state.breadthUp;
  $('mkDown').textContent = state.breadthDown;
  $('mkBreadth').textContent = `涨跌 ${state.breadthUp}:${state.breadthDown}`;
  $('mkTurnover').textContent = compact(state.turnover) + ' 成交额';
  $('mkVol').textContent = (Number(state.avgVol||0)).toFixed(4);
  $('mkManip').textContent = (state.manipActivity||0).toFixed(2);
  const pb = state.playbook;
  $('mkManipSub').textContent = pb ? `隐蔽 ${(pb.stealth*100).toFixed(0)}%` : '无活跃剧本';
}

function renderKChart(){
  const s = state.stocks[state.selected];
  if (!s){ $('kName').textContent = '—'; return; }
  $('kName').textContent = `${s.name} · ${s.code}`;
  $('kOpen').textContent = Number(s.open||0).toFixed(2);
  $('kHigh').textContent = Number(s.high||0).toFixed(2);
  $('kLow').textContent = Number(s.low||0).toFixed(2);
  $('kVol').textContent = compact(s.volume||0);

  const cvs = $('kCanvas');
  const dpr = window.devicePixelRatio || 1;
  const w = cvs.clientWidth, h = cvs.clientHeight;
  cvs.width = w*dpr; cvs.height = h*dpr;
  const ctx = cvs.getContext('2d'); ctx.scale(dpr, dpr);
  ctx.clearRect(0,0,w,h);
  const series = state.seriesByCode.get(s.code) || [];
  if (series.length < 2) return;
  const prices = series.map(p=>p.close);
  const hi = Math.max(...series.map(p=>p.high));
  const lo = Math.min(...series.map(p=>p.low));
  const rng = Math.max(0.01, hi-lo);
  const pad = 18;

  // gridlines
  ctx.strokeStyle = 'rgba(255,255,255,.05)';
  ctx.lineWidth = 1;
  for (let i=1;i<4;i++){
    const y = pad + (h-2*pad)*i/4;
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(w-pad, y); ctx.stroke();
  }

  // line
  ctx.beginPath();
  for (let i=0;i<prices.length;i++){
    const x = pad + (w-2*pad) * i / Math.max(1, prices.length-1);
    const y = h - pad - (h-2*pad) * (prices[i]-lo)/rng;
    if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
  }
  const lastPrice = prices[prices.length-1];
  const firstPrice = prices[0];
  const isUp = lastPrice >= firstPrice;
  ctx.strokeStyle = isUp ? '#2dd4bf' : '#fb7185';
  ctx.lineWidth = 1.8;
  ctx.stroke();
  // fill
  ctx.lineTo(w-pad, h-pad);
  ctx.lineTo(pad, h-pad);
  ctx.closePath();
  const g = ctx.createLinearGradient(0,0,0,h);
  g.addColorStop(0, isUp ? 'rgba(45,212,191,.25)' : 'rgba(251,113,133,.25)');
  g.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = g; ctx.fill();

  // price label
  ctx.fillStyle = isUp ? '#2dd4bf' : '#fb7185';
  ctx.font = 'bold 11px SFMono-Regular,Consolas,monospace';
  ctx.textAlign = 'right';
  ctx.fillText(lastPrice.toFixed(2), w-pad-4, pad+12);
  ctx.textAlign = 'left';
  ctx.fillStyle = 'rgba(176,196,218,.6)';
  ctx.fillText(`${hi.toFixed(2)}`, pad+4, pad+12);
  ctx.fillText(`${lo.toFixed(2)}`, pad+4, h-pad-4);
}

function renderSectors(){
  const root = $('sectors');
  if (!state.sectors || !state.sectors.length){ root.innerHTML = ''; return; }
  root.innerHTML = state.sectors.map((name,i) => {
    const pct = Number(state.sectorHeat[i]||0) * 100;
    const cls = pct >= 0 ? 'up' : 'down';
    return `<div class="sector-item">
      <span class="name">${escapeHTML(name)}</span>
      <span class="chg ${cls}">${fmtPct(pct)}</span>
    </div>`;
  }).join('');
}

function renderPlaybook(){
  const pb = state.playbook;
  if (!pb){
    $('pbStatus').textContent = '等待剧本';
    $('pbStatus').className = 'tag rumor';
    $('pbRationale').textContent = '尚未生成剧本，启动仿真后庄家 AI 将自动规划操盘。';
    $('pbPhaseName').textContent = '—';
    $('pbPhaseProg').textContent = '—';
    $('pbPhaseFill').style.width = '0%';
    $('pbBudgetUsed').textContent = '0';
    $('pbBudgetTotal').textContent = '0';
    $('pbStealth').textContent = '—';
    $('pbSector').textContent = '—';
    $('pbStocks').textContent = '—';
    $('pbDots').innerHTML = '';
    return;
  }
  $('pbStatus').textContent = pb.status || 'active';
  $('pbStatus').className = 'tag ' + (pb.status==='active'?'buy':(pb.status==='completed'?'real':'sell'));
  $('pbRationale').textContent = pb.rationale || '';
  const phases = pb.phases || [];
  const idx = pb.current_phase_idx || 0;
  const cur = phases[idx];
  const curName = cur ? cur.name : '—';
  const remaining = cur ? cur.remaining_steps : 0;
  const total = cur ? Math.max(1, cur.remaining_steps + 1) : 1;
  $('pbPhaseName').textContent = `阶段 ${idx+1}/${phases.length}：${curName}`;
  $('pbPhaseProg').textContent = `还剩 ${remaining} 步`;
  // 相对全局进度
  const totalSteps = phases.reduce((s,p)=>s + (p.remaining_steps||0), 0);
  const consumed = phases.slice(0, idx).reduce((s,p)=>s + (p._init||p.remaining_steps||0), 0);
  const progressRatio = (idx+1) / Math.max(1, phases.length) * 100;
  $('pbPhaseFill').style.width = progressRatio.toFixed(1) + '%';
  $('pbBudgetUsed').textContent = compact(pb.budget_used||0);
  $('pbBudgetTotal').textContent = compact(pb.total_budget||0);
  $('pbStealth').textContent = Math.round((pb.stealth||0)*100)+'%';
  $('pbSector').textContent = pb.target_sector || '—';
  $('pbStocks').textContent = (pb.target_stocks||[]).join(',') || '—';
  // dots
  $('pbDots').innerHTML = phases.map((p,i) => {
    const cls = i < idx ? 'done' : (i===idx?'cur':'');
    return `<div class="phase-dot ${cls}" title="${escapeHTML(p.name)}"></div>`;
  }).join('');
}

function renderDirectorFeed(){
  const evts = state.directorEvents.slice(0, 30);
  const html = evts.length ? evts.map(e => {
    if (e.kind === 'news'){
      const d = e.data;
      const fakeClass = d.is_fake ? 'news-fake' : 'news-real';
      const fakeTag = d.is_fake ? '<span class="tag fake">假</span>' : '<span class="tag real">真</span>';
      return `<div class="dfeed-item ${fakeClass}">
        <div class="head"><span>${fakeTag} <strong>${escapeHTML(d.headline||'')}</strong></span><span class="time">T+${d.step}</span></div>
        <div class="muted" style="font-size:10px">${escapeHTML((d.body||'').slice(0,120))}</div>
      </div>`;
    }
    if (e.kind === 'playbook'){
      const d = e.data;
      return `<div class="dfeed-item">
        <div class="head"><span>🎬 新剧本 · <strong>${escapeHTML((d.target_sector||'—'))}</strong></span><span class="time">T+${d.created_step}</span></div>
        <div class="muted" style="font-size:10px">${escapeHTML((d.rationale||'').slice(0,120))}</div>
      </div>`;
    }
    if (e.kind === 'action'){
      const d = e.data;
      return `<div class="dfeed-item">
        <div class="head"><span>⚡ ${escapeHTML(d.action||'')} → ${escapeHTML(d.target||'')}</span><span class="time">T+${state.tick}</span></div>
        <div class="muted" style="font-size:10px">${escapeHTML((d.summary||'').slice(0,80))} · 预算 ${compact(d.budget||0)}</div>
      </div>`;
    }
    return '';
  }).join('') : '<div class="empty">等待庄家动作…</div>';

  $('directorFeed').innerHTML = html;
  if ($('directorFeed2')) $('directorFeed2').innerHTML = html;
  if ($('directorFeed3')) $('directorFeed3').innerHTML = html;
}

function renderNews(){
  const arr = state.news.slice().reverse();
  const html = arr.length ? arr.slice(0, 40).map(n => {
    const cls = n.is_fake ? 'fake' : 'real';
    const tag = n.is_fake ? '🔴假' : '🟢真';
    const tgt = n.target_sector || (n.target_stocks||[]).slice(0,2).join(',') || '全市场';
    return `<div class="news-item ${cls}">
      <div class="ntime">T+${n.step}</div>
      <div style="flex:1">
        <div class="nhead">${tag} <span class="muted" style="font-size:10px">[${escapeHTML(tgt)}]</span> ${escapeHTML(n.headline||'')}</div>
        <div class="nbody">${escapeHTML((n.body||'').slice(0,120))}</div>
      </div>
    </div>`;
  }).join('') : '<div class="empty">暂无新闻</div>';

  $('newsList').innerHTML = html;
  if ($('newsList2')) $('newsList2').innerHTML = html;
}

function flashDecision(d){
  // 决策通知动画——留到之后优化，先加入聊天列表
  if (d.decision !== 'hold' && d.code){
    addChat('assistant', `${d.decision.toUpperCase()} ${d.code}${d.qty?' × '+d.qty:''}：${d.reasoning||''}`);
  }
}

// ═══════════════════════════════════════════════════════════════
// 对话 & 控制
// ═══════════════════════════════════════════════════════════════
function addChat(role, content){
  state.chatMsgs.push({role, content, t: state.tick});
  if (state.chatMsgs.length > 40) state.chatMsgs = state.chatMsgs.slice(-40);
  const html = state.chatMsgs.map(m => {
    return `<div class="chat-msg ${m.role}">${escapeHTML(m.content)}</div>`;
  }).join('');

  const log1 = $('chatLog');
  if (log1) {
    log1.innerHTML = html;
    log1.scrollTop = log1.scrollHeight;
  }

  const log2 = $('chatLog2');
  if (log2){
    log2.innerHTML = html;
    log2.scrollTop = log2.scrollHeight;
  }
}

async function sendHint(){
  const v = $('chatInput').value.trim();
  if (!v) return;
  $('chatInput').value = '';
  await sendHintCommon(v);
}

async function sendHintCommon(msg){
  addChat('user', msg);
  state.chatMsgs.push({role:'user', content:msg});
  try {
    const r = await fetch('/api/user/hint', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({hint:msg})
    });
    if (r.ok) addChat('system', '已将你的指令发给顾问 AI（下次决策生效）');
    else addChat('system', '发送失败 · ' + r.status);
  } catch(e){
    addChat('system', '发送失败 · ' + e.message);
  }
}

async function apiStart(){ await post('/api/sim/start', {scenario:state.scenario, speed:3}); }
async function apiPause(){ await post('/api/sim/pause', {paused:true}); }
async function apiReset(){ state.seriesByCode.clear(); state.stocks = []; state.news = []; state.directorEvents = []; state.chatMsgs = []; state.running = false; state.paused = false; addChat('system','仿真已重置 · 账户回到 100 万'); await post('/api/sim/reset', {scenario:state.scenario}); }
async function post(path, body){
  try {
    const res = await fetch(path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body||{})});
    if (!res.ok){
      const detail = await res.text();
      addChat('system', `接口失败 ${path} · ${res.status} ${detail || ''}`.trim());
    }
    return res;
  } catch(e){
    addChat('system', '接口错误 '+path+' · '+e.message);
    return null;
  }
}
function select(idx){ state.selected = clamp(idx, 0, state.stocks.length-1); schedule(); }
function selectByCode(code){ const i = state.stocks.findIndex(s=>s.code===code); if (i>=0) select(i); }

function switchTab(tab){
  document.querySelectorAll('.page').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b=>b.classList.remove('active'));
  document.getElementById('page-'+tab).classList.add('active');
  document.querySelector(`[data-tab="${tab}"]`).classList.add('active');
}

// ═══════════════════════════════════════════════════════════════
// 路由系统
// ═══════════════════════════════════════════════════════════════
function navigateTo(page){
  window.location.hash = page;
}

function handleRoute(){
  const hash = window.location.hash.slice(1) || 'battle';
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  const targetPage = document.getElementById('page-' + hash);
  if (targetPage){
    targetPage.classList.add('active');
    // 同步渲染二级页面内容
    syncSubpageContent(hash);
  } else {
    document.getElementById('page-battle').classList.add('active');
  }
}

function syncSubpageContent(page){
  if (page === 'chart'){
    syncElement('kName', 'kName2');
    syncElement('kOpen', 'kOpen2');
    syncElement('kHigh', 'kHigh2');
    syncElement('kLow', 'kLow2');
    syncElement('kVol', 'kVol2');
    syncCanvas('kCanvas', 'kCanvas2');
    syncInnerHTML('sectors', 'sectors2');
  } else if (page === 'chat'){
    syncInnerHTML('chatLog', 'chatLog2');
    syncInnerHTML('reasonings', 'reasonings2');
    syncInnerHTML('decisions', 'decisions2');
  } else if (page === 'news'){
    syncInnerHTML('newsList', 'newsList2');
    syncInnerHTML('directorFeed', 'directorFeed2');
  } else if (page === 'portfolio'){
    syncElement('totalPnlChip', 'totalPnlChip2');
    syncElement('kEquity', 'kEquity2');
    syncElement('kInitial', 'kInitial2');
    syncElement('kPnl', 'kPnl2');
    syncElement('kRealized', 'kRealized2');
    syncElement('kCash', 'kCash2');
    syncElement('kCashRatio', 'kCashRatio2');
    syncElement('kMV', 'kMV2');
    syncElement('kPosCount', 'kPosCount2');
    syncInnerHTML('positions', 'positions2');
    syncCanvas('equityCanvas', 'equityCanvas2');
  } else if (page === 'director'){
    syncElement('pbStatus', 'pbStatus2');
    syncElement('pbRationale', 'pbRationale2');
    syncInnerHTML('pbDots', 'pbDots2');
    syncElement('pbPhaseName', 'pbPhaseName2');
    syncElement('pbPhaseProg', 'pbPhaseProg2');
    syncElement('pbPhaseFill', 'pbPhaseFill2', 'style.width');
    syncElement('pbBudgetUsed', 'pbBudgetUsed2');
    syncElement('pbBudgetTotal', 'pbBudgetTotal2');
    syncElement('pbStealth', 'pbStealth2');
    syncElement('pbSector', 'pbSector2');
    syncElement('pbStocks', 'pbStocks2');
    syncInnerHTML('directorFeed', 'directorFeed3');
  }
}

function syncElement(srcId, destId, attr = 'textContent'){
  const src = $(srcId);
  const dest = $(destId);
  if (!src || !dest) return;
  if (attr === 'style.width'){
    dest.style.width = src.style.width;
  } else {
    dest[attr] = src[attr];
  }
}

function syncInnerHTML(srcId, destId){
  const src = $(srcId);
  const dest = $(destId);
  if (!src || !dest) return;
  dest.innerHTML = src.innerHTML;
}

function syncCanvas(srcId, destId){
  const src = $(srcId);
  const dest = $(destId);
  if (!src || !dest) return;
  const srcCtx = src.getContext('2d');
  const destCtx = dest.getContext('2d');
  dest.width = src.width;
  dest.height = src.height;
  destCtx.drawImage(src, 0, 0);
}

function sendHint2(){
  const input = $('chatInput2');
  const msg = (input.value || '').trim();
  if (!msg) return;
  input.value = '';
  sendHintCommon(msg);
}

function renderReplay(){
  $('replayPlaybooks').innerHTML = (state.playbooks||[]).slice(0, 20).map(p => `
    <div class="entry">
      <div class="mono muted" style="font-size:10px">T+${p.created_step} · ${p.status}</div>
      <div style="margin:3px 0"><strong>${escapeHTML(p.target_sector||'—')}</strong> · ${(p.target_stocks||[]).join(',')}</div>
      <div class="muted" style="font-size:10px">${escapeHTML((p.rationale||'').slice(0,100))}</div>
      <div class="mono muted" style="font-size:10px;margin-top:3px">预算 ${compact(p.budget_used||0)}/${compact(p.total_budget||0)} · 隐蔽 ${Math.round((p.stealth||0)*100)}%</div>
    </div>`).join('') || '<div class="empty">暂无</div>';
  const trades = state.account.trades || [];
  $('replayTrades').innerHTML = trades.slice().reverse().map(t => `
    <div class="entry">
      <div><span class="tag ${t.side==='buy'?'buy':'sell'}">${t.side}</span> <strong>${escapeHTML(t.name||t.code)}</strong> × ${t.qty} @ ${Number(t.price||0).toFixed(2)}</div>
      <div class="mono muted" style="font-size:10px">T+${t.step} · ${escapeHTML(t.source||'')}</div>
      <div class="muted" style="font-size:11px;margin-top:3px">${escapeHTML(t.reason||'')}</div>
    </div>`).join('') || '<div class="empty">暂无交易</div>';
  $('replayNews').innerHTML = state.news.slice().reverse().map(n => `
    <div class="entry ${n.is_fake?'':''}">
      <div class="mono muted" style="font-size:10px">T+${n.step} · ${n.is_fake?'🔴假':'🟢真'} · ${escapeHTML(n.target_sector||'')}</div>
      <div style="margin:3px 0"><strong>${escapeHTML(n.headline||'')}</strong></div>
      <div class="muted" style="font-size:10px">${escapeHTML((n.body||'').slice(0,150))}</div>
    </div>`).join('') || '<div class="empty">暂无新闻</div>';
}

// 快捷键
document.addEventListener('keydown', e => {
  if ((e.target.id === 'chatInput' || e.target.id === 'chatInput2') && e.key === 'Enter' && !e.shiftKey){
    e.preventDefault();
    if (e.target.id === 'chatInput') sendHint();
    else sendHint2();
  }
});

// 初始化
window.addEventListener('load', () => {
  addChat('system', '点击右上角「启动」开始仿真 · 双 AI 将自动对弈');
  connect();
  handleRoute();
});

// 路由监听
window.addEventListener('hashchange', handleRoute);

window.switchTab = switchTab;
window.navigateTo = navigateTo;
window.select = select;
window.selectByCode = selectByCode;
window.sendHint = sendHint;
window.sendHint2 = sendHint2;
window.apiStart = apiStart;
window.apiPause = apiPause;
window.apiReset = apiReset;
